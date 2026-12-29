// models/ling/tests/ling_expert_tier_test.cpp - Ling's experts on the shared expert tiers (unit 3,
// PLAN-ling-experts-144), over a made-up GGUF (6 blocks, 8 experts, a few MB): the layout from the tensor table,
// the bytes from every tier, the hottest first under a budget no whole layer fits (the old per-block rule holds
// none), the give-way and its way back, the drive's cache's refusal.  No GPU, no engine: the tier is host code.
#include "ling/ling_spec.hpp"
#include "ling_expert_tier.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
namespace lg = ling;                      // the engine's host-side half (src/ling/ling_expert_tier.hpp)
namespace sl = saguaro::model::ling;      // the family (models/ling/ling_spec.hpp)
namespace ex = saguaro::experts;

static int failures = 0, checks = 0;
#define CHECK(x) (++checks, (x) ? (void) 0 : (++failures, (void) std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x)))

// (the ledger's constructor wants a driver; the tier's OsHostMem has none - nothing is ever asked of it)
struct NullBackend final : public saguaro::mem::Backend {
    saguaro::mem::BackendError alloc_device(int, size_t, void**) override { return saguaro::mem::BackendError::unsupported; }
    saguaro::mem::BackendError free_device(void*) override { return saguaro::mem::BackendError::unsupported; }
    saguaro::mem::BackendError alloc_host(size_t, bool, void**) override { return saguaro::mem::BackendError::unsupported; }
    saguaro::mem::BackendError free_host(void*) override { return saguaro::mem::BackendError::unsupported; }
    saguaro::mem::BackendError register_host(void*, size_t) override { return saguaro::mem::BackendError::unsupported; }
    saguaro::mem::BackendError unregister_host(void*) override { return saguaro::mem::BackendError::unsupported; }
    saguaro::mem::BackendError mem_get_info(int, size_t*, size_t*) override { return saguaro::mem::BackendError::unsupported; }
    const char* name() const override { return "null"; }
};

static uint8_t byte_of(int ti, uint64_t i) { return (uint8_t) (ti * 131 + i * 17 + 1); }

// ---- a small GGUF whose tensors hold a known pattern ----
struct Gguf {
    struct Ten {
        std::string name;
        uint64_t at = 0, bytes = 0;
    };
    std::string kv, dir;
    uint64_t n_kv = 0, n_t = 0, at = 0;
    std::unordered_map<std::string, int> idx;   // tensor name -> its order in the file
    std::vector<Ten> tens;
    template <class T> static void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()), s += v; }
    void u32(const std::string& k, uint32_t v) { str(kv, k), put<uint32_t>(kv, 4), put(kv, v), ++n_kv; }
    void f32(const std::string& k, float v) { str(kv, k), put<uint32_t>(kv, 6), put(kv, v), ++n_kv; }
    void boolean(const std::string& k, bool v) { str(kv, k), put<uint32_t>(kv, 7), put<uint8_t>(kv, v), ++n_kv; }
    void s(const std::string& k, const std::string& v) { str(kv, k), put<uint32_t>(kv, 8), str(kv, v), ++n_kv; }
    void arr(const std::string& k, const std::vector<uint32_t>& v) {
        str(kv, k), put<uint32_t>(kv, 9), put<uint32_t>(kv, 4), put<uint64_t>(kv, v.size()), ++n_kv;
        for (uint32_t x : v) put(kv, x);
    }
    void tensor(const std::string& name, std::vector<uint64_t> shape, uint32_t type) {
        str(dir, name), put<uint32_t>(dir, (uint32_t) shape.size());
        uint64_t n = 1;
        for (uint64_t d : shape) put(dir, d), n *= d;
        put(dir, type), put(dir, at), idx[name] = (int) n_t, ++n_t;
        const uint64_t b = type == 0 ? n * 4 : type == 1 ? n * 2 : n / 32 * 34;   // F32, F16, Q8_0
        tens.push_back({name, at, b});
        at = (at + b + 31) / 32 * 32;
    }
    // The data section: every tensor's bytes a pattern of its place in the file and of the byte's own offset, so
    // a test can say exactly which expert's bytes a read returned (never zero).
    void write(const fs::path& p) const {
        std::string o;
        put<uint32_t>(o, 0x46554747u), put<uint32_t>(o, 3), put(o, n_t), put(o, n_kv);
        o += kv + dir;
        const uint64_t data = (o.size() + 31) / 32 * 32;
        o.resize(data + at, '\0');
        for (const Ten& t : tens)
            for (uint64_t i = 0; i < t.bytes; ++i) o[(size_t) (data + t.at + i)] = byte_of(idx.at(t.name), i);
        std::ofstream(p, std::ios::binary) << o;
    }
};

constexpr int L = 6, E = 256, H = 4, DH = 64, KL = 64, R = 32, QN = 32, VH = 64, NE = 8, FF = 512, FE = 128, V = 512,
              DC = 4;
constexpr bool kKda[L] = {true, true, false, true, true, false};
const uint64_t kStride = (uint64_t) E * FE / 32 * 34;   // one expert's gate (or up, or down) rows
const uint64_t kBlob = sl::align256(sl::align256(sl::align256(kStride) + kStride) + kStride);
const uint64_t kSpan = (kBlob + ex::kPage - 1) / ex::kPage * ex::kPage;

static Gguf model() {
    Gguf g;
    const std::string a = "bailingmoe3.";
    g.s("general.architecture", "bailingmoe3");
    g.u32(a + "block_count", L), g.u32(a + "embedding_length", E), g.u32(a + "attention.head_count", H);
    g.arr(a + "attention.head_count_kv", {0, 0, H, 0, 0, H});
    g.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f), g.u32(a + "attention.kv_lora_rank", KL);
    g.u32(a + "attention.key_length_mla", QN + R), g.u32(a + "attention.value_length_mla", VH);
    g.u32(a + "rope.dimension_count", R), g.f32(a + "rope.freq_base", 10000.0f), g.u32(a + "attention.key_length", KL + R);
    g.u32(a + "ssm.conv_kernel", DC), g.u32(a + "kda.head_dim", DH), g.f32(a + "kda.gate_lower_bound", -1.0f);
    g.boolean(a + "kda.safe_gate", true);
    g.u32(a + "expert_count", NE), g.u32(a + "expert_used_count", 2), g.u32(a + "expert_gating_func", 2);
    g.u32(a + "feed_forward_length", FF), g.u32(a + "expert_feed_forward_length", FE), g.u32(a + "expert_shared_count", 1);
    g.u32(a + "leading_dense_block_count", 1), g.u32(a + "context_length", 4096);
    const uint64_t DI = H * DH;
    g.tensor("token_embd.weight", {E, V}, 8), g.tensor("output_norm.weight", {E}, 0), g.tensor("output.weight", {E, V}, 1);
    for (int il = 0; il < L; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        g.tensor(b + "attn_norm.weight", {E}, 0), g.tensor(b + "ffn_norm.weight", {E}, 0);
        if (kKda[il]) {
            for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_f_a.weight", "ssm_g_a.weight"})
                g.tensor(b + n, {E, DI}, 8);
            g.tensor(b + "attn_output.weight", {DI, E}, 8), g.tensor(b + "ssm_beta.weight", {E, H}, 1);
            for (const char* n : {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"})
                g.tensor(b + n, {DC, 1, DI}, 0);
            g.tensor(b + "ssm_dt.bias", {DI}, 0), g.tensor(b + "ssm_a", {H}, 0), g.tensor(b + "ssm_norm.weight", {DI}, 0);
        } else {
            g.tensor(b + "attn_q.weight", {E, H * (QN + R)}, 8), g.tensor(b + "attn_kv_a_mqa.weight", {E, KL + R}, 8);
            g.tensor(b + "attn_kv_a_norm.weight", {KL}, 0), g.tensor(b + "attn_k_b.weight", {QN, KL, H}, 8);
            g.tensor(b + "attn_v_b.weight", {KL, VH, H}, 8), g.tensor(b + "attn_gate.weight", {E, H}, 1);
            g.tensor(b + "attn_output.weight", {H * VH, E}, 8);
        }
        if (il == 0) {
            g.tensor(b + "ffn_gate.weight", {E, FF}, 8), g.tensor(b + "ffn_up.weight", {E, FF}, 8),
                g.tensor(b + "ffn_down.weight", {FF, E}, 8);
            continue;
        }
        g.tensor(b + "ffn_gate_inp.weight", {E, NE}, 1), g.tensor(b + "exp_probs_b.bias", {NE}, 0);
        g.tensor(b + "ffn_gate_exps.weight", {E, FE, NE}, 8);
        g.tensor(b + "ffn_up_exps.weight", {E, FE, NE}, 8), g.tensor(b + "ffn_down_exps.weight", {FE, E, NE}, 8);
        g.tensor(b + "ffn_gate_shexp.weight", {E, FE}, 8), g.tensor(b + "ffn_up_shexp.weight", {E, FE}, 8);
        g.tensor(b + "ffn_down_shexp.weight", {FE, E}, 8);
    }
    return g;
}

int main() {
    const fs::path dir = "ling_expert_tier_test_files";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path pack = dir / "tiny.gguf";
    const Gguf g = model();
    g.write(pack);

    // ---- the layout: the loader's own tensor numbers, the parts each at a multiple of 256 ----
    const ::ling::GgufSet gf(pack.string());
    const ::ling::Config c = ::ling::parse_config(gf);
    CHECK(c.n_layers == L && c.n_expert == NE && c.n_dense_lead == 1);
    const ex::ExpertLayout x = lg::expert_layout(gf, c, c.n_dense_lead);
    CHECK(x.n_layers() == L - 1 && x.n_expert == NE && x.align == lg::kExpertAlign);
    CHECK(x.files == gf.paths());
    CHECK(x.max_blob() == kBlob && x.total_bytes() == (uint64_t) (L - 1) * NE * kBlob);
    const sl::Facts facts = sl::read_facts(pack.string());
    CHECK(facts.max_blob == x.max_blob());   // (the family's figure and the layout's are the one number)
    const char* roles[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    for (int il = c.n_dense_lead; il < c.n_layers; ++il) {
        const int li = il - c.n_dense_lead;
        const std::string b = "blk." + std::to_string(il) + ".";
        CHECK(x.layers[(size_t) li].size() == 3);
        for (int p = 0; p < 3; ++p) {
            const ex::ExpertPart& part = x.layers[(size_t) li][(size_t) p];
            const maya::TensorInfo* t = nullptr;
            for (const maya::TensorInfo& ti : gf.tensors())
                if (ti.name == b + roles[p]) t = &ti;
            CHECK(t != nullptr);
            if (t == nullptr) continue;
            CHECK(part.file == gf.file_of(*t) && part.offset == gf.tensor_file_offset(*t));
            CHECK(part.stride == kStride && part.bytes == kStride);
        }
        CHECK(x.part_at(li, 1) == sl::align256(kStride));
        CHECK(x.part_at(li, 2) == sl::align256(sl::align256(kStride) + kStride));
    }

    // The expected bytes of one expert: its three parts at the file's own offsets.
    std::vector<uint8_t> want(kBlob);
    auto expect_expert = [&](int il, int e) {
        std::fill(want.begin(), want.end(), 0);
        for (int p = 0; p < 3; ++p) {
            const auto it = g.idx.find("blk." + std::to_string(il) + "." + roles[p]);
            CHECK(it != g.idx.end());
            if (it == g.idx.end()) continue;
            const uint64_t off = (uint64_t) e * kStride;
            uint8_t* d = want.data() + x.part_at(il - c.n_dense_lead, (size_t) p);
            for (uint64_t i = 0; i < kStride; ++i) d[i] = byte_of(it->second, off + i);
        }
    };
    std::vector<uint8_t> got(kBlob);

    // ---- every expert in RAM: the store's copies are the file's bytes ----
    {
        lg::HostExpertTier tier;
        std::vector<ex::RamStore::Pair> ranked;
        for (int li = 0; li < L - 1; ++li)
            for (int e = 0; e < NE; ++e) ranked.push_back({(int32_t) li, (int32_t) e});
        const uint64_t cache = lg::expert_file_bytes(x.max_blob());
        std::string err;
        CHECK(tier.open(x, ranked, x.total_bytes() + (uint64_t) ranked.size() * ex::kPage, cache, {},
                        [] { return ~uint64_t{0}; }, 4, err));
        CHECK(err.empty());
        CHECK(tier.open_ok() && tier.ram_count() == (int64_t) ranked.size());
        CHECK(tier.ram_bytes() <= x.total_bytes() + (uint64_t) ranked.size() * ex::kPage);
        CHECK(tier.cache_bytes() == cache);
        for (int li = 0; li < L - 1; ++li)
            for (int e = 0; e < NE; ++e) {
                expect_expert(c.n_dense_lead + li, e);
                CHECK(tier.read(li, e, got.data(), nullptr, err) && std::memcmp(got.data(), want.data(), kBlob) == 0);
                bool ram = false;
                CHECK(tier.read(li, e, got.data(), &ram, err) && ram);
            }
        CHECK(tier.stats().ram_hits > 0);
    }

    // ---- the store empty: the drive's reads, through the cache, are the file's bytes ----
    {
        lg::HostExpertTier tier;
        std::string err;
        CHECK(tier.open(x, {}, 0, lg::expert_file_bytes(x.max_blob()), {}, [] { return ~uint64_t{0}; }, 4, err));
        CHECK(tier.ram_count() == 0);
        expect_expert(c.n_dense_lead + 2, 5);
        CHECK(tier.read(2, 5, got.data(), nullptr, err) && std::memcmp(got.data(), want.data(), kBlob) == 0);
        bool ram = true;
        CHECK(tier.read(2, 5, got.data(), &ram, err) && !ram);   // (the second read: the cache's slot)
        CHECK(tier.stats().reads >= 1 && tier.stats().cache_hits >= 1);
        CHECK(tier.stats().read_bytes >= kBlob);
    }

    // ---- the hottest first under a budget no whole layer fits (the old per-block rule holds none) ----
    {
        lg::HostExpertTier tier;
        std::vector<ex::RamStore::Pair> ranked;   // (the last layer's experts hottest, down to the first's)
        for (int li = L - 2; li >= 0; --li)
            for (int e = NE - 1; e >= 0; --e) ranked.push_back({(int32_t) li, (int32_t) e});
        std::string err;
        CHECK(tier.open(x, ranked, 2 * kSpan, lg::expert_file_bytes(x.max_blob()), {}, [] { return ~uint64_t{0}; }, 4, err));
        CHECK(tier.ram_count() == 2);   // (the two hottest of the ranked: (L-2, NE-1) and (L-2, NE-2))
        CHECK(tier.source().ram().find(L - 2, NE - 1) != nullptr);
        CHECK(tier.source().ram().find(L - 2, NE - 2) != nullptr);
        CHECK(tier.source().ram().find(L - 2, NE - 3) == nullptr);
        CHECK(tier.source().ram().find(0, 0) == nullptr);
        CHECK(tier.ram_bytes() <= 2 * kSpan);
        expect_expert(c.n_dense_lead + L - 2, NE - 1);
        CHECK(tier.read(L - 2, NE - 1, got.data(), nullptr, err));
        CHECK(std::memcmp(got.data(), want.data(), kBlob) == 0);
    }

    // ---- the give-way: the coldest first, the read still served, and the way back ----
    {
        lg::HostExpertTier tier;
        std::vector<ex::RamStore::Pair> ranked;   // (in order: (0,0) hottest, (L-2, NE-1) coldest)
        for (int li = 0; li < L - 1; ++li)
            for (int e = 0; e < NE; ++e) ranked.push_back({(int32_t) li, (int32_t) e});
        std::string err;
        CHECK(tier.open(x, ranked, x.total_bytes() + (uint64_t) ranked.size() * ex::kPage,
                        lg::expert_file_bytes(x.max_blob()), {}, [] { return ~uint64_t{0}; }, 4, err));
        CHECK(tier.give_ram(kSpan) >= kSpan);
        CHECK(tier.source().ram().find(L - 2, NE - 1) == nullptr);   // (the coldest of the ranked went first)
        CHECK(tier.source().ram().find(0, 0) != nullptr);
        expect_expert(c.n_dense_lead + L - 2, NE - 1);
        CHECK(tier.read(L - 2, NE - 1, got.data(), nullptr, err) && std::memcmp(got.data(), want.data(), kBlob) == 0);
        bool ram = true;
        CHECK(tier.read(L - 2, NE - 1, got.data(), &ram, err) && !ram);   // (served from the drive now)
        const uint64_t taken = tier.source().take_back(kSpan, err);
        CHECK(taken >= kSpan);
        CHECK(tier.source().ram().find(L - 2, NE - 1) != nullptr);   // (its place is read in again)
        CHECK(std::memcmp(tier.source().ram().find(L - 2, NE - 1), want.data(), kBlob) == 0);
    }

    // ---- a budget the machine cannot give: the grant clamps to nothing, the reads still served ----
    {
        lg::HostExpertTier tier;
        const std::vector<ex::RamStore::Pair> ranked{{0, 0}, {0, 1}};
        std::string err;
        // (enough for the cache and half a MiB beside it, far less than the eight experts asked for: the
        // tiers' own must comes off first and the rest is no grant - ram_budget.hpp's rule)
        const uint64_t free_now = lg::expert_file_bytes(x.max_blob()) + (1ull << 19);
        CHECK(tier.open(x, ranked, 8 * kSpan, lg::expert_file_bytes(x.max_blob()), {},
                        [free_now] { return free_now; }, 4, err));
        CHECK(tier.ram_count() == 0);   // (what is free is no grant: the store stays empty)
        std::vector<uint8_t> buf(kBlob);
        CHECK(tier.read(0, 0, buf.data(), nullptr, err));
    }

    // ---- more experts at once than the cache holds: refused by name ----
    {
        lg::HostExpertTier tier;
        std::string err;
        CHECK(tier.open(x, {}, 0, ex::file_slot_bytes(x), {}, [] { return ~uint64_t{0}; }, 4, err));
        const int32_t ids[3] = {0, 1, 2};
        ex::Batch b;
        CHECK(!tier.acquire(0, ids, 3, b, err));
        CHECK(err.find("cache") != std::string::npos);
    }

    // ---- unit 3 step 2: the host's book - the tiers' bytes noted in its ledger, and its room clamping the grant ----
    {
        NullBackend be;
        saguaro::mem::Ledger books{be};
        lg::HostExpertTier tier;
        std::vector<ex::RamStore::Pair> ranked;
        for (int li = 0; li < L - 1; ++li)
            for (int e = 0; e < NE; ++e) ranked.push_back({(int32_t) li, (int32_t) e});
        std::string err;
        CHECK(tier.open(x, ranked, x.total_bytes() + (uint64_t) ranked.size() * ex::kPage,
                        lg::expert_file_bytes(x.max_blob()), {}, [] { return ~uint64_t{0}; }, 4, err, &books));
        CHECK(err.empty());
        CHECK(tier.ram_count() == (int64_t) ranked.size());
        // (every byte the tiers take is in the ledger under the experts' owner - the store's copies and the cache's)
        const uint64_t noted =
            books.bytes(saguaro::mem::Owner::experts, saguaro::mem::Where::host_pageable, saguaro::mem::kNoDevice);
        CHECK(noted > 0 && noted >= tier.ram_bytes());
        // (a give-way's bytes come back out of the ledger)
        CHECK(tier.give_ram(kSpan) >= kSpan);
        CHECK(books.bytes(saguaro::mem::Owner::experts, saguaro::mem::Where::host_pageable, saguaro::mem::kNoDevice) <
              noted);
    }

    // ---- the host's room: what the conversations leave clamps the grant, the hottest first ----
    {
        lg::HostExpertTier tier;
        std::vector<ex::RamStore::Pair> ranked;   // (in order: (L-2, NE-1) hottest down to (0, 0))
        for (int li = L - 2; li >= 0; --li)
            for (int e = NE - 1; e >= 0; --e) ranked.push_back({(int32_t) li, (int32_t) e});
        std::string err;
        // (a grant bigger than any machine's room, clamped by the room the host says is left: the tiers' own must
        //  and the clamp's 256 MiB margin come off it, and two experts' spans are what is left)
        const uint64_t asked = (256ull << 20) + 100 * kSpan;
        const uint64_t room = (256ull << 20) + lg::expert_file_bytes(x.max_blob()) + 2 * kSpan;
        CHECK(tier.open(x, ranked, asked, lg::expert_file_bytes(x.max_blob()), {}, [] { return ~uint64_t{0}; }, 4, err,
                        nullptr, room));
        CHECK(tier.ram_count() == 2);
        CHECK(tier.source().ram().find(L - 2, NE - 1) != nullptr);
        CHECK(tier.source().ram().find(L - 2, NE - 2) != nullptr);
        CHECK(tier.source().ram().find(0, 0) == nullptr);
        CHECK(tier.ram_bytes() <= 2 * kSpan);
    }

    // ---- unit 3 step 3: the pool's give-way and take-back on the shared residency policy ----
    {
        // (a two-layer, four-expert pool: two slots a layer at the load, a floor of one - the tables the
        //  engine's PoolMover (ling_model.cu) moves, as plain vectors here)
        struct FakeLayer {
            std::vector<int> h_slot, h_owner;
            int n_res = 0, n_res_load = 0;
        };
        std::vector<FakeLayer> fl(2);
        for (auto& l : fl) {
            l.h_slot.assign(4, -1);
            l.h_owner.assign(2, -1);
            l.n_res = l.n_res_load = 2;
        }
        // (the engine's own placement: the hottest two of each layer stand - layer 0: experts 0 and 2,
        //  layer 1: experts 1 and 3)
        fl[0].h_slot[0] = 0, fl[0].h_owner[0] = 0, fl[0].h_slot[2] = 1, fl[0].h_owner[1] = 2;
        fl[1].h_slot[1] = 0, fl[1].h_owner[0] = 1, fl[1].h_slot[3] = 1, fl[1].h_owner[1] = 3;

        // (the policy's facts and usage: the geometry, one card with the pool's four slots, the layer split,
        //  and the profile's counts)
        ex::Facts f;
        f.geo.n_layers = 2;
        f.geo.n_expert = 4;
        f.geo.layer_bytes = {100, 100};
        f.layer_card = {0, 0};
        ex::CardOffer co;
        co.dev = 0;
        co.slot_bytes = {100, 100, 100, 100};
        f.cards.push_back(co);
        ex::Usage u;
        u.n_layers = 2;
        u.n_expert = 4;
        u.saved = {10, 1, 5, 0, 0, 8, 2, 3};
        ex::Residency res(f, u);

        // (the mover: the helpers over the fake tables - drop refuses at the floor, take at the capacity)
        struct PoolMoverFake final : public ex::Mover {
            std::vector<FakeLayer>& fl;
            explicit PoolMoverFake(std::vector<FakeLayer>& f) : fl(f) {}
            bool upload(int64_t l, int64_t e, int card) override {
                if (card == ex::kRamTier) return false;
                FakeLayer& x = fl[(size_t) l];
                if (x.h_slot[(size_t) e] >= 0) return true;
                return lg::pool_take_slot(x.h_slot, x.h_owner, x.n_res, (int) e, 2, x.n_res_load) >= 0;
            }
            bool drop(int64_t l, int64_t e) override {
                FakeLayer& x = fl[(size_t) l];
                return lg::pool_drop_slot(x.h_slot, x.h_owner, x.n_res, (int) e, 1);
            }
            void compute_on_cpu(int64_t, int64_t) override {}
        } mv{fl};

        // (the seeding: the policy's table starts at what stands - the four experts above)
        res.place_at_load(mv);
        CHECK(res.tier(0, 0) == ex::Tier::Vram && res.tier(0, 2) == ex::Tier::Vram);
        CHECK(res.tier(1, 1) == ex::Tier::Vram && res.tier(1, 3) == ex::Tier::Vram);
        CHECK(res.tier(0, 1) == ex::Tier::File && res.tier(1, 2) == ex::Tier::File);

        // (the give-way: the coldest resident goes first - layer 1's expert 3 (count 3), not the top slot's)
        const ex::GiveResult g = res.give_up(0, 100, mv);
        CHECK(g.freed == 100 && g.complete());
        CHECK(g.given.size() == 1 && g.given[0].first == 1 && g.given[0].second == 3);
        CHECK(fl[1].n_res == 1 && fl[1].h_slot[3] == -1 && fl[1].h_owner[0] == 1);
        CHECK(res.tier(1, 3) == ex::Tier::File);

        // (the take-back at a quiet point: the pair goes back in, its slot the one it had)
        const uint64_t taken = res.take_back(0, 100, mv);
        CHECK(taken == 100);
        CHECK(fl[1].n_res == 2 && fl[1].h_slot[3] == 1 && fl[1].h_owner[1] == 3);
        CHECK(res.tier(1, 3) == ex::Tier::Vram);

        // (the floor: a layer at it gives nothing - the ask goes half-served, and says so)
        struct FloorMover final : public ex::Mover {
            std::vector<FakeLayer>& fl;
            explicit FloorMover(std::vector<FakeLayer>& f) : fl(f) {}
            bool upload(int64_t, int64_t, int) override { return false; }
            bool drop(int64_t l, int64_t e) override {
                FakeLayer& x = fl[(size_t) l];
                return lg::pool_drop_slot(x.h_slot, x.h_owner, x.n_res, (int) e, x.n_res);   // (at the floor)
            }
            void compute_on_cpu(int64_t, int64_t) override {}
        } fmv{fl};
        const ex::GiveResult g2 = res.give_up(0, 1000, fmv);
        CHECK(g2.freed == 0 && !g2.complete() && g2.given.empty());

        // (the tables' own rules: a middle slot's expert gives its slot to the top one, and a full table
        //  takes nothing)
        FakeLayer big;
        big.h_slot = {0, 1, 2, 3};
        big.h_owner = {0, 1, 2, 3};
        big.n_res = big.n_res_load = 4;
        CHECK(lg::pool_drop_slot(big.h_slot, big.h_owner, big.n_res, 1, 0));
        CHECK(big.n_res == 3 && big.h_slot[1] == -1 && big.h_slot[3] == 1 && big.h_owner[1] == 3);
        CHECK(big.h_owner[0] == 0 && big.h_owner[2] == 2);
        CHECK(!lg::pool_drop_slot(big.h_slot, big.h_owner, big.n_res, 9, 0));   // (not in a slot)
        CHECK(!lg::pool_drop_slot(big.h_slot, big.h_owner, big.n_res, 0, 3));   // (at the floor)
        CHECK(lg::pool_take_slot(big.h_slot, big.h_owner, big.n_res, 1, 4, 4) == 3);
        CHECK(big.h_slot[1] == 3 && big.h_owner[3] == 1 && big.n_res == 4);
        CHECK(lg::pool_take_slot(big.h_slot, big.h_owner, big.n_res, 1, 4, 4) == -1);   // (already stands)
        FakeLayer full;
        full.h_slot = {0, -1, -1, -1};
        full.h_owner = {0, -1, -1, -1};
        full.n_res = 1;
        CHECK(lg::pool_take_slot(full.h_slot, full.h_owner, full.n_res, 1, 1, 4) == -1);   // (the table is full)
    }

    // ---- PLAN-ling-drive-experts-144 step 1: split_cold_parts - a layer whose cold experts outnumber the
    //      drive cache's slots is served in parts, never refused.  Pure: entries (token, expert), which experts
    //      are cold, the slot count.  Every part's cold experts must fit the slots, every token's entries must
    //      stay in ONE part (so the per-token weighted sum runs in entry order - bit-identical to one call with
    //      every expert in memory), and every entry must be covered exactly once.
    {
        struct TestEntry {
            int t, e;
            float w;
        };
        const auto is_cold_all = [](int) { return true; };
        // (a) the cold fit: one part, every entry.
        {
            std::vector<TestEntry> entries = {{0, 0, 1.f}, {0, 1, 1.f}, {1, 2, 1.f}, {1, 3, 1.f}};
            const auto parts = lg::split_cold_parts(entries, is_cold_all, 16);
            CHECK(parts.size() == 1 && parts[0].size() == 4);
        }
        // (b) the plan's cold counts from a 16-slot cache: 1, 16, 17, 60 and 512.  Each token takes one expert
        //      here, so a part packs up to 16 tokens; what must hold is no part's cold over the slots, every
        //      entry covered once, and every token in exactly one part.
        for (int n_cold : {1, 16, 17, 60, 512}) {
            std::vector<TestEntry> entries;
            for (int i = 0; i < n_cold; ++i) entries.push_back({i, i, 1.f});   // (token i, expert i, all cold)
            const std::vector<char> cold((size_t) n_cold + 1, 1);
            const auto is_cold = [&cold](int e) { return e >= 0 && e < (int) cold.size() && cold[(size_t) e] != 0; };
            const auto parts = lg::split_cold_parts(entries, is_cold, 16);
            std::vector<char> seen(entries.size(), 0);
            std::unordered_map<int, int> tok_part;   // (token -> the part it landed in; -1 once it spans two)
            for (size_t pi = 0; pi < parts.size(); ++pi) {
                CHECK(!parts[pi].empty());
                std::vector<int> part_cold;
                for (size_t idx : parts[pi]) {
                    CHECK(idx < entries.size());
                    CHECK(seen[idx] == 0);
                    seen[idx] = 1;
                    const int e = entries[idx].e;
                    if (is_cold(e) && std::find(part_cold.begin(), part_cold.end(), e) == part_cold.end())
                        part_cold.push_back(e);
                    const auto it = tok_part.find(entries[idx].t);
                    if (it == tok_part.end()) tok_part[entries[idx].t] = (int) pi;
                    else if (it->second != (int) pi) it->second = -1;
                }
                CHECK((int64_t) part_cold.size() <= 16);
            }
            for (size_t i = 0; i < entries.size(); ++i) CHECK(seen[i] == 1);
            for (const auto& kv : tok_part) CHECK(kv.second != -1);
            if (n_cold == 1) CHECK(parts.size() == 1);
            if (n_cold == 16) CHECK(parts.size() == 1);
            if (n_cold == 17) CHECK(parts.size() == 2);
        }
        // (c) a token whose experts straddle the slot boundary stays whole: token 0's {0,1} fills the two-slot
        //      cache, token 1's {0,2} cannot join (its new expert 2 would make three), so it forms the next part.
        {
            std::vector<TestEntry> entries = {{0, 0, 1.f}, {0, 1, 1.f}, {1, 0, 1.f}, {1, 2, 1.f}};
            const std::vector<char> cold(3, 1);
            const auto is_cold = [&cold](int e) { return e >= 0 && e < (int) cold.size() && cold[(size_t) e] != 0; };
            const auto parts = lg::split_cold_parts(entries, is_cold, 2);
            CHECK(parts.size() == 2);
            CHECK(parts[0] == std::vector<size_t>({0, 1}) && parts[1] == std::vector<size_t>({2, 3}));
        }
        // (d) packing: four tokens, two distinct cold experts each, a two-slot cache -> one token per part.
        {
            std::vector<TestEntry> entries;
            for (int t = 0; t < 4; ++t)
                for (int j = 0; j < 2; ++j) entries.push_back({t, t * 2 + j, 1.f});
            const std::vector<char> cold(8, 1);
            const auto is_cold = [&cold](int e) { return e >= 0 && e < (int) cold.size() && cold[(size_t) e] != 0; };
            const auto parts = lg::split_cold_parts(entries, is_cold, 2);
            CHECK(parts.size() == 4);
            for (const auto& p : parts) CHECK(p.size() == 2);
        }
        // (e) no entries: no parts.
        {
            std::vector<TestEntry> entries;
            CHECK(lg::split_cold_parts(entries, is_cold_all, 16).empty());
        }
        // (f) experts the RAM store holds are not cold: they never force a split, however many there are.
        {
            std::vector<TestEntry> entries;
            for (int i = 0; i < 40; ++i) entries.push_back({i, i, 1.f});
            std::vector<char> cold(40, 0);
            for (int i = 0; i < 5; ++i) cold[(size_t) i] = 1;   // (only five cold)
            const auto is_cold = [&cold](int e) { return e >= 0 && e < (int) cold.size() && cold[(size_t) e] != 0; };
            CHECK(lg::split_cold_parts(entries, is_cold, 16).size() == 1);
        }
    }

    // ---- PLAN-ling-drive-experts-144 step 1: the same layer served in parts reads every expert's bytes and is
    //      never refused.  An empty RAM store and a two-slot cache: one acquire of the 8-expert layer is refused
    //      (the figure the RX 9070 XT hit - "needs 8 ... its cache holds 2"), but split_cold_parts + acquire and
    //      release per part - what run_cpu_entries now does - reads all eight.
    {
        lg::HostExpertTier tier;
        std::string err;
        CHECK(tier.open(x, {}, 0, 2 * ex::file_slot_bytes(x), {}, [] { return ~uint64_t{0}; }, 4, err));
        CHECK(tier.cache_slots() == 2);
        {   // (the refusal, kept: a single acquire of more cold experts than the cache holds)
            std::vector<int32_t> all(NE);
            for (int e = 0; e < NE; ++e) all[e] = e;
            ex::Batch b;
            CHECK(!tier.acquire(0, all.data(), NE, b, err));
            CHECK(err.find("cache") != std::string::npos);
        }
        struct TestEntry {
            int t, e;
            float w;
        };
        std::vector<TestEntry> entries;   // (tokens 0..3, two experts each - the layer's eight, all cold)
        for (int t = 0; t < 4; ++t)
            for (int j = 0; j < 2; ++j) entries.push_back({t, t * 2 + j, 1.f});
        const auto is_cold = [&](int e) { return tier.source().ram().find(0, e) == nullptr; };
        const auto parts = lg::split_cold_parts(entries, is_cold, tier.cache_slots());
        CHECK(parts.size() == 4);   // (two cold experts fill the two-slot cache: one token per part)
        int served = 0;
        for (const auto& part : parts) {
            std::vector<int> part_uniq;
            for (size_t idx : part) {
                const int e = entries[idx].e;
                if (std::find(part_uniq.begin(), part_uniq.end(), e) == part_uniq.end()) part_uniq.push_back(e);
            }
            std::vector<int32_t> ids(part_uniq.begin(), part_uniq.end());
            ex::Batch b;
            CHECK(tier.acquire(0, ids.data(), (int64_t) ids.size(), b, err));   // (never refused)
            for (size_t i = 0; i < part_uniq.size(); ++i) {
                expect_expert(c.n_dense_lead, part_uniq[i]);   // (tier layer 0 is the model's first MoE block)
                CHECK(b.blobs[i].p != nullptr);
                CHECK(std::memcmp(b.blobs[i].p, want.data(), kBlob) == 0);
                ++served;
            }
            // (b releases here: its slots free for the next part's reads)
        }
        CHECK(served == NE);
    }

    // ---- PLAN-ling-drive-experts-144 step 2: drive_cache_bytes - the drive's read cache sized by what must
    //      come from the drive.  16 slots stand while RAM and the cards hold every expert; else a share of the
    //      RAM so that the hot ones stay - never under the 16-slot floor, never over the drive's own share, and
    //      never so much that the cache and the store pass the RAM there is (expert_ram_budget gives the store
    //      only what is left).  The plan's figures at a 16 GB card and 16, 32 and 64 GB of RAM.
    {
        const uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
        const uint64_t max_blob = 2 * MiB;          // (a 2 MiB expert, already a whole page-multiple)
        const uint64_t cards = 16 * GiB;            // (the 16 GB card's share of the experts)
        const uint64_t store = 8 * GiB;             // (the store's budget: --ram-cap-gib 8)
        const uint64_t floor16 = lg::expert_file_bytes(max_blob);   // (16 slots)
        // (a) RAM and the cards hold every expert: 16 slots stand, whatever the RAM.
        CHECK(lg::drive_cache_bytes(max_blob, store, cards, 20 * GiB, 16 * GiB) == floor16);
        CHECK(lg::drive_cache_bytes(max_blob, store, cards, 24 * GiB, 64 * GiB) == floor16);
        // (b) a 100 GiB model, the card and the store holding 24 of it: the rest comes from the drive, and the
        //     cache takes the share of the RAM that is left after the 8 GiB spare and the store's own budget.
        const uint64_t all = 100 * GiB, held = cards + store;   // (24 GiB)
        const uint64_t c16 = lg::drive_cache_bytes(max_blob, store, cards, all, 16 * GiB);
        const uint64_t c32 = lg::drive_cache_bytes(max_blob, store, cards, all, 32 * GiB);
        const uint64_t c64 = lg::drive_cache_bytes(max_blob, store, cards, all, 64 * GiB);
        CHECK(c16 == floor16);                                  // (16 GiB of RAM: the spare and store leave no room)
        CHECK(c32 == 16 * GiB);                                 // (32 - 8 - 8 = 16 GiB of room, 8192 slots)
        CHECK(c64 == 48 * GiB);                                 // (64 - 8 - 8 = 48 GiB of room, 24576 slots)
        CHECK(c16 <= c32 && c32 <= c64);                        // (more RAM, no less cache)
        // (c) the cache never passes the drive's own share: a 30 GiB model leaves 6 GiB for the drive, and the
        //     cache stops there however much RAM there is.
        const uint64_t c64_small = lg::drive_cache_bytes(max_blob, store, cards, 30 * GiB, 64 * GiB);
        CHECK(c64_small == 6 * GiB);
        CHECK(c64_small <= 30 * GiB - held);
        // (d) the cache and the store never pass the RAM there is: expert_ram_budget gives the store only what
        //     is left of the free RAM after this cache, so the two together stay within it at every size.
        for (uint64_t free_ram : {16 * GiB, 24 * GiB, 32 * GiB, 48 * GiB, 64 * GiB, 128 * GiB}) {
            const uint64_t cache = lg::drive_cache_bytes(max_blob, store, cards, all, free_ram);
            CHECK(cache <= free_ram);
            CHECK(cache + store <= free_ram);
        }
    }

    // ---- PLAN-ling-drive-experts-144 step 5: the split is transparent.  A layer served in parts - the cold
    //      experts read from a 16-slot cache, each part read, computed and released before the next - gives the
    //      same output, to the bit, as one call with every expert in memory.  Both paths run the compute in
    //      cpu_experts' own shape (out zeroed, each token's weighted rows added in their entries' order - the
    //      out[t] += w down(swiglu(gate x, up x)) of hy4_lane.hpp:139), so what must hold is that the parts hand
    //      it the same expert bytes, the same weights and the same order per token; this mirrors run_cpu_entries'
    //      split (split_cold_parts, per part a compute into a part buffer, that part's token rows copied out).
    //      The plan's cold counts from a 16-slot cache: 1, 16, 17, 60 and 512.  (The engine's compute itself is
    //      not linked here - this test stays no-GPU, no-engine, as its header says - but the parts' output can
    //      only differ from one call's if a token's entries are split, reordered or dropped, and that is what
    //      this checks, byte for byte, at every count.)
    {
        const int E = 6;   // (the output's width per token)
        struct TE {
            int t, e;
            float w;
        };
        // (a deterministic stand-in for an expert's tensor bytes and a token's input row: the kernel reads both,
        //  so a wrong expert's bytes or a reordered sum changes the output)
        const auto wbytes = [](int e, int j) { return (float) (((e * 131 + j * 17) % 251) - 125) / 125.0f; };
        const auto xrow = [](int t, int j) { return (float) ((t * 37 + j * 11) % 23) / 23.0f - 0.5f; };
        // (cpu_experts' shape: out[t] += w * (the expert's contribution at x[t]), added in the entries' order)
        const auto compute = [&](const std::vector<TE>& ents, std::vector<float>& out) {
            std::fill(out.begin(), out.end(), 0.0f);
            for (const auto& ce : ents)
                for (int j = 0; j < E; ++j)
                    out[(size_t) ce.t * E + (size_t) j] += ce.w * wbytes(ce.e, j) * xrow(ce.t, j);
        };
        for (int n_cold : {1, 16, 17, 60, 512}) {
            const int T = n_cold + 5;   // (every cold expert 0..n_cold-1 is routed to at least once)
            std::vector<TE> entries;
            for (int t = 0; t < T; ++t) {
                entries.push_back({t, t % n_cold, 0.7f});          // (a cold expert - read from the cache)
                entries.push_back({t, n_cold + t % 3, 0.3f});      // (a RAM-resident expert - never cold)
            }
            const auto is_cold = [n_cold](int e) { return e < n_cold; };
            // (a) one call with every expert in memory.
            std::vector<float> out_all((size_t) T * E, 0.0f);
            compute(entries, out_all);
            // (b) served in parts from a 16-slot cache: split, per part compute, that part's token rows copied.
            const auto parts = lg::split_cold_parts(entries, is_cold, 16);
            std::vector<float> out_parts((size_t) T * E, 0.0f);
            std::vector<char> seen(entries.size(), 0);
            std::unordered_map<int, int> tok_part;   // (token -> the part it landed in; -1 once it spans two)
            for (size_t pi = 0; pi < parts.size(); ++pi) {
                std::vector<TE> part_entries;
                std::vector<int> part_toks, part_cold;
                for (size_t idx : parts[pi]) {
                    CHECK(seen[idx] == 0);
                    seen[idx] = 1;
                    part_entries.push_back(entries[idx]);
                    const int e = entries[idx].e;
                    if (is_cold(e) && std::find(part_cold.begin(), part_cold.end(), e) == part_cold.end())
                        part_cold.push_back(e);
                    if (std::find(part_toks.begin(), part_toks.end(), entries[idx].t) == part_toks.end())
                        part_toks.push_back(entries[idx].t);
                    const auto tp = tok_part.find(entries[idx].t);
                    if (tp == tok_part.end()) tok_part[entries[idx].t] = (int) pi;
                    else if (tp->second != (int) pi) tp->second = -1;
                }
                CHECK((int64_t) part_cold.size() <= 16);   // (the part's cold experts fit the cache's slots)
                std::vector<float> part_out((size_t) T * E, 0.0f);
                compute(part_entries, part_out);
                for (int t : part_toks)   // (this part's token rows into the output, the rest still zero)
                    std::copy(part_out.begin() + (size_t) t * E, part_out.begin() + (size_t) (t + 1) * E,
                              out_parts.begin() + (size_t) t * E);
            }
            for (size_t i = 0; i < entries.size(); ++i) CHECK(seen[i] == 1);   // (every entry served exactly once)
            for (const auto& kv : tok_part) CHECK(kv.second != -1);            // (every token in one part)
            if (n_cold > 16) CHECK(parts.size() > 1);   // (the cold outgrew the cache: it really was split)
            CHECK(out_all == out_parts);                // (the same output, to the bit)
        }
    }

    std::fprintf(stderr, "ling_expert_tier_test: %d checks, %d failed\n", checks, failures);
    fs::remove_all(dir);
    return failures ? 1 : 0;
}