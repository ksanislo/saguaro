// models/ik2/tests/ik2_host_test.cpp - the family over the synthetic model (tests/ik2_synth_model.hpp): the geometry, the
// declared parts against the engine's sizes, the visits' addresses inside the parts, the placement, the refusals. No GPU.
#include "../../../app/model_host/host_plan.hpp"
#include "../../../app/model_host/host_ram.hpp"
#include "../../../tests/ik2_synth_model.hpp"
#include "ik2/ik2_model.hpp"
#include "ik2/ik2_tower.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>

using namespace saguaro::model;
namespace fam = saguaro::model::ik2;

static int g_fail = 0, g_checks = 0;
static void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fail, std::printf("FAIL: %s\n", what);
}
static bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// every visit's rows, histories and verify-window records inside their parts, none overlapping, all of the parts used
static void check_views(const fam::Geometry& g, const ModelSpec& s, int tp, int64_t ctx, int64_t cells) {
    std::vector<std::vector<uint8_t>> mem;
    std::vector<PartView> pv;
    for (const StatePart& p : s.state) {
        mem.emplace_back((size_t) (p.fixed_bytes + p.bytes_per_cell * (uint64_t) cells));
        PartView v;
        v.vram = {mem.back().data(), mem.back().size(), p.bytes_per_cell ? cells : 0, p.dev};
        pv.push_back(v);
    }
    std::string err;
    KvView kv{pv};
    const auto st = fam::visit_states(g, tp, ctx, kv, cells, err);
    expect(st.size() == (size_t) g.c.n_visit * tp, "a visit state per member and visit");
    if (st.size() != (size_t) g.c.n_visit * tp) return;
    const size_t KD = (size_t) (g.c.KV / tp) * g.c.D, row = KD * (size_t) fam::kv_value_bytes();
    const size_t cc[4] = {KD, KD, (size_t) g.c.C, (size_t) g.c.C};
    for (int m = 0; m < tp; ++m) {
        std::set<std::pair<uint8_t*, size_t>> spans;
        size_t total = 0, part_bytes = 0;
        int full = 0;
        // the four parts the visits' state is laid into (draft_meta is the family's, not the visits')
        for (int i = 0; i < fam::kPartsPerMember - 1; ++i) part_bytes += mem[(size_t) (m * fam::kPartsPerMember + i)].size();
        const StatePart& kp = s.state[(size_t) (m * fam::kPartsPerMember)];
        uint8_t* base = mem[(size_t) (m * fam::kPartsPerMember)].data();
        for (int v = 0; v < g.c.n_visit; ++v) {
            const auto& x = st[(size_t) (m * g.c.n_visit + v)];
            if (!g.sliding(v)) {   // the runtime's rule: run b at b x cells x bytes_per_cell / blocks
                const size_t run = (size_t) cells * (kp.bytes_per_cell / (uint64_t) kp.blocks);
                expect(x.k == base + (size_t) (2 * full) * run && x.v == base + (size_t) (2 * full + 1) * run, "a full visit's runs");
                expect(x.cap == cells, "a full visit's positions");
                ++full;
            } else expect(x.cap == fam::ring_rows(g, ctx), "a sliding visit's ring");
            const std::pair<void*, size_t> a[] = {{x.k, x.cap * row}, {x.v, x.cap * row}, {x.h_k, 12 * KD}, {x.h_v, 12 * KD},
                                                  {x.h_attn, 12 * (size_t) g.c.C}, {x.h_mlp, 12 * (size_t) g.c.C}};
            for (const auto& [p, n] : a) spans.insert({(uint8_t*) p, n}), total += n;
            // the verify window's records (ik2_host.hpp's VisitState): rec_old ([3][C']) then rec_x ([kBlock][C']) a conv
            for (int i = 0; i < 4; ++i) {
                const std::pair<void*, size_t> rc[] = {{x.rec_old[i], fam::kDraftRecOld * cc[i] * 4},
                                                       {x.rec_x[i], fam::kDraftRecX * cc[i] * 4}};
                for (const auto& [p, n] : rc) {
                    expect(p != nullptr, "the verify window's records are laid out");
                    spans.insert({(uint8_t*) p, n}), total += n;
                }
            }
        }
        expect(spans.size() == (size_t) g.c.n_visit * 14 && total == part_bytes, "the visits use every byte of the parts");
        bool apart = true;
        const uint8_t* end = nullptr;
        for (const auto& [p, n] : spans) apart = apart && (!end || p >= end), end = p + n;
        expect(apart, "no two pieces overlap");
    }
    expect(fam::visit_states(g, tp, ctx, kv, cells + 1, err).empty() && has(err, "positions"), "a call past the region is refused");
    // (ik2-kvstream-144) a split is the K/V window: accepted - the host tier's rows ride with the visit (hk / hv),
    // the card's pointer sits split rows before its run (pointer + q * row is position q for every q); a window
    // without its host tier is refused, and so is a window under a pair (the window is one card's)
    pv[0].split = 1;
    err.clear();
    expect(fam::visit_states(g, tp, ctx, KvView{pv}, 1, err).empty() && has(err, tp == 1 ? "host tier" : "one card"),
           "a window without its host tier is refused");
    if (tp == 1) {
        const int64_t hcells = 8, split = 3;
        const StatePart& kp0 = s.state[0];
        std::vector<uint8_t> hmem((size_t) kp0.bytes_per_cell * (uint64_t) hcells);
        pv[0].split = split;
        pv[0].host = {hmem.data(), hmem.size(), hcells, -1};
        err.clear();
        const auto wst = fam::visit_states(g, tp, ctx, KvView{pv}, split + cells, err);
        expect(wst.size() == (size_t) g.c.n_visit && err.empty(), "the windowed visits are laid out");
        int full = 0;
        for (int v = 0; v < g.c.n_visit && !wst.empty(); ++v) {
            const auto& x = wst[(size_t) v];
            if (!g.sliding(v)) {
                const uint8_t* base = mem[0].data();
                expect(x.cap == (int) (split + cells) && x.split == (int) split, "the window's cap and split");
                expect((const uint8_t*) x.k == base + (size_t) ((int64_t) (2 * full) * cells - split) * (int64_t) row,
                       "the window's card pointer sits split rows before its run");
                expect((const uint8_t*) x.v == (const uint8_t*) x.k + (size_t) cells * row, "the window's V run");
                expect((const uint8_t*) x.hk == hmem.data() + (size_t) (2 * full) * hcells * row, "the window's host K run");
                expect((const uint8_t*) x.hv == (const uint8_t*) x.hk + (size_t) hcells * row, "the window's host V run");
                ++full;
            } else expect(x.split == 0 && x.hk == nullptr, "a sliding visit has no window");
        }
        pv[0].split = 0, pv[0].host = {};
    } else {
        err.clear();
        expect(fam::visit_states(g, tp, ctx, KvView{pv}, 1, err).empty() && has(err, "one card"), "a window under a pair is refused");
    }
    pv[3].vram.dev = 7;   // (draft_rec: a part the visits' records live in, on another card)
    err.clear();
    expect(fam::visit_states(g, tp, ctx, KvView{pv}, 1, err).empty() && has(err, "card"), "a part on another card is refused");
    pv[3].vram.dev = 0;
}

static uint64_t plenty() { return uint64_t(1) << 40; }   // (not the machine's own: it may be busy)

// the experts in RAM: each one's bytes are the file's, in the slot's order; too little RAM is said, not taken
static void check_experts(const std::string& path, const fam::Geometry& g) {
    std::string err;
    saguaro::app::HostRam ram(saguaro::mem::PlanResult{});   // (before the experts: they go first)
    fam::HostExperts h;
    const bool opened = h.open(path, g, err, plenty, ram.book.ledger);
    expect(opened, err.c_str());
    if ((int) h.layers().size() != g.c.n_layer) return expect(false, "a layer each");
    auto src = saguaro::artifact::GgufSource::create(path, err);
    bool same = true, pages = true;
    uint64_t bytes = 0;
    for (int l = 0; l < g.c.n_layer; ++l) {
        const auto& x = h.layers()[(size_t) l];
        pages = pages && (uintptr_t) x.base % 4096 == 0 && x.stride % 4096 == 0 && x.stride >= x.bytes;
        size_t at = 0;
        for (const char* role : {"gate_up", "down"})
            for (const auto& t : src->tensors()) {
                if (t.name != "blk." + std::to_string(l) + ".ffn_" + role + "_exps.weight") continue;
                const size_t one = (size_t) fam::tensor_bytes(t) / g.c.E;
                saguaro::artifact::MappedView v;
                expect(src->map(t, v), "the reader maps the tensor");
                for (int e = 0; e < g.c.E; ++e)
                    same = same && !std::memcmp(x.base + (size_t) e * x.stride + at, v.at((size_t) e * one), one);
                at += one;
            }
        expect(at == x.bytes, "an expert's bytes are its tensors' parts");
        bytes += x.bytes * (size_t) g.c.E;
    }
    expect(same, "every expert's bytes are the file's");
    expect(pages, "the layers start on whole pages");
    expect(bytes == g.expert_bytes, "all the experts");
    uint64_t held = 0;
    for (const auto& x : h.layers()) held += (uint64_t) x.stride * (uint64_t) g.c.E;
    expect(ram.experts() == held, "the host's ledger has them");
    fam::HostExperts tight;
    expect(!tight.open(path, g, err, [] { return uint64_t(1000); }) && has(err, "GiB of RAM"), "too little RAM is refused by name");

    // free RAM that cannot be read: the careful size, and the refusal says so
    maya::platform::RamProbePaths nothing;
    nothing.meminfo = "/nonexistent/meminfo";
    saguaro::experts::ExpertLayout x;
    expect(fam::expert_layout(path, g, x, err) && fam::HostExperts::fits(x, err, nullptr, nothing), "unknown RAM: a small model fits the careful size");
    x.n_expert = (decltype(x.n_expert)) ((3ull << 30) / 4096);
    err.clear();
    expect(!fam::HostExperts::fits(x, err, nullptr, nothing) && has(err, "4.0 GiB are assumed") && has(err, "unknown"), "unknown RAM is not unlimited, and is said");
}

// expert (l, e)'s bytes as the file holds them: its gate_up slice then its down slice, in the slot's order
// (the same reading check_experts does against the store)
static std::vector<uint8_t> file_expert(const std::string& path, const fam::Geometry& g, int l, int e, std::string& err) {
    std::vector<uint8_t> out;
    auto src = saguaro::artifact::GgufSource::create(path, err);
    if (!src) return out;
    for (const char* role : {"gate_up", "down"})
        for (const auto& t : src->tensors()) {
            if (t.name != "blk." + std::to_string(l) + ".ffn_" + role + "_exps.weight") continue;
            const size_t one = (size_t) fam::tensor_bytes(t) / g.c.E;
            saguaro::artifact::MappedView v;
            if (!src->map(t, v)) return out;
            const uint8_t* p = v.at((size_t) e * one);
            out.insert(out.end(), p, p + one);
        }
    return out;
}

// (ik2-drive) SAGUARO_IK2_HOST_DRIVE: a load whose experts do not fit the RAM starts with the rest from the drive.
// The store takes what the RAM and the grant hold; table() says where every standing copy is, null where gone; miss()
// reads a gone one from the pack file; a give-way returns the store's RAM (never an expert a reader holds); a take-back
// reads what went back in again; a read that fails ends the answer with the error, never with wrong numbers.
static void check_drive(const std::string& path, const fam::Geometry& g) {
    std::string err;
    const std::string drv = path + ".drive";
    std::filesystem::copy_file(path, drv, std::filesystem::copy_options::overwrite_existing);

    // (ik2-drive step 3) the plan books what is really held: with the switch on a smaller grant is a plan and the
    // staging is booked beside the store; with it off, as before this unit
    ModelConfig bcfg;
    bcfg.pack = path, bcfg.max_context = 4096, bcfg.devices = {0};
    ::setenv("SAGUARO_IK2_HOST_DRIVE", "1", 1);
    const ModelSpec bs = fam::describe(g, bcfg);
    expect(bs.placement && !bs.placement->expert_ram_must, "the switch on: a grant under everything is still a plan");
    expect(bs.placement && bs.placement->expert_file_bytes == fam::drive_cache_bytes(g.expert_max),
           "the switch on: the drive's staging is booked beside the store");
    ::unsetenv("SAGUARO_IK2_HOST_DRIVE");
    const ModelSpec bs0 = fam::describe(g, bcfg);
    expect(bs0.placement && bs0.placement->expert_ram_must && bs0.placement->expert_file_bytes == 0,
           "the switch off: the whole store is required and nothing is booked for the drive");

    // a store with a grant past everything: every expert stands, table() full
    {
        fam::HostExperts h;
        expect(h.open(drv, g, err, plenty, nullptr, true, g.expert_bytes * 2), err.c_str());
        const size_t n = (size_t) g.c.n_layer * g.c.E;
        expect(h.table().size() == n, "the table covers every expert");
        bool all = true;
        for (const uint8_t* p : h.table()) all = all && p != nullptr;
        expect(all && h.note().empty(), "a grant past everything: every expert stands, nothing stayed on the drive");

        // give RAM away, then use a given expert: the bytes that arrive are the file's, and the page that went back
        // reads zero - so the answer came from the drive's re-read, not from a page that still held the bytes
        const int l = 0, e = 0;
        const uint8_t* old = h.table()[(size_t) (l * g.c.E + e)];
        const std::vector<uint8_t> want = file_expert(drv, g, l, e, err);
        expect(!want.empty() && !std::memcmp(old, want.data(), want.size()), "a standing copy is the file's");
        const uint64_t total = (uint64_t) h.ram_held();
        const uint64_t got = h.give_ram(uint64_t(1) << 40);
        expect(got > 0 && got <= total, "the give-way returned the store's RAM");
        expect(h.table()[(size_t) (l * g.c.E + e)] == nullptr, "a given expert's place is gone from the table");
        bool zero = true;
        for (size_t i = 0; i < want.size(); ++i) zero = zero && old[i] == 0;
        expect(zero, "the page that went back reads zero (the re-read below is what answers, not it)");
        const uint8_t* out = nullptr;
        expect(h.miss(l, e, &out, err) && out && !std::memcmp(out, want.data(), want.size()),
               "a given expert read again is the file's");

        // a take-back reads what went back in again, hottest first
        const uint64_t tb = h.take_back_ram(g.expert_bytes, err);
        expect(tb > 0 && err.empty(), "the take-back took bytes");
        expect(h.ram_held() > 0, "what the take-back took is held again");
        bool some = false;
        for (const uint8_t* p : h.table()) some = some || p != nullptr;
        expect(some, "a taken-back expert stands again in the table");
        const uint8_t* out2 = nullptr;
        expect(h.miss(l, e, &out2, err) && out2 && !std::memcmp(out2, want.data(), want.size()),
               "a taken-back expert answers from RAM, the file's bytes");
    }

    // a give while a copy runs: an expert a reader holds is never given - the copy still reads it, and only once the
    // reader is gone does the next give-way return it
    {
        fam::HostExperts h;
        expect(h.open(drv, g, err, plenty, nullptr, true, g.expert_bytes * 2), err.c_str());
        const int l = 0, e = 0;
        const uint8_t* old = h.table()[(size_t) (l * g.c.E + e)];
        const std::vector<uint8_t> want = file_expert(drv, g, l, e, err);
        const uint8_t* run = nullptr;
        expect(h.miss(l, e, &run, err), "a copy under way reads a standing expert");   // (the hold: as a copy in flight)
        const uint64_t total = (uint64_t) h.ram_held();
        const uint64_t got = h.give_ram(uint64_t(1) << 40);
        expect(got < total, "the expert a reader holds is not given: less came back than the store held");
        expect(run && !std::memcmp(run, want.data(), want.size()), "the running copy still reads the file's bytes");
        expect(h.table()[(size_t) (l * g.c.E + e)] == nullptr, "a held expert is gone from the table for new readers");
        // (the reader's hold ends with the next miss; the place then goes with the next give-way)
        const uint8_t* next = nullptr;
        expect(h.miss(0, 1, &next, err), "the next expert reads (the held one's hold ends here)");
        const uint64_t got2 = h.give_ram(uint64_t(1) << 40);
        expect(got2 > 0, "once the reader is gone the held expert is given");
        bool zero = true;
        for (size_t i = 0; i < want.size(); ++i) zero = zero && old[i] == 0;
        expect(zero, "the held expert's page goes back once nothing reads it");
    }

    // a load whose experts do not fit the RAM: the store takes what the grant holds, the rest stays on the drive
    {
        fam::HostExperts h;
        expect(h.open(drv, g, err, plenty, nullptr, true, g.expert_bytes / 4), err.c_str());
        size_t standing = 0, gone = 0;
        for (const uint8_t* p : h.table()) p ? ++standing : ++gone;
        expect(standing > 0 && gone > 0, "a grant under everything: some stand, some stay on the drive");
        expect(!h.note().empty(), "the store says what stayed on the drive");
        // a gone expert reads from the pack file, its bytes the file's
        int gl = -1, ge = -1;
        for (size_t i = 0; i < h.table().size(); ++i)
            if (!h.table()[i]) { gl = (int) (i / g.c.E), ge = (int) (i % g.c.E); break; }
        const std::vector<uint8_t> want = file_expert(drv, g, gl, ge, err);
        const uint8_t* out = nullptr;
        expect(h.miss(gl, ge, &out, err) && out && !std::memcmp(out, want.data(), want.size()),
               "a gone expert read from the drive is the file's");
        expect(h.cache_held() > 0, "the drive's reads land in staging the plan books");
    }

    // a read that fails: the pack file ends under the store, and a gone expert's read ends with the error
    {
        const std::string brk = path + ".drivebreak";
        std::filesystem::copy_file(path, brk, std::filesystem::copy_options::overwrite_existing);
        fam::HostExperts h;
        expect(h.open(brk, g, err, plenty, nullptr, true, g.expert_bytes / 4), err.c_str());
        int gl = -1, ge = -1;
        for (size_t i = 0; i < h.table().size(); ++i)
            if (!h.table()[i]) { gl = (int) (i / g.c.E), ge = (int) (i % g.c.E); break; }
        expect(gl >= 0, "a gone expert to read");
        std::filesystem::resize_file(brk, 0);   // (the file ends: the read below cannot bring the bytes)
        const uint8_t* out = nullptr;
        err.clear();
        expect(!h.miss(gl, ge, &out, err) && !err.empty(), "a failing drive read ends with the error, not with bytes");
        std::filesystem::remove(brk);
    }

    std::filesystem::remove(drv);
}

// a failed open keeps nothing of itself or of an earlier one; the RAM is asked before the card is touched
static void check_failed_open(const std::string& path, const fam::Geometry& g) {
    std::string err;
    fam::HostExperts h;
    expect(h.open(path, g, err, plenty) && !h.layers().empty(), "a first open");
    int asked = 0;
    expect(!h.open(path, g, err, [&] { return asked++ ? 0 : uint64_t(1) << 40; }), "the RAM goes while they load");
    expect(asked > 1 && h.layers().empty(), "no layer of the memory given back is left");
    expect(h.open(path, g, err, plenty) && (int) h.layers().size() == g.c.n_layer, "opened again");

    ModelConfig cfg;
    cfg.pack = path, cfg.max_context = 4096, cfg.devices = {0};
    const ModelSpec s = fam::describe(g, cfg);
    const auto none = [] { return uint64_t(1000); };
    expect(fam::ram_for_experts(cfg, g, s, err, none), "no plan: asked at the load");
    cfg.cache_slots = {12};
    expect(fam::ram_for_experts(cfg, g, s, err, none), "every expert on the card: no RAM asked");
    cfg.cache_slots = {11};
    err.clear();
    expect(!fam::ram_for_experts(cfg, g, s, err, none) && has(err, "GiB of RAM"), "one off the card and no RAM: refused");
    expect(fam::ram_for_experts(cfg, g, s, err, [] { return uint64_t(1) << 40; }), "with RAM: taken");
    cfg.expert_ram_bytes = (int64_t) s.placement->expert_ram_bytes - 1;
    expect(!fam::ram_for_experts(cfg, g, s, err, [] { return uint64_t(1) << 40; }) && has(err, "the plan has"), "a grant that is short: refused before the card");
}

// what a load holds beside weights and cache is in the plan
static void check_buffers(const std::string& path, const fam::Geometry& g) {
    ::unsetenv("SAGUARO_IK2_STAGE"), ::unsetenv("SAGUARO_IK2_ROOM_MB");
    ModelConfig cfg;
    cfg.pack = path, cfg.max_context = 4096, cfg.devices = {0};
    const DevicePlace d = fam::describe(g, cfg).placement->devices[0];
    // one expert: 12288 values, 6912 bytes as NVFP4 (layers 0 - 2), 13056 as Q8_0 (layer 3)
    expect(g.layer_expert == std::vector<uint64_t>({6912, 6912, 6912, 13056}), "an expert's bytes a layer");
    const uint64_t rest = ((uint64_t) fam::kRoomMb << 20) + 32 * 12, K = (uint64_t) g.c.K, mib2 = 2ull << 20;
    expect(d.cache_stream_bytes == rest + mib2 + K * (13056 + 8), "a looped core: one stage, of its largest expert");
    fam::Geometry flat = g;
    flat.c.n_pass = 1;
    expect(fam::offload_bytes(flat) == rest + 2 * mib2 + K * (6912 + 13056 + 16), "no loop: a stage a size");
    ::setenv("SAGUARO_IK2_STAGE", "64", 1);
    expect(fam::offload_bytes(g) == rest + mib2 + 64 * (13056 + 8), "a wider stage by hand");
    ::unsetenv("SAGUARO_IK2_STAGE");
    expect(d.host_bytes >= 56ull * 2048 * K + 2048 * 4 * 64, "the pinned staging of a chunk");
    // (ik2-booking-144) the relative states' stream (W.rr) is all a wider d_rel adds: the dead FP16 decode term
    // (dense16, a layer's products' FP16 copy) is out of the booking - the host keeps the dense weights as the
    // GGUF's blocks on every path (ik2_main.cu:13140 / :13213) - and the gu32 here is the lg floor's, so the
    // delta is the rr term exactly
    fam::Geometry wide = g;
    wide.c.d_rel += 64;
    const uint64_t T = 2048, H = (uint64_t) g.c.H, C = (uint64_t) g.c.C;
    expect(fam::work_bytes(wide, 4096, 1) == fam::work_bytes(g, 4096, 1) + 4 * T * H * 64, "the relative states' stream counts, and no dead FP16 decode term");
    expect(fam::work_bytes(g, 4096, 1, true) > fam::work_bytes(g, 4096, 1) + 4 * T * C, "Pascal's upcasts count");
    // ... in the plan too, on every card not known to be newer (at a context where the list is over the engine's reserve)
    cfg.max_context = 1 << 20;
    cfg.topology.devices.resize(1);
    cfg.topology.devices[0].vram_bytes = 1ull << 40;
    fam::Geometry tall = g;
    tall.c.H = 64;
    const uint64_t unknown = fam::describe(tall, cfg).placement->devices[0].work_bytes;
    cfg.topology.devices[0].cc_major = 7;
    const uint64_t t4 = fam::describe(tall, cfg).placement->devices[0].work_bytes;
    expect(t4 == fam::work_bytes(tall, 1 << 20, 1) && unknown == fam::work_bytes(tall, 1 << 20, 1, true), "an unknown card is planned as Pascal");
}

// (ik2-booking-144) the work buffers booked are the work buffers the engine allocates, term for term: this
// transcribes ik2_main.cu's loop (:14246-14380) and tp_init's slots (:9959-9976) for the path the host runs -
// hosted (no layer-major pass, T_sup 0), the grouped batch prefill's path off (the cards the host runs take it:
// g_grp false below sm_80 on NVIDIA and on HIP, :12876 / :12502, so W.ex16 / W.w16 stand), f16 K/V, no window -
// and the plan must EQUAL it: no term books memory nobody allocates there (the dead dense16 and the older
// SAGUARO_IK2_TP / _EP modes' W.tp_h / W.xq16_sup are out; the pair's tp_init slots are in).
static uint64_t engine_work(const fam::Geometry& g, int64_t ctx, int tp) {
    const auto& c = g.c;
    const uint64_t T = (uint64_t) g.chunk, C = c.C, E = c.E;
    const uint64_t H = c.H / tp, KV = c.KV / tp, F = c.F / tp, HD = H * c.D, KD = KV * c.D, R = H * (uint64_t) c.d_rel;
    const uint64_t S = T * c.K;
    const uint64_t lg = std::max((uint64_t) (8 * H * (uint64_t) ctx + 8 * H * 128 * 130), (uint64_t) (64 << 20));
    const uint64_t gu32 = 4 * std::max({2 * S * F, T * (2 * HD + 2 * KD + R + H + 8 * KV), T * 2 * F, (lg + 1) / 2});
    const uint64_t G = E + S / 8, rg = std::min((uint64_t) (96 * c.K), T);
    uint64_t b = 4 * (7 * T * C + 3 * T * HD + 4 * T * KD + T * R + T * H + 8 * T * KV)   // h r tmp xq xk xv xf32; q gate o; kk vv kconv vconv; rr; sink; dyn
                 + 4 * lg + 4 * ((c.n_layer / c.block + 1) * T * C)                       // lg; the blocks' residuals
                 + 4 * (512 * H * (uint64_t) std::max(c.extent, c.extent_swa))            // the relative bias (kRelbRows)
                 + gu32                                                                   // gu32 (qkv, lg16 alias it)
                 + 4 * (S * C + 4 * S + T * E + 16ull * c.n_rows)                         // y32; wtr sg su wt; rlog; the head's logits
                 + 2 * (T * (std::max(C, HD) + 5 * C) + 2 * F * C + S * F)                // x16 xk16 xv16 limbs ex16; w16; h16
                 + 4 * (5 * S + 2 * T) + 8 * S                                            // gidx inv route_d blob tok; pos; argmax_d
                 + 76 * G + 76 * (E + rg / 8) + 16 * rg                                   // the groups' tables; rg_d
                 + 4 * 8192 + 4 * (2 + 2 * 4096) + 4 * (((uint64_t) c.n_vocab + 8191) / 8192 * 1024);   // pack_d; cand_d; cand_part
    if (c.n_pass > 1) {
        const uint64_t core = (uint64_t) (c.core1 - c.core0), rank = (uint64_t) c.rank;
        b += 4 * (T * C * (10 + core / (uint64_t) c.block) + 4 * core * C + 3 * T * (3 * rank + 2));   // the loop's banks, messages and gates
    }
    if (tp > 1) b += 2 * (uint64_t) (tp - 1) * T * C * 4 + 8 * C;                         // tp_init: the receive slots, the send slots' two [C]
    return b;
}

static void check_work_buffers(const fam::Geometry& g) {
    ::unsetenv("SAGUARO_IK2_KV");   // the engine's loop books no FP8 rows on the fused path the host runs
    for (int64_t ctx : {4096, 81920}) {
        const uint64_t wb1 = fam::work_bytes(g, ctx, 1), e1 = engine_work(g, ctx, 1);
        expect(wb1 == e1, "one card: the plan books exactly what the engine allocates");
        if (wb1 != e1) std::printf("  ctx %lld: plan %llu, engine %llu\n", (long long) ctx, (unsigned long long) wb1, (unsigned long long) e1);
    }
    fam::Geometry g2 = g;
    g2.c.H = 16;   // (the pair's heads split in whole 128-value rows, as main() checks)
    for (int64_t ctx : {4096, 81920}) {
        const uint64_t wb2 = fam::work_bytes(g2, ctx, 2), e2 = engine_work(g2, ctx, 2);
        expect(wb2 == e2, "a pair: the plan books exactly what the engine allocates (tp_init's slots included)");
        if (wb2 != e2) std::printf("  ctx %lld: plan %llu, engine %llu\n", (long long) ctx, (unsigned long long) wb2, (unsigned long long) e2);
    }
    // (ik2-booking-144) the FP8 term is the non-fused path's: SAGUARO_IK2_KV=fp8 unpacks the KV rows for cuBLAS
    // (kv_k16 / kv_v16, ik2_main.cu:14364), 4 bytes a value over the 32768 rows the engine unpacks; the fused
    // attention the host runs does not read them, so the plan books nothing for f16 (the default) and exactly the
    // unpacked rows for fp8 - the tiles the grouped path does not allocate (W.ex16 [T][C], W.w16 [2F][C], FP16)
    // are booked here as the !grp path's are, the cards the host runs all taking it
    const uint64_t f16w = fam::work_bytes(g, 4096, 1);
    ::setenv("SAGUARO_IK2_KV", "fp8", 1);
    const uint64_t fp8w = fam::work_bytes(g, 4096, 1);
    ::unsetenv("SAGUARO_IK2_KV");
    expect(fp8w == f16w + 4 * (uint64_t) std::min<int64_t>(4096, 32768) * (uint64_t) g.c.KV * g.c.D,
           "the FP8 unpack term counts on the non-fused path, and only there");
}

// (ik2-booking-144 step 3) the demand the family's auto-chunk rule weighs against the card: the weights, the K/V at
// the chunk, the work buffers' growth past the base chunk, the other conversations' rings, the engine's reserve and
// its half-GiB spare (auto_chunk's own figure).  Mirrored here to set a card's VRAM at a chunk's demand and check
// the rule's order and bounds; the byte figures themselves are pinned by the work buffers' equality above and, for
// the K/V, by its agreement with the declared parts below.
static uint64_t auto_demand(const fam::Geometry& g, const ModelConfig& cfg, int64_t ctx, int c2) {
    const int64_t window = fam::window_cells(cfg, ctx);
    const int base = g.chunk;
    const uint64_t work0 = fam::work_bytes(g, ctx, 1, true, window);
    fam::Geometry gg = g;
    gg.chunk = c2;
    const uint64_t work1 = fam::work_bytes(gg, ctx, 1, true, window);
    uint64_t slide_vis = 0;
    for (int l = 0; l < g.c.n_layer; ++l)
        if (g.c.sliding[(size_t) l]) slide_vis += (l >= g.c.core0 && l < g.c.core1) ? (uint64_t) g.c.n_pass : 1;
    const uint64_t kv_row = (uint64_t) g.c.KV * g.c.D * (uint64_t) std::max(1, fam::kv_value_bytes()) * 2;
    const uint64_t others = cfg.parallel > 1 ? (uint64_t) (cfg.parallel - 1) : 0;
    const uint64_t ring1 = (uint64_t) std::min<int64_t>(ctx, g.c.window + c2) - (uint64_t) std::min<int64_t>(ctx, g.c.window + base);
    return g.dense_bytes + g.expert_bytes + fam::kv_cache_bytes(g, ctx, c2) + fam::kReserve +
           (work1 - work0) + others * slide_vis * ring1 * kv_row + (1ull << 29);
}

static void check_auto_chunk(const fam::Geometry& g, const ModelSpec& s) {
    // the K/V figure is the declared K/V: every full visit's rows at the context and every sliding visit's at the
    // ring, K and V, the value's bytes - the two parts describe declares (no window), computed a different way
    const int64_t ctx = 4096;
    expect(fam::kv_cache_bytes(g, ctx, g.chunk) == s.state[0].bytes_per_cell * (uint64_t) ctx + s.state[1].fixed_bytes,
           "the K/V figure is the declared parts'");
    ModelConfig cfg;
    cfg.pack = "x", cfg.max_context = ctx, cfg.devices = {0};
    auto card = [&](uint64_t vram, int cc = 6, int cards = 1, int parallel = 1) {
        ModelConfig c = cfg;
        c.topology.devices.resize((size_t) cards);
        for (auto& d : c.topology.devices) { d.cc_major = cc; d.vram_bytes = vram; }
        c.parallel = parallel;
        return c;
    };
    // the gate: --chunk given is honoured; more than one card, an unknown card, a card not pre-Volta, or no VRAM
    // figure keep the base chunk (the engine's gate: one GPU, no tensor parallel, Pascal - ik2_main.cu:13215)
    expect(fam::auto_chunk(8192, g, card(1ull << 40)) == 8192, "an explicit --chunk is honoured");
    expect(fam::auto_chunk(100, g, card(1ull << 40)) == 100, "an explicit --chunk below the base is honoured (set_chunk clamps it)");
    expect(fam::auto_chunk(0, g, card(1ull << 40, 6, 2)) == 0, "a pair keeps the base chunk");
    expect(fam::auto_chunk(0, g, card(1ull << 40, 0)) == 0, "a card whose capability is not known keeps the base chunk");
    expect(fam::auto_chunk(0, g, card(1ull << 40, 7)) == 0, "Volta keeps the base chunk");
    expect(fam::auto_chunk(0, g, card(1ull << 40, 8)) == 0, "and above");
    expect(fam::auto_chunk(0, g, card(0)) == 0, "no VRAM figure keeps the base chunk");
    // the rule: the largest of 8192, 4096 the card holds beside every expert with half a GiB to spare, else 2048
    const uint64_t d8 = auto_demand(g, cfg, ctx, 8192), d4 = auto_demand(g, cfg, ctx, 4096);
    expect(d8 > d4, "the larger chunk demands more");
    expect(fam::auto_chunk(0, g, card(1ull << 40)) == 8192, "a card with room takes 8192");
    expect(fam::auto_chunk(0, g, card(d8)) == 8192, "the card at the 8192 demand takes 8192");
    expect(fam::auto_chunk(0, g, card(d8 - 1)) == 4096, "a byte short of 8192 takes 4096");
    expect(fam::auto_chunk(0, g, card(d4)) == 4096, "the card at the 4096 demand takes 4096");
    expect(fam::auto_chunk(0, g, card(d4 - 1)) == 0, "short of 4096 keeps the base chunk");
    expect(fam::auto_chunk(0, g, card(fam::kReserve + (1ull << 29))) == 0, "the reserve and the spare alone hold no chunk");
    // the other conversations' rings count: a second chat's ring growth pushes the larger chunk out
    expect(fam::auto_chunk(0, g, card(d8, 6, 1, 2)) != 8192, "a second conversation's rings push the larger chunk out");
}

static void check_strata(const std::string& path) {
    { std::ofstream(path + ".strata", std::ios::binary).write("STRATA\0\1", 8) << std::string(8192, '\0'); }
    fam::Geometry g;
    std::string err;
    expect(!fam::read_geometry(path + ".strata", g, err) && has(err, "Strata pack"), "a Strata pack is refused by name");
    std::filesystem::remove(path + ".strata");
}

int main() {
    ::unsetenv("SAGUARO_IK2_KV");
    std::string err;
    const std::string path = (std::filesystem::temp_directory_path() / ("ik2_host_test_" + std::to_string((long) ::getpid()) + ".gguf")).string();
    ik2_synth::write_model(path, err);
    expect(err.empty(), "the synthetic model is written");
    fam::Geometry g;
    const bool read = fam::read_geometry(path, g, err);
    expect(read, err.c_str());
    check_strata(path);
    expect(g.c.n_layer == 4 && g.c.n_visit == 6 && g.c.n_pass == 2, "4 layers, 6 visits");
    expect(g.visit_layer == std::vector<int>({0, 1, 2, 3, 2, 3}), "the core's layers twice");
    expect(g.n_full == 3 && g.n_slide == 3, "3 full and 3 sliding visits");
    // the experts: layers 0-2 NVFP4 (36 bytes a 64), layer 3 Q8_0 (34 a 32); 3 x (2 F C + C F) values a layer
    const uint64_t vals = 3 * 3 * 64 * 64;
    expect(g.expert_bytes == 3 * (vals / 64 * 36) + vals / 32 * 34, "the experts' bytes");

    ModelConfig cfg;
    cfg.pack = path, cfg.max_context = 4096, cfg.devices = {0};
    fam::register_ik2();
    const Family* f = find_family("ik2");
    expect(f != nullptr, "registered");
    ModelSpec s = f->describe(cfg);
    expect(s.info.family == "ik2" && s.info.vocab == 64 && s.info.layers == 4, "the identity");
    expect(s.state.size() == 5 && s.placement && s.placement->devices.size() == 1, "one card: five parts");
    expect(s.state[0].bytes_per_cell == 2 * 3 * 32 * 2 && s.state[0].blocks == 6, "kv_global: FP16 K and V of 3 visits");
    expect(s.state[1].fixed_bytes == 2ull * 3 * (16 + 2048) * 32 * 2, "kv_ring: window + chunk rows of 3 visits");
    expect(s.state[2].fixed_bytes == 6ull * 3 * (2 * 32 + 2 * 64) * 4, "conv_hist: every visit's four histories");
    // the verify window's records and position (docs/design/IK2-ON-HOST.md unit 2)
    expect(s.state[3].fixed_bytes == 6ull * (3 + 8) * (2 * 32 + 2 * 64) * 4 && s.state[3].tiers == Tier::vram && s.state[3].dev == 0,
           "draft_rec: every visit's four convs' records, on the card");
    expect(s.state[4].fixed_bytes == 16 && s.state[4].tiers == Tier::host && s.state[4].dev == -1, "draft_meta: the window's position, host memory");
    expect(fam::draft_rec_bytes(g, 1) == s.state[3].fixed_bytes, "draft_rec_bytes agrees with the part");
    const DevicePlace& d0 = s.placement->devices[0];
    expect(d0.weight_bytes == g.dense_bytes && d0.cache_slots == 4 * 3, "one card: the dense weights, the experts as a cache");
    expect((uint64_t) d0.cache_slots * d0.cache_slot_bytes >= g.expert_bytes && d0.host_bytes == fam::pinned_bytes(g), "the slots hold them all");
    expect(s.placement->expert_ram_bytes == g.expert_bytes + 12 * 4096 && s.placement->expert_ram_whole, "the RAM they would take: all of them");
    expect(s.placement->logits_dev == 0 && s.caps.drafts.empty() && !s.caps.images && s.caps.kv_host_tier,
           "nothing unfinished is declared (the K/V host tier is: ik2-kvstream-144)");
    check_views(g, s, 1, 4096, 100);
    // (ik2-kvstream-144, unit 5: the K/V window. With it (cfg.kv_window > 0, one card): kv_global is the host's
    // windowed part (Tier::both), the work buffers book the engine's staging pair, host_keep counts the window's
    // cells, and the plan books the window's cells on the card and the whole K/V in the pinned host tier - once,
    // at the load. Without it (the default): kv_global stays Tier::vram and every figure is as before this unit.)
    {
        ModelConfig wc = cfg;
        wc.kv_window = 1024;
        const ModelSpec ws = fam::describe(g, wc);
        expect(ws.state[0].tiers == Tier::both && ws.state[0].bytes_per_cell == s.state[0].bytes_per_cell &&
                   ws.state[0].blocks == s.state[0].blocks && ws.state[0].dev == 0,
               "the window on: kv_global is the host's windowed part, the same bytes a cell");
        bool rest = ws.state.size() == s.state.size();
        for (size_t i = 1; rest && i < ws.state.size(); ++i)
            rest = ws.state[i].tiers == s.state[i].tiers && ws.state[i].bytes_per_cell == s.state[i].bytes_per_cell &&
                   ws.state[i].fixed_bytes == s.state[i].fixed_bytes;
        expect(rest, "the window on: every other part is as before");
        const uint64_t KD = (uint64_t) g.c.KV * g.c.D, el = (uint64_t) fam::kv_value_bytes();
        expect(fam::work_bytes(g, 4096, 1, false, 1024) == fam::work_bytes(g, 4096, 1, false, 0) + 2 * 4096 * KD * el,
               "the window on: the staging pair (one visit's K and V over the context) is booked in the work buffers");
        expect(fam::host_keep(ws, 0, 4096, 1, 1024) < fam::host_keep(ws, 0, 4096, 1, 0) &&
                   fam::host_keep(s, 0, 4096, 1) == fam::host_keep(s, 0, 4096, 1, 0),
               "the window on: the engine keeps the window's cells free, not the context's; off: as before");
        // the plan (host_plan.hpp's card_demand): the window's cells on the card, the whole K/V in the pinned total
        saguaro::mem::ModelDemand q0, q1;
        expect(saguaro::app::card_demand(s, {0}, 1, 1, &q0, 4096, 0).empty(), "the plan without a window");
        expect(saguaro::app::card_demand(ws, {0}, 1, 1, &q1, 4096, 1024).empty(), "the plan with the window");
        expect(q1.kv_resident_cells == 1024 && q1.device_window_bytes_per_token.size() == 1 &&
                   q1.device_window_bytes_per_token[0] == s.state[0].bytes_per_cell &&
                   q1.device_pinned_bytes_per_token[0] == s.state[0].bytes_per_cell &&
                   q1.kv_bytes_per_token == q0.kv_bytes_per_token + s.state[0].bytes_per_cell,
               "the window on: the window's cells and the RAM part are booked once");
        expect(q0.device_window_bytes_per_token.empty() && q0.device_pinned_bytes_per_token.empty() &&
                   q0.device_kv_bytes_per_token[0] == s.state[0].bytes_per_cell && q0.kv_resident_cells == 0,
               "the window off: every cell in VRAM, as before this unit");
        // a window at or past the context is no window (host_main.cpp's fit_plan zeroes it): the plan as before
        ModelConfig wide = cfg;
        wide.kv_window = 4096;
        expect(fam::describe(g, wide).state[0].tiers == Tier::vram, "a window at the context: no window, all in VRAM");
        // the pair: the window is one card's - a pair runs tensor parallel, where the old engine refuses --tp with
        // --kv-streaming on (ik2_main.cu:12486)
        ModelConfig pc = cfg;
        pc.devices = {0, 1}, pc.kv_window = 1024;
        fam::Geometry g2 = g;
        g2.c.H = 16;
        expect(fam::describe(g2, pc).state[0].tiers == Tier::vram, "a pair keeps kv_global in VRAM (streaming is one card's)");
    }
    // (ik2-pictures-144 step 1: the vision fact - where the config names the mmproj the declaration carries the
    // picture reader's loan (kVisionLoan, the T4 measurement docs/INKLING2.md's section 10 keeps) and the seat's
    // worst case (kPictureTokens), served on the card; the host's picture_facts keeps it and the planner counts
    // it (host_plan.hpp:243, host_main.cpp:492).  Without one: none, as the check above says.)
    {
        ModelConfig vc = cfg;
        vc.mmproj = "/m/mmproj-BF16.gguf";
        const ModelSpec vs = fam::describe(g, vc);
        expect(vs.vision.has_value() && vs.vision->peak_bytes == fam::kVisionLoan &&
                   vs.vision->tokens_per_picture == fam::kPictureTokens && vs.vision->served && vs.vision->on_card &&
                   !vs.vision->in_pack,
               "the vision fact: the loan the plan counts, the seat's worst case, served on the card");
        expect(vs.caps.images, "the announcement carries the pictures' fact");
        expect(vs.vision->peak_bytes > 0, "a tower that takes pictures never answers 0 (model.hpp:481)");
        // (the tower itself: a missing reader or mmproj is named at construction - the bind's refusal (ik2_model.cpp)
        //  - and nothing is started here (Q9).  The files' presence is all it checks.)
        fam::Ik2Tower::Config tc;
        tc.loan = fam::kVisionLoan;
        bool threw = false;
        try {
            fam::Ik2Tower t(tc);
        } catch (const std::exception& e) {
            threw = has(e.what(), "is not named");
        }
        expect(threw, "the reader is not named: by name");
        tc.exe = path, tc.mmproj = path + ".none";
        threw = false;
        try {
            fam::Ik2Tower t(tc);
        } catch (const std::exception& e) {
            threw = has(e.what(), "is not a file");
        }
        expect(threw, "the mmproj is not a file: by name");
        tc.mmproj = path;
        threw = false;
        try {
            const fam::Ik2Tower t(tc);
            expect(t.peak_bytes() == fam::kVisionLoan && t.tokens_per_picture() == 4096 && !t.on_gpu(),
                   "the tower's figures: the loan, the cap, nothing started (Q9)");
        } catch (const std::exception&) {
            expect(false, "the tower stands over its two files");
        }
        tc.gpu = false;
        try {
            const fam::Ik2Tower t(tc);
            expect(t.peak_bytes() == 0, "a tower the config keeps off the card lends nothing");
        } catch (const std::exception&) {
            expect(false, "the tower stands over its two files");
        }
    }

    ::setenv("SAGUARO_IK2_KV", "fp8", 1);
    ModelSpec s8 = f->describe(cfg);
    expect(s8.state[0].bytes_per_cell * 2 == s.state[0].bytes_per_cell, "FP8 K/V is half");
    check_views(g, s8, 1, 4096, 64);
    ::setenv("SAGUARO_IK2_KV", "q4", 1);
    expect(f->describe(cfg).placement->devices.empty(), "q4 K/V is not placed");
    ::unsetenv("SAGUARO_IK2_KV");

    // the pair: the synthetic heads (4 x 16) do not split in whole 128-value rows, as the engine refuses; wider heads do
    cfg.devices = {0, 1};
    ModelSpec s2 = f->describe(cfg);
    expect(s2.placement->devices.empty() && has(s2.placement->notes.at(0), "do not divide"), "a pair the heads do not split over");
    fam::Geometry g2 = g;
    g2.c.H = 16;
    s2 = fam::describe(g2, cfg);
    expect(s2.placement->layout == "tp2" && s2.placement->devices.size() == 2 && s2.state.size() == 10, "the pair: five parts a card");
    expect(s2.state[5].dev == 1 && s2.state[5].bytes_per_cell * 2 == s.state[0].bytes_per_cell, "half the K/V heads a card");
    expect(s2.state[8].fixed_bytes == fam::draft_rec_bytes(g2, 2) && s2.state[8].dev == 1, "the pair: a card's own records");
    expect(s2.state[9].fixed_bytes == 16 && s2.state[9].tiers == Tier::host && s2.state[9].dev == -1, "the pair: the window's position, host memory");
    expect(s2.placement->devices[1].weight_bytes == g.dense_bytes + g.expert_bytes / 2, "half the experts a card");
    check_views(g2, s2, 2, 4096, 100);
    cfg.layout = "layer-split";
    expect(f->describe(cfg).placement->layout == "none", "an unknown layout is refused");
    cfg.layout.clear(), cfg.devices = {1};
    expect(has(f->describe(cfg).placement->notes.at(0), "VISIBLE"), "a card past the first: by the visible-devices setting");
    check_experts(path, g);
    check_drive(path, g);
    check_failed_open(path, g);
    check_buffers(path, g);
    check_work_buffers(g);
    check_auto_chunk(g, s);
    cfg.devices = {0};
    expect(fam::host_keep(s, 0, 4096, 2) > fam::host_keep(s, 0, 4096, 1) + s.state[0].bytes_per_cell * 4096, "a second chat's state is kept free too");
    // (ik2-give, unit 3: the give-way's premises - the plan books a floor of a layer's experts for the cache, and
    // the state at the load's cells is less than at the full context, so a load at the ceiling starts with more
    // experts on the card and the chats' growth takes the rest back)
    expect(d0.cache_min_slots == 3, "the cache's floor: a layer's experts");
    expect(fam::load_cells(1048576) == 4096 && fam::load_cells(2048) == 2048 && fam::load_cells(0) == 0,
           "the load's cells: the ceiling's default, a smaller ceiling itself");
    expect(fam::host_keep(s, 0, 1048576, 1) > fam::host_keep(s, 0, fam::load_cells(1048576), 1),
           "a 1M context keeps less at the load's cells than at the ceiling");

    auto m = f->factory(cfg);
    ReadCtx rc;
    const int32_t t = 1;
    expect(has(m->prefill(SeqView{}, {&t, 1}, rc).message, "not bound"), "a read before bind is refused");
    // (ik2-pictures-144: the read's pictures' rows - the host's picture step's answer (model.hpp's PictureRows,
    //  pic_build's validation) intersected with the chunk by prefill (model.hpp:318) and seated for the call
    //  (ik2_host.hpp's Row::pics).  The refusals are the GENI path's own matching's (ik2_main.cu's
    //  load_pictures); a valid set passes the checks and reaches the call (unbound here, as above).)
    {
        std::vector<float> rows(2 * 64, 0.5f);   // (the synthetic model's C: 64)
        const PictureRows pr{1, 2, 64, rows.data(), 1, 2};
        const int32_t good[] = {1, ::ik2::host::kImageToken, ::ik2::host::kImageToken, 3};
        auto with = [&](const PictureRows& p, std::span<const int32_t> chunk) {
            const std::vector<PictureRows> ps{p};
            rc.pictures = ps;
            return m->prefill(SeqView{}, chunk, rc);
        };
        expect(has(with(pr, good).message, "not bound"), "a valid picture set passes the checks");
        expect(has(with({1, 2, 63, rows.data(), 1, 2}, good).message, "wide, the model's"), "the rows' width is the model's");
        expect(has(with({1, 2, 64, nullptr, 1, 2}, good).message, "not placed"), "the rows are placed");
        const int32_t bad[] = {1, 7, ::ik2::host::kImageToken, 3};
        expect(has(with(pr, bad).message, "does not carry the image token"), "the picture's positions carry the image token");
        const int32_t many[] = {::ik2::host::kImageToken, ::ik2::host::kImageToken, ::ik2::host::kImageToken};
        expect(has(with(pr, many).message, "more image tokens than its pictures have rows"),
               "... and no more of them than the pictures have rows");
        // (a chunk that holds none of the picture's span seats none: the picture is the next chunk's)
        const int32_t other[] = {1, 2, 3};
        expect(has(with({10, 2, 64, rows.data(), 1, 2}, other).message, "not bound"),
               "a chunk without the picture's span seats none");
    }
    expect(m->give_way(0, 1 << 20) == 0 && m->take_back(0, 1 << 20) == 0, "unbound: the tier gives and takes nothing");
#ifndef IK2_MODEL_ENGINE
    expect(has(m->bind({}).message, "no Inkling 2 kernels"), "a CPU build refuses to bind");
#endif
    cfg.pack = path + ".none";
    expect(f->describe(cfg).state.empty() && !f->factory(cfg)->bind({}).ok, "a missing file: the empty spec, bind names it");
    std::filesystem::remove(path);
    // (ik2-joined: the conversation's last verify window - run() hands the engine its win_base / win_n (a call whose
    //  pos falls inside the window has its convs rolled back first, ik2_host.hpp's Row contract) and clears it after
    //  the call, so a width-1 step between two windows never leaves a stale record for the next one.)
    {
        fam::DraftMeta dm;
        dm.win_base = 100, dm.win_n = 4;
        PartRegion hostr;
        hostr.base = &dm, hostr.bytes = sizeof(dm), hostr.dev = -1;
        std::vector<PartView> pvs(fam::kPartsPerMember);
        pvs.back().host = hostr;
        SeqView sv;
        sv.kv = KvView{pvs};
        fam::DraftMeta* meta = fam::window_meta(sv);
        expect(meta == &dm && meta->win_base == 100 && meta->win_n == 4, "the conversation's window is read from its draft_meta part");
        fam::clear_window_meta(meta);
        expect(dm.win_base == -1 && dm.win_n == 0, "the window is the conversation's no more after a call that was not it");
        bool null_ok = true;
        try {
            fam::clear_window_meta(nullptr);
        } catch (...) {
            null_ok = false;
        }
        expect(null_ok, "clearing nothing is nothing");
        SeqView bare;   // no parts: an older layout - no window is read or written
        expect(fam::window_meta(bare) == nullptr, "a conversation without the parts has no window");
        std::vector<PartView> shortv(fam::kPartsPerMember - 1);
        SeqView sv2;
        sv2.kv = KvView{shortv};
        expect(fam::window_meta(sv2) == nullptr, "... nor one part short");
        PartRegion tiny;
        tiny.base = &dm, tiny.bytes = fam::kDraftMetaBytes - 1, tiny.dev = -1;   // (a region too small for the window)
        std::vector<PartView> smallv(fam::kPartsPerMember);
        smallv.back().host = tiny;
        SeqView sv3;
        sv3.kv = KvView{smallv};
        expect(fam::window_meta(sv3) == nullptr, "... nor a region too small for it");
    }
    std::printf("ik2_host_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
