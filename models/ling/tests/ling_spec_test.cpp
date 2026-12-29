// models/ling/tests/ling_spec_test.cpp - the Ling family's declaration over a made-up GGUF (6 blocks, 8 experts, a few
// KB), its picture tower's facts over a made-up mmproj (ling-pictures-144 unit 5), and its state parts through the
// conversation store.  No GPU, no engine.
#include "ling/ling_host.hpp"
#include "ling/ling_spec.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

namespace fs = std::filesystem;
namespace sm = saguaro::model;
namespace lg = saguaro::model::ling;

static int failures = 0, checks = 0;
#define CHECK(x) (++checks, (x) ? (void) 0 : (++failures, (void) std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x)))

// ---- a small GGUF ----
struct Gguf {
    std::string kv, dir;
    uint64_t n_kv = 0, n_t = 0, at = 0;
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
        put(dir, type), put(dir, at), ++n_t;
        const uint64_t b = type == 0 ? n * 4 : type == 1 ? n * 2 : n / 32 * 34;   // F32, F16, Q8_0
        at = (at + b + 31) / 32 * 32;
    }
    void write(const fs::path& p) const {
        std::string o;
        put<uint32_t>(o, 0x46554747u), put<uint32_t>(o, 3), put(o, n_t), put(o, n_kv);
        o += kv + dir;
        o.resize((o.size() + 31) / 32 * 32 + at, '\0');
        std::ofstream(p, std::ios::binary) << o;
    }
};

constexpr int L = 6, E = 256, H = 4, DH = 64, KL = 64, R = 32, QN = 32, VH = 64, NE = 8, FF = 512, FE = 128, V = 512, DC = 4;
constexpr bool kKda[L] = {true, true, false, true, true, false};

static Gguf model(const std::string& arch = "bailingmoe3", bool experts = true, bool mtp = false) {
    Gguf g;
    const std::string a = "bailingmoe3.";
    g.s("general.architecture", arch);
    g.u32(a + "block_count", L + (mtp ? 1 : 0)), g.u32(a + "embedding_length", E), g.u32(a + "attention.head_count", H);
    if (mtp) g.u32(a + "nextn_predict_layers", 1);
    g.arr(a + "attention.head_count_kv", mtp ? std::vector<uint32_t>{0, 0, H, 0, 0, H, H}
                                             : std::vector<uint32_t>{0, 0, H, 0, 0, H});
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
            for (const char* n : {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"}) g.tensor(b + n, {DC, 1, DI}, 0);
            g.tensor(b + "ssm_dt.bias", {DI}, 0), g.tensor(b + "ssm_a", {H}, 0), g.tensor(b + "ssm_norm.weight", {DI}, 0);
        } else {
            g.tensor(b + "attn_q.weight", {E, H * (QN + R)}, 8), g.tensor(b + "attn_kv_a_mqa.weight", {E, KL + R}, 8);
            g.tensor(b + "attn_kv_a_norm.weight", {KL}, 0), g.tensor(b + "attn_k_b.weight", {QN, KL, H}, 8);
            g.tensor(b + "attn_v_b.weight", {KL, VH, H}, 8), g.tensor(b + "attn_gate.weight", {E, H}, 1);
            g.tensor(b + "attn_output.weight", {H * VH, E}, 8);
        }
        if (il == 0) {
            g.tensor(b + "ffn_gate.weight", {E, FF}, 8), g.tensor(b + "ffn_up.weight", {E, FF}, 8), g.tensor(b + "ffn_down.weight", {FF, E}, 8);
            continue;
        }
        g.tensor(b + "ffn_gate_inp.weight", {E, NE}, 1), g.tensor(b + "exp_probs_b.bias", {NE}, 0);
        if (experts || il != 3) g.tensor(b + "ffn_gate_exps.weight", {E, FE, NE}, 8);
        g.tensor(b + "ffn_up_exps.weight", {E, FE, NE}, 8), g.tensor(b + "ffn_down_exps.weight", {FE, E, NE}, 8);
        g.tensor(b + "ffn_gate_shexp.weight", {E, FE}, 8), g.tensor(b + "ffn_up_shexp.weight", {E, FE}, 8);
        g.tensor(b + "ffn_down_shexp.weight", {FE, E}, 8);
    }
    if (mtp) {   // the drafter's block, next after the trunk's: an MLA block of its own with routed experts
        const std::string b = "blk." + std::to_string(L) + ".";
        g.tensor(b + "attn_norm.weight", {E}, 0), g.tensor(b + "ffn_norm.weight", {E}, 0);
        g.tensor(b + "attn_q.weight", {E, H * (QN + R)}, 8), g.tensor(b + "attn_kv_a_mqa.weight", {E, KL + R}, 8);
        g.tensor(b + "attn_kv_a_norm.weight", {KL}, 0), g.tensor(b + "attn_k_b.weight", {QN, KL, H}, 8);
        g.tensor(b + "attn_v_b.weight", {KL, VH, H}, 8), g.tensor(b + "attn_gate.weight", {E, H}, 1);
        g.tensor(b + "attn_output.weight", {H * VH, E}, 8);
        g.tensor(b + "ffn_gate_inp.weight", {E, NE}, 1), g.tensor(b + "exp_probs_b.bias", {NE}, 0);
        g.tensor(b + "ffn_gate_exps.weight", {E, FE, NE}, 8), g.tensor(b + "ffn_up_exps.weight", {E, FE, NE}, 8);
        g.tensor(b + "ffn_down_exps.weight", {FE, E, NE}, 8);
        g.tensor(b + "ffn_gate_shexp.weight", {E, FE}, 8), g.tensor(b + "ffn_up_shexp.weight", {E, FE}, 8);
        g.tensor(b + "ffn_down_shexp.weight", {FE, E}, 8);
        g.tensor(b + "nextn.enorm.weight", {E}, 0), g.tensor(b + "nextn.hnorm.weight", {E}, 0);
        g.tensor(b + "nextn.eh_proj.weight", {2 * E, E}, 1), g.tensor(b + "layer_output_norm.weight", {E}, 0);
    }
    return g;
}

static bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }

// ---- the picture tower's facts (ling-pictures-144 unit 5) ----
// A made-up mmproj in tools/ling/convert_mmproj.py's shape (its clip.vision.* keys, Ling-3.2-air's numbers).
static Gguf mmproj(int min_px = 4096, int max_px = 4194304) {
    Gguf g;
    g.u32("clip.vision.block_count", 27), g.u32("clip.vision.embedding_length", 1152);
    g.u32("clip.vision.feed_forward_length", 4304), g.u32("clip.vision.attention.head_count", 16);
    g.u32("clip.vision.patch_size", 16), g.u32("clip.vision.spatial_merge_size", 2);
    g.u32("clip.vision.temporal_patch_size", 2), g.u32("clip.vision.num_position_embeddings", 2304);
    g.u32("clip.vision.projection_dim", 2560), g.f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    g.f32("clip.vision.rope_theta", 10000.0f), g.u32("clip.vision.min_pixels", (uint32_t) min_px);
    g.u32("clip.vision.max_pixels", (uint32_t) max_px), g.u32("clip.vision.image_token_id", 157157);
    g.u32("clip.vision.vision_start_token_id", 157158), g.u32("clip.vision.vision_end_token_id", 157159);
    return g;
}

// The facts describe()'s vision spec carries, and the refusal of a file that is not a Ling mmproj.
static void vision(const std::string& pack, const fs::path& dir) {
    const std::string mm = (dir / "tiny-mmproj.gguf").string();
    mmproj().write(mm);

    // Ling's rule: (max_side / factor)^2 = (2048/32)^2 = 4096 tokens at the tower's maximum input, and the loan
    // the engine's own room arithmetic prices for that picture.  The test reads the keys itself (its own geo):
    // a key vision_geometry misreads moves the loan and this check fails.
    uint64_t peak = 0;
    int tokens = 0;
    std::string err;
    CHECK(lg::vision_facts(mm, peak, tokens, err) && err.empty());
    ::ling::VisionGeo geo;
    geo.layers = 27, geo.dim = 1152, geo.heads = 16, geo.hd = 72, geo.ff = 4304;
    geo.patch = 16, geo.merge = 2, geo.grid = 48, geo.out_dim = 2560;
    geo.min_pixels = 4096, geo.max_pixels = 4194304;
    CHECK(geo.max_side() == 2048 && tokens == 4096 && tokens == geo.tokens(geo.max_side(), geo.max_side()));
    CHECK(peak > 0 && peak == (uint64_t) ::ling::vision_max_room_bytes(geo));

    // describe(): the config names the mmproj -> the family serves pictures, the loan a card's
    // (this is the check that fails without the change: the family declared no vision fact before unit 5)
    sm::ModelConfig cfg;
    cfg.pack = pack, cfg.devices = {0}, cfg.mmproj = mm;
    const sm::ModelSpec s = lg::describe_config(cfg);
    CHECK(s.caps.images && s.vision && s.vision->served && s.vision->on_card);
    CHECK(s.vision->peak_bytes == peak && s.vision->tokens_per_picture == tokens);

    // a file that is not a Ling mmproj (the model pack carries no clip.vision.* keys): refused by name, off
    CHECK(!lg::vision_facts(pack, peak, tokens, err) && has(err, "not a Ling mmproj"));
    sm::ModelConfig bad = cfg;
    bad.mmproj = pack;
    CHECK(!lg::describe_config(bad).caps.images);

    // a geometry the tower could not read (max below min): refused by name, off
    const std::string bm = (dir / "broken-mmproj.gguf").string();
    mmproj(100000, 4096).write(bm);
    CHECK(!lg::vision_facts(bm, peak, tokens, err) && has(err, "not a Ling mmproj"));
    sm::ModelConfig bc = cfg;
    bc.mmproj = bm;
    CHECK(!lg::describe_config(bc).caps.images);

    // a missing file: refused, not thrown
    CHECK(!lg::vision_facts((dir / "nowhere.gguf").string(), peak, tokens, err) && !err.empty());
}

static const sm::StatePart* find_part(const sm::ModelSpec& s, const char* name) {
    for (const sm::StatePart& p : s.state)
        if (p.name == name) return &p;
    return nullptr;
}

// The same file with the MTP block: the drafter's three parts and the block's bytes on the head card, the switch
// off, and the room rule (ling-draft-144 step 1; the K/V as two parts is REVIEW-RESULT finding 2).
static void declaration_mtp(const std::string& pack) {
    const lg::Facts f = lg::read_facts(pack);
    const uint64_t expert = lg::align256(lg::align256(lg::align256(E * FE / 32 * 34) + E * FE / 32 * 34) + E * FE / 32 * 34);
    CHECK(f.c.n_layers == L && f.c.n_nextn == 1);
    CHECK(f.mtp.present && f.mtp.blob == expert && f.mtp.quant == "Q8_0" && f.mtp.dense > 0 && f.mtp.slack > 0);
    CHECK(f.max_blob == expert);

    sm::ModelConfig cfg;
    cfg.pack = pack, cfg.devices = {0};
    sm::ModelSpec s = lg::describe_config(cfg);
    CHECK(s.caps.drafts.size() == 1 && s.caps.drafts[0] == sm::DraftKind::mtp);
    CHECK(s.state.size() == 8);   // the trunk's five and the drafter's three
    const sm::StatePart* lat = find_part(s, "mtp_lat"), *kpe = find_part(s, "mtp_kpe"), *h = find_part(s, "mtp_h");
    CHECK(lat != nullptr && kpe != nullptr && h != nullptr);
    if (lat && kpe && h) {
        // the engine strides each as its own contiguous array by absolute position (ling_kernels.cu's kv write)
        CHECK(lat->bytes_per_cell == KL * 2 && lat->blocks == 1 && lat->fixed_bytes == 0);
        CHECK(kpe->bytes_per_cell == R * 2 && kpe->blocks == 1 && kpe->fixed_bytes == 0);
        CHECK(lat->tiers == sm::Tier::vram && lat->dev == 0 && lat->layers.begin == L && lat->layers.end == L + 1);
        CHECK(kpe->tiers == sm::Tier::vram && kpe->dev == 0 && kpe->layers.begin == L && kpe->layers.end == L + 1);
        CHECK(h->fixed_bytes == (uint64_t) lg::kMtpRing * E * 4 && h->bytes_per_cell == 0);
        CHECK(h->tiers == sm::Tier::vram && h->dev == 0 && h->layers.begin == L && h->layers.end == L + 1);
    }
    CHECK(s.state.back().name == "meta");   // (the store reads meta as the last part)
    CHECK(has(s.placement->notes[0], "the MTP block drafts") && !has(s.placement->notes[0], "no drafter"));

    // the block's bytes on the head card: its weights, its buffers and its experts' slots
    sm::ModelConfig off = cfg;
    off.drafter = false;
    const sm::ModelSpec no = lg::describe_config(off);
    CHECK(no.caps.drafts.empty() && no.state.size() == 5 && find_part(no, "mtp_lat") == nullptr &&
          find_part(no, "mtp_kpe") == nullptr && find_part(no, "mtp_h") == nullptr);
    CHECK(has(no.placement->notes[0], "no drafter"));
    lg::Shape shp;
    CHECK(lg::make_shape(f, cfg, &shp).empty());
    const uint64_t dw = s.placement->devices[0].weight_bytes - no.placement->devices[0].weight_bytes;
    const uint64_t db = s.placement->devices[0].work_bytes - no.placement->devices[0].work_bytes;
    CHECK(dw == f.mtp.dense);
    CHECK(db == lg::mtp_work_bytes(f.c) + lg::mtp_read_bytes(f.c, shp.chunk));   // (the block's buffers and its read's)
    CHECK(s.placement->devices[0].cache_slots == no.placement->devices[0].cache_slots + NE);
    CHECK(s.placement->devices[0].cache_min_slots == no.placement->devices[0].cache_min_slots + 4);

    // the head card, as the split's last: two cards put the block's parts on the second
    cfg.devices = {2, 5};
    s = lg::describe_config(cfg);
    CHECK(s.caps.drafts.size() == 1 && s.state.size() == 10);
    CHECK(find_part(s, "mtp_lat")->dev == 5 && find_part(s, "mtp_kpe")->dev == 5 && find_part(s, "mtp_h")->dev == 5);
    CHECK(s.placement->devices[1].weight_bytes > s.placement->devices[0].weight_bytes);

    // no room on the head card: the drafter is off, and the note says the block is not loaded
    cfg.devices = {0};
    sm::ModelConfig few_ram = cfg;
    few_ram.topology.devices.push_back({});
    few_ram.topology.devices[0].id = 0;
    const uint64_t need = f.mtp.dense + f.mtp.slack + lg::mtp_work_bytes(f.c);
    uint64_t dense = f.emb + f.head;
    for (const lg::LayerFacts& l : f.layers) dense += l.dense;
    few_ram.topology.devices[0].vram_bytes = dense + need - 1;
    const sm::ModelSpec cramped = lg::describe_config(few_ram);
    CHECK(cramped.caps.drafts.empty() && cramped.state.size() == 5);
    CHECK(has(cramped.placement->notes[0], "no room for the MTP block"));   // (the load line says why)
    few_ram.topology.devices[0].vram_bytes = dense + need;
    CHECK(lg::describe_config(few_ram).caps.drafts.size() == 1);

    // (ling-plan-figures-144 step 3) the head card's room is the measured free room too: a card with the room
    // in its total but not free gets no drafter, and one with it free does
    sm::ModelConfig free_tight = cfg;
    free_tight.topology.devices.push_back({});
    free_tight.topology.devices[0].id = 0;
    free_tight.topology.devices[0].vram_bytes = 24ull << 30;
    free_tight.topology.devices[0].vram_free_bytes = dense + need - 1;
    const sm::ModelSpec tight_free = lg::describe_config(free_tight);
    CHECK(tight_free.caps.drafts.empty() && has(tight_free.placement->notes[0], "no room for the MTP block"));
    free_tight.topology.devices[0].vram_free_bytes = dense + need;
    CHECK(lg::describe_config(free_tight).caps.drafts.size() == 1);

    // a pack with no MTP block never drafts, whatever the config asks
    lg::register_ling();
    CHECK(sm::find_family("ling") != nullptr);
}

// position p's byte pattern in block il's rows
static uint8_t mark(int il, int64_t p, int k) { return (uint8_t) (il * 37 + p * 11 + k * 3 + 1); }

static void declaration(const std::string& pack) {
    const lg::Facts f = lg::read_facts(pack);
    CHECK(f.vocab == V && f.c.n_layers == L && f.c.ctx_train == 4096);
    const uint64_t expert = lg::align256(lg::align256(lg::align256(E * FE / 32 * 34) + E * FE / 32 * 34) + E * FE / 32 * 34);
    CHECK(f.max_blob == expert && f.layers[0].blob == 0 && f.layers[3].blob == expert && f.layers[3].quant == "Q8_0");
    CHECK(f.head == E * 4 + (uint64_t) E * V / 32 * 34);   // the F16 head stands as Q8_0 rows
    // block 3: norms, five E x DI, output, beta (F16 -> Q8_0), conv, bias / a / norm, the F16 router as F32, its bias, shexp
    const uint64_t DI = H * DH, q = 34;
    CHECK(f.layers[3].dense == 2 * E * 4 + 6 * (E * DI / 32 * q) + E * H / 32 * q + 3 * DC * DI * 4 + (DI + H + DI) * 4 +
                                   E * NE * 4 + NE * 4 + 3 * (E * FE / 32 * q));

    sm::ModelConfig cfg;
    cfg.pack = pack, cfg.devices = {0};
    sm::ModelSpec s = lg::describe_config(cfg);
    CHECK(s.info.family == "ling" && s.info.vocab == V && s.info.layers == L && s.info.trained_context == 4096);
    CHECK(s.state.size() == 5 && s.experts.size() == 5 && !s.caps.images && s.caps.drafts.empty() && !s.caps.kv_host_tier);
    CHECK(s.state[0].bytes_per_cell == KL * 2 && s.state[0].name == "mla_lat.2" && s.state[1].name == "mla_lat.5");
    CHECK(s.state[2].bytes_per_cell == 2 * R * 2 && s.state[2].blocks == 2);
    CHECK(s.state[3].fixed_bytes == 4 * (lg::align256(H * DH * DH * 4) + lg::align256(3 * DI * (DC - 1) * 4)));
    CHECK(s.state[4].tiers == sm::Tier::host && s.state[4].fixed_bytes == sizeof(lg::StateMeta));
    CHECK(s.placement && s.placement->layout == "single" && s.placement->devices.size() == 1 && s.placement->logits_dev == 0);
    const sm::DevicePlace d = s.placement->devices[0];
    uint64_t dense = f.emb + f.head;
    for (const lg::LayerFacts& l : f.layers) dense += l.dense;
    CHECK(d.weight_bytes == dense && d.work_bytes > 0 && d.cache_slots == 5 * NE && d.cache_slot_bytes == expert);
    // (ling-plan-figures-144 step 2) the ask is every expert at its real size - the ceiling; the store's grant
    // is the experts off the card (grant_expert_ram's out path, whole=false), not the whole ask
    CHECK(s.placement->expert_ram_bytes == 5 * NE * expert && !s.placement->expert_ram_whole);
    // (unit 3 step 4: the drive's read cache booked as the one figure - the bytes the engine's tier opens with)
    CHECK(s.placement->expert_file_bytes > 0 && s.placement->expert_file_bytes == ::ling::expert_file_bytes(f.max_blob));
    CHECK(d.cache_min_slots == 5 * 4);   // two picks and two more a layer

    // (ling-plan-figures-144 step 1) a slot is the card's average expert, not the largest: the plan books the
    // slots at avg_slot_bytes and the engine's pool budget is priced with the one figure (ling_host.cu's bind)
    {
        lg::Facts ff;
        ff.c.n_layers = 3, ff.c.n_dense_lead = 1, ff.c.n_expert = 4;
        ff.layers.resize(3);
        ff.layers[1].blob = 100, ff.layers[2].blob = 300;   // (the two MoE layers; block 0 is the dense lead)
        ff.mtp.blob = 200, ff.mtp.present = true;
        CHECK(lg::avg_slot_bytes(ff, {1, 3}, false) == 200);   // ((100 + 300) x 4) / 8
        CHECK(lg::avg_slot_bytes(ff, {1, 3}, true) == 200);    // ((100 + 300 + 200) x 4) / 12 (the block's experts ride too)
        ff.layers[2].blob = 301;
        CHECK(lg::avg_slot_bytes(ff, {1, 3}, false) == 201);   // (1604 / 8, rounded up)
        CHECK(lg::avg_slot_bytes(ff, {0, 3}, false) == 201);   // (the dense lead's layer has no experts to price)
    }

    cfg.devices = {2, 5};
    s = lg::describe_config(cfg);
    CHECK(s.placement->layout == "layer-split" && s.placement->devices.size() == 2 && s.placement->logits_dev == 5);
    CHECK(s.placement->devices[0].layers.begin == 0 && s.placement->devices[0].layers.end == 3 && s.placement->devices[1].layers.end == L);
    CHECK(s.placement->devices[0].weight_bytes + s.placement->devices[1].weight_bytes == dense);
    CHECK(s.state.size() == 7 && s.state[0].dev == 2 && s.state[3].dev == 5 && s.state[3].blocks == 1);

    // the engine's buffers: the BLAS workspace, the prompt kernels' rows, a recorded step a chat, the pinned RAM
    CHECK(d.work_bytes > (32ull << 20) + 6 * 4 * E * 4 && d.scratch_bytes > (72ull << 20));
    const uint64_t P = 1024, stages = 2 * lg::kPrefillBatch * expert;
    CHECK(d.host_bytes >= stages + P * 2 * 8 + 2 * 4 * E * 4 + 8 * NE * 4);
    CHECK(s.placement->devices[0].host_bytes == d.host_bytes + P * E * 4);
    CHECK(lg::pinned_bytes(f, 1, 2048) == lg::pinned_bytes(f, 1, 1024) + 1024 * 2 * 8);   // (the picks and weights of a chunk's rows)
    {
        sm::ModelConfig four = cfg;
        four.parallel = 4;
        CHECK(lg::describe_config(four).placement->devices[0].scratch_bytes > s.placement->devices[0].scratch_bytes);
    }

    // INT8 rows; a context past the trained one adds the rope levels, on the host
    sm::ModelConfig k = cfg;
    k.devices = {0}, k.kv = "q8", k.max_context = 16384;
    s = lg::describe_config(k);
    CHECK(s.state.size() == 6 && s.state[0].bytes_per_cell == KL + KL / 32 * 2 && s.state[2].bytes_per_cell == 2 * R * 2);
    CHECK(s.state[4].name == "rope.16384" && s.state[4].tiers == sm::Tier::host && s.state[4].bytes_per_cell == 1);
    CHECK(s.caps.kv_formats.size() == 2 && s.caps.kv_formats[0] == "f16");

    // a card whose blocks are all KDA has no K/V parts
    cfg.devices = {0, 1, 2, 3, 4};
    s = lg::describe_config(cfg);
    CHECK(s.state.size() == 8);
    for (const sm::StatePart& p : s.state) CHECK((p.bytes_per_cell > 0) != (p.fixed_bytes > 0));

    // refusals, by name
    const auto refused = [&](sm::ModelConfig c, const char* why) {
        const sm::ModelSpec r = lg::describe_config(c);
        return r.placement && r.placement->devices.empty() && !r.placement->notes.empty() && has(r.placement->notes[0], why);
    };
    cfg.devices = {0};
    sm::ModelConfig c = cfg;
    c.max_context = (1 << 20) + 1;
    CHECK(refused(c, "past the longest"));
    c = cfg, c.kv = "q4";
    CHECK(refused(c, "K/V format"));
    c = cfg, c.devices = {0, 1, 0};
    CHECK(refused(c, "card 0 is named twice"));
    c = cfg, c.tp = 2;
    CHECK(refused(c, "tensor parallel"));
    c = cfg, c.layout = "exec";
    CHECK(refused(c, "layout"));
    c = cfg, c.pack = pack + ".none";
    CHECK(lg::describe_config(c).info.vocab == 0);

    // the chunk follows what the card has left beside its dense weights
    sm::ModelConfig t = cfg;
    lg::Shape sh;
    t.topology.devices.push_back({});
    t.topology.devices[0].id = 0, t.topology.devices[0].vram_bytes = 4ull << 30;
    CHECK(lg::make_shape(f, t, &sh).empty() && sh.chunk == 256);
    t.topology.devices[0].vram_bytes = 24ull << 30;
    CHECK(lg::make_shape(f, t, &sh).empty() && sh.chunk == 2048);
    // (ling-plan-figures-144 step 3) the measured free room prices the chunk, not the total: a card that is
    // 24 GiB but has 5 free books a 5 GiB card's chunk - the desktop's room is not the family's to book
    t.topology.devices[0].vram_free_bytes = 5ull << 30;
    CHECK(lg::make_shape(f, t, &sh).empty() && sh.chunk == 256);
    t.topology.devices[0].vram_free_bytes = 12ull << 30;
    CHECK(lg::make_shape(f, t, &sh).empty() && sh.chunk == 1024);
    t.topology.devices[0].vram_free_bytes = 0;   // (not known: the total stands, as before)
    CHECK(lg::make_shape(f, t, &sh).empty() && sh.chunk == 2048);

    lg::register_ling();
    CHECK(sm::find_family("ling") != nullptr);
}

// The rows the engine would write, through the store: growth moves every run, a file brings them back.
static void store_round(const std::string& pack, const fs::path& dir, bool q8, int64_t ctx, bool drafter = false) {
    sm::ModelConfig cfg;
    cfg.pack = pack, cfg.devices = {0, 1}, cfg.max_context = ctx, cfg.kv = q8 ? "q8" : "";
    const int row = q8 ? KL + KL / 32 * 2 : KL * 2;
    const lg::Facts f = lg::read_facts(pack);
    const sm::ModelSpec spec = lg::describe(f, cfg);
    lg::Shape sh;
    lg::PartIndex ix;
    CHECK(lg::make_shape(f, cfg, &sh).empty());
    CHECK(sh.drafter == drafter);
    lg::state_parts(f.c, sh.split, sh.devices, sh.q8, sh.ctx, &ix, drafter);
    const auto mem = saguaro::mem::make_host_part_memory();
    saguaro::conv::StoreConfig sc;
    sc.initial_cells = 16, sc.max_cells = ctx, sc.dir = dir.string();
    sc.identity = saguaro::conv::spec_identity(spec, pack);
    const auto touch = [&](saguaro::conv::Record& r, int64_t from, int64_t to, bool write) {
        std::vector<lg::LayerState> ls;
        const std::string why = lg::layer_states(f.c, sh.split, ix, sm::KvView{r.views}, to, &ls);
        CHECK(why.empty());
        if (!why.empty()) return false;
        bool same = true;
        const auto at = [&](uint8_t* p, uint8_t v) { write ? (void) (*p = v) : (void) (same &= *p == v); };
        for (int il = 0; il < L; ++il) {
            const lg::LayerState& l = ls[(size_t) il];
            if (kKda[il]) {
                for (size_t k = 0; k < lg::kda_state_bytes(f.c); ++k) at(l.state + k, mark(il, 0, (int) k));
                for (size_t k = 0; k < lg::kda_conv_bytes(f.c); ++k) at(l.conv + k, mark(il, 5, (int) k));
                continue;
            }
            for (int64_t p = from; p < to; ++p) {
                for (int k = 0; k < row; ++k) at(l.lat + p * row + k, mark(il, p, k));
                for (int k = 0; k < R * 2; ++k) at(l.k_pe + p * R * 2 + k, mark(il, p, k + 7));
            }
        }
        auto& m = *(lg::StateMeta*) r.views[(size_t) ix.meta].host.base;
        // the conversation's M-RoPE delta rides in the state (ling-pictures-144 unit 5): a picture's chunk
        // leaves it there, and the region's move, the park, the save and the checkpoint carry it with the part
        write ? (void) (m.len = to, m.reserved[0] = -to)
              : (void) (same &= m.len == to && m.reserved[0] == -to);
        if (drafter) {   // (the drafter's three parts: its K/V's two rows and its ring of hidden rows)
            lg::DrafterState ds;
            const std::string dwhy =
                lg::drafter_states(ix, sm::KvView{r.views}, to, lg::mtp_ring_bytes(f.c), &ds);
            CHECK(dwhy.empty());
            if (dwhy.empty()) {
                // each K/V part is the engine's own contiguous array, strided by absolute position
                // (ling_kernels.cu's kv write: lat + p * lat_row_bytes, k_pe + p * n_rot)
                const uint64_t lr = lg::lat_row_bytes(f.c, q8);
                for (int64_t p = from; p < to; ++p) {
                    for (int k = 0; k < (int) lr; ++k) at(ds.lat + p * lr + k, mark(L, p, k));
                    for (int k = 0; k < R * 2; ++k) at((uint8_t*) ds.k_pe + p * (uint64_t) (R * 2) + k, mark(L, p, k + 3));
                }
                for (size_t k = 0; k < lg::mtp_ring_bytes(f.c); ++k) at((uint8_t*) ds.hring + k, mark(L, 9, (int) k));
            }
        }
        return same;
    };
    std::string err;
    {
        saguaro::conv::Store st(spec, *mem, sc);
        saguaro::conv::Record* r = st.create(0, err);
        CHECK(r != nullptr);
        if (!r) return;
        CHECK(st.ensure_cells(*r, 16, err));
        CHECK(touch(*r, 0, 16, true));
        r->fed.assign(16, 7);
        std::vector<lg::LayerState> ls;
        CHECK(!lg::layer_states(f.c, sh.split, ix, sm::KvView{r->views}, r->cells + 1, &ls).empty());   // past the region
        CHECK(st.ensure_cells(*r, 100, err) && r->cells >= 100);
        CHECK(touch(*r, 0, 16, false));
        CHECK(touch(*r, 16, 100, true));
        r->fed.assign(100, 7);
        // the rows turned after a checkpoint: the rollback takes meta back, the rows keep their level
        const sm::KvView kv{r->views};
        const std::vector<int32_t> prompt(100, 7);
        CHECK(st.checkpoint(*r, prompt, err));
        lg::set_row_level(ix, kv, 0, 100, lg::kYarn);
        ((lg::StateMeta*) r->views[(size_t) ix.meta].host.base)->len = -1;
        CHECK(st.restore_checkpoint(*r, err));
        CHECK(lg::row_level(ix, kv, 100) == (ctx > 4096 ? lg::kYarn : lg::kPlain) && lg::row_level(ix, kv, 0) == lg::kPlain);
        CHECK(st.park(*r, err) && st.make_resident(*r, err));
        CHECK(touch(*r, 0, 100, false));
        CHECK(st.save(*r, err));
    }
    saguaro::conv::Store st(spec, *mem, sc);
    CHECK(st.load_dir() == 1);
    const auto recs = st.records();
    CHECK(recs.size() == 1 && st.make_resident(*recs[0], err) && recs[0]->fed.size() == 100);
    if (recs.size() == 1) {
        CHECK(touch(*recs[0], 0, 100, false));
        CHECK(lg::row_level(ix, sm::KvView{recs[0]->views}, 100) == (ctx > 4096 ? lg::kYarn : lg::kPlain));
    }
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("ling_spec_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir / "saves");
    const std::string pack = (dir / "tiny-ling.gguf").string();
    model().write(pack);
    declaration(pack);
    vision(pack, dir);
    store_round(pack, dir / "saves", false, 4096);
    fs::create_directories(dir / "saves-1");
    store_round(pack, dir / "saves-1", true, 16384);
    // the same file with the MTP block: the drafter's parts declared, booked and carried through the store
    const std::string mpack = (dir / "tiny-ling-mtp.gguf").string();
    model("bailingmoe3", true, true).write(mpack);
    declaration_mtp(mpack);
    fs::create_directories(dir / "saves-mtp");
    store_round(mpack, dir / "saves-mtp", false, 4096, true);
    fs::create_directories(dir / "saves-mtp1");
    store_round(mpack, dir / "saves-mtp1", true, 16384, true);
    const auto throws = [&](const Gguf& g, const char* why) {
        g.write(dir / "bad.gguf");
        try {
            lg::read_facts((dir / "bad.gguf").string());
        } catch (const std::exception& e) {
            return has(e.what(), why);
        }
        return false;
    };
    CHECK(throws(model("llama"), "not a bailingmoe3"));
    CHECK(throws(model("bailingmoe3", false), "no routed experts in block 3"));
    // describe() over a header this family will not read: the empty shape with the load's own words as the
    // placement's note, so the host reports the error and not "reports no placement" (issue #65, #67)
    {
        const std::string badp = (dir / "bad-arch.gguf").string();
        model("llama").write(badp);
        sm::ModelConfig bcfg;
        bcfg.pack = badp, bcfg.devices = {0};
        const sm::ModelSpec bs = lg::describe_config(bcfg);
        CHECK(bs.placement.has_value() && bs.placement->layout == "none");
        CHECK(bs.placement.has_value() && !bs.placement->notes.empty() && has(bs.placement->notes[0], "ling:") &&
              has(bs.placement->notes[0], "not a bailingmoe3"));
    }
    if (std::getenv("LING_KEEP")) std::printf("%s\n", pack.c_str());
    else fs::remove_all(dir);
    std::printf("ling_spec_test: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
