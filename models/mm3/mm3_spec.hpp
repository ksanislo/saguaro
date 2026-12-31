// models/mm3/mm3_spec.hpp - the MiniMax-M3.1-Flash family's declaration (docs/design/MM3-ON-HOST.md): the pack's geometry
// and tensors read by the engine's own reader (src/mm3/mm3_pack.hpp, mm3_geo.hpp, mm3_sizes.hpp - no GPU header), the
// conversation's state parts, and the placement: the layer split, each card's weights, buffers and expert slots.
//
// A card ("stage") holds a run of layers and five state parts for them, each `layers` runs of rows by position:
//   k, v        the K / V codes: n_kv x 128 int8 a position a layer (rows rotated, --kv-cache int8: today's default)
//   k_scale, v_scale   their scales: n_kv F32
//   index       the index keys: 128 BF16 (always on the card: every token scores them all)
// With a window (--kv-window) the K / V parts hold their newest positions on the card and the older ones in the host's
// pinned RAM (Tier::both); a prompt chunk copies the host blocks it kept into the gather slots, a token reads them in place.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "mm3_draft_ring.hpp"
#include "mm3_geo.hpp"
#include "mm3_gguf_host.hpp"
#include "mm3_kv_fmt.hpp"
#include "mm3_model.hpp"
#include "mm3_pack.hpp"
#include "mm3_sizes.hpp"
#include "mm3_vision.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace saguaro::model::mm3 {

inline constexpr const char* kFamily = "mm3";
inline constexpr int kMaxRows = 8;         // the engine's conversations at most (mm3_model.cu's load)
inline constexpr int kParts = 5;           // the state parts a stage
inline constexpr int kKvFmt = ::mm3::k::kKvI8;
inline constexpr int64_t kGatherFrom = 32768;   // a context past this may be windowed: gather slots are booked
inline constexpr int64_t kGatherMost = 2048;    // ... at most this many blocks (the rest read over PCIe)
inline constexpr uint64_t kPage = 2ull << 20;   // a device allocation's rounding, a shrinking region's granule
// (mm3-index-elastic-145) The index's cells at the load with the elastic index on (SAGUARO_MM3_INDEX_GROWS): the
// Store's initial_cells default, min(ctx, this).  The layer split prices the index at these cells, as the old engine's
// split prices it at el_pos (src/mm3/mm3_model.cu:2380); the region then grows past them with the conversation.
inline constexpr int64_t kIndexElasticCells = 4096;

// The pack as the engine reads it (its files mapped, not read).
struct Shape {
    ::mm3::Pack pk;
    ::mm3::Geo g{};
    bool gguf = false;
    int64_t trained = 0;
};

inline std::shared_ptr<const Shape> read_shape(const std::string& dir, std::string& err) {
    auto s = std::make_shared<Shape>();
    if (!s->pk.load(dir, err) || !s->g.read(s->pk, err)) return nullptr;
    s->gguf = ::mm3::is_gguf(s->pk);
    s->trained = (int64_t) s->pk.num("max_position_embeddings");
    return s;
}

// The family's own settings (docs/design/MM3-ON-HOST.md's item 2): the host's config names them
// (ModelConfig::settings - "chunk", "staging", "profile", "profile_out"); a setting absent or empty there falls
// back to the family's environment (saguaro-mm3's switches), then the default.  (The serve/ switch-over fills
// the config; until then the environment answers, as before.)
inline std::string setting(const ModelConfig& cfg, const char* key, const char* env_name) {
    const auto it = cfg.settings.find(key);
    if (it != cfg.settings.end() && !it->second.empty()) return it->second;
    const char* v = ::mm3::env(env_name);
    return v == nullptr ? std::string() : std::string(v);
}
inline int setting_int(const ModelConfig& cfg, const char* key, const char* env_name, int def, int lo, int hi) {
    const std::string s = setting(cfg, key, env_name);
    return s.empty() ? def : std::clamp(std::atoi(s.c_str()), lo, hi);
}
inline int chunk_tokens(const ModelConfig& cfg) { return setting_int(cfg, "chunk", "MM3_CHUNK", 1024, 64, 16384); }
inline int staging_slots(const ModelConfig& cfg) { return setting_int(cfg, "staging", "MM3_STAGING", 48, 16, 512); }
// The learned expert profile (src/mm3's --profile): the file the routings load from and, with "profile_out" set,
// the file quiet()'s saves them to (atomically, when the routings moved since the last save).
inline std::string profile_path(const ModelConfig& cfg) { return setting(cfg, "profile", "MM3_PROFILE"); }
inline std::string profile_out_path(const ModelConfig& cfg) { return setting(cfg, "profile_out", "MM3_PROFILE_OUT"); }

// The DSpark draft's switch (ref/RULES.md: a switch OFF until measured on a card): on only when the host's config asks
// for drafts (--draft) and the pack carries a DSpark draft this covers, whose ring geometry fills `ring`.  describe()
// declares the ring's state part and books the draft's bytes with it, bind() loads the engine's draft with it - one
// gate, so the plan and the load agree.  A pack without the draft: false (the placement says why, by name).
inline bool draft_switch(const ModelConfig& cfg, const ::mm3::Pack& pk, ::mm3::DraftRing& ring) {
    return cfg.drafter && cfg.draft > 0 && ::mm3::draft_ring_geometry(pk, ring);
}

struct Stage {
    int dev = 0;
    int begin = 0, end = 0;   // its layers
};

// A routed expert's blob of layer li, bytes (Impl::expert_layout: nine pieces, or a GGUF's three, each aligned).
inline uint64_t expert_bytes(const Shape& s, int li) {
    const std::string e = ::mm3::P + "layers." + std::to_string(li) + ".block_sparse_moe.experts.0.";
    uint64_t b = 0;
    for (const char* r : {"w1", "w3", "w2"})
        for (const char* q : {".weight", ".trellis", ".suh", ".svh"})
            if (const ::mm3::Tensor* t = s.pk.get(e + r + q)) b += ::mm3::up(t->bytes);
    return b;
}

// The gather slots a card (key blocks): a wide prompt read's buffer, none without wide_read.
inline int gather_blocks(const ModelConfig& cfg, int64_t ctx, int blk) {
    return cfg.wide_read && cfg.kv_window != 0 && ctx > kGatherFrom ? (int) std::min<int64_t>(kGatherMost, (ctx + blk - 1) / blk) : 0;
}
inline uint64_t gather_bytes(const ::mm3::Geo& g, int blocks, int64_t ctx) {
    if (blocks <= 0) return 0;
    return (uint64_t) blocks * g.blk * ::mm3::k::kv_bytes(kKvFmt, kKvFmt, (size_t) g.n_kv) +
           ((uint64_t) (ctx + g.blk - 1) / g.blk + 1) * 4 + 6 * kPage;
}

inline uint64_t kv_layer_bytes(const ::mm3::Geo& g) {   // a layer's state of one position
    return ::mm3::k::kv_bytes(kKvFmt, kKvFmt, (size_t) g.n_kv) + (uint64_t) g.ix_dim * 2;
}

// The device buffers of a prompt chunk of T tokens (mm3_model.cu's load, the same list) and of a token's window.
inline uint64_t chunk_buffers(const Shape& s, int T, int64_t ctx) {
    const ::mm3::Geo& g = s.g;
    const uint64_t t = (uint64_t) T, dim = (uint64_t) g.dim, k = (uint64_t) g.k_exp;
    const uint64_t ffmax = (uint64_t) std::max({g.ff_dense, g.ff_shared, g.ff});
    const uint64_t heads = (uint64_t) g.n_head * g.hd, kvh = (uint64_t) g.n_kv * g.hd, nblk = (uint64_t) (ctx + g.blk - 1) / g.blk;
    uint64_t f = t * (5 * dim + 2 * heads + 2 * kvh + (uint64_t) (g.ix_heads + 1) * g.ix_dim + 2 * ffmax + g.n_exp + k + k * dim);
    f += t * g.ix_heads * (nblk + g.topk) + t * (1 + 3 * k);                      // (block scores, the kept blocks, ids)
    uint64_t b = f * 4 + t * (dim + heads) * 2 + std::max(t * k * g.ff, t * ffmax) * 2;
    b += 16ull * 8 * (g.ff + dim) * 4;                                            // (a window's experts)
    if (const int sp = ::mm3::attn_splits_of(g); sp > 1) b += 16ull * g.n_kv * sp * 16 * 130 * 4;   // (its attention's parts)
    // the small fixed ones: bounds, inv_dev, cpu_d, plan_d, turbo_d, win_plan_d, prof_d, a host-free layer's exp_tab
    b += (uint64_t) (g.n_exp + 1 + g.n_rot / 2 + g.dim + 4) * 4 + 16 * 8 + 16 + (16 * 8 * (8 * 2 + 4 * 3) + 64);
    b += (uint64_t) g.n_layers * g.n_exp * (4 + 8);
    if (s.gguf) b += 4ull * g.ix_heads * g.ix_dim * dim;                          // (an indexer projection in F32)
    return b;
}

inline const ::mm3::Tensor* head_tensor(const Shape& s) {
    return s.pk.get(s.gguf ? "language_model.lm_head.weight" : "language_model.lm_head.trellis");
}

// (split-free-room-145 step 1, REPORT-int-review4-144's L1) The card's room the split prices: the measured free
// bytes when known, else the total (exec::plan_room_bytes) - a card with a desktop on it gets the share its
// free room holds, not its total.  The fixed split in the config still wins; equal free room keeps today's split.
inline uint64_t card_vram(const ModelConfig& cfg, int dev) {
    for (const exec::DeviceFact& d : cfg.topology.devices)
        if (d.id == dev) return exec::plan_room_bytes(d);
    return 0;
}

// (mm3-index-elastic-145, SAGUARO_MM3_INDEX_GROWS=1) The sparse attention's index keys grow with the conversation
// instead of being kept for the whole context: the plan books the index part's card share at the load's cells only
// (StatePart::grows, host_plan.hpp's card_demand leaves it out of the whole-context guarantee), the experts give way
// as the region grows (Model::give_way, already wired for this family), and the layer split prices the index at
// kIndexElasticCells as the old engine's split prices it at el_pos.  Off until measured on a card (ref/RULES.md:7):
// the index kept for the whole context (Tier::vram, the 1.82 GiB at 131072 of the room audit's section 3) as before.
inline bool index_grows_on() {
    const char* e = std::getenv("SAGUARO_MM3_INDEX_GROWS");
    return e != nullptr && std::atoi(e) == 1;
}

// The layers over the cards by what each needs against each card's memory (the engine's split_layers); empty + why.
inline std::vector<Stage> stages_of(const Shape& s, const ModelConfig& cfg, int64_t ctx, std::string& why) {
    const ::mm3::Geo& g = s.g;
    const std::vector<int> devs = cfg.devices.empty() ? std::vector<int>{0} : cfg.devices;
    // (mm3-index-elastic-145) with the elastic index on the split prices the index at the load's cells (the old engine's
    // min(ctx, el_pos), mm3_model.cu:2380), the K/V at the whole context as before; off, the state term below is the
    // whole-context expression it always was, byte for byte.
    const bool grows = index_grows_on();
    const double par = (double) std::max(1, cfg.parallel);
    std::vector<double> w, cap;
    for (int li = 0; li < g.n_layers; ++li) {
        const double state = grows
                                 ? par * ((double) ::mm3::k::kv_bytes(kKvFmt, kKvFmt, (size_t) g.n_kv) * (double) ctx +
                                          (double) g.ix_dim * 2.0 * (double) std::min<int64_t>(ctx, kIndexElasticCells))
                                 : par * (double) ctx * (double) kv_layer_bytes(g);
        w.push_back((double) ::mm3::dense_bytes(s.pk, g, li) +
                    (g.moe[(size_t) li] ? (double) g.n_exp * (double) expert_bytes(s, li) : 0.0) + state);
    }
    bool known = true;
    for (int d : devs) known = known && card_vram(cfg, d) > 0;
    for (size_t i = 0; i < devs.size(); ++i) {
        const double all = known ? (double) card_vram(cfg, devs[i]) : 16.0 * (1u << 30);   // (no facts: equal cards)
        const ::mm3::Tensor* h = head_tensor(s);
        const double head = i + 1 == devs.size() ? (h ? (double) h->bytes : 0.0) + 32.0 * g.vocab * 4 : 0.0;
        cap.push_back(std::max(all - head, 0.05 * all));
    }
    const std::vector<int> at = ::mm3::split_layers(w, cap);
    std::vector<Stage> st;
    for (size_t i = 0; i < devs.size(); ++i) {
        Stage x;
        x.dev = devs[i];
        x.begin = (int) (std::lower_bound(at.begin(), at.end(), (int) i) - at.begin());
        x.end = (int) (std::upper_bound(at.begin(), at.end(), (int) i) - at.begin());
        if (x.begin == x.end) {
            why = "mm3: card " + std::to_string(x.dev) + " gets no layer of the " + std::to_string(g.n_layers) + ": name fewer cards";
            return {};
        }
        st.push_back(x);
    }
    return st;
}

// (mm3-joined-144 step 4, unit 8, SAGUARO_MM3_DEV_LOGITS=1) The logits window stays on the head's card: the
// placement says so, the host puts its window (and its picker) there, and the engine's copy stays card to card
// (mm3_model.cu's chunk_).  Off until measured on a card: the window in host memory, the picks on the host, as
// the units before had it - models/hy4's unit 2 (SAGUARO_HY4_DEV_LOGITS), the same shape.
inline bool dev_logits_on() {
    const char* e = std::getenv("SAGUARO_MM3_DEV_LOGITS");
    return e != nullptr && std::atoi(e) == 1;
}

// (mm3-stages-144 unit 6, SAGUARO_MM3_STAGES=1) Several stages at once and a read beside the steps: the host's
// lanes over the engine's pipe_tick (models/mm3/mm3_stages.hpp's StagesDrive), the prompt read through read_begin /
// read_landed / read_finish beside the answers.  On by default (two T4: two chats 3.2 tok/s each, before 3.0); 0: one
// step at a time through forward, the read blocking.  The pipeline's logits come back to the host (pipe_tick's D2H), so
// it does not combine with the logits window on the card - refusal_of says so by name.
inline bool stages_on() {
    const char* e = std::getenv("SAGUARO_MM3_STAGES");
    return e == nullptr || *e == 0 ? !dev_logits_on() : std::atoi(e) == 1;
}

// Why this family cannot serve the config (empty: it can).
inline std::string refusal_of(const ModelConfig& cfg) {
    if (cfg.parallel > kMaxRows)
        return "mm3: at most " + std::to_string(kMaxRows) + " conversations at once (--parallel " + std::to_string(cfg.parallel) + ")";
    // (mm3-stages-144 unit 6: the pipeline's logits come back to the host - pipe_tick's D2H - so a window on the card
    //  is not served yet; the two switches together are refused by name, not silently downgraded)
    if (stages_on() && dev_logits_on())
        return "mm3: SAGUARO_MM3_STAGES and SAGUARO_MM3_DEV_LOGITS are not combined yet (the pipeline's logits come back to the host)";
    // (the DSpark draft is on the model host now - unit 5; prompt lookup is not, and stays refused here)
    if (cfg.lookup)
        return "mm3: prompt lookup is not on the model host yet";
    if (cfg.tp > 1) return "mm3: tensor parallel is not on the model host yet";
    if (!cfg.layout.empty() && cfg.layout != "layer-split") return "mm3: no layout '" + cfg.layout + "' (layer-split)";
    if (::mm3::env("MM3_IC_STREAM") != nullptr) return "mm3: SAGUARO_MM3_IC_STREAM is not on the model host";
    for (const exec::DeviceFact& d : cfg.topology.devices)
        if (d.cc_major > 0 && d.cc_major < 7)
            return "mm3: card " + std::to_string(d.id) + " is below compute capability 7.0 (a V100 or newer)";
    return {};
}

inline ModelSpec empty_spec() {
    ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = "minimax-m3";
    return s;
}

inline ModelSpec describe(const Shape& sh, const ModelConfig& cfg) {
    const ::mm3::Geo& g = sh.g;
    ModelSpec s = empty_spec();
    s.info.name = sh.pk.str("quant_name", "MiniMax-M3.1-Flash");
    s.info.trained_context = sh.trained;
    s.info.vocab = g.vocab;
    s.info.layers = g.n_layers;
    s.caps.layer_pause = false;
    s.caps.kv_host_tier = true;
    s.caps.parallel = {ParallelMode::layer_split, ParallelMode::cpu_lane};
    s.answer_reserve = 32768;
    for (const config::FamilyAnswerReserve& r : config::kAnswerReserve)
        if (std::string_view(r.family) == kFamily) s.answer_reserve = r.cells;

    const int64_t ctx = cfg.max_context > 0 ? cfg.max_context : sh.trained;
    Placement pl;
    pl.layout = "layer-split";
    pl.logits_dev = -1;   // (the engine reads the head's rows back; the host picks - SAGUARO_MM3_DEV_LOGITS=1 below
                          //  moves the window to the head's card, mm3-joined-144 step 4)
    std::string why = refusal_of(cfg);
    const std::vector<Stage> st = why.empty() ? stages_of(sh, cfg, ctx, why) : std::vector<Stage>{};
    if (!why.empty()) {
        pl.notes.push_back(why);
        s.placement = pl;
        return s;
    }
    const int T = chunk_tokens(cfg), slots = staging_slots(cfg);
    // (unit 5: the DSpark draft - its ring is a state part of its own and its weights and taps are booked on the
    // head card, one gate (draft_switch) for the declaration here and the load in bind())
    ::mm3::DraftRing ring;
    const bool draft_asked = cfg.drafter && cfg.draft > 0;
    const bool have_ring = draft_switch(cfg, sh.pk, ring);
    if (draft_asked && !have_ring)
        pl.notes.push_back("mm3: --draft " + std::to_string(cfg.draft) +
                           " asked and the pack carries no DSpark draft - serving text only");
    for (size_t i = 0; i < st.size(); ++i) {
        const Stage& x = st[i];
        const bool last = i + 1 == st.size();
        DevicePlace d;
        d.dev = x.dev;
        for (const exec::DeviceFact& f : cfg.topology.devices)
            if (f.id == x.dev) d.numa = f.numa_node;
        d.layers = {x.begin, x.end};
        d.role = "stage " + std::to_string(i) + " layers " + std::to_string(x.begin) + "-" + std::to_string(x.end - 1);
        uint64_t blob = 0, big = 0;
        int moe = 0;
        for (int li = x.begin; li < x.end; ++li) {
            d.weight_bytes += ::mm3::dense_bytes(sh.pk, g, li);
            const std::string pre = ::mm3::P + "layers." + std::to_string(li) + ".";
            for (auto it = sh.pk.t.lower_bound(pre); it != sh.pk.t.end() && it->first.compare(0, pre.size(), pre) == 0; ++it)
                big += it->first.find(".experts.") == std::string::npos && it->second.bytes >= (1u << 20) ? 1 : 0;
            if (!g.moe[(size_t) li]) continue;
            ++moe;
            const uint64_t e = expert_bytes(sh, li);
            blob = std::max(blob, e);
            s.experts.push_back({{li, li + 1}, g.n_exp, e, sh.pk.str("gguf.experts", "EXL3"), 0});
        }
        if (last) {
            if (const ::mm3::Tensor* h = head_tensor(sh)) d.weight_bytes += h->bytes;
            d.weight_bytes += (uint64_t) g.dim * 4;
        }
        s.must.push_back({"dense", d.weight_bytes, sh.pk.str("gguf.dense", "EXL3"), {x.begin, x.end}});
        d.work_bytes = chunk_buffers(sh, T, ctx) + (moe ? (uint64_t) slots * blob : 0) + (last ? 32ull * g.vocab * 4 : 0);
        // (unit 5: the draft's own bytes - its MXFP8 matrices and its taps buffer - live on the head card, so the
        // plan books them here; the ring itself is the state part below, which the planner books per conversation)
        if (last && have_ring)
            d.work_bytes += ::mm3::draft_plan_bytes(sh.pk, T, true) + ::mm3::draft_taps_bytes(sh.pk, T);
        d.read_bytes = gather_bytes(g, gather_blocks(cfg, ctx, g.blk), ctx);
        d.work_bytes += d.read_bytes;
        d.scratch_bytes = sh.gguf ? ::mm3::gg::scratch_bytes() : (160ull << 20);   // (EXL3: conservative headroom; the shared exl3's prepare() takes its own per-stream scratch)
        d.slack_bytes = (big + 40 + (uint64_t) moe) * kPage;   // (big matrices, ~40 buffers, each layer's expert region)
        d.host_bytes = 4 * blob + (uint64_t) T * g.dim * 4 + (last ? 32ull * g.vocab * 4 : 0) + (16ull << 20);
        if (moe) {
            d.cache_slot_bytes = blob;
            d.cache_slots = (int64_t) moe * g.n_exp;
            d.cache_min_slots = moe;   // (Model::give_way leaves each layer one)
        }
        pl.devices.push_back(d);

        const uint64_t n = (uint64_t) (x.end - x.begin);
        auto part = [&](const char* name, uint64_t row, Tier tiers = Tier::both, bool grows_part = false) {
            StatePart p;
            p.name = std::string(name) + "." + std::to_string(i);
            p.tiers = tiers;
            p.bytes_per_cell = n * row;
            p.layers = {x.begin, x.end};
            p.dev = x.dev;
            p.blocks = (int) n;
            p.grows = grows_part;
            s.state.push_back(p);
        };
        part("k", (uint64_t) g.n_kv * ::mm3::k::kv_code_bytes(kKvFmt));
        part("k_scale", (uint64_t) g.n_kv * ::mm3::k::kv_scale_bytes(kKvFmt));
        part("v", (uint64_t) g.n_kv * ::mm3::k::kv_code_bytes(kKvFmt));
        part("v_scale", (uint64_t) g.n_kv * ::mm3::k::kv_scale_bytes(kKvFmt));
        // (mm3-index-elastic-145) the index keys: with SAGUARO_MM3_INDEX_GROWS=1 a growing part (StatePart::grows) the
        // plan books at the load's cells only; off, Tier::vram at the whole context as every unit before had it.
        part("index", (uint64_t) g.ix_dim * 2, Tier::vram, index_grows_on());
    }
    // (mm3-index-elastic-145: SAGUARO_MM3_INDEX_GROWS=1 - the index keys grow with the conversation; the load's one
    // line names it, as the dev-logits and DSpark notes do)
    if (index_grows_on())
        pl.notes.push_back("the index keys grow with the conversation (SAGUARO_MM3_INDEX_GROWS=1): the plan books the "
                           "index at the load's cells, not the whole context, and the experts give way as the region grows");
    // (mm3-joined-144 step 4, unit 8: SAGUARO_MM3_DEV_LOGITS=1 - the logits window stays on the head's card (the
    // last stage's, where the head's rows and the draft are); the host puts its window and its picker there and
    // the engine's copy stays card to card.  Off until measured: host memory, the picks on the host, as before.)
    if (dev_logits_on() && !st.empty()) {
        pl.logits_dev = st.back().dev;
        pl.notes.push_back("the logits window stays on the card " + std::to_string(st.back().dev) +
                           " (SAGUARO_MM3_DEV_LOGITS=1): the picks run there too");
    }
    // (unit 5: the DSpark ring - one fixed state part per conversation on the head card (the last stage), which the
    // draft binds per call and the store moves whole; the planner books fixed_bytes x rows with it.  layers spans the
    // model's layers as Hy4's rings do - a fixed part's layers are not read per cell - and blocks is 1: one run.)
    if (have_ring) {
        StatePart rp;
        rp.name = "dspark_ring";
        rp.tiers = Tier::vram;
        rp.bytes_per_cell = 0;
        rp.fixed_bytes = ring.bytes;
        rp.layers = {0, g.n_layers};
        rp.dev = st.back().dev;
        rp.blocks = 1;
        s.state.push_back(rp);
        s.caps.drafts = {DraftKind::dspark};
        pl.notes.push_back("DSpark draft: ring " + std::to_string(ring.bytes >> 20) +
                           " MB a conversation on card " + std::to_string(st.back().dev) +
                           ", the draft's weights and taps booked on that card");
    }
    for (const auto& e : s.experts) pl.expert_ram_bytes += e.bytes_per_expert * (uint64_t) (e.layers.end - e.layers.begin) * (uint64_t) e.n;
    pl.expert_ram_pinned = true;
    pl.notes.push_back("experts past the cards' slots: a pinned pool in RAM and the CPU lane, then the model's files");
    pl.notes.push_back("prompt chunk " + std::to_string(T) + " tokens, " + std::to_string(slots) + " staging slots a card");
    if (!profile_path(cfg).empty()) pl.notes.push_back("expert profile " + profile_path(cfg) + ": the most routed experts stay in VRAM");
    // (unit 4: the tower in the pack itself - the host's picture fact: the loan of VRAM an encode takes (the
    // engine's tower's room, mm3_vision.hpp's figures) and the tokens-per-picture rule the picture step counts.
    // A pack whose tower's geometry is unexpected serves text only, saying why, by name.)
    if (::mm3::vision_in_pack(sh.pk)) {
        ::mm3::VisionGeo vg;
        std::string verr;
        if (::mm3::vision_geometry(sh.pk, vg, verr)) {
            s.caps.images = true;
            VisionSpec v;
            v.peak_bytes = ::mm3::vision_room_max(vg);
            v.tokens_per_picture = (int) ::mm3::vision_tokens_per_picture(vg);
            v.served = true;   // (the engine's tower encodes: the family's Mm3Tower)
            v.on_card = true;
            v.in_pack = true;
            s.vision = v;
        } else {
            pl.notes.push_back("mm3: the pack's vision tower is not served: " + verr);
        }
    }
    s.placement = pl;
    return s;
}

// (ARCH 3: total - an unreadable pack gives a placement that says why; bind() fails on the same words)
inline ModelSpec describe_config(const ModelConfig& cfg) {
    std::string err;
    if (const auto s = read_shape(cfg.pack, err)) return describe(*s, cfg);
    ModelSpec e = empty_spec();
    e.placement = Placement{};
    e.placement->notes.push_back("mm3: " + err);
    return e;
}

// ---- one conversation's parts (ModelSpec::state's order) as the engine's per-layer caches, for a call that writes
// positions [pos, cells): [0, split) in host memory, [split, cells) in VRAM, every pointer position 0's.
inline bool layer_caches(const ModelSpec& s, const KvView& kv, int64_t pos, int64_t cells, std::vector<::mm3::HostKv>& out,
                         std::string& err) {
    if (kv.parts.size() != s.state.size()) {
        err = "mm3: " + std::to_string(kv.parts.size()) + " state parts, not the declared " + std::to_string(s.state.size());
        return false;
    }
    out.assign((size_t) s.info.layers, {});
    const int64_t split = s.state.empty() ? 0 : kv.parts[0].split;
    if (split > pos) {
        err = "mm3: position " + std::to_string(pos) + " is below the K/V window (" + std::to_string(split) + ")";
        return false;
    }
    for (size_t i = 0; i < s.state.size(); ++i) {
        const StatePart& p = s.state[i];
        // (unit 5: a fixed part - the DSpark ring - is not a per-layer cache: it has no cells to position and the
        // draft binds it apart, so it is not routed into the layers' caches here)
        if (p.bytes_per_cell == 0) continue;
        const PartView& v = kv.parts[i];
        const int64_t sp = p.tiers == Tier::both ? split : 0;
        if (v.split != sp || v.vram.base == nullptr || sp + v.vram.cells < cells || v.vram.dev != p.dev ||
            (sp > 0 && (v.host.base == nullptr || v.host.cells < sp))) {
            err = "mm3: part " + p.name + " does not hold positions 0-" + std::to_string(cells - 1) + " on card " + std::to_string(p.dev);
            return false;
        }
        const uint64_t row = p.bytes_per_cell / (uint64_t) p.blocks;
        const uint64_t run = row * (uint64_t) v.vram.cells, hrun = row * (uint64_t) v.host.cells;
        for (int b = 0; b < p.blocks; ++b) {
            uint8_t* at = (uint8_t*) ((uintptr_t) v.vram.base + (uint64_t) b * run - (uint64_t) sp * row);
            uint8_t* old = sp > 0 ? (uint8_t*) v.host.base + (uint64_t) b * hrun : nullptr;
            ::mm3::HostKv& h = out[(size_t) (p.layers.begin + b)];
            h.split = (int) split;
            switch (i % kParts) {
                case 0: h.kc = at, h.hkc = old; break;
                case 1: h.ks = at, h.hks = old; break;
                case 2: h.vc = at, h.hvc = old; break;
                case 3: h.vs = at, h.hvs = old; break;
                default: h.ic = (uint16_t*) at; break;
            }
        }
    }
    return true;
}

}  // namespace saguaro::model::mm3
