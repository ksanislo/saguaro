// models/ik2/ik2_spec.hpp - the Inkling 2 family's declaration (docs/design/IK2-ON-HOST.md): geometry and sizes from the
// GGUF's headers, the conversation's parts, the placement on one card or as tensor parallel over a pair. No device.
//
// Per member m (a card), in this order:
//   kv_global@m  per cell: the full-attention visits' K and V, runs [visit i][K, V], a row (KV / tp) x D values
//   kv_ring@m    fixed: the sliding visits' rings, [visit i][K, V][window + chunk rows]
//   conv_hist@m  fixed: every visit's short-conv histories, floats [3][KVD] k, [3][KVD] v, [3][C] attn, [3][C] mlp
// conv_hist is recurrent: a conversation continues only at its own length or at a checkpoint.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "../../src/ik2/ik2_config.hpp"
#include "saguaro/artifact/gguf_source.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace saguaro::model::ik2 {

inline constexpr const char* kFamily = "ik2";
inline constexpr int kChunk = 2048;          // the engine's --chunk default (Geometry::chunk: the config's)
inline constexpr int kPartsPerMember = 5;    // kv_global, kv_ring, conv_hist, draft_rec, draft_meta
inline constexpr int kDraftRecConvs = 4;     // the verify window's records: every visit's k, v, attn and mlp convs
inline constexpr int kDraftRecOld = 3;       // rec_old: the conv history's rows before the window
inline constexpr int kDraftRecX = 8;         // rec_x: the window's inputs (the block path's kBlock, ik2_draft.hpp)
inline constexpr uint64_t kRamHeadroom = 2ull << 30;   // the RAM left to the system beside the experts
inline constexpr uint64_t kReserve = 3ull << 29;   // the room the engine keeps beside weights at load (ik2_main.cu)

// (ik2-pictures-144: the picture reader's VRAM while it encodes - the T4 measurement docs/INKLING2.md's section 10
// keeps ("The encoder measures 1.29 GB on a T4 (4,096 image tokens; once, kept in vision-memory.json)"), booked as
// 1290 MiB.  The planner counts it in must(d) (D-031) and the broker lends it while an encode runs; between encodes
// nothing stands (Q9).  The reader's own input cap is 4,096 image tokens (tools/vision/inkling2v_patch.py's
// set_limit_image_tokens(1, 4096)) - the seat's tokens_per_picture, the worst case the loan is sized against.)
inline constexpr uint64_t kVisionLoan = 1290ull << 20;
inline constexpr int kPictureTokens = 4096;

// (ik2-drive: SAGUARO_IK2_HOST_DRIVE, OFF until measured - the family and the engine read it alike: the experts the
// RAM does not hold are read from the pack file, a give-way returns the store's RAM, and the cache path - every
// expert copy issued by the host - serves them.  With it off everything is as before this unit.)
inline bool host_drive() {
    const char* v = std::getenv("SAGUARO_IK2_HOST_DRIVE");
    return v && *v && std::atoi(v) != 0;
}
// (ik2-room-144: SAGUARO_IK2_HOST_GIVE, on by default since 078611112f - the engine reads it at its load
// (ik2_main.cu:13263, =0 the only off) and sizes the offload cache with the state at the load's cells.  The family
// reads it the same way (ik2_spec.hpp's own read, as host_drive's): with it on the plan prices the load the way the
// engine sizes it - auto_chunk's K/V at the load's cells, describe's cache at the engine's merged pool's size, and
// the host's cache_fit books the cache past what the load takes (host_plan.hpp).  With it off every figure is as
// before this unit.)
inline bool host_give() {
    const char* v = std::getenv("SAGUARO_IK2_HOST_GIVE");
    return !v || !*v || std::atoi(v) != 0;
}
// The drive's read cache: whole slots of the largest expert's size (SAGUARO_IK2_DRIVE_SLOTS of them, 8 by default).
// What the plan books beside the store (Placement::expert_file_bytes).
inline constexpr uint64_t kDriveSlotsDefault = 8;
inline uint64_t drive_slots() {
    const char* v = std::getenv("SAGUARO_IK2_DRIVE_SLOTS");
    const long long n = v && *v ? std::atoll(v) : 0;
    return n > 0 ? (uint64_t) n : kDriveSlotsDefault;
}
// The staging's bytes the plan books: the slots x the largest expert in whole pages (file_slot_bytes' own rounding).
inline uint64_t drive_cache_bytes(uint64_t expert_max) { return drive_slots() * ((expert_max + 4095) / 4096 * 4096); }

struct Geometry {
    ::ik2::metal::Ik2Config c;
    std::string architecture, name;
    int64_t trained_context = 0;
    uint64_t dense_bytes = 0, expert_bytes = 0;
    uint64_t expert_max = 0;                 // the largest expert (gate, up and down)
    uint64_t expert_slot = 0;                // a cache slot on average: the engine has a pool per expert size
    std::vector<uint64_t> layer_expert;      // [n_layer]: one expert of the layer
    std::string dense_quant, expert_quant;
    std::vector<int> visit_layer;            // [n_visit]: the layer a visit runs
    int n_full = 0, n_slide = 0;             // the visits by kind
    int chunk = kChunk;                      // the tokens a read pass takes at most: the work buffers, the sliding rings
    void set_chunk(int asked) { chunk = asked > 0 ? std::clamp(asked, 256, 8192) : kChunk; }

    bool sliding(int visit) const { return c.sliding[(size_t) visit_layer[(size_t) visit]] != 0; }
};

// A tensor's bytes; the shared reader has no NVFP4 geometry (64 values in 36 bytes, ik2_kernels.cu's block_bytes).
inline uint64_t tensor_bytes(const artifact::TensorRef& t) {
    if (t.bytes || t.type != 40) return t.bytes;
    uint64_t n = 1;
    for (uint64_t d : t.shape) n *= d;
    return n / 64 * 36;
}

inline bool read_geometry(const std::string& pack, Geometry& g, std::string& err) {
    char magic[6] = {};
    if (std::ifstream(pack, std::ios::binary).read(magic, 6) && !std::memcmp(magic, "STRATA", 6)) {
        err = pack + " is a Strata pack: the host path reads Inkling 2 from a GGUF so far";
        return false;
    }
    ::ik2::metal::ModelFile f;               // (its metadata; the tensors over every shard below)
    if (!f.open(pack, err)) return false;
    if (!::ik2::metal::parse_config(f, g.c, err)) return false;
    auto src = artifact::GgufSource::create(pack, err);
    if (!src) return false;
    uint64_t dense_max = 0, exp_max = 0;
    std::vector<uint64_t> layer((size_t) g.c.n_layer, 0);
    for (const artifact::TensorRef& t : src->tensors()) {
        const uint64_t b = tensor_bytes(t);
        if (!b) {
            err = "tensor " + t.name + " has type " + t.type_name + ", which this family does not size";
            return false;
        }
        if (t.name == "token_embd.weight") continue;   // (host memory)
        const bool ex = t.name.find("_exps.weight") != std::string::npos;
        (ex ? g.expert_bytes : g.dense_bytes) += b;
        if (ex)
            if (const int l = std::atoi(t.name.c_str() + 4); l >= 0 && l < g.c.n_layer) layer[(size_t) l] += b;   // blk.<l>.
        if (b > (ex ? exp_max : dense_max)) (ex ? exp_max : dense_max) = b, (ex ? g.expert_quant : g.dense_quant) = t.type_name;
        if (t.name == "output.weight" && !t.shape.empty()) {
            uint64_t n = 1;
            for (uint64_t d : t.shape) n *= d;
            g.c.n_rows = (int) (n / (uint64_t) g.c.C);
        }
    }
    if (!g.expert_bytes || g.c.n_rows < g.c.n_vocab) {
        err = pack + " has no routed experts or no output head of its vocabulary";
        return false;
    }
    g.layer_expert.clear();
    for (uint64_t b : layer) g.layer_expert.push_back(b / (uint64_t) g.c.E);
    g.expert_max = *std::max_element(g.layer_expert.begin(), g.layer_expert.end());
    for (uint64_t e : g.layer_expert) g.expert_slot += (e + 255) / 256 * 256;
    g.expert_slot = (g.expert_slot / (uint64_t) g.c.n_layer + 511) / 256 * 256;
    const auto* a = f.get("general.architecture");
    g.architecture = a->str;
    const auto* nm = f.get("general.name");
    g.name = nm && !nm->str.empty() ? nm->str : std::filesystem::path(pack).stem().string();
    const auto* ct = f.get(g.architecture + ".context_length");
    g.trained_context = ct ? (int64_t) ct->num : 262144;
    const int n_core = g.c.core1 - g.c.core0;
    for (int v = 0; v < g.c.n_visit; ++v) {
        int l = v;
        if (g.c.n_pass > 1 && v >= g.c.core0)
            l = v < g.c.core0 + g.c.n_pass * n_core ? g.c.core0 + (v - g.c.core0) % n_core : v - (g.c.n_pass - 1) * n_core;
        g.visit_layer.push_back(l);
        (g.c.sliding[(size_t) l] ? g.n_slide : g.n_full) += 1;
    }
    return true;
}

// The K/V's bytes a value as the engine reads SAGUARO_IK2_KV (0: a format the host does not hold yet).
inline int kv_value_bytes() {
    const char* e = std::getenv("SAGUARO_IK2_KV");
    const std::string s = e ? e : "f16";
    return s == "fp8" || s == "e4m3" ? 1 : s == "f16" || s == "fp16" || s.empty() ? 2 : 0;
}

inline int64_t context_of(const ModelConfig& cfg, const Geometry& g) {
    return cfg.max_context > 0 ? cfg.max_context : g.trained_context;
}
// (ik2-kvstream-144, docs/design/IK2-ON-HOST.md unit 5: the K/V window. The host's Store keeps the newest cells of
// kv_global on the card and the older ones in its pinned host tier (Tier::both; runtime/conv's store.hpp window rule,
// the shape QFN's --kv-resident, GLM's glm-kvwindow and mm3's K/V window run). The engine's own --kv-streaming ring
// is never used here (the hosted load passes it "off", ik2_main.cu's ik2::host::load): the family reads the host rows
// through the split (ik2_state.cpp's visit_states). 0: no window - every cell in VRAM and the plan byte-identical to
// before this unit. The window is one card's: a pair runs tensor parallel, where the old engine refuses --tp with
// --kv-streaming on (ik2_main.cu:12486), so kv_global stays Tier::vram under tp2.)
inline int64_t window_cells(const ModelConfig& cfg, int64_t ctx) {
    return cfg.kv_window > 0 && cfg.kv_window < ctx ? cfg.kv_window : 0;
}
// The cells at the load (ik2-give, unit 3 step 1): the conversations' first state size - the host's plan books
// them at `--cells`, else the ceiling's 4096 (host_main.cpp's cells0).  The family does not see `--cells`, so it
// takes the default; a host run with a different `--cells` books a keep_now above or below the truth, and the
// give-way covers the difference (it gives down to its floor and takes back to the load's size).
inline int64_t load_cells(int64_t ctx) {
    return std::min<int64_t>(ctx > 0 ? ctx : 0, 4096);
}
inline int64_t ring_rows(const Geometry& g, int64_t ctx) {
    return std::min<int64_t>(ctx, g.c.window + g.chunk);
}

// The verify window's conv records' bytes, a member's (docs/design/IK2-ON-HOST.md unit 2): every visit's four convs'
// rec_old ([kDraftRecOld][C']) and rec_x ([kDraftRecX][C']) - the engine's block path (ik2_main.cu's conv_block)
// writes them and block_rollback reads them to undo a partly accepted window. Two convs of KD (k, v) and two of C
// (attn, mlp) a visit, the engine's cc = {KD, KD, C, C}.
inline uint64_t draft_rec_bytes(const Geometry& g, int tp) {
    const uint64_t KD = (uint64_t) (g.c.KV / tp) * g.c.D, C = g.c.C;
    return (uint64_t) g.c.n_visit * (uint64_t) (kDraftRecOld + kDraftRecX) * (2 * KD + 2 * C) * 4;
}

// The conversation's verify-window position: the draft_meta part's bytes, host memory the family reads and writes
// directly (NemoChonk keeps its window's base and count the same way, nc_state.hpp's Meta). win_base the last window's
// first position (-1: no window), win_n its width; a call whose position falls inside the window continues it and the
// engine rolls the convs back through it (ik2_host.hpp's window()).
struct DraftMeta {
    int64_t win_base = -1;
    int32_t win_n = 0;
    int32_t pad = 0;
};
static_assert(sizeof(DraftMeta) == 16, "draft_meta is 16 bytes");
inline constexpr uint64_t kDraftMetaBytes = sizeof(DraftMeta);

// The cards: one, or a pair as tensor parallel. Empty `why`: `tp` is the width.
inline std::string layout_of(const ModelConfig& cfg, const Geometry& g, int& tp) {
    const int n = std::max<int>(1, (int) cfg.devices.size());
    const std::string l = cfg.layout.empty() || cfg.layout == "exec" ? (n == 2 ? "tp2" : "single") : cfg.layout;
    tp = l == "tp2" ? 2 : 1;
    if (l != "single" && l != "tp2") return "no Inkling 2 layout '" + l + "' on the host (single, tp2)";
    if (n != tp) return "layout " + l + " takes " + std::to_string(tp) + " card(s), " + std::to_string(n) + " named";
    for (int i = 0; i < (int) cfg.devices.size(); ++i)
        if (cfg.devices[(size_t) i] != i) return "the engine numbers its cards from 0: choose cards with CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES";
    if (tp > 1 && (g.c.KV % tp || g.c.F % tp || (g.c.H / tp) * g.c.D % 128)) return "the heads or the experts' width do not divide by " + std::to_string(tp);
    if (kv_value_bytes() == 0) return "SAGUARO_IK2_KV must be f16 or fp8 on the host";
    return "";
}

// The VRAM one member allocates at load beside the weights: ik2_main.cu's "the work buffers" in its order, at the hosted
// chunk and with no layer-major pass (T_sup 0), with the grouped batch prefill's tiles (W.ex16 / W.w16, :14292) booked -
// the cards the host runs all take the !grp path (g_grp false below sm_80 on NVIDIA and on HIP, ik2_main.cu:12876 /
// :12502), so those two stand and the FP16 terms' 5 C and 2 F C are exact for them; where the grouped path runs (sm_80
// and above, grp_all) the engine takes less by ex16 + w16 and this stays their upper bound.  dense16 - a layer's dense
// products' FP16 decode - is booked in no term: the host keeps the dense weights as the GGUF's blocks on every path
// (g_dense_q8, ik2_main.cu:13140 / :13213; a --tp member's rows die without them, :1124), so it survives only in the
// Pascal term's upcasts.  The pair's extra terms are tp_init's (ik2_main.cu:9959): the receive slots and the send
// slots' two [C]; W.tp_h / W.xq16_sup belong to the older SAGUARO_IK2_TP / _EP modes the host refuses
// (serve/families/ik2.py's REFUSED_ENV; dual() is those two, ik2_main.cu:502), so they are booked in none.
// Where a path takes less (the offload path's compact buffers), the larger.
// `window` > 0 (ik2-kvstream-144): the K/V window is on - the engine's staging pair is booked too (its own --kv-streaming
// books the same figure as the swing visit's VRAM, ik2_main.cu:12927's vis_b): a prompt chunk's attention over a host
// visit reads every row many times, so the rows so far go to one VRAM staging pair first and the kernels read those
// (ik2_main.cu:3180's comment); the pair holds one visit's K and V over the whole context.
inline uint64_t work_bytes(const Geometry& g, int64_t ctx, int tp, bool pre_volta = false, int64_t window = 0) {
    const auto& c = g.c;
    const uint64_t T = (uint64_t) g.chunk, C = c.C, H = c.H / tp, KV = c.KV / tp, HD = H * c.D, KD = KV * c.D, F = c.F / tp, S = T * c.K, E = c.E;
    const uint64_t R = H * (uint64_t) c.d_rel, dense16 = (2 * HD + 2 * KD + R) * C;
    const uint64_t lg = std::max<uint64_t>(8 * H * (uint64_t) ctx + 8 * H * 128 * 130, 64ull << 20);
    uint64_t f = 7 * T * C + 3 * T * HD + 4 * T * KD + T * R + T * H + 8 * T * KV;      // the streams, the projections
    f += lg + (uint64_t) (c.n_layer / c.block + 1) * T * C;                             // the logits, the blocks' residuals
    f += 512 * H * (uint64_t) std::max(c.extent, c.extent_swa);                         // the relative bias
    f += std::max({2 * S * F, T * (2 * HD + 2 * KD + R + H + 8 * KV), (lg + 1) / 2});   // gu32
    f += S * C + 4 * S + T * E + 16ull * c.n_rows;                                      // y32, the picks' scales, the router, the head
    if (c.n_pass > 1) {                                                                 // the loop's banks, messages and gates
        const uint64_t core = (uint64_t) (c.core1 - c.core0), rank = (uint64_t) c.rank;
        f += T * C * (10 + core / (uint64_t) c.block) + 4 * core * C + 3 * T * (3 * rank + 2);
    }
    uint64_t h = T * (std::max(C, HD) + 5 * C) + 2 * F * C + S * F;                     // FP16: inputs, limbs, the !grp tiles, h16
    const uint64_t G = E + S / 8, rg = std::min<uint64_t>(96 * (uint64_t) c.K, T);      // the experts' groups
    uint64_t b = 4 * f + 2 * h + 4 * (5 * S + 2 * T) + 8 * S + 76 * G + 76 * (E + rg / 8) + 16 * rg;
    b += 4 * 8192 + 4 * (2 + 2 * 4096) + 4 * (((uint64_t) c.n_vocab + 8191) / 8192 * 1024);   // the packs, a token's candidates
    if (kv_value_bytes() == 1) b += 4 * (uint64_t) std::min<int64_t>(ctx, 32768) * KD;  // FP8 rows unpacked for cuBLAS - the path the fused attention does not read them (Volta, SAGUARO_IK2_FLASH=0 / _RELB=0)
    if (tp > 1) b += 2 * (uint64_t) (tp - 1) * T * C * 4 + 8 * C;                       // tp_init's receive slots, and the send slots' two [C]
    if (pre_volta) b += 4 * (std::min<uint64_t>(dense16, 20000000) + T * C);            // its prompt products' F32 upcasts
    if (window > 0) b += 2 * (uint64_t) ctx * KD * (uint64_t) std::max(1, kv_value_bytes());   // the staging pair
    return b;
}

// The engine's K/V cache (ik2_main.cu:12915), one conversation's: every layer's visits (n_pass over the looped core,
// one past it) x its rows x KV x D x the value's bytes x 2 (K and V).  A sliding layer's rows are the ring's (window
// + the chunk, ring_rows' own figure - the engine's max(chunk, kBlock) is the chunk, kBlock being 8); a full layer's
// the whole context.  `chunk` is the prompt chunk the rings are sized at.
inline uint64_t kv_cache_bytes(const Geometry& g, int64_t ctx, int chunk) {
    const auto& c = g.c;
    const uint64_t el = (uint64_t) std::max(1, kv_value_bytes()), row = (uint64_t) c.KV * c.D * el * 2;
    uint64_t b = 0;
    for (int l = 0; l < c.n_layer; ++l) {
        const uint64_t visits = (l >= c.core0 && l < c.core1) ? (uint64_t) c.n_pass : 1;
        const uint64_t rows = c.sliding[(size_t) l] ? (uint64_t) std::min<int64_t>(ctx, c.window + chunk) : (uint64_t) ctx;
        b += visits * rows * row;
    }
    return b;
}

// (ik2-room-144 part A) The K/V the load really holds: the full-attention visits' K and V at `cells` rows a visit -
// the Store's first size the chats grow from, what keep_now prices (ik2_model.cpp's c.keep_now, at load_cells) -
// and every sliding visit's ring at its full rows (a fixed part, standing at the conversation's start).  `cells`
// at the context is kv_cache_bytes' own figure; the give-way on prices the load's K/V at the load's cells, as the
// engine's own rule prices its start (its elastic start lays the global K/V out for the committed start step and
// the experts keep the freed room, ik2_main.cu's fits_start / the elastic start's NOTE).
inline uint64_t kv_hold_bytes(const Geometry& g, int64_t ctx, int64_t cells, int chunk) {
    const auto& c = g.c;
    const uint64_t el = (uint64_t) std::max(1, kv_value_bytes()), row = (uint64_t) c.KV * c.D * el * 2;
    uint64_t b = 0;
    for (int l = 0; l < c.n_layer; ++l) {
        const uint64_t visits = (l >= c.core0 && l < c.core1) ? (uint64_t) c.n_pass : 1;
        const uint64_t rows = c.sliding[l] ? (uint64_t) std::min<int64_t>(ctx, c.window + chunk)
                                           : (uint64_t) std::max<int64_t>(0, cells);
        b += visits * rows * row;
    }
    return b;
}

// (ik2-booking-144 step 3) The engine's pre-Volta auto-chunk rule (ik2_main.cu:13215 "the auto chunk"): on a Pascal
// card, one card, with no --chunk, the largest prompt chunk in {8192, 4096} whose K/V at that chunk, the work
// buffers' growth past the base chunk, the other conversations' rings and the engine's reserve leave half a GiB to
// spare beside every expert resident; 2048 (kChunk) otherwise.  The engine measures it on a P40 (an 8K read
// 374 -> 451 -> 503 tok/s at 2048 / 4096 / 8192).  read_chunk 0 ("the family's own", model.hpp:727) now means this
// where the card is Pascal, not always 2048.  The figure is the family's own - the weights, the K/V at the chunk,
// the work buffers' growth, the engine's 1.5 GiB reserve and its half-GiB spare, against the card's VRAM - and the
// host's plan (host_plan.hpp's card_demand over the card's free room) stays the authority: a card that does not hold
// the larger chunk's buffers refuses the load by name as it refuses an explicit --chunk.  The card's VRAM here is the
// topology's figure (host_plan.hpp's topology_of: the card's total, not its free room at this instant); the engine's
// reserve and spare - 2 GiB between them, against the plan's few hundred MiB of slack, scratch and logits past the
// weights and the driver's own share of the card - cover that difference, which is why this stays the base chunk
// where it is not sure.  host_main.cpp's need_at step-down tries sizes for an explicit --chunk; it does not re-try
// the family's own choice, so this never reaches past what the reserve and the spare hold.
// (ik2-room-144 part A: with SAGUARO_IK2_HOST_GIVE on the K/V priced here is the load's - kv_hold_bytes at the
// load's cells, the rings at the chunk's rows - not the full context's: the give-way covers the growth, and the
// bigger chunk's rings and work buffers are in the plan either way (describe's parts follow g.chunk).)
inline int auto_chunk(int asked, const Geometry& g, const ModelConfig& cfg) {
    if (asked > 0) return asked;   // --chunk given: honoured (set_chunk clamps it to 256..8192)
    // The engine's gate (ik2_main.cu:13215): one GPU, no tensor parallel, Pascal (arch_class 60).  The family knows
    // pre-Volta (cc_major < 7, describe's own rule); a card whose capability is not known (cc_major 0), more than one
    // card, or no VRAM figure: no auto - the engine's arch_class is known where this runs, and the pair and the
    // unknown cases keep the base chunk as they always have.
    if (cfg.topology.devices.size() != 1) return 0;
    const auto& f = cfg.topology.devices[0];
    if (f.cc_major == 0 || f.cc_major >= 7 || f.vram_bytes == 0) return 0;
    const int64_t ctx = context_of(cfg, g);
    const int64_t window = window_cells(cfg, ctx);
    // (ik2-room-144 part A: with the give-way on the load holds the K/V at the load's cells - the Store's first
    // size, what keep_now prices (ik2_model.cpp's c.keep_now) - the chats' growth taking the rest back from the
    // experts (hosted_give), so the rule must not price this chat's full-attention K/V at the full context: two
    // chats on a P40 took 2048-token chunks there where the old engine and --parallel 1 take 4096.  The rings
    // stand at their full rows either way (a fixed part) and the work buffers' growth is the chunk's.)
    const int64_t kv_cells = host_give() ? load_cells(ctx) : ctx;
    const int base = g.chunk;   // kChunk (2048): read_geometry leaves the default, set_chunk has not run yet
    const uint64_t work0 = work_bytes(g, ctx, 1, true, window);
    uint64_t slide_vis = 0;
    for (int l = 0; l < g.c.n_layer; ++l)
        if (g.c.sliding[(size_t) l]) slide_vis += (l >= g.c.core0 && l < g.c.core1) ? (uint64_t) g.c.n_pass : 1;
    const uint64_t kv_row = (uint64_t) g.c.KV * g.c.D * (uint64_t) std::max(1, kv_value_bytes()) * 2;
    const uint64_t others = cfg.parallel > 1 ? (uint64_t) (cfg.parallel - 1) : 0;   // the engine's par: the other conversations' rings
    for (const int c2 : {8192, 4096}) {
        if (c2 <= base) continue;
        Geometry gg = g;
        gg.chunk = c2;
        const uint64_t work1 = work_bytes(gg, ctx, 1, true, window);
        const uint64_t ring1 = (uint64_t) std::min<int64_t>(ctx, g.c.window + c2) - (uint64_t) std::min<int64_t>(ctx, g.c.window + base);
        const uint64_t need = g.dense_bytes + g.expert_bytes + kv_hold_bytes(g, ctx, kv_cells, c2) + kReserve +
                              (work1 - work0) + others * slide_vis * ring1 * kv_row + (1ull << 29);
        if (need <= f.vram_bytes) return c2;
    }
    return 0;   // 2048 (kChunk, via set_chunk)
}

// The pinned host memory of a member's work buffers.
inline uint64_t pinned_bytes(const Geometry& g) {
    const auto& c = g.c;
    const uint64_t T = (uint64_t) g.chunk, S = T * c.K, rg = std::min<uint64_t>(96 * (uint64_t) c.K, T);
    return 56 * S + 8 * T + (T + 8) * c.C * 4 + 4ull * c.n_rows + 4 * 8192 + 4 * (2 + 2 * 4096) + 76 * ((uint64_t) c.E + rg / 8) + 16 * rg;
}

inline constexpr double kRoomMb = 256.0;   // SAGUARO_IK2_ROOM_MB's default on the host (ik2_main.cu room_mb)

// What a card short of its experts holds beside its cache: the fetch stage (an expert a pick, for every slot size: the
// looped core's and a larger one of the other layers, else each size there is), the cache's tables, and the room the
// engine leaves free on this path (SAGUARO_IK2_ROOM_MB).
inline uint64_t offload_bytes(const Geometry& g) {
    const auto& c = g.c;
    const auto env = [](const char* n, double d) { const char* e = std::getenv(n); return e ? std::atof(e) : d; };
    std::vector<uint64_t> sizes = g.layer_expert;
    if (c.n_pass > 1 && c.core1 > c.core0) {
        const uint64_t core = *std::max_element(sizes.begin() + c.core0, sizes.begin() + std::min(c.core1, c.n_layer));
        const uint64_t most = *std::max_element(sizes.begin(), sizes.end());
        sizes = {core};
        if (most > core) sizes.push_back(most);
    }
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    const uint64_t n = (uint64_t) std::max<int64_t>(c.K, (int64_t) env("SAGUARO_IK2_STAGE", c.K));
    uint64_t b = (uint64_t) std::max(0.0, env("SAGUARO_IK2_ROOM_MB", kRoomMb)) << 20;
    for (uint64_t s : sizes) b += n * (s + 8) + (2ull << 20);
    return b + 32 * (uint64_t) (c.n_layer * c.E);
}

// The VRAM card `dev` keeps for the host's own allocations: `rows` conversations' state at the full context, the room its
// growth copies through, the logits and the host's margin (host_plan.hpp card_demand's terms). `window` > 0
// (ik2-kvstream-144): a Tier::both part stands on the card at the window's cells, not the context's - the older ones
// are in the host tier, and the engine is left this much less to keep free.
inline uint64_t host_keep(const ModelSpec& s, int dev, int64_t ctx, int rows, int64_t window = 0) {
    const uint64_t R = (uint64_t) std::max(1, rows);
    uint64_t b = (R + 1) * (uint64_t) s.info.vocab * 4 + (256ull << 20), grow = 0;
    for (const StatePart& p : s.state) {
        if (p.dev != dev) continue;
        const int64_t pc = p.tiers == Tier::both && window > 0 ? std::min<int64_t>(ctx, window) : ctx;
        const uint64_t full = p.fixed_bytes + p.bytes_per_cell * (uint64_t) pc;
        b += R * (full + (2ull << 20));
        if (p.bytes_per_cell) grow = std::max(grow, (full + 1) / 2);
    }
    return b + grow;
}

inline ModelSpec empty_spec() {
    ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = "inkling2";
    return s;
}

inline ModelSpec describe(const Geometry& g, const ModelConfig& cfg) {
    const auto& c = g.c;
    ModelSpec s = empty_spec();
    s.info.architecture = g.architecture;
    s.info.name = g.name;
    s.info.trained_context = g.trained_context;
    s.info.vocab = c.n_vocab;
    s.info.layers = c.n_layer;
    // What the host path does today; the engine's own modes not here yet are in docs/design/IK2-ON-HOST.md.
    s.caps.layer_pause = false;
    s.caps.parallel = {ParallelMode::tp};
    // (ik2-kvstream-144: the family's K/V may live in host RAM behind the host's window (Tier::both's kv_global);
    // the host's own rule takes the window where the whole context does not fit beside the experts, as it does for
    // QFN, GLM and mm3 - host_main.cpp's resolve_window.)
    s.caps.kv_host_tier = true;
    // The DSpark drafter the family can serve (ik2_spark.hpp), where the config names a drafter pack; the engine's
    // own fit is a second refusal (it leaves the drafter out where it does not fit, and says so). The prompt lookup
    // is never declared here: model.hpp's DraftKind note (runtime-provided, not a family's declaration).
    if (!cfg.mtp_pack.empty()) s.caps.drafts = {DraftKind::dspark};
    s.det = DeterminismClass::E1;
    s.point_every = 16384;   // (Qwen's grid, qfn_spec.hpp: also what a closed thinking or an edited turn goes back to)
    for (const config::FamilyAnswerReserve& row : config::kAnswerReserve)
        if (row.family == std::string_view(kFamily)) s.answer_reserve = row.cells;
    s.must.push_back({"dense", g.dense_bytes, g.dense_quant, LayerRange{0, c.n_layer}});
    s.experts.push_back({LayerRange{0, c.n_layer}, c.n_layer * c.E, g.expert_bytes / (uint64_t) (c.n_layer * c.E), g.expert_quant, 0});

    int tp = 1;
    const std::string why = layout_of(cfg, g, tp);
    const int64_t ctx = context_of(cfg, g);
    const int64_t window = window_cells(cfg, ctx);   // (ik2-kvstream-144: 0 - no window, the plan as before)
    const uint64_t KD = (uint64_t) (c.KV / tp) * c.D, el = (uint64_t) std::max(1, kv_value_bytes());
    bool pre_volta = cfg.topology.devices.empty();   // (a card whose capability is not known counts as one)
    for (const auto& f : cfg.topology.devices) pre_volta = pre_volta || f.cc_major < 7;
    Placement p;
    p.layout = !why.empty() ? "none" : tp > 1 ? "tp2" : "single";
    if (!why.empty()) p.notes.push_back("ik2: " + why);
    for (int m = 0; m < tp; ++m) {
        const std::string at = "@" + std::to_string(m);
        auto part = [&](const char* name, uint64_t cell, uint64_t fixed, int blocks, Tier tiers = Tier::vram) {
            StatePart q;
            q.name = name + at;
            q.tiers = tiers;
            q.bytes_per_cell = cell;
            q.fixed_bytes = fixed;
            q.blocks = blocks;
            q.layers = LayerRange{0, c.n_layer};
            q.dev = m;
            s.state.push_back(q);
        };
        // (ik2-kvstream-144: with the window on (one card only), kv_global is the host's windowed part - the Store
        // keeps its newest cells on the card and the older ones in the pinned host tier, and the engine reads the
        // host rows through the split. Without it: Tier::vram, every cell in VRAM, as before this unit.)
        part("kv_global", 2 * (uint64_t) g.n_full * KD * el, 0, 2 * g.n_full,
             tp == 1 && window > 0 ? Tier::both : Tier::vram);
        part("kv_ring", 0, 2 * (uint64_t) g.n_slide * (uint64_t) ring_rows(g, ctx) * KD * el, 2 * g.n_slide);
        s.state.back().ring = ring_rows(g, ctx);   // (a checkpoint keeps the window's rows, and a draft window's more)
        s.state.back().ring_live = std::min<int64_t>(ring_rows(g, ctx), g.c.window + 64);
        part("conv_hist", 0, (uint64_t) c.n_visit * 3 * (2 * KD + 2 * (uint64_t) c.C) * 4, 1);
        // the verify window's records and position (docs/design/IK2-ON-HOST.md unit 2): draft_rec the block path's
        // conv records (VRAM, the engine reads and writes them), draft_meta the window's position (host memory, the
        // family reads and writes it). Declared either way (DRAFT-3: the drafter's parts are in the layout); a
        // conversation that never drafts leaves them at their start.
        part("draft_rec", 0, draft_rec_bytes(g, tp), 1);
        {
            StatePart q;
            q.name = "draft_meta" + at;
            q.tiers = Tier::host;
            q.bytes_per_cell = 0;
            q.fixed_bytes = kDraftMetaBytes;
            q.blocks = 1;
            q.layers = LayerRange{0, c.n_layer};
            q.dev = -1;   // host memory
            s.state.push_back(q);
        }
        if (!why.empty()) continue;
        DevicePlace d;
        d.dev = m;
        d.role = tp > 1 ? "tp " + std::to_string(m) + "/" + std::to_string(tp) : "whole model";
        d.layers = LayerRange{0, c.n_layer};
        d.weight_bytes = g.dense_bytes + (tp > 1 ? g.expert_bytes / (uint64_t) tp : 0);   // (the dense counted whole)
        if (tp == 1) {   // one card: the experts as a cache, all of them where they fit
            // (ik2-room-144 part C: with the give-way on the engine's offload pools stand in the largest expert's
            // size - the dynamic cache's smart groups merge into one pool at the core's largest (ExpertCache::init,
            // ik2_main.cu:1812's groups), and the plan's ONE slot size prices the cache at what the engine's slots
            // really are: the plan said 2471 slots where the engine made 2208 of the same bytes on the RX 9070 XT.
            // QFN books the largest expert too (qfn_spec.hpp:478).  The average (a cache slot on average, the
            // engine's pools by size) stays for the switch off, as before.)
            d.cache_slot_bytes = host_give() ? (g.expert_max + 255) / 256 * 256 : g.expert_slot;
            d.cache_slots = (int64_t) c.n_layer * c.E;
            d.cache_min_slots = c.E;
            d.cache_stream_bytes = offload_bytes(g);
            // (ik2-room-144 part B: the cache gives way as the conversations grow - the host's cache_fit books the
            // cache at load past what the load takes (the must less the growth transient, the load's state) and the
            // engine's own reserve, the rest taken back from the cache's slots as the chats grow (hosted_give).
            // Where every expert fits the cache stands full either way - the figure changes nothing there.)
            d.cache_gives_at_load = host_give();
        }
        d.scratch_bytes = 256ull << 20;                                    // cuBLAS, the kernels' code, a token's graph
        d.work_bytes = std::max(work_bytes(g, ctx, tp, pre_volta, window), kReserve - d.scratch_bytes);
        p.devices.push_back(d);
    }
    if (why.empty() && window > 0)
        p.notes.push_back("ik2: the K/V window - the newest " + std::to_string(window) +
                          " cells of kv_global on the card, the older ones in host RAM (the engine reads them through "
                          "the split; the staging pair is booked in the work buffers)");
    if (why.empty()) p.logits_dev = 0;
    if (why.empty() && tp == 1) {   // (a card that cannot hold them all reads the others from RAM, which then holds every one)
        p.expert_ram_bytes = g.expert_bytes + (uint64_t) (c.n_layer * c.E) * 4096;   // (each in whole pages)
        p.expert_ram_whole = true;
        // (ik2-drive: with SAGUARO_IK2_HOST_DRIVE on a smaller grant is a plan - the store takes what the RAM and the
        // grant hold and the rest stays on the drive, read through miss(); the staging the drive's reads land in is
        // booked beside the store (expert_file_bytes), as NemoChonk's read cache is, nc_spec.hpp:208)
        p.expert_ram_must = !host_drive();
        if (host_drive()) p.expert_file_bytes = drive_cache_bytes(g.expert_max);
    }
    s.placement = p;
    for (DevicePlace& d : s.placement->devices) d.host_bytes += pinned_bytes(g);
    // (ik2-pictures-144: the picture reader (ik2_tower.hpp), an external program on the first card - the QFN
    // shape (qfn_spec.hpp:519): the vision fact where the config names the mmproj, the loan the planner counts
    // (kVisionLoan, the T4 measurement) and the seat's worst case (kPictureTokens).  No mmproj: no fact - the
    // host's picture_facts (host_plan.hpp:243) drops it and the family serves text only.)
    if (!cfg.mmproj.empty()) {
        VisionSpec v;
        v.peak_bytes = kVisionLoan;
        v.tokens_per_picture = kPictureTokens;
        v.served = true;
        v.on_card = true;
        s.vision = v;
        s.caps.images = true;
    }
    return s;
}

inline ModelSpec describe_config(const ModelConfig& cfg) {
    Geometry g;
    std::string err;
    bool ok = false;
    try {
        ok = read_geometry(cfg.pack, g, err);
        if (ok) g.set_chunk(auto_chunk(cfg.read_chunk, g, cfg));
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (!ok) {
        // the load's own words as the placement's note, so the host reports the error and not
        // "reports no placement" (card_demand reads the note when no card is named)
        ModelSpec s = empty_spec();
        s.placement = Placement{};
        s.placement->layout = "none";
        s.placement->notes.push_back("ik2: " + err);
        return s;
    }
    return describe(g, cfg);
}

}  // namespace saguaro::model::ik2
