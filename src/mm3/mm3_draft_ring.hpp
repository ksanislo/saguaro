// src/mm3/mm3_draft_ring.hpp - the DSpark draft's ring as the model host keeps it (Options::host_kv): the layout of
// the per-conversation ring the engine's Draft binds into, and the draft's own device bytes.  One header states the
// layout for both sides - src/mm3's Draft (mm3_dspark.cu) binds its layers by it and models/mm3 declares the ring's
// state part by it.  (No GPU: the family's declaration reads it on a CPU build, as hy4_state.hpp does for Hy4's
// rings; mm3_pack.hpp's reader is the same one the engine's load uses.)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "mm3_pack.hpp"

namespace mm3 {

// The ring's rows past the window: a restore's slack (the draft's ring is window + 64, mm3_dspark.cu's ring).
inline constexpr size_t kDraftRingSlack = 64;
// window_attn's split partials' splits (Draft::Impl::kSplits) and markov_greedy's scratch floats (2 x kMkBlocks,
// mm3_kernels.cu) - the draft_plan_bytes figures the GPU-only kernel headers also use.
inline constexpr size_t kDraftAttnSplits = 16;
inline constexpr size_t kDraftMarkovPartFloats = 2 * 640;

inline constexpr size_t draft_ring_rows(int window) {
    return (size_t) (window > 0 ? window : 0) + kDraftRingSlack;
}

// One conversation's DSpark ring: per draft layer a K run then a V run of `ring` rows of n_kv x head_dim BF16 values
// (the draft's ring rows as Draft's qk_norm_rope writes them), the runs in the draft layer's order.  A fixed state
// part of `bytes`, moved whole (the store copies it at every checkpoint), so a restored draft reads only rows its
// own feeds wrote.
struct DraftRing {
    int window = 0;       // dspark.dflash.sliding_window
    int n_layers = 0;     // dspark.num_hidden_layers (the draft's layers)
    size_t kv = 0;        // num_key_value_heads x head_dim
    size_t ring = 0;      // draft_ring_rows(window)
    size_t row_bytes = 0; // kv x 2 (BF16)
    size_t layer_bytes = 0; // 2 x ring x row_bytes (K's run, then V's)
    size_t bytes = 0;     // n_layers x layer_bytes

    // the byte where draft layer `il`'s K run starts (its V run layer_bytes / 2 later)
    size_t layer_at(int il) const { return (size_t) il * layer_bytes; }
};

// a DraftRing from the draft's geometry; false where there is no draft (a layer, a KV head, a head dim or a window
// missing - the pack carries no DSpark draft this covers)
inline bool draft_ring_fill(int n_layers, int n_kv, int head_dim, int window, DraftRing& r) {
    if (n_layers <= 0 || n_kv <= 0 || head_dim <= 0 || window <= 0) return false;
    r.window = window;
    r.n_layers = n_layers;
    r.kv = (size_t) n_kv * (size_t) head_dim;
    r.ring = draft_ring_rows(window);
    r.row_bytes = r.kv * 2;
    r.layer_bytes = 2 * r.ring * r.row_bytes;
    r.bytes = (size_t) n_layers * r.layer_bytes;
    return true;
}

// the pack's DSpark draft's ring geometry (the keys Draft::load reads); false where the pack carries no draft
inline bool draft_ring_geometry(const Pack& pk, DraftRing& r) {
    const int nl = (int) pk.num("dspark.num_hidden_layers");
    if (nl <= 0) return false;
    return draft_ring_fill(nl, (int) pk.num("num_key_value_heads"), (int) pk.num("head_dim"),
                           (int) pk.num("dspark.dflash.sliding_window", 4096), r);
}

// The device bytes the draft's load holds for this pack and max_rows - Draft::plan_bytes' arithmetic, the one copy
// (mm3_dspark.cu's plan_bytes answers with it).  external_ring: the ring lives in the conversation's state part
// (booked apart), so its bytes are left out; 0 where the pack has no draft.
inline size_t draft_plan_bytes(const Pack& pk, int max_rows, bool external_ring) {
    const size_t D = (size_t) pk.num("hidden_size"), hd = (size_t) pk.num("head_dim");
    const size_t Q = (size_t) pk.num("num_attention_heads") * hd, KV = (size_t) pk.num("num_key_value_heads") * hd;
    const size_t V = (size_t) pk.num("vocab_size"), NL = (size_t) pk.num("dspark.num_hidden_layers");
    const size_t F = (size_t) pk.num("dspark.dspark_ffn_hidden_size"), R = (size_t) pk.num("dspark.dspark_markov_rank");
    const size_t B = (size_t) pk.num("dspark.dspark_block_size"), NT = pk.ints("dspark.dspark_target_layer_ids").size();
    const size_t ring = draft_ring_rows((int) pk.num("dspark.dflash.sliding_window", 4096));
    const size_t n_rot = (size_t) pk.num("rotary_dim", (double) hd * pk.num("partial_rotary_factor", 1.0));
    if (NL == 0 || B == 0 || NT == 0 || D == 0) return 0;
    const size_t Rw = (size_t) std::max(max_rows, 8), M = std::max(D, std::max(Q, F));
    const size_t nkv = hd != 0 ? KV / hd : 0;
    const auto mx = [](size_t N, size_t K) { return N * K + N * (K / 32); };   // (E4M3 + a scale every 32)
    size_t b = D * NT * D * 2 + 2 * D * 4 + 2 * V * R * 2 + (D + R) * 4 + 4;   // fc, the norms, Markov, confidence
    const size_t ring_bytes = external_ring ? 0 : 2 * ring * KV * 2;            // the layers' rings (K and V)
    b += NL * (mx(Q, D) + 2 * mx(KV, D) + mx(D, Q) + 2 * mx(F, D) + mx(D, F) + 2 * D * 4 + 2 * hd * 4 + ring_bytes);
    b += 16 * 16 * M * 4 + B * nkv * kDraftAttnSplits * 16 * 130 * 4 + kDraftMarkovPartFloats * 4 + n_rot / 2 * 4;
    b += (2 * Rw * D + B * D + B * Q + 2 * Rw * KV + B * Q + B * D + 2 * B * F + B * D + B * V + V + R + B) * 4;
    b += (Rw * M + B * D + R) * 2 + (Rw + B + 1 + B) * 4 + D * 4;               // x16 hid16 embb, the ints, maskf
    return b;
}

// The draft's taps buffer: the target layers' output rows one prompt chunk feeds (NT x max_rows x dim F32, the
// head's GPU - mm3_model.cu's load).  0 where the pack carries no draft.
inline size_t draft_taps_bytes(const Pack& pk, int max_rows) {
    const size_t NT = pk.ints("dspark.dspark_target_layer_ids").size();
    if (NT == 0 || (size_t) pk.num("dspark.num_hidden_layers") == 0) return 0;
    return NT * (size_t) std::max(max_rows, 8) * (size_t) pk.num("hidden_size") * 4;
}

}  // namespace mm3
