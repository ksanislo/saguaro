// include/saguaro/core/glm_kv_window.hpp - the K/V window's layout (unit 5), pure: where a position's latent row
// lives (the host's pinned region below the split, the card's window at or above it), the bounds a windowed view
// must hold, and the offsets the engine builds from it.  One description for the three who hold to it: the
// family's row_regions (models/glm/glm_model.cpp, the view's bounds per card), the engine's host_open
// (src/core/glm_host.cu, the per-layer run offsets), and the two-tier reads' base choice (lat_base in
// glm_fast.cu and glm_batch.cu, glm_prefill's prompt path).  glm_kvwindow_test checks it on the CPU.
#pragma once

#include <cstdint>
#include <string>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GLM_KV_WINDOW_HD __host__ __device__
#else
#define GLM_KV_WINDOW_HD
#endif

namespace maya::core {

// One card's windowed kv view: the card's window (the kv part's VRAM region), the host tier's region beside it,
// the split between them, and the indexer part's whole-context cells they must stay within.
struct WindowView {
    const void* vram = nullptr;
    int64_t vram_cells = 0;
    const void* host = nullptr;
    int64_t host_cells = 0;
    int64_t split = 0;
    int64_t indexer_cells = 0;
    bool both = false;   // the part declared Tier::both
};

// The bounds row_regions and host_open check, as one description: "" when the view holds, else the reason (with
// `who` - the caller's "glm: card N's " / "glm host: CUDA N: " - in front).  split 0: no window - the two caches
// hold the same positions (the part's VRAM cells are the whole context).
inline std::string window_why(const WindowView& w, const std::string& who) {
    const std::string p = who;
    if (w.split < 0)
        return p + "K/V window has a negative split (" + std::to_string(w.split) + ")";
    if (w.split == 0) {
        if (w.vram_cells != w.indexer_cells)
            return p + "two caches hold " + std::to_string(w.vram_cells) + " and " +
                   std::to_string(w.indexer_cells) + " positions";
        return {};
    }
    if (!w.both) return p + "K/V part is windowed but not declared Tier::both";
    if (w.host == nullptr || w.host_cells < w.split)
        return p + "K/V window holds " + std::to_string(w.split) + " positions in the host tier, its region " +
               std::to_string(w.host_cells);
    if (w.vram == nullptr || w.vram_cells <= 0) return p + "K/V window has no VRAM window";
    if (w.split + w.vram_cells > w.indexer_cells)
        return p + "K/V window reaches past the indexer's " + std::to_string(w.indexer_cells) + " positions";
    return {};
}

// host_open's per-DSA-layer offsets (bytes).  The card's run, offset by -split so a position p >= split lands at
// p - split in the card's window; split 0 and vram_cells == cells: run * cells * row - the offset before the
// window.  The host tier's run, absolute: a position p < split lands at p.
inline int64_t window_card_run(int64_t run, int64_t vram_cells, int64_t row, int64_t split) {
    return run * vram_cells * row - split * row;
}
inline int64_t window_host_run(int64_t run, int64_t host_cells, int64_t row) {
    return run * host_cells * row;
}
// Where a position's row lives: the tier (0 the host's, 1 the card's) and the row's index within it (absolute on
// the host's, p - split on the card's - the card's base moved up by split rows, so an absolute position indexes
// both the same way).
inline int64_t window_tier(int64_t p, int64_t split) { return p < split ? 0 : 1; }
inline int64_t window_cell(int64_t p, int64_t split) { return p < split ? p : p - split; }

// The two-tier reads' base choice (lat_base): the host's pinned region below the split, the card's window at or
// above it - both indexed by absolute position.  Null / 0: lat alone, the read before the window.  cell < 0: the
// callers guard the dereference (the base is still formed, never dereferenced).
template <typename T>
GLM_KV_WINDOW_HD inline const T* window_base(const T* lat, const T* lat_host, int64_t split, int64_t cell) {
    return (split > 0 && lat_host != nullptr && cell < split) ? lat_host : lat;
}

}  // namespace maya::core