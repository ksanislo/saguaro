// src/ling/ling_vision.hpp - Ling-3.2-air (bailing_moe_v3_vl) qwen3_moe_vit + linear_proj CUDA vision tower
//
// Runs directly from a BF16 mmproj GGUF (created by tools/ling/convert_mmproj.py) with ZERO permanent GPU VRAM
// footprint: weights stay memory-mapped on host and stream one block at a time into caller-lent VRAM (e.g. tail of
// the expert cache pool) or a temporary allocation freed right after encoding.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ling {

struct VisionGeo {
    int dim = 1152;
    int heads = 16;
    int hd = 72;
    int ff = 4304;
    int layers = 27;
    int patch = 16;
    int merge = 2;
    int temporal_patch = 2;
    int grid = 48;            // sqrt(2304)
    int out_dim = 2560;
    float eps = 1e-6f;
    float rope_theta = 10000.0f;
    float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    int min_pixels = 4096;
    int max_pixels = 4194304;
    int image_token = 157157;
    int image_start = 157158;
    int image_end = 157159;
    int mrope_section[3] = {8, 12, 12};

    int factor() const { return patch * merge; }
    // Number of merged visual tokens emitted for an image of (width, height): (height/32) * (width/32)
    int tokens(int width, int height) const {
        const int f = factor();
        if (width <= 0 || height <= 0 || width % f != 0 || height % f != 0) return 0;
        const int64_t px = (int64_t) width * (int64_t) height;
        if (px < min_pixels || px > max_pixels) return 0;
        return (height / f) * (width / f);
    }
    // The largest square side the geometry reads: max_pixels rounded down to a whole number of merged cells.
    int max_side() const { return ((int) std::sqrt((double) max_pixels) / factor()) * factor(); }
};

// The room arithmetic (pure size_t on the geometry), shared: the CUDA tower's per-encode scratch (the .cu's
// room_for / max_room_bytes) and the family's CPU-side declaration (models/ling's describe() prices the
// loan from these without a GPU build - ling-pictures-144 unit 5).  One figure, one place.
inline constexpr size_t kVisionAlign = 256;
inline constexpr size_t kVisionScoreBudget = (size_t) 64 << 20;   // <= 64 MiB attention score tile
inline constexpr int kVisionFfnChunk = 2048;                      // MLP tile rows
inline constexpr size_t kVisionCublasWs = (size_t) 16 << 20;      // 16 MiB cuBLAS workspace

inline size_t vision_align(size_t n) { return (n + kVisionAlign - 1) & ~(kVisionAlign - 1); }

// Single-block weight staging bytes on the GPU.
inline size_t vision_block_w_bytes(const VisionGeo& g) {
    const size_t D = (size_t) g.dim, FF = (size_t) g.ff;
    size_t s = 0;
    s += vision_align(D * 4) * 4;              // n1_w, n1_b, n2_w, n2_b (F32)
    s += vision_align(3 * D * D * 2);          // qkv_w (BF16)
    s += vision_align(3 * D * 4);              // qkv_b (F32)
    s += vision_align(D * D * 2);              // proj_w (BF16)
    s += vision_align(D * 4);                  // proj_b (F32)
    s += vision_align(FF * D * 2);             // fc1_w (BF16)
    s += vision_align(FF * 4);                 // fc1_b (F32)
    s += vision_align(D * FF * 2);             // fc2_w (BF16)
    s += vision_align(D * 4);                  // fc2_b (F32)
    // Also covers projector + patch_embed + pos_embed when reused before/after blocks
    const size_t p_init = vision_align(D * 1536 * 2) + vision_align(D * 4) + vision_align((size_t) g.grid * g.grid * D * 2);
    const size_t p_proj = vision_align(D * 4) * 2 + vision_align((size_t) g.out_dim * 4 * D * 2) +
                          vision_align((size_t) g.out_dim * 4) + vision_align((size_t) g.out_dim * g.out_dim * 2) +
                          vision_align((size_t) g.out_dim * 4);
    return std::max({s, p_init, p_proj});
}

// Device scratch bytes to encode an image of (width, height) (0: the geometry refuses it).
inline size_t vision_room_of(const VisionGeo& g, int width, int height) {
    const int tok = g.tokens(width, height);
    if (tok <= 0) return 0;
    const size_t N = (size_t) tok * 4;
    const size_t D = (size_t) g.dim, FF = (size_t) g.ff, OD = (size_t) g.out_dim;
    size_t s = kVisionCublasWs;
    s += vision_align((size_t) height * width * 3);                    // d_rgb
    s += vision_align(N * D * 4);                                      // x (F32)
    s += vision_align(std::max(N * 1536 * 2, N * D * 2));              // x16 / patches16 (BF16)
    s += vision_align(vision_block_w_bytes(g));                        // 1-block / proj weights
    // Shared working scratch for QKV/attn OR MLP OR projector
    const size_t qkv_b = vision_align(N * 3 * D * 4) + vision_align(N * D * 4) * 3 + vision_align(kVisionScoreBudget) +
                         vision_align((size_t) g.heads * 512 * g.hd * 4);
    const size_t mlp_b = vision_align((size_t) kVisionFfnChunk * FF * 4) + vision_align((size_t) kVisionFfnChunk * FF * 2) +
                         vision_align((size_t) kVisionFfnChunk * D * 4);
    const size_t prj_b = vision_align((size_t) tok * OD * 4) * 2 + vision_align((size_t) tok * OD * 2);
    s += std::max({qkv_b, mlp_b, prj_b}) + 4096;
    return s;
}

// The loan the planner counts: the tower's activations at its maximum input (max_side x max_side).
inline size_t vision_max_room_bytes(const VisionGeo& g) { return vision_room_of(g, g.max_side(), g.max_side()); }

class VisionTower {
public:
    VisionTower();
    ~VisionTower();
    VisionTower(const VisionTower&) = delete;
    VisionTower& operator=(const VisionTower&) = delete;

    // Load mmproj GGUF metadata & mmap tensors on host; encodes will run on CUDA device `dev`.
    bool load(const std::string& mmproj_path, int dev, std::string& err);
    bool loaded() const;
    const VisionGeo& geo() const;

    // Device scratch bytes required to encode an image of (width, height) (or worst-case max_pixels if 0,0).
    size_t room_of(int width, int height) const;
    size_t max_room_bytes() const;

    // Encode RGB uint8 image [height][width][3] -> F32 embeddings [tokens][out_dim] on host.
    // If `lent_room` has at least `room_of(width, height)` bytes on `dev`, uses it with zero cudaMalloc.
    bool encode(const uint8_t* rgb, int width, int height, std::vector<float>& out_rows, std::string& err,
                uint8_t* lent_room = nullptr, size_t lent_bytes = 0);

    size_t last_bytes() const;
    bool last_lent() const;
    int device() const;
    // The card the next encode runs on (the model host tells the seat adapter's tower its card once, before
    // the first encode; the weights stay mmapped on the host, so this only moves the encodes' device).
    void set_device(int dev);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace ling
