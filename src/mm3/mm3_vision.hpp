// maya-mm3: MiniMax-M3.1-Flash's vision tower - a picture's pixels -> the rows its image tokens carry
//
// The CLIP-style tower (a Conv3d patch embedding over 2 x 14 x 14 patches, pre-LayerNorm, 32 pre-LN encoder layers
// of 1280 with 16 heads of 80 and 3D RoPE over 78 of their dims, exact-GELU MLPs of 5120) and the projector (per
// patch 1280 -> 6144 -> 6144, then each 2 x 2 block's four rows together 24576 -> 6144 -> 6144), as transformers'
// MiniMaxM3VLVisionModel and the checkpoint's multi_modal_projector + patch_merge_mlp.  Weights BF16 as stored (the
// patch embedding F32), activations F32 (BF16 at the GEMMs' inputs, the reference's BF16 matmuls), attention in F32.
// A picture attends within itself only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "mm3_pack.hpp"

namespace mm3 {

struct VisionGeo {
    int dim = 1280, heads = 16, hd = 80, ff = 5120, layers = 32;
    int patch = 14, tps = 2, merge = 2;
    int proj = 6144, out_dim = 6144;
    float eps = 1e-5f, theta = 10000.0f;
    float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    int max_pixels = 672 * 672, min_pixels = 4 * 28 * 28;
    int image_token = -1, image_start = -1, image_end = -1;
    int factor() const { return patch * merge; }
    int max_patches() const { return max_pixels / (patch * patch); }
};

// ---- the tower's facts without a GPU (the family's describe() and the host's planner read these; the engine's
// Vision delegates to the same figures, so the plan's loan and the tower's room cannot drift apart) ------------

// Whether the pack carries a tower (the same keys Vision::in_pack reads).
inline bool vision_in_pack(const Pack& pk) {
    return pk.has("vision.hidden_size") && pk.get("vision_tower.vision_model.pre_layrnorm.weight") != nullptr;
}

// The pack's vision geometry (the same keys and defaults Vision's Impl::load reads, and its check): false + err
// on a geometry the tower would refuse.
inline bool vision_geometry(const Pack& pk, VisionGeo& g, std::string& err) {
    g.dim = (int) pk.num("vision.hidden_size", 1280);
    g.heads = (int) pk.num("vision.num_attention_heads", 16);
    g.hd = g.dim / g.heads;
    g.ff = (int) pk.num("vision.intermediate_size", 5120);
    g.layers = (int) pk.num("vision.num_hidden_layers", 32);
    g.patch = (int) pk.num("vision.patch_size", 14);
    g.tps = (int) pk.num("vision.temporal_patch_size", 2);
    g.merge = (int) pk.num("vision.spatial_merge_size", 2);
    g.proj = (int) pk.num("vision.projector_hidden_size", 6144);
    g.out_dim = (int) pk.num("hidden_size", 6144);
    g.eps = (float) pk.num("vision.layer_norm_eps", 1e-5);
    g.theta = (float) pk.num("vision.rope_theta", 10000.0);
    g.max_pixels = (int) pk.num("vision.max_pixels", 672 * 672);
    g.min_pixels = (int) pk.num("vision.min_pixels", 4 * 28 * 28);
    g.image_token = (int) pk.num("vision.image_token", -1);
    g.image_start = (int) pk.num("vision.image_start", -1);
    g.image_end = (int) pk.num("vision.image_end", -1);
    for (const char* k : {"vision.image_mean", "vision.image_std"}) {
        std::stringstream ss(pk.str(k));
        float* dst = std::strcmp(k, "vision.image_mean") == 0 ? g.mean : g.stdv;
        std::string x;
        for (int i = 0; i < 3 && std::getline(ss, x, ','); ++i) dst[i] = std::strtof(x.c_str(), nullptr);
    }
    if (g.dim % g.heads || g.hd < 6 || g.image_token < 0 || g.image_start < 0 || g.image_end < 0 || g.tps != 2 ||
        g.merge != 2) {
        err = "vision: an unexpected geometry in mm3.txt";
        return false;
    }
    return true;
}

// The device memory an encode of a picture of N patches takes (Vision's Impl::layout's carve, the same figures:
// the fixed part, two stage slots, the picture's scratch and cuBLAS's workspace, each piece 256-byte aligned).
// The tower answers room_bytes() at run time; the plan books vision_room_max() - the two must agree, and the
// family's test pins the arithmetic against an independent hand count.
inline size_t vision_room(const VisionGeo& g, size_t N) {
    const size_t D = (size_t) g.dim, P = (size_t) 3 * g.tps * g.patch * g.patch;
    const size_t W = (size_t) std::max(std::max(g.ff, g.proj), g.out_dim);
    const size_t NB = N / (size_t) (g.merge * g.merge);
    const size_t F = (size_t) g.ff, Pj = (size_t) g.proj, O = (size_t) g.out_dim;
    const size_t DD = D * D;
    auto al = [](size_t n) { return (n + 255) & ~(size_t) 255; };
    // the fixed part (Impl::load's pre(): each piece at an aligned offset, its bytes after)
    const size_t nf = (size_t) ((g.hd / 3) / 2);
    size_t pre = 0;
    for (const size_t b : {D * P * 4, D * 4, D * 4, nf * 4, Pj * 4, O * 4, Pj * 4, O * 4}) pre = al(pre) + b;
    // a layer's stage (Impl::load's add(): aligned pieces, wqkv's k and v and bqkv's biases right after)
    size_t stage = 0;
    auto adda = [&](size_t b) { stage = al(stage) + b; };
    auto addc = [&](size_t b) { stage += b; };
    for (int i = 0; i < 4; ++i) adda(D * 4);   // the four layernorms
    adda(DD * 2); addc(DD * 2); addc(DD * 2);   // wqkv
    adda(D * 4); addc(D * 4); addc(D * 4);      // bqkv
    adda(DD * 2);                               // wo
    adda(D * 4);                                // bo
    adda(F * D * 2); adda(F * 4); adda(D * F * 2); adda(D * 4);   // the MLP
    // the slot: the largest layer's stage, or the projector's first matrix's whole rows, whichever larger
    const size_t slot = std::max(al(stage), al(Pj * (D * 2)));
    // the encode's carve (Impl::layout's take(): each piece aligned; the scores' heads in 4s, kHeadChunk)
    size_t off = 0;
    for (const size_t b : {pre, slot, slot, N * P * 4, N * D * 4, N * 3 * D * 4, (size_t) 4 * N * N * 4, N * D * 4,
                           N * W * 4, NB * O * 4, N * W * 2, N * 3 * 4, (size_t) 32 << 20})
        off += al(b);
    return off;
}
inline size_t vision_room_max(const VisionGeo& g) { return vision_room(g, (size_t) g.max_patches()); }

// The rows the largest picture the tower reads carries (Vision::tokens' rule: sides multiples of the factor,
// at most max_pixels pixels): max_pixels / factor^2 - the plan's tokens_per_picture and the tower's own answer.
inline int64_t vision_tokens_per_picture(const VisionGeo& g) {
    return (int64_t) g.max_pixels / ((int64_t) g.factor() * g.factor());
}

class Vision {
public:
    Vision();
    ~Vision();
    Vision(const Vision&) = delete;
    Vision& operator=(const Vision&) = delete;

    // whether the pack has a vision tower (mm3.txt's vision.* keys and its tensors)
    static bool in_pack(const Pack& pk);
    // its weights in host memory (the BF16 matrices where `pk` maps them: it must outlive the tower), pictures encoded
    // on device `dev` - nothing of the tower stays in its memory between pictures: an encode takes the room it needs
    // (room_bytes() at most), copies the weights in a stage at a time and gives the room back
    bool load(const Pack& pk, int dev, std::string& err);
    // the engine's room for an encode when cudaMalloc has none: lend(bytes) its device memory of at least that many
    // bytes (nullptr: none), give_back() after the encode (the engine's contents there are gone)
    void set_lender(std::function<void*(size_t)> lend, std::function<void()> give_back);
    const VisionGeo& geo() const;
    // a picture's image tokens: (height / 28) * (width / 28); 0 for sides that are not multiples of 28 or too many
    // pixels
    int tokens(int width, int height) const;
    // rgb: height x width x 3 bytes -> rows F32 [tokens][out_dim]
    bool encode(const uint8_t* rgb, int width, int height, std::vector<float>& rows, std::string& err);
    size_t bytes() const;        // its device memory now (0 between pictures)
    size_t host_bytes() const;   // its weights in host memory (or the pack's mapping)
    size_t room_bytes() const;   // the device memory an encode of the largest picture takes
    size_t last_bytes() const;   // ... and the last encode took
    int device() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p;
};

}  // namespace mm3
