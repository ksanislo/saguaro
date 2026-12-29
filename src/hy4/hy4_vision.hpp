// src/hy4/hy4_vision.hpp - saguaro-hy4: Hy4-flash's vision tower (the mmproj GGUF) - a picture's pixels -> the rows its
// image tokens carry
//
// A SigLIP-shaped encoder (a 16 x 16 patch embedding with a bias, the learned 128 x 128 position grid resampled
// bilinearly to the picture's patch grid, 27 pre-LayerNorm layers of 1152 with 16 heads of 72 - biased q, k, v and out
// projections, no rotary positions - and tanh-GELU MLPs of 4304), then the projector: an RMSNorm, each 2 x 2 block of
// patches through a strided 2 x 2 convolution (4608), an exact GELU, a 1 x 1 convolution to the model's 3072, and the
// learned newline row after each row of blocks.  As the reference's clip graph (hy_v4_flash): a picture of h x w
// pixels gives (h / 32) * (w / 32 + 1) rows, every one an image token's.  Weights BF16 (the file's F32 convolutions are
// BF16 values), activations F32 with BF16 at the GEMMs' inputs, attention in F32 (TF32 products).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "hy4_pack.hpp"   // (the pack's keys the geometry below reads - a pure header, no GPU include)

namespace hy4 {

struct VisionGeo {
    int dim = 1152, heads = 16, hd = 72, ff = 4304, layers = 27;
    int patch = 16, merge = 2, grid = 128, out_dim = 3072;
    float eps = 1e-5f;
    float mean[3] = {0.5f, 0.5f, 0.5f}, stdv[3] = {0.5f, 0.5f, 0.5f};
    int min_pixels = 4096, max_pixels = 4194304;
    int image_token = -1, image_start = -1, image_end = -1;
    int factor() const { return patch * merge; }
    // a picture's rows (its image tokens): (height / 32) * (width / 32 + 1); 0 for sides that are not multiples of 32
    // or more pixels than max_pixels
    int tokens(int width, int height) const;
};

// ---- the tower's facts without a GPU (the family's describe() and the host's planner read these; the engine's
// Vision delegates to the same figures - in_pack and geometry below - so the plan's loan and the tower's room are
// the same numbers, mm3's mm3_vision.hpp's shape).  The room carve is Vision::Impl::layout's, term for term. -------

// Whether the pack carries a tower (the same keys Vision::in_pack reads).
inline bool vision_in_pack(const Pack& pk) { return pk.has("vision.dim") && pk.get("v.patch_embd.weight") != nullptr; }

// The pack's vision geometry (the same keys, defaults and check Vision::geometry runs): false + err on a geometry
// the tower would refuse.
inline bool vision_geometry(const Pack& pk, VisionGeo& g, std::string& err) {
    g.dim = (int) pk.num("vision.dim", 1152);
    g.heads = (int) pk.num("vision.heads", 16);
    g.hd = g.heads > 0 ? g.dim / g.heads : 0;
    g.ff = (int) pk.num("vision.ff", 4304);
    g.layers = (int) pk.num("vision.layers", 27);
    g.patch = (int) pk.num("vision.patch", 16);
    g.merge = (int) pk.num("vision.merge", 2);
    g.grid = (int) pk.num("vision.grid", 128);
    g.out_dim = (int) pk.num("vision.out_dim", 3072);
    g.eps = (float) pk.num("vision.eps", 1e-5);
    g.min_pixels = (int) pk.num("vision.min_pixels", 4096);
    g.max_pixels = (int) pk.num("vision.max_pixels", 4194304);
    g.image_token = (int) pk.num("vision.image_token", -1);
    g.image_start = (int) pk.num("vision.image_start", -1);
    g.image_end = (int) pk.num("vision.image_end", -1);
    for (const char* k : {"vision.mean", "vision.std"}) {
        std::stringstream ss(pk.str(k, "0.5,0.5,0.5"));
        float* dst = std::strcmp(k, "vision.mean") == 0 ? g.mean : g.stdv;
        std::string x;
        for (int i = 0; i < 3 && std::getline(ss, x, ','); ++i) dst[i] = std::strtof(x.c_str(), nullptr);
    }
    if (g.heads < 1 || g.dim % g.heads || g.merge != 2 || g.patch < 1 || g.grid < 2 || g.out_dim != pk.g.n_embd ||
        g.image_token < 0 || g.image_start < 0 || g.image_end < 0 || g.max_pixels < g.factor() * g.factor() ||
        g.stdv[0] == 0 || g.stdv[1] == 0 || g.stdv[2] == 0) {
        err = "vision: a geometry in hy4.txt saguaro-hy4 does not run";
        return false;
    }
    return true;
}

// The device memory an encode of a picture of N patches takes - the engine's Vision::Impl::layout's carve, the
// same figures term for term (Vision::room_for and the family's plan book this, so the loan and the room are one
// number).  `oh`: the rows of blocks (a newline row each); the largest room takes oh = N / merge^2 (room_for's).
inline size_t vision_room(const VisionGeo& g, size_t N, size_t oh) {
    constexpr size_t kScoreBytes = (size_t) 128 << 20;   // attention's scores held at once (query rows x keys x heads)
    constexpr int kFfnRows = 4096;                       // the MLP's rows a pass (its 4304-wide middle held for them)
    constexpr size_t kWs = (size_t) 32 << 20;            // cuBLAS's workspace
    auto al = [](size_t n) { return (n + 255) & ~(size_t) 255; };
    const size_t D = (size_t) g.dim, P = (size_t) 3 * g.patch * g.patch, F = (size_t) g.ff;
    const size_t rc = std::min<size_t>(N, (size_t) kFfnRows);
    const size_t NB = N / ((size_t) g.merge * g.merge);
    // Impl::slot_bytes and Impl::pre_bytes, the same figures
    const size_t slot = al(8 * D * 4 + 6 * D * 4 + 4 * D * D * 2 + 256 * 8 + 2 * F * D * 2 + F * 4 + 4096);
    const size_t pre = al((D * P + 2 * D + 4 * D + 2 * (size_t) g.out_dim) * 4 + 6 * 256);
    size_t off = 0;
    auto take = [&](size_t b) { off += al(b); };
    take(pre);
    take(slot);
    take(slot);
    take(N * P * 4);            // the patches' pixels
    take(N * D * 4);            // h
    take(N * 3 * D * 4);        // qkv
    take(N * D * 4);            // att
    take(rc * F * 4);           // big
    take(std::max(N * D, rc * F) * 2);   // x16
    take(std::min(kScoreBytes, N * N * (size_t) g.heads * 4));   // sc
    take((NB + oh) * (size_t) g.out_dim * 4);   // out: a row a block, and a newline a row of blocks
    take(kWs);
    return off;
}
// The room of the largest picture the tower reads (Vision::room_for's figure: max_patches patches, oh = N / merge^2).
inline size_t vision_room_max(const VisionGeo& g) {
    const size_t N = (size_t) g.max_pixels / ((size_t) g.patch * g.patch);   // Impl::max_patches
    return vision_room(g, N, N / ((size_t) g.merge * g.merge));
}

// The rows the largest picture the tower reads carries (VisionGeo::tokens' rule: sides multiples of the factor, at
// most max_pixels pixels).  The worst case is a picture one factor wide (a = w / factor = 1) with its b = h / factor
// at the pixel bound: (max_pixels / factor^2) * 2 rows - and the engine's room_for sizes its output for exactly
// these rows (its out piece, NB + oh with NB = oh = max_patches / merge^2), so this is the worst case the loan is
// sized against.  8192 for the released geometry (a square picture of it carries 64 * 65 = 4160).
inline int64_t vision_tokens_per_picture(const VisionGeo& g) {
    const int64_t f = (int64_t) g.factor();
    return 2 * ((int64_t) g.max_pixels / (f * f));
}

class Vision {
public:
    Vision();
    ~Vision();
    Vision(const Vision&) = delete;
    Vision& operator=(const Vision&) = delete;

    // whether the pack has a vision tower (hy4.txt's vision.* keys, the mmproj file's tensors in tensors.txt)
    static bool in_pack(const Pack& pk);
    // its geometry from hy4.txt (false: one saguaro-hy4 does not run)
    static bool geometry(const Pack& pk, VisionGeo& g, std::string& err);
    // the device memory an encode of the largest picture takes (nothing is kept free for it: the engine lends it)
    static size_t room_for(const VisionGeo& g);
    // its weights in host memory (the BF16 matrices where `pk` maps them: it must outlive the tower), pictures encoded
    // on device `dev` - nothing of the tower stays in its memory between pictures: an encode takes the room it needs
    // (room_for() at most), copies the weights in a layer at a time and gives the room back
    bool load(const Pack& pk, int dev, std::string& err);
    const VisionGeo& geo() const;
    // the device memory an encode of a picture of these sides takes (0: sides the tower does not read)
    size_t room_of(int width, int height) const;
    // rgb: height x width x 3 bytes -> rows F32 [tokens][out_dim].  `room`: `room_bytes` of device `dev`'s memory
    // lent for the encode (idle memory of the caller's: its contents are lost) - used where the picture's room fits
    // in it, else (and with none) the encode allocates its own and frees it
    bool encode(const uint8_t* rgb, int width, int height, std::vector<float>& rows, std::string& err,
                uint8_t* room = nullptr, size_t room_bytes = 0);
    size_t host_bytes() const;   // its weights in host memory (or the pack's mapping)
    size_t room_bytes() const;   // room_for(geo())
    size_t last_bytes() const;   // the device memory the last encode took
    bool last_lent() const;      // ... in the room it was lent (false: its own allocation)
    int device() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p;
};

}  // namespace hy4
