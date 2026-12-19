// models/nemochonk/moe/moe.hpp - NemoChonk (Mistral 5 Nano) MoE, job N0.7: the CPU core - router (sigmoid,
// score-space bias, top-k, normalised-sigmoid weights), the latent down/up path, the MXFP4 / IQ3_S / Q8_0 /
// Q2_K experts with the relu^2 tanh-clamp epilogue, and the shared expert.  The arithmetic is ref.py's
// Model.moe (tools/nemochonk) held to llama.cpp 3ea58b12's seams, op for op:
//   - F32 / F16 / BF16 weights: activations rounded per the round_act rule (BF16 -> bf16, else pass), the dot
//     accumulated in f64 and cast to f32 - ref.py's mm();
//   - Q8_0 / MXFP4 / IQ3_S / Q2_K weights: activations quantised the ggml-cpu SIMD way (q8_0_quant: id =
//     127/amax, ties to even, f16 scale) and every 32-value block's dot taken as an exact int32 of the codes,
//     scaled by (act_scale * weight_scale) in f32 and accumulated in f32 - the same arithmetic moe_gpu.cu
//     runs, so the device path is the CPU path's bits up to FMA contraction (the bars absorb that; ref.py's
//     f64 matmul of the decoded values differs by ~1e-7 relative).  Q2_K's values are dl*code - ml per
//     16-value sub-block, so its block dot decomposes into two exact int code dots and two int activation
//     sums, dl*sum(a*code) - ml*sum(a) per sub-block (wblock32).
// Block layouts and codebook grids: llama.cpp MIT (third_party/ggml/ggml-common.h; the Q2_K decode is
// ggml's dequantize_row_q2_K, DS4's ds4_iq.cu decode).  No IQ2_M: the manager amendment (12-19) - no IQ2_M
// file is published; Q2_K is ggml-org's small file's expert type.
#pragma once

#include "nemochonk/moe/moe_types.hpp"

#if !defined(GGML_COMMON_DECL) && !defined(GGML_COMMON_IMPL)
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#endif
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace nemochonk::moe {

inline bool quantized(uint32_t t) { return t == kTypeQ8_0 || t == kTypeMXFP4 || t == kTypeIQ3_S || t == kTypeQ2_K; }

// ---- the bit-exact encodings, ggml-cpu's rows (the parity test cross-checks each against nemochonk/ref)
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f32_to_bf16(float f) {   // ggml_compute_fp32_to_bf16: round to nearest even, NaN kept quiet
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 64);
    return (uint16_t)((u + (0x7fff + ((u >> 16) & 1))) >> 16);
}
inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; --e; }
            u = s | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000 | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f32_to_f16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000;
    int32_t e = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffff;
    if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(s | 0x7c00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t)(s | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000;
        uint32_t sh = (uint32_t)(14 - e), hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return (uint16_t)(s | hm);
    }
    uint32_t hm = m >> 13, rem = m & 0x1fff;
    uint32_t out = s | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) ++out;
    return (uint16_t)out;
}
inline float e8m0_half(uint8_t x) {   // GGML_E8M0_TO_FP32_HALF: the scale of the doubled kvalues
    uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline float f16_at(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return f16_to_f32(h);
}

// quantize_row_q8_0 as llama.cpp's x86 path runs it (id = 127/amax, ties to even - the goldens' path; the
// ARM NEON path computes id = 1.0f/(amax/127) instead, a 1-ulp difference that can flip a tie on an ARM
// host), split into the codes and the f16 scale the exact-int matmuls consume: value j of a 32-block =
// (float)code[j] * dh[block]; a block whose amax underflows f16 gets dh 0 and zeroed codes, so it
// contributes nothing.  Idempotent on its own output (the amax element always codes to +-127), which is
// what lets the experts re-quantise rounded values.
inline void q8_0_quant(const float* x, size_t n, int8_t* codes, float* dh) {
    for (size_t b = 0; b < n; b += 32) {
        float amax = 0;
        for (size_t j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b + j]));
        const float d = f16_to_f32(f32_to_f16(amax / 127.0f)), id = amax != 0 ? 127.0f / amax : 0.0f;
        dh[b / 32] = d;
        for (size_t j = 0; j < 32; ++j) codes[b + j] = (int8_t)(d != 0 ? std::nearbyint(x[b + j] * id) : 0.0f);
    }
}
inline void round_q8_0(const float* x, float* y, size_t n) {
    std::vector<int8_t> c(n);
    std::vector<float> d(n / 32);
    q8_0_quant(x, n, c.data(), d.data());
    for (size_t i = 0; i < n; ++i) y[i] = (float)c[i] * d[i / 32];
}

// the activation a matmul sees, per ref.py's round_act: BF16 weights round to bf16, the quantised ones to Q8_0,
// F32 / F16 leave them alone
inline void round_act(uint32_t wtype, const float* x, float* y, size_t n) {
    if (wtype == kTypeBF16) {
        for (size_t i = 0; i < n; ++i) y[i] = round_bf16(x[i]);
    } else if (quantized(wtype)) {
        round_q8_0(x, y, n);
    } else {
        std::memcpy(y, x, n * 4);
    }
}

// ---- the model's ops, in ref.py's (ggml-cpu's) order
inline float sigmoid_f32(float x) { return (float)(1.0 / (1.0 + std::exp(-(double)x))); }

inline void relu2_one(float x, float* y, float limit) {   // build_relu_clamp + ggml_sqr on one value
    float t = std::tanh(x * (1.0f / limit)) * limit;
    t = t > 0.0f ? t : 0.0f;
    *y = t * t;
}
inline void relu2_clamp(const float* x, float* y, size_t n, float limit) {
    for (size_t i = 0; i < n; ++i) relu2_one(x[i], y + i, limit);
}

// ggml_rms_norm (+ ggml_mul) in ggml-cpu's order: f64 sum of f32 squares, f32 mean and 1/sqrt, f32 (x * inv) * w
inline void rms_norm(const float* x, float* y, const float* w, size_t n, float eps) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += (double)x[i] * x[i];
    const float mean = (float)(s / (double)n), inv = 1.0f / std::sqrt(mean + eps);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// ref.py's topk_set: the k largest, equal scores to the lower index, ids ascending
inline void topk_row(const float* scores, size_t ne, size_t k, int32_t* ids) {
    std::vector<uint8_t> taken(ne, 0);
    for (size_t j = 0; j < k; ++j) {
        float best = -INFINITY;
        size_t bi = 0;
        for (size_t i = 0; i < ne; ++i)
            if (!taken[i] && scores[i] > best) {
                best = scores[i];
                bi = i;
            }
        taken[bi] = 1;
        ids[j] = (int32_t)bi;
    }
    std::sort(ids, ids + k);
}

// ref.py's route_weights: the picked probs, ggml_sum_rows (f64 sum) clamped at 2^-14 and divided in f32, times
// the routed scale
inline void route_weights(const float* probs, const int32_t* ids, float* w, size_t k, float scale, bool renorm) {
    double s = 0;
    for (size_t j = 0; j < k; ++j) {
        w[j] = probs[ids[j]];
        s += (double)w[j];
    }
    if (renorm) {
        const float sf = (float)s, den = sf > 6.103515625e-5f ? sf : 6.103515625e-5f;
        for (size_t j = 0; j < k; ++j) w[j] = w[j] / den;
    }
    for (size_t j = 0; j < k; ++j) w[j] = w[j] * scale;
}

// IQ3_S: one 32-value sub-block of a 256-value block (110 bytes: f16 d, qs[64] at 2, qh[8] at 66, signs[32] at
// 74, scales[4] at 106) as 32 signed grid codes - DS4's ds4_iq.cu decode: eight 9-bit grid indices (8 bits of
// qs + the qh bit), the sign bits, and the value d * s * code with s = 1 + 2*nibble odd per sub-block.
inline void iq3s_sub_codes(const uint8_t* blk, int ib, int8_t* codes) {
    const uint8_t* qs = blk + 2;
    auto ld2 = [](const uint8_t* p) {
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    };
    const uint32_t w0 = ld2(qs + 8 * ib), w1 = ld2(qs + 8 * ib + 4), h = blk[66 + ib], s4 = ld2(blk + 74 + 4 * ib);
    for (int l = 0; l < 4; ++l) {
        const uint32_t w = l < 2 ? w0 : w1, sh = (uint32_t)(16 * (l & 1));
        const uint32_t i1 = ((w >> sh) & 255u) | ((h << (8 - 2 * l)) & 256u);
        const uint32_t i2 = ((w >> (sh + 8)) & 255u) | ((h << (7 - 2 * l)) & 256u);
        const uint32_t sg = s4 >> (8 * l);
        const uint32_t g[2] = {iq3s_grid[i1], iq3s_grid[i2]};
        for (int t = 0; t < 2; ++t)
            for (int j = 0; j < 4; ++j) {
                const int v = (int)((g[t] >> (8 * j)) & 0xffu);
                codes[8 * l + 4 * t + j] = (int8_t)(((sg >> (4 * t + j)) & 1u) ? -v : v);
            }
    }
}

// a weight row as float (the f64 paths and the tests' views); n a multiple of the format's block
inline void decode_row(uint32_t type, const uint8_t* raw, size_t n, float* out) {
    switch (type) {
    case kTypeF32:
        std::memcpy(out, raw, n * 4);
        return;
    case kTypeF16:
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32((uint16_t)(raw[2 * i] | raw[2 * i + 1] << 8));
        return;
    case kTypeBF16:
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32((uint16_t)(raw[2 * i] | raw[2 * i + 1] << 8));
        return;
    case kTypeQ8_0:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = raw + 34 * b;
            const float d = f16_at(blk);
            for (int j = 0; j < 32; ++j) out[32 * b + j] = (float)(int8_t)blk[2 + j] * d;
        }
        return;
    case kTypeMXFP4:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = raw + 17 * b;
            const float d = e8m0_half(blk[0]);
            for (int j = 0; j < 16; ++j) {
                out[32 * b + j] = kvalues_fp4[blk[1 + j] & 15] * d;
                out[32 * b + j + 16] = kvalues_fp4[blk[1 + j] >> 4] * d;
            }
        }
        return;
    case kTypeIQ3_S:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* blk = raw + 110 * b;
            const float d = f16_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                int8_t c[32];
                iq3s_sub_codes(blk, ib, c);
                const float s = 1.0f + 2.0f * (float)((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15);
                for (int j = 0; j < 32; ++j) out[256 * b + 32 * ib + j] = d * s * (float)c[j];
            }
        }
        return;
    case kTypeQ2_K:   // ggml's dequantize_row_q2_K: value = dl*code - ml per 16-value sub-block
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* blk = raw + 84 * b;
            const float d = f16_at(blk + 80), dmin = f16_at(blk + 82);
            for (size_t v = 0; v < 256; ++v) {
                const uint8_t sc = blk[v >> 4];
                const float dl = d * (float)(sc & 0xF), ml = dmin * (float)(sc >> 4);
                const uint8_t qb = blk[16 + 32 * (v >> 7) + 16 * ((v >> 4) & 1) + (v & 15)];
                out[256 * b + v] = dl * (float)((qb >> (2 * ((v >> 5) & 3))) & 3) - ml;
            }
        }
        return;
    default:
        break;
    }
}

// one F32 / F16 / BF16 weight value
inline float wval(uint32_t wt, const uint8_t* p) {
    if (wt == kTypeF32) {
        float f;
        std::memcpy(&f, p, 4);
        return f;
    }
    if (wt == kTypeF16) return f16_to_f32((uint16_t)(p[0] | p[1] << 8));
    return bf16_to_f32((uint16_t)(p[0] | p[1] << 8));
}

// the codes and the scale of 32 values (block b) of a quantised weight row of `in` values: MXFP4 (the doubled
// E2M1 values under an E8M0 scale), Q8_0 (int8 under f16), IQ3_S (signed grid codes under d * s; `in` a
// multiple of 256).  The CPU mirror of moe_gpu.cu's device decode.
inline void wcode32(uint32_t wt, const uint8_t* row, size_t b, int8_t* codes, float* ws) {
    if (wt == kTypeMXFP4) {
        const uint8_t* blk = row + b * 17;
        const float d = e8m0_half(blk[0]);
        for (int j = 0; j < 16; ++j) {
            codes[j] = kvalues_fp4[blk[1 + j] & 15];
            codes[j + 16] = kvalues_fp4[blk[1 + j] >> 4];
        }
        *ws = d;
    } else if (wt == kTypeQ8_0) {
        const uint8_t* blk = row + b * 34;
        for (int j = 0; j < 32; ++j) codes[j] = (int8_t)blk[2 + j];
        *ws = f16_at(blk);
    } else {
        const uint8_t* blk = row + (b / 8) * 110;
        const int ib = b & 7;
        iq3s_sub_codes(blk, ib, codes);
        *ws = f16_at(blk) * (1.0f + 2.0f * (float)((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15));
    }
}

// the f32 contribution of one 32-value block of a quantised weight row against 32 activation codes:
// Q8_0 / MXFP4 / IQ3_S take wcode32's codes x scale; Q2_K's values are dl*code - ml per 16-value sub-block
// (dl = d*(sc&0xF), ml = dmin*(sc>>4), sc = scales[2*(b&7)+h]; the 84-byte block is scales[16], qs[64],
// d (f16) at 80, dmin (f16) at 82 - ggml's dequantize_row_q2_K, DS4's ds4_iq.cu decode), so its block dot
// decomposes into two exact int code dots and two int activation sums, dl*sum(a*code) - ml*sum(a) per
// sub-block.  The CPU mirror of moe_gpu.cu's wblock32_d, same op order.
inline float wblock32(uint32_t wt, const uint8_t* row, size_t b, const int8_t* ac, float ad) {
    if (wt == kTypeQ2_K) {
        const uint8_t* blk = row + (b / 8) * 84;
        const float d = f16_at(blk + 80), dmin = f16_at(blk + 82);
        float acc = 0;
        for (int h = 0; h < 2; ++h) {
            const int s = 2 * (int)(b & 7) + h;
            const uint8_t sc = blk[s];
            const float dl = d * (float)(sc & 0xF), ml = dmin * (float)(sc >> 4);
            int dot = 0, asum = 0;
            for (int l = 0; l < 16; ++l) {
                const size_t vl = (32 * b + 16 * (size_t)h + l) & 255;
                const uint8_t qb = blk[16 + 32 * (vl >> 7) + 16 * ((vl >> 4) & 1) + (vl & 15)];
                const int a = (int)ac[16 * h + l];
                dot += a * (int)((qb >> (2 * ((vl >> 5) & 3))) & 3);
                asum += a;
            }
            acc += (float)dot * (ad * dl);
            acc -= (float)asum * (ad * ml);
        }
        return acc;
    }
    int8_t wc[32];
    float ws;
    wcode32(wt, row, b, wc, &ws);
    int dot = 0;
    for (int j = 0; j < 32; ++j) dot += (int)ac[j] * (int)wc[j];
    return (float)dot * (ad * ws);
}

// ---- the matmuls
// y (T, out) = W (out, in) @ x (T, in) with W's activation rounding and, for the quantised weights, the
// exact-int path above.  in a multiple of 32.
inline void dense_mm(uint32_t wt, const uint8_t* wraw, size_t in, size_t out, const float* x, float* y, size_t T) {
    std::vector<float> xr(T * in);
    round_act(wt, x, xr.data(), T * in);
    if (quantized(wt)) {
        std::vector<int8_t> ac(T * in);
        std::vector<float> ad(T * (in / 32));
        for (size_t t = 0; t < T; ++t) q8_0_quant(xr.data() + t * in, in, ac.data() + t * in, ad.data() + t * (in / 32));
        for (size_t t = 0; t < T; ++t)
            for (size_t o = 0; o < out; ++o) {
                const uint8_t* row = wraw + o * row_bytes(wt, in);
                float acc = 0;
                for (size_t b = 0; b < in / 32; ++b)
                    acc += wblock32(wt, row, b, ac.data() + t * in + 32 * b, ad[t * (in / 32) + b]);
                y[t * out + o] = acc;
            }
        return;
    }
    for (size_t t = 0; t < T; ++t)
        for (size_t o = 0; o < out; ++o) {
            double s = 0;
            const uint8_t* row = wraw + o * (wt == kTypeF32 ? in * 4 : in * 2);
            for (size_t k = 0; k < in; ++k) s += (double)wval(wt, row + k * (wt == kTypeF32 ? 4 : 2)) * xr[t * in + k];
            y[t * out + o] = (float)s;
        }
}

// one expert's up row: a[o] = relu2_clamp(W_up[e][o] . v), v the row's input (rounded here per W's type); the
// quantised types take the exact-int path, the rest f64
inline void expert_up(uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const float* v, float* a, float clamp) {
    std::vector<float> vr(in);
    round_act(wt, v, vr.data(), in);
    std::vector<int8_t> ac(in);
    std::vector<float> ad(in / 32);
    if (quantized(wt)) q8_0_quant(vr.data(), in, ac.data(), ad.data());
    for (size_t o = 0; o < out; ++o) {
        const uint8_t* row = wrow + o * row_bytes(wt, in);
        if (quantized(wt)) {
            float acc = 0;
            for (size_t b = 0; b < in / 32; ++b) acc += wblock32(wt, row, b, ac.data() + 32 * b, ad[b]);
            relu2_one(acc, a + o, clamp);
        } else {
            double s = 0;
            for (size_t k = 0; k < in; ++k) s += (double)wval(wt, row + k * (wt == kTypeF32 ? 4 : 2)) * vr[k];
            relu2_one((float)s, a + o, clamp);
        }
    }
}

// one expert's down row: slot[l] = W_down[e][l] . q(a), a the relu^2 clamped up output (rounded here per W's
// type); the quantised types take the exact-int path, the rest f64
inline void expert_down(uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const float* a, float* slot) {
    std::vector<float> ar(in);
    round_act(wt, a, ar.data(), in);
    std::vector<int8_t> ac(in);
    std::vector<float> ad(in / 32);
    if (quantized(wt)) q8_0_quant(ar.data(), in, ac.data(), ad.data());
    for (size_t l = 0; l < out; ++l) {
        const uint8_t* row = wrow + l * row_bytes(wt, in);
        if (quantized(wt)) {
            float acc = 0;
            for (size_t b = 0; b < in / 32; ++b) acc += wblock32(wt, row, b, ac.data() + 32 * b, ad[b]);
            slot[l] = acc;
        } else {
            double s = 0;
            for (size_t k = 0; k < in; ++k) s += (double)wval(wt, row + k * (wt == kTypeF32 ? 4 : 2)) * ar[k];
            slot[l] = (float)s;
        }
    }
}

// ---- the layer
// moe_forward: ref.py's Model.moe on one block.  x is the FFN input (the mixer's read; the shared expert's),
// routed the shortcut stream's read (the router's and the latent path's).  Every MoeResult seam is filled.
inline void moe_forward(const Layer& L, const float* x, const float* routed, size_t T, MoeResult& R) {
    const LayerParams& p = L.p;
    const size_t ne = p.experts, k = p.top_k, dim = p.dim, lat = p.latent, fexp = p.ffn;
    // moe_gpu_run's geometry guards, minus the two the CPU core does not share: k <= 16 is the kernel's
    // picks[16] limit, and F32 / BF16 experts are the CPU core's own.  One check is stricter here: the
    // margin seam below reads an unselected k+1-th expert, so k == ne is rejected (the device computes
    // no margin and admits it)
    if (T == 0 || ne == 0 || k == 0 || k >= ne || dim == 0 || lat == 0 || fexp == 0)
        throw std::runtime_error("nemochonk moe: empty or invalid geometry");
    if (dim % 32 || lat % 32 || fexp % 32)
        throw std::runtime_error("nemochonk moe: the contractions must be multiples of 32");
    if (!type_supported(L.t_gate) || !type_supported(L.t_lat_down) || !type_supported(L.t_lat_up) ||
        !type_supported(L.t_sh_up) || !type_supported(L.t_sh_down) || !type_supported(L.t_up) ||
        !type_supported(L.t_down))
        throw std::runtime_error("nemochonk moe: unsupported weight type");
    if ((L.t_up == kTypeIQ3_S && lat % 256) || (L.t_down == kTypeIQ3_S && fexp % 256) ||
        (L.t_up == kTypeQ2_K && lat % 256) || (L.t_down == kTypeQ2_K && fexp % 256))
        throw std::runtime_error("nemochonk moe: IQ3_S / Q2_K need their contraction a multiple of 256");
    R.logits.assign(T * ne, 0);
    R.probs.assign(T * ne, 0);
    R.sel.assign(T * ne, 0);
    R.ids.assign(T * k, 0);
    R.weights.assign(T * k, 0);
    R.margin.assign(T, 0);
    R.latent.assign(T * lat, 0);
    R.acc.assign(T * lat, 0);
    R.routed.assign(T * lat, 0);
    R.shared.assign(T * dim, 0);
    R.y.assign(T * dim, 0);

    dense_mm(L.t_gate, L.gate, dim, ne, routed, R.logits.data(), T);
    for (size_t i = 0; i < T * ne; ++i) R.probs[i] = sigmoid_f32(R.logits[i]);
    std::vector<float> srt(ne);
    for (size_t t = 0; t < T; ++t) {
        for (size_t e = 0; e < ne; ++e)
            R.sel[t * ne + e] = (p.bias_in_score_space ? R.probs[t * ne + e] : R.logits[t * ne + e]) + L.bias[e];
        topk_row(R.sel.data() + t * ne, ne, k, R.ids.data() + t * k);
        route_weights(R.probs.data() + t * ne, R.ids.data() + t * k, R.weights.data() + t * k, k, p.routed_scale,
                      p.renorm);
        std::memcpy(srt.data(), R.sel.data() + t * ne, ne * 4);
        std::partial_sort(srt.begin(), srt.begin() + k + 1, srt.end(), std::greater<float>());
        R.margin[t] = srt[k - 1] - srt[k];
    }

    dense_mm(L.t_lat_down, L.lat_down, dim, lat, routed, R.latent.data(), T);

    // the routed experts, grouped over the rows' picks (ref.py's per-expert loop); the slot of a pick lands in
    // acc weighted, in j order
    std::vector<float> a(fexp), slot(lat);
    for (size_t e = 0; e < ne; ++e) {
        const uint8_t* up_e = L.up + row_bytes(L.t_up, fexp * lat) * e;
        const uint8_t* dn_e = L.down + row_bytes(L.t_down, lat * fexp) * e;
        for (size_t t = 0; t < T; ++t)
            for (size_t j = 0; j < k; ++j) {
                if (R.ids[t * k + j] != (int32_t)e) continue;
                expert_up(L.t_up, up_e, lat, fexp, R.latent.data() + t * lat, a.data(), p.clamp);
                expert_down(L.t_down, dn_e, fexp, lat, a.data(), slot.data());
                for (size_t i = 0; i < lat; ++i) R.acc[t * lat + i] += slot[i] * R.weights[t * k + j];
            }
    }
    for (size_t t = 0; t < T; ++t)
        rms_norm(R.acc.data() + t * lat, R.routed.data() + t * lat, L.routed_norm, lat, p.eps);

    std::vector<float> si(T * fexp);
    dense_mm(L.t_sh_up, L.sh_up, dim, fexp, x, si.data(), T);
    relu2_clamp(si.data(), si.data(), T * fexp, p.clamp);
    dense_mm(L.t_sh_down, L.sh_down, fexp, dim, si.data(), R.shared.data(), T);

    std::vector<float> ly(T * dim);
    dense_mm(L.t_lat_up, L.lat_up, lat, dim, R.routed.data(), ly.data(), T);
    for (size_t i = 0; i < T * dim; ++i) R.y[i] = R.shared[i] + ly[i];
}

}  // namespace nemochonk::moe