// include/maya/kernels/glimmer_linear_body.inc - the linear layers' computation in ONE body, shared by the
// CPU backend (src/kernels/cpu/glimmer_linear.cpp) and the CUDA / HIP kernels
// (src/kernels/cuda/glimmer_linear.cu), and by the head's backends (models/glimmer/kernels/head_cpu.cpp,
// head.cu): every function here is portable C++, and GLM_LINEAR_DEVICE makes it host + device under
// nvcc / hipcc (the CUDA / HIP backend's embd_norm runs the same dequant and norm on the HOST, which is
// why the host half is here) and a plain inline under g++.  A block's decode, a GEMV row's dot, the
// head's epilogue and an element's op order are therefore the same on every backend; only the loop and
// reduction structure around them is per backend.  (The macro is named apart from the frozen
// family-local copy's own GL_DEVICE, so the two bodies can never collide in one translation unit.)
//
// Included exactly once per translation unit, after glimmer_linear.hpp.  Not a header on its own.
//
// The body moved here from models/glimmer/kernels/linear_body.inc (GL0.4 as delivered) with the five
// shared rows; the family-local version it moved from is frozen verbatim at
// src/kernels/glimmer_linear_local_ref.hpp, and src/kernels/glimmer_linear_parity.cpp holds the two to
// each other bitwise.
//
// The block decodes and the q8_1 quantise's warp butterfly are transcribed from ggml/src/ggml-quants.c at
// the pinned llama.cpp 3cf03257 (MIT License, Copyright (c) 2023-2026 The ggml authors) - the same source
// include/maya/artifact/dequant.hpp transcribes and src/kernels/cuda/dequant_bf16.cu carries this notice
// for; that header is host-only (std::vector), so a kernel cannot reuse it. models/glimmer's
// tests/linear_test.cpp checks this body's decodes against maya's on random blocks of every accepted type
// rather than trusting the copy.  The fp16 conversions come from maya/kernels/f16_bits.hpp, whose bits are
// checked against numpy's float16, rather than cuda_fp16.h - so one source serves nvcc and hipcc alike,
// and a q8_1 block's bits are the registry kernel's bits.
//
// The op order mirrors tools/glimmer/ref.py: a GEMV row accumulates f32 products in the head chain's
// accumulator (GL_ACC, double by default) and rounds once to f32, and a norm is a double sum of f32
// squares with an f32 mean and scale.

#include "maya/kernels/f16_bits.hpp"

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define GLM_LINEAR_DEVICE __host__ __device__ __forceinline__
#else
#define GLM_LINEAR_DEVICE static inline
#endif

// The head chain's accumulator - a GEMV row's dot (dot_f32_act / dot_q81_act) and the epilogue's
// tanh (gl_tanh, via head_epilogue).  double on every build this tree ships: the CPU backend's
// arithmetic is the reference the goldens are held to, and the default instantiation below is
// today's bits bit for bit.  A build without a usable double (Metal / MSL) picks its own - float
// today, Kahan later - by defining GLIMMER_ACC before this include; a float build is held to the
// goldens' 1e-5 bar by head_fixture_test's float case.  Nothing in the head chain hard-codes
// double: the dots and the epilogue are parameterised on GL_ACC.
#ifndef GLIMMER_ACC
#define GLIMMER_ACC double
#endif

namespace maya::kernels {
namespace detail {

/// The head chain's accumulator type (the file note's GLIMMER_ACC - double unless the build says otherwise).
using GL_ACC = GLIMMER_ACC;

// ---- q8_1.  Layout is llama.cpp's and maya::kernels::native_mmvq's Q81Block: the fp16 scale, then the
// fp16 warp sum of the original floats, then the int8 codes - 36 bytes.
struct Q81Block {
    uint16_t d;    ///< fp16 bits of the block scale
    uint16_t sum;  ///< fp16 bits of the clamped warp sum
    int8_t qs[32];
};

GLM_LINEAR_DEVICE float q81_d(const Q81Block* b) { return maya::kernels::f32_from_f16(b->d); }

GLM_LINEAR_DEVICE float q81_sum(const Q81Block* b) { return maya::kernels::f32_from_f16(b->sum); }

GLM_LINEAR_DEVICE float clamp_fp16(float v) { return fmaxf(-65504.0f, fminf(65504.0f, v)); }

// The warp butterfly's add order, exactly: __shfl_xor_sync at 16, 8, 4, 2, 1 over 32 lanes, every lane
// reading the previous round's values.  Every lane lands on the same bits, so lane 0's is the block's
// sum - and reproducing the order here is what makes a block's sum identical on both backends.
GLM_LINEAR_DEVICE float butterfly_sum(const float* v) {
    float lane[32], next[32];
    for (int i = 0; i < 32; ++i) lane[i] = v[i];
    for (int off = 16; off > 0; off >>= 1) {
        for (int i = 0; i < 32; ++i) next[i] = lane[i] + lane[i ^ off];
        for (int i = 0; i < 32; ++i) lane[i] = next[i];
    }
    return lane[0];
}

// One 32-value block of an activation, in llama.cpp's quantize_q8_1: the scale is min(amax / 127,
// 65504), the codes are round(x / d) clamped to +-127, and the stored sum is the butterfly sum of the
// ORIGINAL floats - not of the codes times the scale, which is not the same number.
GLM_LINEAR_DEVICE void quantize_q81_block(const float* x, Q81Block* out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const float d = fminf(amax / 127.0f, 65504.0f);
    out->d = maya::kernels::f16_from_f32(d);
    out->sum = maya::kernels::f16_from_f32(clamp_fp16(butterfly_sum(x)));
    for (int i = 0; i < 32; ++i) {
        if (amax == 0.0f) {
            out->qs[i] = 0;
        } else {
            out->qs[i] = (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(x[i] / d)));
        }
    }
}

// The activation a q8_1 block stands for: the codes times the block's own scale.
GLM_LINEAR_DEVICE void q81_expand(const Q81Block* b, float* out) {
    const float d = q81_d(b);
    for (int i = 0; i < 32; ++i) out[i] = (float) b->qs[i] * d;
}

GLM_LINEAR_DEVICE uint16_t rd16(const uint8_t* p) { return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8)); }

// ---- weight blocks.  Each takes one GGUF block of its type and writes its elements in element order.
// Sizes are the pinned commit's: 18 B / 32 (Q4_0, IQ4_NL), 22 / 32 (Q5_0), 34 / 32 (Q8_0), 18 / 64
// (Q2_0), 110 / 256 (Q3_K), 136 / 256 (IQ4_XS), 144 / 256 (Q4_K), 176 / 256 (Q5_K), 210 / 256 (Q6_K).

GLM_LINEAR_DEVICE void dequant_f32(const uint8_t* p, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* q = p + i * 4;
        const uint32_t bits = (uint32_t) q[0] | ((uint32_t) q[1] << 8) | ((uint32_t) q[2] << 16) |
                            ((uint32_t) q[3] << 24);
        float v;
        __builtin_memcpy(&v, &bits, 4);
        out[i] = v;
    }
}

GLM_LINEAR_DEVICE void dequant_q8_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const int8_t* qs = (const int8_t*) (block + 2);
    for (int j = 0; j < 32; ++j) out[j] = (float) qs[j] * d;
}

GLM_LINEAR_DEVICE void dequant_q4_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = (float) ((int) (qs[j] & 0x0F) - 8) * d;
        out[j + 16] = (float) ((int) (qs[j] >> 4) - 8) * d;
    }
}

GLM_LINEAR_DEVICE void dequant_q5_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qh = block + 2;
    const uint8_t* qs = block + 6;
    const uint32_t h = (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) |
                       ((uint32_t) qh[3] << 24);
    for (int j = 0; j < 16; ++j) {
        const int x0 = (int) (qs[j] & 0x0F) | (int) (((h >> j) & 1u) << 4);
        const int x1 = (int) (qs[j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4);
        out[j] = (float) (x0 - 16) * d;
        out[j + 16] = (float) (x1 - 16) * d;
    }
}

// IQ4_NL's codebook, verbatim from ggml-common.h at 3cf03257.  Not a linear grid, so it has to be exact
// rather than derived.
GLM_LINEAR_DEVICE float iq4_nl_value(int code) {
    static const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                      1,     13,   25,   38,   53,   69,   89,   113};
    return (float) kIQ4NL[code];
}

GLM_LINEAR_DEVICE void dequant_iq4_nl(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * iq4_nl_value(qs[j] & 0x0F);
        out[j + 16] = d * iq4_nl_value(qs[j] >> 4);
    }
}

GLM_LINEAR_DEVICE void dequant_q2_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 64; ++j) {
        const int code = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        out[j] = (float) (code - 1) * d;
    }
}

// The 6-bit scale / min unpack the K-formats share: the low 4 bits of the second half come from q[j + 4]
// and the high 2 from the low halves' top bits.  It cannot be recalled reliably, so it is written out.
GLM_LINEAR_DEVICE void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = (uint8_t) (q[j] & 63);
        m = (uint8_t) (q[j + 4] & 63);
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

GLM_LINEAR_DEVICE void dequant_q4_K(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const float mn = maya::kernels::f32_from_f16(rd16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* q = block + 16;
    float* y = out;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float) sc, m1 = mn * (float) m;
        scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float) sc, m2 = mn * (float) m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float) (q[l] & 0x0F) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float) (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

GLM_LINEAR_DEVICE void dequant_q5_K(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const float mn = maya::kernels::f32_from_f16(rd16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qh = block + 16;
    const uint8_t* ql = block + 48;
    uint8_t u1 = 1, u2 = 2;
    int is = 0;
    float* y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float) sc, m1 = mn * (float) m;
        scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float) sc, m2 = mn * (float) m;
        for (int l = 0; l < 32; ++l)
            *y++ = d1 * (float) ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l)
            *y++ = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t) (u1 << 2);
        u2 = (uint8_t) (u2 << 2);
    }
}

GLM_LINEAR_DEVICE void dequant_q6_K(const uint8_t* block, float* out) {
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* sc = (const int8_t*) (block + 192);
    const float d = maya::kernels::f32_from_f16(rd16(block + 208));
    float* y = out;
    for (int nn = 0; nn < 256; nn += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int) ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int) ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * (float) sc[is] * (float) q1;
            y[l + 32] = d * (float) sc[is + 2] * (float) q2;
            y[l + 64] = d * (float) sc[is + 4] * (float) q3;
            y[l + 96] = d * (float) sc[is + 6] * (float) q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

GLM_LINEAR_DEVICE void dequant_iq4_xs(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint16_t sh = rd16(block + 2);
    const uint8_t* sl = block + 4;
    const uint8_t* qs = block + 8;
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j] = dl * iq4_nl_value(qs[j] & 0x0F);
            y[j + 16] = dl * iq4_nl_value(qs[j] >> 4);
        }
        y += 32;
        qs += 16;
    }
}

GLM_LINEAR_DEVICE uint32_t rd32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// Q3_K has no dmin: its 16 six-bit scales are SIGNED with a -32 bias, and they do not fit in 12 bytes
// linearly, so ggml bit-repacks them through three 32-bit masks before use.  The low 2 bits are offset
// by -4 when the high bit is CLEAR, i.e. the correction is negative.  Both details are easy to get
// backwards, which is why this is transcribed rather than recalled.
GLM_LINEAR_DEVICE void dequant_q3_K(const uint8_t* block, float* out) {
    const uint8_t* hm = block;
    const uint8_t* q = block + 32;
    const float d_all = maya::kernels::f32_from_f16(rd16(block + 108));
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0F0F0F0Fu;
    const uint32_t a0 = rd32(block + 96), a1 = rd32(block + 100), tmp = rd32(block + 104);
    const uint32_t sc[4] = {(a0 & kmask2) | (((tmp >> 0) & kmask1) << 4),
                            (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
                            ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
                            ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)};
    float* y = out;
    int is = 0;
    uint8_t m = 1;  // declared before the n loop, as ggml does: it does not reset between halves
    for (int nn = 0; nn < 256; nn += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * (float) ((int8_t) ((sc[is >> 2] >> (8 * (is & 3))) & 0xFFu) - 32);
            ++is;
            for (int l = 0; l < 16; ++l)
                *y++ = dl * (float) ((int8_t) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            dl = d_all * (float) ((int8_t) ((sc[is >> 2] >> (8 * (is & 3))) & 0xFFu) - 32);
            ++is;
            for (int l = 0; l < 16; ++l)
                *y++ = dl * (float) ((int8_t) ((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2;
            m = (uint8_t) (m << 1);
        }
        q += 32;
    }
}

GLM_LINEAR_DEVICE void dequant_f16(const uint8_t* p, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = maya::kernels::f32_from_f16(rd16(p + 2 * i));
}

// Elements and bytes per GGUF block.  The element types are not block-structured, so they report the
// whole row and dequant_row treats them as one pass.
GLM_LINEAR_DEVICE int64_t block_elems(int type) {
    switch (type) {
        case 2: case 20: case 8: return 32;   // Q4_0, IQ4_NL, Q8_0
        case 6: return 32;                    // Q5_0
        case 42: return 64;                   // Q2_0
        case 11: case 12: case 13: case 14: case 23: return 256;  // Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS
        default: return 0;                    // 0 (F32), 1 (F16): element types
    }
}

GLM_LINEAR_DEVICE int64_t block_bytes(int type) {
    switch (type) {
        case 2: case 20: return 18;   // Q4_0, IQ4_NL
        case 6: return 22;            // Q5_0
        case 8: return 34;            // Q8_0
        case 42: return 18;           // Q2_0
        case 11: return 110;          // Q3_K
        case 23: return 136;          // IQ4_XS
        case 12: return 144;          // Q4_K
        case 13: return 176;          // Q5_K
        case 14: return 210;          // Q6_K
        default: return 0;
    }
}

GLM_LINEAR_DEVICE void dequant_block(int type, const uint8_t* block, float* out) {
    switch (type) {
        case 2: dequant_q4_0(block, out); break;
        case 6: dequant_q5_0(block, out); break;
        case 8: dequant_q8_0(block, out); break;
        case 42: dequant_q2_0(block, out); break;
        case 11: dequant_q3_K(block, out); break;
        case 12: dequant_q4_K(block, out); break;
        case 13: dequant_q5_K(block, out); break;
        case 14: dequant_q6_K(block, out); break;
        case 20: dequant_iq4_nl(block, out); break;
        case 23: dequant_iq4_xs(block, out); break;
        default: break;
    }
}

// One weight row, n elements -> out.  Element types are one pass; the quantised types walk their blocks.
// This is the only place a weight block is interpreted, on either backend.
GLM_LINEAR_DEVICE void dequant_row(int type, const uint8_t* w, float* out, int64_t n) {
    if (type == 0) { dequant_f32(w, out, n); return; }
    if (type == 1) { dequant_f16(w, out, n); return; }
    const int64_t be = block_elems(type), bb = block_bytes(type);
    for (int64_t k = 0; k < n; k += be) dequant_block(type, w + (k / be) * bb, out + k);
}

// ---- the dots (GL0.5 moved them here from linear.cu, so the head's kernel runs the very same one):
// one weight row against one activation row, the CPU backend's accumulation order - the f32 products
// added in the accumulator (GL_ACC, double by default) in element order, rounded once to f32.  The
// weight dequantises block by block into a 256-element stack scratch (the largest GGUF block); the
// element types run through the same scratch in 256-element chunks.  A block's decode is the body's,
// so the products are the CPU's products.

template <class Acc = GL_ACC>
GLM_LINEAR_DEVICE Acc dot_f32_act(int type, const uint8_t* w, int64_t n_in, const float* xr) {
    Acc s = (Acc) 0;
    float sc[256];
    if (type == 0 || type == 1) {
        for (int64_t k = 0; k < n_in; k += 256) {
            const int64_t m = n_in - k < 256 ? n_in - k : 256;
            if (type == 0)
                dequant_f32(w + 4 * k, sc, m);
            else
                dequant_f16(w + 2 * k, sc, m);
            for (int64_t j = 0; j < m; ++j) s += (Acc) sc[j] * (Acc) xr[k + j];
        }
        return s;
    }
    const int64_t be = block_elems(type), bb = block_bytes(type);
    for (int64_t k = 0; k < n_in; k += be) {
        dequant_block(type, w + (k / be) * (size_t) bb, sc);
        for (int64_t j = 0; j < be; ++j) s += (Acc) sc[j] * (Acc) xr[k + j];
    }
    return s;
}

template <class Acc = GL_ACC>
GLM_LINEAR_DEVICE Acc dot_q81_act(int type, const uint8_t* w, int64_t n_in, const uint8_t* xq_row) {
    Acc s = (Acc) 0;
    float sc[256], xa[32];
    const Q81Block* col = (const Q81Block*) xq_row;
    if (type == 0 || type == 1) {
        for (int64_t b = 0; b < n_in / 32; ++b) {
            q81_expand(col + b, xa);
            if (type == 0)
                dequant_f32(w + 128 * b, sc, 32);
            else
                dequant_f16(w + 64 * b, sc, 32);
            for (int j = 0; j < 32; ++j) s += (Acc) sc[j] * (Acc) xa[j];
        }
        return s;
    }
    const int64_t be = block_elems(type), bb = block_bytes(type);
    for (int64_t k = 0; k < n_in; k += be) {
        dequant_block(type, w + (k / be) * (size_t) bb, sc);
        for (int64_t j = 0; j < be; j += 32) {
            q81_expand(col + (k + j) / 32, xa);
            for (int l = 0; l < 32; ++l) s += (Acc) sc[j + l] * (Acc) xa[l];
        }
    }
    return s;
}

// ---- the element ops the fused entries share with their unfused compositions, so the two cannot drift.

GLM_LINEAR_DEVICE float silu_f(float x) { return (float) ((double) x / (1.0 + std::exp(-(double) x))); }

GLM_LINEAR_DEVICE float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-(double) x)); }

// ref.py's rms_norm in ggml-cpu's order: the mean is the double sum of f32 squares over n rounded to
// f32, the scale is 1 / sqrt(mean + eps), and an element is (x * scale) * w.  The weight is applied
// last, which is what makes the weightless post-norm (`rms_norm(y, null, eps) * w`) the same expression
// as the weighted pre-norm.
GLM_LINEAR_DEVICE float rms_mean(double ss, int64_t n) { return (float) (ss / (double) n); }

GLM_LINEAR_DEVICE float rms_scale(float mean, float eps) { return 1.0f / sqrtf(mean + eps); }

GLM_LINEAR_DEVICE float rms_elem(float x, float scale, float w) { return (x * scale) * w; }

// The epilogue's accumulator hooks: the tanh at the accumulator's precision.  double takes
// std::tanh in double - today's arithmetic, bit for bit; float takes std::tanhf, the MSL-shaped
// path a Metal build runs.  A Kahan build replaces the pair with its own compensation.
GLM_LINEAR_DEVICE double gl_tanh(double v) { return std::tanh(v); }
GLM_LINEAR_DEVICE float gl_tanh(float v) { return std::tanhf(v); }

// ---- the head's epilogue (GL0.5), ref.py's head chain in its op order: the raw head output scaled
// by logit_scale (f32), then - when the cap is on - the cap's reciprocal applied in f32, the tanh in
// the accumulator (GL_ACC, via gl_tanh) rounded once to f32, and the cap multiplied back in f32.
// inv_cap is head_inv_cap's (1 / softcap in f32 when on, 0 when off); softcap <= 0 leaves the
// scaled value (the 27B's head).
template <class Acc = GL_ACC>
GLM_LINEAR_DEVICE float head_epilogue(float raw, float logit_scale, float softcap, float inv_cap) {
    const float scaled = raw * logit_scale;
    if (softcap > 0.0f) {
        const float t = (float) gl_tanh((Acc) (scaled * inv_cap));
        return t * softcap;
    }
    return scaled;
}

}  // namespace detail
}  // namespace maya::kernels