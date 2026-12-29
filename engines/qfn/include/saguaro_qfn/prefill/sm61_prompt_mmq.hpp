// include/saguaro_qfn/prefill/sm61_prompt_mmq.hpp - the setting sm61_prompt_mmq: the prompt path's Q8_0, Q6_K, Q5_K and
// Q4_K products on a Tesla P40, bit for bit llama.cpp's mul_mat_q in less time.  Context::run (moe_mmq.hpp) asks
// takes_card and pick; where either refuses, mul_mat_q runs as before.  The arithmetic is here, host and device, so
// that a test without a card can check the code the kernels run.
#pragma once

#include "saguaro_qfn/prefill/moe_mmq.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef STRATA_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_HD __host__ __device__
#else
#define STRATA_HD
#endif
#endif

namespace strata::prefill::mmq::sm61 {

constexpr int kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14;   // ggml_type ids

/// Q8_0 has two kernels, 96 and 64 tokens wide; pick takes the one that fills the card better.
enum class Kernel { None, Q8_0_96, Q8_0_64, Q6_K, Q5_K, Q4_K, Count };

/// The card these were measured on: compute capability 6.1 with 30 SMs.  cc is ggml's number for it, 100 * major +
/// 10 * minor (ggml_cuda_info().devices[i].cc), so 610.  Asked of the card a call runs on.
constexpr bool takes_card(int cc, int sms) { return cc == 610 && sms == 30; }

/// The kernel for this product, or None: mul_mat_q's.  No model is named, only type and shape.
constexpr Kernel pick(const Product& p) {
    const auto tiles = [](int64_t rows, int width) { return (rows + width - 1) / width; };
    if (p.n <= 0 || p.n > kGatherGroupMax || p.max_rows <= 0 || p.w_rows <= 0 || p.w_rows % 128 != 0 ||
        p.w_cols <= 0 || p.w_cols % 256 != 0 || p.y_scale != nullptr)
        return Kernel::None;
    // only where mul_mat_q would take its widest tile, 64 tokens: where 48 need more of them
    const int64_t opt = p.opt_rows > 0 && p.opt_rows < p.max_rows ? p.opt_rows : p.max_rows;
    if (tiles(opt, 64) >= tiles(opt, 48)) return Kernel::None;

    if (p.type == kQ8_0) {
        if (p.tab != nullptr) return Kernel::None;
        // The card runs 2 blocks on each of its 30 SMs, so a product takes whole rounds of 60, and a round of 64-token
        // blocks takes 0.69 of the time of a 96-token one (measured on the P40)
        const auto rounds = [&](int width) { return tiles(p.w_rows / 128 * tiles(p.max_rows, width) * p.n, 60); };
        return p.n > 1 || (double) rounds(96) <= 0.69 * (double) rounds(64) ? Kernel::Q8_0_96 : Kernel::Q8_0_64;
    }
    if (p.total_rows * p.ld_dst >= INT32_MAX) return Kernel::None;   // the K kernels index their output with an int
    switch (p.type) {
        case kQ6_K: return Kernel::Q6_K;
        case kQ5_K: return Kernel::Q5_K;
        case kQ4_K: return Kernel::Q4_K;
        default: return Kernel::None;
    }
}

/// How often each kernel was launched, counted by Context::run.
inline std::atomic<int64_t>& launches(Kernel k) {
    static std::atomic<int64_t> n[(int) Kernel::Count];
    return n[(int) k];
}

// ---- the arithmetic
// An int8 dot product that starts at kBias instead of 0 is, read as a float, 12582912 + sum: the conversion to float,
// a quarter-rate instruction on this card, is gone.  Exact while |sum| <= 2^22.
constexpr int kBias = 0x4B400000;
constexpr float kBiasValue = 12582912.0f;

STRATA_HD inline float as_float(int i) {
#if defined(__CUDA_ARCH__)
    return __int_as_float(i);
#else
    float f;
    std::memcpy(&f, &i, sizeof f);
    return f;
#endif
}
// Rounded once, or not fused, whatever the compiler's fast-math flags say
STRATA_HD inline float fused(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
STRATA_HD inline float plus(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
STRATA_HD inline float times(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

/// Q8_0: sum + dx * dy * (biased - kBias), one 32-value block.
STRATA_HD inline float q8_0_add(float sum, float dx, float dy, int biased) {
    return fused(times(dx, dy), plus(as_float(biased), -kBiasValue), sum);
}

/// What the terms below need of a scale besides itself: a kernel computes it once a row, not once a token.
STRATA_HD inline float scale_offset(float scale) { return times(scale, -kBiasValue); }
/// Q6_K, 32 values: s0 * sum0 + s1 * sum1 as a float, exactly; off0 = scale_offset(s0).
STRATA_HD inline float q6_k_term(float s0, float off0, int biased0, float s1, int biased1) {
    return fused(s1, plus(as_float(biased1), -kBiasValue), fused(s0, as_float(biased0), off0));
}
/// Q5_K and Q4_K, 32 values: s * sum as a float, exactly; off = scale_offset(s).
STRATA_HD inline float q45_k_term(float s, float off, int biased) { return fused(s, as_float(biased), off); }

/// 64 values of a row added to its sum, in mul_mat_q's order.  t0, t1: the terms of the first and second 32 values;
/// dy: the activations' scales.  Q5_K and Q4_K also have the mins m times the activations' sums ys.
STRATA_HD inline float q6_k_add(float sum, float dx, const float dy[2], float t0, float t1) {
    return fused(dx, fused(dy[1], t1, fused(dy[0], t0, 0.0f)), sum);
}
STRATA_HD inline float q45_k_add(float sum, float dx, float dmin, const float dy[2], float t0, float t1,
                                 const float ys[2], const float m[2]) {
    const float mins = fused(ys[1], m[1], fused(ys[0], m[0], 0.0f));
    return plus(fused(dx, fused(dy[1], t1, fused(dy[0], t0, 0.0f)), -times(dmin, mins)), sum);
}

/// Launches the Q8_0 kernel k on a product for which pick returned it (sm61_prompt_mmq_q8_0.cu).
void launch_q8_0(const Product&, Kernel k, void* stream);

}  // namespace strata::prefill::mmq::sm61
