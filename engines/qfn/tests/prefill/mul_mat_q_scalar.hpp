// tests/prefill/mul_mat_q_scalar.hpp - one Q8_0 output of llama.cpp's mul_mat_q (3cf03257) in plain C++:
// vec_dot_q8_0_q8_1_impl(_mmq) of vecdotq.cuh, whose multiply-adds nvcc fuses under -use_fast_math.
// sm61_prompt_mmq_test holds this to the real mul_mat_q on the card.  Build with -ffp-contract=off.
#pragma once

#include "saguaro_qfn/kernels/f16_bits.hpp"
#include "saguaro_qfn/prefill/sm61_prompt_mmq.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace sm61_test {
namespace sm61 = strata::prefill::mmq::sm61;

constexpr int64_t kBlockValues = 32, kBlockBytes = 34;   // a 16-bit scale, then 32 codes
inline float half_at(const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return strata::kernels::f32_from_f16(h); }
inline float float_at(const uint8_t* p) { float f; std::memcpy(&f, p, 4); return f; }

/// The activations of one token: 128 codes behind 16 bytes of scales, the next 128 `tokens` blocks further.
struct Token {
    const uint8_t* first; int64_t tokens;
    const uint8_t* at(int64_t v) const { return first + v / 128 * tokens * 144; }
    int code(int64_t v) const { return (int8_t) at(v)[16 + v % 128]; }
    float d(int64_t v) const { return float_at(at(v) + v % 128 / 32 * 4); }
};
/// The integer sum of the weight block b with the 32 activations from v on.
inline int dot(const uint8_t* b, const Token& y, int64_t v) {
    int s = 0;
    for (int i = 0; i < 32; ++i) s += (int8_t) b[2 + i] * y.code(v + i);
    return s;
}

inline float mul_mat_q_scalar(const uint8_t* row, int64_t cols, const Token& y) {
    float sum = 0;
    for (int64_t v = 0; v < cols; v += kBlockValues) {
        const uint8_t* b = row + v / kBlockValues * kBlockBytes;
        sum = ::fmaf(half_at(b) * y.d(v), (float) dot(b, y, v), sum);
    }
    return sum;
}

/// Weights of random codes and scales.  extreme: every byte of the codes 00, 7F, 80 or FF, the scales from the smallest
/// fp16 to the largest, zero and negative ones among them.
inline std::vector<uint8_t> random_weights(int64_t rows, int64_t cols, bool extreme, std::mt19937& rng) {
    static const uint8_t byte[] = {0x00, 0x7F, 0x80, 0xFF};
    static const uint16_t half[] = {0x0000, 0x0001, 0x03FF, 0x3C00, 0x7BFF, 0x8001, 0xFBFF};
    std::uniform_real_distribution<float> sane(1e-4f, 6e-4f);
    std::vector<uint8_t> w((size_t) (rows * (cols / kBlockValues) * kBlockBytes));
    for (auto& b : w) b = extreme ? byte[rng() % 4] : (uint8_t) rng();
    for (size_t at = 0; at < w.size(); at += (size_t) kBlockBytes) {
        const uint16_t d = extreme ? half[rng() % 7] : strata::kernels::f16_from_f32(sane(rng));
        std::memcpy(&w[at], &d, 2);
    }
    return w;
}

}  // namespace sm61_test
