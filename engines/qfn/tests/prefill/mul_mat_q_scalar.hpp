// tests/prefill/mul_mat_q_scalar.hpp - one output of llama.cpp's mul_mat_q (3cf03257) in plain C++, for the formats of
// sm61_prompt_mmq: vec_dot_{q8_0,q4_K,q5_K,q6_K}_q8_1_impl(_mmq) of vecdotq.cuh, whose multiply-adds nvcc fuses under
// -use_fast_math.  sm61_prompt_mmq_test holds this to the real mul_mat_q on the card.  Build with -ffp-contract=off.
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

constexpr int64_t block_values(int type) { return type == sm61::kQ8_0 ? 32 : 256; }
constexpr int64_t block_bytes(int type) {
    return type == sm61::kQ8_0 ? 34 : type == sm61::kQ4_K ? 144 : type == sm61::kQ5_K ? 176 : 210;
}
inline float half_at(const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return strata::kernels::f32_from_f16(h); }
inline float float_at(const uint8_t* p) { float f; std::memcpy(&f, p, 4); return f; }

/// One weight block unpacked: codes in value order; scales (and mins) of its groups of 16 (Q6_K) or 32 values.
struct Block { float d = 0, dmin = 0; int code[256] = {}, scale[16] = {}, min[8] = {}; };
inline Block unpack(int type, const uint8_t* b) {
    Block o;
    if (type == sm61::kQ8_0) {
        o.d = half_at(b);
        for (int i = 0; i < 32; ++i) o.code[i] = (int8_t) b[2 + i];
    } else if (type == sm61::kQ6_K) {   // ql[128], qh[64], scales[16], d
        o.d = half_at(b + 208);
        for (int i = 0; i < 16; ++i) o.scale[i] = (int8_t) b[192 + i];
        for (int i = 0; i < 256; ++i) {
            const int half = i / 128, quarter = i % 128 / 32, k = i % 32;
            const int low = b[64 * half + 32 * (quarter % 2) + k] >> (quarter < 2 ? 0 : 4) & 15;
            const int high = b[128 + 32 * half + k] >> (2 * quarter) & 3;
            o.code[i] = (low | high << 4) - 32;
        }
    } else {   // d, dmin, scales[12], (Q5_K: qh[32]), qs[128]
        o.d = half_at(b); o.dmin = half_at(b + 2);
        const uint8_t *s = b + 4, *qh = b + 16, *qs = b + (type == sm61::kQ5_K ? 48 : 16);
        for (int j = 0; j < 4; ++j) {
            o.scale[j] = s[j] & 63;
            o.scale[4 + j] = (s[8 + j] & 15) | s[j] >> 6 << 4;
            o.min[j] = s[4 + j] & 63;
            o.min[4 + j] = s[8 + j] >> 4 | s[4 + j] >> 6 << 4;
        }
        for (int i = 0; i < 256; ++i) {
            const int group = i / 32, k = i % 32;
            o.code[i] = qs[32 * (group / 2) + k] >> (4 * (group % 2)) & 15;
            if (type == sm61::kQ5_K) o.code[i] |= (qh[k] >> group & 1) << 4;
        }
    }
    return o;
}

/// The activations of one token: 128 codes behind 16 bytes of scales, the next 128 `tokens` blocks further.
struct Token {
    const uint8_t* first; int64_t tokens;
    const uint8_t* at(int64_t v) const { return first + v / 128 * tokens * 144; }
    int code(int64_t v) const { return (int8_t) at(v)[16 + v % 128]; }
    float d(int type, int64_t v) const {
        const uint8_t* s = at(v) + v % 128 / 32 * 4;
        return type == sm61::kQ8_0 || type == sm61::kQ6_K ? float_at(s) : half_at(s);
    }
    float sum(int64_t v) const { return half_at(at(v) + v % 128 / 32 * 4 + 2); }   // Q5_K, Q4_K
};
inline int dot(const Block& b, const Token& y, int64_t block0, int from, int n) {
    int s = 0;
    for (int i = from; i < from + n; ++i) s += b.code[i] * y.code(block0 + i);
    return s;
}

inline float mul_mat_q_scalar(int type, const uint8_t* row, int64_t cols, const Token& y) {
    float sum = 0;
    for (int64_t v = 0; v < cols; v += block_values(type)) {
        const Block b = unpack(type, row + v / block_values(type) * block_bytes(type));
        if (type == sm61::kQ8_0) {
            sum = ::fmaf(b.d * y.d(type, v), (float) dot(b, y, v, 0, 32), sum);
            continue;
        }
        for (int k = 0; k < 256; k += 64) {
            float sumf_d = 0, sumf_m = 0;
            for (int i = 0; i < 2; ++i) {
                const int at = k + 32 * i;
                const int scaled = type != sm61::kQ6_K ? b.scale[at / 32] * dot(b, y, v, at, 32)
                                                       : b.scale[at / 16] * dot(b, y, v, at, 16)
                                                             + b.scale[at / 16 + 1] * dot(b, y, v, at + 16, 16);
                sumf_d = ::fmaf(y.d(type, v + at), (float) scaled, sumf_d);
                if (type != sm61::kQ6_K) sumf_m = ::fmaf(y.sum(v + at), (float) b.min[at / 32], sumf_m);
            }
            sum = type == sm61::kQ6_K ? ::fmaf(b.d, sumf_d, sum)
                                      : ::fmaf(b.d, sumf_d, -(b.dmin * sumf_m)) + sum;
        }
    }
    return sum;
}

/// Weights of random codes and scales.  extreme: every byte of the codes and group scales 00, 7F, 80 or FF, the
/// block scales from the smallest fp16 to the largest, zero and negative ones among them.
inline std::vector<uint8_t> random_weights(int type, int64_t rows, int64_t cols, bool extreme, std::mt19937& rng) {
    static const uint8_t byte[] = {0x00, 0x7F, 0x80, 0xFF};
    static const uint16_t half[] = {0x0000, 0x0001, 0x03FF, 0x3C00, 0x7BFF, 0x8001, 0xFBFF};
    std::uniform_real_distribution<float> sane(1e-4f, 6e-4f);
    const auto scale = [&]() -> uint16_t {
        return extreme ? half[rng() % 7] : strata::kernels::f16_from_f32(sane(rng));
    };
    std::vector<uint8_t> w((size_t) (rows * (cols / block_values(type)) * block_bytes(type)));
    for (auto& b : w) b = extreme ? byte[rng() % 4] : (uint8_t) rng();
    for (size_t at = 0; at < w.size(); at += (size_t) block_bytes(type)) {
        const uint16_t d = scale(), dmin = scale();
        std::memcpy(&w[at + (type == sm61::kQ6_K ? 208 : 0)], &d, 2);
        if (type == sm61::kQ5_K || type == sm61::kQ4_K) std::memcpy(&w[at + 2], &dmin, 2);
    }
    return w;
}

}  // namespace sm61_test
