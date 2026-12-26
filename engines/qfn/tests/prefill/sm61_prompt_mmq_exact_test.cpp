// The arithmetic of sm61_prompt_mmq (saguaro_qfn/prefill/sm61_prompt_mmq.hpp, the code the kernels run) against integers,
// for every scale and every sum there is, and its order of additions against a scalar mul_mat_q.  No GPU.
#include "mul_mat_q_scalar.hpp"

#include <cstdio>
#include <iterator>

using namespace sm61_test;
using namespace strata::prefill::mmq::sm61;

static int failed = 0;
static void result(const char* what, long long cases, long long wrong) {
    std::printf("%-4s %-58s %11lld cases, %lld wrong\n", wrong ? "FAIL" : "ok", what, cases, wrong);
    failed += wrong != 0;
}
static bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

// ---- every sum an int8 dot product can have: codes up to 128 times activations up to 128
static void q8_0_exact() {
    constexpr int top = 32 * 128 * 128;
    long long wrong = 0;
    for (int sum = -top; sum <= top; ++sum) wrong += q8_0_add(0, 1, 1, kBias + sum) != (float) sum;
    result("Q8_0: every sum", 2LL * top + 1, wrong);
}
// Two scales and two sums are too many together, and need not be: the first product is an exact integer of at most
// 2^23, and the second step rounds once, an integer of at most 2^24, which a float holds.  So: every (scale, sum) as
// the first product, and every one as the second on top of a few first products.  The largest and the smallest of those
// are multiples of 65536, so there are also first products with their lowest bits set: near the top at either sign, in
// the middle, and 1.
static void q6_k_exact() {
    constexpr int top = 16 * 32 * 128;
    constexpr int firsts[][2] = {{-128, -top}, {0, -top}, {127, -top},   // scale, sum
                                 {127, top - 1}, {-127, top - 1}, {85, 43691}, {1, 1}};
    long long wrong = 0, cases = 0;
    for (int s = -128; s < 128; ++s)
        for (int sum = -top; sum <= top; ++sum) {
            wrong += q6_k_term((float) s, scale_offset((float) s), kBias + sum, 0, kBias) != (float) (s * sum);
            for (const auto& [s0, sum0] : firsts)
                wrong += q6_k_term((float) s0, scale_offset((float) s0), kBias + sum0, (float) s, kBias + sum)
                         != (float) (s0 * sum0 + s * sum);
            cases += 1 + (long long) std::size(firsts);
        }
    result("Q6_K: every scale with every sum, first and second", cases, wrong);
}
static void q45_k_exact() {
    constexpr int top = 32 * 31 * 128;   // Q4_K's codes stop at 15
    long long wrong = 0;
    for (int s = 0; s < 64; ++s)
        for (int sum = -top; sum <= top; ++sum)
            wrong += q45_k_term((float) s, scale_offset((float) s), kBias + sum) != (float) (s * sum);
    result("Q5_K, Q4_K: every scale with every sum", 64LL * (2 * top + 1), wrong);
}

// ---- the order of the additions.  SWAPPED: the halves of each 64 values the other way round, which must show
template <bool SWAPPED> static float ours(int type, const uint8_t* row, int64_t cols, const Token& y) {
    float sum = 0;
    for (int64_t step = 0; step < cols; step += block_values(type)) {
        const int64_t v = SWAPPED && type == kQ8_0 ? step ^ 32 : step;
        const Block b = unpack(type, row + v / block_values(type) * block_bytes(type));
        if (type == kQ8_0) { sum = q8_0_add(sum, b.d, y.d(type, v), kBias + dot(b, y, v, 0, 32)); continue; }
        for (int k = 0; k < 256; k += 64) {
            float term[2], dy[2], ys[2] = {}, m[2] = {};
            for (int i = 0; i < 2; ++i) {
                const int at = k + 32 * (SWAPPED ? 1 - i : i);
                dy[i] = y.d(type, v + at);
                if (type == kQ6_K) {
                    const float s0 = (float) b.scale[at / 16], s1 = (float) b.scale[at / 16 + 1];
                    term[i] = q6_k_term(s0, scale_offset(s0), kBias + dot(b, y, v, at, 16),
                                        s1, kBias + dot(b, y, v, at + 16, 16));
                } else {
                    const float s = (float) b.scale[at / 32];
                    term[i] = q45_k_term(s, scale_offset(s), kBias + dot(b, y, v, at, 32));
                    ys[i] = y.sum(v + at);
                    m[i] = (float) b.min[at / 32];
                }
            }
            sum = type == kQ6_K ? q6_k_add(sum, b.d, dy, term[0], term[1])
                                : q45_k_add(sum, b.d, b.dmin, dy, term[0], term[1], ys, m);
        }
    }
    return sum;
}
static void order(int type, const char* name) {
    constexpr int64_t rows = 64, cols = 2048, tokens = 64;
    std::mt19937 rng(61);
    std::uniform_real_distribution<float> scale(0.001f, 0.05f);
    for (const bool extreme : {false, true}) {
        const std::vector<uint8_t> w = random_weights(type, rows, cols, extreme, rng);
        std::vector<uint8_t> xq((size_t) (tokens * cols / 128 * 144));
        for (auto& b : xq) b = (uint8_t) rng();
        for (size_t b = 0; b < xq.size(); b += 144)
            for (size_t i = 0; i < 16; i += 4) {
                const float d = scale(rng);
                const uint16_t ds[2] = {strata::kernels::f16_from_f32(d),   // and the 32 activations' sum
                                        strata::kernels::f16_from_f32(d * (float) ((int) (rng() % 2001) - 1000))};
                if (type == kQ8_0 || type == kQ6_K) std::memcpy(&xq[b + i], &d, 4);
                else std::memcpy(&xq[b + i], ds, 4);
            }
        long long wrong = 0, noticed = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t t = 0; t < tokens; ++t) {
                const uint8_t* row = &w[(size_t) (r * (cols / block_values(type)) * block_bytes(type))];
                const Token y{&xq[(size_t) t * 144], tokens};
                const float want = mul_mat_q_scalar(type, row, cols, y);
                wrong += !same(ours<false>(type, row, cols, y), want);
                noticed += !same(ours<true>(type, row, cols, y), want);
            }
        char what[96];
        std::snprintf(what, sizeof what, "%s: mul_mat_q's order%s", name, extreme ? ", extreme codes and scales" : "");
        result(what, rows * tokens, wrong);
        std::snprintf(what, sizeof what, "%s: the control, another order, is noticed (%lld times)", name, noticed);
        result(what, rows * tokens, noticed == 0);
    }
}

int main() {
    q8_0_exact();
    q6_k_exact();
    q45_k_exact();
    order(kQ8_0, "Q8_0");
    order(kQ6_K, "Q6_K");
    order(kQ5_K, "Q5_K");
    order(kQ4_K, "Q4_K");
    return failed ? 1 : 0;
}
