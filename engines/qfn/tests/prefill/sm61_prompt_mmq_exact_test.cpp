// The arithmetic of sm61_prompt_mmq (saguaro_qfn/prefill/sm61_prompt_mmq.hpp, the code the kernels run) against integers,
// for every sum there is, and its order of additions against a scalar mul_mat_q.  No GPU.
#include "mul_mat_q_scalar.hpp"

#include <cstdio>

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

// ---- the order of the additions.  SWAPPED: the halves of each 64 values the other way round, which must show
template <bool SWAPPED> static float ours(const uint8_t* row, int64_t cols, const Token& y) {
    float sum = 0;
    for (int64_t step = 0; step < cols; step += kBlockValues) {
        const int64_t v = SWAPPED ? step ^ 32 : step;
        const uint8_t* b = row + v / kBlockValues * kBlockBytes;
        sum = q8_0_add(sum, half_at(b), y.d(v), kBias + dot(b, y, v));
    }
    return sum;
}
static void order() {
    constexpr int64_t rows = 64, cols = 2048, tokens = 64;
    std::mt19937 rng(61);
    std::uniform_real_distribution<float> scale(0.001f, 0.05f);
    for (const bool extreme : {false, true}) {
        const std::vector<uint8_t> w = random_weights(rows, cols, extreme, rng);
        std::vector<uint8_t> xq((size_t) (tokens * cols / 128 * 144));
        for (auto& b : xq) b = (uint8_t) rng();
        for (size_t b = 0; b < xq.size(); b += 144)
            for (size_t i = 0; i < 16; i += 4) {
                const float d = scale(rng);
                std::memcpy(&xq[b + i], &d, 4);
            }
        long long wrong = 0, noticed = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t t = 0; t < tokens; ++t) {
                const uint8_t* row = &w[(size_t) (r * (cols / kBlockValues) * kBlockBytes)];
                const Token y{&xq[(size_t) t * 144], tokens};
                const float want = mul_mat_q_scalar(row, cols, y);
                wrong += !same(ours<false>(row, cols, y), want);
                noticed += !same(ours<true>(row, cols, y), want);
            }
        result(extreme ? "Q8_0: mul_mat_q's order, extreme codes and scales" : "Q8_0: mul_mat_q's order", rows * tokens,
               wrong);
        char what[96];
        std::snprintf(what, sizeof what, "Q8_0: the control, another order, is noticed (%lld times)", noticed);
        result(what, rows * tokens, noticed == 0);
    }
}

int main() {
    q8_0_exact();
    order();
    return failed ? 1 : 0;
}
