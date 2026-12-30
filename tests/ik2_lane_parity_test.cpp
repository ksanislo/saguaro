// tests/ik2_lane_parity_test.cpp - ik2-lane-145 step 4 (M1's parity, the manager's 12-30 decision): the lane's
// F32 rows (src/ik2/ik2_cpu.cpp - ref/inkling2.py's arithmetic, the activation not rounded to FP16 as the
// device's is) against the card's rows (ik2_exact.h's sums - the reference every form matches, the
// off_gate_up_x / off_down_x kernels' own arithmetic on the host) on the SAME expert, the difference stated
// as numbers.  No arithmetic on either side is changed here: the card's side is ik2_exact.h's row_dot and
// swiglu taken as they are, the lane's side ik2_cpu.cpp's post_expert taken as it is, and the test states
// what the two differ by - the FP16 rounding of h the card's swiglu applies and the lane's does not, over
// the two sides' different summation orders and transcendental forms.  No GPU.
#include "../src/ik2/ik2_cpu.hpp"
#include "../src/ik2/ik2_exact.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#ifdef IK2_LANE_PARITY_HAVE_CPU_LANE
#define PARITY_HAVE_CPU_LANE 1
#else
#define PARITY_HAVE_CPU_LANE 0
#endif

namespace {

int g_fail = 0, g_checks = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fail, std::printf("FAIL: %s\n", what);
}

double code(int c) {   // (the NVFP4 code's value, ik2_cpu_test's: 0 1 2 3 4 6 8 12, bit 3 the sign)
    static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}
double ue4m3(int x) {   // (the scale byte as the format's definition reads it)
    if (x == 0 || x == 0x7F) return 0.0;
    const int e = (x >> 3) & 0xF, m = x & 7;
    return e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
}

// An NVFP4 matrix's rows as a file holds them: 36-byte blocks of 64 values (four UE4M3 scales, then 8 bytes
// a 16-value sub-block), the scales finite and mid-range as ik2_cpu_test's are.
std::vector<uint8_t> nvfp4_matrix(int rows, int K, std::mt19937& rng) {
    std::vector<uint8_t> w((size_t) rows * K / 64 * 36);
    for (auto& b : w) b = (uint8_t) rng();
    for (size_t i = 0; i < w.size(); i += 36)
        for (int s = 0; s < 4; ++s) w[i + s] = (uint8_t) (0x20 + rng() % 0x30);
    return w;
}

// The matrix decoded to doubles (the format's definition: a code times its sub-block's scale).
std::vector<double> decode(const std::vector<uint8_t>& w, int rows, int K) {
    std::vector<double> d((size_t) rows * K);
    const int nb = K / 64;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* b = w.data() + (size_t) r * nb * 36;
        for (int i = 0; i < nb; ++i, b += 36)
            for (int sb = 0; sb < 4; ++sb)
                for (int j = 0; j < 8; ++j) {
                    const uint8_t by = b[4 + sb * 8 + j];
                    const size_t o = (size_t) r * K + i * 64 + sb * 16 + j;
                    d[o] = ue4m3(b[sb]) * code(by & 0xF);
                    d[o + 8] = ue4m3(b[sb]) * code(by >> 4);
                }
    }
    return d;
}

}  // namespace

int main() {
    using namespace ik2;
    std::mt19937 rng(20261230);   // (ik2-lane-145's own seed: the numbers below are this expert's)
    const int C = 2304, F = 1152;   // (Inkling 2 Mini's, as ik2_cpu_test's)
    const float gcap = 4.0f, ucap = 25.0f, sg = 0.9f, su = 1.1f;

    const std::vector<uint8_t> gate = nvfp4_matrix(F, C, rng), up = nvfp4_matrix(F, C, rng),
                          down = nvfp4_matrix(C, F, rng);
    std::vector<float> x(C), g(F), u(F), h_card(F), h32(F), y_card(C), y32(C);
    std::uniform_real_distribution<float> ux(-2.0f, 2.0f);
    for (auto& v : x) v = ux(rng);

    // ---- the card's rows: ik2_exact.h's sums as the off_gate_up_x / off_down_x kernels run them
    const size_t rb_gu = x::row_bytes(x::kNVFP4, C), rb_dn = x::row_bytes(x::kNVFP4, F);
    for (int r = 0; r < F; ++r) {
        g[r] = x::row_dot(x::kNVFP4, gate.data() + (size_t) r * rb_gu, C, x.data());
        u[r] = x::row_dot(x::kNVFP4, up.data() + (size_t) r * rb_gu, C, x.data());
        const float gs = x::mul(g[r], sg), us = x::mul(u[r], su);
        h_card[r] = x::swiglu(gs, us, gcap, ucap);   // (rounded to FP16 as the GPU stores it)
        // the same steps without the FP16 rounding - the lane's h, in the card's own arithmetic
        const float a = x::mul(gcap, x::tanh(x::div(gs, gcap)));
        const float b = x::mul(x::mul(a, x::sigmoid(gs)), ucap);
        h32[r] = x::mul(b, x::tanh(x::div(us, ucap)));
    }
    for (int c = 0; c < C; ++c) {
        y_card[c] = x::row_dot(x::kNVFP4, down.data() + (size_t) c * rb_dn, F, h_card.data());
        y32[c] = x::row_dot(x::kNVFP4, down.data() + (size_t) c * rb_dn, F, h32.data());
    }

    std::printf("ik2_lane_parity_test: C %d, F %d, NVFP4, gcap %.1f ucap %.1f sg %.2f su %.2f\n", C, F, gcap, ucap,
                sg, su);

#if PARITY_HAVE_CPU_LANE
    // ---- the lane's rows: ik2_cpu.cpp's whole expert through its pool (one worker: the chunks in order)
    std::vector<float> y_lane(C, 0.0f);
    {
        ik2::cpu::Pool pool(1);
        ik2::cpu::ExpertJob job;
        job.gate = gate.data(), job.up = up.data(), job.down = down.data(), job.x = x.data();
        job.sg = sg, job.su = su, job.y = y_lane.data();
        ik2::cpu::post_expert(pool, &job, C, F, gcap, ucap);
        pool.wait();
    }
    std::printf("the lane's rows are %s (SAGUARO_IK2_LANE_ROWS would pick another form)\n", ik2::cpu::isa());

    // ---- the difference as numbers, split into the two shares it comes from.  The down matrix decoded to
    //      doubles bounds both: the rounding's share (h's FP16 error, 2^-11 of it and 2^-25 absolute at the
    //      subnormals, over each row's |w|, plus the two sums' own FP32 accumulation slack) and the orders'
    //      share (the lane's summation order and std::tanh / std::exp against ik2_exact's - FP32 orders over
    //      1152 terms land far under 1e-3 of the scale; a format or scale bug would be orders of it).
    const std::vector<double> wd = decode(down, C, F);
    double worst_round = 0, worst_round_bound = 0, worst_order = 0, worst_order_rel = 0;
    double worst_total = 0, worst_total_rel = 0, mean_total_rel = 0;
    for (int c = 0; c < C; ++c) {
        const double* w = wd.data() + (size_t) c * F;
        double s1 = 0, s2 = 0;
        for (int f = 0; f < F; ++f) {
            const double hw = std::fabs(w[f]) * std::fabs(h32[f]);
            s1 += std::fabs(w[f]) * (std::ldexp(std::fabs((double) h32[f]), -11) + std::ldexp(1.0, -25));
            s2 += hw;
        }
        const double bound_round = s1 + 4.0 * F * std::ldexp(1.0, -24) * s2;
        const double d = std::fabs(y_card[c] - y32[c]);
        worst_round = std::max(worst_round, d);
        worst_round_bound = std::max(worst_round_bound, d / bound_round);
        expect(d <= bound_round, "the card's rows are within the FP16 rounding's own bound");
        const double dl = std::fabs(y_lane[c] - y32[c]);
        worst_order = std::max(worst_order, dl);
        const double rel = dl / (s2 + 1e-30);
        worst_order_rel = std::max(worst_order_rel, rel);
        expect(rel <= 1e-3, "the lane's rows are within 1e-3 of the card's sums without the rounding");
        const double t = std::fabs(y_lane[c] - y_card[c]);
        worst_total = std::max(worst_total, t);
        const double trell = t / (s2 + 1e-30);
        worst_total_rel = std::max(worst_total_rel, trell);
        mean_total_rel += trell;
        expect(t <= bound_round + 1e-3 * s2, "the two sides' rows differ by the two shares, no more");
    }
    mean_total_rel /= C;
    std::printf("the card's rows against the same sums without h's FP16 rounding: %.3e at most (%.3f of the "
                "rounding's own bound)\n",
                worst_round, worst_round_bound);
    std::printf("the lane's F32 rows against the card's rows without the rounding: %.3e at most (%.3e of the "
                "down sums' scale)\n",
                worst_order, worst_order_rel);
    std::printf("the lane's F32 rows against the card's rows, the same expert: %.3e at most, %.3e worst and "
                "%.3e mean of the down sums' scale - M1's parity number\n",
                worst_total, worst_total_rel, mean_total_rel);

    // (3) the whole difference against the rows' own scale: stated, and the parity the join relies on - the
    //     two sides' rows of one expert differ by rounding and orders alone, never by a form's mistake.
    double maxy = 0;
    for (int c = 0; c < C; ++c) maxy = std::max(maxy, (double) std::fabs(y_card[c]));
    std::printf("the card's rows' scale: %.3e at most; the two sides differ by %.3e of it\n", maxy,
                worst_total / (maxy + 1e-30));
    expect(worst_total <= 0.05 * (maxy + 1e-30) + 1e-3, "the two sides' rows differ by rounding, not by form");
#else
    std::printf("ik2_lane_parity_test: no x86 CPU lane in this build - the card's rows alone\n");
    double maxy = 0;
    for (int c = 0; c < C; ++c) maxy = std::max(maxy, (double) std::fabs(y_card[c]));
    expect(maxy > 0, "the card's rows are not all zero");
#endif

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "ok  ", g_checks, g_fail);
    return g_fail ? 1 : 0;
}