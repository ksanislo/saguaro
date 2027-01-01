// The device half of PLAN-gl-fast-routes.md's parity: the routed kernels' output against the old
// kernels' arithmetic, per type, at rows 1, 4, 5, 16 and 64, for the three things the plan routes -
// gemv_q (the trunk's decode / read / verify GEMV), the drafter's gemv (its quantised matrices, whose
// activation the route quantises) and the head (head_q's dot, whose epilogue is now its own kernel).
//
// LABELLED glimmer-device: it is built on a CUDA / HIP build and run on a card (the manager's card
// batch); it is never part of the CPU ctest's glimmer label, and this coder run builds it without
// running it.  It returns 77 where there is no card, so a GPU build's ctest skips it.
//
// WHAT IS COMPARED, AND WHY IT IS NOT A BIT CHECK.  The two arms are:
//
//   old    - the arithmetic the OLD kernels run, computed here on the host with the very functions
//            those kernels call: maya::kernels::detail::dot_q81_act (gemv_q_kernel's and
//            head_q_kernel's dot), detail::dot_f32_act (gemv_kernel's dot - the drafter's old arm,
//            whose activation is the f32 one) and detail::head_epilogue (both heads' epilogue).  A
//            device kernel runs the same expression in the same order, so this is the old output up
//            to the device compiler's FMA contraction - the family's documented last-bit slack, not a
//            difference of value.
//   routed - what the route lands on: maya::kernels::native_mmvq over the same weights and the same
//            q8_1 blocks, in the row groups the backend walks (glm_mmvq.hpp's kRouteMaxGroupRows, the
//            family's own column ceiling), plus native_mmvq_il where this card's rows-a-warp table has
//            a cell (native_q8_1_interleave's copy written first).  Those are exactly the calls
//            src/kernels/cuda/glimmer_linear.cu's gemv_q makes, so this is the routed output.
//
// The routed arm is native_mmvq's, and native_mmvq against the CPU core's double-precision dot is NOT
// bitwise - that is the family's documented q8_1 bar (the dp4a / fp16-scale kernels trade bit-exactness
// with the CPU for bandwidth; glm_mmvq_device_test's note says the same for the IL kernels).  So the
// bars this test holds, stated:
//
//   * gemv_q and the head, both arms over the SAME q8_1 blocks: the difference is the dot's own
//     arithmetic, held to rel 1e-2 (rel = max |got - want| / max |want|, the goldens' rule -
//     models/glimmer/ref/fixture.hpp's Diff).  The fp16 block scale is shared by both arms, so the
//     activation's rounding cancels and what is left is the combine's order and precision;
//   * the drafter's gemv: its routed arm quantises the activation (the q8_1 form) where its old arm
//     reads the f32 one, so the activation's own rounding is in the difference - held to rel 1e-1,
//     the q8_1 activation format's bar (glimmer_linear_fixture_test's 0.1);
//   * native_mmvq_il against native_mmvq, where the card's table enables both: BITWISE (the family's
//     rule - a table cell is speed only).  glm_mmvq_device_test pins that over the whole table; this
//     test walks the groups the backend walks, so it re-checks it there.
//
// The head's epilogue is the body's head_epilogue on both sides, so the head's bar is the dot's.
// What this test does NOT cover: head.cu's own epilogue KERNEL and glimmer_linear.cu's group walk are
// the entries' wiring - the manager's card A/B (and the fixture tests on a card) run those; this is
// the value parity they rest on.
//
// Weights and activations are random with every fp16-shaped field clamped off Inf/NaN (the
// glm_mmvq_device_test pattern), so every output is finite and the comparison is the strict one it
// looks like.  n_in is 512 - a multiple of every block (256 / 64 / 32) - and n_out 2048 is the table's
// class-1 boundary, where four of the five IL types carry a cell on both cards this lane tables.
#include "saguaro/kernels/glm_mmvq.hpp"

#include "saguaro/kernels/glimmer_linear.hpp"

#include "saguaro/kernels/glimmer_linear_body.inc"

#include "saguaro/kernels/mmvq_tc.hpp"
#include "saguaro/kernels/native_mmvq.hpp"
#include "../kernels/glm_read.hpp"
#include "../kernels/head.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using namespace maya::kernels;
using namespace maya::kernels::detail;

constexpr int kNIn = 512;    // two 256-element blocks (also a multiple of 64 and of 32)
constexpr int kNOut = 2048;  // gemv_q and the drafter's gemv: the table's class-1 boundary
constexpr int kVocab = 1024;  // the head's shard - a small vocab, because the old arm runs on the host
constexpr float kLogitScale = 0.19612f;   // Glimmer 30B's head (head.hpp's note)
constexpr float kSoftcap = 20.0f;
const int kTypes[] = {23, 12, 13, 14, 11, 2, 6, 8, 20, 42};  // every type native_mmvq reads
const int64_t kRows[] = {1, 4, 5, 16, 64};                    // the plan's five row counts
constexpr int64_t kMaxRows = 64;
constexpr double kBarDot = 1e-2;   // gemv_q / the head: the dot's own arithmetic
constexpr double kBarAct = 1e-1;   // the drafter's gemv: the q8_1 activation's rounding too

int block_bytes_of(int t) {
    switch (t) {
        case 2: case 20: return 18;   // Q4_0, IQ4_NL
        case 6: return 22;            // Q5_0
        case 8: return 34;            // Q8_0
        case 42: return 18;           // Q2_0
        case 11: return 110;          // Q3_K
        case 12: return 144;          // Q4_K
        case 13: return 176;          // Q5_K
        case 14: return 210;          // Q6_K
        case 23: return 136;          // IQ4_XS
        default: return 0;
    }
}

// Clamp every fp16-shaped field away from Inf/NaN: a random exponent of all ones makes a scale NaN,
// which would turn a strict comparison into a NaN-sign check.  Only the exponent is touched, so the
// payloads (the quantised values and the q8_1 codes) stay random.
void clamp_fp16(std::vector<uint8_t>& b) {
    for (size_t i = 0; i + 1 < b.size(); i += 2) {
        uint16_t w = (uint16_t) (b[i] | (b[i + 1] << 8));
        if ((w & 0x7C00u) == 0x7C00u) {
            w &= (uint16_t) ~0x7C00u;
            w |= (uint16_t) (0x7BFFu & 0x7C00u);   // the largest finite fp16
        }
        b[i] = (uint8_t) (w & 0xFF);
        b[i + 1] = (uint8_t) (w >> 8);
    }
}

// rel = max |got - want| / max |want| over want's finite entries (models/glimmer/ref/fixture.hpp's
// Diff's rule - the goldens' comparison).
struct Cmp {
    double rel = 0;
};

Cmp compare(const float* got, const float* want, size_t n) {
    Cmp c;
    double max_abs = 0, max_want = 0;
    for (size_t k = 0; k < n; ++k) {
        if (!std::isfinite(want[k]) || !std::isfinite(got[k])) {
            c.rel = INFINITY;
            return c;
        }
        const double e = std::fabs((double) got[k] - (double) want[k]);
        if (e > max_abs) max_abs = e;
        max_want = std::fmax(max_want, std::fabs((double) want[k]));
    }
    c.rel = max_want > 0 ? max_abs / max_want : max_abs;
    return c;
}

void die(const char* what) {
    std::fprintf(stderr, "glm_fast_routes_device_test: %s: %s\n", what,
                 cudaGetErrorString(cudaGetLastError()));
    std::exit(1);
}

/// One routed group's call, the shape glimmer_linear.cu's gemv_q makes: the interleaved copy where the
/// card's table enables the kernel, native_mmvq otherwise.  Writes rc rows at y.
void routed_group(int type, const void* w, const uint8_t* xq, uint8_t* xil, float* y, int n_in,
                  int n_out, int64_t rc, void* stream) {
    if (rc > 1 && native_mmvq_il_supported(type, (int) rc, n_out)) {   // (Pascal's table also has one-row cells)
        native_q8_1_interleave(xq, xil, n_in, (int) rc, stream);
        native_mmvq_il(type, w, xq, xil, y, n_in, n_out, (int) rc, stream);
        return;
    }
    native_mmvq(type, w, xq, y, n_in, n_out, (int) rc, stream);
}

/// dot_q81_act as native_mmvq forms it.  Q4_0 / Q5_0 are codes minus 8 / 16 times the scale: that offset is taken from
/// the activation block's stored sum - the original floats' (llama.cpp's q8_1) - not from its rounded codes.
double dot_routed(int t, const uint8_t* w, int n_in, const uint8_t* xq) {
    double s = dot_q81_act(t, w, n_in, xq);
    if (t != 2 && t != 6) return s;
    const Q81Block* x = (const Q81Block*) xq;
    for (int b = 0; b < n_in / 32; ++b) {
        uint16_t d;
        std::memcpy(&d, w + (size_t) b * block_bytes_of(t), 2);
        int codes = 0;
        for (const int8_t c : x[b].qs) codes += c;
        s += (t == 2 ? 8.0 : 16.0) * f32_from_f16(d) * ((double) q81_d(x + b) * codes - q81_sum(x + b));
    }
    return s;
}

/// Every Q4_K / Q5_K multiply Glimmer uses against the f64 dot, at its real width with weights of ordinary scales: the
/// largest difference over the output's RMS.  This is the reference the kernels' own benches lean on (native_mmvq).
int exact_check(void* stream) {
    constexpr int n_in = 6656, n_out = 4096, rows = 64, checked = 96;   // the host sums `checked` output rows
    int bad = 0;
    std::vector<float> x((size_t) rows * n_in), y((size_t) rows * n_out);
    std::vector<uint8_t> xq((size_t) rows * (n_in / 32) * 36);
    for (auto& v : x) v = (float) ((std::rand() & 0xFFFF) / 32768.0 - 1.0);
    for (size_t b = 0; b < x.size() / 32; ++b) quantize_q81_block(x.data() + b * 32, (Q81Block*) (xq.data() + b * 36));
    void *dw = nullptr, *dxq = nullptr, *dxt = nullptr;
    float* dy = nullptr;
    if (cudaMalloc(&dxq, xq.size()) != cudaSuccess || cudaMalloc((void**) &dy, y.size() * 4) != cudaSuccess ||
        cudaMalloc(&dw, (size_t) n_out * (n_in / 256) * 176) != cudaSuccess)
        die("exact_check buffers");
    const bool tc = mmvq_tc_supported(12, dw, n_in, 16);
    const size_t xt = tc ? std::max(mmvq_tc_act_bytes(n_in, 64), mmq_tc_act_bytes(n_in, 64)) : 1;
    if (cudaMalloc(&dxt, std::max(xt, native_q8_1_il_bytes(n_in, 4))) != cudaSuccess) die("exact_check copy");
    cudaMemcpy(dxq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    for (int t : {12, 13}) {
        const size_t bb = (size_t) block_bytes_of(t), row_bytes = (size_t) (n_in / 256) * bb;
        std::vector<uint8_t> w((size_t) n_out * row_bytes);
        for (auto& v : w) v = (uint8_t) std::rand();
        for (size_t b = 0; b < w.size() / bb; ++b) {   // d and dmin of ordinary size
            const uint32_t head = 0x1c001400u + ((uint32_t) std::rand() & 0x01ff01ffu);
            std::memcpy(w.data() + b * bb, &head, 4);
        }
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        std::vector<double> want((size_t) rows * checked);
        double ss = 0;
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < checked; ++o) {
                const double v = dot_q81_act(t, w.data() + (size_t) (o * (n_out / checked)) * row_bytes, n_in,
                                             xq.data() + (size_t) r * (n_in / 32) * 36);
                want[(size_t) r * checked + (size_t) o] = v;
                ss += v * v;
            }
        const double rms = std::sqrt(ss / (double) want.size());
        const auto check = [&](const char* name, int n, double bar, auto&& run) {
            cudaMemset(dy, 0, y.size() * 4);
            run();
            if (cudaDeviceSynchronize() != cudaSuccess) die(name);
            cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
            double mx = 0;
            for (int r = 0; r < n; ++r)
                for (int o = 0; o < checked; ++o) {
                    const double d = std::fabs(y[(size_t) r * n_out + (size_t) (o * (n_out / checked))] -
                                               want[(size_t) r * checked + (size_t) o]);
                    mx = std::isfinite(d) ? std::max(mx, d) : INFINITY;
                }
            const bool ok = mx / rms <= bar;
            bad += !ok;
            std::printf("  type %d %-14s %2d rows: max diff / rms %.2e from the f64 sum%s\n", t, name, n, mx / rms, ok ? "" : "  FAIL");
        };
        for (int n : {1, 2, 4, 8}) check("native_mmvq", n, 2e-5, [&] { native_mmvq(t, dw, dxq, dy, n_in, n_out, n, stream); });
        for (int n : {2, 4})
            if (native_mmvq_il_supported(t, n, n_out)) check("native_mmvq_il", n, 2e-5, [&] {
                native_q8_1_interleave(dxq, dxt, n_in, n, stream);
                native_mmvq_il(t, dw, dxq, dxt, dy, n_in, n_out, n, stream);
            });
        for (int n : {2, 8, 16, 20, 32, 64})
            if (tc) check("mmvq_tc", n, n > 16 ? 1e-3 : 2e-5, [&] {
                mmvq_tc_prepare(dxq, dxt, n_in, n, stream);
                mmvq_tc(t, dw, dxt, dy, n_in, n_out, n, stream);
            });
        if (tc) check("mmq_tc", 64, 1e-3, [&] {
            mmq_tc_prepare(dxq, dxt, n_in, 64, stream);
            mmq_tc(t, dw, dxt, dy, n_in, n_out, 64, stream);
        });
    }
    for (void* p : {dw, dxq, dxt, (void*) dy}) cudaFree(p);

    // Comparator NaN rejection sanity check
    {
        const float nan_v = std::nanf(""), one_v = 1.0f;
        const bool nan_ok = !std::isfinite(compare(&nan_v, &one_v, 1).rel) &&
                            !std::isfinite(compare(&one_v, &nan_v, 1).rel);
        bad += !nan_ok;
        std::printf("  comparator NaN guard: %s\n", nan_ok ? "OK" : "FAIL");
    }

    // Q4_K_CONST Planar + Fused Q+GATE+K+V + Fused UP+GATE->SwiGLU->dp4a::act parity test (sm_61..72 DP4A path)
    const bool prev_q4k = mmvq_tc_q4k_const_on();
    mmvq_tc_set_q4k_const(true);
    if (mmvq_tc_q4k_const_on()) {
        const int n_in = 1024, bpr = n_in / 256, max_m = 209;
        auto make_const_mat = [&](int rows_out, uint32_t seed) {
            std::vector<uint8_t> raw((size_t) rows_out * bpr * 144u, 0);
            uint32_t st = seed;
            auto rnd = [&] {
                st = st * 1664525u + 1013904223u;
                return st;
            };
            for (int b = 0; b < rows_out * bpr; ++b) {
                uint8_t* p = raw.data() + (size_t) b * 144u;
                uint16_t du = (uint16_t) (0x1c00 + (rnd() & 0x01ff));
                uint16_t dmu = (uint16_t) (0x1400 + (rnd() & 0x01ff));
                std::memcpy(p, &du, 2);
                std::memcpy(p + 2, &dmu, 2);
                uint8_t sc = (uint8_t) (1 + (rnd() & 15));
                uint8_t mn = (uint8_t) (1 + (rnd() & 31));
                for (int j = 0; j < 4; ++j) {
                    p[4 + j] = (uint8_t) ((sc & 63) | ((sc >> 4) << 6));
                    p[8 + j] = (uint8_t) ((mn & 63) | ((mn >> 4) << 6));
                    p[12 + j] = (uint8_t) ((sc & 15) | ((mn & 15) << 4));
                }
                for (int i = 0; i < 128; ++i) p[16 + i] = (uint8_t) (rnd() >> 16);
            }
            return raw;
        };
        auto raw_main = make_const_mat(1024, 101);
        const size_t nb_main = (size_t) 1024 * bpr;
        bool ok_pos = mmvq_tc_q4k_is_const_host(raw_main.data(), nb_main);
        auto raw_mut = raw_main;
        raw_mut[144 * 7 + 5] ^= 1;
        bool ok_neg = !mmvq_tc_q4k_is_const_host(raw_mut.data(), nb_main);
        std::vector<uint8_t> packed_main(mmvq_tc_q4k_const_bytes(nb_main));
        bool ok_try_pos = mmvq_tc_try_pack_q4k_const_host(raw_main.data(), nb_main, packed_main.data());
        std::vector<uint8_t> packed_mut(mmvq_tc_q4k_const_bytes(nb_main));
        bool ok_try_neg = !mmvq_tc_try_pack_q4k_const_host(raw_mut.data(), nb_main, packed_mut.data());
        bad += !(ok_pos && ok_neg && ok_try_pos && ok_try_neg);
        std::printf("  q4k_const detect: pos=%d neg=%d try_pos=%d try_neg=%d (%s)\n", (int) ok_pos, (int) ok_neg,
                    (int) ok_try_pos, (int) ok_try_neg,
                    (ok_pos && ok_neg && ok_try_pos && ok_try_neg) ? "OK" : "FAIL");

        std::vector<float> hx_c((size_t) max_m * n_in);
        for (size_t i = 0; i < hx_c.size(); ++i)
            hx_c[i] = ((float) ((i * 2654435761u) & 0xffffu) / 32768.0f - 1.0f) * 0.25f;
        float *d_xc = nullptr, *d_yr = nullptr, *d_yp = nullptr;
        void *d_raw_w = nullptr, *d_pk_w = nullptr, *d_xqc = nullptr, *d_xtc = nullptr;
        if (cudaMalloc(&d_xc, hx_c.size() * 4) != cudaSuccess ||
            cudaMalloc(&d_yr, (size_t) max_m * 1024 * 4) != cudaSuccess ||
            cudaMalloc(&d_yp, (size_t) max_m * 1024 * 4) != cudaSuccess ||
            cudaMalloc(&d_raw_w, raw_main.size()) != cudaSuccess ||
            cudaMalloc(&d_pk_w, packed_main.size()) != cudaSuccess ||
            cudaMalloc(&d_xqc, q8_1_bytes(n_in, max_m)) != cudaSuccess ||
            cudaMalloc(&d_xtc, mmq_tc_act_bytes(n_in, max_m)) != cudaSuccess)
            die("cudaMalloc q4k_const");
        cudaMemcpy(d_xc, hx_c.data(), hx_c.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_raw_w, raw_main.data(), raw_main.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pk_w, packed_main.data(), packed_main.size(), cudaMemcpyHostToDevice);
        mmvq_tc_register_q4k_const(d_pk_w, n_in, 1024);

        const int widths[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32, 64, 128};
        for (int m : widths) {
            quantize_q8_1(d_xc, d_xqc, n_in, m, stream);
            if (m <= 64) {
                mmvq_tc_prepare(d_xqc, d_xtc, n_in, m, stream);
                mmvq_tc(12, d_raw_w, d_xtc, d_yr, n_in, 1024, m, stream);
                mmvq_tc(12, d_pk_w, d_xtc, d_yp, n_in, 1024, m, stream);
            } else {
                mmq_tc_prepare(d_xqc, d_xtc, n_in, m, stream);
                mmq_tc(12, d_raw_w, d_xtc, d_yr, n_in, 1024, m, stream);
                mmq_tc(12, d_pk_w, d_xtc, d_yp, n_in, 1024, m, stream);
            }
            if (cudaDeviceSynchronize() != cudaSuccess) die("q4k_const sync");
            std::vector<float> hr((size_t) m * 1024), hp((size_t) m * 1024);
            cudaMemcpy(hr.data(), d_yr, hr.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hp.data(), d_yp, hp.size() * 4, cudaMemcpyDeviceToHost);
            const Cmp c = compare(hp.data(), hr.data(), hr.size());
            const bool ok = c.rel <= 1e-5;
            bad += !ok;
            std::printf("  q4k_const single m=%3d: rel=%.2e (%s)\n", m, c.rel, ok ? "OK" : "FAIL");
        }

        // Fused Q+GATE+K+V test (nq=1024, ng=1024, nk=256, nv=256)
        auto raw_g = make_const_mat(1024, 202), raw_k = make_const_mat(256, 303), raw_v = make_const_mat(256, 404);
        std::vector<uint8_t> pk_g(mmvq_tc_q4k_const_bytes((size_t) 1024 * bpr));
        std::vector<uint8_t> pk_k(mmvq_tc_q4k_const_bytes((size_t) 256 * bpr));
        std::vector<uint8_t> pk_v(mmvq_tc_q4k_const_bytes((size_t) 256 * bpr));
        mmvq_tc_pack_q4k_const_host(raw_g.data(), (size_t) 1024 * bpr, pk_g.data());
        mmvq_tc_pack_q4k_const_host(raw_k.data(), (size_t) 256 * bpr, pk_k.data());
        mmvq_tc_pack_q4k_const_host(raw_v.data(), (size_t) 256 * bpr, pk_v.data());
        void *d_pg = nullptr, *d_pk = nullptr, *d_pv = nullptr;
        float *d_yg = nullptr, *d_yk = nullptr, *d_yv = nullptr, *d_yg2 = nullptr, *d_yk2 = nullptr, *d_yv2 = nullptr;
        if (cudaMalloc(&d_pg, pk_g.size()) != cudaSuccess || cudaMalloc(&d_pk, pk_k.size()) != cudaSuccess ||
            cudaMalloc(&d_pv, pk_v.size()) != cudaSuccess ||
            cudaMalloc(&d_yg, (size_t) max_m * 1024 * 4) != cudaSuccess ||
            cudaMalloc(&d_yg2, (size_t) max_m * 1024 * 4) != cudaSuccess ||
            cudaMalloc(&d_yk, (size_t) max_m * 256 * 4) != cudaSuccess ||
            cudaMalloc(&d_yk2, (size_t) max_m * 256 * 4) != cudaSuccess ||
            cudaMalloc(&d_yv, (size_t) max_m * 256 * 4) != cudaSuccess ||
            cudaMalloc(&d_yv2, (size_t) max_m * 256 * 4) != cudaSuccess)
            die("cudaMalloc qkvg");
        cudaMemcpy(d_pg, pk_g.data(), pk_g.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pk, pk_k.data(), pk_k.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pv, pk_v.data(), pk_v.size(), cudaMemcpyHostToDevice);
        mmvq_tc_register_q4k_const(d_pg, n_in, 1024);
        mmvq_tc_register_q4k_const(d_pk, n_in, 256);
        mmvq_tc_register_q4k_const(d_pv, n_in, 256);

        for (int m : {1, 6, 16, 64, 128}) {
            quantize_q8_1(d_xc, d_xqc, n_in, m, stream);
            if (m <= 64) {
                mmvq_tc_prepare(d_xqc, d_xtc, n_in, m, stream);
                mmvq_tc(12, d_pk_w, d_xtc, d_yr, n_in, 1024, m, stream);
                mmvq_tc(12, d_pg, d_xtc, d_yg, n_in, 1024, m, stream);
                mmvq_tc(12, d_pk, d_xtc, d_yk, n_in, 256, m, stream);
                mmvq_tc(12, d_pv, d_xtc, d_yv, n_in, 256, m, stream);
                mmvq_tc_qkvg(d_pk_w, d_pg, d_pk, d_pv, d_xtc, d_yp, d_yg2, d_yk2, d_yv2, n_in, 1024, 1024, 256, 256, m,
                             stream);
            } else {
                mmq_tc_prepare(d_xqc, d_xtc, n_in, m, stream);
                mmq_tc(12, d_pk_w, d_xtc, d_yr, n_in, 1024, m, stream);
                mmq_tc(12, d_pg, d_xtc, d_yg, n_in, 1024, m, stream);
                mmq_tc(12, d_pk, d_xtc, d_yk, n_in, 256, m, stream);
                mmq_tc(12, d_pv, d_xtc, d_yv, n_in, 256, m, stream);
                mmq_tc_qkvg(d_pk_w, d_pg, d_pk, d_pv, d_xtc, d_yp, d_yg2, d_yk2, d_yv2, n_in, 1024, 1024, 256, 256, m,
                            stream);
            }
            if (cudaDeviceSynchronize() != cudaSuccess) die("qkvg sync");
            auto chk_pair = [&](const float* da, const float* db, size_t n) {
                std::vector<float> ha(n), hb(n);
                cudaMemcpy(ha.data(), da, n * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hb.data(), db, n * 4, cudaMemcpyDeviceToHost);
                return compare(ha.data(), hb.data(), n).rel;
            };
            double er = std::max({chk_pair(d_yr, d_yp, (size_t) m * 1024),
                                  chk_pair(d_yg, d_yg2, (size_t) m * 1024),
                                  chk_pair(d_yk, d_yk2, (size_t) m * 256),
                                  chk_pair(d_yv, d_yv2, (size_t) m * 256)});
            const bool ok = er <= 1e-5;
            bad += !ok;
            std::printf("  q4k_const qkvg   m=%3d: rel=%.2e (%s)\n", m, er, ok ? "OK" : "FAIL");
        }

        // Small-matrix (total_out < 1024) sentinel-filled tail check for C=1,8,9,16,17,24,25,32 (single + quad)
        {
            auto raw_s256 = make_const_mat(256, 505);
            auto raw_s128 = make_const_mat(128, 606);
            std::vector<uint8_t> pk_s256(mmvq_tc_q4k_const_bytes((size_t) 256 * bpr));
            std::vector<uint8_t> pk_s128(mmvq_tc_q4k_const_bytes((size_t) 128 * bpr));
            mmvq_tc_pack_q4k_const_host(raw_s256.data(), (size_t) 256 * bpr, pk_s256.data());
            mmvq_tc_pack_q4k_const_host(raw_s128.data(), (size_t) 128 * bpr, pk_s128.data());
            void *d_rs256 = nullptr, *d_ps256 = nullptr, *d_ps128 = nullptr;
            if (cudaMalloc(&d_rs256, raw_s256.size()) != cudaSuccess ||
                cudaMalloc(&d_ps256, pk_s256.size()) != cudaSuccess ||
                cudaMalloc(&d_ps128, pk_s128.size()) != cudaSuccess)
                die("cudaMalloc small tail");
            cudaMemcpy(d_rs256, raw_s256.data(), raw_s256.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ps256, pk_s256.data(), pk_s256.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ps128, pk_s128.data(), pk_s128.size(), cudaMemcpyHostToDevice);
            mmvq_tc_register_q4k_const(d_ps256, n_in, 256);
            mmvq_tc_register_q4k_const(d_ps128, n_in, 128);
            // Distinct per-column activation scales so any column overwrite fails loudly
            std::vector<float> hx_col((size_t) 32 * n_in);
            for (int c = 0; c < 32; ++c) {
                const float scale = 0.05f * (float) (c + 1);
                for (int i = 0; i < n_in; ++i)
                    hx_col[(size_t) c * n_in + i] = scale * (((i + c) & 1) ? 1.0f : -0.75f);
            }
            cudaMemcpy(d_xc, hx_col.data(), hx_col.size() * 4, cudaMemcpyHostToDevice);
            std::vector<float> sentinel((size_t) 32 * 256, -1.0f);
            for (int m : {1, 8, 9, 16, 17, 24, 25, 32}) {
                quantize_q8_1(d_xc, d_xqc, n_in, m, stream);
                mmvq_tc_prepare(d_xqc, d_xtc, n_in, m, stream);
                cudaMemcpy(d_yr, sentinel.data(), (size_t) m * 256 * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_yp, sentinel.data(), (size_t) m * 256 * 4, cudaMemcpyHostToDevice);
                mmvq_tc(12, d_rs256, d_xtc, d_yr, n_in, 256, m, stream);
                mmvq_tc(12, d_ps256, d_xtc, d_yp, n_in, 256, m, stream);
                if (cudaDeviceSynchronize() != cudaSuccess) die("small tail single sync");
                std::vector<float> hr((size_t) m * 256), hp((size_t) m * 256);
                cudaMemcpy(hr.data(), d_yr, hr.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hp.data(), d_yp, hp.size() * 4, cudaMemcpyDeviceToHost);
                const Cmp c = compare(hp.data(), hr.data(), hr.size());
                const bool ok = c.rel <= 1e-5;
                bad += !ok;
                std::printf("  q4k_const small256 m=%2d: rel=%.2e (%s)\n", m, c.rel, ok ? "OK" : "FAIL");
                if (m != 8) {
                    // Small quad: total_out = 256 + 256 + 128 + 128 = 768 (< 1024)
                    cudaMemcpy(d_yg2, sentinel.data(), (size_t) m * 256 * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_yk2, sentinel.data(), (size_t) m * 128 * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_yv2, sentinel.data(), (size_t) m * 128 * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_yp, sentinel.data(), (size_t) m * 256 * 4, cudaMemcpyHostToDevice);
                    mmvq_tc(12, d_ps128, d_xtc, d_yk, n_in, 128, m, stream);
                    mmvq_tc_qkvg(d_ps256, d_ps256, d_ps128, d_ps128, d_xtc, d_yp, d_yg2, d_yk2, d_yv2, n_in, 256, 256,
                                 128, 128, m, stream);
                    if (cudaDeviceSynchronize() != cudaSuccess) die("small tail quad sync");
                    std::vector<float> hq((size_t) m * 256), hg((size_t) m * 256), hk1((size_t) m * 128),
                        hk2((size_t) m * 128), hv2((size_t) m * 128);
                    cudaMemcpy(hq.data(), d_yp, hq.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hg.data(), d_yg2, hg.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hk1.data(), d_yk, hk1.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hk2.data(), d_yk2, hk2.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hv2.data(), d_yv2, hv2.size() * 4, cudaMemcpyDeviceToHost);
                    const double er = std::max({compare(hq.data(), hr.data(), hr.size()).rel,
                                                compare(hg.data(), hr.data(), hr.size()).rel,
                                                compare(hk2.data(), hk1.data(), hk1.size()).rel,
                                                compare(hv2.data(), hk1.data(), hk1.size()).rel});
                    const bool qok = er <= 1e-5;
                    bad += !qok;
                    std::printf("  q4k_const quad768  m=%2d: rel=%.2e (%s)\n", m, er, qok ? "OK" : "FAIL");
                }
            }
            // Raw-kernel refusal guard: packed pointers must never reach raw gemv / gemv_q_i8 / head
            bool ref_gemv = false, ref_i8 = false, ref_head = false;
            try { gemv(12, d_ps256, d_xc, d_yp, n_in, 256, 1, stream); } catch (const std::runtime_error&) { ref_gemv = true; }
            try { gemv_q_i8(12, d_ps256, d_xqc, d_yp, n_in, 256, 1, stream); } catch (const std::runtime_error&) { ref_i8 = true; }
            try { glimmer::kernels::head(12, d_ps256, d_xc, d_yp, n_in, 256, 1, 1, 0, 256, 1.0f, 0.0f, stream); } catch (const std::runtime_error&) { ref_head = true; }
            const bool ref_ok = ref_gemv && ref_i8 && ref_head;
            bad += !ref_ok;
            std::printf("  q4k_const raw-refusal: gemv=%d i8=%d head=%d (%s)\n", (int) ref_gemv, (int) ref_i8,
                        (int) ref_head, ref_ok ? "OK" : "FAIL");
            // Restore original hx_c on device
            cudaMemcpy(d_xc, hx_c.data(), hx_c.size() * 4, cudaMemcpyHostToDevice);
            mmvq_tc_unregister_q4k_const(d_ps256);
            mmvq_tc_unregister_q4k_const(d_ps128);
            cudaFree(d_rs256);
            cudaFree(d_ps256);
            cudaFree(d_ps128);
        }

        // Fused UP+GATE->SwiGLU->dp4a::act test vs production glm_read_swiglu (including partial tiles 33, 65, 209)
        void *d_act_ref = nullptr, *d_act_fus = nullptr, *d_swq = nullptr;
        const size_t act_out_bytes = mmq_tc_act_bytes(1024, max_m);
        if (cudaMalloc(&d_act_ref, act_out_bytes) != cudaSuccess ||
            cudaMalloc(&d_act_fus, act_out_bytes) != cudaSuccess ||
            cudaMalloc(&d_swq, q8_1_bytes(1024, max_m)) != cudaSuccess)
            die("cudaMalloc swiglu_mm");
        for (int m : {33, 64, 65, 128, 209}) {
            quantize_q8_1(d_xc, d_xqc, n_in, m, stream);
            mmq_tc_prepare(d_xqc, d_xtc, n_in, m, stream);
            mmq_tc(12, d_pk_w, d_xtc, d_yr, n_in, 1024, m, stream);
            mmq_tc(12, d_pg, d_xtc, d_yg, n_in, 1024, m, stream);
            glimmer::kernels::glm_read_swiglu(d_yg, d_yr, d_swq, 1024, m, stream);
            mmq_tc_prepare(d_swq, d_act_ref, 1024, m, stream);
            mmq_tc_up_gate_swiglu(d_pk_w, d_pg, d_xtc, d_act_fus, n_in, 1024, m, stream);
            mmq_tc(12, d_pk_w, d_act_ref, d_yp, 1024, 1024, m, stream);
            mmq_tc(12, d_pk_w, d_act_fus, d_yg2, 1024, 1024, m, stream);
            if (cudaDeviceSynchronize() != cudaSuccess) die("swiglu_mm sync");
            std::vector<float> ha((size_t) m * 1024), hb((size_t) m * 1024);
            cudaMemcpy(ha.data(), d_yp, ha.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hb.data(), d_yg2, hb.size() * 4, cudaMemcpyDeviceToHost);
            const Cmp c = compare(ha.data(), hb.data(), ha.size());
            const bool ok = c.rel <= 1e-4;
            bad += !ok;
            std::printf("  q4k_const swiglu m=%3d: rel=%.2e (%s)\n", m, c.rel, ok ? "OK" : "FAIL");
        }
        cudaFree(d_act_ref);
        cudaFree(d_act_fus);
        cudaFree(d_swq);
        mmvq_tc_unregister_q4k_const(d_pk_w);
        mmvq_tc_unregister_q4k_const(d_pg);
        mmvq_tc_unregister_q4k_const(d_pk);
        mmvq_tc_unregister_q4k_const(d_pv);
        for (void* p : {d_raw_w, d_pk_w, d_pg, d_pk, d_pv, d_xqc, d_xtc, (void*) d_xc, (void*) d_yr, (void*) d_yp,
                        (void*) d_yg, (void*) d_yg2, (void*) d_yk, (void*) d_yk2, (void*) d_yv, (void*) d_yv2})
            cudaFree(p);
    }
    mmvq_tc_set_q4k_const(prev_q4k);
    return bad;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("glm_fast_routes_device_test: no CUDA device - skipped (the manager runs it on a "
                    "card)\n");
        return 77;
    }
    cudaGetLastError();

    // native_mmvq / native_mmvq_il / native_q8_1_interleave require an explicit non-null stream; the
    // legacy one is it (the route passes cudaStreamLegacy for a null caller stream,
    // glimmer_linear.cu's routed_stream).
    void* const stream = (void*) cudaStreamLegacy;
    const int exact_fails = exact_check(stream);

    // The device buffers, sized for the widest case.
    const size_t w_bytes = (size_t) kNOut * (kNIn / 32) * 34;   // Q8_0 has the longest rows
    const size_t xq_bytes = (size_t) kMaxRows * (kNIn / 32) * 36;
    const size_t x_bytes = (size_t) kMaxRows * kNIn * sizeof(float);
    const size_t y_bytes = (size_t) kMaxRows * kNOut * sizeof(float);
    const size_t xil_bytes = native_q8_1_il_bytes(kNIn, 4);
    uint8_t *dw = nullptr, *dxq = nullptr, *dxil = nullptr;
    float *dx = nullptr, *dy = nullptr;
    if (cudaMalloc(&dw, w_bytes) != cudaSuccess) die("cudaMalloc weights");
    if (cudaMalloc(&dxq, xq_bytes) != cudaSuccess) die("cudaMalloc xq");
    if (cudaMalloc(&dxil, xil_bytes) != cudaSuccess) die("cudaMalloc xil");
    if (cudaMalloc(&dx, x_bytes) != cudaSuccess) die("cudaMalloc x");
    if (cudaMalloc(&dy, y_bytes) != cudaSuccess) die("cudaMalloc y");

    std::vector<uint8_t> hw, hxq;
    std::vector<float> hx((size_t) kMaxRows * kNIn);
    std::vector<float> a((size_t) kMaxRows * kNOut), bq((size_t) kMaxRows * kNOut);
    std::vector<float> head_old((size_t) kMaxRows * kVocab), head_new((size_t) kMaxRows * kVocab);
    const float inv_cap = kSoftcap > 0.0f ? 1.0f / kSoftcap : 0.0f;   // head.hpp's head_inv_cap

    long long cells = 0, il_cells = 0, fails = exact_fails;
    double worst_dot = 0, worst_act = 0;

    for (int t : kTypes) {
        const int bb = block_bytes_of(t);
        const size_t row_bytes = (size_t) (kNIn / block_elems(t)) * bb;
        hw.assign(row_bytes * kNOut, 0);
        for (auto& v : hw) v = (uint8_t) (std::rand() & 0xFF);
        clamp_fp16(hw);
        if (cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice) != cudaSuccess) die("copy weights");

        // The activations: random f32, and their q8_1 form built with the body's own per-block
        // quantise - the very function the device's quantize_q81_kernel calls, so the blocks both arms
        // read are the blocks the route's quantise writes.
        for (auto& v : hx) v = (float) ((std::rand() & 0xFFFF) / 32768.0 - 1.0);
        hxq.assign(xq_bytes, 0);
        for (int64_t r = 0; r < kMaxRows; ++r)
            for (int64_t blk = 0; blk < kNIn / 32; ++blk)
                quantize_q81_block(hx.data() + (size_t) r * kNIn + blk * 32,
                                   (Q81Block*) (hxq.data() + ((size_t) r * (kNIn / 32) + blk) * 36));
        clamp_fp16(hxq);
        if (cudaMemcpy(dx, hx.data(), x_bytes, cudaMemcpyHostToDevice) != cudaSuccess) die("copy x");
        if (cudaMemcpy(dxq, hxq.data(), xq_bytes, cudaMemcpyHostToDevice) != cudaSuccess) die("copy xq");

        for (int64_t rows : kRows) {
            // ---- gemv_q and the drafter's gemv.  The old arm is the CPU core's dot over the SAME
            // q8_1 blocks (gemv_q's) and over the f32 activation (the drafter's); the routed arm is
            // the family's kernels in the backend's groups.  One walk serves both: the routed output
            // is the same buffer.
            std::vector<float> old_q81((size_t) rows * kNOut), old_f32((size_t) rows * kNOut);
            for (int64_t r = 0; r < rows; ++r) {
                const uint8_t* xqr = hxq.data() + (size_t) r * (kNIn / 32) * 36;
                const float* xr = hx.data() + (size_t) r * kNIn;
                for (int64_t o = 0; o < kNOut; ++o) {
                    const uint8_t* wr = hw.data() + (size_t) o * row_bytes;
                    old_q81[(size_t) r * kNOut + (size_t) o] =
                        (float) dot_routed(t, wr, kNIn, xqr);
                    old_f32[(size_t) r * kNOut + (size_t) o] =
                        (float) dot_f32_act(t, wr, kNIn, xr);
                }
            }
            for (int64_t r0 = 0; r0 < rows; r0 += glm_mmvq::route_group(rows)) {
                const int64_t rc =
                    rows - r0 < glm_mmvq::route_group(rows) ? rows - r0 : glm_mmvq::route_group(rows);
                ++cells;
                if (rc > 1 && native_mmvq_il_supported(t, (int) rc, kNOut)) ++il_cells;
                if (cudaMemset(dy + (size_t) r0 * kNOut, 0, (size_t) rc * kNOut * sizeof(float)) != cudaSuccess) die("memset");
                routed_group(t, dw, dxq + (size_t) r0 * (kNIn / 32) * 36, dxil,
                             dy + (size_t) r0 * kNOut, kNIn, kNOut, rc, stream);
                if (cudaDeviceSynchronize() != cudaSuccess) die("sync");
                if (cudaMemcpy(bq.data() + (size_t) r0 * kNOut, dy + (size_t) r0 * kNOut,
                               (size_t) rc * kNOut * sizeof(float), cudaMemcpyDeviceToHost) !=
                    cudaSuccess)
                    die("copy routed");
            }
            const Cmp c = compare(bq.data(), old_q81.data(), (size_t) rows * kNOut);
            worst_dot = std::fmax(worst_dot, c.rel);
            if (!(c.rel <= kBarDot)) {
                ++fails;
                std::fprintf(stderr, "  FAIL gemv_q type %d rows %lld: rel %.3g > %.3g\n", t,
                             (long long) rows, c.rel, kBarDot);
            }
            const Cmp ca = compare(bq.data(), old_f32.data(), (size_t) rows * kNOut);
            worst_act = std::fmax(worst_act, ca.rel);
            if (!(ca.rel <= kBarAct)) {
                ++fails;
                std::fprintf(stderr, "  FAIL drafter gemv type %d rows %lld: rel %.3g > %.3g\n", t,
                             (long long) rows, ca.rel, kBarAct);
            }

            // ---- the head: the same dot at the shard's width with the body's epilogue on both
            // sides - head.cu's routed path writes the scratch through gemv_q and runs head_epilogue
            // over it, and this is the same pair of steps.  (The IL cell, where the card has one, is
            // bitwise native_mmvq's, so the comparison holds whichever kernel the entry picks.)
            for (int64_t r = 0; r < rows; ++r) {
                const uint8_t* xqr = hxq.data() + (size_t) r * (kNIn / 32) * 36;
                for (int64_t o = 0; o < kVocab; ++o) {
                    const float s = (float) dot_routed(t, hw.data() + (size_t) o * row_bytes, kNIn, xqr);
                    head_old[(size_t) r * kVocab + (size_t) o] =
                        head_epilogue(s, kLogitScale, kSoftcap, inv_cap);
                }
            }
            for (int64_t r0 = 0; r0 < rows; r0 += glm_mmvq::route_group(rows)) {
                const int64_t rc =
                    rows - r0 < glm_mmvq::route_group(rows) ? rows - r0 : glm_mmvq::route_group(rows);
                if (cudaMemset(dy, 0, (size_t) rc * kVocab * sizeof(float)) != cudaSuccess) die("memset");
                native_mmvq(t, dw, dxq + (size_t) r0 * (kNIn / 32) * 36, dy, kNIn, kVocab, (int) rc,
                            stream);
                if (cudaDeviceSynchronize() != cudaSuccess) die("sync");
                if (cudaMemcpy(a.data(), dy, (size_t) rc * kVocab * sizeof(float),
                               cudaMemcpyDeviceToHost) != cudaSuccess)
                    die("copy head");
                for (int64_t r = 0; r < rc; ++r)
                    for (int64_t o = 0; o < kVocab; ++o)
                        head_new[(size_t) (r0 + r) * kVocab + (size_t) o] =
                            head_epilogue(a[(size_t) r * kVocab + (size_t) o], kLogitScale, kSoftcap,
                                          inv_cap);
            }
            const Cmp ch = compare(head_new.data(), head_old.data(), (size_t) rows * kVocab);
            worst_dot = std::fmax(worst_dot, ch.rel);
            if (!(ch.rel <= kBarDot)) {
                ++fails;
                std::fprintf(stderr, "  FAIL head type %d rows %lld: rel %.3g > %.3g\n", t,
                             (long long) rows, ch.rel, kBarDot);
            }
        }
    }

    cudaFree(dw);
    cudaFree(dxq);
    cudaFree(dxil);
    cudaFree(dx);
    cudaFree(dy);

    std::printf("glm_fast_routes_device_test: %lld cells (%lld on the interleaved kernel), "
                "worst rel %.3g (gemv_q / head, bar %.3g) and %.3g (the drafter's gemv, bar %.3g), "
                "%lld over the bar\n",
                cells, il_cells, worst_dot, kBarDot, worst_act, kBarAct, fails);
    std::printf("glm_fast_routes_device_test: %s\n", fails == 0 ? "OK" : "FAILED");
    return fails == 0 ? 0 : 1;
}