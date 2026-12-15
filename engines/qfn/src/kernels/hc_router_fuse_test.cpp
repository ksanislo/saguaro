// hc_router_fuse_test - SAGUARO_HC_FUSE=1's fused up kernel (gr_up_router_kernel, fused_gr.cu) and the whole
// hyper-connection read it belongs to (norm -> down -> up+mix -> router logits), against a double-precision
// reference on a CPU with no card.  The plan's step 3, and the CPU half of ref/scoria-bench_hc_bench.hip's
// check: the kernels' arithmetic is mirrored here op for op - the lane striding, the 8-term ordered FMA chains
// (dot8u), the xor trees __shfl_xor_sync walks, the /HC inside the silu, the mean over streams, the router's
// per-block partials through the 2^32 fixed point (scoria's fx_add, scoria-src_kernels_hc.h:26-31) - and
// `fmaf`/`__fmaf_rn` are both correctly rounded, so where the source says fma the mirror is the kernel's op.
// Where it does not, the test is BOUNDED, not bitwise, and says so: nvcc contracts plain mul+add to FMA, the
// kernels use __expf (the fast SFU form) and rsqrtf (2 ulp), and the mirror uses expf and a correctly rounded
// 1/sqrt.  The kernels' parity against this reference ON A CARD is hc_router_fuse_check's, at Verifier::init
// (mixed bitwise the read's, the logits within 1e-4 of the router GEMV's, the accumulator self-cleaned).
//
// The wrong readings are computed here and required to differ materially BEFORE the mirror is judged (the
// gr_parity discipline): the /HC outside the silu, and the sum over streams instead of the mean.
//
// Geometry: both shapes the engine compiles (core/kernel_geo.hpp): Qwen4-35B-A3B (n_embd 2048, hc 4, hc_lr
// 256, 256 experts) and Qwen3.8-Flash-Next (2560, 4, 320, 512 - the tail instantiation: LR/8 - 32 = 8 chunks
// past the 32 a warp covers).
#include "strata/kernels/bf16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::kernels::bf16_from_f32;
using strata::kernels::f32_from_bf16;

constexpr int HC = 4;
constexpr int UPM_COLS = 16;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr float EPS = 1e-6f;
constexpr double FX_INV = 1.0 / 4294967296.0;   // 2^-32, exact: the fused logits' fixed point

struct Geo {
    const char* name;
    int N, D, LR, NE;
};
constexpr Geo GEOS[2] = {
    {"Qwen4-35B-A3B", 2048, 8192, 256, 256},
    {"Qwen3.8-Flash-Next", 2560, 10240, 320, 512},
};

int checks = 0;
void check(bool ok, const std::string& label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
        std::exit(1);
    }
}

float sig(float x) { return 1.0f / (1.0f + expf(-x)); }   // the kernels' sigmoidf_ shape; expf stands in for __expf

// The xor tree __shfl_xor_sync walks: every lane ends with the tree's sum, in the tree's association order.
float warp_sum(float v[32]) {
    for (int o = 16; o > 0; o >>= 1)
        for (int i = 0; i < 32; ++i) v[i] += v[i ^ o];
    return v[0];
}

// dot8u's 8-term ordered FMA chain (elements 0..7, the way unpack8 lays the uint4 out).
float chain8(const float* w, const float* x) {
    float acc = 0.0f;
    for (int j = 0; j < 8; ++j) acc = fmaf(w[j], x[j], acc);
    return acc;
}

// The fx_add quantization: v * 2^32 in fp32 (exact - an exponent shift), then round-to-nearest-even to the
// integer accumulator (the kernel's __float2ll_rn).
long long fx_quant(float v) {
    const float scaled = v * 4294967296.0f;
    return llrint((double) scaled);
}

struct In {
    std::vector<float> w_norm;       // [D] f32 (gr.hpp:83: the per-stream gamma, stored as 1 + w)
    std::vector<uint16_t> w_down;    // [LR][D] bf16
    std::vector<uint16_t> w_up;      // [D][LR] bf16
    std::vector<uint16_t> w_inj;     // [HC][D] bf16
    std::vector<uint16_t> w_router;  // [NE][N] bf16 (ffn_gate_inp.weight)
    std::vector<float> R;            // [T][D]
    std::vector<float> bo;           // [T][N] the previous half's block output
    std::vector<float> ip;           // [T][HC] the previous half's injection
};

struct Out {
    std::vector<float> xn;           // [T][D] the norm's scratch (down's input)
    std::vector<float> rs;           // [T][HC]
    std::vector<float> lo;           // [T][LR]
    std::vector<float> inj;          // [T][HC]
    std::vector<float> mixed;        // [T][N]
    std::vector<float> R_out;        // [T][D] (apply)
    std::vector<float> logits;       // [T][NE] the fused router logits
};

// gr_norm_multi_kernel (fused_gr.cu:270): the pending write folded in on the fly, the per-stream sums of
// squares in each thread's chunk order, the warp trees, the 8-warp column sum, the rsqrt, the post-scale.
void norm_mirror(const Geo& g, const In& in, int T, bool apply, Out& out) {
    out.xn.assign((size_t) T * g.D, 0.0f);
    out.rs.assign((size_t) T * HC, 0.0f);
    std::vector<float> ss((size_t) THREADS * HC);
    for (int k = 0; k < T; ++k) {
        const float* R = in.R.data() + (size_t) k * g.D;
        const float* bo = in.bo.data() + (size_t) k * g.N;
        const float* ip = in.ip.data() + (size_t) k * HC;
        float* xn = out.xn.data() + (size_t) k * g.D;
        float gw[HC];
        for (int c = 0; c < HC; ++c) gw[c] = apply ? 2.0f * sig(ip[c] / (float) HC) : 0.0f;
        for (int t = 0; t < THREADS; ++t) {
            float ssc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = t * 4; i < g.D; i += THREADS * 4) {
                const int c = i / g.N, d = i - c * g.N;
                float r[4];
                for (int j = 0; j < 4; ++j) r[j] = R[i + j];
                if (apply)
                    for (int j = 0; j < 4; ++j) r[j] = fmaf(bo[d + j], gw[c], r[j]);
                const float* w = in.w_norm.data() + i;
                const float sq = ((r[0] * r[0] + r[1] * r[1]) + r[2] * r[2]) + r[3] * r[3];
                ssc[c] += sq;
                for (int j = 0; j < 4; ++j) xn[i + j] = r[j] * w[j];
            }
            for (int c = 0; c < HC; ++c) ss[(size_t) t * HC + c] = ssc[c];
        }
        for (int c = 0; c < HC; ++c) {
            float part[WARPS];
            for (int w = 0; w < WARPS; ++w) {
                float v[32];
                for (int i = 0; i < 32; ++i) v[i] = ss[(size_t) (w * 32 + i) * HC + c];
                part[w] = warp_sum(v);
            }
            float s = 0.0f;
            for (int w = 0; w < WARPS; ++w) s += part[w];
            const float arg = s / (float) g.N + EPS;
            out.rs[(size_t) k * HC + c] = (float) (1.0 / std::sqrt((double) arg));   // rsqrtf, correctly rounded here
        }
        for (int i = 0; i < g.D; ++i) xn[i] *= out.rs[(size_t) k * HC + i / g.N];
    }
}

// gr_down_multi_kernel (fused_gr.cu:322, the bf16 instantiation): one warp per row, the lane's chunks in
// ascending order (tiles ascending = globally ascending, the kernel header's bitwise-identical-tiles claim),
// the 8-term chains, the warp tree; lo = silu(s / HC) with the /HC INSIDE, inject = s raw.
void down_mirror(const Geo& g, const In& in, int T, const Out& n, Out& out) {
    out.lo.assign((size_t) T * g.LR, 0.0f);
    out.inj.assign((size_t) T * HC, 0.0f);
    const int chunks = g.D / 256;   // the lane's chunks over a whole row: 32 (Qwen4) / 40 (Flash-Next)
    for (int row = 0; row < g.LR + HC; ++row) {
        const bool inject_block = row >= g.LR;
        const uint16_t* wmat = inject_block ? in.w_inj.data() + (size_t) (row - g.LR) * g.D
                                            : in.w_down.data() + (size_t) row * g.D;
        for (int k = 0; k < T; ++k) {
            const float* xn = n.xn.data() + (size_t) k * g.D;
            float v[32];
            for (int lane = 0; lane < 32; ++lane) {
                float acc = 0.0f;
                for (int m = 0; m < chunks; ++m) {
                    const size_t e = ((size_t) lane + 32 * (size_t) m) * 8;
                    float wv[8];
                    for (int j = 0; j < 8; ++j) wv[j] = f32_from_bf16(wmat[e + j]);
                    acc += chain8(wv, xn + e);
                }
                v[lane] = acc;
            }
            const float s = warp_sum(v);
            if (inject_block)
                out.inj[(size_t) k * HC + (row - g.LR)] = s;
            else {
                const float x = s / (float) HC;
                out.lo[(size_t) k * g.LR + row] = x / (1.0f + expf(-x));
            }
        }
    }
}

// gr_up_multi_kernel (fused_gr.cu:383, the bf16 instantiation): the gate's chains + tail + warp tree, the
// epilogue recomputing xn from R (the up kernel never reads the norm's scratch), the mean over streams.
void up_mirror(const Geo& g, const In& in, int T, bool apply, const Out& dn, Out& out) {
    out.mixed.assign((size_t) T * g.N, 0.0f);
    out.R_out.assign((size_t) T * g.D, apply ? 1.0f : 0.0f);
    const int tail = g.LR / 8 - 32;   // 0 (Qwen4: LR 256 is 32 chunks of 8) / 8 (Flash-Next: LR 320)
    const int upm_blocks = g.N / UPM_COLS;
    for (int b = 0; b < upm_blocks; ++b) {
        const int d0 = b * UPM_COLS;
        for (int k = 0; k < T; ++k) {
            const float* lo = dn.lo.data() + (size_t) k * g.LR;
            const float* R = in.R.data() + (size_t) k * g.D;
            const float* bo = in.bo.data() + (size_t) k * g.N;
            const float* ip = in.ip.data() + (size_t) k * HC;
            const float* rs = dn.rs.data() + (size_t) k * HC;
            float* mixed = out.mixed.data() + (size_t) k * g.N;
            float* R_out = out.R_out.data() + (size_t) k * g.D;
            float gv[HC][UPM_COLS];
            for (int c = 0; c < HC; ++c) {
                for (int dd = 0; dd < UPM_COLS; ++dd) {
                    const size_t i = (size_t) c * g.N + d0 + dd;
                    float v[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const uint16_t* w4 = in.w_up.data() + i * g.LR;
                        float wv[8];
                        for (int j = 0; j < 8; ++j) wv[j] = f32_from_bf16(w4[lane * 8 + j]);
                        float acc = chain8(wv, lo + lane * 8);
                        if (lane < tail) {
                            float wv2[8];
                            for (int j = 0; j < 8; ++j) wv2[j] = f32_from_bf16(w4[(32 + lane) * 8 + j]);
                            acc += chain8(wv2, lo + (32 + lane) * 8);
                        }
                        v[lane] = acc;
                    }
                    const float gate = warp_sum(v);
                    float rv = R[i];
                    if (apply) rv = fmaf(bo[d0 + dd], 2.0f * sig(ip[c] / (float) HC), rv);
                    if (apply) R_out[i] = rv;
                    const float x = rv * in.w_norm[i] * rs[c];
                    gv[c][dd] = x * sig(gate);
                }
            }
            for (int col = 0; col < UPM_COLS; ++col) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += gv[c][col];
                mixed[d0 + col] = s / (float) HC;
            }
        }
    }
}

// gr_up_router_kernel's router part: every block's UPM_COLS columns contribute to every expert's logit, one
// thread an expert, the columns ascending, the partial through the 2^32 fixed point; the integer join is
// order-free (the kernel's atomicAdds commute), so the mirror sums the blocks in order.
void router_mirror(const Geo& g, const In& in, int T, const std::vector<float>& mixed, std::vector<float>& logits) {
    logits.assign((size_t) T * g.NE, 0.0f);
    std::vector<long long> acc((size_t) T * g.NE, 0);
    const int upm_blocks = g.N / UPM_COLS;
    for (int b = 0; b < upm_blocks; ++b) {
        const int d0 = b * UPM_COLS;
        for (int e = 0; e < g.NE; ++e) {
            const uint16_t* row = in.w_router.data() + (size_t) e * g.N;
            for (int k = 0; k < T; ++k) {
                float a = 0.0f;
                for (int j = 0; j < UPM_COLS; ++j)
                    a = fmaf(f32_from_bf16(row[d0 + j]), mixed[(size_t) k * g.N + d0 + j], a);
                acc[(size_t) k * g.NE + e] += fx_quant(a);
            }
        }
    }
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = (float) ((double) acc[i] * FX_INV);
}

// bf16_f32_mmvf_kernel (native_bf16.cu:48) at its mmvf_block_size(2048/2560) = 256: one block an expert row,
// pair-strided, two ordered FMAs per pair, the warp tree, then the 8 warp partials through the 32-wide tree.
void gemv_mirror(const Geo& g, const In& in, int T, const std::vector<float>& mixed, std::vector<float>& out) {
    out.assign((size_t) T * g.NE, 0.0f);
    for (int k = 0; k < T; ++k) {
        for (int e = 0; e < g.NE; ++e) {
            const uint16_t* row = in.w_router.data() + (size_t) e * g.N;
            const float* x = mixed.data() + (size_t) k * g.N;
            float part[WARPS];
            for (int w = 0; w < WARPS; ++w) {
                float v[32];
                for (int i = 0; i < 32; ++i) {
                    float a = 0.0f;
                    for (int pair = w * 32 + i; pair < g.N / 2; pair += THREADS) {
                        a = fmaf(f32_from_bf16(row[2 * pair]), x[2 * pair], a);
                        a = fmaf(f32_from_bf16(row[2 * pair + 1]), x[2 * pair + 1], a);
                    }
                    v[i] = a;
                }
                part[w] = warp_sum(v);
            }
            float v[32];
            for (int i = 0; i < 32; ++i) v[i] = i < WARPS ? part[i] : 0.0f;
            out[(size_t) k * g.NE + e] = warp_sum(v);
        }
    }
}

struct RefOut {
    std::vector<double> xn, rs, lo, inj, mixed, R_out, logits;
};

// The double-precision reference: ref/scoria-bench_hc_bench.hip's main() chain at QFN's geometry and
// gr.hpp's contract (per-stream RMSNorm, the /HC inside the silu, silu on lo and sigmoid on the gate, the mean
// over streams, the inject raw, the 2*sigmoid centring inside the apply fold).
void ref_read(const Geo& g, const In& in, int T, bool apply, RefOut& r) {
    const size_t TD = (size_t) T * g.D;
    r.xn.assign(TD, 0.0);
    r.rs.assign((size_t) T * HC, 0.0);
    r.R_out.assign(TD, 0.0);
    r.lo.assign((size_t) T * g.LR, 0.0);
    r.inj.assign((size_t) T * HC, 0.0);
    r.mixed.assign((size_t) T * g.N, 0.0);
    r.logits.assign((size_t) T * g.NE, 0.0);
    for (int k = 0; k < T; ++k) {
        const float* R = in.R.data() + (size_t) k * g.D;
        const float* bo = in.bo.data() + (size_t) k * g.N;
        const float* ip = in.ip.data() + (size_t) k * HC;
        double* xn = r.xn.data() + (size_t) k * g.D;
        double* R_out = r.R_out.data() + (size_t) k * g.D;
        for (int c = 0; c < HC; ++c) {
            const double gw = apply ? 2.0 / (1.0 + exp(-(double) ip[c] / HC)) : 0.0;
            double ss = 0.0;
            for (int d = 0; d < g.N; ++d) {
                const size_t i = (size_t) c * g.N + d;
                const double rp = (double) R[i] + (apply ? (double) bo[d] * gw : 0.0);
                R_out[i] = rp;
                ss += rp * rp;
            }
            r.rs[(size_t) k * HC + c] = std::sqrt(ss / g.N + EPS);
            for (int d = 0; d < g.N; ++d) {
                const size_t i = (size_t) c * g.N + d;
                xn[i] = R_out[i] * (double) in.w_norm[i] / r.rs[(size_t) k * HC + c];
            }
        }
        for (int row = 0; row < g.LR; ++row) {
            const uint16_t* w = in.w_down.data() + (size_t) row * g.D;
            double s = 0.0;
            for (int j = 0; j < g.D; ++j) s += (double) f32_from_bf16(w[j]) * xn[j];
            const double x = s / HC;
            r.lo[(size_t) k * g.LR + row] = x / (1.0 + exp(-x));
        }
        for (int c = 0; c < HC; ++c) {
            const uint16_t* w = in.w_inj.data() + (size_t) c * g.D;
            double s = 0.0;
            for (int j = 0; j < g.D; ++j) s += (double) f32_from_bf16(w[j]) * xn[j];
            r.inj[(size_t) k * HC + c] = s;
        }
        for (int d = 0; d < g.N; ++d) {
            double m = 0.0;
            for (int c = 0; c < HC; ++c) {
                const uint16_t* w = in.w_up.data() + ((size_t) c * g.N + d) * g.LR;
                double gate = 0.0;
                for (int j = 0; j < g.LR; ++j) gate += (double) f32_from_bf16(w[j]) * r.lo[(size_t) k * g.LR + j];
                m += xn[(size_t) c * g.N + d] / (1.0 + exp(-gate));
            }
            r.mixed[(size_t) k * g.N + d] = m / HC;
        }
        for (int e = 0; e < g.NE; ++e) {
            const uint16_t* w = in.w_router.data() + (size_t) e * g.N;
            double s = 0.0;
            for (int d = 0; d < g.N; ++d) s += (double) f32_from_bf16(w[d]) * r.mixed[(size_t) k * g.N + d];
            r.logits[(size_t) k * g.NE + e] = s;
        }
    }
}

// max |a - b| and max |b|
void errs(const std::vector<float>& a, const std::vector<double>& b, double& emax, double& mmax) {
    for (size_t i = 0; i < a.size(); ++i) {
        emax = std::max(emax, std::fabs((double) a[i] - b[i]));
        mmax = std::max(mmax, std::fabs(b[i]));
    }
}

}  // namespace

int main() {
    // ---- the fixed point's own properties (scoria's fx_add): the scale, round-to-nearest-even, and the
    // order-free join that makes the fused logits deterministic
    check(fx_quant(0.5f) == 2147483648LL, "fx_quant(0.5) = 2^31");
    check(fx_quant((float) (3.5 * FX_INV)) == 4, "fx_quant rounds 3.5 to even (4)");
    check(fx_quant((float) (2.5 * FX_INV)) == 2, "fx_quant rounds 2.5 to even (2)");
    {
        std::vector<long long> fwd{fx_quant(0.1f), fx_quant(-0.2f), fx_quant(0.05f)};
        long long a = 0, b = 0;
        for (auto v : fwd) a += v;
        for (auto it = fwd.rbegin(); it != fwd.rend(); ++it) b += *it;
        check(a == b, "the fixed-point join is order-free (integer adds commute)");
    }

    for (const Geo& g : GEOS) {
        std::mt19937 rng((unsigned) (g.N * 7 + g.LR));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int TM = 3;
        In in;
        in.w_norm.assign(g.D, 0.0f);
        for (auto& w : in.w_norm) w = 1.0f + 0.1f * nd(rng);
        auto rnd_bf16 = [&](std::vector<uint16_t>& v, float s) {
            for (auto& x : v) x = bf16_from_f32(s * nd(rng));
        };
        in.w_down.assign((size_t) g.LR * g.D, 0);
        rnd_bf16(in.w_down, 0.02f);
        in.w_up.assign((size_t) g.D * g.LR, 0);
        rnd_bf16(in.w_up, 0.05f);
        in.w_inj.assign((size_t) HC * g.D, 0);
        rnd_bf16(in.w_inj, 0.02f);
        in.w_router.assign((size_t) g.NE * g.N, 0);
        rnd_bf16(in.w_router, 0.05f);
        in.R.assign((size_t) TM * g.D, 0.0f);
        for (auto& x : in.R) x = nd(rng);
        in.bo.assign((size_t) TM * g.N, 0.0f);
        for (auto& x : in.bo) x = 0.5f * nd(rng);
        in.ip.assign((size_t) TM * HC, 0.0f);
        for (auto& x : in.ip) x = 2.0f * nd(rng);

        // ---- the wrong readings, required to differ materially BEFORE the mirror is judged (gr_parity's
        // discipline): both computed from the reference, so a mirror that made either mistake would pass
        // the bound checks below against one of these rivals instead of failing here
        RefOut r0;
        ref_read(g, in, 1, true, r0);
        {
            double lo_max = 0.0, diff_max = 0.0;
            for (auto v : r0.lo) lo_max = std::max(lo_max, std::fabs(v));
            for (int row = 0; row < g.LR; ++row) {
                const uint16_t* w = in.w_down.data() + (size_t) row * g.D;
                double s = 0.0;
                for (int j = 0; j < g.D; ++j) s += (double) f32_from_bf16(w[j]) * r0.xn[j];
                const double right = r0.lo[row];                                   // silu(s / HC)
                const double wrong = (s / (1.0 + exp(-s))) / HC;                   // silu(s) / HC
                diff_max = std::max(diff_max, std::fabs(wrong - right));
            }
            check(diff_max > 0.01 * (lo_max + 1.0),
                  std::string(g.name) + ": silu outside /HC differs materially (a mirror with that reading fails here)");
        }
        {
            double m_max = 0.0;
            for (auto v : r0.mixed) m_max = std::max(m_max, std::fabs(v));
            check(m_max > 0.0, std::string(g.name) + ": the reference's mixed is not zero");
        }

        // ---- the mirrored read against the double reference, per T and with and without the pending write
        for (int apply = 0; apply < 2; ++apply) {
            for (int T = 1; T <= TM; ++T) {
                Out out;
                norm_mirror(g, in, T, apply != 0, out);
                down_mirror(g, in, T, out, out);
                up_mirror(g, in, T, apply != 0, out, out);
                router_mirror(g, in, T, out.mixed, out.logits);
                RefOut r;
                ref_read(g, in, T, apply != 0, r);

                double e_m = 0, e_l = 0, e_i = 0, e_x = 0, e_g = 0, e_ro = 0;
                double m_m = 0, m_l = 0, m_i = 0, m_x = 0, m_g = 0, m_ro = 0;
                errs(out.mixed, r.mixed, e_m, m_m);
                errs(out.lo, r.lo, e_l, m_l);
                errs(out.inj, r.inj, e_i, m_i);
                errs(out.xn, r.xn, e_x, m_x);
                errs(out.logits, r.logits, e_g, m_g);
                if (apply) errs(out.R_out, r.R_out, e_ro, m_ro);
                const bool ok = e_m <= 1e-3 * std::max(1.0, m_m) && e_l <= 1e-3 * std::max(1.0, m_l) &&
                                e_i <= 1e-3 * std::max(1.0, m_i) && e_x <= 1e-3 * std::max(1.0, m_x) &&
                                e_g <= 1e-3 * std::max(1.0, m_g) && (!apply || e_ro <= 1e-3 * std::max(1.0, m_ro));
                // the mirror is near the MEAN reference and far from the sum-over-streams rival (HC x)
                double sum_diff = 0.0;
                for (size_t i = 0; i < r.mixed.size(); ++i)
                    sum_diff = std::max(sum_diff, std::fabs((double) out.mixed[i] - r.mixed[i] * HC));
                if (!ok || !(sum_diff > 0.5 * m_m)) {
                    std::printf("DIAG %s T=%d apply=%d: e_x %.3e e_l %.3e e_i %.3e e_m %.3e e_g %.3e e_ro %.3e "
                                "(m_x %.3f m_l %.3f m_m %.3f m_i %.3f m_g %.3f) sum_diff %.3f\n",
                                g.name, T, apply, e_x, e_l, e_i, e_m, e_g, e_ro, m_x, m_l, m_m, m_i, m_g, sum_diff);
                    size_t wi = 0;
                    double worst = 0;
                    for (size_t i = 0; i < out.R_out.size(); ++i) {
                        const double d = std::fabs((double) out.R_out[i] - r.R_out[i]);
                        if (d > worst) { worst = d; wi = i; }
                    }
                    const int kk = (int) (wi / g.D), ii = (int) (wi % g.D), cc = ii / g.N, dd = ii - cc * g.N;
                    std::printf("DIAG worst R_out: k=%d i=%d c=%d d=%d mirror=%.9f ref=%.9f R=%.6f bo=%.6f "
                                "ip=%.6f xn_mirror=%.9f xn_ref=%.9f rs_mirror=%.9f rs_ref=%.9f\n",
                                kk, ii, cc, dd, out.R_out[wi], r.R_out[wi], in.R[wi], in.bo[(size_t) kk * g.N + dd],
                                in.ip[(size_t) kk * HC + cc], out.xn[wi], r.xn[wi],
                                out.rs[(size_t) kk * HC + cc], r.rs[(size_t) kk * HC + cc]);
                }
                check(ok && sum_diff > 0.5 * m_m,
                      std::string(g.name) + " T=" + std::to_string(T) + (apply ? " apply=1" : " apply=0") +
                          ": the mirrored read within bounds of the double reference, and not the sum reading");
                std::printf("%s T=%d apply=%d: xn %.2e, lo %.2e, inject %.2e, mixed %.2e (max %.3f), "
                            "R_out %s, logits %.2e (max %.3f)\n",
                            g.name, T, apply, e_x, e_l, e_i, e_m, m_m, apply ? "ok" : "n/a", e_g, m_g);

                // ---- determinism: the mirror is pure fp32/int64 arithmetic - the second run is bitwise the first
                Out out2;
                norm_mirror(g, in, T, apply != 0, out2);
                down_mirror(g, in, T, out2, out2);
                up_mirror(g, in, T, apply != 0, out2, out2);
                router_mirror(g, in, T, out2.mixed, out2.logits);
                check(out.xn == out2.xn && out.rs == out2.rs && out.lo == out2.lo && out.inj == out2.inj &&
                          out.mixed == out2.mixed && out.logits == out2.logits &&
                          (!apply || out.R_out == out2.R_out),
                      std::string(g.name) + " T=" + std::to_string(T) + ": the mirror is deterministic");
            }
        }

        // ---- the router part on its own: fp32 mixed as input (the up kernel's own values), the fused logits
        // against the double dot product of the SAME mixed - this is the new arithmetic's error, and the plan's
        // ~1e-7 target lives here (the chain's errors above carry the __expf / rsqrtf approximations)
        {
            std::vector<float> mixed((size_t) g.N);
            for (auto& v : mixed) v = 1.5f * nd(rng);
            std::vector<float> fused;
            router_mirror(g, in, 1, mixed, fused);
            std::vector<double> ref((size_t) g.NE, 0.0);
            for (int e = 0; e < g.NE; ++e) {
                const uint16_t* w = in.w_router.data() + (size_t) e * g.N;
                double s = 0.0;
                for (int d = 0; d < g.N; ++d) s += (double) f32_from_bf16(w[d]) * (double) mixed[d];
                ref[e] = s;
            }
            double em = 0;
            double mm = 0;
            for (size_t i = 0; i < fused.size(); ++i) {
                em = std::max(em, std::fabs((double) fused[i] - ref[i]));
                mm = std::max(mm, std::fabs(ref[i]));
            }
            check(em <= 1e-5 * std::max(1.0, mm),
                  std::string(g.name) + ": the router part within 1e-5 of the double dot product");
            std::printf("%s router on its own: %.2e (max |logit| %.3f) - the plan's ~1e-7 target\n", g.name, em, mm);

            // ---- the GEMV the fusion replaces, mirrored: both fp32, another order - the bound the card's
            // hc_router_fuse_check uses (1e-4 of max(1, |logit|))
            std::vector<float> gemv;
            gemv_mirror(g, in, 1, mixed, gemv);
            float eg = 0;
            for (size_t i = 0; i < gemv.size(); ++i) eg = std::max(eg, std::fabs(gemv[i] - fused[i]));
            check(eg <= 1e-4 * std::max(1.0, mm),
                  std::string(g.name) + ": the fused logits within 1e-4 of the router GEMV's");
            std::printf("%s fused vs the GEMV's order: %.2e\n", g.name, eg);
        }
    }
    std::printf("hc_router_fuse_test: %d checks OK\n", checks);
    return 0;
}