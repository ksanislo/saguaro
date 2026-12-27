// sm61_hc_fp32_rows: the hyper-connection's rows written as FP32 against today's BF16 rows widened by each product, bit for
// bit, on synthetic rows of Qwen4-35B-A3B's shape.  Exit 77 off a Pascal card.
//
// The four writers: the FP32 row must be the BF16 row widened, and everything else they write must be the same.  The two
// products that read the rows: the same output.  Launches are counted in a recorded CUDA graph, since the bits would be the
// same too if the rows were still written as BF16 and widened.  Then versions with one mistake each, built from today's
// launches, go through the same checks; each must fail the check named beside it.
#include "saguaro_qfn/core/geometry_table.hpp"
#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/prefill/gemm.hpp"
#include "saguaro_qfn/prefill/kernels.hpp"
#include "saguaro_qfn/prefill/sm61_hc_fp32_rows.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace pf = strata::prefill;
namespace hc = strata::prefill::hc_fp32;

namespace {

constexpr int64_t N = 2048, HC = 4, D = N * HC, LR = 256;   // Qwen4-35B-A3B
constexpr int64_t TMAX = 4097, GUARD = 3;                   // rows; rows past the chunk that must stay as they are
constexpr float EPS = 1e-6f;
cudaStream_t g_st;
pf::Gemm g_gemm;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "sm61_hc_fp32_rows_test: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <typename V> V* alloc(int64_t n) {
    V* p = nullptr;
    ck(strata::mem_route::routed_cudaMalloc((void**) &p, (size_t) n * sizeof(V)), "malloc");
    return p;
}
template <typename V> void put(V* d, const std::vector<V>& v) { ck(cudaMemcpy(d, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice), "copy"); }
template <typename V> std::vector<V> get(const V* d, int64_t n) {
    std::vector<V> v((size_t) n);
    ck(cudaMemcpy(v.data(), d, v.size() * sizeof(V), cudaMemcpyDeviceToHost), "copy");
    return v;
}
bool same(const float* a, const float* b, int64_t n) { return std::memcmp(get(a, n).data(), get(b, n).data(), (size_t) n * 4) == 0; }
float widened(uint16_t h) { const uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }

int launches(const std::function<bool()>& f) {   // recorded only; -1: refused
    ck(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal), "begin capture");
    const bool took = f();
    cudaGraph_t g = nullptr;
    ck(cudaStreamEndCapture(g_st, &g), "end capture");
    size_t n = 0;
    ck(cudaGraphGetNodes(g, nullptr, &n), "nodes");
    std::vector<cudaGraphNode_t> nodes(n);
    if (n) ck(cudaGraphGetNodes(g, nodes.data(), &n), "nodes");
    int kernels = 0;
    for (cudaGraphNode_t x : nodes) {
        cudaGraphNodeType t;
        ck(cudaGraphNodeGetType(x, &t), "node type");
        kernels += t == cudaGraphNodeTypeKernel;
    }
    ck(cudaGraphDestroy(g), "destroy");
    return took ? kernels : -1;
}

struct Side { float *R, *xn, *rs, *y; };   // what a writer or a product writes besides the rows
struct In { float *R0, *w, *bo, *inj, *v, *s; int* on; uint16_t *W[2]; } in;
Side now, one;
uint16_t* xn16;       // today's rows
float *want32, *xn32; // today's rows widened; the new path's rows

enum { NORM, NORM_RS, WRITE, WRITE_CVEC, WRITERS };
const char* const WRITER[] = {"norm", "norm_rs", "write_norm_rs", "write_cvec_norm_rs"};
struct Path {
    std::function<bool(int which, int64_t T, int mode, Side&)> write;                       // into xn32
    std::function<bool(const float* x, int weight, int64_t T, int64_t n, float* y)> product;
};

void write_now(int which, int64_t T, int mode, Side& d, uint16_t* x16) {
    switch (which) {
    case NORM: pf::gr_norm(d.R, in.w, EPS, d.xn, x16, T, g_st); break;
    case NORM_RS: pf::gr_norm_rs(d.R, in.w, EPS, d.rs, x16, T, g_st); break;
    case WRITE: pf::gr_write_norm_rs(d.R, in.bo, in.inj, HC, in.w, EPS, d.rs, x16, T, g_st); break;
    default: pf::gr_write_cvec_norm_rs(d.R, in.bo, in.inj, HC, in.v, in.s, in.on, mode, in.w, EPS, d.rs, x16, T, g_st);
    }
}
void widen(const uint16_t* a, float* b, int64_t n) {
    const std::vector<uint16_t> x = get(a, n);
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = widened(x[i]);
    put(b, y);
}

using Fails = std::map<std::string, std::set<std::string>>;

Fails run(const Path& p) {
    Fails bad;
    for (int64_t T : {(int64_t) 1, (int64_t) 63, (int64_t) 1024, TMAX}) {   // TMAX: three of the product's 2048-row slices
        for (int k = 0; k < 6; ++k) {
            const int which = k < WRITERS ? k : (int) WRITE_CVEC, mode = k == 4 ? 1 : 0, on = k == 5 ? 0 : 1;
            const std::string name = std::string(WRITER[which]) + (which == WRITE_CVEC ? (on ? (mode ? ", add" : ", project") : ", vector off") : "") + ", " + std::to_string(T) + " rows";
            auto want = [&](bool ok, const char* what) { if (!ok) bad[what].insert(name); };
            put(in.on, std::vector<int>{on});
            for (Side* d : {&now, &one}) {
                ck(cudaMemcpy(d->R, in.R0, (size_t) (TMAX * D) * 4, cudaMemcpyDeviceToDevice), "copy");
                ck(cudaMemset(d->rs, 0x5a, (size_t) (TMAX * HC) * 4), "memset");
                ck(cudaMemset(d->xn, 0x5a, (size_t) (TMAX * D) * 4), "memset");
                ck(cudaMemset(d->y, 0x5a, (size_t) (TMAX * LR) * 4), "memset");
            }
            ck(cudaMemset(xn32, 0x5a, (size_t) ((TMAX + GUARD) * D) * 4), "memset");
            ck(cudaMemset(want32, 0x5a, (size_t) ((TMAX + GUARD) * D) * 4), "memset");
            write_now(which, T, mode, now, xn16);
            const bool took = p.write(which, T, mode, one);
            ck(cudaStreamSynchronize(g_st), "sync");
            widen(xn16, want32, T * D);
            want(took, "a writer takes the chunk");
            want(launches([&] { return p.write(which, T, mode, one); }) == 1, "a writer is one launch");
            want(same(xn32, want32, T * D), "the rows are the BF16 rows widened");
            want(same(xn32 + T * D, want32 + T * D, GUARD * D), "no row past the chunk is written");
            want(same(one.R, now.R, TMAX * D) && same(one.rs, now.rs, TMAX * HC) && same(one.xn, now.xn, TMAX * D), "everything else a writer writes");
            if (k == NORM || k > WRITE_CVEC) continue;
            for (int w = 0; w < 2; ++w) {             // down, then inject, as the prompt path runs them
                const int64_t n = w ? HC : LR;
                g_gemm.bf16(xn16, in.W[w], now.y, T, n, D);
                const bool pt = p.product(xn32, w, T, n, one.y);
                ck(cudaStreamSynchronize(g_st), "sync");
                want(pt, "a product takes the rows");
                want(same(one.y, now.y, TMAX * LR), "a product's output");
                const int a = launches([&] { g_gemm.bf16(xn16, in.W[w], now.y, T, n, D); return true; });
                const int b = launches([&] { return p.product(xn32, w, T, n, one.y); });
                want(b > 0 && b == a - (int) ((T + 2047) / 2048), "a product saves one launch a slice");
            }
        }
    }
    return bad;
}

}  // namespace

int main() {
    cudaDeviceProp prop;
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 6) {
        std::printf("sm61_hc_fp32_rows_test: SKIP (no Pascal card)\n");
        return 77;
    }
    strata::core::select_geometry(true);   // the kernels compiled for Qwen4-35B-A3B
    auto sw = strata::core::kernel_switches();
    sw.sm61_hc_fp32_rows = true;
    strata::core::publish_kernel_switches(sw);
    ck(cudaStreamCreate(&g_st), "stream");
    std::string err;
    if (!g_gemm.init(g_st, 4 << 20, err)) { std::fprintf(stderr, "sm61_hc_fp32_rows_test: %s\n", err.c_str()); return 2; }

    std::mt19937 rng(61);
    std::normal_distribution<float> nd01(0.f, 1.f);
    auto rnd = [&](int64_t n, float s) { std::vector<float> v((size_t) n); for (float& x : v) x = s * nd01(rng); return v; };
    std::vector<float> R = rnd(TMAX * D, 3.f);
    // rows a sum can trip over: zeros, huge, denormal, one huge value among small ones, negative zeros, not finite
    const float odd[] = {0.f, 1e18f, 1e-41f, -0.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    for (int i = 0; i < 6; ++i) for (int64_t d = 0; d < N; ++d) R[(size_t) ((2 + i) * D + (i % HC) * N + d)] = i >= 4 && d ? R[(size_t) d] : odd[i];
    R[(size_t) (9 * D + 5)] = 3e19f;
    in.R0 = alloc<float>(TMAX * D); put(in.R0, R);
    std::vector<float> w = rnd(D, 0.1f);
    for (float& x : w) x += 1.f;
    in.w = alloc<float>(D); put(in.w, w);
    in.bo = alloc<float>(TMAX * N); put(in.bo, rnd(TMAX * N, 1.f));
    in.inj = alloc<float>(TMAX * HC); put(in.inj, rnd(TMAX * HC, 2.f));
    in.v = alloc<float>(N); put(in.v, rnd(N, 0.02f));
    in.s = alloc<float>(1); put(in.s, std::vector<float>{0.7f});
    in.on = alloc<int>(1);
    for (int i = 0; i < 2; ++i) {
        std::vector<uint16_t> b((size_t) (LR * D));
        for (uint16_t& x : b) { const float f = 0.12f * nd01(rng); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
        in.W[i] = alloc<uint16_t>(LR * D); put(in.W[i], b);
    }
    for (Side* d : {&now, &one}) { d->R = alloc<float>(TMAX * D); d->xn = alloc<float>(TMAX * D); d->rs = alloc<float>(TMAX * HC); d->y = alloc<float>(TMAX * LR); }
    xn16 = alloc<uint16_t>(TMAX * D);
    want32 = alloc<float>((TMAX + GUARD) * D); xn32 = alloc<float>((TMAX + GUARD) * D);
    ck(cudaMemset(xn16, 0, (size_t) (TMAX * D) * 2), "memset");
    g_gemm.bf16(xn16, in.W[0], one.y, TMAX, LR, D);   // its conversion buffers exist before anything is recorded
    ck(cudaStreamSynchronize(g_st), "sync");

    const Path engine{
        [](int which, int64_t T, int mode, Side& d) {
            switch (which) {
            case NORM: return hc::norm(d.R, in.w, EPS, d.xn, xn32, T, g_st);
            case NORM_RS: return hc::norm_rs(d.R, in.w, EPS, d.rs, xn32, T, g_st);
            case WRITE: return hc::write_norm_rs(d.R, in.bo, in.inj, HC, in.w, EPS, d.rs, xn32, T, g_st);
            default: return hc::write_cvec_norm_rs(d.R, in.bo, in.inj, HC, in.v, in.s, in.on, mode, in.w, EPS, d.rs, xn32, T, g_st);
            }
        },
        [](const float* x, int w, int64_t T, int64_t n, float* y) { return hc::product(g_gemm, x, in.W[w], y, T, n, D, n, g_st); }};
    const Fails f = run(engine);
    for (const auto& [what, where] : f) std::printf("FAIL %s: %zu cases, e.g. [%s]\n", what.c_str(), where.size(), where.begin()->c_str());

    // ---- versions with one mistake.  They run today's writer into a spare BF16 buffer and make the FP32 rows on the host,
    // so a version that is recorded for its launch count only repeats today's launches.
    static uint16_t* spare = alloc<uint16_t>((TMAX + GUARD) * D);
    auto capturing = [] { cudaStreamCaptureStatus s; ck(cudaStreamIsCapturing(g_st, &s), "capturing"); return s != cudaStreamCaptureStatusNone; };
    auto rows = [&](const std::function<void(int64_t T, Side&, std::vector<float>&)>& spoil, bool past = false) {
        return [=](int which, int64_t T, int mode, Side& d) {
            write_now(which, T, mode, d, spare);
            if (capturing()) return true;
            ck(cudaStreamSynchronize(g_st), "sync");
            const std::vector<uint16_t> b = get(spare, T * D);
            std::vector<float> v(b.size());
            for (size_t i = 0; i < b.size(); ++i) v[i] = widened(b[i]);
            spoil(T, d, v);
            if (past) v.resize(v.size() + 1, 0.f);
            if (!v.empty()) put(xn32, v);
            return true;
        };
    };
    // the unrounded rows, from R, rs and the weight as the kernels compute them
    auto exact = [&](int64_t T, Side& d) {
        const std::vector<float> r = get(d.R, T * D), ws = get(in.w, D);
        std::vector<float> v(r.size());
        for (int64_t t = 0; t < T; ++t) for (int64_t c = 0; c < HC; ++c) {
            double ss = 0;
            for (int64_t i = 0; i < N; ++i) ss += (double) r[(size_t) (t * D + c * N + i)] * r[(size_t) (t * D + c * N + i)];
            const float rs = (float) (1.0 / std::sqrt(ss / N + EPS));
            for (int64_t i = 0; i < N; ++i) v[(size_t) (t * D + c * N + i)] = r[(size_t) (t * D + c * N + i)] * rs * ws[(size_t) (c * N + i)];
        }
        return v;
    };
    auto product_now = [](const float*, int w, int64_t T, int64_t n, float* y) { g_gemm.bf16(spare, in.W[w], y, T, n, D); return true; };
    auto keep = [](int64_t, Side&, std::vector<float>&) {};
    const char* const ROWS = "the rows are the BF16 rows widened";
    struct { const char* what; const char* check; Path p; } mistakes[] = {
        {"never writes, and says it did", ROWS, {[](int, int64_t, int, Side&) { return true; }, product_now}},
        {"still writes BF16 and widens it in the product", "a product saves one launch a slice", {rows(keep), product_now}},
        {"stores the FP32 value before it is rounded", ROWS, {rows([=](int64_t T, Side& d, std::vector<float>& v) { v = exact(T, d); }), product_now}},
        {"cuts the value to BF16 instead of rounding it", ROWS, {rows([=](int64_t T, Side& d, std::vector<float>& v) {
             v = exact(T, d); for (float& x : v) { uint32_t u; std::memcpy(&u, &x, 4); u &= 0xffff0000u; std::memcpy(&x, &u, 4); } }), product_now}},
        {"writes one value past the chunk", "no row past the chunk is written", {rows(keep, true), product_now}},
        {"leaves the first writer's rows for the write-back's product", ROWS,
         {[=](int which, int64_t T, int mode, Side& d) { if (which == WRITE) { write_now(which, T, mode, d, spare); return true; } return rows(keep)(which, T, mode, d); }, product_now}},
        {"forgets the row scale", "everything else a writer writes",
         {[=](int which, int64_t T, int mode, Side& d) { Side x = d; static float* lost = alloc<float>(TMAX * HC); x.rs = lost; return rows(keep)(which, T, mode, x); }, product_now}},
        {"multiplies the inject rows by the down weight", "a product's output",
         {rows(keep), [](const float*, int, int64_t T, int64_t n, float* y) { g_gemm.bf16(spare, in.W[0], y, T, n, D); return true; }}},
        {"multiplies the first slice only", "a product's output",
         {rows(keep), [](const float*, int w, int64_t T, int64_t n, float* y) { g_gemm.bf16(spare, in.W[w], y, T < 2048 ? T : 2048, n, D); return true; }}},
    };
    int missed = 0;
    for (const auto& m : mistakes) {
        const Fails x = run(m.p);
        const auto it = x.find(m.check);
        std::printf("a version that %s: %s \"%s\"%s\n", m.what, it == x.end() ? "MISSED by" : "caught by", m.check,
                    it == x.end() ? "" : (" in " + std::to_string(it->second.size()) + " cases, e.g. [" + *it->second.begin() + "]").c_str());
        missed += it == x.end();
    }
    std::printf("sm61_hc_fp32_rows_test: %s (%zu checks failed, %d mistakes missed)\n", f.empty() && !missed ? "OK" : "FAIL", f.size(), missed);
    return f.empty() && !missed ? 0 : 1;
}
