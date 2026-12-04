// src/qwen35/q36_engine.cu - strata-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe),
// NEW-MODELS-PLAN.md T1.  A driver of its own beside Flash-Next's (generate/verify/prefill stay untouched, so the
// Flash-Next identity gate cannot move), built from Strata's kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, split-K over 256-cell chunks with a
//     log-sum-exp merge, causal for a batch of queries (the prompt) and for one (decode);
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (serve/server.py's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS [--n N]
// [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
//
// K/V (KvFmt): int8 for Qwen4 (SAGUARO_Q36_KV=f32 | int8 | f32q, SAGUARO_Q36_KV_GROUP=16|32|64, SAGUARO_Q36_KV_IDX=f32),
// backed as a conversation fills (SAGUARO_Q36_KV_VMM=0: carved), VRAM kept at load SAGUARO_Q36_KV_HOLD cells;
// --kv-resident N (SAGUARO_Q36_KV_RESIDENT): older cells in pinned RAM, selected blocks read into
// SAGUARO_Q36_KV_SLOTS slots; SAGUARO_Q36_KV_CHECK=1: per-layer read-back check (tools/qwen4/kv_check.py).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/geometry_table.hpp"
#include "strata/core/vmm.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/qwen35/engine.hpp"
#include "strata/qwen35/q4_ref.hpp"
#include "strata/program/batch_read.hpp"
#include "strata/program/message_boundary.hpp"
#include "strata/qwen35/sampling.hpp"
#include "strata/qwen35/session_folder.hpp"
#include "strata/qwen35/session_log.hpp"
#include "strata/qwen35/session_cache.hpp"
#include "q36_kernels.cuh"
#include "q36_serve_wire.hpp"
#if defined(SAGUARO_Q36_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdarg>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#if !defined(_WIN32)
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace {

namespace K = strata::kernels;
namespace MMQ = strata::prefill::mmq;
namespace SL = strata::qwen35::sess;
namespace wire = strata::qwen35::wire;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "saguaro q36: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

/// SAGUARO_Q36_MTP_TRACE (bisecting a hang on a card, e.g. drafting on HIP): 1 = every drafting stage (the prompt's
/// MTP pass, each draft call, the verify window, its commit) synchronized and named on stderr, and a watchdog that names
/// the stage still running after 10 s (again every 10 s); 2 = also each layer of those forwards and its MoE halves.
/// Off (unset / 0): one test per stage, nothing synchronized.
struct Trace {
    int level = 0;
    std::mutex mu;
    std::string now;   // the stage running (its work enqueued; done at the next mark)
    Clock::time_point t0 = Clock::now(), told = Clock::now();
    Trace() {
        if (const char* v = std::getenv("SAGUARO_Q36_MTP_TRACE")) level = std::max(0, std::atoi(v));
        if (level > 0)
            std::thread([this] {
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(2));
                    std::lock_guard<std::mutex> lk(mu);
                    if (!now.empty() && ms_since(t0) > 10000 && ms_since(told) > 10000) {
                        std::fprintf(stderr, "saguaro q36 TRACE: STILL IN \"%s\" after %.0f s\n", now.c_str(), ms_since(t0) / 1000.0);
                        told = Clock::now();
                    }
                }
            }).detach();
    }
    /// The stage before is done (the caller synchronized); `what` starts.  Empty `what`: nothing runs now.
    void mark(const std::string& what) {
        std::lock_guard<std::mutex> lk(mu);
        if (!now.empty()) std::fprintf(stderr, "saguaro q36 TRACE: %s: %.2f ms\n", now.c_str(), ms_since(t0));
        now = what;
        t0 = told = Clock::now();
    }
};
Trace& trace() {
    static Trace t;
    return t;
}

/// SAGUARO_Q36_VRAM_LEDGER=1: where each card's VRAM goes - cudaMemGetInfo deltas on the current device between two
/// take() calls, summed by category, and a table per card at report() (load, buffers, placement, warmup, the end).
struct VramLedger {
    bool on = std::getenv("SAGUARO_Q36_VRAM_LEDGER") != nullptr && std::atoi(std::getenv("SAGUARO_Q36_VRAM_LEDGER")) != 0;
    struct Card {
        bool seen = false;
        size_t total = 0, first_free = 0, last = 0;
        std::vector<std::pair<std::string, double>> cats;   // in order of first use, MiB
    };
    std::vector<Card> cards;
    Card& card() {
        int d = 0;
        CK(cudaGetDevice(&d));
        if ((int) cards.size() <= d) cards.resize((size_t) d + 1);
        Card& c = cards[(size_t) d];
        if (!c.seen) {
            CK(cudaMemGetInfo(&c.first_free, &c.total));
            c.last = c.first_free;
            c.seen = true;
        }
        return c;
    }
    /// The current device's start (its context and whatever ran before): the next take() counts from here.
    void start() {
        if (on) card();
    }
    /// What the current device's free memory lost since its last take(), booked to `what`.
    void take(const char* what) {
        if (!on) return;
        CK(cudaDeviceSynchronize());
        Card& c = card();
        size_t f = 0, t = 0;
        CK(cudaMemGetInfo(&f, &t));
        const double mib = ((double) c.last - (double) f) / 1048576.0;
        c.last = f;
        if (mib == 0.0) return;
        for (auto& kv : c.cats)
            if (kv.first == what) { kv.second += mib; return; }
        c.cats.emplace_back(what, mib);
    }
    /// A note (bytes known, not measured): booked as "of which ..." lines.
    std::vector<std::pair<int, std::pair<std::string, double>>> notes;
    void note(int dev, const std::string& what, double bytes) {
        if (!on) return;
        for (auto& n : notes)
            if (n.first == dev && n.second.first == what) { n.second.second += bytes / 1048576.0; return; }
        notes.push_back({dev, {what, bytes / 1048576.0}});
    }
    void report(const char* when) {
        if (!on) return;
        int keep = 0;
        CK(cudaGetDevice(&keep));
        for (size_t d = 0; d < cards.size(); ++d) {
            if (!cards[d].seen) continue;
            CK(cudaSetDevice((int) d));
            take("(unbooked)");
            const Card& c = cards[d];
            std::fprintf(stderr, "saguaro q36 VRAM GPU %zu (%s): %.0f MiB total, %.0f free at the first look (%.0f taken before: "
                         "context + other programs), %.0f free now\n", d, when, c.total / 1048576.0, c.first_free / 1048576.0,
                         (c.total - c.first_free) / 1048576.0, c.last / 1048576.0);
            for (const auto& kv : c.cats)
                std::fprintf(stderr, "saguaro q36 VRAM GPU %zu:   %8.1f MiB  %s\n", d, kv.second, kv.first.c_str());
            for (const auto& n : notes)
                if (n.first == (int) d)
                    std::fprintf(stderr, "saguaro q36 VRAM GPU %zu:   (%8.1f MiB  of which %s)\n", d, n.second.second,
                                 n.second.first.c_str());
        }
        CK(cudaSetDevice(keep));
    }
};
VramLedger& vram() {
    static VramLedger v;
    return v;
}

constexpr int kThreads = 256;
constexpr int kChunkCells = 256;   // attention split-K chunk
constexpr int kConvTile = 16;     // tokens per block of the prompt conv (k_conv_seq tile mode)

// ------------------------------------------------------------------------------------------------ small kernels
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// y[r] = rms(x[r]) * w, one block per row of n.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a norm into a slice of a wider row.
__global__ void k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[kThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared; then, with `wn`, h = rms(x) * wn (the next layer's
/// attention norm).  Replaces combine + gate + add + rms.
__global__ void k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps) {
    __shared__ float sh[kThreads];
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) t * n + i] = xr[i] * r * wn[i];
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
unsigned rows8(int n) { return (unsigned) ((n + 7) / 8); }
/// *p = v, in stream order (a value the host would otherwise stage in a pinned word it may not reuse until the copy ran).
__global__ void k_set_i32(int32_t* p, int32_t v) { *p = v; }
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigm(beta[i]);
}
/// sh[t] *= sigmoid(gate[t]) (the shared expert's scalar gate), rows of n.
__global__ void k_gate_rows(float* sh, const float* gate, int n, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * T) return;
    sh[i] *= sigm(gate[i / n]);
}

/// The attention K / V cache: one record a cell holding every attention layer's K and V of the cell (a layer at its own
/// offset in it), so a conversation's cache is one prefix of cells that grows as it fills.  fp32 rows (the reference), or
/// int8 codes with a float scale per kQ8Group values of a head row (absmax / 127).  Qwen4 keeps the QSA indexer's raw key
/// in the record too (the same format), its pooled block keys (fp32) in rows of their own.
struct KvFmt {
    long long cell = 0;   // bytes a cell: every attention layer's record
    long long pool = 0;   // q4: bytes a pooled block row (every layer's)
    int v = 0;            // V's offset in a layer's record (K at 0)
    int ks = 0, vs = 0;   // int8: the K / V scales (float [HKV][HD / kQ8Group])
    int ix = 0, ixs = 0;  // q4: the indexer's raw key and (int8) its scales
    int q8 = 0;
    int grp = 64;         // int8: values a scale (16, 32 or 64)
    int ix8 = 0;          // q4, int8: the indexer's raw key in int8 too (else fp32 in the record)
    int qdq = 0;          // (check) fp32 rows that went through the int8 rounding: the int8 error without its read path
    int kf16 = 0;         // int8 V with K in fp16 (SAGUARO_Q36_KV=k16: K's outlier channels kept)
    float* stats = nullptr;   // (check, SAGUARO_Q36_KV_CHECK) [state index][8] worst errors, see kv_check_report
    // the VRAM part of the cells is a ring: cell p at p % ring (no spill: ring past the reserve, the identity).  Spill
    // (--kv-resident): every cell also in pinned host memory; a reader takes block b = p / R from the ring while its last
    // cell is within `win` of the row's newest, else from the slot it was read into (KvView::pt, the resolve below)
    int ring = 0x7fffffff;
    int win = 0;          // 0: no spill
    int rec = 0;          // bytes of one layer's record
    int R = 4;            // cells a block (the indexer's)
    int hsh = 14;         // host chunks of 1 << hsh cells
    uint8_t* spool = nullptr;   // the slots: R records of one layer each
};
/// One layer of one session, for the spill: its host copy (chunk table, the layer's offset in a cell) and its page table
/// (block -> slot, -1 not read in, -2 being read in).  Null htab: not spilled.
struct KvView {
    uint8_t* const* htab = nullptr;
    long long hoff = 0;
    int32_t* pt = nullptr;
};
__device__ __forceinline__ uint8_t* kv_ring(uint8_t* base, const KvFmt& f, int p) { return base + (size_t) (p % f.ring) * f.cell; }
__device__ __forceinline__ const uint8_t* kv_ring(const uint8_t* base, const KvFmt& f, int p) {
    return base + (size_t) (p % f.ring) * f.cell;
}
__device__ __forceinline__ uint8_t* kv_host(const KvView& v, const KvFmt& f, int p) {
    return v.htab[p >> f.hsh] + (size_t) (p & ((1 << f.hsh) - 1)) * f.cell + v.hoff;
}
/// Block b of a row that sees n_kv cells comes from the host copy (through a slot): it lies wholly before the window.
__device__ __forceinline__ bool kv_old(const KvFmt& f, int b, int n_kv) { return f.win > 0 && b * f.R + f.R - 1 < n_kv - f.win; }
/// The record of cell p for a reader that sees n_kv cells: the ring, or its block's slot.
__device__ __forceinline__ const uint8_t* kv_read(const uint8_t* ring, const KvView* v, const KvFmt& f, int p, int n_kv) {
    const int b = p / f.R;
    if (!kv_old(f, b, n_kv)) return kv_ring(ring, f, p);
    return f.spool + ((size_t) v->pt[b] * f.R + p % f.R) * f.rec;
}
constexpr int kQ8Group = 64;   // (the widest group; the scales' room is sized for kQ8Group / 4 groups of 16)
__device__ __forceinline__ void atomic_max_pos(float* a, float v) {   // (v >= 0: the int order is the float order)
    atomicMax((int*) a, __float_as_int(v));
}
__device__ __forceinline__ int8_t q8_code(float x, float s) {
    return s > 0.f ? (int8_t) fmaxf(-127.f, fminf(127.f, rintf(x / s))) : (int8_t) 0;
}
/// q . (head h's K row of a record), HD values (HD % 64 == 0): fp32 in the reference's order; int8 a group at a time, scaled.
__device__ __forceinline__ float kv_qk(const float* qs, const uint8_t* rec, const KvFmt& f, int h, int HD) {
    if (!f.q8) {
        const float* kp = (const float*) rec + (size_t) h * HD;
        float a = 0.f;
        for (int i = 0; i < HD; ++i) a += qs[i] * kp[i];
        return a;
    }
    if (f.kf16) {
        const __half2* kp = (const __half2*) (rec + (size_t) h * HD * 2);
        float a = 0.f;
        for (int i = 0; i < HD / 2; ++i) {
            const float2 k2 = __half22float2(kp[i]);
            a += qs[2 * i] * k2.x + qs[2 * i + 1] * k2.y;
        }
        return a;
    }
    const int4* c = (const int4*) (rec + (size_t) h * HD);
    const int GR = f.grp;
    const float* sc = (const float*) (rec + f.ks) + h * (HD / GR);
    float a = 0.f;
    for (int g = 0; g < HD / GR; ++g) {
        float s = 0.f;
        for (int w = 0; w < GR / 16; ++w) {
            const int4 v = c[g * (GR / 16) + w];
            const float* qq = qs + g * GR + w * 16;
            const int x[4] = {v.x, v.y, v.z, v.w};
            for (int k = 0; k < 4; ++k)
                s += qq[4 * k] * (float) (int8_t) (x[k] & 0xff) + qq[4 * k + 1] * (float) (int8_t) ((x[k] >> 8) & 0xff) +
                     qq[4 * k + 2] * (float) (int8_t) ((x[k] >> 16) & 0xff) + qq[4 * k + 3] * (float) (int8_t) (x[k] >> 24);
        }
        a += s * sc[g];
    }
    return a;
}
/// Value j of head h's K (off 0, scales f.ks) or V (off f.v, scales f.vs) row of a record.
__device__ __forceinline__ float kv_at(const uint8_t* rec, const KvFmt& f, int off, int soff, int h, int HD, int j) {
    if (!f.q8) return ((const float*) (rec + off))[(size_t) h * HD + j];
    if (f.kf16 && off == 0) return __half2float(((const __half*) rec)[h * HD + j]);
    return (float) ((const int8_t*) (rec + off))[h * HD + j] * ((const float*) (rec + soff))[h * (HD / f.grp) + j / f.grp];
}

/// Batch rows (several sessions decoded in one window, one token each): row t reads and writes the cache of session
/// slot[t] at cell[t]; its rotary position is cell[t] + delta[t].  Every field null: one session, the rows are its
/// consecutive cells *pos0 + t (the prompt, a verify window, a decode step).
struct RowSel {
    const int32_t* cell = nullptr;   // device [T]
    const int32_t* slot = nullptr;   // device [T]
    const int32_t* delta = nullptr;  // device [T]
    uint8_t* const* kv = nullptr;    // device [n_sessions]: this layer's record in each session's cell 0
};

/// The attention layer's per-token preparation for T rows at positions *pos0 + t: q (from the [q | gate] pairs) and k
/// RMS-normed per head with their weights, NEOX RoPE over the first n_rot dims, k / v into the cache, the gate kept.
/// Rotary position of a cell: the cell itself (text) plus *rdelta (what the pictures before a text run did not use
/// of their cells, see mrope), or, with `mtab` (a request's prompt cells, device int32 [cell][3] = t, h, w), the
/// interleaved M-RoPE position (llama.cpp's IMROPE with sections 11 / 11 / 10: pair p takes stream p % 3).
/// grid (H + HKV, T), block 256 (HD <= 256).
__global__ void k_attn_prep(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                            float* q, float* gate, uint8_t* kv, int H, int HKV, int HD, int n_rot,
                            const int32_t* pos0, KvFmt f, float base, float eps, const int32_t* rdelta,
                            const int32_t* mtab, RowSel rs, const KvView* vw, int s0) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    __shared__ float gmax[2][256 / 16];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kv) kv = rs.kv[rs.slot[t]];
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    float v = i < HD ? buf[i] : 0.f;
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {   // (block-uniform)
        if (i < HD) {
            q[((size_t) t * H + head) * HD + i] = v;
            gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
        }
        return;
    }
    const int kh = head - H;
    const float vv = i < HD ? vx[((size_t) t * HKV + kh) * HD + i] : 0.f;
    uint8_t* rec = kv_ring(kv, f, pos);
    uint8_t* hrec = nullptr;   // the spill's host copy of the cell (written always: the authoritative one)
    if (vw) {
        const KvView& w = vw[rs.slot ? rs.slot[t] : s0];
        if (w.htab) hrec = kv_host(w, f, pos);
    }
    if (!f.q8 && !f.qdq) {
        if (i < HD) {
            uint8_t* const rr2[2] = {rec, hrec};
            for (uint8_t* r_ : rr2) {
                if (!r_) continue;
                ((float*) r_)[(size_t) kh * HD + i] = v;
                ((float*) (r_ + f.v))[(size_t) kh * HD + i] = vv;
            }
        }
        return;
    }
    // int8: each group's absmax (K in buf, V in sh), then the codes and the scales
    __syncthreads();   // (buf's normed values are read by the rotation above)
    buf[i] = i < HD ? fabsf(v) : 0.f;
    sh[i] = fabsf(vv);
    __syncthreads();
    const int GR = f.grp, G = HD / GR;
    if (i < 2 * G) {
        const float* a = i < G ? buf : sh;   // (K's scales unused under kf16)
        const int g = i % G;
        float mx = 0.f;
        for (int k = 0; k < GR; ++k) mx = fmaxf(mx, a[g * GR + k]);
        gmax[i / G][g] = mx / 127.f;
    }
    __syncthreads();
    const int g = i / GR;
    const float sk = i < HD ? gmax[0][g] : 0.f, sv = i < HD ? gmax[1][g] : 0.f;
    if (i < HD) {
        uint8_t* const rr2[2] = {rec, hrec};
            for (uint8_t* r_ : rr2) {
            if (!r_) continue;
            if (f.qdq) {   // (check) fp32 rows of the rounded values
                ((float*) r_)[(size_t) kh * HD + i] = (float) q8_code(v, sk) * sk;
                ((float*) (r_ + f.v))[(size_t) kh * HD + i] = (float) q8_code(vv, sv) * sv;
            } else {
                if (f.kf16) ((__half*) r_)[kh * HD + i] = __float2half(v);
                else ((int8_t*) r_)[kh * HD + i] = q8_code(v, sk);
                ((int8_t*) (r_ + f.v))[kh * HD + i] = q8_code(vv, sv);
                if (i % GR == 0) {
                    ((float*) (r_ + f.ks))[kh * G + g] = sk;
                    ((float*) (r_ + f.vs))[kh * G + g] = sv;
                }
            }
        }
    }
    if (!f.stats) return;
    // (check) read the row back through the readers' own path: every value within half a step of what was written,
    // and q . k by kv_qk against the plain sum over the values read back (a fixed q)
    __syncthreads();
    float* st = f.stats;   // (the launch points it at this layer's row)
    if (i < HD) {
        const float rk = kv_at(rec, f, 0, f.ks, kh, HD, i), rv = kv_at(rec, f, f.v, f.vs, kh, HD, i);
        atomic_max_pos(st + 0, sk > 0.f ? fabsf(rk - v) / sk : fabsf(rk - v) * 1e6f);   // K: worst error in steps
        atomic_max_pos(st + 1, sv > 0.f ? fabsf(rv - vv) / sv : fabsf(rv - vv) * 1e6f);   // V
        atomic_max_pos(st + 2, fabsf(v));
        atomic_max_pos(st + 3, fabsf(vv));
        buf[i] = __sinf(0.37f * (float) i + 0.1f * (float) kh);   // a fixed q
        sh[i] = buf[i] * rk;
    }
    __syncthreads();
    if (i == 0) {
        float ref = 0.f;
        for (int k = 0; k < HD; ++k) ref += sh[k];
        const float got = kv_qk(buf, rec, f, kh, HD);
        atomic_max_pos(st + 4, fabsf(got - ref) / fmaxf(1e-6f, fabsf(ref) + 1.f));   // kv_qk vs the read-back sum
    }
}

/// Split-K attention, one block per (chunk of 256 cells, query row): query row qi = t * H + h (t from t0) sees the
/// cells [0, *pos0 + t].  Writes the chunk's partial accumulator, max and sum; chunks past the query's cells write
/// nothing (the merge stops before them).  grid (n_chunk, n_rows), block 256, HD == 256.
__global__ void k_attn_part(const float* q, const uint8_t* kv, KvFmt f, const int32_t* pos0, int t0, int H,
                            int HKV, float scale, int n_chunk, float* pacc, float* pm, float* pl, RowSel rs) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (rs.kv) kv = rs.kv[rs.slot[t]];
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    __syncthreads();
    const int p = p0 + j;
    float s = -INFINITY;
    if (p < npos) s = kv_qk(qs, kv_ring(kv, f, p), f, kvh, HD) * scale;
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kChunkCells, npos - p0);
    float acc = 0.f;
    for (int k = 0; k < n; ++k) acc += sc[k] * kv_at(kv_ring(kv, f, p0 + k), f, f.v, f.vs, kvh, HD, j);
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}
/// The chunks merged, times sigmoid(gate): grid (n_rows), block HD.
__global__ void k_attn_merge(const float* pacc, const float* pm, const float* pl, const float* gate,
                             const int32_t* pos0, int t0, int H, int n_chunk, float* out, RowSel rs) {
    constexpr int HD = 256;
    const int row = blockIdx.x, t = t0 + row / H, h = row % H, d = threadIdx.x;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    const int nc = (npos + kChunkCells - 1) / kChunkCells;
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t o = (size_t) row * n_chunk + c;
        const float w = expf(pm[o] - M);
        num += w * pacc[o * HD + d];
        den += w * pl[o];
    }
    const size_t gi = ((size_t) t * H + h) * HD + d;
    out[gi] = num / den * sigm(gate[gi]);
}

/// The routed entries (T tokens x K picks, entry e = t * K + k) grouped per expert, on the device: one group per
/// expert used (ascending id), its blob address, its entries in entry order.  One block.
__global__ void k_group(const int32_t* ids, int n_ent, int K_, int n_expert, const uint8_t* blobs, unsigned long long blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                        int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) x * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// k_group for the hybrid mode: only the entries whose expert has a VRAM slot (slot_of[x] >= 0) are grouped, each
/// group's blob at blobs + slot * blob; the others are the CPU pool's (their rows come from k_merge_cpu).  One block.
__global__ void k_group_hy(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of,
                           const uint8_t* blobs, unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start,
                           int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) slot_of[x] * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            if (slot_of[ids[e]] < 0) continue;
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// The CPU pool's expert rows into the entries' rows: parts[e] = cpu[e] where miss[e].  grid (n_ent), block 256.
__global__ void k_merge_cpu(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}
/// The prompt attention's FP16 operands: cells [0, P) of each KV head's K / V (the cache's records) into compact
/// [kvh][P][HD] halves.  grid1(HKV * P * HD).
__global__ void k_kv_f16(const uint8_t* kv, KvFmt f, __half* k16, __half* v16, int P, int HD, int HKV) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int kvh = (int) (i / per), p = (int) ((i % per) / HD), d = (int) (i % HD);
    const uint8_t* rec = kv_ring(kv, f, p);
    k16[i] = __float2half(kv_at(rec, f, 0, f.ks, kvh, HD, d));
    v16[i] = __float2half(kv_at(rec, f, f.v, f.vs, kvh, HD, d));
}
/// The prompt's causal softmax: row (h, t) of S (ld floats, P cells) -> softmax(S * scale) over the cells
/// [0, pos0 + t], 0 past them, as FP16 probabilities (S16, the same row offsets, ld halves).  grid (T, H), block 256.
__global__ void k_attn_softmax16(const float* S, __half* S16, int ld, int T, int P, int pos0, float scale) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    const float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(row[p] * scale - mx);
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    for (int p = threadIdx.x; p < P; p += blockDim.x) out[p] = __float2half(p < n ? expf(row[p] * scale - mx) * inv : 0.f);
}
/// att *= sigmoid(gate) (the attention output gate), n values.
__global__ void k_gate_mul(float* att, const float* gate, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) att[i] *= sigm(gate[i]);
}

/// Picture rows over the embeddings of a chunk: x[r] = img[map[r]] for the rows with map[r] >= 0 (the rows of a picture's
/// <|image_pad|> cells).  grid (T), block 256.
__global__ void k_put_rows(float* x, const float* img, const int32_t* map, int n) {
    const int r = blockIdx.x;
    const int m = map[r];
    if (m < 0) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[(size_t) r * n + i] = img[(size_t) m * n + i];
}

/// The prompt's routed entries sorted by expert for MMQ: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row r
/// holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r].  The order inside an expert is the
/// atomics' (no output depends on it: every row's products are its own).  cnt / cur: n_expert ints of scratch.
__global__ void k_route_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void k_route_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
__global__ void k_route_scatter(const int32_t* ids, int n_ent, int K_, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_ent) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    dst[r] = e;
    src[r] = e / K_;
    inv[e] = r;   // entry e's sorted row: where its down product lands
}

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0];
        else { pv[blockIdx.x] = bv[0]; pi[blockIdx.x] = bi[0]; }
    }
}
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }
#include "q4_kernels.cuh"

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
/// logits rows [n][V] = [lo rows [n][v1] | hi rows [n][V - v1]] (the head split over two GPUs, joined).
__global__ void k_head_join(const float* lo, const float* hi, float* out, int v1, int V) {
    const int r = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
        out[(size_t) r * V + i] = i < v1 ? lo[(size_t) r * v1 + i] : hi[(size_t) r * (V - v1) + (i - v1)];
}
__global__ void k_sum_splits(const float* part, float* out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - fused_gdn_conv_l2's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write,
                                                  float* const* hist_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                  const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    __shared__ float part[4];
    if (hist_tab) {   // batch rows, grid y = group: group g's history is session slot_rows[g]'s; its rows are
                      // grow0[g] .. + gcnt[g] - 1 (one row at row g when there are no group arrays)
        const int g = blockIdx.y, r0 = grow0 ? grow0[g] : g;
        hist = hist_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        qkv += (size_t) r0 * C;
        h += (size_t) r0 * C;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    // TILE mode (a prompt chunk: grid y > 1, no batch tables): the tiles of kConvTile tokens run side by side.  A tile's history
    // is the three inputs before its first token (exactly the values the sequential loop carries); tile 0 reads the old history,
    // and, as the only writer, stores the new one: the last three of (old history, inputs).  The arithmetic per token is the same.
    int t_first = 0, t_end = T;
    const bool tiled = hist_tab == nullptr && gridDim.y > 1;
    if (tiled) {
        t_first = (int) blockIdx.y * kConvTile;
        t_end = min(T, t_first + kConvTile);
        if (t_first == 0 && write) {
            const float o0 = v0, o1 = v1, o2 = v2;
            const float old3[3] = {o0, o1, o2};
            for (int k = 0; k < 3; ++k) {
                const int idx = T - 3 + k;
                hist[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : old3[idx + 3];
            }
        }
        if (t_first > 0) {
            v0 = qkv[(size_t) (t_first - 3) * C + c];
            v1 = qkv[(size_t) (t_first - 2) * C + c];
            v2 = qkv[(size_t) (t_first - 1) * C + c];
        }
        if (t_first >= T) return;
    }
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = t_first; t < t_end; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write || tiled) return;   // a verify window: the history is commit()'s to move; tiles: tile 0 stored it
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The gated delta rule + SiLU-gated norm for T tokens in ONE launch (the prompt): fused_gdn_step_norm's kernel
/// (block = one V head, 128 columns x 4 row groups, state [row][head][col]) with its 32 state rows per thread kept in
/// registers across the tokens.  h (T, C) = q | k | v, gate / beta (T, HV), z / y (T, ZV).
__global__ void __launch_bounds__(512) k_gdn_seq(float* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write,
                                                 float* const* state_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                 const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr,
                                                 bool zsig = false) {
    constexpr int S = 128, RG = 4, RPG = 32;
    if (state_tab) {   // batch rows, grid y = group (see k_conv_seq)
        const int g = blockIdx.y, r = grow0 ? grow0[g] : g;
        state = state_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        h += (size_t) r * C;
        gate += (size_t) r * h_v;
        beta += (size_t) r * h_v;
        z += (size_t) r * h_v * S;
        if (y) y += (size_t) r * h_v * S;
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0 && y != nullptr) {   // (the commit runs without outputs)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * ZV + head * S + col];
            // Qwen3.5: SiLU(z); Qwen4 (zsig): sigmoid(z), llama.cpp qwen4exp's build_norm_gated
            y[(size_t) t * ZV + head * S + col] =
                oc * scale * gamma[col] * (zsig ? 1.0f / (1.0f + __expf(-zz)) : zz / (1.0f + __expf(-zz)));
        }
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;   // a verify window: the state is commit()'s to write
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, RG).
/// RG 8 (16 rows a thread): every block resident at once where 16 row groups would need two waves (Turing: 1024
/// threads an SM, 40 SMs hold 80 of the 128 blocks of 512).
constexpr int kGdnColGroups = 4;
template <int RG>
__global__ void __launch_bounds__(32 * RG) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                          const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RPG = S / RG;
    // two barriers per token (was three): sk / sq are double-buffered, and the output sum of token t is done after token t + 1's first
    // barrier, off the chain of the recurrence (red_o is read between that barrier and the next one, written after it)
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    // the next token's inputs are loaded while this one is computed (the loads were the head of every iteration)
    float nsk = 0.0f, nsq = 0.0f, nvv = 0.0f, ngate = 0.0f, nbeta = 0.0f;
    auto load = [&](int t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { nsk = ht[h_k * S + qh * S + tid]; nsq = ht[qh * S + tid]; }
        nvv = ht[2 * h_k * S + head * S + col];
        ngate = gate[(size_t) t * h_v + head];
        nbeta = beta[(size_t) t * h_v + head];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
        if (tid < S) { sk[par][tid] = nsk; sq[par][tid] = nsq; }
        const float vcur = nvv, gcur = ngate, bcur = nbeta;
        if (t + 1 < T) load(t + 1);
        __syncthreads();
        if (t > 0 && rg == 0) {   // token t - 1's output
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) (t - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
        const float g = __expf(gcur);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[par][rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (vcur - g * kv_col) * bcur;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[par][rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[par][rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
    }
    __syncthreads();
    if (T > 0 && rg == 0) {   // the last token's output
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
        o_raw[(size_t) (T - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// y = rms(o) * gamma * SiLU(z) (zsig: sigmoid(z)) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128) k_gdn_norm(const float* o_raw, const float* z, const float* gamma, float eps,
                                                  float* y, int h_v, bool zsig = false) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    float sq = oc * oc;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    const float zz = z[i];
    y[i] = oc * scale * gamma[threadIdx.x] * (zsig ? 1.0f / (1.0f + __expf(-zz)) : zz / (1.0f + __expf(-zz)));
}

// ------------------------------------------------------------------------------------------------ the model
struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks
    int type = -1;
    int n_in = 0, n_out = 0;
};

/// A projection the runtime driver applies: GGUF blocks on the native MMVQ / GEMM (m), or f32 (f: an F32 / F16 / BF16
/// tensor widened at load, as the small Qwen4 hyper-connection matrices may be stored).
struct Lin {
    Mat m;
    const float* f = nullptr;
    int n_in = 0, n_out = 0;
};

struct Layer {
    bool attn = false;
    // Qwen4 (q4): the hyper-connection mixers before the token mixer (a) and the FFN (f), the indexer, the dense FFN
    const float *hca_norm = nullptr, *hcf_norm = nullptr, *iq_norm = nullptr, *ik_norm = nullptr;
    Lin hca_down, hca_up, hca_inj, hcf_down, hcf_up, hcf_inj, iq, ik;
    // llama.cpp's merged forms (Unsloth's Qwen4 GGUFs): [hc down | inject] rows, and the GDN's [qkv | z] projection
    Lin hca_dinj, hcf_dinj;
    Mat qkvz;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *ssm_norm = nullptr;
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    K::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kMmqTail zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors (the mapped file stays open): place_experts builds the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    uint8_t* hblobs = nullptr;  // hybrid mode: every expert's blob in host memory, `stride` apart
    int n_slots = 0;            // hybrid mode: the experts resident in VRAM
};

struct Model {
    strata::core::ModelGeometry g;
    bool q4 = false;          // Qwen4 (qwen4exp) on this driver: hyper-connections, the QSA indexer, maybe dense
    bool gdn_zsig = false;    // the GDN output gate is sigmoid (Qwen4) instead of SiLU
    const float* hch_norm = nullptr;   // q4: the final mixer (the output norm)
    Lin hch_down, hch_up;
    int f32_out_max = 0;      // the widest f32 projection (f32mm's split-K scratch)
    // q4 PLE (llama.cpp qwen4exp build_ple): n-gram hash rows of a host-mapped table, a gated key / value, a dilated conv
    struct Ple {
        int layer = -1, ngram = 0, per_gram = 0, n_heads = 0, kern = 0, head_dim = 0, hist = 0;
        int64_t eos = 0, img = 0;
        std::vector<uint64_t> mult, offs, vocab;
        const uint8_t* table = nullptr;   // the mapped file's rows
        int ttype = -1;
        size_t trow = 0;                  // bytes per row
        bool gpu_dequant = false;         // the i-quant / BF16 rows dequantized on the device; else on the host
        bool host_ggml = false;           // the host dequantizes with ggml's to_float (any other GGUF type)
        Lin key, value;
        const float *nkey = nullptr, *nquery = nullptr, *nconv = nullptr, *conv = nullptr;   // conv [hc_dim][kern]
    } ple;
    int lin_in_max = 0;       // the widest input of a Lin (the activation images)
    // dense Qwen4 over several GPUs (--split-gpus N): layer l's weights and state on layer_dev[l]; the embedding on the
    // first, the head on the last
    int n_split = 1;
    std::vector<int> layer_dev;
    // a MoE over several GPUs: the split planner's inputs (main) - forced layer counts, the sessions and chunk the
    // engine buffers are sized for; peer[a][b]: a copy a -> b may go card to card (else through pinned host memory)
    std::vector<int> split_layers;
    int split_ctx = 32768, split_sess = 1, split_chunk = 2048;
    int64_t split_kv_res = 0;   // --kv-resident (the planner sizes the caches by it)
    // the split planner's fit (plan_split): what it gave up so that every expert sits in VRAM - the attention scores
    // buffer at 64 MB, the placement's reserve, the packed Q8_0 decode copies (no_packed: not made at load)
    bool split_chunk_forced = false, split_att_small = false, no_packed = false;
    int split_reserve_mib = 768;
    std::vector<std::vector<char>> peer;
    bool peer_ok(int a, int b) const {
        return a >= 0 && b >= 0 && (size_t) a < peer.size() && (size_t) b < peer[(size_t) a].size() && peer[(size_t) a][(size_t) b];
    }
    std::shared_ptr<strata::GgufModel> file;   // kept mapped: the experts are placed after the engine's buffers
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    // the packed Q8_0 decode copies (gguf weights, packed copy, bytes): given back when that lets every expert fit
    std::vector<std::tuple<const uint8_t*, uint8_t*, size_t>> packed;
    std::vector<int> packed_dev;   // the GPU each packed copy is on (a split gives back one card's)
    // the GGUF-native MTP block (blk.<n_layers>, loaded with --mtp): eh_proj over [enorm(e) | hnorm(h)], then an
    // attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    bool mtp_in_file = false;                       // q4: the model file carries blk.<n_layers> (nextn)
    std::shared_ptr<strata::GgufModel> mtp_file;    // q4: the MTP block's own GGUF (kept mapped: its experts)
    const float* mtp_hch_norm = nullptr;            // q4: the MTP block's head mixer
    Lin mtp_hch_down, mtp_hch_up;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    int64_t top_k = 8;
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    Mat head;
    Mat head_lo;              // SAGUARO_Q36_HEAD_SPLIT: the head's first head_v1 rows on the GPU before the last (a copy)
    int head_v1 = 0;
    const uint8_t* embd = nullptr;
    int embd_type = -1;
    size_t embd_row = 0;
    // the embedding the MTP block reads (a split: a copy on the last GPU, where the block runs; else embd)
    const uint8_t* embd_mtp = nullptr;
};

constexpr size_t kMmqTail = 4096;
/// The row tables MMQ reads by expert (ids: `ident`) are read a whole tile past an expert's rows: llama.cpp's
/// mul_mat_q loads ids_dst[col_low + jt*J + j] for every j < J (up to mmq_x = 128) before it checks the expert's row
/// count - its own ids come from a pool, so the excess lands in pool memory; ours were cudaMalloc'd to the exact count,
/// and past the last expert's rows that read could cross into an unmapped page (the layout crash: Qwen4 on a 10,12,11,7
/// split, a 1024-row chunk - which allocation sits at a page's end follows the layout).  The tables get 4096 entries
/// more.  SAGUARO_Q36_MMQ_PAD (a bit mask, default 4 = that): 1 = 1 MiB more zero tail after each layer's experts and the
/// streaming stages, 2 = the MMQ activations 4096 rows more, 4 = the row tables, 8 = the MMQ outputs (diagnostics).
int mmq_pad_mask() {
    static const int v = std::getenv("SAGUARO_Q36_MMQ_PAD") ? std::atoi(std::getenv("SAGUARO_Q36_MMQ_PAD")) : 4;
    return v;
}
size_t mmq_tail_alloc() { return kMmqTail + ((mmq_pad_mask() & 1) ? ((size_t) 1 << 20) : 0); }
int64_t mmq_pad_rows(int bit) { return (mmq_pad_mask() & bit) ? 4096 : 0; }
size_t gcd_sz(size_t a, size_t b) { return b ? gcd_sz(b, a % b) : a; }
size_t lcm_sz(size_t a, size_t b) { return a / gcd_sz(a, b) * b; }
size_t block_bytes(int type) {
    int be = 0, bb = 0;
    return strata::block_geometry((uint32_t) type, be, bb) ? (size_t) bb : 1;
}   // zeroed bytes after the last expert (MMQ reads a little past a matrix)

size_t row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE binary16 -> f32 by hand. __ushort_as_half is a __device__ intrinsic and
// upload_f32 runs on the host, so a CUDA toolkit older than 12.5 refuses the
// call; widen the bits here instead, the way bf16_to_f32 does.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 0x1f;
    const uint32_t mantissa = h & 0x3ff;
    uint32_t u;
    if (exponent == 0) {
        if (mantissa == 0) {
            u = sign;                                               // +-0
        } else {
            uint32_t m = mantissa, shift = 0;                        // subnormal: normalize it
            while ((m & 0x400) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t) (127 - 14 - shift) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        u = sign | 0x7f800000u | (mantissa << 13);                   // inf / nan
    } else {
        u = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// A tensor as f32 on the device (F32 as it is, BF16 / F16 widened).
float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t) t.elements());
    if (t.type == 0) std::memcpy(h.data(), src, h.size() * 4);
    else if (t.type == 30)
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 1)   // F16
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = f16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 8 && h.size() % 32 == 0) {
        // Q8_0 (the Q8_0 file stores ssm_alpha / ssm_beta so): blocks of an fp16 scale and 32 int8, widened here
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d = f16_to_f32((uint16_t) (q[0] | (q[1] << 8)));
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d * (float) (int8_t) q[2 + j];
        }
    } else {
        std::fprintf(stderr, "saguaro q36: %s is %s, expected F32, BF16, F16 or Q8_0\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

/// q4: the PLE layer's constants, table and weights (one PLE layer, as llama.cpp supports).
template <class F32N, class LIN>
bool load_ple(Model& m, const strata::GgufModel& gm, std::string& err, F32N& f32n, LIN& lin) {
    const auto& g = m.g;
    auto& P = m.ple;
    const auto& meta = gm.meta();
    auto num = [&](const char* k, int64_t dflt) -> int64_t {
        const strata::MetaValue* v = meta.get(std::string("qwen4exp.") + k);
        return v && v->is_num() ? (int64_t) v->u : dflt;
    };
    auto arr = [&](const char* k, std::vector<uint64_t>& out) {
        const strata::MetaValue* v = meta.get(std::string("qwen4exp.") + k);
        if (!v || v->type != strata::MetaType::ARRAY) return false;
        for (const strata::MetaValue& it : v->items) out.push_back(it.u);
        return true;
    };
    std::vector<uint64_t> layers;
    if (!arr("ple.layers", layers) || layers.size() != 1) {
        err = "qwen4exp.ple.layers must list one layer (as llama.cpp supports)";
        return false;
    }
    P.layer = (int) layers[0];
    P.ngram = (int) num("ple.ngram_size", 0);
    P.per_gram = (int) num("ple.heads_per_ngram", 0);
    P.kern = (int) num("ple.conv_kernel", 0);
    P.eos = num("ple.eos_token_id", 0);
    P.img = num("ple.image_token_id", P.eos);
    P.n_heads = (P.ngram - 1) * P.per_gram;
    P.hist = (P.kern - 1) * P.ngram;
    if (!arr("ple.layer_multipliers", P.mult) || !arr("ple.head_offsets", P.offs) || !arr("ple.head_vocab_sizes", P.vocab) ||
        P.ngram < 2 || P.per_gram < 1 || P.kern < 1 || P.hist > 64 || (int) P.mult.size() < P.ngram ||
        (int) P.offs.size() < P.n_heads || (int) P.vocab.size() < P.n_heads || P.layer < 0 || P.layer >= g.n_layers ||
        strata::core::is_qsa_layer(g, P.layer)) {
        err = "the PLE keys are incomplete or out of range (ngram, heads, conv kernel <= 64 history, the hash constants, a "
              "linear-attention layer)";
        return false;
    }
    for (int h = 0; h < P.n_heads; ++h)
        if (P.vocab[(size_t) h] == 0) { err = "a PLE head has an empty vocabulary"; return false; }
    size_t s = 0;
    const strata::TensorInfo* t = gm.find("per_layer_token_embd.weight", &s);
    if (!t || t->shape.size() != 2) { err = "per_layer_token_embd.weight is missing"; return false; }
    P.head_dim = (int) t->shape[0];
    P.ttype = (int) t->type;
    P.trow = row_bytes(P.ttype, P.head_dim);
    P.table = gm.shard(s).tensor_data(*t);
    const int64_t E = (int64_t) P.n_heads * P.head_dim;
    P.gpu_dequant = K::embed_type_supported(P.ttype) && P.trow > 0;
    bool host_ok = P.ttype == 0 || P.ttype == 1 || P.ttype == 8 || P.ttype == 30;
#if defined(SAGUARO_Q36_CPU_POOL)
    std::vector<float> probe((size_t) P.head_dim);   // any type ggml dequantizes (Unsloth's table: a K-quant)
    P.host_ggml = !host_ok && P.trow > 0 && strata::kernels::cpu::native_row_to_f32(P.ttype, P.table, probe.data(), P.head_dim);
    host_ok = host_ok || P.host_ggml;
#endif
    if (P.trow == 0 || (!P.gpu_dequant && !host_ok) || (P.gpu_dequant && E % 256)) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + " x " + std::to_string(P.head_dim) +
              ", which this driver does not read (an i-quant / BF16 with rows of whole blocks, or F32 / F16 / Q8_0)";
        return false;
    }
    for (int h = 0; h < P.n_heads; ++h)
        if (P.offs[(size_t) h] + P.vocab[(size_t) h] > t->shape[1]) { err = "a PLE head's rows run past the table"; return false; }
    const int64_t H = g.hc_dim();
    auto L = [&](const char* n) { return "blk." + std::to_string(P.layer) + "." + n; };
    P.key = lin(L("ple_key.weight"), E, H);
    P.value = lin(L("ple_value.weight"), E, g.n_embd);
    P.nkey = f32n(L("ple_norm_key.weight"), H);
    P.nquery = f32n(L("ple_norm_query.weight"), H);
    P.nconv = f32n(L("ple_norm_conv.weight"), H);
    P.conv = f32n(L("ple_conv1d.weight"), H * P.kern);
    std::fprintf(stderr, "saguaro q36: PLE on layer %d: n-grams 2..%d, %d hash heads (%d per n-gram) of %d (%s, %s dequant), "
                 "conv %d dilated %d\n", P.layer, P.ngram, P.n_heads, P.per_gram, P.head_dim, t->type_name(),
                 P.gpu_dequant ? "GPU" : "host", P.kern, P.ngram);
    return true;
}

/// The K / V cache in int8: Qwen4's default (SAGUARO_Q36_KV=f32 keeps fp32 rows, the reference; =int8 for Qwen3.6 too),
/// where the head widths come in whole groups of kv_group (SAGUARO_Q36_KV_GROUP=16 / 32 / 64) values a scale.
int kv_group_of() {
    const char* v = std::getenv("SAGUARO_Q36_KV_GROUP");
    const int g = v ? std::atoi(v) : 64;
    return g == 16 || g == 32 ? g : 64;
}
bool kv_fits_of(const Model& mm, int grp) {
    const auto& g = mm.g;
    return g.head_dim % grp == 0 && g.head_dim <= 256 && (!mm.q4 || (g.idx_key_dim % grp == 0 && g.idx_key_dim <= 1024));
}
bool kv_int8_of(const Model& mm) {
    const char* kvs = std::getenv("SAGUARO_Q36_KV");
    const bool want = kvs ? (std::string(kvs) == "int8" || std::string(kvs) == "k16") : mm.q4;
    return want && kv_fits_of(mm, kv_group_of());
}
/// One attention layer's record of a cell (16-byte aligned): f's offsets and formats; q8: int8 rows with their scales,
/// else fp32.  Needs only the geometry (the split planner sizes caches with it before the layers load).
long long kv_record(const Model& mm, bool q8, KvFmt& f) {
    const auto& g = mm.g;
    f.grp = kv_group_of();
    const long long HKV = g.n_head_kv, HD = g.head_dim, D = mm.q4 ? g.idx_key_dim : 0, G = HD / f.grp;
    f.q8 = q8 ? 1 : 0;
    const char* kvs = std::getenv("SAGUARO_Q36_KV");
    f.qdq = !q8 && kvs && std::string(kvs) == "f32q" && kv_fits_of(mm, f.grp);
    const char* ixs = std::getenv("SAGUARO_Q36_KV_IDX");
    f.ix8 = q8 && D > 0 && !(ixs && std::string(ixs) == "f32");
    long long end = 0;
    f.kf16 = q8 && kvs && std::string(kvs) == "k16";
    if (q8) {
        f.v = (int) (HKV * HD * (f.kf16 ? 2 : 1));
        f.ks = (int) (f.v + HKV * HD);
        f.vs = (int) (f.ks + HKV * G * 4);
        f.ix = (int) (f.vs + HKV * G * 4);
        f.ixs = (int) (f.ix + (f.ix8 ? D : D * 4));
        end = f.ixs + (f.ix8 ? (D / f.grp) * 4 : 0);
    } else {
        f.v = (int) (HKV * HD * 4);
        f.ix = (int) (2 * HKV * HD * 4);
        end = f.ix + D * 4;
    }
    return (end + 15) / 16 * 16;
}

/// Device d's memory bandwidth (GB/s) from a short timed device-to-device copy (read + write); 0 when it cannot run.
double card_gbps(int d) {
    CK(cudaSetDevice(d));
    const size_t n = (size_t) 128 << 20;
    void *a = nullptr, *b = nullptr;
    if (cudaMalloc(&a, n) != cudaSuccess || cudaMalloc(&b, n) != cudaSuccess) {
        (void) cudaGetLastError();
        if (a) CK(cudaFree(a));
        return 0.0;
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaMemcpy(b, a, n, cudaMemcpyDeviceToDevice));   // (warm)
    CK(cudaEventRecord(e0, 0));
    for (int i = 0; i < 4; ++i) CK(cudaMemcpyAsync(b, a, n, cudaMemcpyDeviceToDevice, 0));
    CK(cudaEventRecord(e1, 0));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaFree(a));
    CK(cudaFree(b));
    return ms > 0 ? 2.0 * 4.0 * (double) n / (ms * 1e-3) / 1e9 : 0.0;
}

/// A MoE over m.n_split GPUs: contiguous layer blocks (layer_dev), the first card's through the PLE layer (it embeds).
/// Matching cards (one name, one memory size): an even split.  Otherwise each card's bandwidth from a timed copy gives
/// its ms per layer of a decode token, and the blocks minimize the estimated time per token: every layer at its card's
/// speed, plus the CPU time of the share of a card's experts its free VRAM (less its layers' other weights, the
/// sessions' caches and the engine's buffers) cannot hold.  m.split_layers (--split-layers) forces the counts.
bool plan_split(Model& m, const strata::GgufModel& gm, std::string& err) {
    const auto& g = m.g;
    const int n = m.n_split, L = (int) g.n_layers;
    int first_min = 1;
    if (const strata::MetaValue* v = gm.meta().get("qwen4exp.ple.layers"); v && v->type == strata::MetaType::ARRAY)
        for (const strata::MetaValue& it : v->items) first_min = std::max(first_min, (int) it.u + 1);
    if (L < n || first_min + (n - 1) > L) {
        err = "--split-gpus " + std::to_string(n) + ": too few layers (" + std::to_string(L) + ") for that many GPUs";
        return false;
    }
    std::vector<int> cnt;
    if (!m.split_layers.empty()) {
        cnt = m.split_layers;
        int sum = 0;
        bool ok = (int) cnt.size() == n;
        for (int c : cnt) { ok = ok && c > 0; sum += c; }
        if (!ok || sum != L || cnt[0] < first_min) {
            err = "--split-layers wants " + std::to_string(n) + " positive counts adding up to " + std::to_string(L) +
                  ", the first at least " + std::to_string(first_min) + " (it holds the PLE layer)";
            return false;
        }
    }
    // per layer: the routed experts' bytes and the rest (a Q8_0 matrix twice: its packed decode copy)
    std::vector<double> ex((size_t) L, 0.0), rest2((size_t) L, 0.0), rest1((size_t) L, 0.0);   // (rest1: no packed copies)
    double embd = 0, head = 0;
    for (size_t s = 0; s < gm.size(); ++s)
        for (const strata::TensorInfo& t : gm.shard(s).tensors()) {
            const double b = (double) strata::tensor_payload_bytes(t);
            if (t.name.rfind("blk.", 0) == 0) {
                const int l = std::atoi(t.name.c_str() + 4);
                if (l < 0 || l >= L) continue;
                if (t.name.find("_exps.") != std::string::npos) ex[(size_t) l] += b;
                else {
                    rest2[(size_t) l] += (t.type == 8 && t.shape.size() >= 2) ? 2 * b : b;
                    rest1[(size_t) l] += b;
                }
            } else if (t.name == "token_embd.weight") {
                embd = b;
            } else if (t.name == "output.weight") {
                head = b;
            }
        }
    if (head == 0) head = embd;   // (tied: the head reads the embedding matrix, a copy on the last card)
    // --mtp: the MTP block (blk.<n_layers>, the model file's or its own GGUF's), its expert rows and an embedding copy
    // on the last card, beside the head
    double mtp = 0;
    if (m.has_mtp) {
        const strata::GgufModel& src = m.mtp_file ? *m.mtp_file : gm;
        const std::string pre = "blk." + std::to_string(L) + ".";
        for (size_t s = 0; s < src.size(); ++s)
            for (const strata::TensorInfo& t : src.shard(s).tensors())
                if (t.name.rfind(pre, 0) == 0) {
                    const double b = (double) strata::tensor_payload_bytes(t);
                    mtp += (t.type == 8 && t.shape.size() == 2) ? 2 * b : b;
                }
        if (std::getenv("SAGUARO_Q36_MTP_EMBD_VRAM")) mtp += embd;   // (else its token rows stay in pinned host memory)
        mtp += 64.0 * 1048576.0;   // (its buffers: seeds, logits, the batch drafting's rows)
    }
    const double ctx = m.split_ctx, ns = std::max(1, m.split_sess);
    // the K / V the engines keep VRAM for (Engine::init's kv_hold): a layer's record + its pooled key share a cell, for
    // the context up to 35 % of a card (SAGUARO_Q36_KV_HOLD cells; the spill: the ring's cells + every cell's pooled key),
    // all sessions together - spread over the attention layers
    KvFmt kf;
    const double rec = (double) kv_record(m, kv_int8_of(m), kf), pshare = (double) g.idx_key_dim * 4 / (double) g.idx_block;
    int n_att = 0;
    for (int l = 0; l < L; ++l) n_att += strata::core::is_qsa_layer(g, l) ? 1 : 0;
    size_t card0 = 0;
    {
        cudaDeviceProp pr{};
        CK(cudaGetDeviceProperties(&pr, 0));
        card0 = pr.totalGlobalMem;
    }
    const bool spill = m.split_kv_res > 0 && m.split_kv_res < (int64_t) ctx;
    const char* hv = std::getenv("SAGUARO_Q36_KV_HOLD");
    const double per_card_att = std::max(1.0, (double) n_att / n);
    const double hold = hv ? (double) std::max<long long>(0, std::atoll(hv))
                           : std::min(ctx, 0.35 * (double) card0 / (per_card_att * (rec + pshare)));
    auto sess_bytes = [&](int l) {   // a layer's caches / state, all sessions
        if (strata::core::is_qsa_layer(g, l))
            return spill ? (double) m.split_kv_res * rec + ctx * pshare : hold * (rec + pshare);
        return ns * ((double) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 +
                     (double) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4);
    };
    // the engine's buffers on every card (the chunk's activations, the prompt attention's FP16 K / V - Qwen4: the
    // selection's width - the scores) and the reserve, as the one-card chunk rule measures them
    const double k16c = std::min(ctx, (double) (g.idx_top_k + g.idx_block - 1));
    // (SAGUARO_Q36_SPLIT_ENGINE_MIB: a card's buffers at a 512 chunk with the full scores buffer; _TOKEN_KIB: a chunk
    // token's; _FIRST_MIB: the first card's more (the PLE layer, its scratch, the load's own) - the VRAM ledger on 2 / 4 T4s
    // (SAGUARO_Q36_VRAM_LEDGER=1): ~1940 MiB of buffers at 2048, ~1240 of them by the chunk; the first card +404)
    auto env_f = [](const char* k, double d) { const char* v = std::getenv(k); return v ? std::atof(v) : d; };
    const double eng_base = env_f("SAGUARO_Q36_SPLIT_ENGINE_MIB", 1050.0) * 1048576.0;
    const double eng_tok = env_f("SAGUARO_Q36_SPLIT_TOKEN_KIB", 620.0) * 1024.0;
    const double first_more = env_f("SAGUARO_Q36_SPLIT_FIRST_MIB", 404.0) * 1048576.0;
    double engine = 0;
    const std::vector<double>* restp = &rest2;
    auto set_level = [&](int chunk, bool att_small) {
        engine = eng_base + (double) std::max(0, chunk - 512) * eng_tok + (double) g.n_head_kv * g.head_dim * 4 * k16c -
                 (att_small ? (double) ((64 - 16) << 20) * 6 : 0.0);   // (att_s 4 B + att_p16 2 B a float)
    };
    set_level(m.split_chunk, false);
    const std::vector<double>& rest = rest1;   // (the speed model's bytes: one copy of each matrix is read)
    std::vector<std::string> names((size_t) n);
    std::vector<size_t> total((size_t) n);
    std::vector<double> fr((size_t) n), bw((size_t) n, 0.0);
    bool same = true;
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp pr{};
        CK(cudaGetDeviceProperties(&pr, d));
        names[(size_t) d] = pr.name;
        total[(size_t) d] = pr.totalGlobalMem;
        CK(cudaSetDevice(d));
        size_t f = 0, t = 0;
        CK(cudaMemGetInfo(&f, &t));
        fr[(size_t) d] = (double) f;
        same = same && names[(size_t) d] == names[0] && total[(size_t) d] == total[0];
    }
    for (int d = 0; d < n; ++d) bw[(size_t) d] = same ? 0.0 : card_gbps(d);
    double bw_max = 0;
    for (double b : bw) bw_max = std::max(bw_max, b);
    for (double& b : bw) b = b > 0 ? b : (bw_max > 0 ? bw_max : 300.0);   // (same cards: any one figure)
    double cpu_gbs = 12.0;   // the CPU pool's expert rate (GB/s of expert weights read): a share spilled to it costs this
    if (const char* e = std::getenv("SAGUARO_Q36_SPLIT_CPU_GBS")) cpu_gbs = std::max(0.5, std::atof(e));
    const double share = (double) m.top_k / (double) std::max<int64_t>(1, g.n_expert);
    // (a decode layer's fixed time past its bytes - its ~40 small kernels; 4 T4: ~0.37 ms a layer a row against ~0.22 of
    // bytes; SAGUARO_Q36_SPLIT_LAYER_MS)
    const double layer_ms = env_f("SAGUARO_Q36_SPLIT_LAYER_MS", 0.15);
    auto act = [&](int l) { return 0.75 * rest[(size_t) l] + share * ex[(size_t) l]; };   // bytes a decode token reads
    auto fixed = [&](int d) { return (d == 0 ? embd + first_more : 0.0) + (d == n - 1 ? head + mtp : 0.0); };
    // (the placement keeps 768 MiB back on every card - 256 at a fit level - and a zeroed tail after each layer's experts)
    double place_reserve = 768.0 * 1048576.0;
    auto vram_frac = [&](int d, int a, int b) {   // the share of [a, b)'s experts card d holds
        double e = 0, r = fr[(size_t) d] - engine - fixed(d) - place_reserve;
        for (int l = a; l < b; ++l) { e += ex[(size_t) l] + (double) kMmqTail; r -= (*restp)[(size_t) l] + sess_bytes(l); }
        return e <= 0 ? 1.0 : std::max(0.0, std::min(1.0, r / e));
    };
    auto cost = [&](int d, int a, int b) {   // ms of one decode token over [a, b) on card d
        double gpu = 0, cpu = 0;
        for (int l = a; l < b; ++l) {
            gpu += act(l) / (bw[(size_t) d] * 1e6) + layer_ms;
            cpu += share * ex[(size_t) l] / (cpu_gbs * 1e6);
        }
        return gpu + (1.0 - vram_frac(d, a, b)) * cpu;
    };
    auto plan_cost = [&](const std::vector<int>& c) {
        double s = 0;
        for (int d = 0, a = 0; d < n; a += c[(size_t) d], ++d) s += cost(d, a, a + c[(size_t) d]);
        return s;
    };
    std::vector<int> even((size_t) n, 0);
    for (int l = 0; l < L; ++l) ++even[(size_t) (l * n / L)];
    if (even[0] < first_min) {   // (only with very few layers per card)
        const int need = first_min - even[0];
        even[0] = first_min;
        for (int d = n - 1, k = need; d > 0 && k > 0; --d) {
            const int t = std::min(k, even[(size_t) d] - 1);
            even[(size_t) d] -= t;
            k -= t;
        }
    }
    std::string why;
    const std::vector<int> forced = cnt;
    // several conversations (--batch: the pipelined windows run the GPUs side by side) - the busiest GPU sets the pace, so
    // the plan minimizes the slowest card's time a window, the last one's head (and the first one's PLE) counted:
    // the last card takes fewer layers.  One conversation: the GPUs take turns, the sum is what counts (any split).
    // SAGUARO_Q36_SPLIT_BALANCE=1 (off by default: 4 T4, 2 lanes, batch 4 - 10,10,10,10 1.36x, 11,11,11,7 1.37x,
    // 11,12,12,5 1.38x; not worth a layout the even one does not have)
    const char* bv = std::getenv("SAGUARO_Q36_SPLIT_BALANCE");
    const bool balance = m.split_sess > 1 && bv && std::atoi(bv) != 0;
    auto extra = [&](int d) {   // ms a window of the card's other work: the last one's head, the first one's PLE layer
        return (d == n - 1 ? head / (bw[(size_t) d] * 1e6) : 0.0) + (d == 0 ? env_f("SAGUARO_Q36_SPLIT_FIRST_MS", 0.3) : 0.0);
    };
    auto plan = [&]() {
    cnt = forced;
    if (!cnt.empty()) {
        why = "as --split-layers says";
    } else if (same && mtp == 0 && !balance) {
        cnt = even;
        why = "matching cards: an even split";
    } else {   // (matching cards with the MTP block on the last: even unless its VRAM there would cost experts)
        // best[k][j]: the least cost of layers [0, j) on cards [0, k); the last block's start in from[k][j]
        const double inf = 1e300;
        std::vector<std::vector<double>> best((size_t) n + 1, std::vector<double>((size_t) L + 1, inf));
        std::vector<std::vector<int>> from((size_t) n + 1, std::vector<int>((size_t) L + 1, -1));
        best[0][0] = 0;
        std::vector<std::vector<double>> bsum((size_t) n + 1, std::vector<double>((size_t) L + 1, 0.0));
        for (int k = 1; k <= n; ++k)
            for (int j = k; j <= L; ++j)
                for (int i = k - 1; i < j; ++i) {
                    if (best[(size_t) k - 1][(size_t) i] >= inf || (k == 1 && j < first_min)) continue;
                    const double dev = (double) (j - i) - (double) L / n;
                    const double ck = cost(k - 1, i, j);
                    if (!balance) {
                        const double c = best[(size_t) k - 1][(size_t) i] + ck + 1e-9 * dev * dev;
                        if (c < best[(size_t) k][(size_t) j]) { best[(size_t) k][(size_t) j] = c; from[(size_t) k][(size_t) j] = i; }
                        continue;
                    }
                    // the slowest card first, then the sum (the spill's CPU time is in both)
                    const double c = std::max(best[(size_t) k - 1][(size_t) i], ck + extra(k - 1));
                    const double sm = bsum[(size_t) k - 1][(size_t) i] + ck;
                    if (c < best[(size_t) k][(size_t) j] - 1e-9 ||
                        (c < best[(size_t) k][(size_t) j] + 1e-9 && sm < bsum[(size_t) k][(size_t) j])) {
                        best[(size_t) k][(size_t) j] = c;
                        bsum[(size_t) k][(size_t) j] = sm;
                        from[(size_t) k][(size_t) j] = i;
                    }
                }
        cnt.assign((size_t) n, 0);
        for (int k = n, j = L; k > 0; --k) {
            const int i = from[(size_t) k][(size_t) j];
            cnt[(size_t) k - 1] = j - i;
            j = i;
        }
        char b[320];
        std::snprintf(b, sizeof b, "by card speed and free VRAM%s%s: about %.1f ms of a decode token (an even split: %.1f)",
                      mtp > 0 ? (" (the MTP block's " + std::to_string((int) (mtp / 1048576)) + " MiB on the last)").c_str() : "",
                      balance ? ", the slowest card's time a window balanced (several conversations run side by side; the "
                                "last card's head counted)" : "",
                      plan_cost(cnt), plan_cost(even));
        why = b;
    }
    };
    // the fit: the first level at which every card holds all its layers' experts (and the MTP block's) - each level gives
    // up a little more: the scores buffer at 64 MB and a 256 MiB reserve, a 1024-token prompt chunk, the packed Q8_0
    // decode copies, a 512 chunk.  None fits: the first level (the CPU pool computes what VRAM does not hold).
    // SAGUARO_Q36_SPLIT_FIT=0: the first level only.
    struct Lv { const char* what; int chunk; bool att_small, small_res, no_packed; };
    const int c0 = m.split_chunk;
    std::vector<Lv> lvs = {{"", c0, false, false, false}};
    if (!(std::getenv("SAGUARO_Q36_SPLIT_FIT") && std::atoi(std::getenv("SAGUARO_Q36_SPLIT_FIT")) == 0)) {
        lvs.push_back({"the attention scores buffer at 64 MB, a 256 MiB reserve", c0, true, true, false});
        if (!m.split_chunk_forced && c0 > 2048) lvs.push_back({"+ a 2048-token prompt chunk", 2048, true, true, false});
        if (!m.split_chunk_forced && c0 > 1024) lvs.push_back({"+ a 1024-token prompt chunk", 1024, true, true, false});
        if (std::getenv("SAGUARO_Q36_KEEP_PACKED") == nullptr)
            lvs.push_back({"+ no packed Q8_0 decode copies", m.split_chunk_forced ? c0 : std::min(c0, 1024), true, true, true});
        if (!m.split_chunk_forced && c0 > 512) lvs.push_back({"+ a 512-token prompt chunk", 512, true, true, true});
    }
    auto fits = [&]() {
        for (int d = 0, a = 0; d < n; a += cnt[(size_t) d], ++d)
            if (vram_frac(d, a, a + cnt[(size_t) d]) < 1.0) return false;
        return true;
    };
    size_t chosen = 0;
    for (size_t k = 0; k < lvs.size(); ++k) {
        set_level(lvs[k].chunk, lvs[k].att_small);
        place_reserve = (lvs[k].small_res ? 256.0 : 768.0) * 1048576.0;
        restp = lvs[k].no_packed ? &rest1 : &rest2;
        plan();
        if (fits()) { chosen = k; break; }
        if (k + 1 == lvs.size()) chosen = (size_t) -1;
    }
    if (chosen == (size_t) -1) {   // (none fits: the first level)
        chosen = 0;
        set_level(lvs[0].chunk, false);
        place_reserve = 768.0 * 1048576.0;
        restp = &rest2;
        plan();
    }
    const Lv& pick = lvs[chosen];
    m.split_chunk = pick.chunk;
    m.split_att_small = pick.att_small;
    m.split_reserve_mib = pick.small_res ? 256 : 768;
    m.no_packed = pick.no_packed;
    if (chosen > 0)
        std::fprintf(stderr, "saguaro q36: split fit: every expert in VRAM with %s%s\n", pick.what,
                     pick.no_packed ? " (the decode reads the GGUF's Q8_0 layout: the same outputs, a little slower)" : "");
    else if (!fits())
        std::fprintf(stderr, "saguaro q36: split fit: not every expert fits in VRAM even with every buffer shrunk: the CPU "
                     "pool computes the rest\n");
    m.layer_dev.assign((size_t) L, 0);
    for (int d = 0, a = 0; d < n; a += cnt[(size_t) d], ++d) {
        for (int l = a; l < a + cnt[(size_t) d]; ++l) m.layer_dev[(size_t) l] = d;
        std::fprintf(stderr, "saguaro q36: split GPU %d (%s, %.1f GiB free%s): layers %d .. %d (%d), about %.3f ms a layer of "
                     "a decode token, about %.0f%% of their experts in VRAM\n", d, names[(size_t) d].c_str(),
                     fr[(size_t) d] / (1 << 30), same ? "" : (", " + std::to_string((int) bw[(size_t) d]) + " GB/s timed").c_str(),
                     a, a + cnt[(size_t) d] - 1, cnt[(size_t) d], cost(d, a, a + cnt[(size_t) d]) / cnt[(size_t) d], 100.0 * vram_frac(d, a, a + cnt[(size_t) d]));
    }
    std::fprintf(stderr, "saguaro q36: split over %d GPUs: %s\n", n, why.c_str());
    CK(cudaSetDevice(0));
    return true;
}

bool load(const std::string& path, Model& m, std::string& err, bool want_mtp, const std::string& mtp_path = {}) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    size_t checked = 0;
    if (strata::model_family(gm.meta()) == strata::ModelFamily::Qwen4Exp) {
        // Qwen4 at a size the compiled Flash-Next engine is not built for (core/geometry_table.hpp)
        const strata::core::GeometryChoice c = strata::core::choose_geometry_for(gm.meta(), m.g, m.top_k);
        if (c.path != strata::core::GeometryPath::Runtime) {
            err = c.why.empty() ? "this Qwen4 file matches the compiled Flash-Next engine (run it there, or set "
                                  "SAGUARO_QWEN4_PATH=runtime)" : c.why;
            return false;
        }
        m.q4 = true;
        const char* gz = std::getenv("SAGUARO_QWEN4_GDN_GATE");   // the HF config's output_gate_type, if it says silu
        m.gdn_zsig = !(gz && std::string(gz) == "silu");
        std::fprintf(stderr, "saguaro q36: Qwen4 (%s) on the runtime driver: %s; GDN output gate %s\n",
                     c.row ? c.row->name : "a shape not in the table", strata::core::describe_geometry(m.g, m.top_k).c_str(),
                     m.gdn_zsig ? "sigmoid" : "SiLU");
        // the layout table, said and not fatal (the loader checks element counts: llama.cpp reshapes the norms)
        if (std::string lerr; !strata::core::check_gguf_layout(gm, m.g, lerr, &checked))
            std::fprintf(stderr, "saguaro q36: note: %s (the loader checks sizes instead)\n", lerr.c_str());
        if (const strata::MetaValue* v = gm.meta().get("qwen4exp.nextn_predict_layers"); v && v->is_num() && v->u > 0)
            m.mtp_in_file = true;   // (blk.<n_layers>: loaded only when drafting is asked for)
    } else {
        if (!strata::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) return false;
        if (m.g.family != strata::ModelFamily::Qwen35Moe) {
            err = "saguaro q36 runs Qwen3.6-35B-A3B (qwen35moe) and Qwen4 (qwen4exp) files";
            return false;
        }
        if (!strata::core::check_gguf_layout(gm, m.g, err, &checked)) return false;
    }
    const auto& g = m.g;
    if (const std::string why = strata::core::runtime_geometry_unsupported(g, m.top_k); !why.empty()) {
        err = why;
        return false;
    }
    const std::string p = std::string(strata::model_family_arch(g.family)) + ".";
    if (const strata::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    uint64_t bytes = 0;
    const strata::GgufModel* src = &gm;   // the file a tensor is read from (the main one, or the MTP GGUF)
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = src->find(name, &s);
        if (!t) {
            std::fprintf(stderr, "saguaro q36: missing %s\n", name.c_str());
            std::exit(1);
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        bytes += t->elements() * 4;
        return upload_f32(*t, src->shard(s).tensor_data(*t));
    };
    auto mat = [&](const std::string& name) -> Mat {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "saguaro q36: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            std::exit(1);
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, src->shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        // SAGUARO_Q8_PACKED (on by default here): the lossless qs / d plane copy the Q8_0 decode kernels read instead,
        // bitwise the same outputs
        if (w.type == 8 && !m.no_packed && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, w.n_out)) {
            std::vector<uint8_t> packed(nb);
            K::native_q8_0_pack_host(src->shard(s).tensor_data(*t), packed.data(), w.n_in, w.n_out);
            uint8_t* pd = nullptr;
            CK(cudaMalloc(&pd, nb));
            CK(cudaMemcpy(pd, packed.data(), nb, cudaMemcpyHostToDevice));
            K::native_q8_0_packed_register(d, pd, w.n_in, w.n_out);
            m.packed.emplace_back(d, pd, (size_t) nb);
            int dv = 0;
            CK(cudaGetDevice(&dv));
            m.packed_dev.push_back(dv);
            bytes += nb;
        }
        return w;
    };
    // q4: a tensor of `n` elements as f32 (the layout is checked by element count: llama.cpp reshapes the norms)
    auto f32n = [&](const std::string& name, int64_t n) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        if ((int64_t) t->elements() != n) {
            std::fprintf(stderr, "saguaro q36: %s has %lld elements, the geometry wants %lld\n", name.c_str(),
                         (long long) t->elements(), (long long) n);
            std::exit(1);
        }
        bytes += t->elements() * 4;
        return upload_f32(*t, src->shard(s).tensor_data(*t));
    };
    auto lin = [&](const std::string& name, int64_t n_in, int64_t n_out) -> Lin {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        Lin r;
        r.n_in = (int) n_in;
        r.n_out = (int) n_out;
        m.lin_in_max = std::max(m.lin_in_max, r.n_in);
        if (t->shape.size() < 2 || (int64_t) t->shape[0] != n_in || (int64_t) t->elements() != n_in * n_out) {
            std::fprintf(stderr, "saguaro q36: %s is not [%lld, %lld]\n", name.c_str(), (long long) n_in, (long long) n_out);
            std::exit(1);
        }
        if (t->type == 0 || t->type == 1 || t->type == 30) {   // F32 / F16 / BF16: the f32 product
            r.f = f32n(name, n_in * n_out);
            m.f32_out_max = std::max(m.f32_out_max, r.n_out);
        } else {
            r.m = mat(name);
        }
        return r;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--mtp): the VRAM it takes is then the same
    // either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on --mtp
    // (a split: only with --mtp - the block, its K/V and an embedding copy go on the last GPU, beside the head)
    m.has_mtp = g.n_mtp_layers > 0 && m.n_split == 1;
    if (m.q4 && want_mtp) {
        // Qwen4: the MTP block from its own GGUF (Unsloth's mtp-*.gguf) or the model file's blk.<n_layers>, only when drafting
        if (!mtp_path.empty()) {
            m.mtp_file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(mtp_path));
            const strata::GgufFile& mm = m.mtp_file->meta();
            auto same = [&](const char* k, int64_t want) {
                const strata::MetaValue* v = mm.get(std::string("qwen4exp.") + k);
                return v && v->is_num() && (int64_t) v->u == want;
            };
            if (!same("embedding_length", g.n_embd) || !same("expert_count", g.n_expert) ||
                !m.mtp_file->find("blk." + std::to_string(g.n_layers) + ".nextn.eh_proj.weight")) {
                err = mtp_path + ": not this model's MTP block (blk." + std::to_string(g.n_layers) + ".nextn.*, hidden " +
                      std::to_string(g.n_embd) + ", " + std::to_string(g.n_expert) + " experts)";
                return false;
            }
            m.has_mtp = true;
        } else if (m.mtp_in_file) {
            m.has_mtp = true;
        } else {
            std::fprintf(stderr, "saguaro q36: --mtp: this file has no MTP block - give its MTP GGUF with --mtp-gguf\n");
        }
    }
    if (m.n_split > 1) {
        if (!m.q4 || (g.is_dense() && g.n_ple_layers > 0)) {
            err = "--split-gpus takes a Qwen4: a MoE, or a dense one without PLE";
            return false;
        }
        if (g.is_dense()) {
            m.layer_dev.resize((size_t) g.n_layers);
            for (int64_t l = 0; l < g.n_layers; ++l) m.layer_dev[(size_t) l] = (int) (l * m.n_split / g.n_layers);
        } else if (!plan_split(m, gm, err)) {
            return false;
        }
    }
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool is_mtp = l == g.n_layers;
        vram().take("weights: layers' dense parts (attention / GDN, mixers, router, shared expert; + packed Q8_0)");
        if (is_mtp && m.mtp_file) src = m.mtp_file.get();
        if (m.n_split > 1) CK(cudaSetDevice(is_mtp ? m.n_split - 1 : m.layer_dev[(size_t) l]));
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        y.attn = is_mtp || strata::core::is_qsa_layer(g, l);
        if (m.q4) {
            const int64_t H = g.hc_dim();
            y.hca_norm = f32n(L(l, "hc_attn_norm.weight"), H);
            if (src->find(L(l, "hc_attn_down_inject.weight")))   // merged: the down rows, then the inject rows
                y.hca_dinj = lin(L(l, "hc_attn_down_inject.weight"), H, g.hc_lr + g.hc);
            else {
                y.hca_down = lin(L(l, "hc_attn_down.weight"), H, g.hc_lr);
                y.hca_inj = lin(L(l, "hc_attn_inject.weight"), H, g.hc);
            }
            y.hca_up = lin(L(l, "hc_attn_up.weight"), g.hc_lr, H);
            y.hcf_norm = f32n(L(l, "hc_ffn_norm.weight"), H);
            if (src->find(L(l, "hc_ffn_down_inject.weight")))
                y.hcf_dinj = lin(L(l, "hc_ffn_down_inject.weight"), H, g.hc_lr + g.hc);
            else {
                y.hcf_down = lin(L(l, "hc_ffn_down.weight"), H, g.hc_lr);
                y.hcf_inj = lin(L(l, "hc_ffn_inject.weight"), H, g.hc);
            }
            y.hcf_up = lin(L(l, "hc_ffn_up.weight"), g.hc_lr, H);
        } else {
            y.attn_norm = f32(L(l, "attn_norm.weight"));
            y.post_norm = f32(L(l, "post_attention_norm.weight"));
        }
        if (!y.attn) {
            if (m.q4 && src->find(L(l, "attn_qkv_gate.weight"))) y.qkvz = mat(L(l, "attn_qkv_gate.weight"));   // [qkv | z]
            else {
                y.qkv = mat(L(l, "attn_qkv.weight"));
                y.zg = mat(L(l, "attn_gate.weight"));
            }
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            if (m.q4 && src->find(L(l, "ssm_beta_alpha.weight"))) {   // merged: the beta rows, then the alpha rows
                const float* ba = f32n(L(l, "ssm_beta_alpha.weight"), 2 * g.ssm_v_heads * g.n_embd);
                y.beta = ba;
                y.alpha = ba + (size_t) g.ssm_v_heads * g.n_embd;
            } else {
                y.alpha = f32(L(l, "ssm_alpha.weight"));
                y.beta = f32(L(l, "ssm_beta.weight"));
            }
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
            if (m.q4) {
                y.iq = lin(L(l, "indexer.q_proj.weight"), g.n_embd, g.idx_q_heads * g.idx_key_dim);
                y.ik = lin(L(l, "indexer.k_proj.weight"), g.n_embd, g.idx_key_dim);
                y.iq_norm = f32n(L(l, "indexer.q_norm.weight"), g.idx_key_dim);
                y.ik_norm = f32n(L(l, "indexer.k_norm.weight"), g.idx_key_dim);
            }
        }
        if (g.is_dense()) {   // Qwen4 dense: the SwiGLU FFN in the shared expert's slots (no gate, no router)
            y.sh_gate = mat(L(l, "ffn_gate.weight"));
            y.sh_up = mat(L(l, "ffn_up.weight"));
            y.sh_down = mat(L(l, "ffn_down.weight"));
            continue;
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        CK(cudaMalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const strata::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (tg->type != tu->type) {
            err = L(l, "ffn_gate_exps / ffn_up_exps differ in type");
            return false;
        }
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tg->type_name() + "/" + td->type_name() + ", which the native expert kernels " +
                  "do not take (build with -DSAGUARO_Q6K_EXPERTS=ON for Q6_K)";
            return false;
        }
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = src->shard(sg).tensor_data(*tg);
        y.src_u = src->shard(su).tensor_data(*tu);
        y.src_d = src->shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
    }
    vram().take(m.has_mtp ? "weights: MTP block's dense part" : "weights: layers' dense parts (attention / GDN, mixers, router, shared expert; + packed Q8_0)");
    if (m.has_mtp && m.n_split > 1) CK(cudaSetDevice(m.n_split - 1));   // (the block's other weights there too)
    if (m.has_mtp && m.q4) {   // (src: still the file the MTP block came from)
        // llama.cpp master graph_mtp: eh_proj over [enorm(e) ; hnorm_s(h)] per stream, the block, its own head mixer
        const int64_t l = g.n_layers, H = g.hc_dim();
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32n(L(l, "nextn.enorm.weight"), g.n_embd);
        m.mtp_hnorm = f32n(L(l, "nextn.hnorm.weight"), H);
        m.mtp_hch_norm = f32n(L(l, "nextn.hc_head_norm.weight"), H);
        m.mtp_hch_down = lin(L(l, "nextn.hc_head_down.weight"), H, g.hc_lr);
        m.mtp_hch_up = lin(L(l, "nextn.hc_head_up.weight"), g.hc_lr, H);
        std::fprintf(stderr, "saguaro q36: Qwen4 MTP block loaded from %s\n", m.mtp_file ? mtp_path.c_str() : "the model file");
        src = &gm;
    } else if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));
        m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"));
    }
    vram().take("weights: MTP block's dense part");
    if (m.n_split > 1) CK(cudaSetDevice(0));   // the PLE layer's weights beside the embedding (plan_split keeps it there)
    if (m.q4 && g.n_ple_layers > 0 && !load_ple(m, gm, err, f32n, lin)) return false;
    vram().take("weights: PLE layer");
    if (m.n_split > 1 && m.ple.layer >= 0 && m.layer_dev[(size_t) m.ple.layer] != 0) {
        err = "the PLE layer must be on the first GPU of a split";
        return false;
    }
    if (m.n_split > 1) CK(cudaSetDevice(m.n_split - 1));   // the head on the last GPU
    if (m.q4) {   // the final mixer is the output norm; an untied head or the embedding (tied)
        const int64_t H = g.hc_dim();
        m.hch_norm = f32n("output_hc_norm.weight", H);
        m.hch_down = lin("output_hc_down.weight", H, g.hc_lr);
        m.hch_up = lin("output_hc_up.weight", g.hc_lr, H);
        m.head = mat(gm.find("output.weight") ? "output.weight" : "token_embd.weight");
        // the head split (a split, P2P between the last two GPUs; on by default - 4 T4: solo +4.5 %, batch 4 in 4 lanes
        // +19 %): the GPU before the last computes the head's first f of the rows beside the last one's rest (a copy of
        // them there; the last keeps the whole head for drafts).  SAGUARO_Q36_HEAD_SPLIT unset or empty: f = 0.5; 0: off;
        // a fraction in (0, 1): that f
        const char* hv = std::getenv("SAGUARO_Q36_HEAD_SPLIT");
        const double hf = (hv == nullptr || *hv == 0) ? 0.5 : std::atof(hv);
        if (hf > 0 && hf < 1 && m.n_split > 1 && m.peer_ok(m.n_split - 2, m.n_split - 1) && m.peer_ok(m.n_split - 1, m.n_split - 2)) {
            const double f = hf;
            const int V = (int) m.head.n_out;
            const int v1 = (int) ((int64_t) (V * f) / 256 * 256);
            const size_t rb = row_bytes(m.head.type, m.head.n_in);
            if (v1 > 0 && v1 < V && rb > 0 && (rb * (size_t) v1) % 16 == 0) {
                size_t s = 0;
                const strata::TensorInfo* t = find(gm.find("output.weight") ? "output.weight" : "token_embd.weight", s);
                CK(cudaSetDevice(m.n_split - 2));
                uint8_t* d = nullptr;
                CK(cudaMalloc(&d, rb * (size_t) v1));
                CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), rb * (size_t) v1, cudaMemcpyHostToDevice));
                m.head_lo = m.head;
                m.head_lo.d = d;
                m.head_lo.n_out = v1;
                m.head_v1 = v1;
                bytes += rb * (size_t) v1;
                CK(cudaSetDevice(m.n_split - 1));
                std::fprintf(stderr, "saguaro q36: the head split: rows 0 .. %d on GPU %d, the rest on GPU %d (SAGUARO_Q36_HEAD_SPLIT)\n",
                             v1 - 1, m.n_split - 2, m.n_split - 1);
            }
        }
    } else {
        m.out_norm = f32("output_norm.weight");
        m.head = mat("output.weight");
    }
    vram().take("weights: head + output mixer");
    if (m.n_split > 1) CK(cudaSetDevice(0));   // the embedding on the first
    {
        size_t s = 0;
        const strata::TensorInfo* t = find("token_embd.weight", s);
        m.embd_type = (int) t->type;
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        m.embd = d;
        bytes += nb;
        m.embd_mtp = d;
        vram().take("weights: token embedding");
        if (m.has_mtp && m.n_split > 1) {
            // the MTP block's token rows where it runs (no hand-off per draft): a mapped pinned host copy its GPU reads
            // over PCIe (a row a token, ~1 KB: no VRAM taken from the experts); SAGUARO_Q36_MTP_EMBD_VRAM=1 (or no pinned
            // memory): a copy in its VRAM
            CK(cudaSetDevice(m.n_split - 1));
            uint8_t* h = nullptr;
            const bool in_vram = std::getenv("SAGUARO_Q36_MTP_EMBD_VRAM") != nullptr;
            if (!in_vram && cudaHostAlloc((void**) &h, nb, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                std::memcpy(h, gm.shard(s).tensor_data(*t), nb);
                uint8_t* dp = nullptr;
                CK(cudaHostGetDevicePointer((void**) &dp, h, 0));
                m.embd_mtp = dp;
            } else {
                (void) cudaGetLastError();
                uint8_t* d2 = nullptr;
                CK(cudaMalloc(&d2, nb));
                CK(cudaMemcpy(d2, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
                m.embd_mtp = d2;
                bytes += nb;
            }
            vram().take("weights: MTP block's embedding copy");
            CK(cudaSetDevice(0));
        }
    }
    for (size_t k = 0; k < m.packed.size(); ++k)
        vram().note(k < m.packed_dev.size() ? m.packed_dev[k] : 0, "packed Q8_0 decode copies (in the dense parts)",
                    (double) std::get<2>(m.packed[k]));
    std::fprintf(stderr, "saguaro q36: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n", path.c_str(), checked, (double) bytes / (1 << 30),
                 ms_since(t0) / 1000.0);
    return true;
}

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
void expert_blob(const Layer& L, int64_t e, uint8_t* dst) {
    std::memcpy(dst, L.src_g + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz);
}

// ------------------------------------------------------------------------------------------------ the engine
float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
template <class T> T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

/// A device buffer of `cap` units backed as it fills: an address range for all of them (CUDA / HIP virtual memory)
/// whose chunks (2 MiB) are mapped as a prefix of the units is used and given back by trim(), or - no virtual memory -
/// one allocation of the whole.  The address never moves, so the graphs and the session tables keep it.
struct GrowBuf {
    strata::core::VmmRange r;
    uint8_t* base = nullptr;
    uint64_t unit = 0;
    int64_t cap = 0, have = 0;   // units reserved / backed
    bool vmm = false;
    GrowBuf() = default;
    GrowBuf(const GrowBuf&) = delete;
    GrowBuf& operator=(const GrowBuf&) = delete;
    ~GrowBuf() {
        if (!vmm && base) (void) cudaFree(base);
    }
    void init(uint64_t unit_, int64_t cap_, bool try_vmm) {
        unit = unit_;
        cap = cap_;
        if (unit == 0 || cap <= 0) return;
        if (try_vmm && strata::core::vmm_available()) {
            r.set_va_tag("q36 kv");
            if (r.reserve(unit * (uint64_t) cap)) {
                vmm = true;
                base = r.base();
                return;
            }
        }
        CK(cudaMalloc(&base, unit * (size_t) cap));
        CK(cudaMemset(base, 0, unit * (size_t) cap));
        have = cap;
    }
    uint64_t bytes() const { return vmm ? (uint64_t) r.mapped_count() * r.granularity() : unit * (uint64_t) cap; }
    int64_t prefix() const {   // chunks mapped from the start
        int64_t i = 0;
        while (r.mapped(i)) ++i;
        return i;
    }
    /// Units [0, n) backed (more may be: whole chunks); false: the device had no memory for it (what was mapped stays).
    bool grow(int64_t n, cudaStream_t st) {
        if (n <= have) return true;
        if (!vmm || n > cap) return false;   // (past the reserve: the caller's bug, never a map)
        const uint64_t g = r.granularity();
        const int64_t m0 = prefix(), hi = (int64_t) ((n * unit + g - 1) / g);
        const bool ok = r.map_range(m0, hi, [] { return (strata::core::VmmChunk) 0; });
        const int64_t m1 = prefix();
        if (m1 > m0) CK(cudaMemsetAsync(base + (size_t) m0 * g, 0, (size_t) (m1 - m0) * g, st));
        have = std::min<int64_t>(cap, (int64_t) ((uint64_t) m1 * g / unit));
        return ok && have >= n;
    }
    /// Only units [0, n) kept backed (whole chunks); the caller made sure nothing reads the rest.
    void trim(int64_t n) {
        if (!vmm) return;
        const uint64_t g = r.granularity();
        const int64_t keep = (int64_t) ((std::max<int64_t>(n, 0) * unit + g - 1) / g);
        for (int64_t i = keep; i < r.chunks(); ++i)
            if (r.mapped(i)) strata::core::vmm_chunk_free(r.unmap(i));
        have = std::min<int64_t>(have, std::min<int64_t>(cap, (int64_t) ((uint64_t) keep * g / unit)));
    }
};
/// The engines' pinned-chunk pools (HostKv::pool): a restore's upload takes chunks on a thread of its own.
inline std::mutex& pin_pool_mu() { static std::mutex m; return m; }
/// A session's attention cache: its cells' records and its pooled block rows (q4).
/// The spill's host copy of a session's cells (every attention layer's record), pinned and device-mapped, in chunks of
/// 1 << hsh cells allocated as the conversation grows; the device table holds the chunks' device addresses.
struct HostKv {
    std::vector<uint8_t*> chunks;
    uint8_t** d_tab = nullptr;
    size_t chunk_bytes = 0;
    int hsh = 14;
    // the engine's pinned chunks a trim gave back (up to pool_max): a restored conversation takes them instead of
    // pinning new ones (cudaHostAlloc, the bulk of a restore's time).  Their old bytes are never read: the cells past a
    // session's position are written before they are read, as in the first chunk every conversation keeps.
    std::vector<uint8_t*>* pool = nullptr;
    size_t pool_max = 0;
    HostKv() = default;
    HostKv(const HostKv&) = delete;
    HostKv& operator=(const HostKv&) = delete;
    void init(uint64_t cell, int64_t cap_cells, int hsh_) {
        hsh = hsh_;
        chunk_bytes = (size_t) cell << hsh;
        const size_t n = (size_t) ((cap_cells + (1ll << hsh) - 1) >> hsh);
        CK(cudaMalloc((void**) &d_tab, std::max<size_t>(1, n) * sizeof(uint8_t*)));
        CK(cudaMemset(d_tab, 0, std::max<size_t>(1, n) * sizeof(uint8_t*)));
        chunks.assign(n, nullptr);
    }
    bool present() const { return d_tab != nullptr; }
    int64_t cells() const {
        int64_t k = 0;
        while ((size_t) k < chunks.size() && chunks[(size_t) k]) ++k;
        return k << hsh;
    }
    uint64_t bytes() const {
        uint64_t b = 0;
        for (uint8_t* c : chunks) b += c ? chunk_bytes : 0;
        return b;
    }
    /// Cells [0, n) have host memory; false: none to pin.
    bool grow(int64_t n) {
        for (size_t k = 0; k < chunks.size() && ((int64_t) k << hsh) < n; ++k) {
            if (chunks[k]) continue;
            uint8_t* h = nullptr;
            if (pool) {
                std::lock_guard<std::mutex> lk(pin_pool_mu());
                if (!pool->empty()) {
                    h = pool->back();
                    pool->pop_back();
                }
            }
            if (!h && cudaHostAlloc((void**) &h, chunk_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            uint8_t* d = nullptr;
            CK(cudaHostGetDevicePointer((void**) &d, h, 0));
            CK(cudaMemcpy(d_tab + k, &d, sizeof(d), cudaMemcpyHostToDevice));
            chunks[k] = h;
        }
        return true;
    }
    /// Only cells [0, n) kept (the caller synchronized: nothing reads the rest).
    void trim(int64_t n) {
        for (size_t k = 0; k < chunks.size(); ++k) {
            if (!chunks[k] || ((int64_t) k << hsh) < n) continue;
            bool kept = false;
            if (pool) {
                std::lock_guard<std::mutex> lk(pin_pool_mu());
                if (pool->size() < pool_max) {
                    pool->push_back(chunks[k]);
                    kept = true;
                }
            }
            if (!kept) CK(cudaFreeHost(chunks[k]));
            chunks[k] = nullptr;
            uint8_t* z = nullptr;
            CK(cudaMemcpy(d_tab + k, &z, sizeof(z), cudaMemcpyHostToDevice));
        }
    }
};
struct KvStore {
    GrowBuf cells, pools;   // cells: the VRAM ring (all of them without the spill)
    HostKv host;            // the spill's host copy
    int32_t* pt = nullptr;  // the spill's page tables: [attention layer][block] -> slot
    size_t pt_ints = 0;
};

/// A picture in a prompt: its first cell, its rows, and the hash the conversation cache compares it by.
struct ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const ImgKey& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};

struct Engine {
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    cudaStream_t rst = nullptr;   // a restore's upload on its own thread (Serve::restore_work; null: none made)
    int ctx = 32768, tmax = 512;
    int64_t pos = 0;   // cells holding a processed token
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts, *moe_out,
        *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first): the current session's
    void *q8, *xq, *escr;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position, [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // attention partials: att_rows query rows x n_chunk chunks
    std::vector<float*> conv, S;   // per layer (GDN); the CURRENT session's (select)
    // per state index (the layers, then the MTP block): the attention layer's record in the current session's cell 0
    std::vector<uint8_t*> kv;
    KvFmt kvf;                             // the cache's cell layout (init)
    std::vector<long long> att_off, pool_off;   // per state index: its record's / pooled row's offset (-1: none here)
    int64_t kv_hold_cells = 0;             // cells the expert placement leaves VRAM for (all sessions together)
    uint64_t kv_hold = 0;                  // ... in bytes
    int64_t k16_cells = 0;                 // cells the prompt attention's FP16 operands hold
    int64_t kv_res = 0;                    // --kv-resident: cells of a conversation kept in VRAM (0: all; Qwen4 only)
    // the spill's resolve state (kvf.win > 0): slots' owners and stamps, ctl, the misses of a call, the views
    int32_t** slot_pt = nullptr;
    int32_t *stamp = nullptr, *rctl = nullptr, *miss_slot = nullptr;
    int32_t** miss_pt = nullptr;
    const uint8_t** miss_src = nullptr;
    int max_miss = 0, n_slots = 0;
    KvView* d_views = nullptr;             // [state index][session]
    const KvView* views(size_t li) const { return kvf.win ? d_views + li * n_sess : nullptr; }
    // Qwen4 (m->q4): per attention layer the raw indexer keys [ctx][D] and the pooled block keys [ctx / R][D] (the current
    // session's); the hyper-connection and selection scratch
    std::vector<float*> kpool;
    float *hli4 = nullptr, *qkvz4 = nullptr;   // merged products before their split
    float *xn4 = nullptr, *hlo4 = nullptr, *hg4 = nullptr, *hinj4 = nullptr, *fo4 = nullptr, *qi4 = nullptr, *kr4 = nullptr,
          *isc4 = nullptr;
    int32_t *sel4 = nullptr, *nsel4 = nullptr;
    int sel_cap = 0, maxb4 = 0, sc_rows = 0, sel_chunks = 0;
    float* moe_dst = nullptr;   // moe_end's residual (null: x); q4 sums the FFN output into fo4 instead
    // MTP seeds: a row of the main model's hidden (qwen35: the normed [N]; q4: the [hc][N] residual before the head mixer)
    int64_t SW = 0;
    // (q4: xmain4 keeps the rows of a decode step / verify window (<= kVerify); hmtp4 the block's last row, the next chained
    // draft's seed; xlast4 a prompt chunk's last row while the block overwrites x; mcat4 the [e | h_s] rows, in eparts' room)
    float *xmain4 = nullptr, *hmtp4 = nullptr, *xlast4 = nullptr, *mcat4 = nullptr, *ple_hist_save = nullptr;
    // --split-gpus: this engine runs layers [lo, hi) on GPU `dev`; the first one's `parts` the rest, in order
    int dev = 0;
    int64_t lo = 0, hi = -1;
    std::vector<Engine*> parts;
    cudaEvent_t ev_x = nullptr;
    cudaEvent_t ev_got = nullptr;   // a hand-off into this engine copied: the source may write its buffers again
    uint8_t* xbuf = nullptr;   // pinned (portable) staging of what this engine hands to the next GPU without P2P
    size_t xbuf_bytes = 0;
    bool in_range(size_t li) const { return (int64_t) li >= lo && (hi < 0 || (int64_t) li < hi); }
    /// f(part) for each later GPU's engine, that GPU current; this one's current again after
    template <class F> void each_part(F f) {
        if (parts.empty()) return;
        for (Engine* P : parts) {
            CK(cudaSetDevice(P->dev));
            f(*P);
        }
        CK(cudaSetDevice(dev));
    }
    /// The engine that runs the head (the last GPU's, or this one).
    Engine& tail() { return parts.empty() ? *this : *parts.back(); }
    /// The MTP block runs on the engine with the head (it reads the trunk's last residual): this one holds its buffers.
    bool mtp_here() const { return m->has_mtp && hi < 0; }
    Engine& mtp_eng() { return tail(); }
    /// A split: the MTP engine's view of the sessions' positions (its own calls read and write them) made this one's.
    void mtp_sync_pos() {
        Engine& M = mtp_eng();
        if (&M == this) return;
        sess[(size_t) cur].pos = pos;
        for (size_t i = 0; i < sess.size(); ++i) M.sess[i].pos = sess[i].pos;
        M.pos = pos;
    }
    /// Session `slot`'s MTP seed (hlast) := row `row` of the last forward's residual rows (xmain4), on the MTP engine.
    void keep_seed(int slot, int row) {
        Engine& M = mtp_eng();
        if (&M != this) CK(cudaSetDevice(M.dev));
        CK(cudaMemcpyAsync(M.sess[(size_t) slot].hlast, M.xmain4 + (size_t) row * M.SW, (size_t) M.SW * 4,
                           cudaMemcpyDeviceToDevice, M.st));
        if (&M != this) CK(cudaSetDevice(dev));
    }
    /// The MTP engine's stream done (its device current only inside).
    void mtp_wait() {
        Engine& M = mtp_eng();
        if (&M != this) CK(cudaSetDevice(M.dev));
        CK(cudaStreamSynchronize(M.st));
        if (&M != this) CK(cudaSetDevice(dev));
    }
    /// Every GPU's stream of this engine (and its parts) done.
    void sync_streams() {
        for (Engine* e : all_engines()) {
            CK(cudaSetDevice(e->dev));
            CK(cudaStreamSynchronize(e->st));
        }
        CK(cudaSetDevice(dev));
    }
    /// (a twin, before its windows beside a read) Its page tables and slots forget every block: a conversation may have
    /// been replaced in a session since its last read (its streams' order: before the windows that follow).
    void twin_begin() {
        for (Engine* e : all_engines()) {
            CK(cudaSetDevice(e->dev));
            if (e->tw_pt) CK(cudaMemsetAsync(e->tw_pt, 0xff, (size_t) e->n_sess * e->tw_pt_ints * 4, e->st));
            if (e->slot_pt) CK(cudaMemsetAsync(e->slot_pt, 0, (size_t) e->n_slots * sizeof(int32_t*), e->st));
        }
        CK(cudaSetDevice(dev));
    }
    std::vector<Engine*> all_engines() {
        std::vector<Engine*> v{this};
        v.insert(v.end(), parts.begin(), parts.end());
        return v;
    }
    struct Xfer { const void* src; void* dst; size_t n; };
    /// Copies from engine a's buffers to engine b's, ordered after a's stream and before b's later work: card to card
    /// where P2P is on, else through a's pinned staging (GeForce / T4 across sockets).  Leaves b's device current.
    void handoff(Engine& a, Engine& b, std::initializer_list<Xfer> xs) {
        if (m->peer_ok(a.dev, b.dev)) {
            CK(cudaSetDevice(a.dev));
            CK(cudaEventRecord(a.ev_x, a.st));
            CK(cudaSetDevice(b.dev));
            CK(cudaStreamWaitEvent(b.st, a.ev_x, 0));
            for (const Xfer& x : xs) CK(cudaMemcpyPeerAsync(x.dst, b.dev, x.src, a.dev, x.n, b.st));
            got(a, b);
            return;
        }
        size_t off = 0;
        CK(cudaSetDevice(a.dev));
        for (const Xfer& x : xs) {
            if (off + x.n > a.xbuf_bytes) {
                std::fprintf(stderr, "saguaro q36: split hand-off of %zu bytes past the staging (%zu)\n", off + x.n, a.xbuf_bytes);
                std::exit(1);
            }
            CK(cudaMemcpyAsync(a.xbuf + off, x.src, x.n, cudaMemcpyDeviceToHost, a.st));
            off += (x.n + 255) / 256 * 256;
        }
        CK(cudaEventRecord(a.ev_x, a.st));
        CK(cudaSetDevice(b.dev));
        CK(cudaStreamWaitEvent(b.st, a.ev_x, 0));
        off = 0;
        for (const Xfer& x : xs) {
            CK(cudaMemcpyAsync(x.dst, a.xbuf + off, x.n, cudaMemcpyHostToDevice, b.st));
            off += (x.n + 255) / 256 * 256;
        }
        got(a, b);
    }
    /// a's later work waits until b has copied what a handed it (a's x / staging are written again by a's next window -
    /// with windows in flight one after another, b may take them later than a moves on).  Leaves b's device current.
    static void got(Engine& a, Engine& b) {
        CK(cudaEventRecord(b.ev_got, b.st));
        CK(cudaSetDevice(a.dev));
        CK(cudaStreamWaitEvent(a.st, b.ev_got, 0));
        CK(cudaSetDevice(b.dev));
    }
    /// b's stream waits for a's work so far (b's device current after).
    static void wait_for(Engine& a, Engine& b) {
        CK(cudaSetDevice(a.dev));
        CK(cudaEventRecord(a.ev_x, a.st));
        CK(cudaSetDevice(b.dev));
        CK(cudaStreamWaitEvent(b.st, a.ev_x, 0));
    }
    /// A split's staging (each engine's, before the first forward).
    void split_alloc() {
        const auto& g = m->g;
        xbuf_bytes = std::max((size_t) tmax * g.hc_dim() * 4, (size_t) kVerify * (g.n_vocab + 1) * 4) + 4096 +
                     (size_t) tmax * 4;   // (a prompt chunk's tokens ride along: the MTP block's on the last GPU)
        CK(cudaHostAlloc((void**) &xbuf, xbuf_bytes, cudaHostAllocPortable));
    }
    /// A later GPU's engine before its layers of a forward of T rows: the first engine's per-forward state - the batch
    /// rows' tables (cells, sessions, offsets, groups), the flags; its streamed prompt layers started.
    void part_begin(const Engine& E, int T) {
        rows_mode = E.rows_mode;
        rows_G = E.rows_G;
        rows_deferred = E.rows_deferred;
        warming = E.warming;
        mtab_now = nullptr;
        map_on = false;
        if (rows_mode) {
            std::memcpy(hrow, E.hrow, 64 * sizeof(int32_t));
            CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_gslot, hrow + 40, (size_t) rows_G * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_grow0, hrow + 48, (size_t) rows_G * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) rows_G * 4, cudaMemcpyHostToDevice, st));
        }
        stream_main(T);
    }
    /// A prompt chunk too big for the hybrid rows path: this engine's hybrid layers stream their experts.
    void stream_main(int T) {
        if (!(main_hybrid && T > hybrid_t && use_mmq)) return;
        std::vector<int> seq;
        for (size_t l = 0; l < m->layers.size(); ++l)
            if (in_range(l) && lhy(l)) seq.push_back((int) l);
        stream_begin(seq);
    }
    /// q4: layers [a, b) for T rows; each block's input from its mixer.
    void q4_layers(size_t a, size_t b, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify) {
        for (size_t l = a; l < b; ++l) {
            const Layer& L = m->layers[l];
            if ((int) l == m->ple.layer) {
                pmk(kPrPle);
                ple_apply(T);
            }
            pmk(kPrHcMixA);
            hc_mix(L.hca_norm, L.hca_down, L.hca_up, &L.hca_inj, T, h, &L.hca_dinj);
            layer(L, l, T, p0, dpos, graph_mode, verify, nullptr, nullptr);
            if (beat_slot >= 0) {   // (a prompt chunk's read beats: this layer done, in this GPU's stream order)
                cudaEvent_t& e = beat_ev[(size_t) beat_slot * m->layers.size() + l];
                if (!e) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                CK(cudaEventRecord(e, st));
            }
        }
        pmk(kPrIdle);
    }
    // ---- read beats (q4 prompt chunks over kVerify rows): an event after each layer of each chunk in flight, in a ring of
    // kBeatRing chunks (a split's GPUs hold at most one chunk each); the host, waiting, counts the layers done to report the
    // read's progress inside a chunk (RHB lines) and the tokens every GPU has finished
    static constexpr int kBeatRing = 16;
    int beat_slot = -1;                    // q4_layers: the ring slot of the chunk being enqueued (-1: no beats)
    std::vector<cudaEvent_t> beat_ev;      // [kBeatRing][layers] (each engine records its own layers' events)
    struct BeatChunk { int64_t tok0; int T; int slot; int64_t c = -1; };   // (c: its pipelined chunk id, -1 none)
    std::deque<BeatChunk> beat_q;          // (the first engine) the chunks in flight, oldest first
    int64_t beat_done = 0;                 // tokens of the process() call every GPU has finished
    int beat_next = 0;
    /// (on_beat) the read's tokens finished, the chunk in flight's first token and rows, its layers done of all
    std::function<void(int64_t, int64_t, int, int, int)> on_beat;
    double beat_every_ms = 250.0;
    /// The layers chunk c has finished (they finish in order, GPU after GPU).
    int beat_layers(const BeatChunk& c) {
        const size_t L = m->layers.size();
        int k = 0;
        const std::vector<Engine*> es = all_engines();
        for (size_t l = 0; l < L; ++l) {
            Engine& e = engine_of(l);
            if (c.c >= 0) {   // (a later GPU's thread may not have enqueued this chunk's part yet: its events are older)
                size_t ei = 0;
                while (es[ei] != &e) ++ei;
                if (!rp_enqueued(ei, c.c)) break;
            }
            const cudaError_t q = cudaEventQuery(e.beat_ev[(size_t) c.slot * L + l]);
            if (q == cudaErrorNotReady) break;
            if (q != cudaSuccess) CK(q);
            ++k;
        }
        return k;
    }
    Engine& engine_of(size_t l) {
        for (Engine* P : parts)
            if (P->in_range(l)) return *P;
        return *this;
    }
    /// Retire the chunks every layer has finished; the oldest one left (if any) with its layers done.
    void beat_poll(int& layers_done) {
        layers_done = 0;
        while (!beat_q.empty()) {
            const int k = beat_layers(beat_q.front());
            if (k < (int) m->layers.size()) { layers_done = k; return; }
            beat_done = beat_q.front().tok0 + beat_q.front().T;
            beat_q.pop_front();
        }
    }
    std::chrono::steady_clock::time_point beat_last{};
    void beat_report() {
        int k = 0;
        beat_poll(k);
        if (!on_beat) return;
        if (beat_q.empty()) on_beat(beat_done, -1, 0, 0, (int) m->layers.size());
        else on_beat(beat_done, beat_q.front().tok0, beat_q.front().T, k, (int) m->layers.size());
    }
    /// Stream st done; meanwhile (a read with beats) a beat every beat_every_ms.  The polling sleeps: no core spun.
    void wait_beating(cudaStream_t s) {
        if (beat_q.empty()) { CK(cudaStreamSynchronize(s)); return; }
        for (;;) {
            const cudaError_t q = cudaStreamQuery(s);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) CK(q);
            if (ms_since(beat_last) >= beat_every_ms) {
                beat_last = Clock::now();
                beat_report();
            }
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    }
    // q4 PLE: the rows of the next forward (staged by the host before it), the layer's scratch, the current session's history
    float *pemb = nullptr, *pkey = nullptr, *pval = nullptr, *pgate = nullptr, *pnorm = nullptr, *ple_hist = nullptr;
    uint8_t *ple_raw = nullptr, *ple_pin = nullptr;   // device / pinned: T x n_heads rows (raw blocks, or f32 on the host path)
    std::vector<int32_t> ple_row_ids;
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    static constexpr int kVerify = 8;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    int32_t* dpick = nullptr;   // [kVerify] a speculative step's drafts, gathered on the device
    // graphs: [0] the decode step, [T] a verify window of T rows, mtp1 the MTP draft step
    // (the graphs hold the current session's state pointers as kernel arguments: one set per session)
    struct GSet {
        cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr;
    };
    std::vector<GSet> gsets;
    GSet& gs() { return gsets[(size_t) cur]; }
    strata::prefill::Gemm gemm;
    cublasHandle_t blas = nullptr;
    float* att_s = nullptr;            // the prompt attention's scores / probabilities, kAttScoreFloats floats
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;          // the split-K partials of the F32 projections: [splits][T][n_out]
    size_t sk_cap = 0;                 // ... floats
    __half* att_p16 = nullptr;         // the probabilities in FP16 (kAttScoreFloats halves)
    __half *k16 = nullptr, *v16 = nullptr, *q16 = nullptr;   // the prompt attention's FP16 operands
    size_t kAttScoreFloats = (size_t) 64 << 20;   // 256 MB (16 M floats when the experts' fit is close)
    // the prompt's MMQ experts
    bool use_mmq = false;
    // the MTP block's experts on MMQ too (its types can differ from the main layers': the model file's blk.40 is all
    // Q5_K, the MTP GGUF Q8_0).  Without it only the block's prompt pass leaves MMQ (in pieces of mtp_piece rows, see
    // process) - the main layers keep it.  (1.2.9 turned MMQ off for EVERY layer then: the hybrid mode's prompt chunks
    // ran 2048 rows through the slots + CPU pool path, which hangs on HIP gfx1201 - the "drafting hang".)
    bool mtp_mmq = false;
    bool lmmq(size_t li) const { return use_mmq && (li < m->layers.size() || mtp_mmq); }
    float* xseed4 = nullptr;   // [tmax][SW] a prompt chunk's residual rows (the MTP pass in pieces: its seeds)
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    void *mq_x = nullptr, *mq_hq = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    bool use_graph = true;
    bool capturing = false;   // a graph is being captured (nothing may synchronize)
    int mtp_d = 0;   // MTP drafts per speculative step (0: none; greedy requests only)
    /// SAGUARO_Q36_MTP_TRACE at level >= lvl: the stage before done (the stream synchronized), the named one starts.
    void tr(int lvl, const char* fmt, ...) {
        if (trace().level < lvl || capturing) return;
        CK(cudaStreamSynchronize(st));
        char b[192];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(b, sizeof b, fmt, ap);
        va_end(ap);
        trace().mark(b);
    }

    // ---- SAGUARO_Q36_PROFILE=1: the prompt read's GPU time per stage (events on the stream, summed per chunk; the time
    // between two marks goes to the first one's stage, so "idle / host" is the GPU waiting on the host).  Eager only.
    enum Stage {
        kPrEmbed, kPrPleStage, kPrPle, kPrHcMixA, kPrGdnIn, kPrGdnConv, kPrGdnRec, kPrGdnNorm, kPrGdnOut, kPrAttQkv,
        kPrAttPrep, kPrIdxProj, kPrIdxScore, kPrIdxSelect, kPrAttSel, kPrAttDense, kPrAttSmall, kPrAttOut, kPrHcComb,
        kPrHcMixF, kPrRouter, kPrMoeRoute, kPrMoeMmq, kPrMoeOther, kPrShared, kPrMoeEnd, kPrHead, kPrMtp, kPrIdle, kPrN
    };
    static const char* stage_name(int c) {
        static const char* n[kPrN] = {"embed + hc init", "PLE gather (host, GPU idle)", "PLE apply", "hc mixer (block)",
                                      "GDN in-proj + a/b", "GDN conv", "GDN recurrence", "GDN norm", "GDN out-proj",
                                      "attn q/k/v proj", "attn prep (norm, rope, K/V store)", "indexer proj/store/pool/q",
                                      "indexer scores", "indexer top-k select", "attn over selected cells",
                                      "attn dense (FP16 GEMMs)", "attn split-K (small)", "attn out-proj", "hc combine",
                                      "hc mixer (FFN)", "router + top-k", "MoE route sort + host sync",
                                      "MoE experts (MMQ)", "MoE experts (other path)", "shared expert + gate",
                                      "MoE combine", "final mixer + head", "MTP block (all of it)", "idle / host"};
        return n[c];
    }
    struct Prof {
        bool on = false;
        std::vector<cudaEvent_t> ev;
        std::vector<int> cat;
        size_t n = 0;
        double ms[kPrN] = {};
        long long chunks = 0, rows = 0;
    } prof;
    bool prof_mtp = false;    // the marks inside the MTP block all count as kPrMtp
    bool prof_chunk = false;  // a prompt chunk is running (marks are taken only then)
    void pmk(int c) {
        if (!prof.on || !prof_chunk || capturing) return;
        if (prof_mtp) c = kPrMtp;
        if (prof.n == prof.ev.size()) {
            int was = 0;
            CK(cudaGetDevice(&was));
            CK(cudaSetDevice(dev));
            for (int i = 0; i < 256; ++i) {
                cudaEvent_t e;
                CK(cudaEventCreate(&e));
                prof.ev.push_back(e);
                prof.cat.push_back(0);
            }
            CK(cudaSetDevice(was));
        }
        CK(cudaEventRecord(prof.ev[prof.n], st));
        prof.cat[prof.n++] = c;
    }
    /// The marks so far summed into prof.ms (the stream synchronized first); a closing mark ends the last stage.
    void prof_flush() {
        if (!prof.on || prof.n == 0) return;
        CK(cudaSetDevice(dev));
        pmk(kPrIdle);
        CK(cudaEventSynchronize(prof.ev[prof.n - 1]));
        for (size_t i = 0; i + 1 < prof.n; ++i) {
            float t = 0;
            CK(cudaEventElapsedTime(&t, prof.ev[i], prof.ev[i + 1]));
            prof.ms[prof.cat[i]] += t;
        }
        prof.n = 0;
    }
    void prof_report(const char* tag) {
        if (!prof.on) return;
        double tot = 0;
        for (double v : prof.ms) tot += v;
        std::fprintf(stderr, "saguaro q36 PROFILE %s (GPU %d, %lld chunks, %lld rows): %.1f ms\n", tag, dev, prof.chunks,
                     prof.rows, tot);
        std::vector<int> idx(kPrN);
        for (int i = 0; i < kPrN; ++i) idx[(size_t) i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return prof.ms[a] > prof.ms[b]; });
        for (int i : idx)
            if (prof.ms[i] > 0)
                std::fprintf(stderr, "  %-36s %9.1f ms %5.1f %%  %8.3f ms/1K rows\n", stage_name(i), prof.ms[i],
                             tot > 0 ? 100.0 * prof.ms[i] / tot : 0.0, prof.rows ? prof.ms[i] * 1000.0 / prof.rows : 0.0);
        for (double& v : prof.ms) v = 0;
        prof.chunks = prof.rows = 0;
    }

    // ---- sessions: the conversation states.  One for a single-request engine; --batch N keeps N, each with its own
    // recurrent state and KV cache, so N requests run at once: their rows share one decode window (forward_rows).  The
    // members conv / S / kv / kpool / pos / hlast above are the CURRENT session's (select() swaps them).
    struct Sess {
        std::vector<float*> conv, S, kpool;
        std::vector<uint8_t*> kv;
        std::unique_ptr<KvStore> store;     // the K / V cells and the pooled block rows, backed as they fill
        float* ple_hist = nullptr;          // q4 PLE: the conv's last inputs [hist][hc N]
        std::vector<int32_t> ple_prev;      // q4 PLE: the last ngram - 1 tokens, oldest first
        float* hlast = nullptr;
        int64_t pos = 0;
        int32_t rdelta = 0;                 // rotary offset of the text after the last picture (see k_attn_prep)
        std::vector<int32_t> live;          // the tokens whose state it holds (cell i = live[i])
        std::vector<ImgKey> imgs;           // the pictures among them
        bool active = false;                // a batch slot is decoding in it
        uint64_t used = 0;                  // when it was last used (the LRU pick)
    };
    std::vector<Sess> own_sess;
    std::vector<Sess>& sess = own_sess;   // (a decode twin: the sessions of the engine it twins)
    Engine() = default;
    /// A decode twin (make_twin): `of`'s sessions, buffers and stream of its own.
    explicit Engine(Engine& of) : sess(of.sess), twin_of(&of) {}
    const Engine* twin_of = nullptr;   // (a twin) the engine it twins
    Engine* twin = nullptr;   // this engine's decode twin (decodes beside a prompt read), or null
    bool is_twin = false;
    int32_t* tw_pt = nullptr;   // (a twin) its own spill page tables, [session][attention layer][block]
    size_t tw_pt_ints = 0;      // ... ints a session
    int n_sess = 1, cur = 0;
    uint64_t use_clock = 0;
    // device tables for batch rows: per state index (layer, then the MTP block) the session pointers
    float **d_conv_tab = nullptr, **d_S_tab = nullptr;
    uint8_t** d_kv_tab = nullptr;
    float **d_kpool_tab = nullptr, **d_plehist_tab = nullptr;   // q4: the same per session
    int32_t *d_rcell = nullptr, *d_rslot = nullptr, *d_rdelta = nullptr;   // [kVerify] the rows' cell / session / rotary offset
    // the GDN layers run a slot's rows in sequence: per group (a slot) its session, its first row and its row count
    int32_t *d_gslot = nullptr, *d_grow0 = nullptr, *d_gcnt = nullptr;
    int rows_G = 0;                                                        // groups of the rows being run
    int32_t* hrow = nullptr;                                                // pinned staging for the rows
    bool rows_mode = false;                                                 // layer(): the rows are sessions' (not consecutive cells)
    bool bmtp = false;                                                      // --batch-mtp: batch windows verify MTP proposals
    int64_t rows_pmax = 0;                                                  // (eager) the highest cell of the rows
    // pictures (--vision): the request's rows replace the embeddings of its <|image_pad|> cells; M-RoPE
    bool vision = false;
    int32_t* d_mtab = nullptr;          // [ctx][3] t, h, w of the current request's prompt cells (vision)
    const int32_t* mtab_now = nullptr;  // set for a forward over prompt cells that need it, else null
    int32_t* d_delta = nullptr;         // device scalar: the current session's rotary offset (decode graphs read it)
    float* d_img = nullptr;             // the request's picture rows [n][N]
    size_t img_cap = 0;                 // floats
    int32_t* d_map = nullptr;           // [tmax] a chunk's row -> picture row (or -1)
    int32_t* h_map = nullptr;           // pinned
    bool map_on = false;                // this forward's embeddings take picture rows
    std::vector<int32_t> img_map;       // the request's cell -> picture row (-1: text)
    int64_t img_prompt_cells = 0;       // the request's prompt length: cells below it use the table

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    struct Hy {
        std::vector<int> slot_of, exp_in_slot;
        std::vector<double> score;   // routing counts, halved at each rebalance
        int32_t* slot_of_d = nullptr;
#if defined(SAGUARO_Q36_CPU_POOL)
        strata::kernels::cpu::NativeFmt fmt;
#endif
    };
    std::vector<Hy> hy;
    int hybrid_t = 32;
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    bool draft_graph = false;   // a split's last GPU: its chained draft step as a graph (its other work stays eager)
    bool split_graph = false;   // a split's engines: each GPU's part of a decode / verify / batch window as a graph
    bool pipe_graphs = false;   // ... a pipelined window's (the host launches several windows a round: graphs keep up)
    int pipe_lanes = 0;         // pipelined windows (a split, 2+ conversations): lanes in flight at most (0: off)
    std::map<int, cudaGraphExec_t> sgraphs;   // ... by rows, groups / session, heads, verify
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const {
        if (!m->hybrid) return false;
        const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
        return L.n_slots < (int) m->g.n_expert;
    }
#if defined(SAGUARO_Q36_CPU_POOL)
    std::shared_ptr<strata::kernels::cpu::ExpertPool> pool;   // (a split's engines share one)
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
#endif
    float *h_h = nullptr, *cpu_out = nullptr, *ecpu = nullptr;
    int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr, *h_cnt = nullptr;
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    cudaEvent_t ev_route = nullptr;
    uint8_t* stage[2] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    std::vector<int> stream_seq;   // the state indices a streamed forward visits, in order
    int stream_pos = 0;
    long long hy_cpu = 0, hy_gpu = 0, hy_swaps = 0;   // entries computed on the CPU / GPU, slot replacements
    double hy_cpu_ms = 0;
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every kRebalanceEvery-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    static constexpr int kRebalanceEvery = 32;
    bool rows_deferred = false;          // set while a decode step or a verify window runs
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_rows(int n) {
        const int Kp = (int) m->top_k;
        for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li)
            if (!row_ids[li].empty())
                for (int e = 0; e < n * Kp; ++e) hy[li].score[(size_t) row_ids[li][(size_t) e]] += 1.0;
        each_part([&](Engine& P) { P.count_rows(n); });
    }
    void after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
        if (!m->hybrid) return;
        count_rows(n);
        if (pos % kRebalanceEvery == 0) {
            CK(cudaStreamSynchronize(st));
            rebalance(8);
        }
    }

    /// The cache's layout for the attention layers of [lo, hi) (hi < 0: to the end) and the MTP block: a record per layer
    /// per cell (16-byte aligned), every layer's record of a cell together; q8: int8 rows with their scales, else fp32.
    static KvFmt kv_layout(const Model& mm, bool q8, int64_t lo, int64_t hi, std::vector<long long>* att_off = nullptr,
                           std::vector<long long>* pool_off = nullptr) {
        const auto& g = mm.g;
        KvFmt f;
        const long long rec = kv_record(mm, q8, f), D = mm.q4 ? g.idx_key_dim : 0;
        const size_t ns = mm.layers.size() + (mm.has_mtp ? 1 : 0);
        if (att_off) att_off->assign(ns, -1);
        if (pool_off) pool_off->assign(ns, -1);
        long long n = 0;
        for (size_t li = 0; li < ns; ++li) {
            const bool mtp = li == mm.layers.size();   // (the MTP block: the last engine's - a split's last GPU)
            if (!((mtp && hi < 0) || (!mtp && mm.layers[li].attn && (int64_t) li >= lo && (hi < 0 || (int64_t) li < hi)))) continue;
            if (att_off) (*att_off)[li] = n * rec;
            if (pool_off && D) (*pool_off)[li] = n * D * 4;
            ++n;
        }
        f.cell = n * rec;
        f.rec = (int) rec;
        f.R = mm.q4 ? (int) g.idx_block : 4;
        f.pool = n * D * 4;
        return f;
    }
    static bool kv_int8(const Model& mm) { return kv_int8_of(mm); }
    /// The layout a launch for state index li sees: the engine's, its check row (SAGUARO_Q36_KV_CHECK) at li.
    KvFmt kvl(size_t li) const {
        KvFmt f = kvf;
        if (f.stats) f.stats += li * 8;
        return f;
    }
    /// The cells the expert placement keeps VRAM for by default: Qwen4 the context up to 35 % of the card (tools/qwen4_fit.py
    /// KV_SHARE: the setup's context default fits in it), Qwen3.6 every session's whole context (its carve before).
    static int64_t kv_hold_default(const Model& mm, int64_t ctx_, size_t total_vram, uint64_t cell, int sessions) {
        if (!mm.q4) return ctx_ * std::max(1, sessions);
        return std::min<int64_t>(ctx_, (int64_t) (0.35 * (double) total_vram / (double) std::max<uint64_t>(1, cell)));
    }
    /// Bytes a cell of a session's cache costs (its record and its share of a pooled block row).
    uint64_t cell_bytes() const { return (uint64_t) kvf.cell + (m->q4 ? (uint64_t) kvf.pool / (uint64_t) m->g.idx_block : 0); }

    void alloc_session(Sess& ss) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        // HIP: growing/trimming the K/V store through VMM faults on gfx1201 (HSA memory aperture violation with --batch 2,
        // mortar 12-03) - carve it once there unless SAGUARO_Q36_KV_VMM=1; with --kv-resident the carve is only the ring
        const char* ev = std::getenv("SAGUARO_Q36_KV_VMM");
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        const bool vmm = ev != nullptr && std::string(ev) == "1";
#else
        const bool vmm = ev == nullptr || std::string(ev) != "0";
#endif
        static bool said = false;
        if (!vmm && !said) { said = true; std::fprintf(stderr, "saguaro q36: K/V store carved once (not grown through VMM)%s\n", ev ? "" : " - the HIP default (SAGUARO_Q36_KV_VMM=1 grows it)"); }
        ss.store = std::make_unique<KvStore>();
        ss.store->cells.init((uint64_t) kvf.cell, kvf.win ? (int64_t) kvf.ring : (int64_t) ctx + 2 * kVerify, vmm);
        if (m->q4) ss.store->pools.init((uint64_t) kvf.pool, ((int64_t) ctx + 2 * kVerify) / g.idx_block + 2, vmm);
        if (kvf.win) {   // the spill: the host copy and the page tables
            ss.store->host.init((uint64_t) kvf.cell, (int64_t) ctx + 2 * kVerify, kvf.hsh);
            {   // SAGUARO_Q36_PIN_POOL_MIB (2048 a card; 0: off): the pinned chunks kept for the next restore
                static const long long pool_mib = [] {
                    const char* v = std::getenv("SAGUARO_Q36_PIN_POOL_MIB");
                    return v && *v ? std::max(0LL, std::atoll(v)) : 2048LL;
                }();
                ss.store->host.pool = &pin_pool;
                ss.store->host.pool_max = (size_t) (((uint64_t) pool_mib << 20) / std::max<size_t>(1, ss.store->host.chunk_bytes));
            }
            const size_t n_att = (size_t) std::count_if(att_off.begin(), att_off.end(), [](long long o) { return o >= 0; });
            ss.store->pt_ints = n_att * (size_t) pt_blocks();
            CK(cudaMalloc((void**) &ss.store->pt, ss.store->pt_ints * 4));
            CK(cudaMemset(ss.store->pt, 0xff, ss.store->pt_ints * 4));
        }
        uint8_t* cells = ss.store->cells.base;
        uint8_t* pools = ss.store->pools.base;
        for (size_t li = 0; li < att_off.size(); ++li) {
            const bool mtp = li == m->layers.size();
            const bool gdn = !mtp && in_range(li) && !m->layers[li].attn;
            ss.conv.push_back(gdn ? dalloc(C * (g.ssm_d_conv - 1)) : nullptr);
            ss.S.push_back(gdn ? dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size) : nullptr);
            ss.kv.push_back(att_off[li] >= 0 ? cells + att_off[li] : nullptr);
            ss.kpool.push_back(pool_off[li] >= 0 && pools ? (float*) (pools + pool_off[li]) : nullptr);
        }
        ss.hlast = dalloc((size_t) (m->q4 ? g.hc_dim() : g.n_embd));
        if (m->ple.layer >= 0 && in_range((size_t) m->ple.layer)) ss.ple_hist = dalloc((size_t) m->ple.hist * g.hc_dim() + 1);
    }
    /// Session s's cache backed for its cells [0, cells) and their pooled blocks (the --split-gpus parts' too); false: no
    /// VRAM for it (what was mapped stays).
    bool grow_sess(int s, int64_t cells, bool up = false) {
        if (is_twin) return backed(s, cells);   // (a twin maps nothing: its thread runs beside the read's)
        KvStore& k = *sess[(size_t) s].store;
        const int64_t had = k.cells.have;
        cudaStream_t gs = up ? rst : st;   // (up: a restore's upload, on its own thread and streams)
        bool ok = k.cells.grow(std::min<int64_t>(cells, k.cells.cap), gs);
        if (ok && m->q4) ok = k.pools.grow(cells / m->g.idx_block + 1, gs);
        if (ok && k.host.present()) ok = k.host.grow(cells);
        if (k.cells.vmm && k.cells.have / 65536 != had / 65536 && !warming)
            std::fprintf(stderr, "saguaro q36: session %d: K/V backed for %lld cells (%.2f GiB, %s)\n", s,
                         (long long) k.cells.have, (double) (k.cells.bytes() + k.pools.bytes()) / (1 << 30),
                         kvf.q8 ? "int8" : "fp32");
        for (Engine* P : parts) {
            CK(cudaSetDevice(P->dev));
            ok = P->grow_sess(s, cells, up) && ok;
        }
        if (!parts.empty()) CK(cudaSetDevice(dev));
        return ok;
    }
    /// Session s's cells [0, cells) already backed here and on the later GPUs (VRAM, pooled rows, host copy): nothing mapped.
    bool backed(int s, int64_t cells) const {
        const KvStore& k = *sess[(size_t) s].store;
        if (k.cells.unit && std::min<int64_t>(cells, k.cells.cap) > k.cells.have) return false;
        if (m->q4 && k.pools.unit && std::min<int64_t>(cells / m->g.idx_block + 1, k.pools.cap) > k.pools.have) return false;
        if (k.host.present() && k.host.cells() < std::min<int64_t>(cells, (int64_t) k.host.chunks.size() << k.host.hsh))
            return false;
        for (const Engine* P : parts)
            if (!P->backed(s, cells)) return false;
        return true;
    }
    /// Cells [0, cells) of session s must be backed (a forward writes them): out of VRAM is the end here.  The server's
    /// room() checks grow ahead of every forward, so this only maps for the command-line modes.
    void need(int s, int64_t cells) {
        if (grow_sess(s, cells)) return;
        std::fprintf(stderr, "saguaro q36: no VRAM left to back session %d's K/V for %lld cells (%s)\n", s, (long long) cells,
                     strata::core::vmm_last_error());
        std::exit(1);
    }
    /// Room for session s to hold `cells` cells: within the context and backed (with a step's slack: a speculative step
    /// writes up to kVerify cells past the next one).  false: the answer ends (the context, or no VRAM for more K/V).
    bool room(int s, int64_t cells) {
        if (cells > ctx) return false;
        const int64_t want = std::min<int64_t>((int64_t) ctx + 2 * kVerify, (cells + 2 * kVerify + 2047) / 2048 * 2048);
        if (grow_sess(s, want) || grow_sess(s, cells + 2 * kVerify)) return true;
        std::fprintf(stderr, "saguaro q36: session %d: no VRAM to grow its K/V past %lld cells (%s): the answer ends there\n", s,
                     (long long) sess[(size_t) s].store->cells.have, strata::core::vmm_last_error());
        return false;
    }
    /// Session s's cache keeps only its cells [0, cells) backed (a new conversation in it gives the rest back).
    void trim_sess(int s, int64_t cells) {
        KvStore& k = *sess[(size_t) s].store;
        k.cells.trim(std::min<int64_t>(cells, k.cells.cap));
        if (m->q4) k.pools.trim(cells / m->g.idx_block + 1);
        if (k.host.present()) {
            k.host.trim(std::max<int64_t>(cells, 1ll << k.host.hsh));   // (the first chunk stays: no pinning per conversation)
            if (cells == 0) kv_forget(s);
        }
    }
    mutable std::vector<uint8_t*> pin_pool;   // (HostKv::pool: this card's pinned chunks given back, all sessions')
    double xfer_grow_ms = 0, xfer_copy_ms = 0;   // the last xfer's parts (the restore line says them)
    /// The spill: session s's page tables forget every block (a new conversation, or a copied one): the slots that
    /// held them are taken again as any other (their owner entries no longer name them).
    void kv_forget(int s, bool up = false) {
        KvStore& k = *sess[(size_t) s].store;
        if (k.pt) CK(cudaMemsetAsync(k.pt, 0xff, k.pt_ints * 4, up ? rst : st));
    }
    size_t pooled() const {   // (pinned chunks in the pool now)
        std::lock_guard<std::mutex> lk(pin_pool_mu());
        return pin_pool.size();
    }
    int64_t pt_blocks() const { return ((int64_t) ctx + 2 * kVerify) / m->g.idx_block + 2; }
    uint64_t kv_host_bytes() const {
        uint64_t b = 0;
        for (const Sess& ss : sess) b += ss.store ? ss.store->host.bytes() : 0;
        return b;
    }
    /// (SAGUARO_Q36_KV_CHECK) per attention layer: the worst read-back error of what was written, in quantization steps
    /// (<= 0.5 when the readers see what the writers wrote), the K / V / indexer key magnitudes, kv_qk's relative error.
    void kv_check_report() {
        if (!kvf.stats) return;
        std::vector<float> h(att_off.size() * 8);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h.data(), kvf.stats, h.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t li = 0; li < att_off.size(); ++li) {
            if (att_off[li] < 0) continue;
            const float* r = h.data() + li * 8;
            std::fprintf(stderr, "saguaro q36: KV CHECK state %zu: read-back worst K %.3f / V %.3f / key %.3f steps (max |K| %.3g, "
                         "|V| %.3g, |key| %.3g), kv_qk vs read-back sum %.2e%s\n", li, r[0], r[1], r[5], r[2], r[3], r[6], r[4],
                         (r[0] > 0.51f || r[1] > 0.51f || r[5] > 0.51f || r[4] > 1e-3f) ? "  <-- BAD" : "");
        }
        std::fprintf(stderr, "saguaro q36: KV CHECK layout: %s, group %d, indexer key %s, record %lld B a cell\n",
                     kvf.kf16 ? "K fp16, V int8" : kvf.q8 ? "int8" : kvf.qdq ? "fp32 rounded through int8" : "fp32", kvf.grp,
                     kvf.ix8 ? "int8" : "fp32",
                     kvf.cell);
    }
    uint64_t kv_bytes() const {
        uint64_t b = 0;
        for (const Sess& ss : sess) b += ss.store ? ss.store->cells.bytes() + ss.store->pools.bytes() : 0;
        return b;
    }

    /// The current session: `i`'s state, cache and position become the engine's (conv / S / kv / pos / hlast).
    void select(int i) {
        if (i == cur) return;
        sess[(size_t) cur].pos = pos;
        cur = i;
        each_part([&](Engine& P) { P.select(i); });   // (before load_cur: its offset goes to them too)
        load_cur();
    }
    void load_cur() {
        Sess& ss = sess[(size_t) cur];
        conv = ss.conv; S = ss.S; kv = ss.kv;
        kpool = ss.kpool; ple_hist = ss.ple_hist;
        hlast = ss.hlast;
        pos = ss.pos;
        ss.used = ++use_clock;
        set_delta(ss.rdelta);
    }
    /// The rotary offset the decode graphs read (a device scalar), for the current session.
    void set_delta(int32_t d) {
        sess[(size_t) cur].rdelta = d;
        if (!d_delta) return;
        hpin[60] = d;
        CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
        each_part([&](Engine& P) { P.set_delta(d); });
    }

    /// A stream of this engine.  A twin's shares the GPU with the read at the same priority by default: at the highest
    /// priority, several chats decoding kept every GPU busy and the read's chunk never ran (reads stopped mid-stream for
    /// 15-50 s under 8 agents).  SAGUARO_Q36_BESIDE_PRIO=1: the twin's at the highest priority (CUDA; HIP: default always).
    void make_stream(cudaStream_t* s) const {
#if !defined(SAGUARO_USE_HIP) && !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
        static const bool prio = [] { const char* v = std::getenv("SAGUARO_Q36_BESIDE_PRIO"); return v && v[0] == '1'; }();
        if (is_twin && prio) {
            int lo = 0, top = 0;
            if (cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess &&
                cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, top) == cudaSuccess)
                return;
            (void) cudaGetLastError();
        }
#endif
        CK(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
    }
    void init(const Model& model, int ctx_, int tmax_, int n_sessions = 1, bool vision_ = false, bool twin_ = false) {
        is_twin = twin_;   // (a decode twin: decode-sized buffers, the sessions of the engine it twins)
        vram().take("(before this GPU's engine: load, other engines)");
        m = &model;
        ctx = ctx_;
        prof.on = std::getenv("SAGUARO_Q36_PROFILE") != nullptr && std::string(std::getenv("SAGUARO_Q36_PROFILE")) != "0";
        n_sess = std::max(1, std::min(n_sessions, kVerify));
        vision = vision_;
        tmax = std::max(tmax_, kVerify);
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        {
            const bool q8 = kv_int8(*m);
            if (!q8 && m->q4 && !std::getenv("SAGUARO_Q36_KV"))
                std::fprintf(stderr, "saguaro q36: int8 K/V needs head widths in groups of %d: fp32 K/V\n", kQ8Group);
            kvf = kv_layout(*m, q8, lo, hi, &att_off, &pool_off);
            if (std::getenv("SAGUARO_Q36_KV_CHECK")) kvf.stats = dalloc(att_off.size() * 8);
            // Qwen4: the prompt's dense attention (and the unselected split-K) only runs while every cell is selected
            k16_cells = m->q4 ? std::min<int64_t>(ctx, g.idx_top_k + g.idx_block - 1) : ctx;
            // the spill (--kv-resident N, Qwen4): the newest N cells in a VRAM ring, every cell in pinned host memory, the
            // selected older blocks read into slots as a slice of rows needs them.  The ring holds a prompt chunk and a
            // speculative step past the window, and the window the dense prompt attention's cells.
            if (kv_res > 0 && m->q4) {
                const int64_t lead = std::max<int64_t>(tmax, 2 * kVerify) + g.idx_block;
                const int64_t ring = std::max<int64_t>(kv_res, k16_cells + lead + 64);
                if (ring < (int64_t) ctx + 2 * kVerify) {
                    kvf.ring = (int) ring;
                    kvf.win = (int) (ring - lead);
                }
            } else if (kv_res > 0) {
                std::fprintf(stderr, "saguaro q36: --kv-resident: Qwen4 only (its sparse attention reads selected blocks): "
                             "every cell resident\n");
            }
            if (is_twin && twin_of) {   // (the sessions' ring is the one their engine laid out for its prompt chunk)
                kvf.ring = twin_of->kvf.ring;
                kvf.win = twin_of->kvf.win;
            }
        }
        make_stream(&st);
        CK(cudaEventCreateWithFlags(&ev_x, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_got, cudaEventDisableTiming));
        CK(cudaGetDevice(&dev));
        vram().take("engine: stream / events");
        x = dalloc(T * N * (m->q4 ? (size_t) g.hc : 1)); h = dalloc(T * N); y = dalloc(T * N); hmain = dalloc(T * N);
        qkv = dalloc(T * C); hc = dalloc(T * C); z = dalloc(T * g.ssm_value_dim);
        alpha = dalloc(T * g.ssm_v_heads); beta = dalloc(T * g.ssm_v_heads); gdn_y = dalloc(T * g.ssm_value_dim);
        qg = dalloc(T * 2 * g.n_head * g.head_dim); kx = dalloc(T * g.n_head_kv * g.head_dim);
        vx = dalloc(T * g.n_head_kv * g.head_dim); q = dalloc(T * g.n_head * g.head_dim);
        gate = dalloc(T * g.n_head * g.head_dim); att = dalloc(T * g.n_head * g.head_dim);
        logits_r = dalloc(T * (g.n_expert + 1));
        eparts = dalloc((T * Kp + (size_t) mmq_pad_rows(8)) * N); moe_out = dalloc(T * N);
        sg = dalloc(T * g.n_ff_shexp); su = dalloc(T * g.n_ff_shexp); shh = dalloc(T * g.n_ff_shexp); sy = dalloc(T * N);
        sgate = dalloc(T); ewts = dalloc(T * Kp); logits = dalloc((size_t) kVerify * g.n_vocab);
        vram().take("buffers: activations x prompt chunk (residual, GDN, attention, MoE parts, logits)");
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp,
                                                     (int64_t) m->lin_in_max});
        CK(cudaMalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
        x16 = dalloc_t<__half>(T * (size_t) max_in);
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "saguaro q36: cuBLAS handle failed\n");
            std::exit(1);
        }
        vram().take("buffers: q8_1 / fp16 activation images (chunk) + cuBLAS handle");
        if (is_twin) kAttScoreFloats = 1024;   // (decode rows only: no prompt attention)
        att_s = dalloc(kAttScoreFloats);
        // (a K split happens only while the output tiles number <= 64 - 128 blocks in all: splits x T x n_out <= 128 x 64 x 64
        // floats whatever the width; sized by the widest f32 projection it took 1 GiB with Qwen4's 8192-wide ones)
        sk_cap = std::min<size_t>((size_t) kSplitK * T * std::max<int64_t>(g.n_expert + 1, m->f32_out_max), (size_t) 128 * 64 * 64);
        sk_part = dalloc(sk_cap);
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        k16 = dalloc_t<__half>((size_t) g.n_head_kv * (is_twin ? 1 : k16_cells) * g.head_dim);
        v16 = dalloc_t<__half>((size_t) g.n_head_kv * (is_twin ? 1 : k16_cells) * g.head_dim);
        q16 = dalloc_t<__half>(T * g.n_head * g.head_dim);
        vram().take("buffers: prompt attention (scores 64M floats + fp16 probabilities, split-K partials, fp16 K/V/Q)");
        use_mmq = !is_twin && MMQ::built() && std::getenv("SAGUARO_Q36_NO_MMQ") == nullptr;
        auto mmq_ok = [&](const Layer& L) {
            return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
                   MMQ::fits(L.L.d_type, g.n_embd);
        };
        if (g.is_dense()) use_mmq = false;   // (no routed experts)
        for (const Layer& L : m->layers) use_mmq = use_mmq && mmq_ok(L);
        mtp_mmq = use_mmq && mtp_here() && mmq_ok(m->mtp) && std::getenv("SAGUARO_Q36_MTP_NO_MMQ") == nullptr;
        if (mtp_here() && use_mmq && !mtp_mmq)
            std::fprintf(stderr, "saguaro q36: the MTP block's experts (types %d / %d) are not on MMQ: its prompt pass in "
                         "pieces of rows on the decode kernels, the main layers on MMQ\n", m->mtp.L.gu_type, m->mtp.L.d_type);
        if (use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            mctx = std::make_unique<MMQ::Context>();
            rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            rmax = dalloc_t<int32_t>(1);
            ident = dalloc_t<int32_t>((size_t) (ne + mmq_pad_rows(4)));
            rinv = dalloc_t<int32_t>((size_t) (ne + mmq_pad_rows(4)));
            CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before the iota on the non-blocking stream
            MMQ::iota(ident, ne, st);
            CK(cudaMalloc(&mq_x, MMQ::q8_bytes(ne + mmq_pad_rows(2), g.n_embd)));
            CK(cudaMalloc(&mq_hq, MMQ::q8_bytes(ne + mmq_pad_rows(2), g.n_ff)));
            CK(cudaMemset(mq_x, 0, MMQ::q8_bytes(ne + mmq_pad_rows(2), g.n_embd)));
            CK(cudaMemset(mq_hq, 0, MMQ::q8_bytes(ne + mmq_pad_rows(2), g.n_ff)));
            mq_gu = dalloc((size_t) (ne + mmq_pad_rows(8)) * 2 * FF);
            mq_h = dalloc((size_t) (ne + mmq_pad_rows(2)) * FF);
        }
        vram().take("buffers: MMQ expert path (chunk x top-k rows)");
        if (!is_twin) std::fprintf(stderr, "saguaro q36: prompt experts on %s\n", use_mmq ? "MMQ (int8)" : "the native grouped kernels");
        if (!is_twin) {   // (a twin's rows never reach the prompt GEMMs)
            std::string gerr;
            int64_t big = 0;
            auto take = [&](const Layer& L) {
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down,
                                     &L.hca_down.m, &L.hca_up.m, &L.hca_inj.m, &L.hcf_down.m, &L.hcf_up.m, &L.hcf_inj.m,
                                     &L.iq.m, &L.ik.m, &L.hca_dinj.m, &L.hcf_dinj.m, &L.qkvz})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            };
            for (const Mat* w : {&m->hch_down.m, &m->hch_up.m}) big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            for (const Layer& L : m->layers) take(L);
            if (mtp_here()) {
                take(m->mtp);
                big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
            }
            if (!gemm.init(st, big, gerr)) {
                std::fprintf(stderr, "saguaro q36: prompt GEMM: %s\n", gerr.c_str());
                std::exit(1);
            }
        }
        vram().take("buffers: prompt GEMM workspace");
        CK(cudaMalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
        ids = dalloc_t<int32_t>(T * Kp);
        grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        n_groups = dalloc_t<int32_t>(1);
        ent_dst = dalloc_t<int32_t>(T * Kp);
        ent_tok = dalloc_t<int32_t>(T * Kp);
        tok = dalloc_t<int32_t>(T);
        pos0 = dalloc_t<int32_t>(1);
        pick = dalloc_t<int32_t>(kVerify);
        amv = dalloc((size_t) kArgBlocks * kVerify);
        ami = dalloc_t<int32_t>((size_t) kArgBlocks * kVerify);
        CK(cudaHostAlloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
        n_chunk = (int) ((k16_cells + kChunkCells - 1) / kChunkCells);   // (q4: the selected cells' chunks)
        att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, 64));   // 64 query tokens per attention batch
        pacc = dalloc((size_t) att_rows * n_chunk * g.head_dim);
        pm = dalloc((size_t) att_rows * n_chunk);
        pl = dalloc((size_t) att_rows * n_chunk);
        vram().take("buffers: native expert scratch, routing, attention partials (chunk)");
        if (m->q4) {
            const size_t H4 = (size_t) g.hc_dim(), D = (size_t) g.idx_key_dim;
            xn4 = dalloc(T * H4); hg4 = dalloc(T * H4); hlo4 = dalloc(T * (size_t) g.hc_lr);
            hinj4 = dalloc(T * (size_t) g.hc); fo4 = dalloc(T * N);
            hli4 = dalloc(T * (size_t) (g.hc_lr + g.hc));
            qkvz4 = dalloc(T * (size_t) (g.ssm_conv_channels + g.ssm_value_dim));
            qi4 = dalloc(T * (size_t) g.idx_q_heads * D); kr4 = dalloc(T * D);
            sel_cap = (int) std::min<int64_t>(ctx, g.idx_top_k + g.idx_block - 1);
            sel_chunks = (sel_cap + kChunkCells - 1) / kChunkCells;
            maxb4 = (int) (ctx / g.idx_block + 1);
            sc_rows = att_rows / (int) g.n_head;   // the block scores of one attention slice of rows
            isc4 = dalloc((size_t) sc_rows * maxb4);
            sel4 = dalloc_t<int32_t>(T * (size_t) sel_cap);
            nsel4 = dalloc_t<int32_t>(T);
            if (m->ple.layer >= 0 && in_range((size_t) m->ple.layer)) {
                const auto& P = m->ple;
                const size_t E = (size_t) P.n_heads * P.head_dim;
                pemb = dalloc(T * E); pkey = dalloc(T * H4); pval = dalloc(T * N); pgate = dalloc(T * (size_t) g.hc);
                pnorm = dalloc(T * H4);
                const size_t stage = std::max(T * (size_t) P.n_heads * P.trow, T * E * 4);
                CK(cudaMalloc((void**) &ple_raw, stage));
                CK(cudaHostAlloc((void**) &ple_pin, stage, cudaHostAllocDefault));
            }
        }
        vram().take("buffers: Qwen4 hyper-connection / indexer / PLE scratch (chunk)");
        for (const Layer& L : m->layers) {   // the verify windows' GDN inputs (one set, whichever session runs)
            if (L.attn) {
                for (auto* v : {&v_qkv, &v_hc, &v_alpha, &v_beta}) v->push_back(nullptr);
            } else {
                v_qkv.push_back(dalloc((size_t) kVerify * C));
                v_hc.push_back(dalloc((size_t) kVerify * C));
                v_alpha.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
                v_beta.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
            }
        }
        vram().take("buffers: verify windows' GDN inputs (every layer)");
        SW = m->q4 ? g.hc_dim() : g.n_embd;
        // (a split: the block's buffers on the last GPU; the PLE history's copy where the PLE layer is - the first)
        const bool ple_here = m->ple.layer >= 0 && in_range((size_t) m->ple.layer);
        if (mtp_here() && m->q4) {
            xmain4 = dalloc((size_t) kVerify * SW); hmtp4 = dalloc((size_t) SW); xlast4 = dalloc((size_t) SW);
            mcat4 = Kp * N >= (size_t) g.hc * 2 * N ? eparts : dalloc(T * (size_t) g.hc * 2 * N);   // (free before the block's MoE)
        }
        if (m->has_mtp && m->q4 && ple_here) ple_hist_save = dalloc((size_t) m->ple.hist * g.hc_dim() + 1);
        if (mtp_here()) {
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
        }
        vram().take("buffers: MTP block (seeds, logits, PLE history copy)");
        gsets.resize((size_t) n_sess);
        if (!is_twin) {
            sess.resize((size_t) n_sess);
            for (Sess& ss : sess) alloc_session(ss);
        }
        vram().take("sessions: recurrent state + K/V backed at start");
        if (!is_twin) {   // the caches are backed as they fill; the expert placement leaves VRAM for kv_hold_cells of them (all sessions
            // together): SAGUARO_Q36_KV_HOLD=cells, else kv_hold_default
            size_t fr0 = 0, tot0 = 0;
            CK(cudaMemGetInfo(&fr0, &tot0));
            const uint64_t cb = std::max<uint64_t>(1, cell_bytes());
            const char* hv = std::getenv("SAGUARO_Q36_KV_HOLD");
            kv_hold_cells = hv ? std::max<int64_t>(0, std::atoll(hv)) : kvf.win ? (int64_t) ctx : kv_hold_default(*m, ctx, tot0, cb, n_sess);
            kv_hold = (uint64_t) kv_hold_cells * cb;
            if (kvf.win)   // (the spill: the ring's cells in VRAM, every cell's pooled key share)
                kv_hold = (uint64_t) std::min<int64_t>(kv_hold_cells, kvf.ring) * (uint64_t) kvf.cell +
                          (uint64_t) kv_hold_cells * (uint64_t) kvf.pool / (uint64_t) g.idx_block;
            const bool vmm = sess[0].store->cells.vmm;
            const std::string how = vmm ? std::string("backed as a conversation fills (virtual memory)")
                                        : "the whole context carved at load (no virtual memory here: " +
                                              std::string(strata::core::vmm_reason()) + ")";
            std::fprintf(stderr, "saguaro q36: K/V %s, %.1f KB a cell (%zu attention layers%s), %s; VRAM kept for %lld cells "
                         "(%.2f GiB%s)\n", kvf.q8 ? "int8" : "fp32", (double) cb / 1024.0, (size_t) std::count_if(att_off.begin(),
                         att_off.end(), [](long long o) { return o >= 0; }), mtp_here() ? " with the MTP block" : "",
                         how.c_str(),
                         (long long) kv_hold_cells, (double) kv_hold / (1 << 30), n_sess > 1 ? ", all sessions together" : "");
            if (!vmm) kv_hold = 0;   // (carved already)
        }
        if (kvf.win) {   // the spill's slots (shared by the sessions and the layers) and the views the kernels read
            const int rows_per = att_rows / (int) g.n_head;
            max_miss = rows_per * (sel_cap / kvf.R + 2);
            const char* sv = std::getenv("SAGUARO_Q36_KV_SLOTS");
            n_slots = std::max(2 * max_miss + 64, sv ? std::atoi(sv) : 2 * max_miss + 4096);
            CK(cudaMalloc(&kvf.spool, (size_t) n_slots * kvf.R * kvf.rec));
            slot_pt = dalloc_t<int32_t*>((size_t) n_slots);
            stamp = dalloc_t<int32_t>((size_t) n_slots);
            rctl = dalloc_t<int32_t>(4);
            miss_pt = dalloc_t<int32_t*>((size_t) max_miss);
            miss_src = dalloc_t<const uint8_t*>((size_t) max_miss);
            miss_slot = dalloc_t<int32_t>((size_t) max_miss);
            const size_t ns = att_off.size();
            if (is_twin) {   // (a twin's page tables are its own: they name its slots, never the read's engine's)
                tw_pt_ints = sess[0].store->pt_ints;
                tw_pt = dalloc_t<int32_t>((size_t) n_sess * tw_pt_ints);
                CK(cudaMemset(tw_pt, 0xff, (size_t) n_sess * tw_pt_ints * 4));
            }
            std::vector<KvView> hv((size_t) ns * n_sess);
            for (int s_ = 0; s_ < n_sess; ++s_) {
                KvStore& k = *sess[(size_t) s_].store;
                int32_t* pt0 = is_twin ? tw_pt + (size_t) s_ * tw_pt_ints : k.pt;
                int a = 0;
                for (size_t li = 0; li < ns; ++li) {
                    if (att_off[li] < 0) continue;
                    KvView& w = hv[li * n_sess + s_];
                    w.htab = k.host.d_tab;
                    w.hoff = att_off[li];
                    w.pt = pt0 + (size_t) a++ * pt_blocks();
                }
            }
            d_views = dalloc_t<KvView>(hv.size());
            CK(cudaMemcpy(d_views, hv.data(), hv.size() * sizeof(KvView), cudaMemcpyHostToDevice));
            if (!is_twin) std::fprintf(stderr, "saguaro q36: K/V spill: the newest %d cells of a conversation in VRAM (%.2f GiB a session), the "
                         "rest in pinned host memory (%.1f KB a cell), %d slots (%.0f MiB) for the older blocks a step selects\n",
                         kvf.ring, (double) kvf.ring * kvf.cell / (1 << 30), (double) kvf.cell / 1024.0, n_slots,
                         (double) n_slots * kvf.R * kvf.rec / (1 << 20));
        }
        vram().take("K/V spill: slots + views");
        if (n_sess > 1) {   // the batch rows' tables: per state index the session pointers, on the device
            const size_t ns = sess[0].conv.size();
            std::vector<float*> hc(ns * (size_t) n_sess), hs(hc), hp(hc), hh((size_t) n_sess);
            std::vector<uint8_t*> hk(ns * (size_t) n_sess);
            for (size_t li = 0; li < ns; ++li)
                for (int s_ = 0; s_ < n_sess; ++s_) {
                    hc[li * n_sess + s_] = sess[(size_t) s_].conv[li];
                    hs[li * n_sess + s_] = sess[(size_t) s_].S[li];
                    hk[li * n_sess + s_] = sess[(size_t) s_].kv[li];
                    hp[li * n_sess + s_] = sess[(size_t) s_].kpool[li];
                }
            for (int s_ = 0; s_ < n_sess; ++s_) hh[(size_t) s_] = sess[(size_t) s_].ple_hist;
            const std::pair<float***, std::vector<float*>*> tabs[4] = {{&d_conv_tab, &hc}, {&d_S_tab, &hs},
                                                                          {&d_kpool_tab, &hp}, {&d_plehist_tab, &hh}};
            for (const auto& tb : tabs) {
                CK(cudaMalloc((void**) tb.first, tb.second->size() * sizeof(float*)));
                CK(cudaMemcpy((void*) *tb.first, tb.second->data(), tb.second->size() * sizeof(float*),
                              cudaMemcpyHostToDevice));
            }
            CK(cudaMalloc((void**) &d_kv_tab, hk.size() * sizeof(uint8_t*)));
            CK(cudaMemcpy((void*) d_kv_tab, hk.data(), hk.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            d_rcell = dalloc_t<int32_t>(kVerify);
            d_rslot = dalloc_t<int32_t>(kVerify);
            d_rdelta = dalloc_t<int32_t>(kVerify);
            d_gslot = dalloc_t<int32_t>(kVerify);
            d_grow0 = dalloc_t<int32_t>(kVerify);
            d_gcnt = dalloc_t<int32_t>(kVerify);
            CK(cudaHostAlloc((void**) &hrow, 128 * sizeof(int32_t), cudaHostAllocDefault));
            if (mtp_here() && m->q4) {   // Qwen4's batch drafting (mtp_rows4)
                seed4 = dalloc((size_t) kVerify * SW);
                chain4 = dalloc((size_t) n_sess * SW);
                hsel4 = dalloc((size_t) kVerify * g.n_embd);
                logits_mr = dalloc((size_t) kVerify * g.n_vocab);
                pick_mr = dalloc_t<int32_t>(kVerify);
            }
            if (m->has_mtp && m->q4 && ple_here) ple_bank = dalloc((size_t) n_sess * m->ple.hist * g.hc_dim());   // (ple_save_rows)
        }
        if (vision) {
            d_mtab = dalloc_t<int32_t>((size_t) ctx * 3);
            d_map = dalloc_t<int32_t>(T);
            CK(cudaHostAlloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocDefault));
        }
        d_delta = dalloc_t<int32_t>(1);
        vram().take("buffers: batch tables, batch drafting, pictures");
        cur = 0;
        if (is_twin) {   // (the current-session pointers only, for shape: a twin runs batch rows, and writes no session here)
            const Sess& s0 = sess[0];
            conv = s0.conv; S = s0.S; kv = s0.kv; kpool = s0.kpool; ple_hist = s0.ple_hist; hlast = s0.hlast;
        } else {
            load_cur();
        }
        CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        if (!is_twin) std::fprintf(stderr, "saguaro q36: context %d cells, prompt chunk %d%s, %.2f GiB of VRAM free\n", ctx, tmax,
                     mtp_here() ? ", MTP block loaded" : "", (double) fr / (1 << 30));
    }

    /// The recurrent state and the cache to a fresh sequence.
    void reset() {
        const auto& g = m->g;
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
            if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
        }
        CK(cudaMemsetAsync(hlast, 0, (size_t) SW * 4, st));
        if (ple_hist) CK(cudaMemsetAsync(ple_hist, 0, ((size_t) m->ple.hist * g.hc_dim() + 1) * 4, st));
        sess[(size_t) cur].ple_prev.clear();
        CK(cudaStreamSynchronize(st));
        trim_sess(cur, 0);   // (a new conversation: its K/V grows again from nothing)
        for (Engine* P : parts) {
            CK(cudaSetDevice(P->dev));
            P->reset();
        }
        if (!parts.empty()) CK(cudaSetDevice(dev));
        pos = 0;
        sess[(size_t) cur].pos = 0;
        set_delta(0);
    }

    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T, q8);
        apply(w, q8, out, T);
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// cuBLAS's FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= kGemmT) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        static const bool blas_f32 = std::getenv("SAGUARO_Q36_BLAS_F32") != nullptr;   // the hipBLAS / cuBLAS SGEMM (A/B)
        if (!blas_f32 && n_in % 4 == 0) {
            // K split so that about 128 blocks run (the partials summed in a fixed order: deterministic); TM = 4 rows per
            // thread for the 256-wide router, 1 for the narrow ones (alpha / beta 32, the gate 1)
            const int tm = n_out > 64 ? 4 : 1;
            const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
            const int want = std::max(1, std::min(kSplitK, 128 / std::max(1, gx * gy)));
            const int kz = (n_in / want + 15) / 16 * 16;
            const int splits = (n_in + kz - 1) / kz;
            if (splits > 1 && (size_t) splits * T * n_out > sk_cap) {
                std::fprintf(stderr, "saguaro q36: f32mm split-K partials past their buffer (%d x %d x %d)\n", splits, T, n_out);
                std::exit(1);
            }
            float* dst = splits > 1 ? sk_part : out;
            if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            if (splits > 1)
                k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "saguaro q36: cublasSgemm failed\n");
            std::exit(1);
        }
    }

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections as GEMMs (prefill::Gemm::native: the GGUF
    /// blocks dequantized to FP16, the activations FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    void prep(const float* xin, int n, int T, void* q) {
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) n * T), kThreads, 0, st>>>(xin, x16, (int64_t) n * T);
        else quant(xin, n, T, q);
    }
    void apply(const Mat& w, const void* q, float* out, int T) {
        if (T > kGemmT) gemm.native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
        else mmq(w, q, out, T);
    }
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x.
    void quant(const float* xin, int n, int T, void* q) { K::native_quantize_q8_1(xin, q, n * T, 1, st); }
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (SAGUARO_Q36_VERIFY=1 compares)
    bool fast_k = std::getenv("SAGUARO_Q36_OLD_KERNELS") == nullptr;
    bool verify_k = std::getenv("SAGUARO_Q36_VERIFY") != nullptr;
    float* vbuf = nullptr;                       // verify scratch
    long long v_calls = 0, v_bad = 0;
    std::map<std::string, long long> v_by;   // mismatches per check
    void verify_cmp(const char* what, const float* a, const float* b, size_t n, const std::string& tag = "") {
        CK(cudaStreamSynchronize(st));
        std::vector<float> ha(n), hb(n);
        CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        if (std::memcmp(ha.data(), hb.data(), n * 4) != 0) {
            ++v_bad;
            size_t i = 0;
            while (i < n && std::memcmp(&ha[i], &hb[i], 4) == 0) ++i;
            if (++v_by[what] <= 3)
                std::fprintf(stderr, "saguaro q36 VERIFY MISMATCH %s%s: first at %zu of %zu: new %g old %g (bits %08x %08x)\n", what,
                             tag.c_str(), i, n, (double) ha[i], (double) hb[i], *(unsigned*) &ha[i], *(unsigned*) &hb[i]);
        }
    }
    /// A Q8_0 matrix that is not on the packed decode kernel (the shared expert, attention k / v: fewer than 2048
    /// rows) for T <= 8 columns: one warp per row (q36k::k_q8_rows) in place of the 4-warp block of
    /// native_small_mmvq_kernel; the same bits.
    bool q8_small(const Mat& w, const void* q, float* out, int T) {
        if (!fast_k || w.type != 8 || T < 1 || T > 8 || w.n_in % 32 != 0) return false;
        if (K::native_q8_0_packed_eligible(w.n_in, w.n_out) && K::native_q8_0_packed_enabled()) return false;
        const int nb = w.n_in / 32;
        if (nb > 64) return false;
        const void* wp = w.d;
        const half* dpl = nullptr;
        const int NJ = nb <= 32 ? 1 : 2;
#define Q36_Q8(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (NJ == 1) q36k::launch_q8_rows<NCV, 1, false>(wp, dpl, q, out, nb, w.n_out, st);                  \
        else q36k::launch_q8_rows<NCV, 2, false>(wp, dpl, q, out, nb, w.n_out, st);                          \
        break;
        switch (T) { Q36_Q8(1) Q36_Q8(2) Q36_Q8(3) Q36_Q8(4) Q36_Q8(5) Q36_Q8(6) Q36_Q8(7) Q36_Q8(8) }
#undef Q36_Q8
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, vbuf + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                               nc, st);
            }
            verify_cmp("q8_small", out, vbuf, (size_t) T * w.n_out,
                       " n_in " + std::to_string(w.n_in) + " n_out " + std::to_string(w.n_out) + " T " + std::to_string(T));
        }
        return true;
    }
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input h is
    // already quantized in xq (k_moe_out_small of the layer before), xq_post = the MoE input h is (k_add_rms_q)
    bool xq_ready = false, xq_post = false;
    void* vq = nullptr;
    void verify_q8(const char* what, const float* hsrc, int T, const std::string& tag) {
        const int N = (int) m->g.n_embd;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        if (!vq) CK(cudaMalloc(&vq, qb * 8));
        K::native_quantize_q8_1(hsrc, vq, N * T, 1, st);
        const long long before = v_bad;
        verify_cmp(what, (const float*) xq, (const float*) vq, qb * (size_t) T / 4, tag);
        if (v_bad != before && std::getenv("SAGUARO_Q36_VDEBUG") && v_by[what] <= 2) {   // a mismatching block, on the host
            std::vector<uint8_t> a(qb * (size_t) T), b(qb * (size_t) T);
            std::vector<float> hv((size_t) N * T);
            CK(cudaMemcpy(a.data(), xq, a.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), vq, b.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), hsrc, hv.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t o = 0; o < a.size(); o += 36)
                if (std::memcmp(&a[o], &b[o], 36) != 0) {
                    const size_t blk = o / 36;
                    float v[32], t[32];
                    for (int l = 0; l < 32; ++l) v[l] = t[l] = hv[blk * 32 + (size_t) l];
                    for (int off = 16; off > 0; off >>= 1) {   // the xor butterfly, lane by lane
                        float u[32];
                        for (int l = 0; l < 32; ++l) u[l] = t[l] + t[l ^ off];
                        std::memcpy(t, u, sizeof(u));
                    }
                    unsigned ds_a, ds_b;
                    const __half t0h = __float2half(t[0]);   // host side: __half_as_ushort is __device__ only
                    unsigned short t0bits;
                    std::memcpy(&t0bits, &t0h, sizeof(t0bits));
                    std::memcpy(&ds_a, &a[o], 4);
                    std::memcpy(&ds_b, &b[o], 4);
                    std::fprintf(stderr, "VDEBUG block %zu: ds new %08x old %08x, qs bytes %s, cpu butterfly sum %.9g (half %04x)\n",
                                 blk, ds_a, ds_b, std::memcmp(&a[o + 4], &b[o + 4], 32) == 0 ? "equal" : "DIFFER", (double) t[0],
                                 (unsigned) t0bits);
                    break;
                }
        }
    }
    void prep_in(int T) {
        if (xq_ready && T <= kGemmT) {
            xq_ready = false;
            return;
        }
        xq_ready = false;
        prep(h, (int) m->g.n_embd, T, xq);
    }
    void add_rms_post(const Layer& L, int T) {
        const int N = (int) m->g.n_embd;
        xq_post = false;
        if (fast_k && T <= kGemmT) {
            if (verify_k) {
                if (!vx_) {
                    CK(cudaMalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                    CK(cudaMalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
                }
                CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
                k_add_rms<<<T, kThreads, 0, st>>>(vx_, y, L.post_norm, vh_, N, m->eps);
            }
            q36k::k_add_rms_q<<<T, 256, 0, st>>>(x, y, L.post_norm, h, (q36k::QB*) xq, N, m->eps);
            xq_post = true;
            if (verify_k) {
                verify_cmp("add_rms x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                verify_cmp("add_rms h", h, vh_, (size_t) T * N, " T " + std::to_string(T));
                verify_q8("add_rms q8", h, T, " T " + std::to_string(T));
            }
            return;
        }
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
    }
    /// The shared expert's gate + up + SwiGLU + q8_1 image (into q8) for T <= 4 rows in one launch (q36k::k_sh_gu), else false.
    bool shared_gu(const Layer& L, int T) {
        const int FS = (int) m->g.n_ff_shexp;
        const Mat &a = L.sh_gate, &b = L.sh_up;
        if (!fast_k || T < 1 || T > 4 || a.type != 8 || b.type != 8 || a.n_in != b.n_in || a.n_out != FS || b.n_out != FS ||
            a.n_in % 32 != 0 || a.n_in / 32 > 64 || a.n_in / 32 <= 32 || FS % 32 != 0 ||
            (K::native_q8_0_packed_eligible(a.n_in, a.n_out) && K::native_q8_0_packed_enabled()))
            return false;
        const int nb = a.n_in / 32;
        const dim3 grid((unsigned) (FS / 32));
        const bool pkd = false;
        const uint8_t* wa = a.d;
        const uint8_t* wb = b.d;
        const half* da = nullptr;
        const half* db = nullptr;
#define Q36_SH(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (pkd)                                                                                             \
            q36k::k_sh_gu<NCV, 2, true><<<grid, 1024, 0, st>>>(wa, da, wb, db, (const q36k::QB*) xq,        \
                                                               (q36k::QB*) q8, nb, FS);                      \
        else                                                                                                 \
            q36k::k_sh_gu<NCV, 2, false><<<grid, 1024, 0, st>>>(wa, nullptr, wb, nullptr, (const q36k::QB*) xq, \
                                                                (q36k::QB*) q8, nb, FS);                     \
        break;
        switch (T) { Q36_SH(1) Q36_SH(2) Q36_SH(3) Q36_SH(4) }
#undef Q36_SH
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            if (!vq) CK(cudaMalloc(&vq, K::native_q8_1_bytes(m->g.n_embd, 1) * 8));
            float* vg = vbuf;
            float* vu = vbuf + (size_t) 8 * FS;
            mmq_ref(a, xq, vg, T);
            mmq_ref(b, xq, vu, T);
            K::native_swiglu_quantize_q8_1(vg, vu, vq, FS, T, st);
            verify_cmp("shared_gu q8", (const float*) q8, (const float*) vq, K::native_q8_1_bytes(FS, 1) * (size_t) T / 4,
                       " T " + std::to_string(T));
        }
        return true;
    }
    /// The old products (native MMVQ), for the checks.
    void mmq_ref(const Mat& w, const void* q, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out, nc, st);
        }
    }
    void group_old(const Layer& L, const int32_t* slot_of, int T, unsigned long long* o_ptr, int32_t* o_start, int32_t* o_ng,
                   int32_t* o_dst, int32_t* o_tok) {
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (slot_of)
            k_group_hy<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, slot_of, L.blobs, L.stride, o_ptr, o_start,
                                               o_ng, o_dst, o_tok);
        else
            k_group<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, L.blobs, L.stride, o_ptr, o_start, o_ng, o_dst,
                                            o_tok);
    }
    /// VERIFY: the old grouping of the current `ids` into scratch, compared with grp_ptr / grp_start / n_groups / ent_dst / ent_tok.
    void group_verify(const Layer& L, const int32_t* slot_of, int T) {
        if (!vgrp) CK(cudaMalloc((void**) &vgrp, 2048));
        unsigned long long* o_ptr = (unsigned long long*) vgrp;
        int32_t* o_start = (int32_t*) (o_ptr + 65);
        int32_t* o_ng = o_start + 66;
        int32_t* o_dst = o_ng + 2;
        int32_t* o_tok = o_dst + 64;
        group_old(L, slot_of, T, o_ptr, o_start, o_ng, o_dst, o_tok);
        CK(cudaStreamSynchronize(st));
        int nn = 0, no = 0;
        CK(cudaMemcpy(&nn, n_groups, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&no, o_ng, 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        bool bad = nn != no;
        if (!bad) {
            std::vector<unsigned long long> a((size_t) nn + 1), b((size_t) nn + 1);
            std::vector<int32_t> sa((size_t) nn + 1), sb((size_t) nn + 1), da(64), db(64), ta(64), tb(64);
            CK(cudaMemcpy(a.data(), grp_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sa.data(), grp_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), o_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            const int tot = sa[(size_t) nn];
            CK(cudaMemcpy(da.data(), ent_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(db.data(), o_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ta.data(), ent_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tb.data(), o_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            bad = std::memcmp(a.data(), b.data(), (size_t) nn * 8) != 0 ||
                  std::memcmp(sa.data(), sb.data(), ((size_t) nn + 1) * 4) != 0 ||
                  std::memcmp(da.data(), db.data(), (size_t) tot * 4) != 0 ||
                  std::memcmp(ta.data(), tb.data(), (size_t) tot * 4) != 0;
        }
        if (bad) {
            ++v_bad;
            if (v_bad <= 20) std::fprintf(stderr, "saguaro q36 VERIFY MISMATCH group (T %d, groups %d vs %d)\n", T, nn, no);
        }
    }
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in logits_r.
    /// `slot_of`: the hybrid mode's slot table (null: every expert resident).  Returns false when the old kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld) {
        const int Kp = (int) m->top_k;
        grouped_by_route = false;
        if (!fast_k || T > 8 || m->g.n_expert != 256 || Kp != 8) return false;
        if (slot_of)
            q36k::k_route_group<true><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, slot_of, L.blobs, L.stride, grp_ptr,
                                                                 grp_start, n_groups, ent_dst, ent_tok);
        else
            q36k::k_route_group<false><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, nullptr, L.blobs, L.stride, grp_ptr,
                                                                  grp_start, n_groups, ent_dst, ent_tok);
        grouped_by_route = true;
        if (verify_k) {
            // the old top-k into scratch, the ids / weights compared, then the old grouping of the new ids
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            int32_t* vid = (int32_t*) (vbuf + 8 * 8192);
            float* vw = vbuf + 8 * 8192 + 64;
            K::native_router_topk(logits_r, vid, vw, 256, Kp, T, st);
            verify_cmp("route ids", (const float*) ids, (const float*) vid, (size_t) T * Kp, " T " + std::to_string(T));
            verify_cmp("route weights", ewts, vw, (size_t) T * Kp, " T " + std::to_string(T));
            group_verify(L, slot_of, T);
        }
        return true;
    }
    /// The routed entries of T rows grouped per expert (k_group; with slot_of the hybrid mode's k_group_hy).
    void group_entries(const Layer& L, const int32_t* slot_of, int T) {
        if (grouped_by_route) {   // route_group did it
            grouped_by_route = false;
            return;
        }
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (fast_k && n_ent <= 64) {
            if (slot_of)
                q36k::k_group_small<true><<<1, 64, 0, st>>>(ids, n_ent, Kp, slot_of, L.blobs, L.stride, grp_ptr, grp_start,
                                                            n_groups, ent_dst, ent_tok);
            else
                q36k::k_group_small<false><<<1, 64, 0, st>>>(ids, n_ent, Kp, nullptr, L.blobs, L.stride, grp_ptr, grp_start,
                                                             n_groups, ent_dst, ent_tok);
            if (verify_k) group_verify(L, slot_of, T);
            return;
        }
        group_old(L, slot_of, T, grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
    }
    void* vgrp = nullptr;
    float *vx_ = nullptr, *vh_ = nullptr;
    /// The MoE block's end (k_moe_out) for T rows.
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate, const float* wn, float* hout, int sgs = 1) {
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        float* const x = moe_dst ? moe_dst : this->x;   // (the residual, or q4's FFN output)
        const bool small = fast_k && T <= 8 && N <= 2048 && N % 256 == 0 && Kp <= 15;
        if (small && verify_k) {
            if (!vx_) {
                CK(cudaMalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                CK(cudaMalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
            }
            CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
            k_moe_out<<<T, kThreads, 0, st>>>(vx_, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, vh_, N, m->eps);
        }
        if (small) {
            const bool mkq = wn != nullptr && hout == h;   // the next layer's input, quantized here
            q36k::k_moe_out_small<<<T, 1024, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps,
                                                      mkq ? (q36k::QB*) xq : nullptr);
            xq_ready = mkq;
            if (verify_k) {
                if (mkq) verify_q8("moe_out q8", hout, T, " T " + std::to_string(T));
                verify_cmp("moe_out x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                if (wn) verify_cmp("moe_out h", hout, vh_, (size_t) T * N, " T " + std::to_string(T));
            }
            return;
        }
        xq_ready = false;
        k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps);
    }
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* q, float* out, int T) {
        if (q8_small(w, q, out, T)) return;
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in,
                           w.n_out, nc, st);
        }
    }

    // ---- Qwen4 (m->q4): x is the [T][hc][N] residual; a mixer before each block makes the block's input
    /// out [T][n_out] = W in [T][n_in] for a Lin (f32 or GGUF blocks).
    void lin(const Lin& w, const float* in, float* out, int T) {
        if (w.f) f32mm(w.f, in, out, w.n_in, w.n_out, T);
        else mm(w.m, in, out, T);
    }
    /// The hyper-connection mixer (llama.cpp's build_hc_mix): `out` = the mean over the streams of the normed residual
    /// gated by sigmoid(up(silu(down(xn) / hc))); with `inj` its scatter weights into hinj4.
    void hc_mix(const float* norm, const Lin& down, const Lin& up, const Lin* inj, int T, float* out,
                const Lin* dinj = nullptr) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, HC = (int) g.hc;
        k_hc_norm<<<dim3(HC, T), kThreads, 0, st>>>(x, norm, xn4, N, m->eps);
        const bool merged = dinj != nullptr && dinj->n_out > 0;
        if (merged) {   // one product, then the down rows and the inject rows
            lin(*dinj, xn4, hli4, T);
            k_split_cols<<<grid1((int64_t) T * dinj->n_out), kThreads, 0, st>>>(hli4, hlo4, (int) g.hc_lr, hinj4, HC,
                                                                              (int64_t) T * dinj->n_out);
        } else {
            lin(down, xn4, hlo4, T);
        }
        k_silu_scale<<<grid1((int64_t) T * g.hc_lr), kThreads, 0, st>>>(hlo4, (int64_t) T * g.hc_lr, 1.0f / (float) HC);
        lin(up, hlo4, hg4, T);
        k_hc_mix<<<grid1((int64_t) T * N), kThreads, 0, st>>>(xn4, hg4, out, N, HC, (int64_t) T * N);
        if (inj && !merged) lin(*inj, xn4, hinj4, T);
        xq_ready = xq_post = false;   // `out` is new: its q8_1 image is made where it is read
    }
    /// q4 PLE, host side, before a forward of T tokens: each token's n-gram rows (llama.cpp's llm_graph_input_ple: an EOS
    /// or a missing predecessor cuts the window to EOS), gathered from the mapped table into the device staging; the
    /// session's last tokens move on.  Call with the stream idle (the pinned staging is reused).
    void ple_stage(const int32_t* toks, int T, const int* slots = nullptr) {
        const auto& P = m->ple;
        if (P.layer < 0) return;
        std::vector<int32_t> pic;   // (the chunk's ids with its picture cells as ple.image_token_id)
        if (slots) {   // batch rows: one token of each row's session
            std::vector<int32_t> ids, one;
            for (int r = 0; r < T; ++r) {
                std::vector<int32_t>& pv = sess[(size_t) slots[r]].ple_prev;
                strata::qwen35::q4ref::ple_rows(toks + r, 1, pv, P.ngram, P.per_gram, P.eos, P.mult, P.offs, P.vocab, one);
                ids.insert(ids.end(), one.begin(), one.end());
                pv.push_back(toks[r]);
                if ((int) pv.size() > P.ngram - 1) pv.erase(pv.begin());
            }
            ple_row_ids = ids;
        } else {
            // a picture's cells hash as ple.image_token_id (llama.cpp: an embedding row has no token id of its own)
            if (img_active && pos < (int64_t) img_map.size()) {
                pic.assign(toks, toks + T);
                if (strata::qwen35::q4ref::ple_picture_ids(pic.data(), T, img_map, pos, (int32_t) P.img)) toks = pic.data();
            }
            strata::qwen35::q4ref::ple_rows(toks, T, sess[(size_t) cur].ple_prev, P.ngram, P.per_gram, P.eos, P.mult, P.offs,
                                            P.vocab, ple_row_ids);
        }
        std::vector<int32_t> seq;   // (batch rows read no current session: a twin's thread may run them beside the read)
        if (!slots) {
            seq = sess[(size_t) cur].ple_prev;
            seq.insert(seq.end(), toks, toks + T);
        }
        const size_t nr = ple_row_ids.size();
        if (P.gpu_dequant) {
            for (size_t r = 0; r < nr; ++r) std::memcpy(ple_pin + r * P.trow, P.table + (size_t) ple_row_ids[r] * P.trow, P.trow);
            CK(cudaMemcpyAsync(ple_raw, ple_pin, nr * P.trow, cudaMemcpyHostToDevice, st));
        } else {
            float* f = (float*) ple_pin;
            for (size_t r = 0; r < nr; ++r) {
                const uint8_t* row = P.table + (size_t) ple_row_ids[r] * P.trow;
                float* o = f + r * P.head_dim;
#if defined(SAGUARO_Q36_CPU_POOL)
                if (P.host_ggml) {
                    strata::kernels::cpu::native_row_to_f32(P.ttype, row, o, P.head_dim);
                    continue;
                }
#endif
                for (int e = 0; e < P.head_dim; ++e) {
                    if (P.ttype == 0) std::memcpy(o + e, row + 4 * e, 4);
                    else if (P.ttype == 1) o[e] = f16_to_f32((uint16_t) (row[2 * e] | (row[2 * e + 1] << 8)));
                    else if (P.ttype == 30) o[e] = bf16_to_f32((uint16_t) (row[2 * e] | (row[2 * e + 1] << 8)));
                    else {   // Q8_0
                        const uint8_t* b = row + (e / 32) * 34;
                        o[e] = f16_to_f32((uint16_t) (b[0] | (b[1] << 8))) * (float) (int8_t) b[2 + e % 32];
                    }
                }
            }
            CK(cudaMemcpyAsync(ple_raw, ple_pin, nr * P.head_dim * 4, cudaMemcpyHostToDevice, st));
        }
        if (!slots) {
            seq.erase(seq.begin(), seq.end() - std::min<size_t>(seq.size(), (size_t) P.ngram - 1));
            sess[(size_t) cur].ple_prev = seq;
        }
    }
    /// q4 PLE on the residual x for T rows (the staged rows): x += gated value + SiLU(dilated conv of its norm).
    void ple_apply(int T) {
        const auto& g = m->g;
        const auto& P = m->ple;
        const int N = (int) g.n_embd, HC = (int) g.hc;
        const int64_t E = (int64_t) P.n_heads * P.head_dim;
        if (P.gpu_dequant) K::iq_dequant_f32(P.ttype, ple_raw, (int64_t) T * E, pemb, st);
        else CK(cudaMemcpyAsync(pemb, ple_raw, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, st));
        lin(P.key, pemb, pkey, T);
        lin(P.value, pemb, pval, T);
        k_ple_gate<<<dim3(HC, T), kThreads, 0, st>>>(pkey, x, P.nkey, P.nquery, pgate, N, m->eps);
        k_ple_norm<<<dim3(HC, T), kThreads, 0, st>>>(pval, pgate, P.nconv, pnorm, N, m->eps);
        k_ple_conv<<<grid1((int64_t) HC * N), kThreads, 0, st>>>(pnorm, pval, pgate, P.conv, ple_hist, x, T, N, HC, P.kern,
                                                                 P.ngram, P.hist, rows_mode ? d_plehist_tab : nullptr,
                                                                 rows_mode ? d_rslot : nullptr);
    }
    /// x[t][c] += blk[t] * 2 sigmoid(hinj4[t][c] / hc) (llama.cpp's build_hc_combine).
    void hc_combine(const float* blk, int T) {
        const auto& g = m->g;
        const int64_t n = (int64_t) T * g.hc * g.n_embd;
        k_hc_combine<<<grid1(n), kThreads, 0, st>>>(x, blk, hinj4, (int) g.n_embd, (int) g.hc, n);
    }
    /// The QSA indexer of attention layer li for T rows at *dpos (p0 on the host): the raw keys cached, the blocks they
    /// complete pooled, the queries normed and rotated.  Then sel4 / nsel4 per row; true when the rows need the
    /// selected-cell attention (some row sees more cells than the budget).
    bool qsa_select(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, const RowSel& rsel) {
        const auto& g = m->g;
        const int D = (int) g.idx_key_dim, Hi = (int) g.idx_q_heads, R = (int) g.idx_block, TK = (int) g.idx_top_k;
        Q4Rows rs;   // batch rows: each row's cell and session caches
        if (rows_mode) {
            rs.cell = rsel.cell;
            rs.slot = rsel.slot;
            rs.kv = d_kv_tab + li * n_sess;
            rs.kpool = d_kpool_tab + li * n_sess;
        }
        uint8_t* own_kv = rows_mode ? nullptr : kv[li];
        float* own_pool = rows_mode ? nullptr : kpool[li];
        pmk(kPrIdxProj);
        lin(L.ik, h, kr4, T);
        lin(L.iq, h, qi4, T);
        k_idx_store<<<T, kThreads, 0, st>>>(kr4, own_kv, kvl(li), D, dpos, rs, views(li), cur);
        Q4Pos mp;   // the rotary positions as the attention's (k_attn_prep): a picture prompt's table, else cell + offset
        mp.mtab = mtab_now;
        mp.delta = d_delta;
        mp.rdelta = rows_mode ? rsel.delta : nullptr;
        k_idx_pool<<<T, kThreads, 0, st>>>(own_kv, own_pool, kvf, L.ik_norm, D, R, m->n_rot, dpos, m->rope_base, m->eps, rs, mp);
        k_idx_q<<<dim3(Hi, T), kThreads, 0, st>>>(qi4, L.iq_norm, D, m->n_rot, dpos, m->rope_base, m->eps, rs, mp);
        // eager: the host knows the widest row; a graph is captured for any position
        if (!graph_mode && p0 + T <= (int64_t) TK + R - 1) return false;
        const int used_b = graph_mode ? maxb4 : (int) std::min<int64_t>(maxb4, (p0 + T) / R + 1);
        for (int t0 = 0; t0 < T; t0 += sc_rows) {
            const int nt = std::min(sc_rows, T - t0);
            pmk(kPrIdxScore);
            k_idx_score<<<dim3((unsigned) ((used_b + 7) / 8), nt), kThreads, 0, st>>>(qi4, own_pool, kvf.pool, isc4, maxb4, Hi, D, R, TK,
                                                                                    dpos, t0, rs);
            pmk(kPrIdxSelect);
            k_idx_select<<<nt, 1024, 0, st>>>(isc4, maxb4, R, TK, dpos, t0, sel4, nsel4, sel_cap, rs);
        }
        return true;
    }

    /// The spill: the old blocks rows t0 .. t0 + nt - 1 selected (sel4) read into slots before their attention.
    void kv_resolve(size_t li, int t0, int nt, const int32_t* dpos, const RowSel& rs) {
        const int M = std::min(max_miss, nt * (sel_cap / kvf.R + 2));
        k_res_begin<<<1, 1, 0, st>>>(rctl);
        k_res_mark<<<dim3((unsigned) ((sel_cap + 255) / 256), nt), 256, 0, st>>>(sel4, nsel4, sel_cap, t0, dpos, rs, views(li),
                                                                                cur, kvf, rctl, stamp, miss_pt, miss_src, M);
        k_res_assign<<<(unsigned) ((M + 255) / 256), 256, 0, st>>>(rctl, stamp, slot_pt, miss_pt, miss_slot, M, n_slots);
        k_res_copy<<<(unsigned) M, 128, 0, st>>>(rctl, miss_src, miss_slot, kvf, M);
    }

    /// The prompt's delta rule with 8 row groups (k_gdn_seq_cols<8>) when the card cannot hold every block of 16 at once
    /// but can of 8 (T4: 40 SMs x 1024 threads); SAGUARO_Q36_GDN_RG=8 / 16 forces one.
    int gdn_rg = 0;
    bool gdn_rg8(int HV) {
        if (gdn_rg == 0) {
            const char* v = std::getenv("SAGUARO_Q36_GDN_RG");
            int sms = 0, thr = 0;
            CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            CK(cudaDeviceGetAttribute(&thr, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
            const long long room = (long long) sms * thr, need16 = (long long) HV * kGdnColGroups * 32 * 16;
            gdn_rg = v ? (std::atoi(v) == 8 ? 8 : 16) : (need16 > room && need16 / 2 <= room ? 8 : 16);
        }
        return gdn_rg == 8;
    }
    /// A prompt chunk's selected-cell attention on tensor cores (k_attn_part_sel_tc): CUDA sm_70+, int8 K / V with 64
    /// values a scale; SAGUARO_Q36_SEL_TC=0 keeps the FP32 kernel.
    int sel_tc_on = -1;
    bool sel_tc() {
        if (sel_tc_on < 0) {
            int cc = 0;
            CK(cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev));
            const char* v = std::getenv("SAGUARO_Q36_SEL_TC");
#if defined(SAGUARO_USE_HIP) || defined(__HIPCC__)
            cc = 0;
#endif
            sel_tc_on = cc >= 7 && kvf.q8 && !kvf.kf16 && kvf.grp == 64 && !(v && std::string(v) == "0") ? 1 : 0;
#if !defined(SAGUARO_USE_HIP) && !defined(__HIPCC__)
            if (sel_tc_on)   // (32 KB a block: two an SM where the carveout gives shared memory all of it)
                CK(cudaFuncSetAttribute(k_attn_part_sel_tc<8>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
#endif
        }
        return sel_tc_on == 1;
    }
    /// A prompt chunk's MMQ experts of layer li run without the host sync on their row count: not hybrid (its scores count
    /// the rows on the host), and every tile width / grid gives the same outputs on every visible GPU (mmq::whole_tiles:
    /// no stream-k split of a tile along K).  SAGUARO_Q36_MMQ_SYNC=1: the sync as before.
    std::vector<signed char> mmq_ns;   // per state index: -1 unknown, 0 / 1
    int32_t* rmax_hint = nullptr;      // pinned, per state index: the rows of the last chunk's busiest expert (a guess)
    bool mmq_nosync(const Layer& L, size_t li) {
        static const bool off = [] {
            const char* v = std::getenv("SAGUARO_Q36_MMQ_SYNC");
            return v && v[0] == '1';
        }();
        if (off || lhy(li)) return false;
        if (mmq_ns.empty()) {
            mmq_ns.assign(m->layers.size() + 1, -1);
            CK(cudaHostAlloc((void**) &rmax_hint, mmq_ns.size() * sizeof(int32_t), cudaHostAllocDefault));
            std::memset(rmax_hint, 0, mmq_ns.size() * sizeof(int32_t));
        }
        signed char& v = mmq_ns[li];
        if (v < 0) {
            const int ne = (int) m->g.n_expert;
            v = MMQ::whole_tiles(L.L.gu_type, 2 * (int64_t) m->g.n_ff, ne) && MMQ::whole_tiles(L.L.d_type, (int64_t) m->g.n_embd, ne)
                    ? 1 : 0;
            if (!v || li == m->layers.size())
                std::fprintf(stderr, "saguaro q36: GPU %d, %s %zu: prompt MMQ %s\n", dev, li == m->layers.size() ? "MTP block" : "layer",
                             li, v ? "without a host sync (every tile width the same outputs)" : "sized by a host sync a chunk");
        }
        return v == 1;
    }
    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
        const int C = (int) g.ssm_conv_channels;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        tr(2, "layer %zu (%d rows%s%s): %s", li, T, verify ? ", verify" : "", rows_mode ? ", batch rows" : "",
           L.attn ? "attention" : "GDN");
        if (!L.attn) {
            float* qkv_b = verify ? v_qkv[li] : qkv;
            float* hc_b = verify ? v_hc[li] : hc;
            float* al_b = verify ? v_alpha[li] : alpha;
            float* be_b = verify ? v_beta[li] : beta;
            pmk(kPrGdnIn);
            prep_in(T);
            if (L.qkvz.d) {   // merged [qkv | z]
                apply(L.qkvz, xq, qkvz4, T);
                k_split_cols<<<grid1((int64_t) T * L.qkvz.n_out), kThreads, 0, st>>>(qkvz4, qkv_b, C, z, L.qkvz.n_out - C,
                                                                                   (int64_t) T * L.qkvz.n_out);
            } else {
                apply(L.qkv, xq, qkv_b, T);
                apply(L.zg, xq, z, T);
            }
            if (T <= kGemmT) {
                k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N,
                                                                      HV);
            } else {
                f32mm(L.alpha, h, al_b, N, HV, T);
                f32mm(L.beta, h, be_b, N, HV, T);
                k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
            }
            if (rows_mode) {   // batch rows: a slot's rows (one, or a verify window's two) in sequence on its own state
                k_conv_seq<<<dim3(C / 128, rows_G), 128, 0, st>>>(nullptr, qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, 1,
                                                                  !verify, d_conv_tab + li * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, rows_G), dim3(128, 4), 0, st>>>(nullptr, hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps,
                                                                     gdn_y, HK, HV, 1, !verify, d_S_tab + li * n_sess,
                                                                     d_gslot, d_grow0, d_gcnt, m->gdn_zsig);
            } else {
                // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step and a
                // verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.  (Strata's
                // fused single-token kernels are not used here: fused_gdn_conv_l2's 4-tap sum contracts into FMAs
                // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn into a
                // flipped near-tie later; with them the KL is the same, 1.05x / 0.81x the floor, but MTP would not be exact.)
                // a prompt chunk: tiles of kConvTile tokens side by side (tile mode); else one block per head walks the tokens
                const int tiles = (fast_k && T > kGemmT && !verify) ? (T + kConvTile - 1) / kConvTile : 1;
                pmk(kPrGdnConv);
                k_conv_seq<<<dim3(C / 128, tiles), 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
                pmk(kPrGdnRec);
                if (T > kGemmT && !verify) {   // a prompt chunk: the column-split delta rule, then the norm
                    if (gdn_rg8(HV))
                        k_gdn_seq_cols<8><<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 8), 0, st>>>(
                            S[li], hc_b, C, al_b, be_b, gdn_y, HK, HV, T);
                    else
                        k_gdn_seq_cols<16><<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(
                            S[li], hc_b, C, al_b, be_b, gdn_y, HK, HV, T);
                    pmk(kPrGdnNorm);
                    k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV, m->gdn_zsig);
                } else {   // decode, verify windows and commits: one kernel, so a window's rows are a decode step's rows
                    k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                                                           T, !verify, nullptr, nullptr, nullptr, nullptr, m->gdn_zsig);
                }
            }
            pmk(kPrGdnOut);
            mm(L.ssm_out, gdn_y, y, T);
        } else {
            pmk(kPrAttQkv);
            prep_in(T);
            apply(L.wq, xq, qg, T);
            apply(L.wk, xq, kx, T);
            apply(L.wv, xq, vx, T);
            RowSel rs;
            if (rows_mode) {
                rs.cell = d_rcell;
                rs.slot = d_rslot;
                rs.delta = d_rdelta;
                rs.kv = d_kv_tab + li * n_sess;
            }
            pmk(kPrAttPrep);
            k_attn_prep<<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate, rows_mode ? nullptr : kv[li],
                                                              H, HKV, HD, m->n_rot, dpos, kvl(li),
                                                              m->rope_base, m->eps, d_delta, mtab_now, rs, views(li), cur);
            if (m->q4 && qsa_select(L, li, T, p0, dpos, graph_mode, rs)) {
                // QSA: each row attends to its selected cells (the tail, then the budget's best blocks)
                pmk(kPrAttSel);
                const int rows_per = att_rows / H;
                for (int t0 = 0; t0 < T; t0 += rows_per) {
                    const int nt = std::min(rows_per, T - t0);
                    if (kvf.win) kv_resolve(li, t0, nt, dpos, rs);
                    // the query heads of a KV head in one block (each selected record read once for them, the same
                    // bits); SAGUARO_Q36_SEL_PER_HEAD=1: a block per query head (the old kernel)
                    static const bool per_head = std::getenv("SAGUARO_Q36_SEL_PER_HEAD") != nullptr;
                    if (!per_head && T > kGemmT && sel_tc() && HD == 256 && H == 8 * HKV)
                        k_attn_part_sel_tc<8><<<dim3(sel_chunks, nt * HKV), 128, 0, st>>>(
                            q, rows_mode ? nullptr : kv[li], kvf, sel4, nsel4, sel_cap, t0, H, HKV,
                            1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs, dpos, views(li), cur);
                    else if (!per_head && HD == 256 && H == 8 * HKV)
                        k_attn_part_sel_g<8><<<dim3(sel_chunks, nt * HKV), kChunkCells, 0, st>>>(
                            q, rows_mode ? nullptr : kv[li], kvf, sel4, nsel4, sel_cap, t0, H, HKV,
                            1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs, dpos, views(li), cur);
                    else
                        k_attn_part_sel<<<dim3(sel_chunks, nt * H), kChunkCells, 0, st>>>(
                            q, rows_mode ? nullptr : kv[li], kvf, sel4, nsel4, sel_cap, t0, H, HKV,
                            1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs, dpos, views(li), cur);
                    k_attn_merge_sel<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, nsel4, t0, H, n_chunk, att);
                }
            } else if (T > kGemmT) {
                // a prompt chunk: scores = Q K^T and out = P V as FP16 GEMMs (FP32 accumulation, FP32 scores) per KV
                // head (its query heads one strided batch over the shared K / V), the causal softmax in between writing
                // FP16 probabilities; the queries in slices whose scores fit
                pmk(kPrAttDense);
                const int P = (int) p0 + T;
                const int ldp = (P + 7) / 8 * 8;
                const int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (kAttScoreFloats / ((size_t) H * ldp))));
                const int G = H / HKV;
                const float one = 1.0f, zero = 0.0f;
                if (P > k16_cells) {
                    std::fprintf(stderr, "saguaro q36: a prompt chunk's attention over %d cells (room for %lld)\n", P,
                                 (long long) k16_cells);
                    std::exit(1);
                }
                k_kv_f16<<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(kv[li], kvf, k16, v16, P, HD, HKV);
                k_to_f16<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(q, q16, (int64_t) T * H * HD);
                for (int t0 = 0; t0 < T; t0 += tq) {
                    const int nt = std::min(tq, T - t0);
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Kh = k16 + (size_t) kvh * P * HD;
                        const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                        float* Sh = att_s + (size_t) kvh * G * nt * ldp;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, P, nt, HD, &one, Kh, CUDA_R_16F, HD,
                                                       0, Qh, CUDA_R_16F, H * HD, HD, &zero, Sh, CUDA_R_32F, ldp,
                                                       (long long) nt * ldp, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "saguaro q36: attention scores GEMM failed\n");
                            std::exit(1);
                        }
                    }
                    k_attn_softmax16<<<dim3(nt, H), kThreads, 0, st>>>(att_s, att_p16, ldp, nt, P, (int) p0 + t0,
                                                                       1.0f / sqrtf((float) HD));
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Vh = v16 + (size_t) kvh * P * HD;
                        const __half* Sh = att_p16 + (size_t) kvh * G * nt * ldp;
                        float* Oh = att + ((size_t) t0 * H + kvh * G) * HD;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, P, &one, Vh, CUDA_R_16F, HD,
                                                       0, Sh, CUDA_R_16F, ldp, (long long) nt * ldp, &zero, Oh, CUDA_R_32F,
                                                       H * HD, HD, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "saguaro q36: attention values GEMM failed\n");
                            std::exit(1);
                        }
                    }
                }
                k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
            } else {
                // split-K over 256-cell chunks; the chunk grid covers every cell a row can see (graph mode: the whole
                // context, past-the-end chunks return at once)
                pmk(kPrAttSmall);
                const int rows_per = att_rows / H;
                for (int t0 = 0; t0 < T; t0 += rows_per) {
                    const int nt = std::min(rows_per, T - t0);
                    const int nc = graph_mode ? n_chunk
                                              : (int) std::min<int64_t>(n_chunk, (p0 + t0 + nt + kChunkCells - 1) / kChunkCells);
                    k_attn_part<<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, rows_mode ? nullptr : kv[li], kvf,
                                                                         dpos, t0, H, HKV,
                                                                         1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs);
                    k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att, rs);
                }
            }
            pmk(kPrAttOut);
            mm(L.wo, att, y, T);
        }
        if (m->q4) {
            // the block's output scattered into the streams, then the FFN's mixer makes its input h
            pmk(kPrHcComb);
            hc_combine(y, T);
            pmk(kPrHcMixF);
            hc_mix(L.hcf_norm, L.hcf_down, L.hcf_up, &L.hcf_inj, T, h, &L.hcf_dinj);
        } else {
            add_rms_post(L, T);
        }
        if (g.is_dense()) {   // Qwen4 dense: down(silu(gate h) * up h), llama.cpp's build_ffn SILU PAR
            prep_in(T);
            if (T <= kGemmT) {
                if (!shared_gu(L, T)) {
                    apply(L.sh_gate, xq, sg, T);
                    apply(L.sh_up, xq, su, T);
                    K::native_swiglu_quantize_q8_1(sg, su, q8, FS, T, st);
                }
                mmq(L.sh_down, q8, sy, T);
            } else {
                apply(L.sh_gate, xq, sg, T);
                apply(L.sh_up, xq, su, T);
                k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
                mm(L.sh_down, shh, sy, T);
            }
            hc_combine(sy, T);
            return;
        }
        // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
        tr(2, "layer %zu (%d rows): routed experts%s", li, T, lhy(li) ? " (hybrid)" : "");
        const bool one = T == 1;
        // a decode batch of up to 8 rows takes the router and the shared expert's gate in one product too (rows of 257) when the fused
        // router follows; the prompt chunks and the checks keep the separate products
        pmk(kPrRouter);
        const bool ext = one || (fast_k && std::getenv("SAGUARO_Q36_NO_EXT") == nullptr && !verify_k && T <= kGemmT && g.n_expert == 256 && Kp == 8);
        if (ext) f32mm(L.router_ext, h, logits_r, N, (int) g.n_expert + 1, T);
        else f32mm(L.router, h, logits_r, N, (int) g.n_expert, T);
        // the hybrid rows path: a batch of up to hybrid_t rows; when only the MTP block is hybrid, its every batch
        // (its prompt pass too: no staging buffers then)
        const bool hy_rows = lhy(li) && (T <= hybrid_t || !main_hybrid || !lmmq(li));
        const bool mmq_rows = !hy_rows && T > kGemmT && lmmq(li);
        if (!(!mmq_rows && route_group(L, hy_rows ? hy[li].slot_of_d : nullptr, T, ext ? (int) g.n_expert + 1 : (int) g.n_expert)))
            K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
        if (m->q4 && g.expert_weights_scale != 1.0)
            k_scale<<<grid1((int64_t) T * Kp), kThreads, 0, st>>>(ewts, (int64_t) T * Kp, (float) g.expert_weights_scale);
        const int64_t n_ent = (int64_t) T * Kp;
        const int32_t* prow = nullptr;
        if (hy_rows) {
            pmk(kPrMoeOther);
            moe_hybrid_gpu(L, li, T);
        } else if (T > kGemmT && lmmq(li)) {
            pmk(kPrMoeRoute);
            // a prompt chunk: the experts on llama.cpp's MMQ (int8, the weights read once per expert): the entries
            // sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down into rows the
            // combine reads through entry -> sorted row
            const int ne = (int) g.n_expert;
            CK(cudaMemsetAsync(rcnt, 0, (size_t) ne * 4, st));
            k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, rcnt);
            k_route_scan<<<1, 32, 0, st>>>(rcnt, ne, rbounds, rcur, rmax);
            k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, Kp, rcur, ent_dst, ent_tok, rinv);
            // the most rows one expert has sizes MMQ's grid and picks its tile width: read back from the device (a host
            // sync a layer, which held a split's cards to one chunk at a time) - or, where every tile width gives the
            // same outputs (mmq::whole_tiles), the grid covers T rows (the empty tiles return at once) and the width is
            // picked for the rows this layer's last chunk had (read back without waiting: only a guess)
            int64_t maxr = 0, optr = 0;
            if (mmq_nosync(L, li)) {
                int32_t& hint = rmax_hint[li];
                optr = hint > 0 ? std::min<int64_t>(hint, T) : std::min<int64_t>(T, std::max<int64_t>(8, 3 * n_ent / ne));
                maxr = T;
                CK(cudaMemcpyAsync(&hint, rmax, 4, cudaMemcpyDeviceToHost, st));
            } else {
                CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
                if (lhy(li)) CK(cudaMemcpyAsync(h_cnt + li * g.n_expert, rcnt, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                if (lhy(li))
                    for (int x = 0; x < ne; ++x) hy[li].score[(size_t) x] += h_cnt[li * g.n_expert + x];
                maxr = hpin[10];
            }
            pmk(kPrMoeMmq);
            const uint8_t* wbase = lhy(li) ? stream_take((int) li) : L.blobs;
            tr(3, "layer %zu (%d rows): MMQ quantize (%lld entries, at most %lld rows an expert)", li, T, (long long) n_ent,
               (long long) maxr);
            MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);
            MMQ::Product gu;
            gu.w = wbase; gu.type = L.L.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = L.stride;
            gu.n = ne; gu.xq = mq_x; gu.bounds = rbounds; gu.ids = ident; gu.total_rows = n_ent; gu.max_rows = maxr;
            gu.opt_rows = optr;
            gu.dst = mq_gu; gu.ld_dst = 2 * FF;
            tr(3, "layer %zu (%d rows): MMQ gate+up (type %d)", li, T, L.L.gu_type);
            mctx->run(gu, st);
            tr(3, "layer %zu (%d rows): SwiGLU + quantize", li, T);
            MMQ::swiglu(mq_gu, mq_h, n_ent, FF, false, st);
            MMQ::quantize(mq_h, nullptr, mq_hq, L.L.d_type, FF, FF, n_ent, st);
            MMQ::Product dn;
            dn.w = wbase + L.L.down_off; dn.type = L.L.d_type; dn.w_rows = N; dn.w_cols = FF;
            dn.expert_bytes = L.stride; dn.n = ne; dn.xq = mq_hq; dn.bounds = rbounds; dn.ids = ident;
            dn.total_rows = n_ent; dn.max_rows = maxr; dn.opt_rows = optr; dn.dst = eparts; dn.ld_dst = N;
            tr(3, "layer %zu (%d rows): MMQ down (type %d)", li, T, L.L.d_type);
            mctx->run(dn, st);
            tr(3, "layer %zu (%d rows): the shared expert, the combine", li, T);
            if (lhy(li)) stream_done();
            prow = rinv;
        } else {
            pmk(kPrMoeOther);
            group_entries(L, nullptr, T);
            if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
            K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                     std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
        }
        // the shared expert, scaled by sigmoid(w . h)
        pmk(kPrShared);
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) N * T), kThreads, 0, st>>>(h, x16, (int64_t) N * T);
        if (T <= kGemmT) {
            if (!shared_gu(L, T)) {
                apply(L.sh_gate, xq, sg, T);
                apply(L.sh_up, xq, su, T);
                K::native_swiglu_quantize_q8_1(sg, su, q8, FS, T, st);   // SwiGLU and its q8_1 image in one launch
            }
            mmq(L.sh_down, q8, sy, T);
        } else {
            apply(L.sh_gate, xq, sg, T);
            apply(L.sh_up, xq, su, T);
            k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
            mm(L.sh_down, shh, sy, T);
        }
        if (!ext) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
        if (hy_rows) {
            pmk(kPrMoeOther);
            moe_hybrid_cpu(li, T);   // the CPU pool's experts (while the GPU runs the rest), merged
        }
        // the combine, the shared expert's gate, the residual add and the next norm in one launch
        if (m->q4) {   // Qwen4: the FFN output alone (into fo4), then scattered into the streams
            pmk(kPrMoeEnd);
            CK(cudaMemsetAsync(fo4, 0, (size_t) T * N * 4, st));
            moe_dst = fo4;
            moe_end(T, prow, sy, ext ? logits_r + g.n_expert : sgate, nullptr, nullptr, ext ? (int) g.n_expert + 1 : 1);
            moe_dst = nullptr;
            pmk(kPrHcComb);
            hc_combine(fo4, T);
            return;
        }
        moe_end(T, prow, sy, ext ? logits_r + g.n_expert : sgate, wn, hout, ext ? (int) g.n_expert + 1 : 1);
    }

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        stream_main(T);
        if (m->q4) {
            // Qwen4: hc copies of the embedding; each block reads its mixer's output; the final mixer is the output norm
            auto embed = [&] {
                pmk(kPrEmbed);
                K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, y, st);
                if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);   // a picture's cells take its rows
                const int64_t n = (int64_t) T * g.hc * N;
                k_hc_init<<<grid1(n), kThreads, 0, st>>>(y, x, N, (int) g.hc, n);
            };
            if (parts.empty()) {
                embed();
                q4_layers(0, m->layers.size(), T, p0, pos0, graph_mode, verify);
                if (xmain4 && T <= kVerify)   // the MTP block's seeds: the residual before the final mixer
                    CK(cudaMemcpyAsync(xmain4, x, (size_t) T * SW * 4, cudaMemcpyDeviceToDevice, st));
                pmk(kPrHead);
                hc_mix(m->hch_norm, m->hch_down, m->hch_up, nullptr, T, hmain);
                if (heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
                return;
            }
            // --split-gpus: the residual streams (T x hc x N) and the position handed from GPU to GPU; the last runs the
            // head, its picks come back to this one (the logits stay there: host_logits reads them from it).  A decode step,
            // a verify window or a batch window (T <= kVerify, no picture rows): each GPU's part one graph of its own (by
            // rows, groups / session, heads, verify), the hand-offs between them outside the graphs
            const bool sg = (split_graph || (pipe && pipe_graphs)) && T <= kVerify && !mtab_now && !map_on;
            const int gkey = (rows_mode ? (1 << 16) + rows_G * 64 : cur * 64) + T + (verify ? 1 << 20 : 0) + ((heads & 15) << 22);
            auto run = [&](Engine& e, const std::function<void()>& body) {
                if (sg) e.graph_run(e.sgraphs[gkey], body, true);
                else body();
            };
            static const bool ptrace = std::getenv("SAGUARO_Q36_PIPE_TRACE") != nullptr;
            auto tq = Clock::now();
            std::string tline;
            auto tmark = [&](const char* w) {
                if (!ptrace || T <= kVerify) return;
                char b[48];
                std::snprintf(b, sizeof b, " %s %.1f", w, ms_since(tq));
                tline += b;
                tq = Clock::now();
            };
            run(*this, [&] {
                embed();
                q4_layers((size_t) lo, (size_t) hi, T, p0, pos0, sg, verify);
            });
            tmark("g0");
            Engine* prev = this;
            for (Engine* P : parts) {
                if (prompt_chunk)   // (a prompt chunk: its tokens too - the MTP block's input on the last GPU)
                    handoff(*prev, *P, {{prev->x, P->x, (size_t) T * g.hc_dim() * 4}, {prev->pos0, P->pos0, 4},
                                        {prev->tok, P->tok, (size_t) T * 4}});
                else
                    handoff(*prev, *P, {{prev->x, P->x, (size_t) T * g.hc_dim() * 4}, {prev->pos0, P->pos0, 4}});
                P->part_begin(*this, T);
                P->mtab_now = mtab_now ? P->d_mtab : nullptr;   // (a picture prompt's positions on this GPU too)
                const bool last = P == parts.back();
                const bool hsplit = last && P->hs_help && heads > 0 && heads <= kVerify;   // (the head split: after the graph)
                run(*P, [&] {
                    P->q4_layers((size_t) P->lo, (size_t) (P->hi < 0 ? (int64_t) m->layers.size() : P->hi), T, p0, P->pos0, sg,
                                 verify);
                    if (!last) return;
                    P->pmk(kPrHead);
                    if (P->xmain4 && T <= kVerify)   // (the MTP block's seeds, on its GPU: the last)
                        CK(cudaMemcpyAsync(P->xmain4, P->x, (size_t) T * SW * 4, cudaMemcpyDeviceToDevice, P->st));
                    P->hc_mix(m->hch_norm, m->hch_down, m->hch_up, nullptr, T, P->hmain);
                    if (heads > 0 && !hsplit) P->head_rows(P->hmain + (size_t) (T - heads) * N, heads, P->logits, P->pick);
                });
                if (hsplit) P->head_rows_split(P->hmain + (size_t) (T - heads) * N, heads, P->logits, P->pick);
                prev = P;
                tmark(("g" + std::to_string(P->dev)).c_str());
            }
            if (ptrace && T > kVerify) std::fprintf(stderr, "saguaro q36 PIPE_TRACE: chunk at %lld enqueue ms:%s\n", (long long) p0, tline.c_str());
            if (pipe && heads > 0) {   // a pipelined window: its results read from the last GPU, nothing back on this stream
                Engine& t = *prev;
                const size_t V = (size_t) g.n_vocab;
                CK(cudaMemcpyAsync(pipe->out, t.pick, (size_t) heads * 4, cudaMemcpyDeviceToHost, t.st));
                if (pipe->lg_on) CK(cudaMemcpyAsync(pipe->lg, t.logits, (size_t) heads * V * 4, cudaMemcpyDeviceToHost, t.st));
                if (t.xmain4)
                    for (const auto& sr : pipe->seeds)   // (the MTP seeds: the rows' residuals into their sessions' hlast)
                        CK(cudaMemcpyAsync(t.sess[(size_t) sr.first].hlast, t.xmain4 + (size_t) sr.second * t.SW,
                                           (size_t) t.SW * 4, cudaMemcpyDeviceToDevice, t.st));
                CK(cudaEventRecord(pipe->ev, t.st));
                CK(cudaSetDevice(dev));
                return;
            }
            if (heads > 0) handoff(*prev, *this, {{prev->pick, pick, (size_t) heads * 4}});
            else if (!read_pipe) wait_for(*prev, *this);   // (a pipelined read: the first GPU goes on with its next chunk)
            CK(cudaSetDevice(dev));
            return;
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(x, d_img, d_map, N);   // a picture's cells take its rows
        k_rms<<<T, kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);   // later layers: from k_moe_out
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool last = l + 1 == m->layers.size();
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,
                  last ? hmain : h);
        }
        if (heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
    }
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    // ---- the head split (Model::head_lo): this engine (the last GPU) computes the head's rows v1 .. while hs_help (the GPU
    // before it) computes rows 0 .. v1 - 1 on its own stream from a copy of the rows' hidden; the halves joined here and
    // the argmax over the whole rows as before: the same logits and picks
    Engine* hs_help = nullptr;
    cudaStream_t hs_st = nullptr;                 // (the helper's) its own stream: beside its next window's layers
    float *hs_h = nullptr, *hs_lo = nullptr;      // (the helper's) the rows' hidden, its half of the logits
    void* hs_q8 = nullptr;
    float *hs_lo_t = nullptr, *hs_hi = nullptr;   // (the last's) the helper's half copied here, its own half
    cudaEvent_t ev_hs_ready = nullptr, ev_hs_taken = nullptr, ev_hs_done = nullptr;
    void head_split_init(Engine& H) {
        const auto& g = m->g;
        const int V = (int) g.n_vocab, v1 = m->head_v1, N = (int) g.n_embd;
        hs_help = &H;
        CK(cudaSetDevice(H.dev));
        H.make_stream(&H.hs_st);
        H.hs_h = dalloc((size_t) kVerify * N);
        H.hs_lo = dalloc((size_t) kVerify * v1);
        CK(cudaMalloc(&H.hs_q8, K::native_q8_1_bytes(N, 1) * kVerify));
        CK(cudaEventCreateWithFlags(&H.ev_hs_done, cudaEventDisableTiming));
        CK(cudaSetDevice(dev));
        hs_lo_t = dalloc((size_t) kVerify * v1);
        hs_hi = dalloc((size_t) kVerify * (V - v1));
        CK(cudaEventCreateWithFlags(&ev_hs_ready, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_hs_taken, cudaEventDisableTiming));
    }
    /// head_rows over n <= kVerify rows with the head split (this engine: the last GPU, current).
    void head_rows_split(const float* hn, int n, float* lg, int32_t* pk) {
        const auto& g = m->g;
        const int V = (int) g.n_vocab, v1 = m->head_v1, N = (int) g.n_embd;
        Engine& H = *hs_help;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        CK(cudaEventRecord(ev_hs_ready, st));
        CK(cudaSetDevice(H.dev));
        CK(cudaStreamWaitEvent(H.hs_st, ev_hs_ready, 0));
        CK(cudaStreamWaitEvent(H.hs_st, ev_hs_taken, 0));   // (its last half copied out before it is written again)
        CK(cudaMemcpyPeerAsync(H.hs_h, H.dev, hn, dev, (size_t) n * N * 4, H.hs_st));
        K::native_quantize_q8_1(H.hs_h, H.hs_q8, N * n, 1, H.hs_st);
        for (int c0 = 0; c0 < n; c0 += 8)
            K::native_mmvq(m->head_lo.type, m->head_lo.d, (const char*) H.hs_q8 + (size_t) c0 * qb, H.hs_lo + (size_t) c0 * v1, N,
                           v1, std::min(8, n - c0), H.hs_st);
        CK(cudaEventRecord(H.ev_hs_done, H.hs_st));
        CK(cudaSetDevice(dev));
        const Mat& hd = m->head;
        const uint8_t* hi = hd.d + row_bytes(hd.type, hd.n_in) * (size_t) v1;
        K::native_quantize_q8_1(hn, q8, N * n, 1, st);
        for (int c0 = 0; c0 < n; c0 += 8)
            K::native_mmvq(hd.type, hi, (const char*) q8 + (size_t) c0 * qb, hs_hi + (size_t) c0 * (V - v1), N, V - v1,
                           std::min(8, n - c0), st);
        CK(cudaStreamWaitEvent(st, H.ev_hs_done, 0));
        CK(cudaMemcpyPeerAsync(hs_lo_t, dev, H.hs_lo, H.dev, (size_t) n * v1 * 4, st));
        CK(cudaEventRecord(ev_hs_taken, st));
        k_head_join<<<dim3(256, n), kThreads, 0, st>>>(hs_lo_t, hs_hi, lg, v1, V);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, V, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }
    void head_rows(const float* hn, int n, float* lg, int32_t* pk) {
        const auto& g = m->g;
        mm(m->head, hn, lg, n);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }

    /// The draft head: the MTP block's pick over the first `draft_n` rows of the output matrix only (the lowest token ids are
    /// the most frequent ones).  A draft only proposes: the verify window decides, so a token outside the subset is a
    /// rejected draft and nothing else - the answer is the plain greedy answer whatever draft_n is.  0 = the whole vocabulary.
    int draft_n = 0;
    bool draft_sub() const { return draft_n > 0 && draft_n < m->g.n_vocab && draft_n % 8 == 0; }
    /// The draft head over n rows: logits [n][draft_n] of the head's first draft_n rows (any type: they are its first
    /// rows), each row's pick; the whole head without a subset.
    void draft_rows(const float* hn, int n, float* lg, int32_t* pk) {
        if (!draft_sub() || m->head.type == 8) {   // (a Q8_0 head's packed copy is laid out for all its rows: whole)
            head_rows(hn, n, lg, pk);
            return;
        }
        Mat sub = m->head;
        sub.n_out = draft_n;
        mm(sub, hn, lg, n);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, draft_n, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }
    void head_draft(const float* hn) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        const Mat& hd = m->head;
        if (!draft_sub()) {
            head_rows(hn, 1, logits_m, pick_m);
            return;
        }
        if (!fast_k || hd.type != 8 || hd.n_in != N || N / 32 != 64) {   // (any other head type: its first draft_n rows)
            draft_rows(hn, 1, logits_m, pick_m);
            return;
        }
        quant(hn, N, 1, q8);
        const uint8_t* pk = nullptr;
        for (const auto& p : m->packed)
            if (std::get<0>(p) == hd.d) pk = std::get<1>(p);
        if (pk) {
            const half* dpl = reinterpret_cast<const half*>(pk + (size_t) hd.n_in * hd.n_out);
            q36k::launch_q8_rows<1, 2, true>(pk, dpl, q8, logits_m, 64, draft_n, st);
        } else {
            q36k::launch_q8_rows<1, 2, false>(hd.d, nullptr, q8, logits_m, 64, draft_n, st);
        }
        k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, draft_n, pick_m, amv, ami, false);
        k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
    }

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    /// q4: the seeds are [hc][N] residual rows, rows 0 .. nA - 1 from `seeds` and the rest from `seedsB` (nA < 0: all from
    /// `seeds`); the last row's residual ends up in hmtp4.
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode, int nA = -1,
                     const float* seedsB = nullptr) {
        const auto& g = m->g;
        if (m->q4) {
            // llama.cpp master graph_mtp: per stream eh_proj([enorm(e) ; hnorm_s(h_s)]), the block with its mixers, the
            // residual kept as the next draft's seed, the block's own head mixer, the head
            const int N = (int) g.n_embd, HC = (int) g.hc;
            if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && lmmq(m->layers.size())) stream_begin({(int) m->layers.size()});
            tr(2, "MTP block (%d rows): embedding, [e | h] rows", T);
            K::iq_embed_rows(m->embd_type, m->embd_mtp, m->embd_row, tok_m, T, N, y, st);
            if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);   // (a picture prompt's chunk: its rows)
            k_rms<<<T, kThreads, 0, st>>>(y, m->mtp_enorm, h, N, m->eps);
            k_mtp_cat<<<dim3(HC, T), kThreads, 0, st>>>(h, seeds, nA < 0 ? T : nA, seedsB, m->mtp_hnorm, mcat4, N, m->eps);
            tr(2, "MTP block (%d rows): eh_proj", T);
            for (int r0 = 0; r0 < T * HC; r0 += tmax)   // [T][hc][N]: one row a stream, at most a chunk of rows a product
                mm(m->eh_proj, mcat4 + (size_t) r0 * 2 * N, x + (size_t) r0 * N, std::min(tmax, T * HC - r0));
            const Layer& L = m->mtp;
            tr(2, "MTP block (%d rows): its mixer", T);
            hc_mix(L.hca_norm, L.hca_down, L.hca_up, &L.hca_inj, T, h, &L.hca_dinj);
            layer(L, m->layers.size(), T, p0, pos0_m, graph_mode, false, nullptr, nullptr);
            CK(cudaMemcpyAsync(hmtp4, x + (size_t) (T - 1) * SW, (size_t) SW * 4, cudaMemcpyDeviceToDevice, st));
            if (draft) {
                tr(2, "MTP block (%d rows): head mixer + draft head", T);
                hc_mix(m->mtp_hch_norm, m->mtp_hch_down, m->mtp_hch_up, nullptr, T, hmtp);
                head_draft(hmtp + (size_t) (T - 1) * N);
            }
            return;
        }
        const int N = (int) g.n_embd;
        if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && lmmq(m->layers.size())) stream_begin({(int) m->layers.size()});
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);              // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);      // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp);
        if (draft) head_draft(hmtp + (size_t) (T - 1) * N);
    }

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    void commit(int n_keep) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn || !in_range(l)) continue;   // (a split: each GPU its own layers, after its part of the window)
            k_conv_seq<<<C / 128, 128, 0, st>>>(conv[l], v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, n_keep, true);
            k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[l], v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps,
                                                   nullptr, HK, HV, n_keep, true);
        }
        each_part([&](Engine& P) { P.commit(n_keep); });
    }

    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    /// A streamed forward over the state indices `seq`: the first two layers' experts start copying now.
    void stream_begin(const std::vector<int>& seq) {
        stream_seq = seq;
        stream_pos = 0;
        for (int i = 0; i < 2 && i < (int) seq.size(); ++i) stream_kick(i);
    }
    void stream_kick(int i) {   // the i-th layer of the sequence into staging buffer i % 2, after its last reader
        const int b = i % 2;
        const Layer& L = layer_at(stream_seq[(size_t) i]);
        CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
        // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
        // of consecutive experts from the same source in one copy each.  SAGUARO_Q36_STREAM_ALL=1: the whole layer from
        // host memory (the first version: PCIe-bound)
        static const bool all = std::getenv("SAGUARO_Q36_STREAM_ALL") != nullptr;
        const int ne = (int) m->g.n_expert;
        const Hy& H = hy[(size_t) stream_seq[(size_t) i]];
        // fewer than half the experts resident (a 12 GB card): the one whole-layer copy is faster than many small ones
        // (RTX 3060, UD-Q4_K_XL at 37 of 256: pp2048 1970 whole vs 1540 in runs)
        if (all || 2 * L.n_slots < ne) {
            CK(cudaMemcpyAsync(stage[b], L.hblobs, L.stride * (size_t) ne, cudaMemcpyHostToDevice, cst));
        } else {
            for (int x = 0; x < ne;) {
                const bool dev = H.slot_of[(size_t) x] >= 0;
                int y = x + 1;
                if (dev)   // consecutive slots holding consecutive experts
                    while (y < ne && H.slot_of[(size_t) y] == H.slot_of[(size_t) y - 1] + 1) ++y;
                else
                    while (y < ne && H.slot_of[(size_t) y] < 0) ++y;
                const size_t n = (size_t) (y - x) * L.stride;
                if (dev)
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.blobs + (size_t) H.slot_of[(size_t) x] * L.stride,
                                       n, cudaMemcpyDeviceToDevice, cst));
                else
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.hblobs + (size_t) x * L.stride, n,
                                       cudaMemcpyHostToDevice, cst));
                x = y;
            }
        }
        CK(cudaEventRecord(ev_copy[b], cst));
    }
    const uint8_t* stream_take(int li) {
        if (stream_pos >= (int) stream_seq.size() || stream_seq[(size_t) stream_pos] != li) {
            std::fprintf(stderr, "saguaro q36: the expert stream is out of step (layer %d)\n", li);
            std::exit(1);
        }
        const int b = stream_pos % 2;
        CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
        return stage[b];
    }
    void stream_done() {
        const int b = stream_pos % 2;
        CK(cudaEventRecord(ev_used[b], st));
        if (stream_pos + 2 < (int) stream_seq.size()) stream_kick(stream_pos + 2);
        ++stream_pos;
    }

    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int64_t n_ent = (int64_t) T * Kp;
        CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(ev_route, st));
        group_entries(L, hy[li].slot_of_d, T);
        if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
        K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
    }
    /// The CPU half: the entries without a slot on the pool (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.
    void moe_hybrid_cpu(size_t li, int T) {
#if defined(SAGUARO_Q36_CPU_POOL)
        namespace C = strata::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        tr(2, "layer %zu (%d rows): CPU experts (the routing awaited, then the pool)", li, T);
        while (cudaEventQuery(ev_route) == cudaErrorNotReady) {
        }
        const auto t0 = Clock::now();
        // the missed entries per expert (up to MAXT tokens per job)
        jobs.clear();
        std::vector<char> quantized((size_t) T, 0);
        int n_miss = 0;
        std::map<int, size_t> open;   // expert -> its job with room
        const bool defer = rows_deferred && li < m->layers.size();
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            row_ids[li].assign(h_ids, h_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            if (!defer) H.score[(size_t) x] += 1.0;
            h_miss[e] = H.slot_of[(size_t) x] < 0;
            if (!h_miss[e]) continue;
            ++n_miss;
            const int t = e / Kp;
            if (!quantized[(size_t) t]) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                quantized[(size_t) t] = 1;
            }
            auto it = open.find(x);
            if (it == open.end() || jobs[it->second].nt == C::MAXT) {
                C::ExpertJobMulti j;
                j.blob = L.hblobs + (size_t) x * L.stride;
                jobs.push_back(j);
                it = open.insert_or_assign(x, jobs.size() - 1).first;
            }
            C::ExpertJobMulti& j = jobs[it->second];
            j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = cpu_out + (size_t) e * N;
            ++j.nt;
        }
        hy_cpu += n_miss;
        hy_gpu += n_ent - n_miss;
        if (n_miss == 0) return;
        pool->run_split_multi_native(H.fmt, jobs.data(), (int) jobs.size());
        hy_cpu_ms += ms_since(t0);
        CK(cudaMemcpyAsync(ecpu, cpu_out, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_miss, h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
        k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
#else
        (void) li;
        (void) T;
#endif
    }

    /// The slots to the experts the routing used most (the counts halved each time): at most max_swaps replacements
    /// over all layers, between forwards (the copies are on the engine's stream).
    void rebalance(int max_swaps) {
        static const bool off = std::getenv("SAGUARO_Q36_FIXED_SLOTS") != nullptr;   // the slots as placed (tests)
        if (!m->hybrid || off || warming) return;
        rebalance_own(max_swaps);
        each_part([&](Engine& P) { P.rebalance_own(max_swaps); });   // (a split: each GPU its own layers' slots)
    }
    void rebalance_own(int max_swaps) {
        const int64_t ne = m->g.n_expert;
        int left = max_swaps;
        for (size_t li = 0; li < hy.size() && left > 0; ++li) {
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            const int S = L.n_slots;
            if (S <= 0 || S >= ne || H.slot_of.empty()) continue;   // (H empty: another GPU's layer)
            std::vector<int> order((size_t) ne);
            for (int x = 0; x < ne; ++x) order[(size_t) x] = x;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            // residents outside the top S, lowest score first: the slots to give away
            std::vector<int> victims;
            for (int s = 0; s < S; ++s) victims.push_back(s);
            std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                return H.score[(size_t) H.exp_in_slot[(size_t) a]] < H.score[(size_t) H.exp_in_slot[(size_t) b]];
            });
            size_t vi = 0;
            bool changed = false;
            for (int i = 0; i < S && left > 0; ++i) {
                const int x = order[(size_t) i];
                if (H.slot_of[(size_t) x] >= 0) continue;
                while (vi < victims.size()) {
                    const int s = victims[vi];
                    const int y = H.exp_in_slot[(size_t) s];
                    if (H.score[(size_t) y] >= H.score[(size_t) x]) { vi = victims.size(); break; }
                    // y must not be in the top S itself
                    ++vi;
                    H.slot_of[(size_t) y] = -1;
                    H.slot_of[(size_t) x] = s;
                    H.exp_in_slot[(size_t) s] = x;
                    CK(cudaMemcpyAsync(L.blobs + (size_t) s * L.stride, L.hblobs + (size_t) x * L.stride, L.L.bytes,
                                       cudaMemcpyHostToDevice, st));
                    --left;
                    ++hy_swaps;
                    changed = true;
                    break;
                }
                if (vi >= victims.size()) break;
            }
            if (changed)
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            for (double& v : H.score) v *= 0.5;
        }
        CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
    }

    void shrink_att(size_t floats) {
        CK(cudaDeviceSynchronize());
        CK(cudaFree(att_s));
        CK(cudaFree(att_p16));
        kAttScoreFloats = floats;
        att_s = dalloc(kAttScoreFloats);
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        CK(cudaDeviceSynchronize());
    }
    void reset_graphs() {
        for (GSet& gset : gsets) {
            for (cudaGraphExec_t* g : {&gset.g1, &gset.gm1})
                if (*g) { CK(cudaGraphExecDestroy(*g)); *g = nullptr; }
            for (auto& g : gset.gv)
                if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        }
        for (auto& kv : row_graphs)
            if (kv.second) CK(cudaGraphExecDestroy(kv.second));
        row_graphs.clear();
        for (auto& kv : sgraphs)
            if (kv.second) CK(cudaGraphExecDestroy(kv.second));
        sgraphs.clear();
    }

    template <class F> void graph_run(cudaGraphExec_t& gx, F body, bool force = false) {
        if (!use_graph && !force) { body(); return; }
        if (!gx) {
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            capturing = true;
            body();
            capturing = false;
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&gx, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(gx, st));
    }

    // ---- pictures (--vision).  A request with pictures hands the engine its rows (the encoder's, in prompt order), the
    // cell -> row map of its <|image_pad|> cells and the M-RoPE table of its prompt cells; the cells below the prompt
    // length take their rotary positions from the table, the text after it continues at cell + delta (what the pictures
    // did not use of their cells: llama.cpp's mtmd advances the text position by max(nx, ny) per picture).
    bool img_active = false;
    void set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row, const std::vector<int32_t>& mrope,
                    int64_t n_prompt, int32_t delta) {
        const size_t need = rows.size();
        if (need > img_cap) {
            CK(cudaDeviceSynchronize());
            if (d_img) CK(cudaFree(d_img));
            CK(cudaMalloc((void**) &d_img, need * 4));
            img_cap = need;
        }
        CK(cudaMemcpy(d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
        img_map = cell_row;
        img_prompt_cells = n_prompt;
        img_active = true;
        set_delta(delta);
        for (Engine* P : parts) {   // --split-gpus: every GPU's layers rotate by the same table and offset
            CK(cudaSetDevice(P->dev));
            CK(cudaMemcpy(P->d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
            P->img_prompt_cells = n_prompt;
            P->set_delta(delta);
        }
        if (!parts.empty()) CK(cudaSetDevice(dev));
    }
    void clear_images() {
        img_map.clear();
        img_active = false;
        img_prompt_cells = 0;
        mtab_now = nullptr;
        map_on = false;
        set_delta(0);
        for (Engine* P : parts) {
            CK(cudaSetDevice(P->dev));
            P->img_prompt_cells = 0;
            P->mtab_now = nullptr;
            P->set_delta(0);
        }
        if (!parts.empty()) CK(cudaSetDevice(dev));
    }
    /// A forward over the cells [c0, c0 + T): the picture rows of its cells, and the table when it is a prompt's.
    void chunk_pictures(int64_t c0, int T) {
        mtab_now = nullptr;
        map_on = false;
        if (!img_active) return;
        if (c0 < img_prompt_cells) mtab_now = d_mtab;
        bool any = false;
        for (int j = 0; j < T; ++j) {
            const int64_t c = c0 + j;
            const int32_t v = c < (int64_t) img_map.size() ? img_map[(size_t) c] : -1;
            h_map[j] = v;
            any = any || v >= 0;
        }
        if (any) {
            CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            map_on = true;
        }
    }

    /// q4: the MTP block over a prompt chunk of T rows at cells p .. (this engine: the one with the block, its x the chunk's
    /// residual rows after the trunk): its K / V written, hlast the chunk's last residual row.
    /// The chunk's tokens are in this engine's `tok` (the first engine's own; a split hands them to the last GPU with the
    /// residual), its positions set in stream order: no host wait, so the next chunk's first GPU goes on meanwhile.
    void mtp_prompt(int T, int64_t p) {
        tr(1, "prompt chunk at cell %lld (%d rows): the MTP block", (long long) p, T);
        // q4 seeds: hlast, then the chunk's residual rows 0 .. T - 2 straight from x (read before the block writes
        // x; its last row is kept aside first: the next hlast)
        CK(cudaMemcpyAsync(xlast4, x + (size_t) (T - 1) * SW, (size_t) SW * 4, cudaMemcpyDeviceToDevice, st));
        // the block's experts off MMQ: pieces of at most mtp_piece rows (the decode path's size: hybrid_t), the
        // seeds kept aside in xseed4 (the block overwrites x)
        const int piece = (use_mmq && !mtp_mmq && T > kGemmT) ? mtp_piece() : T;
        if (piece >= T) {
            CK(cudaMemcpyAsync(tok_m, tok, (size_t) T * 4, cudaMemcpyDeviceToDevice, st));
            k_set_i32<<<1, 1, 0, st>>>(pos0_m, (int32_t) p);
            forward_mtp(T, p, hlast, false, false, 1, x);
        } else {
            if (!xseed4) {
                CK(cudaStreamSynchronize(st));
                CK(cudaMalloc((void**) &xseed4, (size_t) tmax * SW * 4));
            }
            CK(cudaMemcpyAsync(xseed4, x, (size_t) T * SW * 4, cudaMemcpyDeviceToDevice, st));
            for (int c0 = 0; c0 < T; c0 += piece) {
                const int n = std::min(piece, T - c0);
                CK(cudaMemcpyAsync(tok_m, tok + c0, (size_t) n * 4, cudaMemcpyDeviceToDevice, st));
                k_set_i32<<<1, 1, 0, st>>>(pos0_m, (int32_t) (p + c0));
                // row q's seed: the residual of row q - 1 (hlast for the chunk's first row)
                if (c0 == 0) forward_mtp(n, p, hlast, false, false, 1, xseed4);
                else forward_mtp(n, p + c0, xseed4 + (size_t) (c0 - 1) * SW, false, false);
            }
        }
        CK(cudaMemcpyAsync(hlast, xlast4, (size_t) SW * 4, cudaMemcpyDeviceToDevice, st));
    }
    /// hlast := row `row` of the last forward's final hidden (q4: the residual, on the MTP engine - a split's last GPU).
    void seed_from_row(int row) {
        if (!m->q4) {
            CK(cudaMemcpyAsync(hlast, hmain + (size_t) row * SW, (size_t) SW * 4, cudaMemcpyDeviceToDevice, st));
            return;
        }
        Engine& M = mtp_eng();
        if (&M != this) CK(cudaSetDevice(M.dev));
        CK(cudaMemcpyAsync(M.hlast, M.x + (size_t) row * SW, (size_t) SW * 4, cudaMemcpyDeviceToDevice, M.st));
        if (&M != this) CK(cudaSetDevice(dev));
    }
    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).  on_chunk(done) runs
    /// after every chunk; false ends the read there (a cancelled request): the tokens processed are returned.
    // ---- the pipelined read's host side (a split): one host thread per later GPU enqueues that GPU's part of each chunk, so a
    // GPU whose launch queue is full (a 4096-token chunk is thousands of launches) holds back only its own thread - with one
    // thread enqueueing every GPU in turn, each GPU's enqueue waited for that GPU's work and the cards ran one at a time.
    // The hand-offs are the ones forward() makes (the same copies, waits and kernels in every stream's order), their events
    // in a ring per chunk: out[k][c] after GPU k's part (its staging copy included), got[k][c] after GPU k copied it in;
    // a GPU's next chunk waits for the next GPU's got of its last one (x / the staging are written again).
    struct ReadPipe {
        static constexpr int R = 8;
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::array<cudaEvent_t, R>> ev_out, ev_got;
        std::vector<std::array<int64_t, R>> out_c, got_c;
        std::vector<int64_t> enq_c;                    // per GPU: the last chunk whose part (its beat events) is enqueued
        std::vector<std::deque<std::function<void()>>> q;
        std::vector<int> busy;
        int64_t next_c = 0, last_c = -1;               // the next chunk's id; the last one pipelined (-1: quiesced)
    };
    ReadPipe* rp = nullptr;   // (never freed: its threads wait on it for the process's life)
    void rp_init() {
        if (rp) return;
        rp = new ReadPipe();
        const std::vector<Engine*> es = all_engines();
        const size_t n = es.size();
        rp->ev_out.resize(n);
        rp->ev_got.resize(n);
        rp->out_c.assign(n, {});
        rp->got_c.assign(n, {});
        rp->enq_c.assign(n, -1);
        rp->q.resize(n);
        rp->busy.assign(n, 0);
        for (size_t k = 0; k < n; ++k) {
            CK(cudaSetDevice(es[k]->dev));
            for (int r = 0; r < ReadPipe::R; ++r) {
                CK(cudaEventCreateWithFlags(&rp->ev_out[k][(size_t) r], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&rp->ev_got[k][(size_t) r], cudaEventDisableTiming));
                rp->out_c[k][(size_t) r] = rp->got_c[k][(size_t) r] = -1;
            }
        }
        CK(cudaSetDevice(dev));
        for (size_t k = 1; k < n; ++k)
            std::thread([this, k] {
                ReadPipe& P = *rp;
                for (;;) {
                    std::function<void()> f;
                    {
                        std::unique_lock<std::mutex> lk(P.mu);
                        P.cv.wait(lk, [&] { return !P.q[k].empty(); });
                        f = std::move(P.q[k].front());
                        P.q[k].pop_front();
                        P.busy[k] = 1;
                    }
                    f();
                    {
                        std::lock_guard<std::mutex> lk(P.mu);
                        P.busy[k] = 0;
                    }
                    P.cv.notify_all();
                }
            }).detach();
    }
    void rp_wait(std::vector<std::array<int64_t, ReadPipe::R>>& a, size_t k, int64_t c) {
        std::unique_lock<std::mutex> lk(rp->mu);
        rp->cv.wait(lk, [&] { return a[k][(size_t) (c % ReadPipe::R)] == c; });
    }
    void rp_set(std::vector<std::array<int64_t, ReadPipe::R>>& a, size_t k, int64_t c) {
        {
            std::lock_guard<std::mutex> lk(rp->mu);
            a[k][(size_t) (c % ReadPipe::R)] = c;
        }
        rp->cv.notify_all();
    }
    /// GPU k's part of pipelined chunk c (T rows at p0) - this engine's (k == 0) on the calling thread, a later GPU's on its own.
    void rp_part(size_t k, int64_t c, int T, int64_t p0, int bslot, bool mtp_pass, int heads) {
        const std::vector<Engine*> es = all_engines();
        const size_t n = es.size();
        Engine& e = *es[k];
        const auto& g = m->g;
        const size_t r = (size_t) (c % ReadPipe::R);
        CK(cudaSetDevice(e.dev));
        if (k + 1 < n && c > 0) {   // (the next GPU took this one's last chunk: x and the staging may be written again)
            const int64_t pc = c - 1;
            rp_wait(rp->got_c, k + 1, pc);
            CK(cudaStreamWaitEvent(e.st, rp->ev_got[k + 1][(size_t) (pc % ReadPipe::R)], 0));
        }
        const size_t xb = (size_t) T * g.hc_dim() * 4;
        if (k == 0) {
            pmk(kPrEmbed);
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, (int) g.n_embd, y, st);
            const int64_t nn = (int64_t) T * g.hc * g.n_embd;
            k_hc_init<<<grid1(nn), kThreads, 0, st>>>(y, x, (int) g.n_embd, (int) g.hc, nn);
        } else {
            Engine& a = *es[k - 1];
            rp_wait(rp->out_c, k - 1, c);
            CK(cudaStreamWaitEvent(e.st, rp->ev_out[k - 1][r], 0));
            if (m->peer_ok(a.dev, e.dev)) {
                CK(cudaMemcpyPeerAsync(e.x, e.dev, a.x, a.dev, xb, e.st));
                CK(cudaMemcpyPeerAsync(e.pos0, e.dev, a.pos0, a.dev, 4, e.st));
                CK(cudaMemcpyPeerAsync(e.tok, e.dev, a.tok, a.dev, (size_t) T * 4, e.st));
            } else {
                size_t off = 0;
                const std::pair<void*, size_t> parts[] = {{e.x, xb}, {e.pos0, 4}, {e.tok, (size_t) T * 4}};   // (an array: CUDA 12 nvcc cannot deduce a braced list)
                for (auto [dst, nb] : parts) {
                    CK(cudaMemcpyAsync(dst, a.xbuf + off, nb, cudaMemcpyHostToDevice, e.st));
                    off += (nb + 255) / 256 * 256;
                }
            }
            CK(cudaEventRecord(rp->ev_got[k][r], e.st));
            rp_set(rp->got_c, k, c);
            e.part_begin(*this, T);
            e.mtab_now = nullptr;
        }
        e.beat_slot = bslot;
        e.q4_layers((size_t) e.lo, (size_t) (e.hi < 0 ? (int64_t) m->layers.size() : e.hi), T, p0, e.pos0, false, false);
        e.beat_slot = -1;
        {
            std::lock_guard<std::mutex> lk(rp->mu);
            rp->enq_c[k] = c;
        }
        if (k + 1 == n) {   // the last GPU: the head's mixer as forward() runs it, then the MTP block's prompt pass (or the seed)
            e.pmk(kPrHead);
            e.hc_mix(m->hch_norm, m->hch_down, m->hch_up, nullptr, T, e.hmain);
            if (heads > 0) {   // (the read's last chunk: its last row's logits and pick, as forward() makes them)
                const int N = (int) g.n_embd;
                if (e.hs_help && heads <= kVerify) e.head_rows_split(e.hmain + (size_t) (T - heads) * N, heads, e.logits, e.pick);
                else e.head_rows(e.hmain + (size_t) (T - heads) * N, heads, e.logits, e.pick);
                CK(cudaSetDevice(e.dev));
            }
            if (mtp_pass) e.mtp_prompt(T, p0);
            else CK(cudaMemcpyAsync(e.hlast, e.x + (size_t) (T - 1) * e.SW, (size_t) e.SW * 4, cudaMemcpyDeviceToDevice, e.st));
            return;
        }
        Engine& b = *es[k + 1];
        if (!m->peer_ok(e.dev, b.dev)) {
            size_t off = 0;
            const std::pair<const void*, size_t> parts[] = {{e.x, xb}, {e.pos0, 4}, {e.tok, (size_t) T * 4}};
            for (auto [src, nb] : parts) {
                if (off + nb > e.xbuf_bytes) {
                    std::fprintf(stderr, "saguaro q36: split hand-off of %zu bytes past the staging (%zu)\n", off + nb, e.xbuf_bytes);
                    std::exit(1);
                }
                CK(cudaMemcpyAsync(e.xbuf + off, src, nb, cudaMemcpyDeviceToHost, e.st));
                off += (nb + 255) / 256 * 256;
            }
        }
        CK(cudaEventRecord(rp->ev_out[k][r], e.st));
        rp_set(rp->out_c, k, c);
    }
    /// Chunk T rows at p0 pipelined: GPU 0's part here, the later GPUs' parts queued to their threads.
    void rp_chunk(int T, int64_t p0, int bslot, bool mtp_pass, int heads) {
        rp_init();
        const int64_t c = rp->next_c++;
        rp_part(0, c, T, p0, bslot, mtp_pass, heads);
        CK(cudaSetDevice(dev));
        {
            std::lock_guard<std::mutex> lk(rp->mu);
            for (size_t k = 1; k < rp->q.size(); ++k)
                rp->q[k].push_back([this, k, c, T, p0, bslot, mtp_pass, heads] { rp_part(k, c, T, p0, bslot, mtp_pass, heads); });
            rp->last_c = c;
        }
        rp->cv.notify_all();
    }
    /// Every GPU's part of the pipelined chunks enqueued, and each GPU's stream after the next one's copy of the last: a
    /// forward() of its own (a decode window, the read's last chunk) may follow on this thread.
    void read_quiesce() {
        if (!rp || rp->last_c < 0) return;
        {
            std::unique_lock<std::mutex> lk(rp->mu);
            rp->cv.wait(lk, [&] {
                for (size_t k = 1; k < rp->q.size(); ++k)
                    if (!rp->q[k].empty() || rp->busy[k]) return false;
                return true;
            });
        }
        const std::vector<Engine*> es = all_engines();
        const int64_t c = rp->last_c;
        for (size_t k = 0; k + 1 < es.size(); ++k) {
            CK(cudaSetDevice(es[k]->dev));
            CK(cudaStreamWaitEvent(es[k]->st, rp->ev_got[k + 1][(size_t) (c % ReadPipe::R)], 0));
        }
        CK(cudaSetDevice(dev));
        rp->last_c = -1;
    }
    /// (beats) chunk c's part on GPU k is enqueued: its layer events are this chunk's
    bool rp_enqueued(size_t k, int64_t c) {
        if (!rp || c < 0) return true;
        std::lock_guard<std::mutex> lk(rp->mu);
        return rp->enq_c[k] >= c;
    }
    template <class F> int64_t process(const int32_t* toks, int64_t n, F on_chunk_) {
        const int N = (int) m->g.n_embd;
        auto on_chunk = [&](int64_t done) -> bool {   // a callback returning void never cancels
            if constexpr (std::is_void_v<decltype(on_chunk_(done))>) {
                on_chunk_(done);
                return true;
            } else {
                return on_chunk_(done);
            }
        };
        if (n == 1) {
            need(cur, pos + 1);
            CK(cudaStreamSynchronize(st));   // the pinned staging is free again
            hpin[0] = toks[0];
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            ple_stage(toks, 1);
            chunk_pictures(pos, 1);
            rows_deferred = true;
            // a prompt cell of a picture request (its rotary position is in the table, its row a picture's) runs eagerly
            if (mtab_now || map_on) forward(1, pos, 1, false, false);
            else graph_run(gs().g1, [&] { forward(1, pos, 1, use_graph, false); });
            mtab_now = nullptr;
            map_on = false;
            rows_deferred = false;
            seed_from_row(0);
            pos += 1;
            after_rows(1);
            on_chunk(1);
            return 1;
        }
        // a split pipelines the read: a chunk's last GPU hands nothing back to the first, which starts the next chunk as soon
        // as its own layers of this one are done (chunk c + 1 on GPU 0 while chunk c is on GPU 1 ...).  Each GPU's work stays
        // in its stream's order and a hand-off holds the GPU before it until the copy is taken (got), so a GPU is at most a
        // chunk ahead of the next; the host waits for the first GPU only.  The read's end (and a cut) waits for every GPU.
        // SAGUARO_Q36_READ_PIPE=0: every chunk through every GPU before the next (as before).
        static const bool pipe_env = [] {
            const char* v = std::getenv("SAGUARO_Q36_READ_PIPE");
            return !(v && v[0] == '0');
        }();
        const bool piped = pipe_env && !parts.empty() && m->q4;
        beat_q.clear();
        beat_done = 0;
        beat_last = Clock::now();
        // the read's cells backed up front (as the server's room() does): growing the cache per chunk maps VRAM and pins host
        // chunks (cudaHostAlloc) between chunks, which waits for the cards and would drain a pipelined read
        need(cur, pos + n);
        if (m->q4)
            for (Engine* e : all_engines())
                if (e->beat_ev.empty()) e->beat_ev.assign((size_t) kBeatRing * m->layers.size(), nullptr);
        auto settle = [&](int64_t through) {   // (every GPU done with the read: what callers read or copy next is in place)
            read_quiesce();
            if (piped) {
                wait_for(tail(), *this);
                CK(cudaSetDevice(dev));
            }
            wait_beating(st);
            beat_q.clear();
            beat_done = through;
        };
        // a pipelined read is cut into at least 2 chunks a GPU (512 rows at least), so a read shorter than one chunk still keeps
        // every card busy (one chunk walks the cards one after another) - SAGUARO_Q36_PIPE_MIN_ROWS sets the floor, 0 = off
        static const int pipe_min = [] { const char* v = std::getenv("SAGUARO_Q36_PIPE_MIN_ROWS");
                                         return v ? std::max(0, std::atoi(v)) : 512; }();
        int step = tmax;
        if (piped && pipe_min > 0) {
            const int64_t want = (n + 2 * (int64_t) (parts.size() + 1) - 1) / (2 * (int64_t) (parts.size() + 1));
            step = (int) std::min<int64_t>(tmax, std::max<int64_t>(std::max(pipe_min, kVerify + 1), (want + 255) / 256 * 256));
        }
        for (int64_t i = 0; i < n; i += step) {
            const int T = (int) std::min<int64_t>(step, n - i);
            need(cur, pos + T);
            static const bool ptrace = std::getenv("SAGUARO_Q36_PIPE_TRACE") != nullptr;
            const auto tw0 = Clock::now();
            wait_beating(st);   // (the first GPU's: its pinned staging is free again)
            if (ptrace) std::fprintf(stderr, "saguaro q36 PIPE_TRACE: chunk at %lld: start wait %.1f ms\n", (long long) pos, ms_since(tw0));
            if (prof.on)
                for (Engine* P : all_engines()) P->prof_chunk = true;
            if (rp && rp->last_c >= 0 && parts.size() > 0) {   // (GPU 1 copied the last pipelined chunk's tok / pos0 first)
                rp_wait(rp->got_c, 1, rp->last_c);
                CK(cudaStreamWaitEvent(st, rp->ev_got[1][(size_t) (rp->last_c % ReadPipe::R)], 0));
            }
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            pmk(kPrPleStage);
            ple_stage(toks + i, T);
            chunk_pictures(pos, T);
            tr(1, "prompt chunk at cell %lld (%d rows): the main model", (long long) pos, T);
            prompt_chunk = true;
            read_pipe = piped && i + T < n;
            const int bslot = (m->q4 && T > kVerify) ? beat_next++ % kBeatRing : -1;
            // (SAGUARO_Q36_MTP_NO_PROMPT=1, a bisection switch: no MTP pass over the prompt - drafts then attend to stale
            // MTP K/V, fewer are accepted; the text is the same)
            static const bool no_mtp_prompt = std::getenv("SAGUARO_Q36_MTP_NO_PROMPT") != nullptr;
            const bool mtp_pass = m->has_mtp && mtp_d > 0 && !(m->q4 && no_mtp_prompt);
            // a pipelined chunk (not the read's last, no picture rows, no profile): the later GPUs' parts on their threads
            const bool threaded = piped && !mtab_now && !map_on && !prof.on && T > kVerify && bslot >= 0;
            if (threaded) {
                const bool last_chunk = i + T == n;
                rp_chunk(T, pos, bslot, mtp_pass, last_chunk ? 1 : 0);
                beat_q.push_back({i, T, bslot, rp->last_c});
                if (last_chunk) {   // (its pick back on this GPU, as forward() hands it: greedy() reads it here)
                    read_quiesce();
                    Engine& t = tail();
                    handoff(t, *this, {{t.pick, pick, (size_t) 4}});
                    CK(cudaSetDevice(dev));
                }
                read_pipe = false;
                prompt_chunk = false;
                pos += T;
                const auto tw1 = Clock::now();
                wait_beating(st);
                if (ptrace) std::fprintf(stderr, "saguaro q36 PIPE_TRACE: chunk end wait %.1f ms (threaded)\n", ms_since(tw1));
                {
                    int k = 0;
                    beat_poll(k);
                    if (beat_q.empty()) beat_done = i + T;
                }
                mtab_now = nullptr;
                map_on = false;
                if (!on_chunk(i + T)) {
                    settle(i + T);
                    if (m->hybrid && !read_goes_on) rebalance(hybrid_swaps_after_prompt);
                    return i + T;
                }
                continue;
            }
            read_quiesce();   // (a chunk on this thread alone after pipelined ones: their hand-offs in every stream first)
            for (Engine* e : all_engines()) e->beat_slot = bslot;
            forward(T, pos, i + T == n ? 1 : 0, false, false);
            for (Engine* e : all_engines()) e->beat_slot = -1;
            CK(cudaSetDevice(dev));
            if (bslot >= 0) beat_q.push_back({i, T, bslot});
            read_pipe = false;
            prompt_chunk = false;
            if (mtp_pass) {
                pmk(kPrMtp);
                prof_mtp = true;
                for (Engine* P : parts) P->prof_mtp = true;
            }
            if (mtp_pass && m->q4) {
                Engine& M = mtp_eng();   // (a split: the last GPU, whose x holds the chunk's residual rows)
                if (&M != this) CK(cudaSetDevice(M.dev));
                M.mtp_prompt(T, pos);   // (on the last GPU's stream, after its layers of this chunk)
                if (&M != this) CK(cudaSetDevice(dev));
            } else if (mtp_pass) {
                // seeds: h_{q-1} for each row q: hlast, then this chunk's rows 0 .. T - 2 (in `y`, free here)
                CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                if (T > 1)
                    CK(cudaMemcpyAsync(mtp_seed() + N, hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
                forward_mtp(T, pos, mtp_seed(), false, false);
            }
            if (!(mtp_pass && m->q4)) seed_from_row(T - 1);
            pos += T;
            tr(1, "");
            const auto tw1 = Clock::now();
            wait_beating(st);
            if (ptrace) std::fprintf(stderr, "saguaro q36 PIPE_TRACE: chunk end wait %.1f ms (t %.0f)\n", ms_since(tw1),
                                     std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count());
            {
                int k = 0;
                beat_poll(k);
                if (beat_q.empty()) beat_done = i + T;   // (no chunk left in flight: all of it, beats or not)
            }
            if (prof.on) {
                prof_mtp = false;
                for (Engine* P : all_engines()) {
                    P->prof_mtp = false;
                    P->prof_flush();
                    P->prof_chunk = false;
                    P->prof.chunks += 1;
                    P->prof.rows += T;
                }
                CK(cudaSetDevice(dev));
            }
            mtab_now = nullptr;
            map_on = false;
            if (!on_chunk(i + T)) {
                settle(i + T);
                if (m->hybrid && !read_goes_on) rebalance(hybrid_swaps_after_prompt);
                return i + T;
            }
        }
        settle(n);
        if (m->hybrid && !read_goes_on) rebalance(hybrid_swaps_after_prompt);
        return n;
    }

    // ---- batch rows: one decode window for the next token of several sessions
    struct Row { int slot; int32_t tok; };
    long long win_count = 0;
    std::map<int, cudaGraphExec_t> row_graphs;   // by (rows, groups, kind): graphs of the batch windows
    /// A slot's rows of one window: `n` consecutive cells from the session's position (1: the next token; 2: also an MTP
    /// proposal the window verifies).
    struct Group { int slot; int n; int32_t tok[kVerify]; };
    int32_t rows_pick[kVerify] = {};
    int rows_G_last = 0;   // groups of the window run last (commit_rows takes their keep counts)

    void run_graph_key(int key, const std::function<void()>& body) {
        if (!use_graph) { body(); return; }
        graph_run(row_graphs[key], body);
    }

    /// One window over the groups' rows.  `verify`: a verify window - the GDN state is read, not written (commit_rows writes
    /// it for the kept rows) and the sessions' positions stay.  The greedy picks end up in rows_pick (one per row), every
    /// row's logits in `logits`.  Without verify the sessions' positions advance by their rows.
    // ---- pipelined windows (a split, several conversations): each lane - one or two conversations - has its own window
    // in flight; the cards' streams run them one after another, so while one lane's window is on GPU k the next is on
    // GPU k - 1.  A lane's host-side staging (its rows, its PLE rows, its picks and logits read back from the last GPU)
    // is its own; the device buffers are each card's, in its stream's order; the hand-offs hold a card until the next
    // has copied (got).  Its results come back by an event on the last GPU (wait_lane).
    struct PipeOut {
        int32_t* out = nullptr;     // pinned: the rows' picks
        float* lg = nullptr;        // pinned: the rows' logits [kVerify][V]
        bool lg_on = false;         // ... read back for this window (a row samples, or its answer may be stopped)
        cudaEvent_t ev = nullptr;   // on the last GPU: the window's results are in
        std::vector<std::pair<int, int>> seeds;   // (session, row): the MTP seed copies
    };
    struct Lane {
        PipeOut o;
        std::vector<int32_t*> hrow;   // pinned row staging, one per engine (this one, then the parts)
        uint8_t* ple_pin = nullptr;   // pinned PLE row staging (this engine: the PLE layer is the first GPU's)
        std::vector<int> slots;       // the conversations of its window in flight (empty: idle)
    };
    std::vector<Lane> lanes;
    PipeOut* pipe = nullptr;          // forward(): this window is a lane's
    bool prompt_chunk = false;        // forward(): a prompt chunk (process): a split hands its tokens on too
    bool read_pipe = false;           // forward(): a pipelined read's chunk before its last: no wait back on the first GPU
    void pipe_init(int n) {
        const auto& g = m->g;
        lanes.resize((size_t) n);
        Engine& t = tail();
        for (Lane& L : lanes) {
            for (Engine* e : all_engines()) {
                CK(cudaSetDevice(e->dev));
                int32_t* h = nullptr;
                CK(cudaHostAlloc((void**) &h, 128 * sizeof(int32_t), cudaHostAllocDefault));
                L.hrow.push_back(h);
            }
            CK(cudaSetDevice(dev));
            if (ple_pin) {
                const auto& P = m->ple;
                const size_t stage = std::max((size_t) tmax * (size_t) P.n_heads * P.trow,
                                              (size_t) tmax * (size_t) P.n_heads * P.head_dim * 4);
                CK(cudaHostAlloc((void**) &L.ple_pin, stage, cudaHostAllocDefault));
            }
            CK(cudaSetDevice(t.dev));
            CK(cudaHostAlloc((void**) &L.o.out, kVerify * sizeof(int32_t), cudaHostAllocDefault));
            CK(cudaHostAlloc((void**) &L.o.lg, (size_t) kVerify * g.n_vocab * 4, cudaHostAllocDefault));
            CK(cudaEventCreateWithFlags(&L.o.ev, cudaEventDisableTiming));
        }
        CK(cudaSetDevice(dev));
    }
    /// Lane ln's window: one token of each of the rows' sessions, launched without waiting (its picks, logits in the
    /// lane's PipeOut once wait_lane returns).  The sessions' positions move on now.
    double pipe_launch_ms = 0, pipe_wait_ms = 0;   // host time enqueueing lanes' windows / waiting for their results
    long long pipe_n = 0;
    void launch_lane(int ln, const Row* rows, int nb, bool seeds, bool want_lg = false) {
        const auto t_l = Clock::now();
        Lane& L = lanes[(size_t) ln];
        int32_t* keep_h = hrow;
        uint8_t* keep_p = ple_pin;
        std::vector<int32_t*> keep_ph;
        for (Engine* P : parts) keep_ph.push_back(P->hrow);
        hrow = L.hrow[0];
        for (size_t k = 0; k < parts.size(); ++k) parts[k]->hrow = L.hrow[k + 1];
        if (L.ple_pin) ple_pin = L.ple_pin;
        if (!is_twin) sess[(size_t) cur].pos = pos;   // (a twin: the read on its engine owns the current session)
        int64_t pmax = 0;
        L.o.seeds.clear();
        L.o.lg_on = want_lg;
        L.slots.clear();
        for (int g = 0; g < nb; ++g) {
            const Sess& ss = sess[(size_t) rows[g].slot];
            hrow[40 + g] = rows[g].slot;
            hrow[48 + g] = g;
            hrow[56 + g] = 1;
            hrow[g] = rows[g].tok;
            hrow[8 + g] = (int32_t) ss.pos;
            hrow[16 + g] = rows[g].slot;
            hrow[24 + g] = ss.rdelta;
            pmax = std::max<int64_t>(pmax, ss.pos);
            need(rows[g].slot, ss.pos + 1);
            if (seeds) L.o.seeds.push_back({rows[g].slot, g});
            L.slots.push_back(rows[g].slot);
        }
        const int T = nb, G = nb;
        CK(cudaMemcpyAsync(tok, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gslot, hrow + 40, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_grow0, hrow + 48, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        if (m->ple.layer >= 0) {
            std::vector<int> sl((size_t) T);
            for (int r = 0; r < T; ++r) sl[(size_t) r] = hrow[16 + r];
            ple_stage(hrow, T, sl.data());
        }
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = G;
        rows_deferred = true;
        pipe = &L.o;
        forward(T, pmax, T, false, false);
        pipe = nullptr;
        rows_deferred = false;
        rows_mode = false;
        for (int g = 0; g < nb; ++g) sess[(size_t) rows[g].slot].pos += 1;
        if (!is_twin) pos = sess[(size_t) cur].pos;
        hrow = keep_h;
        ple_pin = keep_p;
        for (size_t k = 0; k < parts.size(); ++k) parts[k]->hrow = keep_ph[k];
        pipe_launch_ms += ms_since(t_l);
        ++pipe_n;
    }
    /// Lane ln's window done (its results in lanes[ln].o).
    void wait_lane(int ln) {
        const auto t_w = Clock::now();
        Engine& t = tail();
        CK(cudaSetDevice(t.dev));
        CK(cudaEventSynchronize(lanes[(size_t) ln].o.ev));
        CK(cudaSetDevice(dev));
        pipe_wait_ms += ms_since(t_w);
        static const bool log = std::getenv("SAGUARO_Q36_PIPE_LOG") != nullptr;
        if (log && pipe_n % 256 == 0 && pipe_n > 0)
            std::fprintf(stderr, "saguaro q36 PIPE: %lld windows, host ms a window: %.2f launching, %.2f waiting\n", pipe_n,
                         pipe_launch_ms / (double) pipe_n, pipe_wait_ms / (double) pipe_n);
    }

    void run_rows(const Group* gr, int G, bool verify, bool count = true) {
        if (!is_twin) sess[(size_t) cur].pos = pos;   // (a twin: the read on its engine owns the current session)
        CK(cudaStreamSynchronize(st));   // the pinned staging is free again
        int64_t pmax = 0;
        int T = 0;
        for (int g = 0; g < G; ++g) {
            const Sess& ss = sess[(size_t) gr[g].slot];
            hrow[40 + g] = gr[g].slot;
            hrow[48 + g] = T;
            hrow[56 + g] = gr[g].n;
            for (int j = 0; j < gr[g].n; ++j) {
                hrow[T] = gr[g].tok[j];
                hrow[8 + T] = (int32_t) (ss.pos + j);
                hrow[16 + T] = gr[g].slot;
                hrow[24 + T] = ss.rdelta;
                ++T;
            }
            pmax = std::max<int64_t>(pmax, ss.pos + gr[g].n - 1);
            need(gr[g].slot, ss.pos + gr[g].n);
        }
        CK(cudaMemcpyAsync(tok, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gslot, hrow + 40, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_grow0, hrow + 48, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        if (m->ple.layer >= 0) {   // q4 PLE: each row's n-gram rows from its own session's last tokens
            std::vector<int> sl((size_t) T);
            for (int r = 0; r < T; ++r) sl[(size_t) r] = hrow[16 + r];
            ple_stage(hrow, T, sl.data());
        }
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = G;
        rows_deferred = true;
        run_graph_key((verify ? 1000 : 0) + G * 10 + (T - G), [&] { forward(T, pmax, T, use_graph, verify); });
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) rows_pick[r] = hrow[32 + r];
        if (!verify)
            for (int g = 0; g < G; ++g) sess[(size_t) gr[g].slot].pos += gr[g].n;
        if (!is_twin) pos = sess[(size_t) cur].pos;
        rows_G_last = G;
        if (m->hybrid) {
            if (count) count_rows(T);   // (Qwen4's batch drafting counts the kept rows only: count_kept)
            if (++win_count % kRebalanceEvery == 0) rebalance(8);
        }
    }
    /// One window for the next token of each of the rows' sessions (no proposals): the greedy picks in rows_pick.
    void step_rows(const Row* rows, int nb) {
        Group gr[kVerify];
        for (int r = 0; r < nb; ++r) gr[r] = {rows[r].slot, 1, {rows[r].tok, 0}};
        run_rows(gr, nb, false);
    }
    /// A split's later GPU after a verify window over groups (its row tables from part_begin): its GDN layers keep the
    /// groups' first keep[g] rows (commit_rows' kernels; the positions are the first engine's).
    void commit_rows_gdn(const int* keep, int G) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        for (int i = 0; i < G; ++i) hrow[56 + i] = keep[i];
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn || !in_range(l)) continue;
            k_conv_seq<<<dim3(C / 128, G), 128, 0, st>>>(nullptr, v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, 1, true,
                                                         d_conv_tab + l * n_sess, d_gslot, d_grow0, d_gcnt);
            k_gdn_seq<<<dim3(HV, G), dim3(128, 4), 0, st>>>(nullptr, v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm,
                                                            m->eps, nullptr, HK, HV, 1, true, d_S_tab + l * n_sess,
                                                            d_gslot, d_grow0, d_gcnt);
        }
    }
    /// After run_rows(.., verify = true): the GDN state of group g takes its first keep[g] rows (the conv history and the
    /// recurrence run again over the rows' kept inputs, as commit() does) and the session advances by keep[g].
    void commit_rows(const Group* gr, const int* keep, int G) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        sess[(size_t) cur].pos = pos;
        for (int i = 0; i < G; ++i) hrow[56 + i] = keep[i];   // (hrow's slot / first-row words are the window's, unchanged)
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        rows_mode = true;
        rows_G = G;
        each_part([&](Engine& P) { P.commit_rows_gdn(keep, G); });   // (a split: each GPU its own layers)
        run_graph_key(2000 + G, [&] {
            for (size_t l = 0; l < m->layers.size(); ++l) {
                const Layer& L = m->layers[l];
                if (L.attn || !in_range(l)) continue;
                k_conv_seq<<<dim3(C / 128, G), 128, 0, st>>>(nullptr, v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, 1, true,
                                                             d_conv_tab + l * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, G), dim3(128, 4), 0, st>>>(nullptr, v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm,
                                                                m->eps, nullptr, HK, HV, 1, true, d_S_tab + l * n_sess,
                                                                d_gslot, d_grow0, d_gcnt);
            }
        });
        rows_mode = false;
        CK(cudaStreamSynchronize(st));
        each_part([](Engine& P) { CK(cudaStreamSynchronize(P.st)); });   // (their hrow words are reused)
        for (int i = 0; i < G; ++i) sess[(size_t) gr[i].slot].pos += keep[i];
        pos = sess[(size_t) cur].pos;
    }

    /// The MTP block over rows of several sessions: row r reads token tok at cell `cell` of session `slot` and the seed
    /// hidden at `seed` (device, n_embd floats); its draft - the block's greedy pick after that row - ends up in
    /// mtp_pick[r], and the block's K / V cells are written.
    struct MtpRow { int slot; int32_t tok; int64_t cell; const float* seed; };
    int32_t mtp_pick[kVerify] = {};
    float* logits_mr = nullptr;
    int32_t* pick_mr = nullptr;
    void mtp_rows(const MtpRow* rows, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (!logits_mr) {
            logits_mr = dalloc((size_t) kVerify * g.n_vocab);
            pick_mr = dalloc_t<int32_t>(kVerify);
        }
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));
        int64_t pmax = 0;
        for (int r = 0; r < T; ++r) {
            hrow[r] = rows[r].tok;
            hrow[8 + r] = (int32_t) rows[r].cell;
            hrow[16 + r] = rows[r].slot;
            hrow[24 + r] = sess[(size_t) rows[r].slot].rdelta;
            pmax = std::max<int64_t>(pmax, rows[r].cell);
            need(rows[r].slot, rows[r].cell + 1);
            CK(cudaMemcpyAsync(mtp_seed() + (size_t) r * N, rows[r].seed, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(tok_m, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = T;
        rows_deferred = true;
        run_graph_key(3000 + T, [&] {
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
            k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);                 // [e | ...]
            k_rms_ld<<<T, kThreads, 0, st>>>(mtp_seed(), N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);   // [... | h]
            mm(m->eh_proj, mtp_cat, x, T);
            k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
            layer(m->mtp, m->layers.size(), T, pmax, pos0_m, use_graph, false, m->mtp_shnorm, hmtp);
            mm(m->head, hmtp, logits_mr, T);
            k_argmax<<<dim3(kArgBlocks, T), kThreads, 0, st>>>(logits_mr, (int) g.n_vocab, pick_mr, amv, ami, false);
            k_argmax<<<dim3(1, T), kThreads, 0, st>>>(logits_mr, kArgBlocks, pick_mr, amv, ami, true);
        });
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick_mr, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) mtp_pick[r] = hrow[32 + r];
    }
    // ---- Qwen4: drafting for several conversations together (--batch N with --mtp; Serve::window_spec4).  Each drafting
    // conversation's rows - its next token and its drafts - go into ONE verify window with the others' (run_rows: a
    // group per conversation, its rows in sequence on its own recurrent state); each keeps its accepted rows
    // (commit_rows), its PLE conv history and n-gram window are put back to the kept rows (ple_save_rows / ple_keep_rows),
    // its K / V and indexer cells past them are overwritten by position later, as alone.
    int spec_batch_max = 0;     // conversations that may draft together (SAGUARO_Q36_MTP_BATCH_MAX; 0: none in a batch)
    float* seed4 = nullptr;     // [kVerify][SW] the seeds of an MTP rows call, gathered
    float* chain4 = nullptr;    // [n_sess][SW] each session's last MTP residual: its next chained draft's seed
    float* hsel4 = nullptr;     // [kVerify][N] the normed MTP rows whose draft is read
    float* ple_bank = nullptr;  // [n_sess][hist][hc N] the sessions' PLE histories before a verify window
    /// A row of the MTP block: token `tok` at cell `cell` of session `slot`, seeded by the [hc][N] residual at `seed`
    /// (device); `head`: its draft is read (mtp_pick4, in the order of such rows) and its residual becomes the session's
    /// chained seed (chain4).
    struct MtpRow4 { int slot; int32_t tok; int64_t cell; const float* seed; bool head; };
    int32_t mtp_pick4[kVerify] = {};
    void mtp_rows4(const MtpRow4* rows, int T) {
        Engine& M = mtp_eng();
        if (&M != this) {   // a split: the block on the last GPU (the rows' seeds are its buffers: hlast, chain4, xmain4)
            mtp_sync_pos();
            CK(cudaSetDevice(M.dev));
            M.mtp_rows4(rows, T);
            CK(cudaSetDevice(dev));
            std::copy(M.mtp_pick4, M.mtp_pick4 + kVerify, mtp_pick4);
            return;
        }
        const auto& g = m->g;
        const int N = (int) g.n_embd, HC = (int) g.hc;
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));   // the pinned staging is free again
        int64_t pmax = 0;
        for (int r = 0; r < T; ++r) {
            hrow[r] = rows[r].tok;
            hrow[8 + r] = (int32_t) rows[r].cell;
            hrow[16 + r] = rows[r].slot;
            hrow[24 + r] = sess[(size_t) rows[r].slot].rdelta;
            pmax = std::max<int64_t>(pmax, rows[r].cell);
            need(rows[r].slot, rows[r].cell + 1);   // (the MTP block's cell of the row: backed before it is written)
            CK(cudaMemcpyAsync(seed4 + (size_t) r * SW, rows[r].seed, (size_t) SW * 4, cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(tok_m, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = T;
        tr(1, "batch drafts: the MTP block over %d rows", T);
        const bool gm = use_graph && mtp_graph;
        auto body = [&] {
            K::iq_embed_rows(m->embd_type, m->embd_mtp, m->embd_row, tok_m, T, N, y, st);
            k_rms<<<T, kThreads, 0, st>>>(y, m->mtp_enorm, h, N, m->eps);
            k_mtp_cat<<<dim3(HC, T), kThreads, 0, st>>>(h, seed4, T, nullptr, m->mtp_hnorm, mcat4, N, m->eps);
            for (int r0 = 0; r0 < T * HC; r0 += tmax)
                mm(m->eh_proj, mcat4 + (size_t) r0 * 2 * N, x + (size_t) r0 * N, std::min(tmax, T * HC - r0));
            const Layer& L = m->mtp;
            hc_mix(L.hca_norm, L.hca_down, L.hca_up, &L.hca_inj, T, h, &L.hca_dinj);
            layer(L, m->layers.size(), T, pmax, pos0_m, gm, false, nullptr, nullptr);
            hc_mix(m->mtp_hch_norm, m->mtp_hch_down, m->mtp_hch_up, nullptr, T, hmtp);
        };
        if (gm) run_graph_key(4000 + T, body);
        else body();
        rows_mode = false;
        int nh = 0;
        for (int r = 0; r < T; ++r) {
            if (!rows[r].head) continue;
            CK(cudaMemcpyAsync(hsel4 + (size_t) nh * N, hmtp + (size_t) r * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(chain4 + (size_t) rows[r].slot * SW, x + (size_t) r * SW, (size_t) SW * 4,
                               cudaMemcpyDeviceToDevice, st));
            ++nh;
        }
        if (nh > 0) {
            tr(1, "batch drafts: the draft head over %d rows", nh);
            draft_rows(hsel4, nh, logits_mr, pick_mr);
            CK(cudaMemcpyAsync(hrow + 32, pick_mr, (size_t) nh * 4, cudaMemcpyDeviceToHost, st));
        }
        CK(cudaStreamSynchronize(st));
        tr(1, "");
        for (int k = 0; k < nh; ++k) mtp_pick4[k] = hrow[32 + k];
    }
    /// The PLE conv histories of the G sessions, kept aside before a verify window over them (its rows move them).
    void ple_save_rows(const Group* gr, int G) {
        if (m->ple.layer < 0) return;
        const size_t HS = (size_t) m->ple.hist * m->g.hc_dim();
        for (int i = 0; i < G; ++i)
            CK(cudaMemcpyAsync(ple_bank + (size_t) gr[i].slot * HS, sess[(size_t) gr[i].slot].ple_hist, HS * 4,
                               cudaMemcpyDeviceToDevice, st));
    }
    /// After the verify window: each session's PLE history is its saved one moved on by its kept rows (the window's conv
    /// inputs, rows row0[i] ..), its n-gram window the saved one (prev[i]) plus the kept rows' tokens.
    void ple_keep_rows(const Group* gr, const int* row0, const int* keep, int G, const std::vector<std::vector<int32_t>>& prev) {
        const auto& P = m->ple;
        if (P.layer < 0) return;
        const int H = (int) m->g.hc_dim();
        const size_t HS = (size_t) P.hist * H;
        for (int i = 0; i < G; ++i) {
            Sess& ss = sess[(size_t) gr[i].slot];
            CK(cudaMemcpyAsync(ss.ple_hist, ple_bank + (size_t) gr[i].slot * HS, HS * 4, cudaMemcpyDeviceToDevice, st));
            k_ple_hist_keep<<<grid1(H), kThreads, 0, st>>>(ss.ple_hist, pnorm + (size_t) row0[i] * H, keep[i], H, P.hist);
            std::vector<int32_t> pv = prev[(size_t) i];
            for (int j = 0; j < keep[i]; ++j) pv.push_back(gr[i].tok[j]);
            if ((int) pv.size() > P.ngram - 1) pv.erase(pv.begin(), pv.end() - (P.ngram - 1));
            ss.ple_prev = pv;
        }
    }
    /// The hybrid mode's routing counts of the kept rows of a verify window (rows row0[i] .. + keep[i] - 1).
    void count_kept(const int* row0, const int* keep, int G) {
        if (!m->hybrid) return;
        each_part([&](Engine& P) { P.count_kept(row0, keep, G); });   // (a split: each GPU its own layers' counts)
        const int Kp = (int) m->top_k;
        for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li) {
            if (row_ids[li].empty()) continue;
            for (int i = 0; i < G; ++i)
                for (int e = row0[i] * Kp; e < (row0[i] + keep[i]) * Kp; ++e) hy[li].score[(size_t) row_ids[li][(size_t) e]] += 1.0;
        }
    }

    /// Row r's logits of the last step_rows, on the host.
    void host_logits_row(int r, std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        Engine& t = tail();   // (a split: the last GPU's, which ran the head)
        if (&t != this) CK(cudaSetDevice(t.dev));
        CK(cudaMemcpyAsync(out.data(), t.logits + (size_t) r * m->g.n_vocab, out.size() * 4, cudaMemcpyDeviceToHost, t.st));
        CK(cudaStreamSynchronize(t.st));
        if (&t != this) CK(cudaSetDevice(dev));
    }

    /// Session dst takes session src's state: the recurrent state, the cache's first src.pos cells, the position, the
    /// pictures' offset (for a conversation read in one session that continues in another).
    void copy_session(int src, int dst) {
        if (src == dst) return;
        sess[(size_t) cur].pos = pos;
        each_part([&](Engine& P) {   // a split: each GPU's layers (their positions are this engine's)
            P.pos = pos;
            for (size_t i = 0; i < sess.size(); ++i) P.sess[i].pos = sess[i].pos;
            P.copy_session(src, dst);
        });
        const auto& g = m->g;
        const Sess& a = sess[(size_t) src];
        Sess& b = sess[(size_t) dst];
        const size_t C = (size_t) g.ssm_conv_channels;
        for (size_t l = 0; l < a.conv.size(); ++l) {
            if (a.conv[l]) {
                CK(cudaMemcpyAsync(b.conv[l], a.conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b.S[l], a.S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                                   cudaMemcpyDeviceToDevice, st));
            }
        }
        if (a.pos > 0) {   // the cells (every attention layer's K / V, the indexer keys) and the pooled blocks
            need(dst, a.pos);
            const int64_t rc = std::min<int64_t>(a.pos, a.store->cells.cap);   // (the ring's cells: a prefix of its rows)
            CK(cudaMemcpyAsync(b.store->cells.base, a.store->cells.base, (size_t) rc * kvf.cell, cudaMemcpyDeviceToDevice, st));
            if (a.store->host.present()) {   // the spill: the host copy, and the copy's page tables start empty
                CK(cudaStreamSynchronize(st));
                const HostKv &ha = a.store->host, &hb = b.store->host;
                for (size_t k = 0; k < ha.chunks.size() && ((int64_t) k << ha.hsh) < a.pos; ++k)
                    std::memcpy(hb.chunks[k], ha.chunks[k],
                                (size_t) std::min<int64_t>(1ll << ha.hsh, a.pos - ((int64_t) k << ha.hsh)) * kvf.cell);
                kv_forget(dst);
            }
            if (m->q4 && a.pos / g.idx_block > 0)
                CK(cudaMemcpyAsync(b.store->pools.base, a.store->pools.base, (size_t) (a.pos / g.idx_block) * kvf.pool,
                                   cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(b.hlast, a.hlast, (size_t) SW * 4, cudaMemcpyDeviceToDevice, st));
        if (a.ple_hist)
            CK(cudaMemcpyAsync(b.ple_hist, a.ple_hist, ((size_t) m->ple.hist * g.hc_dim() + 1) * 4, cudaMemcpyDeviceToDevice, st));
        b.ple_prev = a.ple_prev;
        CK(cudaStreamSynchronize(st));
        b.pos = a.pos;
        b.rdelta = a.rdelta;
        b.live = a.live;
        b.imgs = a.imgs;
        if (dst == cur) load_cur();
    }
    // ---- a conversation's state as segments (saved conversations, restore points, parking: strata/qwen35/session_log.hpp).
    // Every buffer a session's tokens live in, named in a fixed order; the split's GPUs (`parts`) add theirs as parts
    // 1.. (their own layers of the same session).  The attention cache is two runs: the cells' records (every attention
    // layer's K / V and indexer key, the MTP block's too - KvFmt, its format in the tag) and the pooled block keys (a
    // row per idx_block cells).  A file, a parked copy and a restore point carry exactly these, so another layout (fp32
    // vs int8 K / V, another group, another split) is another table and its files are refused.  With the spill
    // (--kv-resident) a cell's record is read from / written to the pinned host copy (every cell is there) and the VRAM
    // ring is refilled from it; the page tables start empty (kv_forget) - the same bytes, the same logits.
    struct DevSeg {
        SL::Seg d;
        Engine* e;
        uint8_t* p;
        size_t pitch;            // bytes between a run's rows on the device (0: one row)
        HostKv* hk = nullptr;    // the records of a spilled session: in the host copy's chunks, not at p
    };
    uint32_t kv_tag() const {   // the records' format, in their segment's tag
        return 0x80000u | (uint32_t) kvf.q8 | (uint32_t) kvf.kf16 << 1 | (uint32_t) kvf.ix8 << 2 | (uint32_t) kvf.qdq << 3 |
               (uint32_t) (kvf.grp / 16) << 4;
    }
    void segs_of(int s, uint32_t part, std::vector<DevSeg>& out) {
        const auto& g = m->g;
        Sess& ss = sess[(size_t) s];
        const uint64_t C = (uint64_t) g.ssm_conv_channels;
        for (size_t li = 0; li < ss.conv.size(); ++li) {
            const uint32_t t = (uint32_t) li * 8;
            if (ss.conv[li]) out.push_back({{0, part, t, 1, C * (uint64_t) (g.ssm_d_conv - 1) * 4, 1}, this, (uint8_t*) ss.conv[li], 0});
            if (ss.S[li])
                out.push_back({{0, part, t + 1, 1, (uint64_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, 1}, this,
                               (uint8_t*) ss.S[li], 0});
        }
        if (kvf.cell > 0) {
            KvStore& k = *ss.store;
            out.push_back({{1, part, kv_tag(), 1, (uint64_t) kvf.cell, 1}, this, k.cells.base, 0,
                           k.host.present() ? &k.host : nullptr});
            if (m->q4 && kvf.pool > 0)   // the pooled keys of whole blocks only (a partial block's is made when it completes)
                out.push_back({{1, part, kv_tag() + 0x100000u, 1, (uint64_t) kvf.pool, (uint32_t) g.idx_block}, this,
                               k.pools.base, 0});
        }
        const uint32_t t = 1u << 20;
        out.push_back({{0, part, t, 1, (uint64_t) (m->q4 ? g.hc_dim() : g.n_embd) * 4, 1}, this, (uint8_t*) ss.hlast, 0});
        if (ss.ple_hist)
            out.push_back({{0, part, t + 1, 1, ((uint64_t) m->ple.hist * g.hc_dim() + 1) * 4, 1}, this, (uint8_t*) ss.ple_hist, 0});
    }
    void state_segs(int s, std::vector<DevSeg>& out) {
        out.clear();
        segs_of(s, 0, out);
        for (size_t k = 0; k < parts.size(); ++k) parts[k]->segs_of(s, (uint32_t) k + 1, out);
    }
    std::vector<SL::Seg> seg_table() {
        std::vector<DevSeg> v;
        state_segs(0, v);
        std::vector<SL::Seg> t;
        for (const DevSeg& d : v) t.push_back(d.d);
        return t;
    }
    /// Host bytes <-> a spilled session's records of cells [lo, hi) (the chunks, 1 << hsh cells each).
    static void host_cells(HostKv& hk, uint64_t unit, uint8_t* buf, int64_t lo, int64_t hi, bool to_buf) {
        std::vector<SL::CopyJob> jobs;   // (a long conversation's GBs: copied on several threads, the same bytes)
        for (int64_t c = lo; c < hi;) {
            const int64_t k = c >> hk.hsh, end = std::min<int64_t>(hi, (k + 1) << hk.hsh);
            uint8_t* src = hk.chunks[(size_t) k] + (size_t) (c - (k << hk.hsh)) * unit;
            uint8_t* b = buf + (size_t) (c - lo) * unit;
            if (to_buf) jobs.push_back({b, src, (size_t) (end - c) * unit});
            else jobs.push_back({src, b, (size_t) (end - c) * unit});
            c = end;
        }
        static const unsigned threads = [] {   // SAGUARO_Q36_COPY_THREADS (8; 1: one memcpy as before)
            const char* v = std::getenv("SAGUARO_Q36_COPY_THREADS");
            return (unsigned) (v && *v ? std::max(1, std::min(64, std::atoi(v))) : 8);
        }();
        SL::par_copy(jobs, threads);
    }
    /// The spill: engine d's VRAM ring of session s holds cells [max(0, hi - ring), hi) again (from the host copy), and
    /// its page tables forget every block (the slots are read again as a step selects).
    void ring_from_host(int s, int64_t hi, bool up = false) {
        KvStore& k = *sess[(size_t) s].store;
        if (!k.host.present()) return;
        cudaStream_t cs = up ? rst : st;
        const int64_t R = kvf.ring;
        for (int64_t c = std::max<int64_t>(0, hi - R); c < hi;) {
            const int64_t kk = c >> k.host.hsh;
            const int64_t end = std::min<int64_t>({hi, (kk + 1) << k.host.hsh, (c / R + 1) * R});   // (a chunk, no wrap)
            CK(cudaMemcpyAsync(k.cells.base + (size_t) (c % R) * kvf.cell,
                               k.host.chunks[(size_t) kk] + (size_t) (c - (kk << k.host.hsh)) * kvf.cell,
                               (size_t) (end - c) * kvf.cell, cudaMemcpyHostToDevice, cs));
            c = end;
        }
        kv_forget(s, up);
    }
    /// Session s's state <-> a host payload laid out over cells [blo, bhi) (session_log's order): the runs' units of
    /// cells [lo, hi) (`runs`) and the fixed blocks (`fixed`).  Into the device: the K / V backed to hi first (false: no
    /// VRAM or pinned RAM for it - nothing was copied).  `up` (into the device only): a restore's upload on a thread of
    /// its own - the restore streams (rst), its times added to *t_grow / *t_copy, the engine's xfer_*_ms untouched.
    bool xfer(int s, bool to_host, uint8_t* host, int64_t blo, int64_t bhi, int64_t lo, int64_t hi, bool fixed, bool runs,
              bool up = false, double* t_grow = nullptr, double* t_copy = nullptr) {
        if (!up) xfer_grow_ms = xfer_copy_ms = 0;
        double copy_ms = 0;
        const auto tg = std::chrono::steady_clock::now();
        if (!to_host && runs && hi > 0 && !grow_sess(s, hi + 1, up)) return false;
        const double grow_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg).count();
        if (!up) xfer_grow_ms = grow_ms;
        if (t_grow) *t_grow += grow_ms;
        std::vector<DevSeg> v;
        state_segs(s, v);
        if (to_host) sync_all();   // (the host copy is written by the kernels)
        uint64_t off = 0;
        for (const DevSeg& d : v) {
            const SL::Seg& g = d.d;
            const uint64_t here = SL::seg_bytes(g, blo, bhi);
            const bool take = g.kind == 0 ? fixed : runs;
            const uint64_t u0 = SL::seg_units(g, lo), u1 = SL::seg_units(g, hi), b0 = SL::seg_units(g, blo);
            if (take && (g.kind == 0 || u1 > u0)) {
                CK(cudaSetDevice(d.e->dev));
                const size_t width = (size_t) ((g.kind == 0 ? 1 : u1 - u0) * g.unit);
                const size_t hpitch = (size_t) ((g.kind == 0 ? 1 : SL::seg_units(g, bhi) - b0) * g.unit);
                uint8_t* h = host + off + (g.kind == 0 ? 0 : (u0 - b0) * g.unit);
                if (d.hk) {   // (rows == 1, per == 1: units are cells)
                    const auto tc = std::chrono::steady_clock::now();
                    host_cells(*d.hk, g.unit, h, (int64_t) u0, (int64_t) u1, to_host);
                    copy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
                    if (!to_host) d.e->ring_from_host(s, hi, up);
                } else {
                    uint8_t* dv = d.p + (g.kind == 0 ? 0 : u0 * g.unit);
                    const size_t dpitch = d.pitch ? d.pitch : width;
                    if (to_host)
                        CK(cudaMemcpy2DAsync(h, hpitch, dv, dpitch, width, g.rows, cudaMemcpyDeviceToHost, d.e->st));
                    else
                        CK(cudaMemcpy2DAsync(dv, dpitch, h, hpitch, width, g.rows, cudaMemcpyHostToDevice,
                                             up ? d.e->rst : d.e->st));
                }
            }
            off += here;
        }
        if (!up) xfer_copy_ms = copy_ms;
        if (t_copy) *t_copy += copy_ms;
        sync_all(up);
        return true;
    }
    /// The runs' cells [0, p) of session src into session dst (the fixed blocks are a restore point's business); false:
    /// no VRAM / pinned RAM to back dst's K/V to p (nothing copied).
    bool copy_runs(int src, int dst, int64_t p) {
        if (p > 0 && !grow_sess(dst, p + 1)) return false;
        std::vector<DevSeg> a, b;
        state_segs(src, a);
        state_segs(dst, b);
        sync_all();
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            const SL::Seg& g = a[i].d;
            const uint64_t u = SL::seg_units(g, p);
            if (g.kind == 0 || u == 0) continue;
            CK(cudaSetDevice(a[i].e->dev));
            if (a[i].hk) {   // (the spill: host copy to host copy, then dst's ring from it)
                for (int64_t c = 0; c < (int64_t) u;) {
                    const int64_t k = c >> a[i].hk->hsh, end = std::min<int64_t>((int64_t) u, (k + 1) << a[i].hk->hsh);
                    std::memcpy(b[i].hk->chunks[(size_t) k], a[i].hk->chunks[(size_t) k], (size_t) (end - c) * g.unit);
                    c = end;
                }
                b[i].e->ring_from_host(dst, p);
                continue;
            }
            const size_t width = (size_t) (u * g.unit);
            CK(cudaMemcpy2DAsync(b[i].p, b[i].pitch ? b[i].pitch : width, a[i].p, a[i].pitch ? a[i].pitch : width, width, g.rows,
                                 cudaMemcpyDeviceToDevice, a[i].e->st));
        }
        sync_all();
        return true;
    }
    void sync_all(bool up = false) {   // (up: the restore streams)
        for (Engine* P : parts) {
            CK(cudaSetDevice(P->dev));
            CK(cudaStreamSynchronize(up ? P->rst : P->st));
        }
        CK(cudaSetDevice(dev));
        CK(cudaStreamSynchronize(up ? rst : st));
    }
    /// Session s stands at cell p now (its state was loaded or cut there): the position on every GPU of the split.
    void set_pos(int s, int64_t p) {
        sess[(size_t) s].pos = p;
        if (s == cur) pos = p;
        for (Engine* P : parts) {
            P->sess[(size_t) s].pos = p;
            if (s == P->cur) P->pos = p;
        }
    }

    int hybrid_swaps_after_prompt = 2048;
    /// rows of a piece of the MTP block's prompt pass when its experts are not on MMQ (SAGUARO_Q36_MTP_PIECE, default the
    /// hybrid mode's row batch, else 128)
    int mtp_piece() const {
        static const int env = std::getenv("SAGUARO_Q36_MTP_PIECE") ? std::atoi(std::getenv("SAGUARO_Q36_MTP_PIECE")) : 0;
        return std::max(kGemmT + 1, env > 0 ? env : m->hybrid ? std::min(hybrid_t, tmax) : std::min(128, tmax));
    }
    bool read_goes_on = false;   // process() reads a part of a prompt (a restore point next): the slots move at its end
    /// the MTP seed rows of a prompt chunk: a buffer the block's own forward does not use (`moe_out`, [tmax][N])
    float* mtp_seed() { return moe_out; }

    /// Drafts for the next speculative step of a conversation decoding alone: the d (0 .. mtp_d) with the most expected
    /// tokens per millisecond - tokens 1 + p + .. + p^d (p: the recent per-draft acceptance), time the measured step time
    /// at d (an EMA; one not measured yet scaled from the nearest, +15 % a draft; every 32 steps a neighbour of the best is
    /// measured again).  A deeper step has to win by 2 %.  SAGUARO_Q36_MTP_SOLO_D=d fixes d (the old rule: d = --mtp).
    double sd_ms[kVerify] = {};
    long long sd_steps = 0, sd_seen[kVerify] = {};
    double sd_hit = 0, sd_try = 0;
    int spec_d() {
        static const int fixed = std::getenv("SAGUARO_Q36_MTP_SOLO_D") ? std::atoi(std::getenv("SAGUARO_Q36_MTP_SOLO_D")) : -1;
        const int dmax = std::min(mtp_d, kVerify - 1);
        if (fixed >= 0) return std::min(fixed, dmax);
        if (dmax <= 0) return dmax;
        ++sd_steps;
        const double p = sd_try > 0 ? std::min(0.98, sd_hit / sd_try) : 0.7;
        auto ms = [&](int d) {
            if (sd_ms[d] > 0) return sd_ms[d];
            int near = -1;
            for (int k = 0; k <= dmax; ++k)
                if (sd_ms[k] > 0 && (near < 0 || std::abs(k - d) < std::abs(near - d))) near = k;
            return near < 0 ? 1.0 + 0.15 * d : sd_ms[near] * (1.0 + 0.15 * d) / (1.0 + 0.15 * near);
        };
        int best = 0;
        double best_rate = 0;
        for (int d = 0; d <= dmax; ++d) {
            double e = 1.0, pj = 1.0;
            for (int j = 0; j < d; ++j) e += (pj *= p);
            const double r = e / ms(d);
            if (r > best_rate * 1.02) { best_rate = r; best = d; }
        }
        if (sd_steps % 32 == 0) {   // the neighbour measured longest ago
            const int lo = std::max(0, best - 1), hi = std::min(dmax, best + 1);
            const int pick = sd_seen[lo] <= sd_seen[hi] ? lo : hi;
            if (pick != best) best = pick;
        }
        return best;
    }
    void note_spec(int D, int a, double ms) {
        if (D < 0 || D >= kVerify) return;
        sd_ms[D] = sd_ms[D] > 0 ? 0.8 * sd_ms[D] + 0.2 * ms : ms;
        sd_seen[D] = sd_steps;
        if (D > 0) {
            sd_hit = 0.9 * sd_hit + a;
            sd_try = 0.9 * sd_try + a + (a < D ? 1 : 0);
        }
    }

    /// SAGUARO_Q36_SPEC_PROFILE=1: a speculative step's wall time by stage (the first MTP call to its draft, the chained
    /// drafts, the verify window to its picks, the commit with every GPU's stream waited for, the slots' rebalance), its
    /// drafts and kept rows, and each GPU's hybrid CPU-pool time - a line every 64 steps (and the steps over 2x the mean)
    struct SpecProf {
        bool on = std::getenv("SAGUARO_Q36_SPEC_PROFILE") != nullptr && std::atoi(std::getenv("SAGUARO_Q36_SPEC_PROFILE")) != 0;
        long long n = 0, drafts = 0, kept = 0;
        double t[5] = {}, total = 0;
        std::vector<double> cpu0;
        void add(Engine& E, int D, int a, Clock::time_point p0, Clock::time_point p1, Clock::time_point p2,
                 Clock::time_point p3, Clock::time_point p4, Clock::time_point p5) {
            const Clock::time_point pts[6] = {p0, p1, p2, p3, p4, p5};
            double st[5], all = 0;
            for (int i = 0; i < 5; ++i) all += (st[i] = std::chrono::duration<double, std::milli>(pts[i + 1] - pts[i]).count());
            if (n > 8 && all > 2.0 * total / (double) n)
                std::fprintf(stderr, "saguaro q36 SPEC: slow step %lld at cell %lld: %.1f ms (mean %.1f): mtp1 %.1f chain %.1f "
                             "verify %.1f commit %.1f after %.1f, D=%d kept %d\n", n, (long long) E.pos, all, total / (double) n,
                             st[0], st[1], st[2], st[3], st[4], D, a);
            ++n;
            drafts += D;
            kept += a;
            total += all;
            for (int i = 0; i < 5; ++i) t[i] += st[i];
            if (n % 64 != 0) return;
            const auto es = E.all_engines();
            if (cpu0.size() != es.size()) cpu0.assign(es.size(), 0.0);
            std::string hy;
            for (size_t i = 0; i < es.size(); ++i) {
                char b[64];
                std::snprintf(b, sizeof b, " GPU%d %.1f", es[i]->dev, (es[i]->hy_cpu_ms - cpu0[i]) / 64.0);
                hy += b;
                cpu0[i] = es[i]->hy_cpu_ms;
            }
            std::fprintf(stderr, "saguaro q36 SPEC: %lld steps, ms a step: total %.2f = mtp1 %.2f + chain %.2f + verify %.2f + "
                         "commit %.2f + after %.2f; %.2f drafts, %.2f kept a step (%.2f tokens a step, %.1f tok/s); CPU pool ms a "
                         "step (last 64):%s\n", n, total / n, t[0] / n, t[1] / n, t[2] / n, t[3] / n, t[4] / n,
                         (double) drafts / n, (double) kept / n, 1.0 + (double) kept / n, 1000.0 * (n + kept) / total, hy.c_str());
        }
    } sprof;
    /// One speculative step with D MTP drafts (greedy): `x` is the next token (decided, not processed); `fix` the
    /// tokens of the rows the block must redo first (the drafts the last window accepted, seeded by hmain rows
    /// 0 .. fix.size() - 1 of that window).  Drafts d1 .. dD, then the window [x, d1 .. dD] through the main model;
    /// returns the accepted count a and writes the picks of rows 0 .. a (row a's pick is the token after them).
    /// `cancel`: a stop asked for before the state moves keeps only x (the caller then emits no draft), so that a request
    /// stopped mid-answer leaves the state at the tokens it has shown: a conversation that continues from them (the server's
    /// hand-over of a stopped request to a batch slot) reuses it instead of reading them again.
    /// `choose` (a sampled request): row i's token from its logits (logits row i), in place of the greedy pick; a draft is
    /// kept while the chosen token equals it, so each emitted token is one draw from its own row, as without drafts.
    int spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks,
                  const std::atomic<bool>* cancel = nullptr, const std::function<int(int)>* choose = nullptr) {
        const int N = (int) m->g.n_embd;
        const auto sp0 = Clock::now();
        // (the slots move at every kRebalanceEvery-th position: a window never steps over one - a split: any GPU's)
        bool hyb = main_hybrid;   // (only the MTP block's slots moving does not change the text: no clamp then)
        for (const Engine* P : parts) hyb = hyb || P->main_hybrid;
        if (hyb) D = std::min<int>(D, (int) (kRebalanceEvery - pos % kRebalanceEvery) - 1);
        const int T0 = (int) fix.size() + 1;   // the redo rows and the row of x
        need(cur, pos + D + 1);   // (the drafts' MTP cells and the verify window)
        // (no stream sync here: this engine's pinned words were last read by the previous step's copies, which its picks'
        // read-back already waited for)
        // the drafts run where the MTP block is (a split: the last GPU, beside the head - its x / xmain4 / hlast are the
        // trunk's last residual rows); only the drafted tokens come back, through the host as they are read anyway
        Engine& M = mtp_eng();
        const bool far = &M != this;
        if (far) {
            mtp_sync_pos();
            CK(cudaSetDevice(M.dev));
            CK(cudaStreamSynchronize(M.st));   // (its pinned words are reused)
        }
        // rows of the first MTP call: (hmain row i, fix[i]) at positions pos - fix.size() + i, then (hlast, x) at pos
        for (int i = 0; i < (int) fix.size(); ++i) M.hpin[16 + i] = fix[(size_t) i];
        M.hpin[16 + fix.size()] = x_tok;
        M.hpin[1] = (int32_t) (pos - (int64_t) fix.size());
        CK(cudaMemcpyAsync(M.tok_m, M.hpin + 16, (size_t) T0 * 4, cudaMemcpyHostToDevice, M.st));
        CK(cudaMemcpyAsync(M.pos0_m, M.hpin + 1, 4, cudaMemcpyHostToDevice, M.st));
        // seeds: hmain rows 0 .. fix - 1 are the h of the positions before the fixed rows; hlast is that before x
        float* seeds = M.mtp_seed();
        tr(1, "spec step at cell %lld: the MTP block's first call (%d rows)", (long long) pos, T0);
        if (m->q4) {   // the window's kept residual rows (xmain4), then hlast: read in place
            M.forward_mtp(T0, pos - (int64_t) fix.size(), M.xmain4, D > 0, false, (int) fix.size(), M.hlast);
        } else {
            if (!fix.empty()) CK(cudaMemcpyAsync(seeds, M.hmain, fix.size() * (size_t) N * 4, cudaMemcpyDeviceToDevice, M.st));
            CK(cudaMemcpyAsync(seeds + fix.size() * (size_t) N, M.hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, M.st));
            M.forward_mtp(T0, pos - (int64_t) fix.size(), seeds, D > 0, false);
        }
        drafts.assign((size_t) D, 0);
        // the chained drafts without the host: each draft's pick is the next call's token (a device copy), the positions
        // staged at once (pinned words 40 ..), the picks gathered on the device (dpick) and read back once at the end
        if (!M.dpick) M.dpick = dalloc_t<int32_t>(kVerify);
        if (D > 0) CK(cudaMemcpyAsync(M.dpick, M.pick_m, 4, cudaMemcpyDeviceToDevice, M.st));
        for (int d = 1; d < D; ++d) M.hpin[40 + d] = (int32_t) (pos + d);
        const auto sp1 = Clock::now();
        int last_row = T0 - 1;   // the row of the previous MTP call whose output seeds the next draft
        for (int d = 1; d < D; ++d) {   // chained: (the block's own output, the last draft) at the next position
            CK(cudaMemcpyAsync(M.tok_m, M.pick_m, 4, cudaMemcpyDeviceToDevice, M.st));
            CK(cudaMemcpyAsync(M.pos0_m, M.hpin + 40 + d, 4, cudaMemcpyHostToDevice, M.st));
            // (q4: the block's last residual row is in hmtp4 already, read in place)
            const float* sd = m->q4 ? M.hmtp4 : seeds;
            if (!m->q4) CK(cudaMemcpyAsync(seeds, M.hmtp + (size_t) last_row * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, M.st));
            last_row = 0;
            // (a graph: one card's work - on a split the last GPU's, which runs no other graph: draft_graph)
            const bool gdraft = M.mtp_graph && (M.use_graph || M.draft_graph);
            tr(1, "spec step: draft %d (the MTP block, chained%s)", d + 1, gdraft ? ", graph" : "");
            if (gdraft) M.graph_run(M.gs().gm1, [&] { M.forward_mtp(1, pos + d, sd, true, true); }, true);
            else M.forward_mtp(1, pos + d, sd, true, false);
            CK(cudaMemcpyAsync(M.dpick + d, M.pick_m, 4, cudaMemcpyDeviceToDevice, M.st));
        }
        if (D > 0) {
            CK(cudaMemcpyAsync(M.hpin + 48, M.dpick, (size_t) D * 4, cudaMemcpyDeviceToHost, M.st));
            CK(cudaStreamSynchronize(M.st));
            for (int d = 0; d < D; ++d) drafts[(size_t) d] = M.hpin[48 + d];
        }
        if (far) CK(cudaSetDevice(dev));
        const auto sp2 = Clock::now();
        // the verify window
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        hpin[1] = (int32_t) pos;
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        // q4 PLE: the window's rows staged; its conv history and n-gram window are put back after the commit
        std::vector<int32_t> ple_prev_save;
        if (m->ple.layer >= 0) {
            ple_prev_save = sess[(size_t) cur].ple_prev;
            CK(cudaMemcpyAsync(ple_hist_save, ple_hist, (size_t) m->ple.hist * m->g.hc_dim() * 4, cudaMemcpyDeviceToDevice, st));
            ple_stage(hpin + 16, T);   // (its pinned rows were last read by the previous window's copy, long done)
        }
        rows_deferred = true;
        tr(1, "spec step: the verify window (%d rows%s)", T, use_graph ? ", graph" : "");
        graph_run(gs().gv[T], [&] { forward(T, pos, T, use_graph, true); });
        rows_deferred = false;
        CK(cudaMemcpyAsync(hpin + 2, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        int a = 0;
        if (choose) {
            const bool cut = cancel != nullptr && cancel->load();
            for (;; ++a) {
                picks[a] = (*choose)(a);
                if (cut || a >= D || picks[a] != drafts[(size_t) a]) break;
            }
        } else {
            while (a < D && hpin[2 + a] == drafts[(size_t) a]) ++a;
            if (cancel != nullptr && cancel->load()) a = 0;
            for (int i = 0; i <= a; ++i) picks[i] = hpin[2 + i];
        }
        const auto sp3 = Clock::now();
        tr(1, "spec step: commit (%d rows kept), PLE history", a + 1);
        commit(a + 1);
        if (m->ple.layer >= 0) {   // the history of the kept rows only
            const int H = (int) m->g.hc_dim();
            CK(cudaMemcpyAsync(ple_hist, ple_hist_save, (size_t) m->ple.hist * H * 4, cudaMemcpyDeviceToDevice, st));
            k_ple_hist_keep<<<grid1(H), kThreads, 0, st>>>(ple_hist, pnorm, a + 1, H, m->ple.hist);
            std::vector<int32_t>& pv = sess[(size_t) cur].ple_prev;
            pv = ple_prev_save;
            for (int i = 0; i <= a; ++i) pv.push_back(i == 0 ? x_tok : drafts[(size_t) i - 1]);
            if ((int) pv.size() > m->ple.ngram - 1) pv.erase(pv.begin(), pv.end() - (m->ple.ngram - 1));
        }
        if (m->q4) keep_seed(cur, a);   // (the MTP engine's hlast: the residual of the last kept row)
        else CK(cudaMemcpyAsync(hlast, hmain + (size_t) a * SW, (size_t) SW * 4, cudaMemcpyDeviceToDevice, st));
        if (sprof.on) {   // (the commit's kernels timed: every GPU's stream waited for)
            sync_all();
            if (far) mtp_wait();
        }
        const auto sp4 = Clock::now();
        pos += a + 1;
        after_rows(a + 1);
        if (sprof.on) sprof.add(*this, D, a, sp0, sp1, sp2, sp3, sp4, Clock::now());
        note_spec(D, a, ms_since(sp0));
        tr(1, "");
        return a;
    }

    /// The first prompt after load ran at about half speed (pp4096 rep 0: ~1770 tok/s against ~3290): the GPU's code
    /// objects, the BLAS handles' kernels and the decode graph are made on first use.  A throw-away prompt of one
    /// chunk, a decode step and (with drafts) a speculative step at load do that before the first request; then the
    /// state, the cache position and the hybrid counters are as after load.
    bool warming = false;
    void warmup() {
        const auto t0 = Clock::now();
        warming = true;
        const int32_t filler = 198;   // a newline: any token works
        std::vector<int32_t> toks((size_t) tmax, filler);
        tr(1, "warmup: a prompt chunk of %d", tmax);
        process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
        if (tmax > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        tr(1, "warmup: a decode step");
        process(&filler, 1, [](int64_t) {});
        tr(1, "");
        if (mtp_d > 0) {
            std::vector<int32_t> fix, drafts;
            int32_t picks[16];
            spec_step(filler, fix, mtp_d, drafts, picks);
        }
        CK(cudaStreamSynchronize(st));
        warming = false;
        for (Engine* e : all_engines()) {
            for (Hy& H : e->hy) std::fill(H.score.begin(), H.score.end(), 0.0);
            e->hy_cpu = e->hy_gpu = e->hy_swaps = 0;
            e->hy_cpu_ms = 0;
            e->warming = false;
        }
        reset();
        std::fprintf(stderr, "saguaro q36: warmed up in %.1f s (one prompt chunk, a decode step%s)\n",
                     ms_since(t0) / 1000.0, mtp_d > 0 ? ", a speculative step" : "");
    }

    int greedy() {
        CK(cudaMemcpyAsync(hpin + 2, pick, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return hpin[2];
    }
    void host_logits(std::vector<float>& out) { host_logits_row(0, out); }
    /// The next token's logits and greedy pick put back (a cut answer's, kept with its conversation): what the head wrote
    /// after the conversation's last token, so a prompt that is exactly the held tokens goes on with nothing to read.
    void put_logits(const std::vector<float>& lg, int32_t pk) {
        Engine& t = tail();
        if (&t != this) CK(cudaSetDevice(t.dev));
        CK(cudaMemcpyAsync(t.logits, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice, t.st));
        CK(cudaStreamSynchronize(t.st));
        if (&t != this) CK(cudaSetDevice(dev));
        CK(cudaStreamSynchronize(st));
        hpin[2] = pk;
        CK(cudaMemcpyAsync(pick, hpin + 2, 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
    }
};

// ------------------------------------------------------------------------------------------------ expert placement
/// Every expert blob of the layers into their host buffers (each ne blobs `stride` apart, then kMmqTail zero bytes), on
/// all cores.
void fill_host_experts(std::vector<std::pair<Layer*, uint8_t*>>& fill, int64_t ne) {
    std::atomic<int64_t> next{0};
    const int64_t total = (int64_t) fill.size() * ne;
    auto work = [&] {
        for (int64_t i; (i = next.fetch_add(1)) < total;) {
            auto& [L, base] = fill[(size_t) (i / ne)];
            const int64_t e = i % ne;
            uint8_t* dst = base + (size_t) e * L->stride;
            std::memset(dst, 0, L->stride);   // (as the old whole-layer memset: any gap inside a blob stays zero)
            expert_blob(*L, e, dst);
            if (e == ne - 1) std::memset(base + (size_t) ne * L->stride, 0, kMmqTail);
        }
    };
    const unsigned nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through two staging buffers.
bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots, std::string& err) {
    const auto t0 = Clock::now();
    const auto& g = m.g;
    if (g.is_dense()) return true;   // Qwen4 dense: no routed experts
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kMmqTail;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    fr = fr > E.kv_hold ? fr - E.kv_hold : 0;   // (the K/V caches grow into what is kept back)
    const size_t reserve = (size_t) 768 << 20;
    const size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30))
                                        : (fr > reserve ? fr - reserve : 0);
    // every expert fits once the packed Q8_0 decode copies are given back (a file a few GiB larger than the card's
    // room, UD-Q6_K_XL on 32 GB): drop them - the decode reads the GGUF layout then, bitwise the same outputs, a little
    // slower - rather than run the hybrid mode with its CPU share and streamed prompt layers.  SAGUARO_Q36_KEEP_PACKED=1
    // keeps them (and the hybrid mode).
    size_t packed_bytes = 0;
    for (const auto& pk : m.packed) packed_bytes += std::get<2>(pk);
    size_t main_need = 0;   // the main layers' experts (the MTP block's can go to the CPU, see below)
    for (Layer& L : m.layers) main_need += L.stride * (size_t) ne + kMmqTail;
    const size_t slack = ((size_t) 512 << 20) + (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // reserve + scores
    const bool mtp_cpu_ok = m.has_mtp && std::getenv("SAGUARO_Q36_NO_MTP_CPU") == nullptr;
    if (slots <= 0 && vram_gib < 0 && total > budget && packed_bytes > 0 &&
        (total <= budget + packed_bytes || (mtp_cpu_ok && main_need <= budget + packed_bytes + slack)) &&
        std::getenv("SAGUARO_Q36_KEEP_PACKED") == nullptr) {
        CK(cudaDeviceSynchronize());
        for (const auto& pk : m.packed) {
            K::native_q8_0_packed_unregister(std::get<0>(pk));
            CK(cudaFree(std::get<1>(pk)));
        }
        m.packed.clear();
        m.packed_dev.clear();
        E.reset_graphs();
        CK(cudaMemGetInfo(&fr, &tot));
        fr = fr > E.kv_hold ? fr - E.kv_hold : 0;
        std::fprintf(stderr, "saguaro q36: the packed Q8_0 decode copies (%.2f GiB) given back so that every routed "
                     "expert fits in VRAM (SAGUARO_Q36_KEEP_PACKED=1 keeps them and runs the hybrid mode)\n",
                     (double) packed_bytes / (1 << 30));
    }
    size_t budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the attention scores buffer at 64 MB instead of 256 MB (more, smaller
    // slices in a long prompt) and the reserve at 256 MiB instead of 768 (said in the log; --expert-vram sets the
    // budget instead).  SAGUARO_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    size_t total_main = 0;
    for (Layer& L : m.layers) total_main += L.stride * (size_t) ne + kMmqTail;
    bool mtp_only = false;
    if (slots <= 0 && vram_gib < 0 && m.has_mtp && total > budget2 && std::getenv("SAGUARO_Q36_NO_MTP_CPU") == nullptr) {
        const size_t att_save = (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // att_s (4 B) + att_p16 (2 B)
        const size_t small_reserve = (size_t) 256 << 20;
        const size_t room = fr + att_save > small_reserve ? fr + att_save - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (total_main + ((size_t) 64 << 20) <= room) {
            E.shrink_att((size_t) 16 << 20);
            CK(cudaMemGetInfo(&fr, &tot));
            fr = fr > E.kv_hold ? fr - E.kv_hold : 0;
            budget2 = fr > small_reserve ? fr - small_reserve : 0;
            mtp_only = total_main + ((size_t) 64 << 20) <= budget2;
            std::fprintf(stderr, "saguaro q36: the experts nearly fit: the attention scores buffer at 64 MB and the VRAM "
                         "reserve at 256 MiB (instead of 768) so that every main layer's experts fit; a driver or "
                         "another program needing more VRAM later can make it fail - --expert-vram GiB sets the experts' "
                         "budget instead\n");
        }
    }
    if (slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        std::vector<uint8_t> blob;
        for (Layer* L : all) {
            CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + mmq_tail_alloc()));
            CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + mmq_tail_alloc()));
            blob.assign(L->L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(*L, e, blob.data());
                CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
            }
            L->n_slots = (int) ne;
        }
        std::fprintf(stderr, "saguaro q36: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        return true;
    }
#if !defined(SAGUARO_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    err = "the routed experts (" + std::to_string(total >> 20) + " MiB) do not fit in VRAM, and this build has no CPU "
          "expert pool (SAGUARO_NATIVE_EXPERTS=OFF)";
    return false;
#else
    namespace C = strata::kernels::cpu;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.use_mmq ? E.tmax : E.tmax));
    if (!E.use_mmq) E.hybrid_t = E.tmax;   // no streamed prompt path: every batch on slots + the pool
    const size_t staging = E.use_mmq && E.main_hybrid ? 2 * (max_layer + kMmqTail) : 0;
    size_t slot_bytes = budget2 > staging ? budget2 - staging : 0;
    if (slot_bytes + staging + ((size_t) 256 << 20) > fr) slot_bytes = fr > staging + ((size_t) 512 << 20) ? fr - staging - ((size_t) 512 << 20) : 0;
    // --expert-slots: that many per layer (tests: the same split with and without the MTP block)
    int S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / per_slot);
    if (mtp_only) {   // the main layers all, the MTP block what is left
        const size_t left = budget2 > total_main ? budget2 - total_main : 0;
        S = (int) std::min<size_t>((size_t) ne, left / m.mtp.stride);
    }
    {   // what the hybrid mode allocates next (the staging pair, the CPU part's outputs, the slots) against the VRAM the
        // sessions and the context left: said with the numbers instead of a cudaMalloc failure (8 slots on a 12 GB card)
        const size_t Tn = (size_t) E.tmax, Nn = (size_t) g.n_embd, Kn = (size_t) m.top_k;
        size_t need = staging + Tn * Kn * Nn * 4 + Tn * Kn * 4;
        for (Layer* L : all) {
            if (mtp_only && L != &m.mtp) need += L->stride * (size_t) ne + kMmqTail;
            else need += (S > 0 ? (size_t) S * L->stride + kMmqTail : 0);
        }
        if (need > fr) {
            err = "not enough VRAM left for the hybrid experts' buffers and slots (" + std::to_string((need >> 20)) +
                  " MiB needed, " + std::to_string(fr >> 20) + " MiB free after the weights, the context and the sessions): use "
                  "fewer slots (\"parallel\" / --batch), a shorter --max-context" +
                  (slots > 0 ? ", or fewer --expert-slots" : "");
            return false;
        }
    }
    // host memory: every expert, pinned where the driver allows it (the prompt's stream and the slot copies)
    size_t host = 0;
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) host += L->stride * (size_t) ne + kMmqTail;
    uint8_t* arena = nullptr;
    bool pinned = cudaHostAlloc((void**) &arena, host, cudaHostAllocDefault) == cudaSuccess;
    if (!pinned) {
        (void) cudaGetLastError();
        arena = (uint8_t*) std::malloc(host);
        if (!arena) {
            err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
            return false;
        }
    }
    size_t off = 0;
    E.hy.resize(all.size());
    {
        // every host blob filled first, on all cores: one thread copying ~35 GiB out of a cold mapped file was most of
        // a 325 s load (the file's pages come in as the copies touch them, so the reads run in parallel too)
        std::vector<std::pair<Layer*, uint8_t*>> fill;
        size_t o2 = 0;
        for (Layer* L : all) {
            if (mtp_only && L != &m.mtp) continue;
            fill.emplace_back(L, arena + o2);
            o2 += L->stride * (size_t) ne + kMmqTail;
        }
        fill_host_experts(fill, ne);
    }
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (mtp_only && &L != &m.mtp) {   // a main layer: every expert in VRAM, as in the all-in-VRAM placement
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) ne + mmq_tail_alloc()));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) ne + mmq_tail_alloc()));
            std::vector<uint8_t> blob(L.L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(L, e, blob.data());
                CK(cudaMemcpy(L.blobs + (size_t) e * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            }
            L.n_slots = (int) ne;
            continue;
        }
        L.hblobs = arena + off;   // (filled above)
        off += L.stride * (size_t) ne + kMmqTail;
        L.n_slots = S;
        if (S > 0) {
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) S + mmq_tail_alloc()));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + mmq_tail_alloc()));
            CK(cudaMemcpy(L.blobs, L.hblobs, L.stride * (size_t) S, cudaMemcpyHostToDevice));
        }
        Engine::Hy& H = E.hy[li];
        H.slot_of.assign((size_t) ne, -1);
        H.exp_in_slot.assign((size_t) S, 0);
        for (int s = 0; s < S; ++s) {
            H.slot_of[(size_t) s] = s;
            H.exp_in_slot[(size_t) s] = s;
        }
        H.score.assign((size_t) ne, 0.0);
        CK(cudaMalloc(&H.slot_of_d, (size_t) ne * 4));
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
    CK(cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.cpu_out, T * Kp * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
    CK(cudaMalloc(&E.ecpu, T * Kp * N * 4));
    CK(cudaMalloc(&E.d_miss, T * Kp * 4));
    E.acts = (uint8_t*) std::malloc(T * C::kNativeActBytes + 64);
    CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
    if (staging) {
        CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) {
            CK(cudaMalloc(&E.stage[b], max_layer + mmq_tail_alloc()));
            CK(cudaMemset(E.stage[b], 0, max_layer + mmq_tail_alloc()));
            CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
            CK(cudaEventRecord(E.ev_used[b], E.st));
        }
    }
    E.pool = std::make_shared<C::ExpertPool>(threads);
    CK(cudaDeviceSynchronize());
    if (mtp_only)
        std::fprintf(stderr, "saguaro q36: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only)\n", (double) total_main / (1 << 30), S,
                     (long long) ne);
    else
    std::fprintf(stderr, "saguaro q36: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), all %.2f GiB in %s host "
                 "memory, the rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB "
                 "staging); %.1f s\n", S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
                 pinned ? "pinned" : "pageable", E.hybrid_t, E.pool->workers() + (E.pool->host_works() ? 1 : 0),
                 (double) staging / (1 << 30), ms_since(t0) / 1000.0);
    return true;
#endif
}

/// A MoE over several GPUs (--split-gpus): each engine's layers keep as many experts in VRAM as its card's free room
/// holds - all of them when they fit; a card that cannot hold all keeps the same number of slots per layer (the slots
/// follow the routing counts, rebalance: its layers' hottest experts) and its layers' experts in pinned host memory for
/// one CPU pool the cards share (their layers run one after another).
bool place_experts_split(Model& m, const std::vector<Engine*>& eng, double vram_gib, int threads, int hybrid_t, int slots,
                         std::string& err) {
    const auto t0 = Clock::now();
    const auto& g = m.g;
    if (g.is_dense()) return true;
    const int64_t ne = g.n_expert;
    const size_t reserve = (size_t) m.split_reserve_mib << 20, GiB = (size_t) 1 << 30;
    struct Card {
        std::vector<Layer*> ls;
        size_t total = 0, per_slot = 0, max_layer = 0, fr = 0, staging = 0;
        bool hy = false;
        bool mtp_only = false;   // the last card: its layers' experts all in VRAM, only the MTP block's on slots + the CPU pool
        int S = 0;
    };
    std::vector<Card> cards(eng.size());
    size_t host = 0;
    bool any_hy = false;
    for (size_t i = 0; i < eng.size(); ++i) {
        Engine& E = *eng[i];
        Card& c = cards[i];
        for (size_t l = 0; l < m.layers.size(); ++l)
            if (E.in_range(l)) c.ls.push_back(&m.layers[l]);
        if (E.mtp_here()) c.ls.push_back(&m.mtp);   // (--mtp: the block's experts on the last GPU, with its layers')
        for (Layer* L : c.ls) {
            c.total += L->stride * (size_t) ne + kMmqTail;
            c.per_slot += L->stride;
            c.max_layer = std::max(c.max_layer, L->stride * (size_t) ne);
        }
        CK(cudaSetDevice(E.dev));
        vram().take("(before the placement)");
        size_t tot = 0;
        CK(cudaMemGetInfo(&c.fr, &tot));
        c.fr = c.fr > E.kv_hold ? c.fr - E.kv_hold : 0;   // (the K/V caches grow into what is kept back)
        // --expert-vram: GiB on each card
        size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) GiB) : (c.fr > reserve ? c.fr - reserve : 0);
        c.hy = slots > 0 || c.total > budget || c.total + ((size_t) 256 << 20) > c.fr;
        // every expert of this card fits once its packed Q8_0 decode copies are given back (as on one card: the decode
        // reads the GGUF layout then, bitwise the same outputs, a little slower) - rather than run its layers hybrid
        size_t pk_here = 0;
        for (size_t k = 0; k < m.packed.size(); ++k)
            if (k < m.packed_dev.size() && m.packed_dev[k] == E.dev) pk_here += std::get<2>(m.packed[k]);
        if (c.hy && slots <= 0 && vram_gib < 0 && pk_here > 0 && c.total + reserve <= c.fr + pk_here &&
            std::getenv("SAGUARO_Q36_KEEP_PACKED") == nullptr) {
            CK(cudaDeviceSynchronize());
            for (size_t k = m.packed.size(); k-- > 0;) {
                if (m.packed_dev[k] != E.dev) continue;
                K::native_q8_0_packed_unregister(std::get<0>(m.packed[k]));
                CK(cudaFree(std::get<1>(m.packed[k])));
                m.packed.erase(m.packed.begin() + (std::ptrdiff_t) k);
                m.packed_dev.erase(m.packed_dev.begin() + (std::ptrdiff_t) k);
            }
            E.reset_graphs();
            vram().take("placement: packed Q8_0 copies given back");
            CK(cudaMemGetInfo(&c.fr, &tot));
            c.fr = c.fr > E.kv_hold ? c.fr - E.kv_hold : 0;
            budget = c.fr > reserve ? c.fr - reserve : 0;
            c.hy = c.total > budget || c.total + ((size_t) 256 << 20) > c.fr;
            std::fprintf(stderr, "saguaro q36: GPU %d: its packed Q8_0 decode copies (%.2f GiB) given back so that its layers' "
                         "experts fit%s (SAGUARO_Q36_KEEP_PACKED=1 keeps them)\n", E.dev, (double) pk_here / GiB,
                         c.hy ? " - still short: hybrid" : "");
        }
        if (!c.hy) continue;
        any_hy = true;
        // the last card's own layers fit, the MTP block's experts not also (as on one card, place_experts' mtp_only): the
        // layers all in VRAM - their text and speed as without drafting - and the block's experts on slots + the CPU pool
        // (its drafts only).  SAGUARO_Q36_NO_MTP_CPU=1: the plain hybrid mode over the card's layers and the block
        if (E.mtp_here() && slots <= 0 && vram_gib < 0 && std::getenv("SAGUARO_Q36_NO_MTP_CPU") == nullptr) {
            const size_t mb = m.mtp.stride * (size_t) ne + kMmqTail;
            const size_t bufs = (size_t) E.tmax * (size_t) m.top_k * ((size_t) g.n_embd * 4 + 4);
            if (c.total - mb + bufs + ((size_t) 64 << 20) <= budget) {
                c.mtp_only = true;
                c.per_slot = m.mtp.stride;
                c.staging = 0;   // (the block's prompt pass runs its rows through the slots + the pool: no streaming)
                c.S = (int) std::min<size_t>((size_t) ne, (budget - (c.total - mb) - bufs) / std::max<size_t>(1, c.per_slot));
                host += mb;
                continue;
            }
        }
        c.staging = E.use_mmq ? 2 * (c.max_layer + kMmqTail) : 0;
        const size_t bufs = (size_t) E.tmax * (size_t) m.top_k * ((size_t) g.n_embd * 4 + 4);   // the CPU part's outputs
        size_t slot_bytes = budget > c.staging + bufs ? budget - c.staging - bufs : 0;
        if (slot_bytes + c.staging + bufs + ((size_t) 256 << 20) > c.fr)
            slot_bytes = c.fr > c.staging + bufs + ((size_t) 512 << 20) ? c.fr - c.staging - bufs - ((size_t) 512 << 20) : 0;
        if (slot_bytes > (size_t) kMmqTail * c.ls.size()) slot_bytes -= (size_t) kMmqTail * c.ls.size();
        c.S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / c.per_slot);
        host += c.total;
    }
#if !defined(SAGUARO_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    if (any_hy) {
        err = "the routed experts do not fit in the cards' VRAM, and this build has no CPU expert pool "
              "(SAGUARO_NATIVE_EXPERTS=OFF)";
        return false;
    }
#else
    namespace C = strata::kernels::cpu;
    uint8_t* arena = nullptr;
    bool pinned = false;
    if (any_hy) {   // every expert of the hybrid cards' layers, pinned for all the cards (portable) where the driver allows
        pinned = cudaHostAlloc((void**) &arena, host, cudaHostAllocPortable) == cudaSuccess;
        if (!pinned) {
            (void) cudaGetLastError();
            arena = (uint8_t*) std::malloc(host);
            if (!arena) {
                err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
                return false;
            }
        }
        std::vector<std::pair<Layer*, uint8_t*>> fill;
        size_t off = 0;
        for (Card& c : cards)
            if (c.hy)
                for (Layer* L : c.ls) {
                    if (c.mtp_only && L != &m.mtp) continue;   // (in VRAM whole)
                    fill.emplace_back(L, arena + off);
                    L->hblobs = arena + off;
                    off += L->stride * (size_t) ne + kMmqTail;
                }
        fill_host_experts(fill, ne);
    }
    std::shared_ptr<C::ExpertPool> pool;
    if (any_hy) pool = std::make_shared<C::ExpertPool>(threads);
#endif
    for (size_t i = 0; i < eng.size(); ++i) {
        Engine& E = *eng[i];
        Card& c = cards[i];
        CK(cudaSetDevice(E.dev));
        E.hy.resize(m.layers.size() + (m.has_mtp ? 1 : 0));   // (state indices: the layers, then the MTP block)
        if (!c.hy) {
            std::vector<uint8_t> blob;
            for (Layer* L : c.ls) {
                CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + mmq_tail_alloc()));
                CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + mmq_tail_alloc()));
                blob.assign(L->L.bytes, 0);
                for (int64_t e = 0; e < ne; ++e) {
                    expert_blob(*L, e, blob.data());
                    CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
                }
                L->n_slots = (int) ne;
            }
            vram().take("experts: every routed expert of the card's layers");
            std::fprintf(stderr, "saguaro q36: GPU %d: every routed expert of its %zu layers in VRAM (%.2f GiB)\n", E.dev,
                         c.ls.size(), (double) c.total / GiB);
            continue;
        }
#if defined(SAGUARO_Q36_CPU_POOL)
        if (c.mtp_only) {   // the card's own layers: every expert in VRAM, before the hybrid buffers and the block's slots
            std::vector<uint8_t> blob;
            for (Layer* L : c.ls) {
                if (L == &m.mtp) continue;
                CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + mmq_tail_alloc()));
                CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + mmq_tail_alloc()));
                blob.assign(L->L.bytes, 0);
                for (int64_t e = 0; e < ne; ++e) {
                    expert_blob(*L, e, blob.data());
                    CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
                }
                L->n_slots = (int) ne;
            }
            vram().take("experts: every routed expert of the card's layers");
        } else {
            E.main_hybrid = true;
            E.use_graph = false;
        }
        E.mtp_graph = false;
        E.hybrid_t = E.use_mmq ? std::max(1, std::min(hybrid_t, E.tmax)) : E.tmax;
        const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
        CK(cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void**) &E.cpu_out, T * Kp * N * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc((void**) &E.h_cnt, E.hy.size() * (size_t) ne * 4, cudaHostAllocDefault));
        CK(cudaMalloc(&E.ecpu, T * Kp * N * 4));
        CK(cudaMalloc(&E.d_miss, T * Kp * 4));
        E.acts = (uint8_t*) std::malloc(T * C::kNativeActBytes + 64);
        CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
        if (c.staging) {
            CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
            for (int b = 0; b < 2; ++b) {
                CK(cudaMalloc(&E.stage[b], c.max_layer + mmq_tail_alloc()));
                CK(cudaMemset(E.stage[b], 0, c.max_layer + mmq_tail_alloc()));
                CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
                CK(cudaEventRecord(E.ev_used[b], E.st));
            }
        }
        vram().take("placement: hybrid CPU-pool buffers + streaming staging");
        {   // the slots from the room left once the buffers above are allocated (an estimate made before them ran short)
            size_t f = 0, t = 0;
            CK(cudaMemGetInfo(&f, &t));
            const size_t keep = ((size_t) 256 << 20) + (size_t) kMmqTail * (c.mtp_only ? 1 : c.ls.size()) + E.kv_hold;
            const int fit = f > keep ? (int) std::min<size_t>((size_t) ne, (f - keep) / c.per_slot) : 0;
            if (slots <= 0 && fit < c.S) {
                std::fprintf(stderr, "saguaro q36: GPU %d: %d expert slots a layer instead of %d (the free VRAM after the "
                             "hybrid buffers)\n", E.dev, fit, c.S);
                c.S = fit;
            }
        }
        const int S = c.S;
        for (Layer* Lp : c.ls) {
            if (c.mtp_only && Lp != &m.mtp) continue;   // (placed whole above)
            Layer& L = *Lp;
            const size_t li = Lp == &m.mtp ? m.layers.size() : (size_t) (Lp - m.layers.data());
            L.n_slots = S;
            if (S > 0) {
                CK(cudaMalloc(&L.blobs, L.stride * (size_t) S + mmq_tail_alloc()));
                CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + mmq_tail_alloc()));
                CK(cudaMemcpy(L.blobs, L.hblobs, L.stride * (size_t) S, cudaMemcpyHostToDevice));
            }
            Engine::Hy& H = E.hy[li];
            H.slot_of.assign((size_t) ne, -1);
            H.exp_in_slot.assign((size_t) S, 0);
            for (int s = 0; s < S; ++s) {
                H.slot_of[(size_t) s] = s;
                H.exp_in_slot[(size_t) s] = s;
            }
            H.score.assign((size_t) ne, 0.0);
            CK(cudaMalloc(&H.slot_of_d, (size_t) ne * 4));
            CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
            if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
            if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
                err = "the CPU and GPU expert layouts differ";
                return false;
            }
        }
        E.pool = pool;
        CK(cudaDeviceSynchronize());
        vram().take("experts: hybrid slots");
        if (c.mtp_only)
            std::fprintf(stderr, "saguaro q36: GPU %d: every routed expert of its %zu layers in VRAM (%.2f GiB); the MTP block's "
                         "experts hybrid: %d of %lld in VRAM, the rest of its rows on the CPU pool (drafts only; "
                         "SAGUARO_Q36_NO_MTP_CPU=1: the plain hybrid mode)\n", E.dev, c.ls.size() - 1,
                         (double) (c.total - m.mtp.stride * (size_t) ne - kMmqTail) / GiB, S, (long long) ne);
        else
        std::fprintf(stderr, "saguaro q36: GPU %d: hybrid experts: %d of %lld per layer of its %zu layers in VRAM (%.2f GiB), "
                     "all %.2f GiB in %s host memory, the rest of a batch of <= %d rows on the CPU pool, bigger prompt "
                     "chunks streamed (%.2f GiB staging)\n", E.dev, S, (long long) ne, c.ls.size(),
                     (double) S * c.per_slot / GiB, (double) c.total / GiB, pinned ? "pinned" : "pageable", E.hybrid_t,
                     (double) c.staging / GiB);
#endif
    }
    m.hybrid = any_hy;
    CK(cudaSetDevice(eng[0]->dev));
    size_t vram = 0, all = 0;
    for (const Card& c : cards) {
        all += c.total;
        vram += !c.hy ? c.total : c.mtp_only ? c.total - m.mtp.stride * (size_t) ne + (size_t) c.S * c.per_slot
                                             : (size_t) c.S * c.per_slot;
    }
    std::fprintf(stderr, "saguaro q36: split experts: %.2f of %.2f GiB in VRAM (%.0f%%)%s; %.1f s\n", (double) vram / GiB,
                 (double) all / GiB, all ? 100.0 * (double) vram / (double) all : 100.0,
                 any_hy ? ", the rest computed on the CPU pool" : "", ms_since(t0) / 1000.0);
    return true;
}

// ------------------------------------------------------------------------------------------------ sampling
using strata::qwen35::Sampling;

int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    strata::qwen35::apply_penalties(lg, s, hist);
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

std::vector<int> g_extra_eos;   // q4: the file's own end tokens (tokenizer.ggml.eos / eot), when not the two below
bool is_eos(int t) {
    if (t == 248044 || t == 248046) return true;
    for (int e : g_extra_eos)
        if (t == e) return true;
    return false;
}

// ------------------------------------------------------------------------------------------------ pictures
constexpr int32_t kImagePad = 248056;   // <|image_pad|>

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/// A request's pictures: the encoder's rows in prompt order, each picture's cell run, and the positions.
struct ImgReq {
    std::vector<float> rows;
    std::vector<ImgKey> imgs;
    std::vector<int32_t> cell_row;   // per prompt cell: its row in `rows`, or -1 (text)
    std::vector<int32_t> mrope;      // [cell][3] t, h, w of every prompt cell (llama.cpp's mtmd positions)
    int32_t delta = 0;               // the text after the prompt: rotary position = cell + delta
};

/// Reads a strata-vision file (one or more records: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats, in prompt
/// order) and lays the pictures over the prompt's <|image_pad|> runs.  Positions as mtmd's: text counts up by one; a
/// picture's cells take (t, h, w) = (p, p + row, p + column) and the text after it continues at p + max(nx, ny).  "" or
/// the error.  `keys`: the server's key for each picture (img_keys=), else the embeddings' hash.
std::string build_images(const std::string& path, const std::vector<int32_t>& ids, int64_t n_embd,
                         const std::vector<uint64_t>& keys, ImgReq& r) {
    struct Img { int64_t n, nx, ny; size_t off; };
    std::vector<Img> imgs;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string ve;
    while (ve.empty()) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 || (int64_t) hdr[2] * hdr[3] != hdr[1] ||
            hdr[4] != (int32_t) n_embd) {
            ve = "bad embeddings file (expected strata-vision records of width " + std::to_string((long long) n_embd) + ")";
            break;
        }
        const size_t off = r.rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
        r.rows.resize(off + cnt);
        if (std::fread(r.rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
        imgs.push_back({hdr[1], hdr[2], hdr[3], off});
    }
    std::fclose(f);
    if (!ve.empty()) return ve;
    std::vector<strata::qwen35::q4ref::PicGrid> grids;
    for (const Img& im : imgs) grids.push_back({im.n, im.nx, im.ny});
    strata::qwen35::q4ref::PicLayout lay;
    ve = strata::qwen35::q4ref::picture_layout(ids, kImagePad, grids, lay);
    if (!ve.empty()) return ve;
    for (size_t k = 0; k < imgs.size(); ++k) {
        const Img& im = imgs[k];
        // what the conversation cache compares: a picture is its grid and its key (or its embeddings)
        const int64_t grid[3] = {im.n, im.nx, im.ny};
        uint64_t h = fnv1a(grid, sizeof grid);
        if (keys.size() == imgs.size()) h = fnv1a(&keys[k], sizeof(uint64_t), h);
        else h = fnv1a(r.rows.data() + im.off, (size_t) im.n * (size_t) n_embd * sizeof(float), h);
        r.imgs.push_back({lay.start[k], im.n, h});
    }
    r.cell_row = std::move(lay.cell_row);
    r.mrope = std::move(lay.mrope);
    r.delta = lay.delta;
    return "";
}

// ------------------------------------------------------------------------------------------------ saved conversations
/// What keeps conversations past their session (QFN's argument names where the meaning is the same): the RAM cache a
/// displaced conversation parks in (--conversation-cache-*, SAGUARO_PARK_MIB / SAGUARO_PARK_FREE_MIB), the folder every
/// turn is saved to (--session-dir, -gib / -files / -days / -exit-s), the restore points a prompt read stops for (the
/// turn boundary: the prompt's last --turn-token; SAGUARO_CACHE_MESSAGE_BOUNDARY=1 also the message before it).
struct SaveOpts {
    int64_t cache_mib = -1;   // -1: from the free RAM once loaded (session_cache.hpp park_budget_auto), 0: off
    int cache_slots = 64;
    int64_t cache_min_free_mib = 2560, cache_min_tokens = 0;
    std::string dir;
    int64_t dir_gib = -1;     // -1: from the disk's free space, re-evaluated at each eviction (session_cache.hpp dir_cap)
    bool dir_no_reserve = false;   // --session-dir-no-reserve: keep nothing free (the default keeps 16 GB)
    int dir_files = 64, dir_days = 7;
    double exit_s = 10.0;
    int64_t turn_token = 248045, tail_role = -1;   // <|im_start|>
    bool turn_point = true, msg_point = false;
};

/// MemAvailable (`total`: MemTotal) in MiB (-1 where the host does not say).
long long host_free_mib(long long* total = nullptr) {
    if (total) *total = -1;
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (total && std::strncmp(line, "MemTotal:", 9) == 0) *total = std::atoll(line + 9) >> 10;
        if (std::strncmp(line, "MemAvailable:", 13) == 0) { kb = std::atoll(line + 13); break; }
    }
    std::fclose(f);
    return kb < 0 ? -1 : kb >> 10;
#else
    return -1;
#endif
}

using Folder = SL::Folder;
using SL::sess_note;

// ------------------------------------------------------------------------------------------------ serve
/// A batch slot: a session decoding (its next token is `x`, not yet in the state).
struct Slot {
    bool active = false, stop = false;
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    Sampling smp;
    std::mt19937_64 rng;
    std::vector<int32_t> hist;
    Clock::time_point t0;
    int32_t draft = 0;            // --batch-mtp: the MTP block's proposal for the token after `x`
    bool draft_ready = false;
    long long offered = 0, accepted = 0;
    double acc_hit = 0.6, acc_try = 1.0;   // Qwen4 batch drafting: decayed counts of accepted / tried drafts (the cost rule)
};

/// The engine protocol (serve/server.py).  One request at a time on the control lines: GEN / GENI (alone: speculative
/// steps with the MTP block), or with --batch N BGEN / BGENI <slot> (the request's prompt is read into that slot's
/// session - the decode windows of the other slots go on between its chunks - then its tokens come as BT lines, one
/// window for every slot decoding, until BDONE).  BSTOP <slot> ends a slot at its next window; STOP the request on the
/// control lines (PAUSE cuts it the same way: a cut answer or read keeps its conversation at the token it reached, the
/// next prompt of that conversation goes on there - parked in RAM or read back from --session-dir when its session
/// went to another request meanwhile); QUIT ends the engine after the request in flight.
struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    // PAUSE (q36_serve_wire.hpp): the cut a STOP makes, armed only while a request holds the control lines; QUIT
    std::atomic<bool> paused{false}, ctl_req{false}, quit{false};
    std::atomic<int> yield_want{-1};   // `BYIELD <slot>` during a read: give way at its next chunk (request)
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<float> lg;
    // decode windows of the other slots between two chunks of a prompt read: SAGUARO_Q36_READ_WINDOWS (default 1; a chunk
    // takes ~0.15 s at 512 tokens, a window ~0.012 s: more windows give the decoding slots more of the time a read takes)
    int read_windows = 1;
    // beside a read, the decoding slots' windows take at least this share of a chunk's time (SAGUARO_Q36_READ_SHARE, 0 .. 4:
    // 0 = read_windows windows a chunk only, the old rule)
    double read_share = 0.25;
    // ... and only once the read ran this long since the last ones (SAGUARO_Q36_READ_GAP_MS, default 0: every chunk): a window
    // waits behind the chunks a split's pipelined read has in flight, so a burst of windows now and then drains it less often
    double read_gap_ms = 0.0;

    // ---- saved conversations: per session its restore points (host RAM; the cells below them are the session's own)
    // and the folder file its turns append to; the RAM cache of displaced conversations; the --session-dir folder
    struct SessX {
        std::vector<SL::Point> checks;   // ascending, below the session's position
        std::string file;                // its --session-dir log ("": the next save writes a new one)
        int64_t file_pos = -1;           // the log's last record ends here
        int64_t file_keep = -1;          // ... and the session still holds that record's cells [0, file_keep)
        // a cut answer's next-token logits and pick (the token it wrote last, not in the state): the server continues it
        // with prompt + what it kept of the answer, which can be exactly the held tokens - nothing left to read
        std::vector<float> lg;
        int32_t lg_pick = -1;
        int64_t lg_at = -1;              // valid while the session holds exactly lg_at tokens
    };
    std::vector<SessX> sx;
    struct Parked {
        SL::Snap snap;
        std::string file;
        int64_t file_pos = -1;
        uint64_t used = 0;
        std::vector<float> lg;           // (SessX's, carried while parked)
        int32_t lg_pick = -1;
        int64_t lg_at = -1;
    };
    /// A batch admission's restore beside the serve loop (SAGUARO_Q36_RESTORE_ASYNC): the file read back (saved) and the
    /// state's upload into the slot's buffers run on a thread of its own; the serve thread only starts it (BQ), sees
    /// `done` and commits it (restore_finish), then reads the rest of the prompt.  The worker touches the slot's buffers
    /// and the restore streams only; the fields below `done` are its until `done` is set (under mu).
    struct Restore {
        int slot = -1;
        int kind = 0;                    // 3 parked, 4 saved (take_context's sources)
        std::string name;                // (4) the file
        Parked p;                        // (3) the parked conversation; (4) the file read back lands in p.snap
        std::vector<int32_t> ids;        // the request
        long long max_new = 0;
        Sampling smp;
        Clock::time_point t0;            // the request's start
        double start_ms = 0;             // the serve thread's part before BQ (the source search, the slot's own park)
        std::atomic<bool> done{false};
        std::thread th;
        int64_t want = 0;                // the place to load (3: take_context's; 4: the file's best, found by the worker)
        int64_t at = -1;                 // the place loaded (-1: none - the prompt is read from its start)
        bool no_room = false;
        uint64_t bytes = 0;
        double read_ms = 0, up_ms = 0, grow_ms = 0, copy_ms = 0, work_ms = 0;
    };
    bool restore_async = false;                     // SAGUARO_Q36_RESTORE_ASYNC (default on with --batch; 0: the old way)
    std::vector<std::unique_ptr<Restore>> restores;  // in flight (the serve thread's list)
    std::vector<char> restoring;                    // per slot: a restore of it is in flight
    std::unique_ptr<std::atomic<bool>[]> bstop;     // per slot: a BSTOP came (a queued admission's cut; any thread)
    std::mutex up_mu;                               // one upload at a time (the restore streams are the engines')
    /// Keep the logits of row r of the last forward with session s (its answer was cut after writing `pk`).
    void stash_logits(int s, int r, int32_t pk, Engine* W = nullptr) {
        SessX& x = sx[(size_t) s];
        (W ? *W : E).host_logits_row(r, x.lg);
        x.lg_pick = pk;
        x.lg_at = (int64_t) E.sess[(size_t) s].live.size();
    }
    static bool exact(const std::vector<int32_t>& held, const std::vector<SL::Img>& hi, const std::vector<int32_t>& ids,
                      const std::vector<SL::Img>& req) {
        return held.size() == ids.size() && !held.empty() && std::equal(held.begin(), held.end(), ids.begin()) && hi == req;
    }
    SaveOpts o;
    std::vector<Parked> parked;
    uint64_t parked_bytes = 0, park_evictions = 0, park_clock = 0;
    std::unique_ptr<Folder> folder;
    std::vector<SL::Seg> segs;
    SL::Identity ident;
    std::vector<int> pending_saves;   // batch slots that finished in this window: saved after it

    explicit Serve(Engine& e, const SaveOpts& so = {}) : E(e), slots((size_t) e.n_sess), sx((size_t) e.n_sess), o(so) {
        if (const char* v = std::getenv("SAGUARO_Q36_READ_WINDOWS")) read_windows = std::max(0, std::min(64, std::atoi(v)));
        if (const char* v = std::getenv("SAGUARO_Q36_READ_SHARE")) read_share = std::max(0.0, std::min(4.0, std::atof(v)));
        if (const char* v = std::getenv("SAGUARO_Q36_READ_GAP_MS")) read_gap_ms = std::max(0.0, std::min(600000.0, std::atof(v)));
        if (o.cache_mib < 0) {   // from the RAM free now that the model is loaded (session_cache.hpp)
            long long tot = -1;
            const long long fr = host_free_mib(&tot);
            // the live sessions' host K/V (the spill's pinned copies) may still grow: up to 128K tokens each kept back
            int64_t live = 0;
            if (E.sess[0].store && E.sess[0].store->host.present()) {
                uint64_t kbt = 0;
                for (Engine* e : E.all_engines()) kbt += e->cell_bytes();
                live = (int64_t) (((uint64_t) E.n_sess * (uint64_t) std::min(E.ctx, 131072) * kbt) >> 20);
            }
            const SL::ParkBudget pb = SL::park_budget_auto(fr, tot, o.cache_min_free_mib, live);
            o.cache_mib = pb.mib;
            o.cache_min_free_mib = pb.floor_mib;
            std::fprintf(stderr, "saguaro serve: conversation cache: %lld MiB (auto: %s), up to %d conversations; RAM floor %lld MiB\n",
                         (long long) o.cache_mib, pb.why().c_str(), o.cache_slots, (long long) o.cache_min_free_mib);
        }
        segs = E.seg_table();
        restoring.assign((size_t) E.n_sess, 0);
        bstop.reset(new std::atomic<bool>[(size_t) E.n_sess]);
        for (int b = 0; b < E.n_sess; ++b) bstop[(size_t) b].store(false);
        {
            const char* v = std::getenv("SAGUARO_Q36_RESTORE_ASYNC");
            restore_async = E.n_sess > 1 && !(v && std::atoi(v) == 0);
        }
        if (restore_async) {   // the restore streams: the uploads' own, never a captured stream's
            for (Engine* e : E.all_engines()) {
                CK(cudaSetDevice(e->dev));
                if (!e->rst) CK(cudaStreamCreateWithFlags(&e->rst, cudaStreamNonBlocking));
            }
            CK(cudaSetDevice(E.dev));
        }
    }

    /// BSTOP / BYIELD lines among the queued ones: applied now (a window is a moment away at most).
    void poll_control() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lines.begin(); it != lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) {
                    slots[(size_t) b].stop = true;
                    bstop[(size_t) b].store(true);
                }
                it = lines.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {   // a read on the control lines gives way at its next chunk
                if (ctl_req.load()) yield_want.store(std::atoi(it->c_str() + 6));
                it = lines.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// One decode window with MTP proposals (--batch-mtp): every active slot's next token, and for up to kVerify - S of the
    /// slots (the greedy ones, in turn) also the proposal its MTP block made: the window verifies both at once.  A slot whose
    /// proposal the main model confirms moves two tokens in the window.  The proposals for the next window come right after
    /// it, from the hidden states the window just produced (the first one of a slot from the state its prompt left).
    int mtp_turn = 0;
    void window_mtp() {
        poll_control();
        const int N = (int) E.m->g.n_embd;
        std::vector<int> act;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) act.push_back(b);
        const int S = (int) act.size();
        if (S == 0) return;
        // who verifies a proposal this window: the greedy slots in turn, as many as fit beside one row per slot
        const int room = Engine::kVerify - S;
        std::vector<char> cand((size_t) S, 0);
        int nc = 0;
        for (int k = 0; k < S && nc < room; ++k) {
            const int i = (mtp_turn + k) % S;
            if (!slots[(size_t) act[(size_t) i]].smp.needs_logits()) { cand[(size_t) i] = 1; ++nc; }
        }
        ++mtp_turn;
        // a candidate without a proposal gets its first one from the state its last row left
        std::vector<Engine::MtpRow> first;
        std::vector<int> first_of;
        for (int i = 0; i < S; ++i) {
            Slot& sl = slots[(size_t) act[(size_t) i]];
            if (cand[(size_t) i] && !sl.draft_ready) {
                Engine::Sess& ss = E.sess[(size_t) act[(size_t) i]];
                first.push_back({act[(size_t) i], sl.x, ss.pos, ss.hlast});
                first_of.push_back(i);
            }
        }
        if (!first.empty()) {
            E.mtp_rows(first.data(), (int) first.size());
            for (size_t k = 0; k < first.size(); ++k) {
                Slot& sl = slots[(size_t) act[(size_t) first_of[k]]];
                sl.draft = E.mtp_pick[k];
                sl.draft_ready = true;
            }
        }
        std::vector<Engine::Group> gr((size_t) S);
        std::vector<int> row0((size_t) S);
        int T = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[(size_t) i]];
            gr[(size_t) i] = {act[(size_t) i], cand[(size_t) i] ? 2 : 1, {sl.x, sl.draft}};
            row0[(size_t) i] = T;
            T += gr[(size_t) i].n;
        }
        E.run_rows(gr.data(), S, true);
        // the picks: emit, decide how many rows each slot keeps
        std::vector<int> keep((size_t) S, 1);
        std::vector<int32_t> last((size_t) S, 0);
        std::vector<char> alive((size_t) S, 0);
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int n = gr[(size_t) i].n, r0 = row0[(size_t) i];
            int y0 = E.rows_pick[r0];
            if (sl.smp.needs_logits()) {
                E.host_logits_row(r0, lg);
                y0 = sample(lg, sl.smp, sl.hist, sl.rng);
            }
            bool two = n == 2 && y0 == sl.draft && !is_eos(y0) && !sl.stop && sl.produced + 2 <= sl.max_new &&
                       E.room(b, ss.pos + 3);   // (ss.pos: the position of the slot's next token: the window did not move it)
            if (n == 2) { ++sl.offered; if (two) ++sl.accepted; }
            const int rows_kept = two ? 2 : 1;
            keep[(size_t) i] = rows_kept;
            const int32_t fed[2] = {sl.x, sl.draft};
            bool done = false;
            int y = y0;
            for (int j = 0; j < rows_kept; ++j) {
                if (j == 1) y = E.rows_pick[r0 + 1];
                ss.live.push_back(fed[j]);
                std::printf("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                  : !E.room(b, ss.pos + j + 2) ? "length" : nullptr;
                if (fin) {
                    std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                    if (sl.offered > 0)
                        std::fprintf(stderr, "saguaro batch: slot %d: %lld of %lld MTP proposals accepted\n", b, sl.accepted,
                                     sl.offered);
                    sl.active = false;
                    ss.active = false;
                    --n_active;
                    pending_saves.push_back(b);
                    done = true;
                    break;
                }
            }
            last[(size_t) i] = y;
            alive[(size_t) i] = !done;
            if (!done) sl.x = y;
        }
        E.commit_rows(gr.data(), keep.data(), S);
        // the hidden state after each slot's last kept row (the seed of a later first proposal), and the next proposals
        std::vector<Engine::MtpRow> nx;
        std::vector<int> nx_of, nx_last;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int r0 = row0[(size_t) i];
            CK(cudaMemcpyAsync(ss.hlast, E.hmain + (size_t) (r0 + keep[(size_t) i] - 1) * N, (size_t) N * 4,
                               cudaMemcpyDeviceToDevice, E.st));
            Slot& sl = slots[(size_t) b];
            sl.draft_ready = false;
            if (!alive[(size_t) i] || !cand[(size_t) i]) continue;
            const int64_t p_new = ss.pos;   // commit_rows moved it: the cell of the token the next window feeds
            if (keep[(size_t) i] == 2) {
                nx.push_back({b, sl.draft, p_new - 1, E.hmain + (size_t) r0 * N});
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) (r0 + 1) * N});
                nx_last.push_back((int) nx.size() - 1);
            } else {
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) r0 * N});
                nx_last.push_back((int) nx.size() - 1);
            }
            nx_of.push_back(i);
        }
        std::fflush(stdout);
        if (!nx.empty()) {
            // (more rows than the window holds: the proposals come in two calls)
            for (size_t at = 0, k = 0; at < nx.size();) {
                size_t take = std::min<size_t>(nx.size() - at, Engine::kVerify);
                while (take > 0 && at + take < nx.size() && nx[at + take].slot == nx[at + take - 1].slot) --take;   // a slot's rows together
                E.mtp_rows(nx.data() + at, (int) take);
                for (; k < nx_last.size() && (size_t) nx_last[k] < at + take; ++k) {
                    Slot& sl = slots[(size_t) act[(size_t) nx_of[k]]];
                    sl.draft = E.mtp_pick[(size_t) nx_last[k] - at];
                    sl.draft_ready = true;
                }
                at += take;
            }
        }
    }

    // ---- Qwen4: drafting while several conversations decode (E.spec_batch_max > 0).  Every window: the drafts of the
    // conversations that draft (greedy ones, at most spec_batch_max decoding), then ONE verify window over every active
    // slot's rows (its next token, then its drafts), each slot keeping its accepted rows; right after it the MTP block
    // redoes the kept rows (their K / V from the main model's hidden states, as the prompt pass writes them) and makes
    // each drafting slot's first draft for the next window.  Exact: a slot's rows are its decode steps' rows (one group,
    // in sequence on its own state), its kept tokens the greedy ones.
    //
    // The cost rule: per window the drafts per slot d (the same for every drafting slot, up to --mtp and the window's
    // kVerify rows) that give the most expected tokens per millisecond - tokens = sum over the slots of 1 + p + .. + p^d
    // (p: the slot's recent acceptance), time = the window's measured time at its row count (an EMA per row count; one
    // not seen yet scaled from the nearest seen one, +6 % a row) + the MTP calls' (measured per row count, else a quarter
    // of a one-row window).  d = 0 (a plain window) when drafting does not pay.  SAGUARO_Q36_MTP_BATCH_DRAFTS=d fixes d.
    double win_ms[Engine::kVerify + 1] = {};   // EMA of a window's time by its rows (verify + commit, or a plain window)
    double mtp_ms[Engine::kVerify + 1] = {};   // EMA of an MTP rows call by its rows
    long long spec_windows = 0, spec_offered = 0, spec_accepted = 0, spec_plain = 0;
    static void ema(double& v, double x) { v = v > 0 ? 0.8 * v + 0.2 * x : x; }
    void note_window(int rows, double ms) {
        if (rows >= 1 && rows <= Engine::kVerify) ema(win_ms[rows], ms);
    }
    double window_cost(int R) const {
        if (win_ms[R] > 0) return win_ms[R];
        int best = -1;
        for (int r = 1; r <= Engine::kVerify; ++r)
            if (win_ms[r] > 0 && (best < 0 || std::abs(r - R) < std::abs(best - R))) best = r;
        const auto model = [](int r) { return 1.0 + 0.06 * (r - 1); };
        return best < 0 ? model(R) : win_ms[best] * model(R) / model(best);
    }
    double mtp_cost(int T) const {
        if (T <= 0) return 0.0;
        if (mtp_ms[T] > 0) return mtp_ms[T];
        for (int r = 1; r <= Engine::kVerify; ++r)
            if (mtp_ms[r] > 0) return mtp_ms[r] * (1.0 + 0.05 * (T - r));
        return 0.25 * window_cost(1) * (1.0 + 0.05 * (T - 1));
    }
    /// Drafts per active slot for the next window (0: none); act = the active slots.
    void plan_drafts(const std::vector<int>& act, std::vector<int>& D) {
        const int S = (int) act.size();
        D.assign((size_t) S, 0);
        if (S > E.spec_batch_max) return;
        static const int fixed_d = std::getenv("SAGUARO_Q36_MTP_BATCH_DRAFTS") ? std::atoi(std::getenv("SAGUARO_Q36_MTP_BATCH_DRAFTS")) : -1;
        std::vector<int> cap((size_t) S, 0);
        std::vector<double> p((size_t) S, 0.0);
        int n_cap = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[(size_t) i]];
            const Engine::Sess& ss = E.sess[(size_t) act[(size_t) i]];
            if (sl.stop) continue;
            // (the window writes cells pos .. pos + d: within the context and backed - E.room grows the K/V, false: none)
            int64_t room = std::min<int64_t>(sl.max_new - sl.produced - 1, (int64_t) E.ctx - ss.pos - 2);
            if (room > 0 && !E.room(act[(size_t) i], ss.pos + std::min<int64_t>(room, E.mtp_d) + 2)) room = 0;
            cap[(size_t) i] = (int) std::max<int64_t>(0, std::min<int64_t>(E.mtp_d, room));
            p[(size_t) i] = std::min(0.98, sl.acc_hit / std::max(1e-9, sl.acc_try));
            n_cap += cap[(size_t) i] > 0;
        }
        if (n_cap == 0) return;
        const int dmax = std::min(E.mtp_d, (Engine::kVerify - S) / n_cap);
        if (dmax <= 0) return;
        auto assign = [&](int d, std::vector<int>& out) {
            out.assign((size_t) S, 0);
            for (int i = 0; i < S; ++i) out[(size_t) i] = std::min(d, cap[(size_t) i]);
        };
        if (fixed_d >= 0) {
            assign(std::min(fixed_d, dmax), D);
            return;
        }
        double best_rate = 0.0;
        int best_d = 0;
        std::vector<int> t;
        for (int d = 0; d <= dmax; ++d) {
            assign(d, t);
            int R = S, nd = 0, nfix = 0;
            double tokens = 0.0;
            for (int i = 0; i < S; ++i) {
                R += t[(size_t) i];
                double e = 1.0, pj = 1.0;
                for (int j = 0; j < t[(size_t) i]; ++j) e += (pj *= p[(size_t) i]);
                tokens += e;
                if (t[(size_t) i] > 0) {
                    ++nd;
                    nfix += (int) std::lround(e);   // the next window's first call redoes the kept rows
                }
            }
            double ms = window_cost(R);
            if (d > 0) ms += mtp_cost(std::min(Engine::kVerify, nfix)) + (d - 1) * mtp_cost(nd);
            const double rate = tokens / ms;
            if (rate > best_rate * 1.02) {   // (a deeper window has to win by 2 %)
                best_rate = rate;
                best_d = d;
            }
        }
        assign(best_d, D);
    }

    void window_spec4() {
        std::vector<int> act;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) act.push_back(b);
        const int S = (int) act.size();
        if (S == 0) return;
        std::vector<int> D;
        plan_drafts(act, D);
        int maxD = 0;
        for (int d : D) maxD = std::max(maxD, d);
        if (maxD == 0) {
            ++spec_plain;
            window_plain();
            return;
        }
        ++spec_windows;
        Engine& M = E.mtp_eng();   // (the MTP block's engine: a split's last GPU - the seeds below are its buffers)
        // the drafts: a slot without its first one makes it from the state its last row left; then the chained ones
        std::vector<std::array<int32_t, Engine::kVerify>> dr((size_t) S);
        {
            std::vector<Engine::MtpRow4> rw;
            std::vector<int> of;
            for (int i = 0; i < S; ++i) {
                Slot& sl = slots[(size_t) act[(size_t) i]];
                if (D[(size_t) i] > 0 && !sl.draft_ready) {
                    const Engine::Sess& ss = E.sess[(size_t) act[(size_t) i]];
                    rw.push_back({act[(size_t) i], sl.x, ss.pos, M.sess[(size_t) act[(size_t) i]].hlast, true});
                    of.push_back(i);
                }
            }
            if (!rw.empty()) {
                const auto t0 = Clock::now();
                E.mtp_rows4(rw.data(), (int) rw.size());
                ema(mtp_ms[rw.size()], ms_since(t0));
                for (size_t k = 0; k < of.size(); ++k) {
                    Slot& sl = slots[(size_t) act[(size_t) of[k]]];
                    sl.draft = E.mtp_pick4[k];
                    sl.draft_ready = true;
                }
            }
            for (int i = 0; i < S; ++i)
                if (D[(size_t) i] > 0) dr[(size_t) i][0] = slots[(size_t) act[(size_t) i]].draft;
            for (int d = 1; d < maxD; ++d) {
                rw.clear();
                of.clear();
                for (int i = 0; i < S; ++i) {
                    if (D[(size_t) i] <= d) continue;
                    const int b = act[(size_t) i];
                    rw.push_back({b, dr[(size_t) i][(size_t) d - 1], E.sess[(size_t) b].pos + d, M.chain4 + (size_t) b * M.SW, true});
                    of.push_back(i);
                }
                const auto t0 = Clock::now();
                E.mtp_rows4(rw.data(), (int) rw.size());
                ema(mtp_ms[rw.size()], ms_since(t0));
                for (size_t k = 0; k < of.size(); ++k) dr[(size_t) of[k]][(size_t) d] = E.mtp_pick4[k];
            }
        }
        // the verify window: every slot's next token, the drafting slots' drafts after it
        std::vector<Engine::Group> gr((size_t) S);
        std::vector<int> row0((size_t) S), keep((size_t) S, 1);
        std::vector<std::vector<int32_t>> prev((size_t) S);
        int R = 0;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Engine::Group& g = gr[(size_t) i];
            g.slot = b;
            g.n = 1 + D[(size_t) i];
            g.tok[0] = slots[(size_t) b].x;
            for (int d = 0; d < D[(size_t) i]; ++d) g.tok[d + 1] = dr[(size_t) i][(size_t) d];
            row0[(size_t) i] = R;
            R += g.n;
            prev[(size_t) i] = E.sess[(size_t) b].ple_prev;
        }
        const auto tw = Clock::now();
        E.ple_save_rows(gr.data(), S);
        E.run_rows(gr.data(), S, true, false);
        // the picks: each slot keeps its next token's row and the drafts its greedy picks confirm
        std::vector<int32_t> nx((size_t) S, 0);
        std::vector<char> alive((size_t) S, 0);
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int r0 = row0[(size_t) i], nd = D[(size_t) i];
            const int32_t* fed = gr[(size_t) i].tok;
            int a = 0;
            int32_t pk[Engine::kVerify];   // the tokens after the kept rows, in order
            if (sl.smp.needs_logits()) {
                // a sampled conversation: row j's token one draw from its own logits, the drafts before it in the history (as
                // alone: the same draws in the same order as without drafts); a draft is kept while the draw equals it
                std::vector<int32_t> hd = sl.hist;
                for (;; ++a) {
                    E.host_logits_row(r0 + a, lg);
                    pk[a] = sample(lg, sl.smp, hd, sl.rng);
                    if (a >= nd || pk[a] != fed[a + 1]) break;
                    hd.push_back(fed[a + 1]);
                }
            } else {
                while (a < nd && E.rows_pick[r0 + a] == fed[a + 1]) ++a;
                for (int j = 0; j <= a; ++j) pk[j] = E.rows_pick[r0 + j];
            }
            if (nd > 0) {
                sl.offered += nd;
                sl.accepted += a;
                spec_offered += nd;
                spec_accepted += a;
                sl.acc_hit = 0.85 * sl.acc_hit + a;
                sl.acc_try = 0.85 * sl.acc_try + a + (a < nd ? 1 : 0);
            }
            keep[(size_t) i] = a + 1;
            bool done = false;
            int32_t y = pk[0];
            for (int j = 0; j <= a; ++j) {
                y = pk[j];
                ss.live.push_back(fed[j]);   // (the state holds every kept row, also past an end of answer)
                if (done) continue;
                std::printf("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                  : !E.room(b, ss.pos + j + 2) ? "length" : nullptr;
                if (fin) {
                    std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                    if (sl.offered > 0)
                        std::fprintf(stderr, "saguaro batch: slot %d: %lld of %lld drafts accepted\n", b, sl.accepted,
                                     sl.offered);
                    sl.active = false;
                    ss.active = false;
                    --n_active;
                    pending_saves.push_back(b);
                    done = true;
                }
            }
            alive[(size_t) i] = !done;
            nx[(size_t) i] = y;
            if (!done) sl.x = y;
            sl.draft_ready = false;
        }
        std::fflush(stdout);
        E.commit_rows(gr.data(), keep.data(), S);
        E.ple_keep_rows(gr.data(), row0.data(), keep.data(), S, prev);
        E.count_kept(row0.data(), keep.data(), S);
        for (int i = 0; i < S; ++i)   // the hidden state after each slot's last kept row
            E.keep_seed(act[(size_t) i], row0[(size_t) i] + keep[(size_t) i] - 1);
        E.mtp_wait();
        note_window(R, ms_since(tw));
        // the MTP block over each drafting slot's kept rows (seeded by the main model's hidden states of the window) and
        // its new next token: the next window's first draft
        std::vector<Engine::MtpRow4> rw;
        std::vector<int> of;
        for (int i = 0; i < S; ++i) {
            if (!alive[(size_t) i] || D[(size_t) i] == 0) continue;
            const int b = act[(size_t) i];
            const int64_t p_new = E.sess[(size_t) b].pos;   // the cell of the new next token
            const int k = keep[(size_t) i], r0 = row0[(size_t) i];
            for (int j = 1; j < k; ++j)
                rw.push_back({b, gr[(size_t) i].tok[j], p_new - k + j, M.xmain4 + (size_t) (r0 + j - 1) * M.SW, false});
            rw.push_back({b, nx[(size_t) i], p_new, M.xmain4 + (size_t) (r0 + k - 1) * M.SW, true});
            of.push_back(i);
        }
        if (!rw.empty()) {
            const auto t0 = Clock::now();
            E.mtp_rows4(rw.data(), (int) rw.size());
            ema(mtp_ms[rw.size()], ms_since(t0));
            for (size_t k = 0; k < of.size(); ++k) {
                Slot& sl = slots[(size_t) act[(size_t) of[k]]];
                sl.draft = E.mtp_pick4[k];
                sl.draft_ready = true;
            }
        }
        if (std::getenv("SAGUARO_Q36_MTP_BATCH_LOG") && spec_windows % 64 == 0)
            std::fprintf(stderr, "saguaro batch: %lld drafting windows (%lld plain), %lld of %lld drafts accepted; window ms by rows:"
                         " %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n", spec_windows, spec_plain, spec_accepted, spec_offered,
                         win_ms[1], win_ms[2], win_ms[3], win_ms[4], win_ms[5], win_ms[6], win_ms[7], win_ms[8]);
    }

    /// One decode window over every active slot: one token each (Qwen4 with drafting: its drafts too, window_spec4).
    void window() {
        poll_control();
        if (E.pipe_lanes > 1 && !(E.spec_batch_max > 0 && E.mtp_d > 0) && !E.bmtp) {
            window_pipe();
            flush_saves();
            return;
        }
        pipe_drain();
        if (E.spec_batch_max > 0 && E.mtp_d > 0) {
            window_spec4();
            flush_saves();
            return;
        }
        if (E.bmtp && E.mtp_d > 0) {   // proposals need a row to spare and a slot that decodes greedily
            int act = 0, greedy = 0;
            for (const Slot& sl : slots)
                if (sl.active) { ++act; greedy += !sl.smp.needs_logits(); }
            if (greedy > 0 && Engine::kVerify - act > 0) {
                window_mtp();
                flush_saves();
                return;
            }
        }
        window_plain();
        flush_saves();
    }
    /// The slots this window finished: their turns saved (--session-dir), between windows.
    void flush_saves() {
        if (pending_saves.empty()) return;
        std::vector<int> v;
        v.swap(pending_saves);
        for (int b : v) {
            if (E.sess[(size_t) b].active) continue;   // (taken again meanwhile: its own end saves it)
            if (being_read(sx[(size_t) b].file)) {   // (that file is being read back: saved after)
                pending_saves.push_back(b);
                continue;
            }
            char label[24];
            std::snprintf(label, sizeof label, "slot%d", b);
            save_turn(b, label);
        }
    }

    // ---- pipelined windows (Engine::launch_lane): the active conversations in lanes of ceil(active / lanes), each lane's
    // window launched as soon as its last one is read; one call reads the oldest lane in flight
    std::deque<int> lane_q;      // the lanes in flight, oldest first
    std::vector<char> in_lane;   // per slot: its window is in flight
    // (W: the engine running the windows - E, or E's decode twin on the beside thread during a read; the lanes in flight are
    // one engine's at a time: E's are drained before the twin starts, the twin's before it stops)
    void window_pipe() { window_pipe(E); }
    /// false: nothing launched or finished (no slot could run)
    bool window_pipe(Engine& W) {
        const int L = W.pipe_lanes;
        if (in_lane.size() != slots.size()) in_lane.assign(slots.size(), 0);
        std::vector<int> fs, idle;
        for (int b = 0; b < W.n_sess; ++b)
            if (slots[(size_t) b].active && !in_lane[(size_t) b] && can_run(W, b)) fs.push_back(b);
        for (int ln = 0; ln < L; ++ln)
            if (W.lanes[(size_t) ln].slots.empty()) idle.push_back(ln);
        const int per = std::max(1, (n_active + L - 1) / L);
        size_t at = 0;
        for (int ln : idle) {
            if (at >= fs.size()) break;
            std::vector<Engine::Row> rows;
            for (int k = 0; k < per && at < fs.size(); ++k, ++at) rows.push_back({fs[at], slots[(size_t) fs[at]].x});
            bool want_lg = false;   // (the logits read back only for a sampling row or one that may be stopped)
            for (const Engine::Row& r : rows) {
                in_lane[(size_t) r.slot] = 1;
                want_lg = want_lg || slots[(size_t) r.slot].smp.needs_logits() || slots[(size_t) r.slot].stop;
            }
            W.launch_lane(ln, rows.data(), (int) rows.size(), E.m->q4 && E.mtp_d > 0, want_lg);
            lane_q.push_back(ln);
        }
        if (lane_q.empty()) return false;
        finish_lane(W);
        return true;
    }
    void pipe_drain() { pipe_drain(E); }
    void pipe_drain(Engine& W) {
        while (!lane_q.empty()) finish_lane(W);
    }
    /// The slot's next cells fit: E grows them (room); a twin only runs a slot whose cells are backed already (the
    /// read's thread maps VRAM and pins host chunks meanwhile - the twin never does: the slot waits for the read's end).
    bool can_run(Engine& W, int b) { return &W == &E || W.backed(b, E.sess[(size_t) b].pos + 1); }
    bool room_on(Engine& W, int b, int64_t cells) { return &W == &E ? E.room(b, cells) : cells <= E.ctx; }
    void finish_lane() { finish_lane(E); }
    void finish_lane(Engine& W) {
        const int ln = lane_q.front();
        lane_q.pop_front();
        W.wait_lane(ln);
        Engine::Lane& L = W.lanes[(size_t) ln];
        const size_t V = (size_t) E.m->g.n_vocab;
        for (size_t r = 0; r < L.slots.size(); ++r) {
            const int b = L.slots[r];
            in_lane[(size_t) b] = 0;
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            sl.draft_ready = false;
            ss.live.push_back(sl.x);
            const float* row = L.o.lg + r * V;
            int y;
            if (sl.smp.needs_logits()) {
                lg.assign(row, row + V);
                y = sample(lg, sl.smp, sl.hist, sl.rng);
            } else {
                y = L.o.out[r];
            }
            std::printf("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : !room_on(W, b, ss.pos + 1) ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                ss.active = false;
                --n_active;
                pending_saves.push_back(b);
                if (std::strcmp(fin, "cancel") == 0 && L.o.lg_on) {   // (stash_logits from the lane's copy; else none)
                    SessX& x = sx[(size_t) b];
                    x.lg.assign(row, row + V);
                    x.lg_pick = y;
                    x.lg_at = (int64_t) ss.live.size();
                }
            } else {
                sl.x = y;
            }
        }
        L.slots.clear();
        std::fflush(stdout);
    }

    /// One token of every active slot, no proposals.
    void window_plain() { window_plain(E); }
    /// false: no slot could run
    bool window_plain(Engine& W) {
        std::vector<Engine::Row> rows;
        for (int b = 0; b < W.n_sess; ++b)
            if (slots[(size_t) b].active && can_run(W, b)) rows.push_back({b, slots[(size_t) b].x});
        if (rows.empty()) return false;
        const auto tw = Clock::now();
        W.step_rows(rows.data(), (int) rows.size());
        if (&W == &E) note_window((int) rows.size(), ms_since(tw));   // (beside a read: not the drafting cost's sample)
        const size_t Nb = (size_t) W.SW * 4;
        for (size_t r = 0; r < rows.size(); ++r) {
            const int b = rows[r].slot;
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            if (E.m->q4 && E.mtp_d > 0)   // (the hidden state a later first draft / speculative step starts from)
                W.keep_seed(b, (int) r);
            else if (E.bmtp || E.mtp_d > 0)
                CK(cudaMemcpyAsync(ss.hlast, W.hmain + r * (size_t) W.SW, Nb, cudaMemcpyDeviceToDevice, W.st));
            sl.draft_ready = false;
            ss.live.push_back(sl.x);
            int y;
            if (sl.smp.needs_logits()) {
                W.host_logits_row((int) r, lg);
                y = sample(lg, sl.smp, sl.hist, sl.rng);
            } else {
                y = W.rows_pick[r];
            }
            std::printf("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : !room_on(W, b, ss.pos + 1) ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                ss.active = false;
                --n_active;
                pending_saves.push_back(b);
                if (std::strcmp(fin, "cancel") == 0) stash_logits(b, (int) r, y, &W);
            } else {
                sl.x = y;
            }
        }
        std::fflush(stdout);
        return true;
    }

    // ---- decode beside a read (Engine::twin, a split): the decoding slots' windows on the twins, on a thread of their own
    std::mutex beside_mu;   // the slots, while that thread runs (the read's thread takes it to read them)
    std::atomic<int> beside_want{0};   // the read's thread waiting for beside_mu: the beside thread steps aside (a mutex is not fair)
    static constexpr int64_t kBesideAhead = 4096;   // cells each decoding slot gets backed before the read
    struct Beside {
        std::atomic<bool> stop{false};
        std::thread th;
        bool on() const { return th.joinable(); }
        ~Beside() {
            stop.store(true);
            if (th.joinable()) th.join();
        }
    };
    void beside_start(Beside& b) {
        pipe_drain();   // (E's lanes: their tokens out, every slot's next token known)
        for (int s_ = 0; s_ < E.n_sess; ++s_) {   // the slots' next cells backed here: the twins map nothing
            const Slot& sl = slots[(size_t) s_];
            if (!sl.active) continue;
            const int64_t left = std::max<int64_t>(0, sl.max_new - sl.produced);
            (void) E.grow_sess(s_, std::min<int64_t>((int64_t) E.ctx + 2 * Engine::kVerify,
                                                     E.sess[(size_t) s_].pos + std::min(left, kBesideAhead) + 2 * Engine::kVerify));
        }
        E.sync_streams();   // (the slots' last windows and the new cells' clearing done before the twins write them)
        E.twin->twin_begin();
        b.th = std::thread([this, &b] { beside_loop(b); });
    }
    void beside_loop(Beside& b) {
        Engine& W = *E.twin;
        CK(cudaSetDevice(W.dev));
        const auto t0 = Clock::now();
        long long windows = 0;
        // the windows take at most this share of the time while the read runs; SAGUARO_Q36_BESIDE_SHARE, 0.05 .. 1 (default 1: no limit)
        static const double share = [] { const char* v = std::getenv("SAGUARO_Q36_BESIDE_SHARE");
                                         return v ? std::max(0.05, std::min(1.0, std::atof(v))) : 1.0; }();
        while (!b.stop.load()) {
            poll_control();   // (BSTOP / BYIELD: this thread's while it runs)
            bool ran = false;
            while (beside_want.load() > 0 && !b.stop.load()) std::this_thread::sleep_for(std::chrono::microseconds(200));
            const auto tw = Clock::now();
            {
                std::lock_guard<std::mutex> lk(beside_mu);
                if (n_active > 0) ran = W.pipe_lanes > 1 ? window_pipe(W) : window_plain(W);
            }
            if (ran) {
                ++windows;
                if (share < 1.0) {   // (the read has the cards for the rest: sleep in steps so a stop is seen soon)
                    const double rest = ms_since(tw) * (1.0 - share) / share;
                    const auto until = Clock::now() + std::chrono::microseconds((long long) (rest * 1000.0));
                    while (!b.stop.load() && Clock::now() < until)
                        std::this_thread::sleep_for(std::chrono::microseconds(500));
                }
            } else std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        {
            std::lock_guard<std::mutex> lk(beside_mu);
            pipe_drain(W);
        }
        W.sync_streams();
        std::fprintf(stderr, "saguaro serve: %lld decode windows beside the read in %.1f s (the decode twins)\n", windows,
                     ms_since(t0) / 1000.0);
    }
    void beside_stop(Beside& b) {
        if (!b.on()) return;
        b.stop.store(true);
        b.th.join();
        CK(cudaSetDevice(E.dev));
    }

    // ---- saved conversations (the state's segments: Engine::state_segs; the format: strata/qwen35/session_log.hpp)
    static std::vector<SL::Img> sl_imgs(const std::vector<ImgKey>& v) {
        std::vector<SL::Img> o;
        for (const ImgKey& k : v) o.push_back({k.cell, k.n, k.hash});
        return o;
    }
    static std::vector<ImgKey> eng_imgs(const std::vector<SL::Img>& v, int64_t below) {
        std::vector<ImgKey> o;
        for (const SL::Img& k : v)
            if (k.cell + k.n <= below) o.push_back({k.cell, k.n, k.hash});
        return o;
    }
    /// The files' identity: the model file(s) this engine read, sampled once, and the state layout + backend + build.
    bool ensure_ident(std::string& err) {
        if (ident.model) return true;
        uint64_t mf = SL::file_fingerprint(o_model, err);
        if (!mf) return false;
        if (!o_mtp.empty()) {
            const uint64_t t = SL::file_fingerprint(o_mtp, err);
            if (!t) return false;
            mf = SL::hash64(&t, 8, mf);
        }
        SL::Hasher h(0x51364346ull);
        for (const SL::Seg& g : segs) {
            const uint64_t f[6] = {g.kind, g.part, g.tag, g.rows, g.unit, g.per};
            h.update(f, sizeof f);
        }
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        const char* be = "hip";
#else
        const char* be = "cuda";
#endif
#ifdef STRATA_VERSION
        const char* ver = STRATA_VERSION;
#else
        const char* ver = "unknown";
#endif
        h.update(be, std::strlen(be));
        h.update(ver, std::strlen(ver));
        ident.model = mf;
        ident.config = h.digest() | 1;
        return true;
    }
    std::string o_model, o_mtp;
    SL::Limits limits() const {
        SL::Limits l;
        l.max_tokens = (uint64_t) E.ctx;
        return l;
    }

    /// A restore point of session s where it stands now (its fixed blocks; the cells below are its own).
    SL::Point capture_point(int s) {
        const Engine::Sess& ss = E.sess[(size_t) s];
        SL::Point p;
        p.pos = ss.pos;
        p.rdelta = ss.rdelta;
        p.ple = ss.ple_prev;
        p.small.resize((size_t) SL::fixed_bytes(segs));
        E.xfer(s, true, p.small.data(), ss.pos, ss.pos, ss.pos, ss.pos, true, false);
        return p;
    }
    /// Session s's points below `limit` (a restore point at its own end is the state itself).
    std::vector<SL::Point> points_below(int s, int64_t limit) const {
        std::vector<SL::Point> v;
        for (const SL::Point& p : sx[(size_t) s].checks)
            if (p.pos < limit) v.push_back(p);
        return v;
    }
    void add_point(int s, SL::Point p) {
        std::vector<SL::Point>& c = sx[(size_t) s].checks;
        std::vector<SL::Point> one;
        one.push_back(std::move(p));
        SL::merge_points(c, INT64_MAX, std::move(one));
    }
    /// Session s whole on the host (a park, a new file, SAVE).
    void capture_snap(int s, SL::Snap& out) {
        const Engine::Sess& ss = E.sess[(size_t) s];
        out = SL::Snap{};
        out.tokens = ss.live;
        out.imgs = sl_imgs(ss.imgs);
        out.pos = ss.pos;
        out.rdelta = ss.rdelta;
        out.ple = ss.ple_prev;
        out.data.resize((size_t) SL::payload_bytes(segs, 0, ss.pos));
        E.xfer(s, true, out.data.data(), 0, ss.pos, 0, ss.pos, true, true);
        out.points = points_below(s, ss.pos);
    }
    /// A conversation into session s, standing at `at` (its end, or one of its restore points); -1: no VRAM / pinned
    /// RAM to back its K/V (the session is left to a fresh read).
    int64_t load_snap(int s, const SL::Snap& sn, int64_t at) {
        if (!put_snap(s, sn, at, false)) return no_room(s, at);
        commit_snap(s, sn, at);
        return at;
    }
    static const SL::Point* point_at(const SL::Snap& sn, int64_t at) {
        const SL::Point* pt = nullptr;
        for (const SL::Point& p : sn.points)
            if (p.pos == at) pt = &p;
        return pt;
    }
    /// load_snap's copies into session s's buffers (at: its end when no point stands there); false: no room.  `up`: a
    /// restore's upload on a thread of its own (Engine::xfer's restore streams; times into *t_grow / *t_copy).
    bool put_snap(int s, const SL::Snap& sn, int64_t& at, bool up, double* t_grow = nullptr, double* t_copy = nullptr) {
        const SL::Point* pt = point_at(sn, at);
        uint8_t* data = const_cast<uint8_t*>(sn.data.data());
        if (at == sn.pos || !pt) {
            at = sn.pos;
            return E.xfer(s, false, data, 0, sn.pos, 0, sn.pos, true, true, up, t_grow, t_copy);
        }
        if (!E.xfer(s, false, data, 0, sn.pos, 0, at, false, true, up, t_grow, t_copy)) return false;
        E.xfer(s, false, const_cast<uint8_t*>(pt->small.data()), at, at, at, at, true, false, up, t_grow, t_copy);
        return true;
    }
    /// load_snap's bookkeeping (the serve thread): session s holds the conversation's first `at` tokens (put_snap's).
    void commit_snap(int s, const SL::Snap& sn, int64_t at) {
        Engine::Sess& ss = E.sess[(size_t) s];
        const SL::Point* pt = point_at(sn, at);
        if (at == sn.pos || !pt) {
            ss.rdelta = sn.rdelta;
            ss.ple_prev = sn.ple;
        } else {
            ss.rdelta = pt->rdelta;
            ss.ple_prev = pt->ple;
        }
        ss.live.assign(sn.tokens.begin(), sn.tokens.begin() + at);
        ss.imgs = eng_imgs(sn.imgs, at);
        E.set_pos(s, at);
        SessX& x = sx[(size_t) s];
        x.checks.clear();
        for (const SL::Point& p : sn.points)
            if (p.pos <= at) x.checks.push_back(p);
        if (s == E.cur) E.load_cur();
    }
    /// Session s back to its own restore point `p` (the cells below it are still its own).
    void load_own_point(int s, int64_t p) {
        Engine::Sess& ss = E.sess[(size_t) s];
        SessX& x = sx[(size_t) s];
        for (const SL::Point& pt : x.checks)
            if (pt.pos == p) {
                E.xfer(s, false, const_cast<uint8_t*>(pt.small.data()), p, p, p, p, true, false);
                ss.rdelta = pt.rdelta;
                ss.ple_prev = pt.ple;
                break;
            }
        ss.live.resize((size_t) p);
        ss.imgs = eng_imgs(sl_imgs(ss.imgs), p);
        E.set_pos(s, p);
        x.checks.erase(std::remove_if(x.checks.begin(), x.checks.end(), [&](const SL::Point& q) { return q.pos > p; }),
                       x.checks.end());
        x.file_keep = std::min(x.file_keep, p);
        if (s == E.cur) E.load_cur();
    }
    int64_t no_room(int s, int64_t at) {
        std::fprintf(stderr, "saguaro serve: session %d: no VRAM / pinned RAM to back %lld cells of K/V for a kept conversation: "
                     "read again\n", s, (long long) at);
        return -1;
    }
    /// Session src's restore point `p` into session dst (its cells below p copied, the point's fixed blocks loaded);
    /// false: no room for dst's K/V to p.
    bool load_other_point(int src, int dst, int64_t p) {
        if (!E.copy_runs(src, dst, p)) return no_room(dst, p) > 0;
        const Engine::Sess& a = E.sess[(size_t) src];
        Engine::Sess& b = E.sess[(size_t) dst];
        SessX& x = sx[(size_t) dst];
        x = SessX{};
        for (const SL::Point& pt : sx[(size_t) src].checks) {
            if (pt.pos > p) continue;
            x.checks.push_back(pt);
            if (pt.pos == p) {
                E.xfer(dst, false, const_cast<uint8_t*>(pt.small.data()), p, p, p, p, true, false);
                b.rdelta = pt.rdelta;
                b.ple_prev = pt.ple;
            }
        }
        b.live.assign(a.live.begin(), a.live.begin() + p);
        b.imgs = eng_imgs(sl_imgs(a.imgs), p);
        E.set_pos(dst, p);
        if (dst == E.cur) E.load_cur();
        return true;
    }
    /// A file another session also appends to is now this one's: the other writes a new file at its next save.
    void own_file(int s, const std::string& f) {
        for (size_t i = 0; i < sx.size(); ++i)
            if ((int) i != s && sx[i].file == f) sx[i].file.clear();
    }

    /// The conversation session s holds goes to the RAM cache (QFN's park), when it is worth it and fits: the oldest
    /// parked ones give way for it.  It is on disk too when --session-dir saves its turns.
    void park(int s) {
        Engine::Sess& ss = E.sess[(size_t) s];
        if (o.cache_mib == 0 || ss.live.empty() || (int64_t) ss.live.size() != ss.pos) return;
        if ((int64_t) ss.live.size() < o.cache_min_tokens) return;
        const uint64_t pb = SL::payload_bytes(segs, 0, ss.pos) + points_below(s, ss.pos).size() * SL::fixed_bytes(segs);
        // the RAM floor: the least recently used parked conversations give their RAM back first (they are on disk too
        // with --session-dir); this one is not parked only when even that leaves too little
        const long long fr = host_free_mib();
        if (fr >= 0) {
            long long have = fr;
            while (!parked.empty() && have - (long long) (pb >> 20) < o.cache_min_free_mib)
                have += (long long) (drop_lru("pressure") >> 20);
            if (have - (long long) (pb >> 20) < o.cache_min_free_mib) {
                std::fprintf(stderr, "saguaro serve: conversation cache: skip parking (RAM floor: %lld MiB free, %lld MiB kept "
                             "free)\n", have, (long long) o.cache_min_free_mib);
                return;
            }
        }
        if (o.cache_mib > 0 && pb > ((uint64_t) o.cache_mib << 20)) {
            std::fprintf(stderr, "saguaro serve: conversation cache: skip parking (%llu MiB is over the %lld MiB budget)\n",
                         (unsigned long long) (pb >> 20), (long long) o.cache_mib);
            return;
        }
        while (!parked.empty() && ((o.cache_slots > 0 && parked.size() >= (size_t) o.cache_slots) ||
                                   (o.cache_mib > 0 && parked_bytes + pb > ((uint64_t) o.cache_mib << 20))))
            drop_lru("budget");
        const auto t0 = Clock::now();
        Parked p;
        try {
            capture_snap(s, p.snap);
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "saguaro serve: conversation cache: no RAM for the copy; skip parking\n");
            return;
        }
        p.file = sx[(size_t) s].file;
        p.file_pos = sx[(size_t) s].file_keep == sx[(size_t) s].file_pos ? sx[(size_t) s].file_pos : -1;
        p.used = ++park_clock;
        if (sx[(size_t) s].lg_at == (int64_t) ss.live.size()) {
            p.lg = sx[(size_t) s].lg;
            p.lg_pick = sx[(size_t) s].lg_pick;
            p.lg_at = sx[(size_t) s].lg_at;
        }
        parked_bytes += p.snap.bytes();
        const double ms = ms_since(t0);
        std::fprintf(stderr, "saguaro serve: conversation cache: parked %zu tokens in %.1f ms; parked=%zu bytes=%llu evictions=%llu "
                     "slot=%d\n", ss.live.size(), ms, parked.size() + 1, (unsigned long long) parked_bytes,
                     (unsigned long long) park_evictions, s);
        sess_note("parked", ss.live.size(), p.snap.bytes(), ms, "ram");
        parked.push_back(std::move(p));
    }
    /// The least recently used parked conversation goes (its RAM back to the host); its bytes.
    uint64_t drop_lru(const char* why) {
        if (parked.empty()) return 0;
        size_t old = 0;
        for (size_t i = 1; i < parked.size(); ++i)
            if (parked[i].used < parked[old].used) old = i;
        const uint64_t b = parked[old].snap.bytes();
        sess_note("dropped", parked[old].snap.tokens.size(), b, 0, why);
        parked_bytes -= b;
        parked.erase(parked.begin() + (long) old);
        ++park_evictions;
        return b;
    }
    /// The host is under the RAM floor (the live conversations' K/V grew, another process): parked conversations go,
    /// least recently used first, until it is not.
    void relieve_ram() {
        if (parked.empty() || o.cache_mib == 0) return;
        long long fr = host_free_mib();
        if (fr < 0) return;
        while (!parked.empty() && fr < o.cache_min_free_mib) fr += (long long) (drop_lru("pressure") >> 20);
    }
    /// Session s's conversation is about to be replaced: parked unless the prompt continues it (its end or a point).
    void displace(int s, const std::vector<int32_t>& ids, const std::vector<SL::Img>& req) {
        const Engine::Sess& ss = E.sess[(size_t) s];
        if (ss.live.empty()) return;
        std::vector<int64_t> pts;
        for (const SL::Point& p : sx[(size_t) s].checks) pts.push_back(p.pos);
        if (SL::best_place(ss.live, sl_imgs(ss.imgs), (int64_t) ss.live.size(), pts, ids, req) > 0) return;
        park(s);
    }

    /// --session-dir: session s's conversation after a request (QFN's turn save): what is new since its file's last
    /// record appended (the cells it read and wrote, the fixed blocks, new restore points), or a new file.  The state
    /// is captured here; the disk work is the writer's.
    void save_turn(int s, const char* why) {
        if (!folder) return;
        Engine::Sess& ss = E.sess[(size_t) s];
        SessX& x = sx[(size_t) s];
        if (ss.live.empty() || (int64_t) ss.live.size() != ss.pos) return;
        if ((int64_t) ss.live.size() < o.cache_min_tokens && x.file.empty()) return;   // (a short side request: not kept)
        const auto t0 = Clock::now();
        Folder::Job j;
        j.why = why;
        const bool append = !x.file.empty() && x.file_keep >= 0 && x.file_keep <= x.file_pos && folder->has(x.file, x.file_pos);
        if (append) {
            const int64_t base = x.file_keep;
            if (base == ss.pos && x.file_pos == ss.pos) return;   // nothing new
            j.kind = SL::kTurn;
            j.name = x.file;
            SL::Record& r = j.rec;
            r.kind = SL::kTurn;
            r.pos = ss.pos;
            r.base_pos = base;
            r.rdelta = ss.rdelta;
            r.ple = ss.ple_prev;
            r.tokens.assign(ss.live.begin() + base, ss.live.end());
            r.imgs = sl_imgs(ss.imgs);
            for (const SL::Point& p : x.checks)
                if (p.pos > base && p.pos < ss.pos) r.points.push_back(p);
            j.data.resize((size_t) SL::payload_bytes(segs, base, ss.pos));
            E.xfer(s, true, j.data.data(), base, ss.pos, base, ss.pos, true, true);
            r.data = j.data.data();
            r.data_bytes = j.data.size();
        } else {
            j.kind = SL::kBase;
            j.name = Folder::new_name();
            capture_snap(s, j.snap);
            own_file(s, j.name);
        }
        j.capture_ms = ms_since(t0);
        x.file = j.name;
        x.file_pos = x.file_keep = ss.pos;
        folder->push(std::move(j));
    }

    /// Where the prompt's context comes from: the session that holds its longest start (its end or a restore point),
    /// a parked conversation, a saved one.  Prepares session `s` (the request's: a batch slot, or the session picked
    /// for a request alone - which may move to the session holding the context) and returns the reused length.
    struct Src {
        int kind = 0;   // 0 none, 1 a session's end, 2 a session's restore point, 3 parked, 4 saved
        int idx = -1;
        int64_t at = 0;
    };
    size_t take_context(int& s, bool adm, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                        const char*& where) {
        const std::vector<SL::Img> req = sl_imgs(imgs);
        Src b;
        auto offer = [&](int kind, int idx, int64_t at) {
            if (at > b.at) b = Src{kind, idx, at};
        };
        // the sessions: the request's own first (ties go to it), then the others not decoding
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < E.n_sess; ++i) {
                if ((pass == 0) != (i == s) || (i != s && E.sess[(size_t) i].active)) continue;
                const Engine::Sess& ss = E.sess[(size_t) i];
                if (ss.live.empty()) continue;
                const std::vector<SL::Img> hi = sl_imgs(ss.imgs);
                if (SL::prefix_ok(ss.live, hi, (int64_t) ss.live.size(), ids, req) ||
                    (sx[(size_t) i].lg_at == (int64_t) ss.live.size() && exact(ss.live, hi, ids, req)))
                    offer(1, i, (int64_t) ss.live.size());
                for (const SL::Point& p : sx[(size_t) i].checks)
                    if (p.pos < (int64_t) ss.live.size() && SL::prefix_ok(ss.live, hi, p.pos, ids, req)) offer(2, i, p.pos);
            }
        for (size_t i = 0; i < parked.size(); ++i) {
            const SL::Snap& sn = parked[i].snap;
            std::vector<int64_t> pts;
            for (const SL::Point& p : sn.points) pts.push_back(p.pos);
            offer(3, (int) i, parked[i].lg_at == sn.pos && exact(sn.tokens, sn.imgs, ids, req)
                                  ? sn.pos : SL::best_place(sn.tokens, sn.imgs, sn.pos, pts, ids, req));
        }
        std::string fname;
        if (folder) {
            int64_t at = 0;
            fname = folder->best(ids, req, at);
            offer(4, 0, at);
        }
        where = "none";
        if (b.kind == 0) return 0;
        const auto t0 = Clock::now();
        if (b.kind == 1 || b.kind == 2) {
            where = "gpu";
            if (b.idx != s && !adm) s = b.idx;   // a request alone goes where its context is
            if (b.idx == s) {
                if (b.kind == 2) load_own_point(s, b.at);
                return (size_t) b.at;
            }
            displace(s, ids, req);
            if (b.kind == 1) {
                E.copy_session(b.idx, s);
                sx[(size_t) s] = SessX{};
                if (sx[(size_t) b.idx].lg_at == b.at) {
                    sx[(size_t) s].lg = sx[(size_t) b.idx].lg;
                    sx[(size_t) s].lg_pick = sx[(size_t) b.idx].lg_pick;
                    sx[(size_t) s].lg_at = b.at;
                }
                sx[(size_t) s].checks = points_below(b.idx, E.sess[(size_t) b.idx].pos);
            } else if (!load_other_point(b.idx, s, b.at)) {
                where = "none";
                return 0;
            }
            return (size_t) b.at;
        }
        if (b.kind == 3) {
            Parked p = std::move(parked[(size_t) b.idx]);
            parked.erase(parked.begin() + b.idx);
            parked_bytes -= p.snap.bytes();
            displace(s, ids, req);
            const double disp_ms = ms_since(t0);
            const auto tl = Clock::now();
            b.at = load_snap(s, p.snap, b.at);
            const double load_ms = ms_since(tl);
            if (p.lg_at == b.at) {
                sx[(size_t) s].lg = std::move(p.lg);
                sx[(size_t) s].lg_pick = p.lg_pick;
                sx[(size_t) s].lg_at = p.lg_at;
            }
            if (b.at < 0) {   // (kept in the cache: another time there may be room)
                parked_bytes += p.snap.bytes();
                parked.push_back(std::move(p));
                where = "none";
                return 0;
            }
            SessX& x = sx[(size_t) s];
            x.file.clear();
            if (!p.file.empty() && p.file_pos >= 0 && folder && folder->has(p.file, p.file_pos)) {
                x.file = p.file;
                x.file_pos = p.file_pos;
                x.file_keep = std::min<int64_t>(b.at, p.file_pos);
                own_file(s, p.file);
            }
            const double ms = ms_since(t0);
            std::fprintf(stderr, "saguaro serve: conversation cache: restored %lld tokens (live) in %.1f ms; parked=%zu bytes=%llu; "
                         "slot=%d (park of the slot's own %.0f ms, load %.0f ms: host K/V backed %.0f ms, copied %.0f ms; "
                         "pinned chunks pooled %zu)\n", (long long) b.at, ms, parked.size(), (unsigned long long) parked_bytes, s,
                         disp_ms, load_ms, E.xfer_grow_ms, E.xfer_copy_ms, E.pooled());
            sess_note("restored", (uint64_t) b.at, p.snap.bytes(), ms, "ram");
            where = "ram";
            return (size_t) b.at;
        }
        // saved: read back whole, then from its end or the point the index named (the file decides again)
        const std::string name = fname;
        SL::Snap sn;
        if (name.empty() || !fetch_beside(name, sn)) return 0;
        std::vector<int64_t> pts;
        for (const SL::Point& p : sn.points) pts.push_back(p.pos);
        const int64_t at = SL::best_place(sn.tokens, sn.imgs, sn.pos, pts, ids, req);
        if (at <= 0) return 0;
        displace(s, ids, req);
        const int64_t got_at = load_snap(s, sn, at);
        if (got_at != at) return 0;
        SessX& x = sx[(size_t) s];
        x.file = name;
        x.file_pos = sn.pos;
        x.file_keep = at;
        own_file(s, name);
        const double ms = ms_since(t0);
        std::fprintf(stderr, "saguaro serve: read back a saved conversation of %lld tokens (continued at %lld) in %.1f s\n",
                     (long long) sn.pos, (long long) at, ms / 1000.0);
        sess_note("restored", (uint64_t) at, sn.bytes(), ms, "disk");
        where = "disk";
        return (size_t) at;
    }

    /// A saved conversation read back from disk (Folder::fetch: seconds for a long one) on a thread of its own while the
    /// decode windows of the slots go on: only the request that wants it waits.  The bytes land in host RAM; the
    /// caller loads them into the session (load_snap) - the same bytes the read on this thread gave, the same state.
    /// SAGUARO_Q36_RESTORE_BESIDE=0: read on this thread (everything waits, the old way).
    std::string fetching;   // the file being read back (its slot's turn saves wait for it)
    int rhb_slot = -1;      // the batch slot the request reads into (its heartbeat's slot=), -1 on the control lines
    bool fetch_beside(const std::string& name, SL::Snap& sn) {
        static const bool beside = [] {
            const char* v = std::getenv("SAGUARO_Q36_RESTORE_BESIDE");
            return !(v && std::atoi(v) == 0);
        }();
        if (!beside || n_active == 0) return folder->fetch(name, sn);
        const auto t0 = Clock::now();
        fetching = name;
        bool ok = false;
        long long windows = 0;
        {
            SL::Beside<bool> job([this, &name, &sn] { return folder->fetch(name, sn); });
            auto beat = Clock::now();
            windows = SL::run_beside(job, [&] {
                if (ms_since(beat) >= 1000.0) {   // (the request's heartbeat: its context is being staged in)
                    beat = Clock::now();
                    const double ms = ms_since(t0);
                    char sl[24] = "";
                    if (rhb_slot >= 0) std::snprintf(sl, sizeof sl, " slot=%d", rhb_slot);
                    std::printf("RHB rid=0 stage=stage done=0 new=0 reused=0 pass=0/1 ms=%.1f stage_ms=%.1f%s\n", ms, ms, sl);
                    std::fflush(stdout);
                }
                if (n_active == 0) return false;
                window();
                return true;
            });
            ok = job.get();
        }
        pipe_drain();   // (the request goes on as it began: no window in flight)
        fetching.clear();
        std::fprintf(stderr, "saguaro serve: read a saved conversation back in %.1f s beside %lld decode windows%s\n",
                     ms_since(t0) / 1000.0, windows, ok ? "" : " (failed)");
        return ok;
    }

    /// The restore points a prompt read over [from, n) stops for: the turn boundary (its last --turn-token, the start
    /// of the reply the next turn renders again), and with SAGUARO_CACHE_MESSAGE_BOUNDARY the message before it.
    std::vector<int64_t> read_points(const std::vector<int32_t>& ids, int64_t from) const {
        std::vector<int64_t> v;
        const int64_t n = (int64_t) ids.size();
        if (!o.turn_point || o.turn_token < 0) return v;
        const int64_t turn = strata::program::admit_turn_cut(ids, from, o.turn_token, o.tail_role);
        if (turn > from && turn < n) v.push_back(turn);
        if (o.msg_point && turn > from) {
            std::vector<int64_t> w(ids.begin(), ids.end());
            const int64_t msg = strata::program::message_checkpoint_boundary(w, from, turn, o.turn_token);
            if (msg > from && msg < turn) v.insert(v.begin(), msg);
        }
        return v;
    }

    // ---- Disk sessions: `SAVE <path>` / `RESTORE <path>` between requests (serve/qfn_engine.py session_file): SAVED /
    // RESTORED <tokens> <bytes> <ms>; SERR <kind> <published> <reason> (a refusal that leaves the engine in step);
    // SESSION <done> <total> while the file moves; SWAIT <phase> <seconds> before a step that blocks.  The file is the
    // same log --session-dir keeps (one base record, the conversation's restore points included).
    void session_cmd(const std::string& line) {
        pipe_drain();
        const bool save = line.rfind("SAVE", 0) == 0;
        std::string path = line.substr(save ? 4 : 7);
        while (!path.empty() && (path.front() == ' ' || path.front() == '\t')) path.erase(path.begin());
        const auto t0 = Clock::now();
        auto refuse = [&](const char* kind, std::string why) {
            for (char& c : why)
                if (c == '\n' || c == '\r') c = ' ';
            std::fprintf(stderr, "saguaro serve: session %s %s: %s\n", save ? "save" : "restore", path.c_str(), why.c_str());
            std::printf("SERR %s 0 %s\n", kind, why.c_str());
            std::fflush(stdout);
        };
        auto limit_s = [](uint64_t bytes) { return std::min<int64_t>(3600, 60 + (int64_t) (bytes >> 22)); };
        if (path.empty()) return refuse("invalid", "missing path");
        if (E.n_sess > 1) return refuse("invalid", "session files are not taken with --batch (parallel conversations)");
        std::string err;
        if (!ensure_ident(err)) return refuse("io", err);
        const int s = E.cur;
        Engine::Sess& ss = E.sess[(size_t) s];
        if (save) {
            if (ss.live.empty() || (int64_t) ss.live.size() != ss.pos) return refuse("invalid", "no complete session to save");
            SL::Snap sn;
            try {
                capture_snap(s, sn);
            } catch (const std::bad_alloc&) {
                return refuse("memory", "out of memory copying the session");
            }
            uint64_t bytes = 0;
            auto prog = [&](uint64_t d, uint64_t t) {
                std::printf("SESSION %llu %llu\n", (unsigned long long) d, (unsigned long long) t);
                std::fflush(stdout);
            };
            auto phase = [&](const char* ph) {
                std::printf("SWAIT %s %lld\n", ph, (long long) limit_s(sn.bytes()));
                std::fflush(stdout);
            };
            if (!SL::write_base(path, ident, segs, sn, bytes, err, prog, phase)) return refuse("io", err);
            std::printf("SAVED %zu %llu %.1f\n", sn.tokens.size(), (unsigned long long) bytes, ms_since(t0));
            std::fflush(stdout);
            return;
        }
        SL::Snap sn;
        if (!SL::read(path, ident, segs, sn, err, limits())) return refuse("invalid", err);
        std::printf("SWAIT transfer %lld\n", (long long) limit_s(sn.bytes()));
        std::fflush(stdout);
        if (!ss.live.empty()) park(s);
        if (load_snap(s, sn, sn.pos) < 0) {
            E.reset();
            ss.live.clear();
            ss.imgs.clear();
            sx[(size_t) s] = SessX{};
            return refuse("memory", "no VRAM / pinned RAM to back the session's K/V");
        }
        sx[(size_t) s].file.clear();
        std::printf("RESTORED %zu %llu %.1f\n", sn.tokens.size(), (unsigned long long) sn.bytes(), ms_since(t0));
        std::fflush(stdout);
    }

    /// The length of session ss's held tokens when they are a proper start of `ids` with the same pictures, else 0.
    size_t match_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        const size_t L = ss.live.size();
        if (L == 0 || L >= ids.size() || !std::equal(ss.live.begin(), ss.live.end(), ids.begin())) return 0;
        std::vector<ImgKey> in_live;
        for (const ImgKey& k : imgs) {
            if (k.cell + k.n <= (int64_t) L) in_live.push_back(k);
            else if (k.cell < (int64_t) L) return 0;   // the held tokens end inside a picture
        }
        return in_live == ss.imgs ? L : 0;
    }

    /// The session a request alone takes: the one holding the longest start of its prompt, else an empty one, else the
    /// least recently used (never a decoding slot).
    int pick_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Engine::Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = match_len(ss, ids, imgs);
            if (l > bl) { bl = l; best = i; }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    void request(const std::string& line) {
        pipe_drain();
        const bool adm = line[0] == 'B';
        const bool geni = line.rfind(adm ? "BGENI " : "GENI ", 0) == 0;
        if (!adm && !geni && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            std::fflush(stdout);
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? (geni ? 6 : 5) : (geni ? 5 : 4));
        int slot = -1;
        if (adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            p = e1;
            slot = (int) b;
            if (e1 == line.c_str() || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || restoring[(size_t) b] ||
                E.n_sess < 2) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                std::fflush(stdout);
                return;
            }
        }
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        std::vector<uint64_t> img_keys;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
            else if (key == "img_keys") {
                const char* q = v;
                img_keys.clear();
                while (*q) {
                    char* qe = nullptr;
                    const unsigned long long x = std::strtoull(q, &qe, 16);
                    if (qe == q) { img_keys.clear(); break; }
                    img_keys.push_back((uint64_t) x);
                    q = *qe == ',' ? qe + 1 : qe;
                    if (*qe != ',' && *qe != '\0') { img_keys.clear(); break; }
                }
            }
        }
        std::string emb;
        if (geni) {
            while (*p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ' ') ++e;
            emb.assign(p, (size_t) (e - p));
            p = const_cast<char*>(e);
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty() || (geni && emb.empty())) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            return;
        }
        if (geni && !E.vision) {
            std::printf("ERR this engine was started without --vision\n");
            std::fflush(stdout);
            return;
        }
        if ((int64_t) ids.size() + max_new > E.ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.ctx);
            std::fflush(stdout);
            return;
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) E.m->g.n_vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); return; }
        ImgReq ir;
        if (geni) {
            const std::string ve = build_images(emb, ids, E.m->g.n_embd, img_keys, ir);
            if (!ve.empty()) { std::printf("ERR %s\n", ve.c_str()); std::fflush(stdout); return; }
        }
        stop.store(false);
        paused.store(false);
        // a PAUSE arms on the request holding the control lines, and only until it ends (batch slots are BSTOP's)
        ctl_req.store(true);
        struct CtlDone {
            std::atomic<bool>& f;
            ~CtlDone() { f.store(false); }
        } ctl_hold{ctl_req};
        // ---- the session: the held state continues when the request extends it (the recurrent state cannot step back):
        // a session's end or one of its restore points, a parked conversation, a saved one (take_context)
        relieve_ram();
        rhb_slot = adm ? slot : -1;
        int s = adm ? slot : pick_session(ids, ir.imgs);
        const char* where = "none";
        // a batch admission whose context is parked or saved: its restore runs on a thread of its own (BQ: the control
        // lines are the next request's; the admission goes on on the slot's lines once its state is in the slot)
        std::unique_ptr<Restore> rq;
        if (adm && !geni && restore_async) rq = std::make_unique<Restore>();
        const auto tq = Clock::now();
        size_t reuse = take_context(s, adm, ids, ir.imgs, where, rq.get());
        if (rq && rq->kind != 0) {
            restore_start(std::move(rq), s, ids, max_new, smp, tq);
            return;
        }
        admit(s, slot, adm, geni, ids, ir, max_new, smp, reuse, where, nullptr);
    }
    /// The rest of a request once its context is in session s (reuse tokens of it, from `where`): the prompt read, the
    /// first token, the answer (alone) or the slot's start.  q: an admission whose restore ran beside the serve loop - its
    /// lines are the slot's (BRP / RHB slot= / BRA / BT / BDONE, BRE for a refusal), a BSTOP of the slot its cut.
    void admit(int s, int slot, bool adm, bool geni, const std::vector<int32_t>& ids, ImgReq& ir, long long max_new,
               const Sampling& smp, size_t reuse, const char* where, Restore* q) {
        auto cut_now = [&] { return q ? bstop[(size_t) s].load() : stop.load(); };   // (a queued one: BSTOP <slot>)
        Engine::Sess& ss = E.sess[(size_t) s];
        E.select(s);
        if (reuse == 0) {
            displace(s, ids, sl_imgs(ir.imgs));
            E.reset();
            ss.live.clear();
            ss.imgs.clear();
            sx[(size_t) s] = SessX{};
        }
        if (!E.room(s, (int64_t) ids.size())) {   // (the prompt's cells backed before it is read)
            if (q) std::printf("BRE %d ", s);
            std::printf("%sthe prompt's K/V (%zu tokens) does not fit in the VRAM left: a shorter prompt, fewer slots "
                        "(\"parallel\") or less VRAM for the experts (--expert-vram)\n", q ? "" : "ERR ", ids.size());
            std::fflush(stdout);
            return;
        }
        if (geni) E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) ids.size(), ir.delta);
        else E.clear_images();
        // where the context came from (the server's request line) and the base this read goes on from (a cut read's
        // continue line reports it)
        std::printf("INFO ctx_source=%s ctx_reused=%zu ctx_prompt=%zu\n", where, reuse, ids.size());
        if (!q) std::printf("RESUME %zu\n", reuse);   // (the control lines' request only)
        std::fflush(stdout);
        const auto t0 = Clock::now();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false;
        double beside_ms = 0.0;   // the slots' windows run between its chunks: not this read's time (read_ms=)
        // BYIELD <ys> (the server: a much shorter request waits): at a chunk boundary the part read so far goes to session
        // ys (this admission's own slot, or a free one the server reserved), YIELDED <ys> <tokens> + DONE cancel, and the
        // server sends the prompt again later: it goes on from there (QFN's #656 give-way)
        int yielded = -1;
        if (!q) yield_want.store(-1);
        auto t_chunk = Clock::now();   // (the read's own time since the last decode windows: the share's base)
        auto give_way = [&](int ys, int64_t done) -> bool {
            const int64_t at = (int64_t) reuse + done;
            const char* why = nullptr;
            if (ys < 0 || ys >= E.n_sess) why = "no such slot";
            else if (adm ? ys != slot : (ys != s && slots[(size_t) ys].active)) why = "the slot is decoding";
            else if (!ir.imgs.empty()) why = "a prompt with pictures";
            else if (fresh - done <= std::max<int64_t>(E.tmax, 1024)) why = "less than a chunk left";
            else if (ys != s && !E.room(ys, at)) why = "no VRAM for the copy";
            if (why) {
                std::fprintf(stderr, "saguaro serve: BYIELD %d not taken at %lld of %zu (%s)\n", ys, (long long) at,
                             ids.size(), why);
                return false;
            }
            return true;
        };
        // the read, stopping at its restore points (the turn boundary the next turn goes on from) to keep them
        std::vector<int64_t> stops = read_points(ids, (int64_t) reuse);
        stops.push_back((int64_t) ids.size());
        int64_t got = 0;
        // decode beside the read (a split with decode twins, SAGUARO_Q36_READ_BESIDE): the decoding slots' windows run on a
        // thread of their own on the twins' high-priority streams while the read's chunks fill the cards (QFN's read-beside),
        // not between its chunks, where each burst first drained the pipelined read
        Beside beside;
        if (E.twin && n_active > 0 && fresh > E.tmax) beside_start(beside);
        for (const int64_t end : stops) {
            const int64_t at = (int64_t) reuse + got;
            if (end <= at) break;   // (the prompt is the held conversation: nothing to read, its kept logits go on)
            E.read_goes_on = end < (int64_t) ids.size();
            // RHB (the server's read heartbeat, QFN's format): while a chunk is in flight, about four times a second, the
            // tokens every GPU has finished and the share of the oldest chunk in flight its layers have passed - the
            // live read rate between the PP lines (a 4096-token chunk takes seconds)
            E.on_beat = [&](int64_t bd, int64_t tok0, int T, int li, int ln) {
                const double rms = std::max(0.0, ms_since(t0) - beside_ms);
                char sl[24] = "";
                if (q) std::snprintf(sl, sizeof sl, " slot=%d", s);   // (a queued admission's: on its slot's lines)
                std::printf("RHB rid=0 stage=read done=%lld new=%lld reused=%zu pass=%d/%d ms=%.0f stage_ms=0 pos0=%lld chunk=%d%s\n",
                            (long long) (got + bd), (long long) fresh, reuse, li, ln, rms,
                            tok0 < 0 ? -1ll : (long long) (reuse + got + tok0), T, sl);
                std::fflush(stdout);
            };
            const int64_t k = E.process(ids.data() + at, end - at, [&](int64_t d) -> bool {
                const int64_t done = got + d;   // (handed in: a cut keeps this much - process() waits for it)
                // the PP line counts what every GPU has finished (a split's pipelined read: it trails the chunks handed in)
                const int64_t shown = got + std::min(d, E.beat_done);
                const double read_ms = std::max(0.0, ms_since(t0) - beside_ms);
                // new_read= / read_ms=: this request's own tokens over its own read time (the server's read tok/s)
                if (q)   // BRP <slot> <done> <total> <ms> <tok/s>
                    std::printf("BRP %d %lld %lld %.0f %.1f\n", s, (long long) shown, (long long) fresh, ms_since(t0),
                                (double) shown / std::max(1e-9, ms_since(t0) / 1000.0));
                else
                    std::printf("PP %lld %lld %.0f %.1f new_read=%lld read_ms=%.1f rid=0\n", (long long) shown, (long long) fresh,
                                ms_since(t0), (double) shown / std::max(1e-9, ms_since(t0) / 1000.0), (long long) shown, read_ms);
                std::fflush(stdout);
                if (beside.on()) {
                    // (the beside thread takes the control lines and runs the windows; the slots are its until the join)
                } else if (n_active > 0 && done < fresh && ms_since(t_chunk) >= read_gap_ms) {
                    poll_control();
                    const auto tw = Clock::now();
                    // the slots decoding go on between a read's chunks (the last chunk's logits must stay for the first
                    // token): read_windows windows at least, and more until they had read_share of the time the chunk took
                    // (one window a chunk left them a token every few seconds beside a long read)
                    const double chunk_ms = std::max(0.0, ms_since(t_chunk));
                    E.read_quiesce();   // (the windows run on this thread after the read's pipelined chunks)
                    int w = 0;
                    while (n_active > 0 && (w < read_windows || ms_since(tw) < read_share * chunk_ms) && w < 256) {
                        window();
                        ++w;
                    }
                    beside_ms += ms_since(tw);
                    t_chunk = Clock::now();
                } else {
                    poll_control();
                }
                if (cut_now() && done < fresh) { cancelled = true; return false; }
                const int ys = q ? -1 : yield_want.exchange(-1);
                if (ys >= 0 && done < fresh) {
                    std::unique_lock<std::mutex> lk(beside_mu, std::defer_lock);   // (give_way reads the slots)
                    if (beside.on()) {
                        beside_want.fetch_add(1);
                        lk.lock();
                        beside_want.fetch_sub(1);
                    }
                    if (give_way(ys, done)) { yielded = ys; cancelled = true; return false; }
                }
                return true;
            });
            E.read_goes_on = false;
            E.on_beat = nullptr;
            ss.live.insert(ss.live.end(), ids.begin() + at, ids.begin() + at + k);
            got += k;
            if (cancelled) break;
            if (end < (int64_t) ids.size()) {
                E.sess[(size_t) E.cur].pos = E.pos;
                add_point(s, capture_point(s));
            }
        }
        beside_stop(beside);   // (the slots' windows back on this thread: the twins' lanes finished, their streams done)
        ss.imgs.clear();
        bool cut = false;
        for (const ImgKey& k : ir.imgs) {
            if (k.cell + k.n <= (int64_t) ss.live.size()) ss.imgs.push_back(k);
            else if (k.cell < (int64_t) ss.live.size()) cut = true;
        }
        if (cancelled && cut) {   // stopped inside a picture: the state cannot be continued, the next read starts over
            ss.live.clear();
            ss.imgs.clear();
            sx[(size_t) s] = SessX{};
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        if (yielded >= 0 && yielded != s) {   // the part read moves to the slot the server reserved for it
            const auto ty = Clock::now();
            displace(yielded, ids, sl_imgs(ir.imgs));
            E.copy_session(s, yielded);
            sx[(size_t) yielded] = SessX{};
            sx[(size_t) yielded].checks = points_below(s, E.sess[(size_t) s].pos);
            E.sess[(size_t) yielded].used = ++E.use_clock;
            E.reset();   // (no second copy here: the short request taking this session would park it in RAM)
            ss.live.clear();
            ss.imgs.clear();
            sx[(size_t) s] = SessX{};
            std::fprintf(stderr, "saguaro serve: session %d's read copied to slot %d in %.1f ms\n", s, yielded, ms_since(ty));
        }
        if (yielded >= 0)
            std::fprintf(stderr, "saguaro serve: the prompt read gives way at %lld of %zu tokens; slot %d holds it\n",
                         (long long) (reuse + got), ids.size(), yielded);
        const double prompt_ms = ms_since(t0);
        if (fresh > 0 && !q)   // the read's exact figures (QFN's RDONE): what the server's read tok/s is booked on
            std::printf("RDONE rid=0 new=%lld ms=%.1f\n", (long long) got, std::max(0.0, prompt_ms - beside_ms));
        char label[24] = "main";
        if (adm) std::snprintf(label, sizeof label, "slot%d", slot);
        if (cancelled && q) {   // (BSTOP <slot>: the slot keeps what it read, G10's kept=)
            bstop[(size_t) s].store(false);
            slots[(size_t) s].stop = false;
            std::printf("BRA %d 0 cancel kept=%zu\n", s, ss.live.size());
            std::fflush(stdout);
            save_turn(s, label);
            return;
        }
        if (cancelled) {
            if (yielded >= 0) std::printf("YIELDED %d %lld\n", yielded, (long long) (reuse + got));
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            if (paused.load())
                std::fprintf(stderr, "saguaro serve: session %d: prompt read paused at %lld of %lld tokens (%s)\n", s,
                             (long long) got, (long long) fresh,
                             cut ? "cut inside a picture: nothing is kept" : "the conversation keeps what it read");
            save_turn(s, label);   // (what it read so far: a restart goes on from there too)
            return;
        }
        std::mt19937_64 rng(smp.seed);
        std::vector<int32_t> hist = ids;
        const auto d0 = Clock::now();
        long long produced = 0, offered = 0, accepted = 0;
        const char* finish = "length";
        // requests alone with the MTP block: speculative steps of mtp_d drafts (verified: a greedy request's text is the
        // greedy text; a sampled one draws each token from its own row, the same draws in the same order as without
        // drafts); requests beside others one token at a time
        const bool spec = E.mtp_d > 0 && !adm;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        bool nx_ready = false;   // nx was drawn by the last speculative step (a sampled request)
        std::vector<int32_t> hist_d;
        int last_row = 0;   // the logits row of the last forward that decided nx (a speculative step's: its kept count)
        const std::function<int(int)> choose = [&](int i) {   // row i of a window: one draw, the drafts before it in the history
            if (i == 0) hist_d = hist;
            else hist_d.push_back(drafts[(size_t) i - 1]);
            E.host_logits_row(i, lg);
            return sample(lg, smp, hist_d, rng);
        };
        if (reuse == ids.size()) {   // a cut answer continued at its last token: the head's output it left, put back
            SessX& x = sx[(size_t) s];
            E.put_logits(x.lg, x.lg_pick);
        }
        sx[(size_t) s].lg_at = -1;
        sx[(size_t) s].lg.clear();
        int nx = smp.needs_logits() ? -1 : E.greedy();
        if (adm) {
            if (smp.needs_logits()) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            if (!q) std::printf("T %d\n", nx);   // (a queued one: its BT after the BRA below)
            ++produced;
            hist.push_back(nx);
            const char* fin = is_eos(nx) ? "stop" : cut_now() ? "cancel" : max_new <= 1 ? "length"
                              : !E.room(E.cur, E.pos + 1) ? "length" : nullptr;
            const bool cont = fin == nullptr;
            if (q) {   // the slot's start (BRA 1), its first token a BT of the slot's own; BDONE when that token ends it
                const double read_ms = std::max(0.0, prompt_ms - beside_ms);
                std::printf("BRA %d 1 prompt=%zu reused=%zu read_ms=%.1f wait_ms=%.1f\nBT %d %d\n", s, ids.size(), reuse,
                            read_ms, std::max(0.0, ms_since(q->t0) - read_ms), s, nx);
                if (!cont) std::printf("BDONE %d 1 %s %.1f\n", s, fin, ms_since(q->t0));
                bstop[(size_t) s].store(false);
            } else {
                std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                            ms_since(d0), cont ? "length" : fin, reuse, (long long) fresh);
            }
            if (cont) {
                Slot& sl = slots[(size_t) slot];
                sl = Slot{};
                sl.active = true;
                sl.x = nx;
                sl.produced = 1;
                sl.max_new = max_new;
                sl.smp = smp;
                sl.rng = rng;
                sl.hist = hist;
                sl.t0 = Clock::now();
                ss.active = true;
                ++n_active;
            }
            if (!q) std::printf("BADM %d %d\n", slot, cont ? 1 : 0);
            std::fflush(stdout);
            if (fin != nullptr && std::strcmp(fin, "cancel") == 0) stash_logits(s, 0, nx);
            if (!cont) save_turn(s, label);
            std::fprintf(stderr, "saguaro batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        for (;;) {
            if (smp.needs_logits() && !nx_ready) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            nx_ready = false;
            // false: the answer ends here.  A STOP / PAUSE lands at the next token the state does not hold yet: the drafts a
            // step kept all go out first, so the conversation stands at the last token written (its next prompt goes on)
            auto emit = [&](int t, bool may_stop = true) {
                std::printf("T %d\n", t);
                std::fflush(stdout);
                ++produced;
                hist.push_back(t);
                if (is_eos(t)) { finish = "stop"; return false; }
                if (produced >= max_new) return false;
                if (may_stop && stop.load()) { finish = "cancel"; return false; }
                return true;
            };
            if (!emit(nx)) break;
            if (n_active > 0) {
                window();
                fix.clear();   // (the window's rows replaced the hidden rows the redo rows would be seeded from)
            }
            if (spec && n_active == 0 && E.room(E.cur, E.pos + E.mtp_d + 1)) {
                const int a = E.spec_step(nx, fix, E.spec_d(), drafts, picks, &stop, smp.needs_logits() ? &choose : nullptr);
                last_row = a;
                nx_ready = true;
                offered += (long long) drafts.size();
                accepted += a;
                // the state now holds x and every accepted draft, whether or not the answer ends inside them (an end of
                // answer, max_new): the held tokens say so, so a later request that continues this conversation matches them
                // (a prompt that has the same tokens next reuses the state, any other reads from the start) and never reads
                // a token twice
                ss.live.push_back(nx);
                for (int i = 0; i < a; ++i) ss.live.push_back(drafts[(size_t) i]);
                fix.assign(drafts.begin(), drafts.begin() + a);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i], false)) ended = true;
                if (ended) break;
                nx = picks[a];
                continue;
            }
            if (!E.room(E.cur, E.pos + 1)) break;
            const int32_t one = nx;
            E.process(&one, 1, [](int64_t) {});
            last_row = 0;
            ss.live.push_back(nx);
            fix.clear();
            if (!smp.needs_logits()) nx = E.greedy();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        // a cut answer (a fair slice, a priority preemption, a client's stop): the server goes on with prompt + what it
        // kept, often exactly the held tokens - the logits of the token written last stay with the conversation
        if (std::strcmp(finish, "cancel") == 0 && produced > 0 && (int64_t) ss.live.size() == ss.pos)
            stash_logits(s, last_row, hist.back());
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fflush(stdout);
        if (paused.load() && std::strcmp(finish, "cancel") == 0)
            std::fprintf(stderr, "saguaro serve: session %d: answer paused at %lld tokens, the conversation kept\n", s, produced);
        save_turn(s, label);   // --session-dir: the turn on disk, after the answer went out
        std::fprintf(stderr, "saguaro serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s)\n", s, ids.size(), reuse,
                     (long long) fresh, prompt_ms, prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced,
                     decode_ms, decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, accepted, offered, finish);
    }

    /// The engine's end (QUIT, or the server's pipe closed): every queued save written (up to --session-dir-exit-s).
    int finish() {
        pipe_drain();
        if (folder) folder->stop(o.exit_s);
        return 0;
    }

    int run() {
        if (E.n_sess > 1) {
            // layer_pause=1: a batch read the server cuts (its priority preemption, STOP on the control lines) keeps what it
            // read in its slot's session and the same prompt's next BGEN goes on there - at the next chunk here, not a layer
            std::printf("INFO batch_slots=%d slot_cache=1 layer_pause=1\n", E.n_sess);
        }
        if (!o.dir.empty()) {   // --session-dir: what the folder holds, before the first request can continue it
            std::string err;
            if (!ensure_ident(err)) {
                std::fprintf(stderr, "saguaro serve: session dir: no model fingerprint (%s): conversations are not saved\n",
                             err.c_str());
            } else {
                folder = std::make_unique<Folder>();
                folder->dir = o.dir;
                folder->id = ident;
                folder->segs = segs;
                folder->lim = limits();
                folder->fixed_bytes = o.dir_gib > 0 ? (uint64_t) o.dir_gib << 30 : 0;   // (-1: the disk decides)
                folder->keep_bytes = o.dir_no_reserve ? 0 : strata::qwen35::sess::kDirKeepFree;
                folder->max_bytes = o.dir_gib > 0 ? folder->fixed_bytes : 64ull << 30;
                folder->cap_from_disk = true;
                folder->max_files = (size_t) std::max(1, o.dir_files);
                folder->max_age_s = 86400.0 * std::max(1, o.dir_days);
                folder->open();
                if (folder->dir.empty()) folder.reset();
            }
        }
        if (o.cache_mib != 0)   // the conversation cache's facts (the Monitor's park lines)
            std::printf("INFO park_slots=%d park_mib=%lld park_free_mib=%lld\n", o.cache_slots, (long long) o.cache_mib,
                        (long long) o.cache_min_free_mib);
        {   // the engine's facts for the Monitor (QFN's INFO keys): version, K/V cost a position, drafting; turbo=0: no Turbo
            uint64_t kbt = 0;
            for (Engine* e : E.all_engines()) kbt += e->cell_bytes();
#ifdef STRATA_VERSION
            const char* ver = STRATA_VERSION;
#else
            const char* ver = "unknown";
#endif
            std::printf("INFO context=%d kv=%s kv_resident=%lld kv_bytes_token=%llu mtp=%d turbo=0 engine=%s\n", E.ctx,
                        E.kvf.q8 ? "int8" : "f32", (long long) (E.kv_res > 0 && E.kv_res < E.ctx ? E.kv_res : 0),
                        (unsigned long long) kbt, E.mtp_d, ver);
        }
        if (E.m->hybrid && std::getenv("SAGUARO_Q36_FIXED_SLOTS"))   // (tests: saves_check asserts this line)
            std::fprintf(stderr, "saguaro serve: expert slots stay as placed (SAGUARO_Q36_FIXED_SLOTS)\n");
        // `stop`: a STOP ends the request on the control lines at its next boundary, the conversation keeping what it
        // read or wrote; `pause`: PAUSE (and `PAUSE keep`) is that cut, said as a pause; `keepread`: a cut prompt read
        // keeps what it read - the next prompt of the conversation goes on there (its RESUME says from where)
        std::printf("READY %d stop pause keepread\n", E.ctx);
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                // the control lines are armed out of band, never queued (q36_serve_wire.hpp): the request on the lines
                // sees the cut mid-read and mid-decode, and no line it would read mid-request is ever answered
                const wire::ControlHit hit = wire::classify_control_line(l);
                if (hit.kind == wire::Control::Stop) { stop.store(true); continue; }
                if (hit.kind == wire::Control::Pause) {
                    if (ctl_req.load()) { paused.store(true); stop.store(true); }   // (nothing to cut: swallowed)
                    continue;
                }
                if (hit.kind == wire::Control::Quit) {
                    std::lock_guard<std::mutex> lk(mu);
                    quit.store(true);
                    cv.notify_one();
                    continue;
                }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        reader.detach();
        for (;;) {
            if (quit.load()) return finish();   // (QUIT: once the line or window just handled is through)
            std::string line;
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (n_active == 0) cv.wait(lk, [&] { return eof || quit.load() || !lines.empty(); });
                if (quit.load()) return finish();
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    have = true;
                } else if (n_active == 0) {
                    return finish();
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) {
                    slots[(size_t) b].stop = true;
                    bstop[(size_t) b].store(true);
                }
            } else if (line.rfind("BYIELD", 0) == 0) {
                // (a read that has ended)
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
                request(line);
            } else if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
                session_cmd(line);
            } else if (line.rfind("PAUSE", 0) == 0 || line.rfind("RESUME", 0) == 0) {
                // (the reader arms PAUSE out of band; a malformed one or an engine-side RESUME word is swallowed - an
                // ERR here would land in some request's stream)
            } else if (line.rfind("PARK", 0) == 0 || line.rfind("UNPARK", 0) == 0) {
                // conversations park themselves when another request takes their session (--conversation-cache-mib)
                std::printf("ERR %s: conversations park themselves in RAM when displaced (--conversation-cache-mib)\n",
                            line.substr(0, line.find(' ')).c_str());
                std::fflush(stdout);
            } else {
                std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
                std::fflush(stdout);
            }
            if (n_active > 0) window();
        }
    }
};

int serve(Engine& E, const SaveOpts& so, const std::string& model, const std::string& mtp) {
    // driven by its server over stdin (QUIT, or EOF when the server is gone): a SIGTERM / SIGINT sent to the whole process
    // group (systemd stopping the service, Ctrl+C) must not end the engine before the server's QUIT - the saves queued
    // for --session-dir are written then (QFN's rule; SIGKILL still ends it)
    std::signal(SIGTERM, SIG_IGN);
    std::signal(SIGINT, SIG_IGN);
    Serve sv(E, so);
    sv.o_model = model;
    sv.o_mtp = mtp;
    const int rc = sv.run();
    // the end, right away: the stdin reader (detached) sits in a read of a pipe the server may keep open, holding stdin's
    // lock, and exit() takes every stdio lock (glibc 2.41: the engine hung after QUIT until killed) - the saves are
    // written (finish), stdout / stderr are flushed here, the driver frees the cards
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(rc);
}

}  // namespace

int strata::qwen35::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full, emb_file, mtp_gguf;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    int spec_n = -1;   // --spec N: drafts per step (overrides --mtp's count; 0 = the block loaded, no drafts)
    int mtp_max_t = 0;  // --mtp-max-t T: at most T - 1 drafts a step (0: no cap)
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0, batch = 0, draft_vocab = -1, split_gpus = 1;
    std::vector<int> split_layers;
    int bench_batch = 0;
    long long kv_resident = std::getenv("SAGUARO_Q36_KV_RESIDENT") ? std::atoll(std::getenv("SAGUARO_Q36_KV_RESIDENT")) : 0;
    bool serve_mode = false, graph = true, vision = false, batch_mtp = false;
    SaveOpts saves;   // saved conversations: QFN's argument names where the meaning is the same
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "saguaro q36: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // strata's names where they mean the same thing (the family switch passes strata's command line on)
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") graph = false;
        else if (a == "--pool-workers") cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") tokens = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--emb") emb_file = next();   // --tokens with pictures: a strata-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--bench-batch") bench_batch = std::atoi(next().c_str());   // with --batch N: N chats decoding together
        else if (a == "--no-graph") graph = false;
        else if (a == "--no-warmup") warm = false;
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) mtp_d = std::atoi(v.c_str());
            else if (v.size() > 5 && v.compare(v.size() - 5, 5, ".gguf") == 0) {   // Qwen4: the MTP block's own file
                mtp_gguf = v;
                if (mtp_d == 0) mtp_d = 3;
            } else std::fprintf(stderr, "saguaro q36: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                        "drafts, or Qwen4's MTP GGUF)\n", v.c_str());
        }
        else if (a == "--mtp-gguf") mtp_gguf = next();   // Qwen4: the MTP block's own GGUF (--mtp N drafts, default 3)
        else if (a == "--spec") spec_n = std::atoi(next().c_str());
        // the Models page's drafting switch (Flash-Next's window cap): 1 = the block stays loaded, no drafts
        else if (a == "--mtp-max-t") mtp_max_t = std::atoi(next().c_str());
        else if (a == "--draft-vocab") draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--vision") vision = true;                                  // pictures (GENI): the encoder is strata-vision's
        else if (a == "--batch" || a == "--slots") batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--batch-mtp") batch_mtp = true;                                  // ... each verifying an MTP proposal
        else if (a == "--expert-vram") expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") expert_slots = std::atoi(next().c_str());
        else if (a == "--kv-resident") kv_resident = std::atoll(next().c_str());   // Qwen4: cells in VRAM, older ones in RAM
        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());
        else if (a == "--split-gpus") split_gpus = std::atoi(next().c_str());   // Qwen4: layers over N GPUs
        else if (a == "--split-layers") {   // a MoE split's layer counts per GPU, e.g. 22,18 (else planned at load)
            split_layers.clear();
            const std::string v = next();
            for (size_t b = 0; b < v.size();) {
                const size_t e = std::min(v.find(',', b), v.size());
                split_layers.push_back(std::atoi(v.substr(b, e - b).c_str()));
                b = e + 1;
            }
        }
        else if (a == "--session-dir") saves.dir = next();
        else if (a == "--session-dir-gib") {
            const std::string v = next();
            saves.dir_gib = v == "auto" ? -1 : std::max<int64_t>(1, std::atoll(v.c_str()));
        }
        else if (a == "--session-dir-no-reserve") saves.dir_no_reserve = true;
        else if (a == "--session-dir-files") saves.dir_files = std::max(1, std::atoi(next().c_str()));
        else if (a == "--session-dir-days") saves.dir_days = std::max(1, std::atoi(next().c_str()));
        else if (a == "--session-dir-exit-s") saves.exit_s = std::max(0.0, std::atof(next().c_str()));
        else if (a == "--conversation-cache-mib") {
            const std::string v = next();
            saves.cache_mib = v == "auto" ? -1 : std::max<int64_t>(0, std::atoll(v.c_str()));
        }
        else if (a == "--conversation-cache-slots") {
            const std::string v = next();
            saves.cache_slots = v == "auto" ? 64 : std::max(0, std::atoi(v.c_str()));   // (auto: QFN's 64)
        }
        else if (a == "--conversation-cache-min-free-mib") saves.cache_min_free_mib = std::max<int64_t>(0, std::atoll(next().c_str()));
        else if (a == "--conversation-cache-min-tokens") saves.cache_min_tokens = std::max<int64_t>(0, std::atoll(next().c_str()));
        else if (a == "--turn-token") saves.turn_token = std::atoll(next().c_str());
        else if (a == "--tail-role-token") saves.tail_role = std::atoll(next().c_str());
        else if (serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "saguaro q36: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: strata-q36 --model GGUF [--max-context 32768] [--chunk 512] [--no-graph]\n"
                         "       [--mtp N | --mtp MTP.gguf] [--spec N] (MTP drafting: the file's block or Qwen4's MTP GGUF)\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "saguaro q36: --model is required\n"); return 2; }
#if !defined(_WIN32)
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);   // every kernel loaded with the context, not in the first prompt
    setenv("SAGUARO_Q8_PACKED", "1", 0);   // the packed Q8_0 decode copy unless SAGUARO_Q8_PACKED is set otherwise
    setenv("SAGUARO_MMQ_KQ", "1", 0);      // the K-quant MMQ prompt kernels (every expert of this family is a K-quant)
#else
    if (std::getenv("SAGUARO_MMQ_KQ") == nullptr) _putenv_s("SAGUARO_MMQ_KQ", "1");
    if (std::getenv("SAGUARO_Q8_PACKED") == nullptr) _putenv_s("SAGUARO_Q8_PACKED", "1");   // as on Linux (it was missing here)
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#endif
    if (mtp_d < 0 || mtp_d > 7 || spec_n > 7) { std::fprintf(stderr, "saguaro q36: --mtp / --spec take 0 .. 7 drafts\n"); return 2; }
    if (chunk < 0 || chunk > 4096 || ctx < 256) { std::fprintf(stderr, "saguaro q36: bad --chunk / --max-context\n"); return 2; }
    Model m;
    std::string err;
    if (vram().on) {   // (the ledger counts from each card's context: what ran before is "taken before")
        int nd = 0;
        CK(cudaGetDeviceCount(&nd));
        for (int d = 0; d < std::min(nd, std::max(1, split_gpus)); ++d) {
            CK(cudaSetDevice(d));
            CK(cudaFree(nullptr));
            vram().start();
        }
        CK(cudaSetDevice(0));
    }
    if (split_gpus > 1) {
        int nd = 0;
        CK(cudaGetDeviceCount(&nd));
        if (split_gpus > nd) {
            std::fprintf(stderr, "saguaro q36: --split-gpus %d, but %d GPU(s) are visible\n", split_gpus, nd);
            return 2;
        }
        for (int a = 0; a < split_gpus; ++a)
            for (int b = 0; b < split_gpus; ++b) {
                int ok = 0;
                if (a != b && cudaDeviceCanAccessPeer(&ok, a, b) == cudaSuccess && ok) {
                    CK(cudaSetDevice(a));
                    const cudaError_t pe = cudaDeviceEnablePeerAccess(b, 0);   // (copies go through the host without it)
                    if (m.peer.empty()) m.peer.assign((size_t) split_gpus, std::vector<char>((size_t) split_gpus, 0));
                    m.peer[(size_t) a][(size_t) b] = pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled;
                    (void) cudaGetLastError();
                }
            }
        CK(cudaSetDevice(0));
        m.n_split = split_gpus;
        m.split_layers = split_layers;
        m.split_ctx = ctx;
        m.split_kv_res = kv_resident;
        m.split_sess = std::max(1, batch);
        // (auto on a MoE split: 4096, plan_split's fit levels step it down to 2048, 1024, 512 where the experts would not fit;
        // the decoding slots beside a read keep their share of its time by Serve::read_share, not by a small chunk)
        m.split_chunk = chunk > 0 ? chunk : 4096;
        m.split_chunk_forced = chunk > 0;
        if (const char* cv = std::getenv("SAGUARO_Q36_CHUNK")) {
            m.split_chunk = std::max(256, std::min(8192, std::atoi(cv)));
            m.split_chunk_forced = true;
        }
    }
    try {
        if (!mtp_gguf.empty() && mtp_d == 0) mtp_d = 3;
        const bool want_mtp = mtp_d > 0;   // (--spec 0 keeps the block loaded: the same VRAM, chunk and slots as drafting)
        if (spec_n >= 0 && mtp_d > 0) mtp_d = spec_n;
        if (mtp_max_t > 0) mtp_d = std::min(mtp_d, mtp_max_t - 1);
        if (!load(model, m, err, want_mtp, mtp_gguf)) { std::fprintf(stderr, "saguaro q36: %s\n", err.c_str()); return 1; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "saguaro q36: %s\n", e.what());
        return 1;
    }
    if (m.q4) {
        if (vision)   // pictures: llama.cpp's qwen4exp rules (rows over the embedding, PLE image id, M-RoPE, pooled keys)
            std::fprintf(stderr, "saguaro q36: Qwen4: pictures on (ple.image_token_id %lld)\n", (long long) m.ple.img);
        for (const char* k : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"})
            if (const strata::MetaValue* v = m.file->meta().get(k); v && v->is_num()) g_extra_eos.push_back((int) v->u);
    }
    Engine E;
    E.use_graph = graph;
    const bool moe_split = m.n_split > 1 && !m.g.is_dense();
    if (chunk == 0 && moe_split) chunk = m.split_chunk;   // (the chunk the split was planned for: 4096 or its fit level)
    if (chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit (a prompt chunk streams every layer's
        // experts over PCIe once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        const size_t fr_raw = fr;   // before the packed Q8_0 copies count as given back
        // (the MTP block's experts can go to the CPU, the packed Q8_0 copies can be given back: see place_experts)
        size_t packed = 0;
        for (const auto& pk : m.packed) packed += std::get<2>(pk);
        fr += packed;
        // the K / V the expert placement keeps room for (Engine::init's rule; it grows into that room as conversations fill)
        const KvFmt kf = Engine::kv_layout(m, Engine::kv_int8(m), 0, -1);
        const double kv_one = (double) kf.cell + (m.q4 ? (double) kf.pool / (double) m.g.idx_block : 0.0);
        const char* hv = std::getenv("SAGUARO_Q36_KV_HOLD");
        const bool spill = m.q4 && kv_resident > 0 && kv_resident < ctx;   // (the ring and every cell's pooled key)
        const double hold = spill ? (double) kv_resident * (double) kf.cell + (double) ctx * kf.pool / (double) m.g.idx_block
                                  : kv_one * (double) (hv ? (int64_t) std::max<long long>(0, std::atoll(hv))
                                                          : Engine::kv_hold_default(m, ctx, tot, (uint64_t) kv_one, batch));
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve
        const double want = (double) experts + 1.1 * (1ull << 30) + hold;
        const bool fits = expert_slots <= 0 && (expert_vram < 0 ? want <= (double) fr
                                                               : (double) experts <= expert_vram * (double) (1ull << 30));
        chunk = fits ? 512 : 2048;
        const double GiB = (double) (1ull << 30);
        if (fits && expert_vram < 0) {
            // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512 3390, 1024
            // 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow by about 0.5 MiB per
            // token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches by 50 KB per cell and session.
            // With several slots the decoding ones keep their share of a long read's time (Serve::read_share) - the chunk
            // follows the VRAM there too (it was 1024 at most).
            // (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of buffers + K / V; the free room after init must still hold
            // every expert and the 0.77 GiB reserve, or place_experts gives the packed decode copies back - slower decode - or goes hybrid)
            const int ns = std::max(1, batch);
            // (the K / V the measurement above held: 8192 cells of 45056 B (fp32) and 5120 B of fp16 copies a cell; now the room
            // kept for the caches and the fp16 copies' cells - Qwen4: the selection's width only)
            const double kv_shared = 5120.0;
            const double k16c = m.q4 ? (double) std::min<long long>(ctx, m.g.idx_top_k + m.g.idx_block - 1) : (double) ctx;
            const double sess_extra = std::max(0.0, hold + k16c * kv_shared - 8192.0 * (45056.0 + kv_shared));
            const int cap = 4096;
            (void) ns;
            for (int c : {4096, 2048, 1024})
                if (c <= cap && (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * 1048576.0 + sess_extra <= (double) fr_raw) {   // (no give-back of the packed decode copies for a bigger chunk)
                    chunk = c;
                    break;
                }
        } else if (!fits) {
            // the hybrid mode: 2048 (a chunk streams every layer's experts over PCIe once); a small card, where the chunk's buffers
            // would take the slots' room, falls back to less
            const double fr_gib = (double) fr / GiB;
            chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (const char* cv = std::getenv("SAGUARO_Q36_CHUNK")) chunk = std::max(256, std::min(8192, std::atoi(cv)));   // force a chunk (512: the old default)
        if (std::getenv("SAGUARO_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "saguaro q36: chunk rule: free %.2f GiB (raw %.2f, with %.2f packed), main experts %.2f GiB, chunk %d\n",
                         fr / 1073741824.0, fr_raw / 1073741824.0, packed / 1073741824.0, experts / 1073741824.0, chunk);
    }
    std::vector<std::unique_ptr<Engine>> parts;
    if (m.n_split > 1) {
        // one engine per GPU over its layers (the first one also embeds, the last one runs the head); no graphs, one
        // conversation: the hand-over between GPUs is a peer copy of the residual per step
        auto first = [&](int d) {
            for (size_t l = 0; l < m.layer_dev.size(); ++l)
                if (m.layer_dev[l] == d) return (int64_t) l;
            return (int64_t) m.layer_dev.size();
        };
        E.lo = 0;
        E.hi = first(1);
        E.use_graph = false;
        if (!moe_split) {   // (a dense split: one conversation; a MoE split keeps its sessions on every GPU)
            if (batch > 1) std::fprintf(stderr, "saguaro q36: --split-gpus: --batch %d -> 1 (one conversation)\n", batch);
            batch = 0;
        }
        for (int d = 1; d < m.n_split; ++d) {
            CK(cudaSetDevice(d));
            parts.push_back(std::make_unique<Engine>());
            Engine& P = *parts.back();
            P.lo = first(d);
            P.hi = d + 1 < m.n_split ? first(d + 1) : -1;
            P.use_graph = false;
            P.kv_res = kv_resident;
            P.init(m, ctx, chunk, moe_split ? batch : 1, vision);
            P.reset();
            E.parts.push_back(&P);
            std::fprintf(stderr, "saguaro q36: GPU %d: layers %lld .. %lld%s\n", d, (long long) P.lo,
                         (long long) (P.hi < 0 ? m.g.n_layers : P.hi) - 1, P.hi < 0 ? " and the head" : "");
        }
        CK(cudaSetDevice(0));
        std::fprintf(stderr, "saguaro q36: GPU 0: the embedding, layers 0 .. %lld\n", (long long) E.hi - 1);
    }
    E.kv_res = kv_resident;
    E.init(m, ctx, chunk, batch, vision);
    if (m.split_att_small)   // (the split's fit: the attention scores buffer at 64 MB on every card)
        for (Engine* e : E.all_engines()) {
            CK(cudaSetDevice(e->dev));
            e->shrink_att((size_t) 16 << 20);
            vram().take("buffers: prompt attention (scores 64M floats + fp16 probabilities, split-K partials, fp16 K/V/Q)");
        }
    if (m.n_split > 1)
        for (Engine* e : E.all_engines()) {
            CK(cudaSetDevice(e->dev));
            e->split_alloc();
        }
    CK(cudaSetDevice(0));
    if (!(moe_split ? place_experts_split(m, E.all_engines(), expert_vram, cpu_threads, hybrid_rows, expert_slots, err)
                    : place_experts(m, E, expert_vram, cpu_threads, hybrid_rows, expert_slots, err))) {
        std::fprintf(stderr, "saguaro q36: %s\n", err.c_str());
        return 1;
    }
    for (Engine* e : E.all_engines()) {
        CK(cudaSetDevice(e->dev));
        vram().take("placement: experts (+ a hybrid card's buffers)");
    }
    CK(cudaSetDevice(0));
    struct Report {
        Engine& E;
        ~Report() {
            vram().report("at the end");
            if (E.verify_k) std::fprintf(stderr, "saguaro q36 VERIFY: %lld comparisons, %lld mismatches\n", E.v_calls, E.v_bad);
            if (E.verify_k)
                for (const auto& kv : E.v_by)
                    std::fprintf(stderr, "saguaro q36 VERIFY   %s: %lld mismatches\n", kv.first.c_str(), kv.second);
            if (!E.m->hybrid) return;
            long long gpu = 0, cpu = 0, swaps = 0;
            double cpu_ms = 0;
            for (Engine* e : E.all_engines()) {   // (a split: every GPU's layers)
                gpu += e->hy_gpu;
                cpu += e->hy_cpu;
                swaps += e->hy_swaps;
                cpu_ms += e->hy_cpu_ms;
            }
            const long long n = cpu + gpu;
            std::fprintf(stderr, "saguaro q36: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n", gpu, n, n ? 100.0 * gpu / n : 0.0, cpu, cpu_ms,
                         swaps);
        }
    } report{E};
    E.reset();
    E.mtp_d = m.has_mtp ? mtp_d : 0;
    if (draft_vocab < 0 && std::getenv("SAGUARO_Q36_DRAFT_VOCAB") != nullptr) draft_vocab = std::atoi(std::getenv("SAGUARO_Q36_DRAFT_VOCAB"));
    // Qwen4: the drafts pick among the first 65536 token ids by default (the head's first rows: a full-vocabulary Q6_K
    // draft head was 1.5 ms a draft on a T4; exact either way - a draft only proposes); --draft-vocab 0: the whole head
    if (draft_vocab < 0 && m.q4 && E.mtp_d > 0) draft_vocab = 65536;   // (4 T4: 1.41x at D=2 vs 1.39 at 32768, 1.34 whole)
    for (Engine* e : E.all_engines()) e->draft_n = std::max(0, draft_vocab);   // (a split: the last GPU drafts)
    if (E.mtp_d > 0 && draft_vocab > 0 && draft_vocab < m.g.n_vocab)
        std::fprintf(stderr, "saguaro q36: MTP drafts among the first %d token ids (--draft-vocab; 0: all %lld)\n", draft_vocab,
                     (long long) m.g.n_vocab);
    if (m.head_lo.d && E.parts.size() >= 1) {   // the head split: the GPU before the last helps the last one's head
        Engine& T = E.tail();
        Engine& H = E.parts.size() >= 2 ? *E.parts[E.parts.size() - 2] : E;
        T.head_split_init(H);
        CK(cudaSetDevice(E.dev));
    }
    if (moe_split && !m.hybrid && E.n_sess > 1) {
        // pipelined windows: up to one lane a GPU (SAGUARO_Q36_PIPE=n lanes, 0: off), each GPU's part of a lane's window a
        // graph (SAGUARO_Q36_PIPE_GRAPHS=0: eager)
        const char* v = std::getenv("SAGUARO_Q36_PIPE");
        // (4 T4, batch 4: with the head split 4 lanes of 1 1.37x, 2 of 2 1.34x; without it 2 of 2 1.35x, 4 of 1 1.20x - the
        // last GPU's head paced 4 lanes; batch 8 in 2 lanes of 4: 1.58x)
        const int dflt = m.head_lo.d ? 4 : 2;
        E.pipe_lanes = std::max(0, std::min(v && *v ? std::atoi(v) : std::min(dflt, m.n_split), E.n_sess));
        if (E.pipe_lanes == 1) E.pipe_lanes = 0;
        const char* pg = std::getenv("SAGUARO_Q36_PIPE_GRAPHS");
        const bool on = graph && !(pg && std::atoi(pg) == 0);
        for (Engine* e : E.all_engines()) e->pipe_graphs = on;
        if (E.pipe_lanes > 0) {
            E.pipe_init(E.pipe_lanes);
            std::fprintf(stderr, "saguaro q36: split: pipelined windows - up to %d conversations' windows in flight across the "
                         "GPUs%s\n", E.pipe_lanes, on ? ", each GPU's part a CUDA graph" : "");
        }
    }
    if (moe_split && graph && !m.hybrid) {   // SAGUARO_Q36_SPLIT_GRAPHS=1: each GPU's part of every window a graph
        // (off by default: one window at a time measured no gain - the host keeps ahead; the pipelined windows use them)
        const char* v = std::getenv("SAGUARO_Q36_SPLIT_GRAPHS");
        const bool on = v && std::atoi(v) != 0;
        for (Engine* e : E.all_engines()) e->split_graph = on;
        if (on) std::fprintf(stderr, "saguaro q36: split: each GPU's part of a decode / verify window as a CUDA graph\n");
    }
    if (moe_split && E.mtp_d > 0) {   // SAGUARO_Q36_SPLIT_DRAFT_GRAPH=0: the last GPU's chained draft step eager
        const char* v = std::getenv("SAGUARO_Q36_SPLIT_DRAFT_GRAPH");
        E.tail().draft_graph = E.tail().mtp_graph && !(v && std::atoi(v) == 0);
    }
    E.bmtp = (batch_mtp || (std::getenv("SAGUARO_BATCH_MTP") != nullptr && std::string(std::getenv("SAGUARO_BATCH_MTP")) != "0")) && E.n_sess > 1 && E.mtp_d > 0;
    if (batch_mtp && !E.bmtp) std::fprintf(stderr, "saguaro q36: --batch-mtp needs --batch N (2 or more) and --mtp N: ignored\n");
    if (m.q4) E.bmtp = false;   // (Qwen3.6's one-proposal batch windows; Qwen4 drafts in a batch by itself, below)
    if (m.q4 && E.mtp_d > 0 && E.n_sess > 1) {
        // up to SAGUARO_Q36_MTP_BATCH_MAX conversations decoding together draft (QFN's PIPED_MTP_MAX); 0: drafting alone only
        const char* v = std::getenv("SAGUARO_Q36_MTP_BATCH_MAX");
        E.spec_batch_max = std::max(0, std::min(Engine::kVerify / 2, v ? std::atoi(v) : 4));
    }
    if (m.q4 && E.mtp_d > 0) {
        char beside[160] = "";
        if (E.n_sess > 1 && E.spec_batch_max > 0)
            std::snprintf(beside, sizeof beside, "; in a batch while up to %d conversations decode (drafts per window by the "
                          "measured cost, %d rows a window at most)", E.spec_batch_max, Engine::kVerify);
        else if (E.n_sess > 1)
            std::snprintf(beside, sizeof beside, " while one conversation decodes alone (beside others: one token a step)");
        std::fprintf(stderr, "saguaro q36: Qwen4: MTP drafting on, %d drafts a step, greedy requests%s\n", E.mtp_d, beside);
    }
    // decode twins (a Qwen4 MoE split serving several conversations): per GPU an engine over the same layers and sessions with
    // decode-sized buffers, its own spill slots and a high-priority stream; the decoding slots run on them beside a prompt
    // read (Serve::beside_start), QFN's read-beside.  SAGUARO_Q36_READ_BESIDE=0: none (windows between the read's chunks)
    std::vector<std::unique_ptr<Engine>> twins;
    if (serve_mode && moe_split && m.q4 && !m.hybrid && E.n_sess > 1) {
        const char* bv = std::getenv("SAGUARO_Q36_READ_BESIDE");
        const char* why = bv && std::atoi(bv) == 0 ? "SAGUARO_Q36_READ_BESIDE=0" : nullptr;
        std::vector<size_t> fr0;
        for (Engine* e : E.all_engines()) {   // (after the placement: the twins never take an expert's room)
            CK(cudaSetDevice(e->dev));
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            fr0.push_back(fr);
            if (!why && fr < (size_t) e->kv_hold + ((size_t) 1 << 30)) why = "under 1 GiB of VRAM free beside the K/V room on a GPU";
        }
        if (why) {
            std::fprintf(stderr, "saguaro q36: decode beside a read: off (%s) - the slots decode between its chunks\n", why);
        } else {
            const char* gv = std::getenv("SAGUARO_Q36_BESIDE_GRAPHS");
            const bool tg = !(gv && std::atoi(gv) == 0);
            for (Engine* e : E.all_engines()) {
                CK(cudaSetDevice(e->dev));
                twins.push_back(std::make_unique<Engine>(*e));
                Engine& t = *twins.back();
                t.lo = e->lo;
                t.hi = e->hi;
                t.kv_res = e->kv_res;
                t.use_graph = false;
                t.init(m, ctx, Engine::kVerify, E.n_sess, vision, true);
                t.split_alloc();
                t.pipe_graphs = e->pipe_graphs && tg;
                t.split_graph = e->split_graph && tg;
                t.draft_n = e->draft_n;
                e->twin = &t;
            }
            Engine& T0 = *E.twin;
            for (Engine* P : E.parts) T0.parts.push_back(P->twin);
            if (E.tail().hs_help) T0.tail().head_split_init(*E.tail().hs_help->twin);   // (the head split, as E's)
            // SAGUARO_Q36_BESIDE_LANES: the twins' windows in flight (E's lanes by default; 1: one window at a time)
            const char* lv = std::getenv("SAGUARO_Q36_BESIDE_LANES");
            const int lanes = std::max(0, std::min(lv && *lv ? std::atoi(lv) : E.pipe_lanes, E.n_sess));
            if (lanes > 1) {
                CK(cudaSetDevice(T0.dev));
                T0.pipe_lanes = lanes;
                T0.pipe_init(T0.pipe_lanes);
            }
            double used_mib = 0;
            const std::vector<Engine*> es = E.all_engines();
            for (size_t k = 0; k < es.size(); ++k) {
                CK(cudaSetDevice(es[k]->dev));
                size_t fr = 0, tot = 0;
                CK(cudaMemGetInfo(&fr, &tot));
                used_mib = std::max(used_mib, ((double) fr0[k] - (double) fr) / 1048576.0);
                vram().take("decode twins (windows beside a read)");
            }
#if !defined(SAGUARO_USE_HIP) && !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
            const char* how = std::getenv("SAGUARO_Q36_BESIDE_PRIO") && std::getenv("SAGUARO_Q36_BESIDE_PRIO")[0] == '1' ? "high-priority streams" : "streams at the read's priority";
#else
            const char* how = "streams of their own";
#endif
            std::fprintf(stderr, "saguaro q36: decode beside a read: a decode twin on each GPU (%s, %d lanes, %s), %.0f MiB on "
                         "the fullest card\n", how, T0.pipe_lanes, T0.pipe_graphs ? "CUDA graphs" : "eager", used_mib);
        }
        CK(cudaSetDevice(0));
    }
    if (warm) E.warmup();
    if (vram().on) {
        for (Engine* e : E.all_engines()) {
            CK(cudaSetDevice(e->dev));
            vram().take("warmup: lazy allocations (graphs, MMQ, kernel modules, MTP seeds)");
        }
        CK(cudaSetDevice(0));
        vram().report("after load + warmup");
    }
    if (serve_mode) {
        if (const char* v = std::getenv("SAGUARO_PARK_MIB"); v != nullptr && *v != 0)
            saves.cache_mib = std::strcmp(v, "auto") == 0 ? -1 : std::max<int64_t>(0, std::atoll(v));
        if (const char* v = std::getenv("SAGUARO_PARK_FREE_MIB"); v != nullptr && *v != 0)
            saves.cache_min_free_mib = std::max<int64_t>(0, std::atoll(v));
        if (const char* v = std::getenv("SAGUARO_CACHE_MESSAGE_BOUNDARY")) saves.msg_point = std::atoi(v) != 0;
        if (const char* v = std::getenv("SAGUARO_Q36_TURN_POINT")) saves.turn_point = std::atoi(v) != 0;   // (0: no restore points)
        return serve(E, saves, model, mtp_gguf);
    }
    if (bench_batch > 1) {
        // --bench-batch N (--batch N): N sessions each read a prompt of bench_pp tokens (its own), then decode bench_tg
        // tokens together in one window per step (step_rows); then session 0 again alone, its greedy text compared
        const int nb = std::min(bench_batch, E.n_sess), P = std::max(bench_pp, 16), G = std::max(bench_tg, 8);
        if (nb < 2) { std::fprintf(stderr, "saguaro q36: --bench-batch needs --batch 2 or more\n"); return 2; }
        std::vector<std::vector<int32_t>> pr((size_t) nb), out((size_t) nb);
        std::mt19937 rng(4321);
        Engine::Row rows[Engine::kVerify];
        for (int s_ = 0; s_ < nb; ++s_) {
            for (int i = 0; i < P; ++i) pr[(size_t) s_].push_back((int32_t) (1000 + rng() % 150000u));
            E.select(s_);
            E.reset();
            E.process(pr[(size_t) s_].data(), P, [](int64_t) {});
            rows[s_] = {s_, E.greedy()};
            out[(size_t) s_].push_back(rows[s_].tok);
        }
        const auto t0 = Clock::now();
        for (int i = 1; i < G; ++i) {
            E.step_rows(rows, nb);
            for (int s_ = 0; s_ < nb; ++s_) {
                rows[s_].tok = E.rows_pick[s_];
                out[(size_t) s_].push_back(rows[s_].tok);
            }
        }
        const double ms = ms_since(t0);
        std::printf("bench batch %d: tg%d %.1f tok/s in all (%.1f a chat)\n", nb, G - 1, nb * (G - 1) / (ms / 1000.0),
                    (G - 1) / (ms / 1000.0));
        if (E.pipe_lanes > 1) {   // the same decode in pipelined lanes (each session read again): speed, host time, the text
            std::vector<std::vector<int32_t>> po((size_t) nb);
            for (int s_ = 0; s_ < nb; ++s_) {
                E.select(s_);
                E.reset();
                E.process(pr[(size_t) s_].data(), P, [](int64_t) {});
                po[(size_t) s_].push_back(E.greedy());
            }
            const int L = std::min(E.pipe_lanes, nb), per = (nb + L - 1) / L;
            std::deque<int> q;
            std::vector<int> made((size_t) L, 0);
            auto launch = [&](int ln) {
                Engine::Row rr[Engine::kVerify];
                int k = 0;
                for (int s_ = ln * per; s_ < std::min(nb, (ln + 1) * per); ++s_) rr[k++] = {s_, po[(size_t) s_].back()};
                E.launch_lane(ln, rr, k, false);
                q.push_back(ln);
            };
            E.pipe_launch_ms = E.pipe_wait_ms = 0;
            E.pipe_n = 0;
            const auto tp = Clock::now();
            for (int ln = 0; ln < L; ++ln) launch(ln);
            while (!q.empty()) {
                const int ln = q.front();
                q.pop_front();
                E.wait_lane(ln);
                int k = 0;
                for (int s_ = ln * per; s_ < std::min(nb, (ln + 1) * per); ++s_) po[(size_t) s_].push_back(E.lanes[(size_t) ln].o.out[k++]);
                E.lanes[(size_t) ln].slots.clear();
                if (++made[(size_t) ln] < G - 1) launch(ln);
            }
            const double pms = ms_since(tp);
            bool same = true;
            for (int s_ = 0; s_ < nb; ++s_) same = same && po[(size_t) s_] == out[(size_t) s_];
            std::printf("bench batch %d pipelined (%d lanes of %d): tg%d %.1f tok/s in all (%.2fx); host ms a window %.2f "
                        "launching, %.2f waiting; text %s\n", nb, L, per, G - 1, nb * (G - 1) / (pms / 1000.0), ms / pms,
                        E.pipe_launch_ms / std::max<long long>(1, E.pipe_n), E.pipe_wait_ms / std::max<long long>(1, E.pipe_n),
                        same ? "identical" : "DIFFERS");
        }
        E.select(0);
        E.reset();
        E.process(pr[0].data(), P, [](int64_t) {});
        std::vector<int32_t> solo{E.greedy()};
        while ((int) solo.size() < G) {
            const int32_t one = solo.back();
            E.process(&one, 1, [](int64_t) {});
            solo.push_back(E.greedy());
        }
        int same = 0;
        while (same < G && solo[(size_t) same] == out[0][(size_t) same]) ++same;
        std::printf("bench batch check: session 0 batched vs alone: %s (%d of %d tokens equal)\n",
                    same == G ? "identical" : "differs", same, G);
        for (int s_ = 0; s_ < nb; ++s_) {
            std::printf("batch gen %d:", s_);
            for (int t : out[(size_t) s_]) std::printf(" %d", t);
            std::printf("\n");
        }
        return 0;
    }
    if (bench_pp > 0 || bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            CK(cudaStreamSynchronize(E.st));
            const double pp_ms = ms_since(t0);
            for (Engine* P : E.all_engines()) P->prof_report(("pp rep " + std::to_string(rep)).c_str());
            CK(cudaSetDevice(E.dev));
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                        bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
            std::fflush(stdout);
        }
        return 0;
    }
    auto ids_arg = [](const std::string& v) {   // (@FILE: the ids from a file - a long prompt outgrows one argument)
        if (v.empty() || v[0] != '@') return v;
        std::ifstream in(v.substr(1));
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    tokens = ids_arg(tokens);
    force = ids_arg(force);
    const std::vector<int32_t> prompt = parse_ids(tokens.c_str()), forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "saguaro q36: --tokens, --serve or --bench-pp is required\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    if (!emb_file.empty()) {
        if (!vision) { std::fprintf(stderr, "saguaro q36: --emb needs --vision\n"); return 2; }
        ImgReq ir;
        const std::string ve = build_images(emb_file, prompt, m.g.n_embd, {}, ir);
        if (!ve.empty()) { std::fprintf(stderr, "saguaro q36: %s\n", ve.c_str()); return 2; }
        E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) prompt.size(), ir.delta);
        std::fprintf(stderr, "saguaro q36: %zu picture(s), %zu rows, text after them at cell + %d\n", ir.imgs.size(),
                     ir.rows.size() / (size_t) m.g.n_embd, (int) ir.delta);
    }
    // (tools/qwen4/kv_check.py reads it: what the conversation's K/V took and what the card has left)
    auto kv_report = [&E] {
        E.kv_check_report();
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        uint64_t kb = 0, hb = 0;   // (a split: every GPU's)
        for (Engine* e : E.all_engines()) {
            kb += e->kv_bytes();
            hb += e->kv_host_bytes();
        }
        std::fprintf(stderr, "saguaro q36: K/V backed %.3f GiB (%lld cells, %s), %.3f GiB of VRAM free at the end, host copy %.3f "
                     "GiB\n", (double) kb / (1 << 30), (long long) E.pos, E.kvf.q8 ? "int8" : "fp32",
                     (double) fr / (1 << 30), (double) hb / (1 << 30));
    };
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = E.greedy();
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if ((int) gen.size() >= n_gen) break;
            const int a = E.spec_step(nx, fix, E.spec_d(), drafts, picks);
            offered += (long long) drafts.size();
            accepted += a;
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) gen.push_back(drafts[(size_t) i]);
            nx = picks[a];
        }
        gen.resize((size_t) n_gen);
        std::printf("gen:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        std::fprintf(stderr, "saguaro q36: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%)\n", prompt.size(), pp_ms, gen.size(), ms_since(t1),
                     gen.size() / (ms_since(t1) / 1000.0), E.mtp_d, accepted, offered,
                     offered ? 100.0 * accepted / offered : 0.0);
        kv_report();
        return 0;
    }
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "saguaro q36: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    kv_report();
    return 0;
}
