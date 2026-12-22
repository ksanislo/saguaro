// models/nemochonk/kernels/gdp.cu - the GDP kernels, ONE source for CUDA (nvcc) and HIP (hipcc): plain
// FP32, wave32-safe (32-thread blocks, __shfl_down_sync through the hip_compat layer on AMD), no WMMA and
// no arch-specific feature - the same body as the CPU backend (gdp_body.inc), one thread per (row, head, j)
// column of the state, no barrier anywhere in the recurrence (gdp.hpp's layout note).
//
// The launch shapes are the correctness-first ones (N0): the step kernel reads k / q / beta / decay
// straight from global (a warp's lanes share each address, so the loads broadcast; the state column and
// v are coalesced along j) - staging k / q in shared and tuning the block shapes is N0.11's gfx1201 pass.
#include "nemochonk/kernels/gdp.hpp"

#include "gdp_body.inc"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace nemochonk::kernels {
namespace {

constexpr int kStepThreads = 32;   ///< one warp per (row, head, j half): wave32 on every target

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// the null stream orders every launch already; a host sync after each call is a debugging aid (NEMOCHONK_SYNC=1)
void sync(const char* what, void* stream) {
    static const bool dbg = std::getenv("NEMOCHONK_SYNC") != nullptr;
    if (stream == nullptr && dbg) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

__global__ void gdp_conv_kernel(float* conv_state, const float* x, const float* kW, float* out,
                                int64_t rows, int64_t C, int64_t dc) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * C) return;
    const int64_t row = gid / C, c = gid % C;
    float* st = conv_state + row * (dc - 1) * C + c;
    out[gid] = gdp_conv_elem(st, C, kW + c * dc, x[gid], dc);
}

__global__ void gdp_silu_kernel(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = gdp_silu_f(x[i]);
}

/// One warp per row: the double sum of squares (ref.py's f64 l2) by a shuffle tree, then the scale.
__global__ void gdp_l2_kernel(float* x, int64_t cols, double eps) {
    const int64_t row = blockIdx.x;
    float* p = x + row * cols;
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) acc += (double) p[i] * (double) p[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const double den = sqrt(ssum + eps);
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) p[i] = (float) ((double) p[i] / den);
}

__global__ void gdp_beta_gate_kernel(float* beta, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) beta[i] = gdp_sigmoid_f(beta[i]);
}

__global__ void gdp_decay_prep_kernel(float* gg, const float* raw, const float* dt_bias, const float* a_log,
                                      int64_t n, int64_t h, float lo, int has_floor) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gdp_softplus_f(raw[i] + dt_bias[i % h]) * a_log[i % h];
    if (has_floor) g = fminf(fmaxf(g, lo), 0.0f);
    gg[i] = g;
}

/// One (row, head, j) column per thread; grid (rows * h, ceil(v / 32)), one warp along j.
__global__ void gdp_step_kernel(float* state, const float* q, const float* k, const float* vbuf,
                                const float* decay, const float* beta, float* o, int64_t d, int64_t h,
                                int64_t v, int64_t r, float qdiv, int64_t rows, float* ckpt,
                                int64_t slot0) {
    const int64_t bx = blockIdx.x;
    const int64_t row = bx / h, hh = bx % h;
    const int64_t j = (int64_t) blockIdx.y * kStepThreads + threadIdx.x;
    if (j >= v) return;
    const int64_t S = d * h * v;
    float* col = state + row * S + hh * v + j;
    const float* k_base = k + row * r * h * d + hh * d;
    const float* v_base = vbuf + row * r * h * v + hh * v + j;
    const float* beta_base = beta + row * r * h + hh;
    const float* q_base = q + row * h * d + hh * d;
    float* ck = nullptr;
    int64_t ck_stride = 0;
    if (ckpt != nullptr) {
        ck = ckpt + (slot0 + 1) * rows * S + row * S + hh * v + j;
        ck_stride = rows * S;
    }
    gdp_step_col(col, h * v, k_base, h * d, v_base, h * v, beta_base, h, q_base,
                 o + row * h * v + hh * v + j, d, r, gdp_decay_f(decay[row * h + hh]), qdiv, ck,
                 ck_stride);
}

/// One warp per (row, head): the gated norm over that head's v values; norm_w is (h, v), so the head's
/// weight row is norm_w + (blockIdx.x % h) * v.
__global__ void gdp_out_norm_kernel(const float* core, const float* gate, const float* norm_w, float* y,
                                    int64_t h, int64_t v, float eps) {
    const int64_t bx = blockIdx.x;
    const float* c = core + (size_t) bx * v;
    const float* g = gate + (size_t) bx * v;
    float* yp = y + (size_t) bx * v;
    double acc = 0.0;
    for (int64_t j = threadIdx.x; j < v; j += blockDim.x) {
        const float z = gdp_z_elem(c[j], g[j]);
        acc += (double) z * (double) z;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float mean = (float) (ssum / (double) v);
    const float inv = 1.0f / sqrtf(mean + eps);
    const float* w = norm_w + (size_t) (bx % h) * v;
    for (int64_t j = threadIdx.x; j < v; j += blockDim.x) yp[j] = gdp_norm_elem(gdp_z_elem(c[j], g[j]), inv, w[j]);
}

}  // namespace

void gdp_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t rows,
                   int64_t channels, int64_t d_conv, void* stream) {
    if (rows <= 0 || channels <= 0 || d_conv < 2) return;
    const int64_t n = rows * channels;
    const int blocks = (int) ((n + 255) / 256);
    gdp_conv_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(conv_state, x, kW, out, rows, channels,
                                                               d_conv);
    check("gdp_conv_step");
    sync("gdp_conv_step", stream);
}

void gdp_silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = (int) ((n + 255) / 256);
    gdp_silu_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, n);
    check("gdp_silu_inplace");
    sync("gdp_silu_inplace", stream);
}

void gdp_l2_norm(float* x, int64_t rows, int64_t cols, double eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    gdp_l2_kernel<<<(unsigned) rows, 32, 0, (cudaStream_t) stream>>>(x, cols, eps);
    check("gdp_l2_norm");
    sync("gdp_l2_norm", stream);
}

void gdp_beta_gate(float* beta, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = (int) ((n + 255) / 256);
    gdp_beta_gate_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(beta, n);
    check("gdp_beta_gate");
    sync("gdp_beta_gate", stream);
}

void gdp_decay_prep(float* gg, const float* raw, const float* dt_bias, const float* a_log, int64_t rows,
                    int64_t h, double lo, bool has_floor, void* stream) {
    if (rows <= 0 || h <= 0) return;
    const int64_t n = rows * h;
    const int blocks = (int) ((n + 255) / 256);
    gdp_decay_prep_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        gg, raw, dt_bias, a_log, n, h, (float) lo, has_floor ? 1 : 0);
    check("gdp_decay_prep");
    sync("gdp_decay_prep", stream);
}

void gdp_step(float* state, const float* q, const float* k, const float* v, const float* decay,
              const float* beta, float* o, const GdpShapes& s, int64_t rows, float* ckpt, int64_t slot0,
              void* stream) {
    if (rows <= 0 || s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return;
    if (ckpt != nullptr && slot0 < 0) return;
    const float qdiv = (float) std::sqrt((double) s.d);
    const dim3 grid((unsigned) (rows * s.h), (unsigned) ((s.v + kStepThreads - 1) / kStepThreads));
    gdp_step_kernel<<<grid, kStepThreads, 0, (cudaStream_t) stream>>>(state, q, k, v, decay, beta, o,
                                                                      s.d, s.h, s.v, s.r, qdiv, rows,
                                                                      ckpt, slot0);
    check("gdp_step");
    sync("gdp_step", stream);
}

void gdp_ckpt_save(float* dst, const float* state, int64_t rows, const GdpShapes& s, void* stream) {
    if (rows <= 0) return;
    const size_t bytes = (size_t) rows * (size_t) gdp_state_elems(s) * sizeof(float);
    cudaMemcpyAsync(dst, state, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    check("gdp_ckpt_save");
    sync("gdp_ckpt_save", stream);
}

void gdp_ckpt_restore(float* state, const float* ckpt, int64_t rows, const GdpShapes& s, void* stream) {
    gdp_ckpt_save(state, ckpt, rows, s, stream);
}

void gdp_rollback(float* state, const float* ckpts, int64_t updates, int64_t rows, const GdpShapes& s,
                  void* stream) {
    if (updates < 0 || rows <= 0) return;
    const size_t slot = (size_t) rows * (size_t) gdp_state_elems(s) * sizeof(float);
    cudaMemcpyAsync(state, ckpts + (size_t) updates * (size_t) rows * (size_t) gdp_state_elems(s), slot,
                    cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    check("gdp_rollback");
    sync("gdp_rollback", stream);
}

void gdp_out_norm(const float* core, const float* gate, const float* norm_w, float* y, int64_t rows,
                  const GdpShapes& s, float eps, void* stream) {
    if (rows <= 0 || s.h <= 0 || s.v <= 0) return;
    gdp_out_norm_kernel<<<(unsigned) (rows * s.h), 32, 0, (cudaStream_t) stream>>>(core, gate, norm_w,
                                                                                   y, s.h, s.v, eps);
    check("gdp_out_norm");
    sync("gdp_out_norm", stream);
}

}  // namespace nemochonk::kernels