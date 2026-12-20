// models/glimmer/kernels/linear.cu - the linear layers' CUDA / HIP backend: ONE source for nvcc (sm_75+)
// and hipcc (wave32), running the same per-element body as the CPU backend (linear_body.inc): the block
// decodes, the q8_1 quantise (its butterfly sum included) and the element ops are the body's GL_DEVICE
// functions, so a block's bits and an element's op order are the same on every backend.  What is per
// backend is the launch shape and the reductions: a norm's sum of squares reduces by a warp shuffle tree
// (nemochonk's gdp kernels' pattern - 32-thread blocks, wave32 on every target), and a GEMV output is one
// thread that accumulates its dot in double in element order like the CPU reference, dequantising its
// weight row block by block into a 256-element stack scratch.  That is the correctness-first shape (N0's
// precedent); the MMQ / registry pass for the reads and any shared-memory weight staging is a later job.
//
// Pointer space: device pointers for every entry, EXCEPT embd_norm, which dequantises the embedding row
// on the HOST by design (linear.hpp's note, the plan's "Q4_K row dequant on the host") and so takes host
// pointers here exactly as on the CPU backend - and runs no kernel at all.
#include "linear.hpp"

#include "linear_body.inc"

#include <cuda_runtime.h>

#include "maya/kernels/dp4a.hpp"   // sm_60: __dp4a -> the vmad fallback (the plan keeps sm_60 on q8_1, but the
                                   // source still compiles for it; sm_61+ and HIP take nothing from it)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace glimmer::kernels {
namespace {

constexpr int64_t kThreads = 256;   ///< one thread per output element of the elementwise / GEMV kernels

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void sync(const char* what, void* stream) {
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void require(int type, int64_t n_in) {
    if (!supported(type))
        throw std::runtime_error("glimmer::kernels: unsupported ggml type " + std::to_string(type));
    if (n_in < min_n_in(type))
        throw std::runtime_error("glimmer::kernels: n_in " + std::to_string(n_in) + " below type " +
                                 std::to_string(type) + "'s minimum " + std::to_string(min_n_in(type)));
    if (n_in % 32 != 0)
        throw std::runtime_error("glimmer::kernels: n_in " + std::to_string(n_in) + " is not a multiple of 32");
}

// ---- the dots.  One weight row against one activation row, the CPU backend's accumulation order: the
// f32 products added in double in element order, rounded once to f32.  The weight dequantises block by
// block into a 256-element stack scratch (the largest GGUF block); the element types run through the same
// scratch in 256-element chunks.  A block's decode is the body's, so the products are the CPU's products.

__device__ double dot_f32_act(int type, const uint8_t* w, int64_t n_in, const float* xr) {
    double s = 0.0;
    float sc[256];
    if (type == 0 || type == 1) {
        for (int64_t k = 0; k < n_in; k += 256) {
            const int64_t m = n_in - k < 256 ? n_in - k : 256;
            if (type == 0)
                detail::dequant_f32(w + 4 * k, sc, m);
            else
                detail::dequant_f16(w + 2 * k, sc, m);
            for (int64_t j = 0; j < m; ++j) s += (double) sc[j] * (double) xr[k + j];
        }
        return s;
    }
    const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
    for (int64_t k = 0; k < n_in; k += be) {
        detail::dequant_block(type, w + (k / be) * (size_t) bb, sc);
        for (int64_t j = 0; j < be; ++j) s += (double) sc[j] * (double) xr[k + j];
    }
    return s;
}

__device__ double dot_q81_act(int type, const uint8_t* w, int64_t n_in, const uint8_t* xq_row) {
    double s = 0.0;
    float sc[256], xa[32];
    const detail::Q81Block* col = (const detail::Q81Block*) xq_row;
    if (type == 0 || type == 1) {
        for (int64_t b = 0; b < n_in / 32; ++b) {
            detail::q81_expand(col + b, xa);
            if (type == 0)
                detail::dequant_f32(w + 128 * b, sc, 32);
            else
                detail::dequant_f16(w + 64 * b, sc, 32);
            for (int j = 0; j < 32; ++j) s += (double) sc[j] * (double) xa[j];
        }
        return s;
    }
    const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
    for (int64_t k = 0; k < n_in; k += be) {
        detail::dequant_block(type, w + (k / be) * (size_t) bb, sc);
        for (int64_t j = 0; j < be; j += 32) {
            detail::q81_expand(col + (k + j) / 32, xa);
            for (int l = 0; l < 32; ++l) s += (double) sc[j + l] * (double) xa[l];
        }
    }
    return s;
}

// The per-token INT8 activation's dot (GL0.10), the CPU backend's two paths.  The integer types walk the
// weight blocks with the body's act_dot_block - the exact int32 code products and dp4a_mmq.hpp's fmaf
// combine per sub-block - in the same ascending order, so the sum is the CPU's bit for bit (the code
// products are order-free exact ints; the combine's order is the body's).  The other types dequantise the
// weight chunk and expand the activation (code * scale) into a 256-element scratch, accumulating in double
// in ascending element order - the CPU's dequant path, chunked so the order is unchanged.
__device__ float dot_act_i8(int type, const uint8_t* w, int64_t n_in, const uint8_t* xq_row) {
    const int8_t* aq = (const int8_t*) xq_row;
    const float d_row = detail::act_i8_read_scale(xq_row + n_in);
    if (act_int8_types(type)) {
        const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
        float acc = 0.0f;
        for (int64_t k = 0; k < n_in; k += be)
            detail::act_dot_block(type, w + (k / be) * (size_t) bb, aq + k, d_row, acc);
        return acc;
    }
    double s = 0.0;
    float sc[256], xa[256];
    if (type == 0 || type == 1) {
        for (int64_t k = 0; k < n_in; k += 256) {
            const int64_t m = n_in - k < 256 ? n_in - k : 256;
            if (type == 0)
                detail::dequant_f32(w + 4 * k, sc, m);
            else
                detail::dequant_f16(w + 2 * k, sc, m);
            detail::act_i8_expand(aq + k, d_row, xa, m);
            for (int64_t j = 0; j < m; ++j) s += (double) sc[j] * (double) xa[j];
        }
        return (float) s;
    }
    const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
    for (int64_t k = 0; k < n_in; k += be) {
        detail::dequant_block(type, w + (k / be) * (size_t) bb, sc);
        detail::act_i8_expand(aq + k, d_row, xa, be);
        for (int64_t j = 0; j < be; ++j) s += (double) sc[j] * (double) xa[j];
    }
    return (float) s;
}

// ---- the kernels.

/// One thread per (row, 32-value block): the body's quantise, so a block's scale, codes and butterfly
/// sum are the CPU backend's bits.
__global__ void quantize_q81_kernel(const float* x, uint8_t* xq, int64_t n_in, int64_t rows) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nb = n_in / 32;
    if (gid >= rows * nb) return;
    const int64_t r = gid / nb, b = gid % nb;
    detail::quantize_q81_block(x + (size_t) r * (size_t) n_in + b * 32,
                               (detail::Q81Block*) (xq + (size_t) r * (size_t) nb * 36) + b);
}

/// One thread per (row, output): the whole weight row's dot in this thread's order (dot_f32_act).
__global__ void gemv_kernel(int type, const uint8_t* w, const float* x, float* y, int64_t n_in,
                            int64_t n_out, int64_t rows, int64_t wrow_bytes) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * n_out) return;
    const int64_t r = gid / n_out, o = gid % n_out;
    const double s = dot_f32_act(type, w + (size_t) o * (size_t) wrow_bytes, n_in,
                                 x + (size_t) r * (size_t) n_in);
    y[(size_t) r * (size_t) n_out + (size_t) o] = (float) s;
}

/// One thread per (row, output), the q8_1 activation's dot (dot_q81_act).
__global__ void gemv_q_kernel(int type, const uint8_t* w, const uint8_t* xq, float* y, int64_t n_in,
                              int64_t n_out, int64_t rows, int64_t wrow_bytes, int64_t xq_row_bytes) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * n_out) return;
    const int64_t r = gid / n_out, o = gid % n_out;
    const double s = dot_q81_act(type, w + (size_t) o * (size_t) wrow_bytes, n_in,
                                 xq + (size_t) r * (size_t) xq_row_bytes);
    y[(size_t) r * (size_t) n_out + (size_t) o] = (float) s;
}

/// One warp per row: the per-token INT8 quantise (GL0.10).  The amax reduces by a shuffle tree - max is
/// exact and order-free, so the warp's amax is the CPU serial loop's bit for bit - then every lane quantises
/// its strided values with the body's per-element rule (the f32 scale amax / 127, the codes dividing it in
/// double, rint-even, clamped), and lane 0 writes the row's scale.  The all-zero row's scale is 0 and its
/// codes 0, as on the CPU.
__global__ void quantize_act_i8_kernel(const float* x, uint8_t* xq, int64_t n_in, int64_t rows) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    const float* src = x + (size_t) row * (size_t) n_in;
    uint8_t* dst = xq + (size_t) row * (size_t) act_i8_row_bytes(n_in);
    int8_t* codes = (int8_t*) dst;
    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < n_in; i += 32) amax = fmaxf(amax, fabsf(src[i]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d32 = detail::act_i8_scale(amax);
    if (d32 == 0.0f) {
        for (int64_t i = threadIdx.x; i < n_in; i += 32) codes[i] = 0;
    } else {
        for (int64_t i = threadIdx.x; i < n_in; i += 32) {
            int q = detail::rint_even_i((double) src[i] / (double) d32);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            codes[i] = (int8_t) q;
        }
    }
    if (threadIdx.x == 0) detail::act_i8_write_scale(dst + n_in, d32);
}

/// One thread per (row, output): the per-token INT8 activation's dot (dot_act_i8), the whole weight row in
/// this thread's order.  This is the bit-exact MMQ the plan's GEMV / MMQ variants rest on: gemv_q_i8 (the
/// decode reads) and mmq_i8 (the batch reads) both run it, the row tiling being the launch's.  The
/// tensor-core forms the plan names for the wider reads - sm_75 IMMA, HIP iu8 WMMA - are the accelerated
/// variants a card check must validate before the engine selects them; this is the path they must agree with.
__global__ void mmv_q_i8_kernel(int type, const uint8_t* w, const uint8_t* xq, float* y, int64_t n_in,
                                int64_t n_out, int64_t rows, int64_t wrow_bytes,
                                int64_t xq_row_bytes) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * n_out) return;
    const int64_t r = gid / n_out, o = gid % n_out;
    const float v = dot_act_i8(type, w + (size_t) o * (size_t) wrow_bytes, n_in,
                               xq + (size_t) r * (size_t) xq_row_bytes);
    y[(size_t) r * (size_t) n_out + (size_t) o] = v;
}

/// One warp per row: the double sum of f32 squares by a shuffle tree, then the scale and (x * scale) * w -
/// ggml-cpu's per-element op order, the reduction's add order per this backend (linear.hpp's numerics
/// note).  w null is the weightless norm.
__global__ void rms_norm_kernel(const float* x, const float* w, float eps, int64_t n, float* y) {
    const int64_t row = blockIdx.x;
    const float* p = x + (size_t) row * (size_t) n;
    float* o = y + (size_t) row * (size_t) n;
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) acc += (double) p[i] * (double) p[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float scale = detail::rms_scale(detail::rms_mean(ssum, n), eps);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x)
        o[i] = detail::rms_elem(p[i], scale, w ? w[i] : 1.0f);
}

/// One warp per row, the whole sandwich: the post-norm of y into the dynamic shared pa (n floats), the
/// residual into res_out, the pre-norm of the residual into pre, and - when quant - the q8_1 of pre.  The
/// quantise reads the body's block quantise, so its bits are the CPU backend's given the same pre.
__global__ void sandwich_kernel(const float* y, const float* xin, const float* post_w, const float* pre_w,
                                float eps_post, float eps, float* res_out, float* pre, uint8_t* preq,
                                int64_t n, int quant) {
    extern __shared__ float pa[];   // (n floats; the launch sizes it)
    const int64_t row = blockIdx.x;
    const float* yr = y + (size_t) row * (size_t) n;
    const float* xr = xin + (size_t) row * (size_t) n;
    float* rr = res_out + (size_t) row * (size_t) n;
    float* pr = pre + (size_t) row * (size_t) n;

    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) acc += (double) yr[i] * (double) yr[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ss[2];
    if (threadIdx.x == 0) ss[0] = acc;
    __syncthreads();
    const float sc1 = detail::rms_scale(detail::rms_mean(ss[0], n), eps_post);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) pa[i] = detail::rms_elem(yr[i], sc1, post_w[i]);
    __syncthreads();
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) rr[i] = pa[i] + xr[i];

    acc = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) acc += (double) rr[i] * (double) rr[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (threadIdx.x == 0) ss[1] = acc;
    __syncthreads();
    const float sc2 = detail::rms_scale(detail::rms_mean(ss[1], n), eps);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) pr[i] = detail::rms_elem(rr[i], sc2, pre_w[i]);
    __syncthreads();

    if (quant) {
        const int64_t nb = n / 32;
        detail::Q81Block* out = (detail::Q81Block*) preq;
        for (int64_t b = threadIdx.x; b < nb; b += blockDim.x)
            detail::quantize_q81_block(pr + b * 32, out + (size_t) row * (size_t) nb + b);
    }
}

__global__ void silu_mul_kernel(const float* gate, const float* up, float* act, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) act[i] = detail::silu_f(gate[i]) * up[i];
}

/// rows 1..16 (decode, verify) go in one launch; the reads (more rows) chunk into launches of at most 8
/// rows, linear.hpp's note.
int64_t row_chunk(int64_t rows) { return rows <= 16 ? rows : 8; }

}  // namespace

void quantize_q8_1(const float* x, void* xq, int64_t n_in, int64_t rows, void* stream) {
    if (rows <= 0 || n_in <= 0 || n_in % 32 != 0) return;
    const int64_t n = rows * (n_in / 32);
    const int blocks = (int) ((n + kThreads - 1) / kThreads);
    quantize_q81_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(x, (uint8_t*) xq, n_in,
                                                                              rows);
    check("glimmer::kernels::quantize_q8_1");
    sync("glimmer::kernels::quantize_q8_1", stream);
}

void gemv(int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t rows,
          void* stream) {
    require(type, n_in);
    if (rows <= 0) return;
    const int64_t wr = (int64_t) weight_bytes(type, n_in, 1);
    for (int64_t r0 = 0; r0 < rows; r0 += row_chunk(rows)) {
        const int64_t rc = rows - r0 < row_chunk(rows) ? rows - r0 : row_chunk(rows);
        const int64_t n = rc * n_out;
        const int blocks = (int) ((n + kThreads - 1) / kThreads);
        gemv_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
            type, (const uint8_t*) w, x + (size_t) r0 * (size_t) n_in, y + (size_t) r0 * (size_t) n_out,
            n_in, n_out, rc, wr);
        check("glimmer::kernels::gemv");
        sync("glimmer::kernels::gemv", stream);
    }
}

void gemv_q(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t rows,
            void* stream) {
    require(type, n_in);
    if (rows <= 0) return;
    const int64_t wr = (int64_t) weight_bytes(type, n_in, 1);
    const int64_t xr = (int64_t) q8_1_row_bytes(n_in);
    for (int64_t r0 = 0; r0 < rows; r0 += row_chunk(rows)) {
        const int64_t rc = rows - r0 < row_chunk(rows) ? rows - r0 : row_chunk(rows);
        const int64_t n = rc * n_out;
        const int blocks = (int) ((n + kThreads - 1) / kThreads);
        gemv_q_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
            type, (const uint8_t*) w, (const uint8_t*) xq + (size_t) r0 * (size_t) xr,
            y + (size_t) r0 * (size_t) n_out, n_in, n_out, rc, wr, xr);
        check("glimmer::kernels::gemv_q");
        sync("glimmer::kernels::gemv_q", stream);
    }
}

// The fusion is the composition, as on the CPU backend: the activation quantised once, all four reading
// that one buffer.  (The bitwise fused-vs-unfused check in tests/linear_test.cpp holds here too, the
// entries being the same launches in the same order.)
void qkv_gate(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
              const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v, int64_t n_in,
              int64_t n_q, int64_t n_gate, int64_t n_k, int64_t n_v, int64_t rows, void* stream) {
    require(type, n_in);
    quantize_q8_1(x, xq, n_in, rows, stream);
    gemv_q(type, wq, xq, y_q, n_in, n_q, rows, stream);
    gemv_q(type, w_gate, xq, y_gate, n_in, n_gate, rows, stream);
    gemv_q(type, wk, xq, y_k, n_in, n_k, rows, stream);
    gemv_q(type, wv, xq, y_v, n_in, n_v, rows, stream);
}

void silu_mul(const float* gate, const float* up, float* act, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = (int) ((n + kThreads - 1) / kThreads);
    silu_mul_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(gate, up, act, n);
    check("glimmer::kernels::silu_mul");
    sync("glimmer::kernels::silu_mul", stream);
}

void swiglu(const float* gate, const float* up, float* act, void* actq, int64_t n, int64_t rows,
            void* stream) {
    silu_mul(gate, up, act, rows * n, stream);
    if (actq != nullptr) quantize_q8_1(act, actq, n, rows, stream);
}

void rms_norm(const float* x, const float* w, float eps, int64_t n, int64_t rows, float* y,
              void* stream) {
    if (rows <= 0 || n <= 0) return;
    rms_norm_kernel<<<(unsigned) rows, 32, 0, (cudaStream_t) stream>>>(x, w, eps, n, y);
    check("glimmer::kernels::rms_norm");
    sync("glimmer::kernels::rms_norm", stream);
}

void sandwich(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
              float eps, float* res_out, float* pre, void* preq, int64_t n, int64_t rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    // the quantise needs n a multiple of 32, as quantize_q8_1's own guard has it
    const int quant = preq != nullptr && n % 32 == 0 ? 1 : 0;
    sandwich_kernel<<<(unsigned) rows, 32, (size_t) n * sizeof(float), (cudaStream_t) stream>>>(
        y, xin, post_w, pre_w, eps_post, eps, res_out, pre, (uint8_t*) preq, n, quant);
    check("glimmer::kernels::sandwich");
    sync("glimmer::kernels::sandwich", stream);
}

// The embedding read is the CPU backend's, verbatim: the row dequantised on the host, then the weightless
// RMS-norm fused into it - no kernel, host pointers on every backend (linear.hpp's note).
void embd_norm(int type, const void* w, const std::int32_t* tokens, float eps, int64_t n_embd,
               int64_t n_tokens, float* out, void* stream) {
    (void) stream;
    require(type, n_embd);
    if (n_tokens <= 0) return;
    const std::size_t wr = weight_bytes(type, n_embd, 1);
    std::vector<float> row((size_t) n_embd);
    const uint8_t* wp = (const uint8_t*) w;
    for (int64_t t = 0; t < n_tokens; ++t) {
        detail::dequant_row(type, wp + (size_t) tokens[t] * wr, row.data(), n_embd);
        double ss = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) ss += (double) row[i] * (double) row[i];
        const float scale = detail::rms_scale(detail::rms_mean(ss, n_embd), eps);
        float* o = out + (size_t) t * (size_t) n_embd;
        for (int64_t i = 0; i < n_embd; ++i) o[i] = detail::rms_elem(row[i], scale, 1.0f);
    }
}

// ---- GL0.10: the per-token INT8 activation entries.  The quantise is the warp kernel above (bit-exact to
// the CPU's rows); gemv_q_i8 / mmq_i8 run mmv_q_i8_kernel (the bit-exact dot, dot_act_i8); the three fused
// entries are the compositions - as gl0-4's qkv_gate / swiglu / sandwich are - over those two, so a fused
// result is bit for bit the composition's.

void quantize_act_i8(const float* x, void* xq, int64_t n_in, int64_t rows, void* stream) {
    if (rows <= 0 || n_in <= 0 || n_in % 32 != 0) return;
    quantize_act_i8_kernel<<<(unsigned) rows, 32, 0, (cudaStream_t) stream>>>(x, (uint8_t*) xq, n_in, rows);
    check("glimmer::kernels::quantize_act_i8");
    sync("glimmer::kernels::quantize_act_i8", stream);
}

void gemv_q_i8(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out,
               int64_t rows, void* stream) {
    require(type, n_in);
    if (rows <= 0) return;
    const int64_t wr = (int64_t) weight_bytes(type, n_in, 1);
    const int64_t xr = (int64_t) act_i8_row_bytes(n_in);
    for (int64_t r0 = 0; r0 < rows; r0 += row_chunk(rows)) {
        const int64_t rc = rows - r0 < row_chunk(rows) ? rows - r0 : row_chunk(rows);
        const int64_t n = rc * n_out;
        const int blocks = (int) ((n + kThreads - 1) / kThreads);
        mmv_q_i8_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
            type, (const uint8_t*) w, (const uint8_t*) xq + (size_t) r0 * (size_t) xr,
            y + (size_t) r0 * (size_t) n_out, n_in, n_out, rc, wr, xr);
        check("glimmer::kernels::gemv_q_i8");
        sync("glimmer::kernels::gemv_q_i8", stream);
    }
}

void mmq_i8(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out,
            int64_t rows, void* stream) {
    // The bit-exact form: the same kernel gemv_q_i8 runs (the CPU's mmq_i8 is gemv_q_i8's too).  The
    // tensor-core accelerated MMQ for the wide reads slots in here once a card check has validated it.
    gemv_q_i8(type, w, xq, y, n_in, n_out, rows, stream);
}

void qkv_gate_i8(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
                 const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v, int64_t n_in,
                 int64_t n_q, int64_t n_gate, int64_t n_k, int64_t n_v, int64_t rows, void* stream) {
    require(type, n_in);
    quantize_act_i8(x, xq, n_in, rows, stream);
    gemv_q_i8(type, wq, xq, y_q, n_in, n_q, rows, stream);
    gemv_q_i8(type, w_gate, xq, y_gate, n_in, n_gate, rows, stream);
    gemv_q_i8(type, wk, xq, y_k, n_in, n_k, rows, stream);
    gemv_q_i8(type, wv, xq, y_v, n_in, n_v, rows, stream);
}

void swiglu_i8(const float* gate, const float* up, float* act, void* actq, int64_t n,
               int64_t rows, void* stream) {
    silu_mul(gate, up, act, rows * n, stream);
    if (actq != nullptr) quantize_act_i8(act, actq, n, rows, stream);
}

void sandwich_i8(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
                 float eps, float* res_out, float* pre, void* preq, int64_t n, int64_t rows, void* stream) {
    // gl0-4's sandwich for the norms and the residual (preq null: it computes pre, quantises nothing), then
    // the per-token quantise of pre.  post_w / pre_w are the weighted norms' weights and are required - as
    // gl0-4's sandwich_kernel has it, a null there is a device deref (the review's C1, the manager's to fix).
    sandwich(y, xin, post_w, pre_w, eps_post, eps, res_out, pre, nullptr, n, rows, stream);
    if (preq != nullptr) quantize_act_i8(pre, preq, n, rows, stream);
}

}  // namespace glimmer::kernels