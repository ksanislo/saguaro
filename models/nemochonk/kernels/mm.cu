// models/nemochonk/kernels/mm.cu - the matmul family, ONE source for CUDA (nvcc) and HIP (hipcc):
// plain FP32/FP64 math and wave32-safe shuffles through the hip_compat layer, no WMMA and no
// arch-specific feature - the same per-element body as the CPU backend (mm_body.inc), one thread per
// output element, the Q8_0 activation rounding one warp per 32-block.  The launch shapes are the
// correctness-first ones (N0): every thread reads its W row and the activation row straight from
// global (the activation row is small and shared by the row's outputs, so the loads hit cache);
// tensor-core tiles, dp4a and the amax hoist are the tuning passes (N0.11 and the family's N1).
//
// Pointer space: device pointers (the API copies nothing itself; the host-side tests that run under
// a GPU build need a device-memory harness first - REPORT's card checks).
#include "nemochonk/kernels/mm.hpp"

#include "mm_body.inc"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace nemochonk::kernels {
namespace {

constexpr int kThreads = 256;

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

__global__ void mm_round_el_kernel(const float* x, float* y, size_t n, int bf16) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) blockDim.x * gridDim.x;
    for (; i < n; i += stride) y[i] = bf16 ? nc_round_bf16(x[i]) : x[i];
}

/// One warp per 32-element block: the amax by a shuffle tree (the same value on every lane), then
/// the SIMD rounding (id = 127/amax, ties to even) - nc_q8_0_block's order, one block per warp.
__global__ void mm_round_q8_kernel(const float* x, float* y, size_t nblocks) {
    const size_t b = (size_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= nblocks) return;
    const float v = x[b * 32 + lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float dh = nc_f16_to_f32(nc_f32_to_f16(amax / 127.0f));
    const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    y[b * 32 + lane] = dh != 0.0f ? std::nearbyint(v * id) * dh : 0.0f;
}

/// One thread per (row, output): the dot with the activation rounding fused (mm_act_at), the W row
/// read at its stored width.
__global__ void mm_kernel(const char* W, int wtype, const float* x, float* y, int64_t n, int64_t out_dim,
                          int64_t in_dim, int64_t rb, int act) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    const int64_t r = gid / out_dim, o = gid % out_dim;
    y[gid] = mm_dot(W + o * rb, (MmWeight) wtype, x + r * in_dim, (size_t) in_dim, (MmAct) act);
}

__global__ void ffn_relu2_clamp_kernel(float* x, size_t n, float limit) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) blockDim.x * gridDim.x;
    for (; i < n; i += stride) x[i] = mm_relu2_clamp_f(x[i], limit);
}

}  // namespace

size_t mm_row_bytes(MmWeight w, size_t in) {
    switch (w) {
    case MmWeight::F32: return in * 4;
    case MmWeight::BF16: return in * 2;
    case MmWeight::Q8_0: return in / 32 * 34;
    }
    return 0;
}

void mm_round_act(const float* x, float* y, size_t rows, size_t in, MmAct act, void* stream) {
    const size_t n = rows * in;
    if (n == 0) return;
    if (act == MmAct::None) {
        if (x == y) return;
        mm_round_el_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
            x, y, n, 0);
    } else if (act == MmAct::BF16) {
        mm_round_el_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
            x, y, n, 1);
    } else {
        if (in % 32 != 0) return;   // the contract: Q8_0 needs whole blocks per row
        const size_t nblocks = n / 32, warps = kThreads / 32;
        mm_round_q8_kernel<<<(unsigned) ((nblocks + warps - 1) / warps), kThreads, 0, (cudaStream_t) stream>>>(
            x, y, nblocks);
    }
    // a null stream is the tree's synchronous convention (the caller reads y next)
    check("mm_round_act");
    sync("mm_round_act", stream);
}

void mm(const void* W, MmWeight w, const float* x, float* y, size_t rows, size_t out_dim, size_t in_dim,
        void* stream) {
    if (rows == 0 || out_dim == 0 || in_dim == 0) return;
    const MmAct act = mm_act_of(w);
    if (act == MmAct::Q8_0 && in_dim % 32 != 0) return;   // the contract: whole blocks per row
    const int64_t n = (int64_t) rows * (int64_t) out_dim;
    mm_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
        (const char*) W, (int) w, x, y, n, (int64_t) out_dim, (int64_t) in_dim,
        (int64_t) mm_row_bytes(w, in_dim), (int) act);
    check("mm");
    sync("mm", stream);
}

void ffn_relu2_clamp(float* x, size_t n, float limit, void* stream) {
    if (n == 0) return;
    ffn_relu2_clamp_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0,
                             (cudaStream_t) stream>>>(x, n, limit);
    check("ffn_relu2_clamp");
    sync("ffn_relu2_clamp", stream);
}

void ffn_dense(const void* Wup, MmWeight wup, const void* Wdown, MmWeight wdown, const float* x,
               float* scratch, float* y, size_t rows, size_t E, size_t H, void* stream) {
    mm(Wup, wup, x, scratch, rows, H, E, stream);
    ffn_relu2_clamp(scratch, rows * H, 16.0f, stream);
    mm(Wdown, wdown, scratch, y, rows, E, H, stream);
}

}  // namespace nemochonk::kernels