// include/saguaro/kernels/wide_gemv.cuh - y = W x for float matrices (BF16 or F32) held as the model file has them, one
// source for CUDA (sm_61+) and HIP (wave32).  Included by the .cu file that launches it: Glimmer's drafter and
// NemoChonk's dense layers, shared expert and projections.
//
//   * sm_75+, BF16, more than 4 rows: FP16 matrix cores, 8 G rows a block.
//   * everything else: f32 sums, a warp for 8 outputs by 1 / 4 / 16 rows.
//
// BF16 to FP16 is exact down to 6e-5 (below that it is off by 3e-8 at most); x is rounded to FP16 and held to its range.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace maya::kernels {
namespace {

constexpr int kWideOut = 8;

/// What becomes of a sum before it is written at y[at]; a caller's own (a clamp, an add) is a struct like this one.
struct WideNoTail {
    __device__ __forceinline__ float operator()(float v, size_t) const { return v; }
};

__device__ __forceinline__ float bf16_dev(uint32_t hi) { return __uint_as_float(hi); }
__device__ __forceinline__ void wide_w4(const float* w, float (&v)[4]) {
    const float4 f = *(const float4*) w;
    v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
}
__device__ __forceinline__ void wide_w4(const uint16_t* w, float (&v)[4]) {
    const uint2 u = *(const uint2*) w;
    v[0] = bf16_dev(u.x << 16); v[1] = bf16_dev(u.x & 0xFFFF0000u);
    v[2] = bf16_dev(u.y << 16); v[3] = bf16_dev(u.y & 0xFFFF0000u);
}

/// A warp owns kWideOut outputs for up to R rows at once: the weights - far larger than the L2 - are read once for
/// the whole block of rows and each row's x feeds every output.
template <int R, typename W, typename Tail>
__global__ void wide_gemv_kernel(const W* w, const float* x, float* y, int n_in, int n_out, int rows, Tail tail) {
    const int lane = threadIdx.x & 31;
    const int out0 = (int) (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * kWideOut;
    const int row0 = blockIdx.y * R;
    if (out0 >= n_out) return;
    float acc[kWideOut][R];
    const W* wp[kWideOut];
#pragma unroll
    for (int o = 0; o < kWideOut; ++o) {
        wp[o] = w + (size_t) (out0 + o < n_out ? out0 + o : n_out - 1) * (size_t) n_in;
#pragma unroll
        for (int r = 0; r < R; ++r) acc[o][r] = 0.0f;
    }
    const float* const xb = x + (size_t) row0 * (size_t) n_in;
    const int last = rows - row0 - 1;   // a row past the call re-reads the last one and is not written
    for (int i = lane * 4; i < n_in; i += 128) {
        float wv[kWideOut][4];
#pragma unroll
        for (int o = 0; o < kWideOut; ++o) wide_w4(wp[o] + i, wv[o]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 xv = *(const float4*) (xb + (size_t) (r < last ? r : last) * (size_t) n_in + i);
#pragma unroll
            for (int o = 0; o < kWideOut; ++o)
                acc[o][r] += wv[o][0] * xv.x + wv[o][1] * xv.y + wv[o][2] * xv.z + wv[o][3] * xv.w;
        }
    }
#pragma unroll
    for (int o = 0; o < kWideOut; ++o)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float s = acc[o][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            if (lane == 0 && out0 + o < n_out && r <= last) {
                const size_t at = (size_t) (row0 + r) * (size_t) n_out + (size_t) (out0 + o);
                y[at] = tail(s, at);
            }
        }
}

#ifndef __HIPCC__
/// The same product on FP16 matrix cores (sm_75+), for BF16 weights: a block is two tiles of 16 outputs by four parts of
/// the inputs over G groups of 8 rows.  x goes through shared memory as FP16 once a block; a lane reads 8 weights (16
/// bytes) of its two rows and spends them over four steps - the inputs' order inside a sum is free.
constexpr int kTcTiles = 2, kTcParts = 4, kTcStep = 32 * kTcParts;   // inputs a block takes at a time

__device__ __forceinline__ uint32_t half_pair(float a, float b) {
    const auto h = [](float v) { return (uint32_t) __half_as_ushort(__float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f))); };
    return h(a) | h(b) << 16;
}
__device__ __forceinline__ uint32_t bf16_pair_half(uint32_t u) {
    const half2 h = __floats2half2_rn(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int G, typename Tail>
__global__ __launch_bounds__(kTcTiles * kTcParts * 32, 2) void wide_gemv_tc_kernel(
    const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int rows, Tail tail) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ uint4 s_x[kTcParts][G * 8 * 4];   // [part][row][lane & 3]: 8 inputs
    __shared__ float s_sum[kTcTiles * (kTcParts - 1)][G * 4][32];
    const int t = threadIdx.x, l = t & 31, q = l & 3, wid = t >> 5, part = wid % kTcParts, tile = wid / kTcParts;
    const int out0 = (blockIdx.x * kTcTiles + tile) * 16, row0 = blockIdx.y * 8 * G;
    const uint16_t* wp[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) wp[r] = w + (size_t) (out0 + 8 * r + l / 4 < n_out ? out0 + 8 * r + l / 4 : n_out - 1) * n_in + 32 * part + 8 * q;
    float acc[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    for (int i = 0; i < n_in; i += kTcStep) {
        const uint4 v[2] = {*reinterpret_cast<const uint4*>(wp[0] + i), *reinterpret_cast<const uint4*>(wp[1] + i)};
        __syncthreads();
        for (int k = t; k < kTcParts * G * 8 * 4; k += kTcTiles * kTcParts * 32) {   // k: 8 inputs of one row
            const int p = k / (G * 32), r = (k / 4) % (G * 8), row = row0 + r;
            uint4 o = make_uint4(0, 0, 0, 0);
            if (row < rows) {
                const float4* const f = reinterpret_cast<const float4*>(x + (size_t) row * n_in + i + 32 * p + 8 * (k & 3));
                const float4 a = f[0], b = f[1];
                o = make_uint4(half_pair(a.x, a.y), half_pair(a.z, a.w), half_pair(b.x, b.y), half_pair(b.z, b.w));
            }
            s_x[p][r * 4 + (k & 3)] = o;
        }
        __syncthreads();
        const uint32_t a[4][2] = {{bf16_pair_half(v[0].x), bf16_pair_half(v[1].x)}, {bf16_pair_half(v[0].y), bf16_pair_half(v[1].y)},
                                  {bf16_pair_half(v[0].z), bf16_pair_half(v[1].z)}, {bf16_pair_half(v[0].w), bf16_pair_half(v[1].w)}};
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const uint4 b4 = s_x[part][g * 32 + l];
            const uint32_t b[4] = {b4.x, b4.y, b4.z, b4.w};
            float(&d)[4] = acc[g];
#pragma unroll
            for (int s = 0; s < 4; ++s)
                asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[s][0]), "r"(a[s][1]), "r"(b[s]));
        }
    }
    if (part != 0) {
#pragma unroll
        for (int k = 0; k < G * 4; ++k) s_sum[tile * (kTcParts - 1) + part - 1][k][l] = acc[k / 4][k % 4];
    }
    __syncthreads();
    if (part != 0) return;
#pragma unroll
    for (int k = 0; k < G * 4; ++k) {
        float s = acc[k / 4][k % 4];
#pragma unroll
        for (int p = 0; p < kTcParts - 1; ++p) s += s_sum[tile * (kTcParts - 1) + p][k][l];
        const int out = out0 + 8 * ((k >> 1) & 1) + l / 4, row = row0 + 8 * (k / 4) + 2 * q + (k & 1);
        const size_t at = (size_t) row * n_out + out;
        if (out < n_out && row < rows) y[at] = tail(s, at);
    }
#endif
}

/// The compute capability as major * 10 + minor, asked once a device.
inline int wide_gemv_cc() {
    static int cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        cc[dev] = maj * 10 + mnr;
    }
    return cc[dev];
}
#endif

template <int R, typename W, typename Tail>
void wide_gemv_go(const W* w, const float* x, float* y, int n_in, int n_out, int rows, cudaStream_t s, Tail tail) {
    constexpr int warps = 4;
    const dim3 grid((unsigned) ((n_out + kWideOut * warps - 1) / (kWideOut * warps)), (unsigned) ((rows + R - 1) / R));
    wide_gemv_kernel<R><<<grid, warps * 32, 0, s>>>(w, x, y, n_in, n_out, rows, tail);
}

/// Launches y = W x on `s`; the caller checks for errors.  False: a shape the kernels do not take (n_in not a multiple
/// of 32, or a pointer off its 16 bytes), nothing launched.
template <typename Tail = WideNoTail>
bool wide_gemv(bool bf16, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t rows,
               cudaStream_t s, Tail tail = {}) {
    if (rows <= 0 || n_out <= 0 || n_in <= 0) return true;
    if (n_in % 32 != 0 || (uintptr_t) x % 16 != 0 || (uintptr_t) w % 16 != 0) return false;
    const int in = (int) n_in, out = (int) n_out, r = (int) rows;
#ifndef __HIPCC__
    if (bf16 && r > 4 && n_in % kTcStep == 0 && wide_gemv_cc() >= 75) {
        const auto go = [&]<int G>() {
            const dim3 grid((unsigned) ((out + 16 * kTcTiles - 1) / (16 * kTcTiles)), (unsigned) ((r + 8 * G - 1) / (8 * G)));
            wide_gemv_tc_kernel<G><<<grid, kTcTiles * kTcParts * 32, 0, s>>>((const uint16_t*) w, x, y, in, out, r, tail);
        };
        if (r <= 16) go.template operator()<2>();
        else go.template operator()<4>();
        return true;
    }
#endif
    const auto run = [&](const auto* wt) {
        if (r == 1) wide_gemv_go<1>(wt, x, y, in, out, r, s, tail);
        else if (r <= 4) wide_gemv_go<4>(wt, x, y, in, out, r, s, tail);
        else wide_gemv_go<16>(wt, x, y, in, out, r, s, tail);
    };
    if (bf16) run((const uint16_t*) w);
    else run((const float*) w);
    return true;
}

}  // namespace
}  // namespace maya::kernels
