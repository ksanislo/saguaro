// src/kernels/cuda/sm61_batch_gdn.cu - the setting sm61_batch_gdn's kernels (include/saguaro_qfn/kernels/sm61_batch_gdn.hpp).
//
// The arithmetic is the per-slot kernels' own (gdn_bodies.cuh, gdn_p40.cuh); a block here only picks its slot's state and
// rows first.  What is saved is the launches: a P40 starts one kernel at a time from a stream, and a slot's rows fill
// neither the card's 30 SMs nor the gap between two launches.  The AMD build keeps the stubs at the end.
#include "saguaro_qfn/kernels/sm61_batch_gdn.hpp"

#if !defined(__HIPCC__)
#include "saguaro_qfn/core/kernel_geo.hpp"
#include "saguaro_qfn/core/kernel_settings.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels::batch_gdn {
namespace {

#include "gdn_bodies.cuh"
#include "gdn_p40.cuh"
static_assert(GP_MAXT == kMaxRows, "gdn_step_p40 holds a window's rows");

// blockIdx.x the 128 channels, .y the window's row: gdn_conv_l2_multi_kernel's block of that row in its own slot
__global__ void __launch_bounds__(S) conv_kernel(GdnGroups g, long long conv_off, const float* __restrict__ qkv,
                                                 const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
                                                 float eps) {
    int t = blockIdx.y, i = 0;
    while (t >= g.ntok[i]) t -= g.ntok[i++];
    const size_t at = (size_t) g.first[i] * C;
    gdn_conv_l2_body(blockIdx.x, t, g.state[i] + conv_off, qkv + at, w, h + at, C, qk_heads, eps, 0, false);
}

// blockIdx.x the head, .y the slot
__global__ void __launch_bounds__(S * RG) step_kernel(GdnGroups g, const float* __restrict__ h, int C,
                                                      const float* __restrict__ gate, const float* __restrict__ beta,
                                                      const float* __restrict__ z, const float* __restrict__ gamma, float eps,
                                                      float* __restrict__ y, int h_k, int h_v) {
    const int i = blockIdx.y;
    const size_t f = g.first[i], hv = f * h_v, vd = hv * S;
    gdn_step_p40_body<true>(g.state[i], h + f * C, C, gate + hv, beta + hv, z + vd, gamma, eps, y + vd, h_k, h_v, g.ntok[i],
                            nullptr, 0);
}

// blockIdx.y = layer * slots + slot
__global__ void conv_commit_kernel(GdnGroups g, long long state_stride, long long conv_off, const float* __restrict__ qkv,
                                   long long qkv_stride, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int i = blockIdx.y % g.n, n = *g.keep[i];
    if (n <= 0) return;
    const long long l = blockIdx.y / g.n;
    gdn_conv_commit_body(g.state[i] + l * state_stride + conv_off, qkv + l * qkv_stride + (size_t) g.first[i] * C, C, c, n);
}

// blockIdx.x the head, .y its 32 columns, .z = layer * slots + slot
__global__ void __launch_bounds__(32 * RG) step_commit_kernel(GdnGroups g, long long state_stride, const float* __restrict__ h,
                                                              long long h_stride, int C, const float* __restrict__ gate,
                                                              const float* __restrict__ beta, long long gb_stride, int h_k,
                                                              int h_v) {
    const int i = blockIdx.z % g.n, n = *g.keep[i];
    if (n <= 0) return;
    const long long l = blockIdx.z / g.n;
    const size_t f = g.first[i];
    const long long gb = l * gb_stride + f * h_v;
    gdn_step_commit_body(g.state[i] + l * state_stride, h + l * h_stride + f * C, C, gate + gb, beta + gb, h_k, h_v, n);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "sm61_batch_gdn: %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

bool takes(const GdnGroups& g) { return on() && takes_window(g.ntok, g.n); }

}  // namespace

bool on() {
    // the kernels of gdn_step_norm_multi's own switches are not these: with one of them set the per-slot launches stay
    static const bool other = gdn_other_kernels_asked();
    const auto& s = strata::core::kernel_switches();
    if (!s.sm61_batch_gdn || other) return false;
    static thread_local int asked = -1, cc = 0;
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess) return false;
    if (d != asked) {
        cc = 0;
        if (cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess) cc = 0;
        asked = d;
    }
    return takes_card(s.sm61_batch_gdn, s.gdn_p40, cc);
}

bool conv(const GdnGroups& g, int64_t conv_off, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
          float eps, void* stream) {
    if (!takes(g)) return false;
    int rows = 0;
    for (int i = 0; i < g.n; ++i) rows += g.ntok[i];
    conv_kernel<<<dim3((unsigned) (channels / S), (unsigned) rows), S, 0, (cudaStream_t) stream>>>(
        g, (long long) conv_off, qkv, conv_w, h, channels, qk_heads, eps);
    check("convolution");
    return true;
}

bool step(const GdnGroups& g, const float* h, int conv_channels, const float* gate, const float* beta, const float* z,
          const float* gamma, float eps, float* y, int h_k, int h_v, void* stream) {
    if (!takes(g)) return false;
    step_kernel<<<dim3((unsigned) h_v, (unsigned) g.n), dim3(S, RG), 0, (cudaStream_t) stream>>>(
        g, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v);
    check("recurrence");
    return true;
}

bool commit(const GdnGroups& g, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride, const float* h,
            int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride, int conv_channels, int h_k, int h_v,
            int n_layers, void* stream) {
    if (!takes(g) || n_layers < 1 || n_layers * g.n > 65535) return false;
    for (int i = 0; i < g.n; ++i)
        if (g.keep[i] == nullptr) return false;
    const unsigned all = (unsigned) (n_layers * g.n);
    conv_commit_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), all), 256, 0, (cudaStream_t) stream>>>(
        g, (long long) state_stride, (long long) conv_off, qkv, (long long) qkv_stride, conv_channels);
    step_commit_kernel<<<dim3((unsigned) h_v, 4u, all), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        g, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v);
    check("commit");
    return true;
}

}  // namespace strata::kernels::batch_gdn
#else
namespace strata::kernels::batch_gdn {
bool on() { return false; }
bool conv(const GdnGroups&, int64_t, const float*, const float*, float*, int, int, float, void*) { return false; }
bool step(const GdnGroups&, const float*, int, const float*, const float*, const float*, const float*, float, float*, int, int,
          void*) { return false; }
bool commit(const GdnGroups&, int64_t, int64_t, const float*, int64_t, const float*, int64_t, const float*, const float*,
            int64_t, int, int, int, int, void*) { return false; }
}  // namespace strata::kernels::batch_gdn
#endif
