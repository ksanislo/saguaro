// models/nemochonk/kernels/dsa_launch.cu - the NemoChonk DSA library's launchers (PLAN-nemochonk N0.5): the
// one place in the family that spells CUDA's / HIP's launch syntax, so kernels/dsa.cu - the kernels themselves -
// stays ordinary C++ that a tree with no toolkit can compile and run (tests/device).  dsa_device.hpp declares
// both halves, so a signature that drifts is a compile error, not a silent one.
#include "nemochonk/kernels/dsa_device.hpp"

#include <cuda_runtime.h>

namespace nemochonk::dsa {

void layer_norm_device(const float* x, const float* w, const float* b, int n, float eps, int rows, float* y,
                       cudaStream_t s) {
    if (rows <= 0 || n <= 0) return;
    const int blocks = (rows + 255) / 256;
    layer_norm_kernel<<<blocks, 256, 0, s>>>(x, w, b, n, eps, rows, y);
}

void index_scores_f32_device(const float* iq, const float* ik, const float* iw, int n0, int T, int n, int heads,
                             int dim, float* out, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    index_score_f32_kernel<<<T, 256, 0, s>>>(iq, ik, iw, n0, T, n, heads, dim, out);
}

void index_scores_i8_device(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0,
                            int T, int n, int heads, int dim, float* out, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    const size_t shm = (size_t) heads * dim + (size_t) (heads * dim / kActBlock) * sizeof(float);
    index_score_i8_kernel<<<T, 256, shm, s>>>(iq, iw, kcode, kscale, n0, T, n, heads, dim, out);
}

void topk_device(const float* score, long long stride, int n0, int T, int topk, int* out, float* margin,
                 cudaStream_t s) {
    if (T <= 0 || topk <= 0) return;
    topk_kernel<<<T, kTopkBlock, 0, s>>>(score, stride, n0, T, topk, out, margin);
}

}  // namespace nemochonk::dsa
