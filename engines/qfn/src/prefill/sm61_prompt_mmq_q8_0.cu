// src/prefill/sm61_prompt_mmq_q8_0.cu - the Q8_0 kernels of saguaro_qfn/prefill/sm61_prompt_mmq.hpp: mul_mat_q's sums in
// its order, so its bits.
//
// On a P40 mul_mat_q is held up by the number of instructions it runs, not by the card's memory: a thread has 2 weight
// rows x 8 tokens and reads 0.63 words of shared memory for each __dp4a.  Here it has 4 rows x 12 (or 8) tokens and
// reads 0.33 (or 0.38).
#include "saguaro_qfn/prefill/sm61_prompt_mmq.hpp"

#if defined(__HIPCC__)   // CUDA-only (the P40's path); the HIP build compiles a stub
namespace strata::prefill::mmq::sm61 {
void launch_q8_0(const Product&, Kernel, void*) {}
}  // namespace strata::prefill::mmq::sm61
#else

#include "common.cuh"
#include "vecdotq.cuh"

namespace strata::prefill::mmq::sm61 {
namespace {

constexpr int kRows = 128;                         // weight rows a block
constexpr int kWords = 36;                         // 4 scales and 128 int8 codes: a row or a token in shared memory

/// GROUPS: the block's tokens in groups of 8; warp w has token w of each.
template <int GROUPS>
constexpr int kSharedBytes = (kRows + 8 * GROUPS) * kWords * 4;

template <int GROUPS>
__global__ void __launch_bounds__(256, 2)
sm61_prompt_mmq_q8_0(const char* __restrict__ w, const int* __restrict__ xq, const int32_t* __restrict__ ids,
                     const int32_t* __restrict__ bounds, float* __restrict__ dst, const int blocks_a_row,
                     const int total_rows, const int ld_dst, const int64_t expert_bytes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700   // a P40 loads no newer code
    constexpr int A = kRows / 32, TOKENS = 8 * GROUPS;   // rows a thread
    constexpr int kStep = 128 / QK8_0;                   // Q8_0 blocks a step along the row
    constexpr int kBytes = (int) sizeof(block_q8_0);     // a 16-bit scale, then 32 codes
    constexpr bool WIDE = TOKENS > 64;
    static_assert(2 * kSharedBytes<GROUPS> <= 96 * 1024, "two blocks an SM");
    const int lane = threadIdx.x, warp = threadIdx.y, thread = warp * 32 + lane;
    const int first = bounds[blockIdx.z] + blockIdx.y * TOKENS;
    const int live = min(bounds[blockIdx.z + 1] - first, TOKENS);
    if (live <= 0) return;
    const int live_groups = (live + 7) / 8;

    extern __shared__ int shared[];
    int* const rows = shared;
    int* const tokens = shared + kRows * kWords;
    const int row_bytes = blocks_a_row * kBytes;
    const char* tile = w + blockIdx.z * expert_bytes + (int64_t) blockIdx.x * kRows * row_bytes;
    const int* tile_xq = xq + (int64_t) first * kWords;

    float sum[GROUPS][A];
#pragma unroll
    for (int b = 0; b < GROUPS; ++b)
#pragma unroll
        for (int a = 0; a < A; ++a) sum[b][a] = 0.0f;

    for (int kb = 0; kb < blocks_a_row; kb += kStep) {
        // The codes are only 2-byte aligned.  A warp's 32 lanes read 128 bytes of one row side by side: any other
        // split costs the L1 cache far more requests
        const char* codes = tile + (int64_t) (warp * blocks_a_row + kb + lane / 8) * kBytes + 2 + 4 * (lane % 8);
#pragma unroll
        for (int r = 0; r < kRows; r += 8) {
            const uint16_t* half = (const uint16_t*) codes;
            const int low = half[0], high = half[1];
            rows[(r + warp) * kWords + 4 + lane] = low + (high << 16);
            codes += 8 * row_bytes;
        }
        const char* scale = tile + (int64_t) (thread / 4 * blocks_a_row + kb + thread % 4) * kBytes;
#pragma unroll
        for (int r = 0; r < kRows; r += 64) {
            const uint16_t d = *(const uint16_t*) scale;
            ((float*) rows)[(r + thread / 4) * kWords + thread % 4] = __half2float(*(const half*) &d);
            scale += 64 * row_bytes;
        }
        // The buffer is padded for a tile of 64 tokens, which is read whole, as mul_mat_q does; a wider one stops at
        // its last token
        const uint4* q = (const uint4*) (tile_xq + (int64_t) total_rows * (kb / kStep) * kWords) + thread;
#pragma unroll
        for (int i = 0; i < TOKENS * kWords / 4; i += 256)
            if (i + thread < (WIDE ? live : TOKENS) * kWords / 4) ((uint4*) tokens)[i + thread] = q[i];
        __syncthreads();

        for (int k = 0; k < 4; ++k) {   // 32 values each
            int4 x[A][2];
            float dx[A];
#pragma unroll
            for (int a = 0; a < A; ++a) {
                const int* row = rows + (lane + 32 * a) * kWords;
                x[a][0] = *(const int4*) (row + 4 + 8 * k);
                x[a][1] = *(const int4*) (row + 8 + 8 * k);
                dx[a] = ((const float*) row)[k];
            }
#pragma unroll
            for (int b = 0; b < GROUPS; ++b) {
                if (WIDE && b >= live_groups) break;
                const int* token = tokens + (warp + 8 * b) * kWords;
                const int4 y0 = *(const int4*) (token + 4 + 8 * k), y1 = *(const int4*) (token + 8 + 8 * k);
                const float dy = ((const float*) token)[k];
#pragma unroll
                for (int a = 0; a < A; ++a) {
                    int s = ggml_cuda_dp4a(x[a][0].x, y0.x, kBias);
                    s = ggml_cuda_dp4a(x[a][0].y, y0.y, s);
                    s = ggml_cuda_dp4a(x[a][0].z, y0.z, s);
                    s = ggml_cuda_dp4a(x[a][0].w, y0.w, s);
                    s = ggml_cuda_dp4a(x[a][1].x, y1.x, s);
                    s = ggml_cuda_dp4a(x[a][1].y, y1.y, s);
                    s = ggml_cuda_dp4a(x[a][1].z, y1.z, s);
                    s = ggml_cuda_dp4a(x[a][1].w, y1.w, s);
                    sum[b][a] = q8_0_add(sum[b][a], dx[a], dy, s);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int b = 0; b < GROUPS; ++b) {
        const int j = 8 * b + warp;
        if (j >= live) break;
        float* out = dst + (int64_t) ids[first + j] * ld_dst + blockIdx.x * kRows + lane;
#pragma unroll
        for (int a = 0; a < A; ++a) out[32 * a] = sum[b][a];
    }
#endif
}

template <int GROUPS>
void launch(const Product& p, cudaStream_t stream) {
    const dim3 grid((unsigned) (p.w_rows / kRows), (unsigned) ((p.max_rows + 8 * GROUPS - 1) / (8 * GROUPS)),
                    (unsigned) p.n);
    sm61_prompt_mmq_q8_0<GROUPS><<<grid, dim3(32, 8), kSharedBytes<GROUPS>, stream>>>(
        (const char*) p.w, (const int*) p.xq, p.ids, p.bounds, p.dst, (int) (p.w_cols / QK8_0), (int) p.total_rows,
        (int) p.ld_dst, (int64_t) p.expert_bytes);
}

}  // namespace

void launch_q8_0(const Product& p, Kernel k, void* stream) {
    if (k == Kernel::Q8_0_96) launch<12>(p, (cudaStream_t) stream);
    else launch<8>(p, (cudaStream_t) stream);
}

}  // namespace strata::prefill::mmq::sm61
#endif
