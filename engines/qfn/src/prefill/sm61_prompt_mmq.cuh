// src/prefill/sm61_prompt_mmq.cuh - the K-quant kernels of saguaro_qfn/prefill/sm61_prompt_mmq.hpp: mul_mat_q's sums in its
// order, so its bits.  Built into saguaro_kq (mmq_kq_lib.cu), which only a model with these experts loads.
//
// What costs mul_mat_q its time on a P40, and what is done here:
//   scale * sum is an int product (three instructions) and a conversion at a quarter of the rate: one fused
//     multiply-add on a sum that starts at kBias
//   the weights' rows lie 65 words apart in shared memory and are read a word at a time: 68 apart, 16 bytes at a time
//   a tile computes all its 64 tokens, and experts' tiles are part empty: groups of 8 absent tokens are left out
//   each half of a K block's activations has its own pair of barriers: one pair for both
#pragma once

#include "saguaro_qfn/prefill/sm61_prompt_mmq.hpp"

#include "common.cuh"
#include "mmq.cuh"

namespace strata::prefill::mmq::sm61 {

template <int TYPE> struct KBlock;   // 256 values of a row
template <> struct KBlock<kQ6_K> { using type = block_q6_K; };
template <> struct KBlock<kQ5_K> { using type = block_q5_K; };
template <> struct KBlock<kQ4_K> { using type = block_q4_K; };

constexpr int kKRows = 64;                       // weight rows a block
constexpr int kKRowsAThread = kKRows / 32;

/// The block's tokens in groups of 8, as many as leave room for two blocks an SM.
template <int TYPE> constexpr int kGroups = TYPE == kQ6_K ? 12 : 11;

/// A block's shared memory, in words.
template <int TYPE> struct Shared {
    // The rows' codes, 256 a row, and 4 words free.  A warp's lanes read 16 bytes of 32 rows at once, and shared memory
    // has 32 banks of a word: kRowWords / 4 must be odd, or they meet in half as many banks and take twice the time
    static constexpr int kRowWords = 64 + 4;
    static_assert(kRowWords / 4 % 2 == 1);
    // Then what is read one word a row, in columns: 4 of scales (Q5_K, Q4_K: 2 of scales, 2 of mins), 1 of d (and dmin)
    static constexpr int kScales = kKRows * kRowWords, kD = kScales + 4 * kKRows;
    // Then the tokens, 128 values each, twice: 4 scales (Q5_K, Q4_K: each with its 32 values' sum), 32 words of codes
    static constexpr int kTokens = kD + kKRows;
    static constexpr int kTokenHead = TYPE == kQ6_K ? 4 : 8, kTokenWords = kTokenHead + 32;
    static constexpr int kHalf = 8 * kGroups<TYPE> * kTokenWords;
    static constexpr int kBytes = (kTokens + 2 * kHalf) * 4;
    static_assert(2 * kBytes <= 96 * 1024, "two blocks an SM");
};

/// Where expert z's weights start: experts one after the other, or each in its own place.
struct Gathered {
    const char* w;
    int64_t expert_bytes;
    __device__ __forceinline__ const char* operator[](int z) const { return w + z * expert_bytes; }
};
struct InPlace {
    const char* p[kGatherGroupMax];
    // p[z] with a z known only at run time copies the table to the stack, and a pointer read back from there is no
    // longer known to lie in the card's memory: every read of the weights becomes a generic one, the kernel 30 % slower
    __device__ __forceinline__ const char* operator[](int z) const {
        const char* w = p[0];
#pragma unroll
        for (int i = 1; i < kGatherGroupMax; ++i)
            if (z == i) w = p[i];
        return w;
    }
};

// One K block of the tile's rows.  codes, scales, d: this thread's first row for each; rows8: eight rows.  All in bytes
// and only ever added to, because an int product is three instructions
template <int TYPE>
__device__ __forceinline__ void load_rows(int* shared, const char* codes, const char* scales, const char* d,
                                          const int rows8) {
    using Block = typename KBlock<TYPE>::type;
    using S = Shared<TYPE>;
    const int lane = threadIdx.x, warp = threadIdx.y, thread = warp * 32 + lane;
    // a byte's two codes lie 64 values apart in Q6_K, 32 in Q5_K and Q4_K
    constexpr int kApart = TYPE == kQ6_K ? 16 : 8;
    int* out = shared + warp * S::kRowWords + 2 * lane - lane % kApart;
#pragma unroll
    for (int r = 0; r < kKRows; r += 8) {
        const Block* b = (const Block*) codes;
        int low, high;
        if constexpr (TYPE == kQ6_K) {
            const int ql = get_int_b2(b->ql, lane);
            const int qh = get_int_b2(b->qh, 8 * (lane / 16) + lane % 8) >> ((lane & 8) >> 2);
            // four codes minus 32 at once; the high bit keeps a byte's borrow from the next
            low = (((ql & 0x0F0F0F0F) | ((qh << 4) & 0x30303030) | 0x80808080) - 0x20202020) ^ 0x80808080;
            high = ((((ql >> 4) & 0x0F0F0F0F) | (qh & 0x30303030) | 0x80808080) - 0x20202020) ^ 0x80808080;
        } else {
            const int q = get_int_b4(b->qs, lane);
            low = q & 0x0F0F0F0F;
            high = (q >> 4) & 0x0F0F0F0F;
            if constexpr (TYPE == kQ5_K) {
                const int qh = get_int_b4(b->qh, lane % 8) >> (2 * (lane / 8));
                low |= (qh << 4) & 0x10101010;
                high |= (qh << 3) & 0x10101010;
            }
        }
        out[r * S::kRowWords] = low;
        out[r * S::kRowWords + kApart] = high;
        codes += rows8;
    }
    const Block* b = (const Block*) scales;
    int* column = shared + S::kScales + thread % 4 * kKRows + thread / 4;
    if constexpr (TYPE == kQ6_K) *column = get_int_b2(b->scales, thread % 4);
    else *column = unpack_scales_q45_K((const int*) b->scales, thread % 4);
    if (thread < kKRows) {
        if constexpr (TYPE == kQ6_K) *(float*) (shared + S::kD + thread) = ((const Block*) d)->d;
        else shared[S::kD + thread] = *(const int*) &((const Block*) d)->dm;
    }
}

// 128 values of the tile's tokens
template <int TYPE>
__device__ __forceinline__ void load_tokens(int* tokens, const int* xq, const int live) {
    using S = Shared<TYPE>;
    const int thread = threadIdx.y * 32 + threadIdx.x;
#pragma unroll
    for (int i = 0; i < 8 * kGroups<TYPE>; i += 32) {
        const int j = i + thread / 8;
        if (j < live)
            ((int4*) (tokens + j * S::kTokenWords + S::kTokenHead))[thread % 8] =
                ((const int4*) (xq + j * 36 + 4))[thread % 8];
    }
    if (thread < live) {
        const int4 head = *(const int4*) (xq + thread * 36);
        int* out = tokens + thread * S::kTokenWords;
        if constexpr (TYPE == kQ6_K) *(int4*) out = head;
        else {
            const float2 a = __half22float2(*(const half2*) &head.x), b = __half22float2(*(const half2*) &head.y);
            const float2 c = __half22float2(*(const half2*) &head.z), d = __half22float2(*(const half2*) &head.w);
            ((float4*) out)[0] = make_float4(a.x, a.y, b.x, b.y);
            ((float4*) out)[1] = make_float4(c.x, c.y, d.x, d.y);
        }
    }
}

// A read of shared memory.  HELD: where the source has it.  Left alone the compiler gathers a token group's reads at
// the front of the loop, and all warps queue for them: sm61_prompt_mmq_reads_bench times both
template <bool HELD>
__device__ __forceinline__ int4 read4(const int4* p) {
    if constexpr (!HELD) return *p;
    int4 v;
    asm volatile("ld.volatile.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
    return v;
}

__device__ __forceinline__ int dot16(const int4& a, const int4& b, int s) {
    s = ggml_cuda_dp4a(a.x, b.x, s);
    s = ggml_cuda_dp4a(a.y, b.y, s);
    s = ggml_cuda_dp4a(a.z, b.z, s);
    return ggml_cuda_dp4a(a.w, b.w, s);
}

template <int TYPE, class Experts, bool HELD>
__global__ void __launch_bounds__(256, 2)
sm61_prompt_mmq_k(const Experts experts, const int* __restrict__ xq, const int32_t* __restrict__ ids,
                  const int32_t* __restrict__ bounds, float* __restrict__ dst, const int blocks_a_row,
                  const int total_rows, const int ld_dst) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700   // a P40 loads no newer code
    using S = Shared<TYPE>;
    constexpr int A = kKRowsAThread, GROUPS = kGroups<TYPE>;
    const int lane = threadIdx.x, warp = threadIdx.y, thread = warp * 32 + lane;
    const int first = bounds[blockIdx.z] + blockIdx.y * 8 * GROUPS;
    const int live = min(bounds[blockIdx.z + 1] - first, 8 * GROUPS);
    if (live <= 0) return;
    const int live_groups = (live + 7) / 8;

    extern __shared__ int shared[];
    constexpr int kBlockBytes = (int) sizeof(typename KBlock<TYPE>::type);
    const int row_bytes = blocks_a_row * kBlockBytes;
    const char* tile = experts[blockIdx.z] + (int64_t) blockIdx.x * kKRows * row_bytes;
    const int codes_at = warp * row_bytes, scales_at = thread / 4 * row_bytes, d_at = thread * row_bytes;
    const int* tile_xq = xq + (int64_t) first * 36;

    float sum[GROUPS][A];
#pragma unroll
    for (int b = 0; b < GROUPS; ++b)
#pragma unroll
        for (int a = 0; a < A; ++a) sum[b][a] = 0.0f;

    for (int kb = 0; kb < blocks_a_row; ++kb) {
        load_rows<TYPE>(shared, tile + codes_at, tile + scales_at, tile + d_at, 8 * row_bytes);
        tile += kBlockBytes;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            load_tokens<TYPE>(shared + S::kTokens + half * S::kHalf, tile_xq, live);
            tile_xq += (int64_t) total_rows * 36;
        }
        __syncthreads();

        for (int half = 0; half < 2; ++half)
            for (int quarter = 0; quarter < 2; ++quarter) {   // 64 values, in two terms of 32
                int4 x[A][2][2];
                float s0[A][2], off0[A][2], s1[A][2], dx[A], dmin[A], m[A][2];
#pragma unroll
                for (int a = 0; a < A; ++a) {
                    const int row = lane + 32 * a;
                    const int4* codes = (const int4*) (shared + row * S::kRowWords + 32 * half + 16 * quarter);
                    const int* columns = shared + S::kScales + row;
                    const int* d = shared + S::kD + row;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        x[a][i][0] = codes[2 * i];
                        x[a][i][1] = codes[2 * i + 1];
                    }
                    if constexpr (TYPE == kQ6_K) {
                        const int s = columns[(2 * half + quarter) * kKRows];
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            s0[a][i] = (float) (int8_t) (s >> (16 * i));
                            s1[a][i] = (float) (int8_t) (s >> (16 * i + 8));
                            off0[a][i] = scale_offset(s0[a][i]);
                        }
                        dx[a] = *(const float*) d;
                    } else {
                        const int s = columns[half * kKRows] >> (16 * quarter);
                        const int mins = columns[(2 + half) * kKRows] >> (16 * quarter);
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            s0[a][i] = (float) (uint8_t) (s >> (8 * i));
                            m[a][i] = (float) (uint8_t) (mins >> (8 * i));
                            off0[a][i] = scale_offset(s0[a][i]);
                        }
                        const float2 dm = __half22float2(*(const half2*) d);
                        dx[a] = dm.x;
                        dmin[a] = dm.y;
                    }
                }

                // each term's activations are read while the term before is summed
                const int* token = shared + S::kTokens + half * S::kHalf + warp * S::kTokenWords;
                const int4* codes = (const int4*) (token + S::kTokenHead + 16 * quarter);
                int4 next0 = read4<HELD>(codes), next1 = read4<HELD>(codes + 1);
#pragma unroll
                for (int b = 0; b < GROUPS; ++b) {
                    if (b >= live_groups) break;
                    float dy[2], ys[2], term[A][2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int4 y0 = next0, y1 = next1;
                        if (i == 0 || b + 1 < GROUPS) {
                            const int4* next = i == 0 ? codes + 2 : codes + 2 * S::kTokenWords;
                            next0 = read4<HELD>(next);
                            next1 = read4<HELD>(next + 1);
                        }
                        if constexpr (TYPE == kQ6_K) dy[i] = ((const float*) token)[2 * quarter + i];
                        else {
                            dy[i] = ((const float*) token)[2 * (2 * quarter + i)];
                            ys[i] = ((const float*) token)[2 * (2 * quarter + i) + 1];
                        }
#pragma unroll
                        for (int a = 0; a < A; ++a) {
                            if constexpr (TYPE == kQ6_K)
                                term[a][i] = q6_k_term(s0[a][i], off0[a][i], dot16(x[a][i][0], y0, kBias),
                                                       s1[a][i], dot16(x[a][i][1], y1, kBias));
                            else
                                term[a][i] = q45_k_term(s0[a][i], off0[a][i],
                                                        dot16(x[a][i][1], y1, dot16(x[a][i][0], y0, kBias)));
                        }
                    }
#pragma unroll
                    for (int a = 0; a < A; ++a) {
                        if constexpr (TYPE == kQ6_K)
                            sum[b][a] = q6_k_add(sum[b][a], dx[a], dy, term[a][0], term[a][1]);
                        else
                            sum[b][a] = q45_k_add(sum[b][a], dx[a], dmin[a], dy, term[a][0], term[a][1], ys, m[a]);
                    }
                    token += 8 * S::kTokenWords;
                    codes += 2 * S::kTokenWords;
                }
            }
        __syncthreads();
    }
    float* out = dst + blockIdx.x * kKRows + lane;
#pragma unroll
    for (int b = 0; b < GROUPS; ++b) {
        const int j = 8 * b + warp;
        if (j >= live) break;
        float* token_out = out + ids[first + j] * ld_dst;
#pragma unroll
        for (int a = 0; a < A; ++a) token_out[32 * a] = sum[b][a];
    }
#endif
}

/// Launches the Q6_K, Q5_K or Q4_K kernel on a product that pick accepted.  HELD: the activations are read from shared
/// memory where the source says (the engine's kernels); false: wherever the compiler moves the reads, which only
/// sm61_prompt_mmq_reads_bench builds, to show what holding them is worth.
template <int TYPE, bool HELD = true>
void launch_k(const Product& p, void* stream) {
    constexpr int kTokens = 8 * kGroups<TYPE>;
    const dim3 grid((unsigned) (p.w_rows / kKRows), (unsigned) ((p.max_rows + kTokens - 1) / kTokens), (unsigned) p.n);
    const auto run = [&](const auto& experts) {
        using Experts = std::decay_t<decltype(experts)>;
        sm61_prompt_mmq_k<TYPE, Experts, HELD><<<grid, dim3(32, 8), Shared<TYPE>::kBytes, (cudaStream_t) stream>>>(
            experts, (const int*) p.xq, p.ids, p.bounds, p.dst, (int) (p.w_cols / QK_K), (int) p.total_rows,
            (int) p.ld_dst);
    };
    if (p.tab == nullptr) {
        run(Gathered{(const char*) p.w, (int64_t) p.expert_bytes});
        return;
    }
    InPlace at{};
    for (int z = 0; z < p.n; ++z) at.p[z] = (const char*) p.tab->p[z];
    run(at);
}

}  // namespace strata::prefill::mmq::sm61
