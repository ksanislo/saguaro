// src/kernels/cuda/router_sigmoid.cu - the glm5-next MoE router.  See router_sigmoid.hpp for the math.
//
// The same one-block-per-token shape as router_top10.cu, and simpler: sigmoid needs no max
// subtraction (it is bounded in (0, 1)), so there is no tree reduction at all - the kernel is
//
//     parallel : p[e] = sigmoid(l[e]);  sel[e] = p[e] + bias[e]
//     parallel : rank(e) over sel, the SAME stable-descending rank formula router_top10 uses
//     one thread: gather w in rank order, sum it ascending in double, clamp at 2**-14, scale
//
// The rank formula is reproduced exactly because it IS the tie rule:
//
//     rank(e) = #{ f : sel[f] > sel[e] }  +  #{ f < e : sel[f] == sel[e] }
//
// which is "stable argsort of -sel, ties by ascending index" - what ref/glm.py's top_k_desc
// produces with numpy's stable sort.  The bias is applied to sel ONLY; the gathered weights are
// the unbiased p (router_sigmoid.hpp's trap).
#include "saguaro/kernels/router_sigmoid.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace maya::kernels {
namespace {

constexpr int RS_MAX_THREADS = 512;

__global__ void router_sigmoid_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                      int n_tokens, int n_expert, int k, float w_scale, int norm_w,
                                      int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ float s_mem[];      // p (n_expert) then sel (n_expert)
    float* s_p = s_mem;
    float* s_sel = s_mem + n_expert;

    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* l = logits + (size_t) t * n_expert;
    // the bias is a PER-LAYER parameter (ffn_exp_probs_b, n_expert values) broadcast across tokens
    const float* b = bias;

    for (int e = tid; e < n_expert; e += nt) {
        const float x = l[e];
        const float p = 1.0f / (1.0f + expf(-x));
        s_p[e] = p;
        s_sel[e] = b ? p + b[e] : p;
    }
    __syncthreads();

    // the selection, by rank over sel
    for (int e = tid; e < n_expert; e += nt) {
        const float v = s_sel[e];
        int rank = 0;
        for (int f = 0; f < n_expert; ++f) {
            const float u = s_sel[f];
            rank += u > v ? 1 : 0;
            rank += (f < e && u == v) ? 1 : 0;
        }
        if (rank < k) {
            ids[(size_t) t * k + rank] = e;
        }
    }
    __syncthreads();

    // the weights, from the UNBIASED p, in rank order, summed ascending on one thread
    if (tid == 0) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += (double) s_p[ids[(size_t) t * k + i]];
        const float inv = (float) (norm_w ? 1.0 / fmax(sum, 6.103515625e-5) : 1.0);
        for (int i = 0; i < k; ++i) weights[(size_t) t * k + i] = (float) ((double) s_p[ids[(size_t) t * k + i]] * inv * w_scale);
    }
}

// (ling-kernels-145 step 1) The grouped sigmoid MoE router (Ling-3.2-air / bailingmoe3): the same
// unbiased-sigmoid / bias-for-selection / 2**-14-clamp semantics as router_sigmoid above, in the
// grouped form Ling's engine runs - top-2 sum per group, the top n_group_used groups kept, the top
// n_used experts by sel, deterministic lower-index tie-breaking matching ref/ling.py.  Moved here
// from src/ling/ling_kernels.cu verbatim (the same launches, the same bits); the engine and the
// model host now call it from here (router_sigmoid.hpp declares it).

__device__ __forceinline__ float sigmoid_exact(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ bool r_better(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ void warp_best(float& v, int& id) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (r_better(ov, oi, v, id)) {
            v = ov;
            id = oi;
        }
    }
}

__global__ void __launch_bounds__(256)
    router_grouped_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_exp, int n_used,
                          int n_group, int n_group_used, int w_norm, float w_scale, int* __restrict__ ids_out,
                          float* __restrict__ w_out, int* __restrict__ err_flag) {
    __shared__ float sp[512];
    __shared__ int s_bad;
    if (threadIdx.x == 0) s_bad = 0;
    __shared__ float sv[512];
    __shared__ float gscore[16];
    __shared__ int gslot[16];
    __shared__ float cand_v[64];
    __shared__ int cand_id[64];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const float* lr = logits + (size_t) t * n_exp;

    // Fast 3-barrier path for Ling (n_group <= 8, per == 64, n_group_used * n_used <= 32)
    if (n_group > 1 && n_group <= 8 && n_exp == n_group * 64 && n_group_used * n_used <= 32) {
        if (w < n_group) {
            const int a_id = w * 64 + lane;
            const int b_id = a_id + 32;
            const float la = lr[a_id];
            const float lb = lr[b_id];
            if (!isfinite(la) || !isfinite(lb)) atomicOr(&s_bad, 1);
            const float pa = isfinite(la) ? sigmoid_exact(la) : 0.0f;
            const float pb = isfinite(lb) ? sigmoid_exact(lb) : 0.0f;
            sp[a_id] = pa;
            sp[b_id] = pb;
            float va = pa + (bias != nullptr ? bias[a_id] : 0.0f);
            float vb = pb + (bias != nullptr ? bias[b_id] : 0.0f);

            // Top-1 in group w
            float bv1 = va;
            int bi1 = a_id;
            if (r_better(vb, b_id, bv1, bi1)) {
                bv1 = vb;
                bi1 = b_id;
            }
            warp_best(bv1, bi1);
            // Top-2 in group w
            float ra = (a_id == bi1) ? -INFINITY : va;
            float rb = (b_id == bi1) ? -INFINITY : vb;
            float bv2 = ra;
            int bi2 = a_id;
            if (r_better(rb, b_id, bv2, bi2)) {
                bv2 = rb;
                bi2 = b_id;
            }
            warp_best(bv2, bi2);
            if (lane == 0) {
                gscore[w] = bv1 + bv2;
                gslot[w] = -1;
            }
            __syncthreads();

            if (tid == 0) {
                for (int k = 0; k < n_group_used; ++k) {
                    int best = -1;
                    float best_v = -INFINITY;
                    for (int g = 0; g < n_group; ++g) {
                        if (gslot[g] >= 0) continue;
                        if (best < 0 || r_better(gscore[g], g, best_v, best)) {
                            best = g;
                            best_v = gscore[g];
                        }
                    }
                    if (best >= 0) gslot[best] = k;
                }
            }
            __syncthreads();

            const int gs = gslot[w];
            if (gs >= 0) {
                // Kept group warp finds its top-n_used purely in registers (zero __syncthreads!)
                for (int k = 0; k < n_used; ++k) {
                    float cv = va;
                    int ci = a_id;
                    if (r_better(vb, b_id, cv, ci)) {
                        cv = vb;
                        ci = b_id;
                    }
                    warp_best(cv, ci);
                    if (lane == 0) {
                        cand_v[gs * n_used + k] = cv;
                        cand_id[gs * n_used + k] = ci;
                    }
                    if (a_id == ci) va = -INFINITY;
                    if (b_id == ci) vb = -INFINITY;
                }
            }
            __syncthreads();

            if (w == 0) {
                const int n_cand = n_group_used * n_used;
                float mv = (lane < n_cand) ? cand_v[lane] : -INFINITY;
                int mi = (lane < n_cand) ? cand_id[lane] : 0x7fffffff;
                int* idr = ids_out + (size_t) t * n_used;
                float* wr = w_out + (size_t) t * n_used;
                int pk_id[16];
                float pk_p[16];
                float sum = 0.0f;
                for (int k = 0; k < n_used; ++k) {
                    float cv = mv;
                    int ci = mi;
                    warp_best(cv, ci);
                    if (lane == 0) {
                        pk_id[k] = ci;
                        const float p = sp[ci];
                        pk_p[k] = p;
                        sum += p;
                    }
                    if (mi == ci) mv = -INFINITY;
                }
                if (lane == 0) {
                    bool bad = (s_bad != 0) || !isfinite(sum);
                    const float inv = (w_norm != 0 && sum > 0.0f) ? (w_scale / sum) : w_scale;
                    if (!isfinite(inv)) bad = true;
                    for (int k = 0; k < n_used; ++k) {
                        if (pk_id[k] < 0 || pk_id[k] >= n_exp || !isfinite(pk_p[k])) bad = true;
                    }
                    if (bad) {
                        if (err_flag != nullptr) atomicExch(err_flag, 1);
                        for (int k = 0; k < n_used; ++k) {
                            idr[k] = 0;
                            wr[k] = 0.0f;
                        }
                    } else {
                        for (int k = 0; k < n_used; ++k) {
                            idr[k] = pk_id[k];
                            wr[k] = pk_p[k] * inv;
                        }
                    }
                }
            }
            return;
        }
        __syncthreads();
        __syncthreads();
        __syncthreads();
        return;
    }

    // Generic fallback for any other (n_exp <= 512, n_group, n_used)
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int e0 = tid;
    const int e1 = tid + 256;
    float p0 = 0.0f, v0 = -INFINITY;
    float p1 = 0.0f, v1 = -INFINITY;
    if (e0 < n_exp) {
        const float l0 = lr[e0];
        if (!isfinite(l0)) atomicOr(&s_bad, 1);
        p0 = isfinite(l0) ? sigmoid_exact(l0) : 0.0f;
        v0 = p0 + (bias != nullptr ? bias[e0] : 0.0f);
    }
    if (e1 < n_exp) {
        const float l1 = lr[e1];
        if (!isfinite(l1)) atomicOr(&s_bad, 1);
        p1 = isfinite(l1) ? sigmoid_exact(l1) : 0.0f;
        v1 = p1 + (bias != nullptr ? bias[e1] : 0.0f);
    }
    sp[e0] = p0;
    sv[e0] = v0;
    sp[e1] = p1;
    sv[e1] = v1;
    __syncthreads();

    if (n_group > 1) {
        const int per = n_exp / n_group;
        if (tid < n_group) {
            float b1 = -INFINITY, b2 = -INFINITY;
            const int g0 = tid * per, g1 = g0 + per;
            for (int e = g0; e < g1; ++e) {
                const float v = sv[e];
                if (v > b1) {
                    b2 = b1;
                    b1 = v;
                } else if (v > b2) {
                    b2 = v;
                }
            }
            gscore[tid] = b1 + b2;
            gslot[tid] = 0;
        }
        __syncthreads();
        if (tid == 0) {
            for (int k = 0; k < n_group_used; ++k) {
                int best = -1;
                float best_v = -INFINITY;
                for (int g = 0; g < n_group; ++g) {
                    if (gslot[g]) continue;
                    if (best < 0 || r_better(gscore[g], g, best_v, best)) {
                        best = g;
                        best_v = gscore[g];
                    }
                }
                if (best >= 0) gslot[best] = 1;
            }
        }
        __syncthreads();
        if (e0 < n_exp && !gslot[e0 / per]) v0 = -INFINITY;
        if (e1 < n_exp && !gslot[e1 / per]) v1 = -INFINITY;
    }

    int* idr = ids_out + (size_t) t * n_used;
    float* wr = w_out + (size_t) t * n_used;
    __shared__ int picked_id[16];
    __shared__ float picked_p[16];
    for (int k = 0; k < n_used; ++k) {
        float bv = v0;
        int bi = e0;
        if (r_better(v1, e1, bv, bi)) {
            bv = v1;
            bi = e1;
        }
        warp_best(bv, bi);
        if (lane == 0) {
            wv[w] = bv;
            wi[w] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float best_v = wv[0];
            int best_i = wi[0];
            for (int j = 1; j < 8; ++j) {
                if (r_better(wv[j], wi[j], best_v, best_i)) {
                    best_v = wv[j];
                    best_i = wi[j];
                }
            }
            picked_id[k] = best_i;
            picked_p[k] = sp[best_i];
            wi[0] = best_i;
        }
        __syncthreads();
        const int chosen = wi[0];
        if (e0 == chosen) v0 = -INFINITY;
        if (e1 == chosen) v1 = -INFINITY;
    }
    if (tid == 0) {
        float sum = 0.0f;
        bool bad = (s_bad != 0);
        for (int k = 0; k < n_used; ++k) {
            if (picked_id[k] < 0 || picked_id[k] >= n_exp || !isfinite(picked_p[k])) bad = true;
            sum += picked_p[k];
        }
        const float inv = (w_norm != 0 && sum > 0.0f) ? (w_scale / sum) : w_scale;
        if (!isfinite(sum) || !isfinite(inv)) bad = true;
        if (bad) {
            if (err_flag != nullptr) atomicExch(err_flag, 1);
            for (int k = 0; k < n_used; ++k) {
                idr[k] = 0;
                wr[k] = 0.0f;
            }
        } else {
            for (int k = 0; k < n_used; ++k) {
                idr[k] = picked_id[k];
                wr[k] = picked_p[k] * inv;
            }
        }
    }
}

}  // namespace

void router_sigmoid(const float* logits, const float* bias, int n_tokens, int n_expert, int k,
                    float w_scale, bool norm_w, int* ids, float* weights, void* stream) {
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (k > 64) {
        std::fprintf(stderr, "router_sigmoid: k %d exceeds the kernel's 64\n", k);
        std::exit(1);
    }
    if (n_expert > RS_MAX_THREADS) {
        std::fprintf(stderr, "router_sigmoid: n_expert %d is past the kernel's %d\n", n_expert, RS_MAX_THREADS);
        std::exit(1);
    }
    int threads = (n_expert + 31) & ~31;   // at least one full warp, like router_top10
    const size_t smem = (size_t) 2 * n_expert * sizeof(float);
    router_sigmoid_kernel<<<n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, bias, n_tokens, n_expert, k, w_scale, norm_w ? 1 : 0, ids, weights);
}


// (ling-kernels-145 step 1) The grouped router's host entry, moved from src/ling/ling_kernels.cu
// verbatim - the same launch (T blocks of 256, shared memory 0) and the same arguments.  err_flag:
// a device int the kernel sets to 1 when any logit is non-finite; that row then falls back to
// all-zero ids/weights.
void router_grouped(const float* logits, const float* bias, int T, int n_exp, int n_used, int n_group, int n_group_used,
                    bool w_norm, float w_scale, int* ids_out, float* w_out, void* stream, int* err_flag) {
    if (T <= 0) return;
    router_grouped_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(logits, bias, n_exp, n_used, n_group,
                                                                           n_group_used, w_norm ? 1 : 0, w_scale,
                                                                           ids_out, w_out, err_flag);
}

}  // namespace maya::kernels
