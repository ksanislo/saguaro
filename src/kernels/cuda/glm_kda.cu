// src/kernels/cuda/glm_kda.cu - the glm5-next KDA pieces.  See glm_kda.hpp for the math and layouts.
//
// Five kernels:
//
//   conv       one thread per (channel, token): the d_conv taps read x_proj where the window is
//              inside the sequence and the state columns where it is not, then SiLU.  READS the
//              history only - the slide is a separate kernel, because an in-place slide while
//              earlier tokens' threads still read the old columns is a race.
//   conv_slide one thread per channel: the history becomes the last (d_conv-1) columns of
//              [state | x_proj], oldest first; values are staged in registers before the write.
//   gate       one thread per output element: the lower-bound squash, reshaping (d_inner, T) into
//              (head_dim, n_head, T) on the way through.
//   recurrence ONE BLOCK PER HEAD, tokens looped INSIDE the block (the state is carried by the
//              block, so the sequential dependency never leaves the SM).  Phases per token,
//              __syncthreads between: key-axis row scale -> u = S^T k (one thread per j, reducing
//              over the key axis - strided, and fine at decode sizes) -> delta -> outer update ->
//              o = S^T q.  The 1/sqrt(dv) scale lands on o here, like ggml's kernel.
//   out_gate   one thread per (head, token): two passes over head_dim - the sum of squares for the
//              RMS, then the normed-and-gated write.
//
// All arithmetic f32; the parity harness holds the kernels to ref/glm.py's f64 loop at f32 tolerance.
#include "saguaro/kernels/glm_kda.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace maya::kernels {
namespace {

constexpr int KD_THREADS = 256;
constexpr int KD_MAX_D_CONV = 16;   // the slide's register staging

__device__ __forceinline__ float dsigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__global__ void glm_kda_conv_kernel(const float* __restrict__ x_proj, const float* __restrict__ conv_w,
                                    const float* __restrict__ conv_state, int d_inner, int d_conv, int T,
                                    float* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = d_inner * T;
    if (idx >= total) return;
    const int c = idx % d_inner;      // ggml order: features fastest
    const int t = idx / d_inner;
    const int hist = d_conv - 1;

    float acc = 0.0f;
    for (int tap = 0; tap < d_conv; ++tap) {
        const int src = t - hist + tap;
        const float x = src >= 0 ? x_proj[(size_t) src * d_inner + c]
                                 : conv_state[(size_t)(src + hist) + (size_t) hist * c];
        acc += conv_w[(size_t) tap + (size_t) d_conv * c] * x;
    }
    out[(size_t) t * d_inner + c] = acc / (1.0f + __expf(-acc));   // silu
}

__global__ void glm_kda_conv_slide_kernel(const float* __restrict__ x_proj, float* __restrict__ conv_state,
                                          int d_inner, int d_conv, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_inner) return;
    const int hist = d_conv - 1;
    float nv[KD_MAX_D_CONV];
    for (int j = 0; j < hist; ++j) {
        const int src = T - hist + j;   // may still reach into the old state when T < hist
        nv[j] = src >= 0 ? x_proj[(size_t) src * d_inner + c]
                         : conv_state[(size_t)(src + hist) + (size_t) hist * c];
    }
    for (int j = 0; j < hist; ++j) conv_state[(size_t) j + (size_t) hist * c] = nv[j];
}

__global__ void glm_kda_gate_kernel(const float* __restrict__ g, const float* __restrict__ ssm_a,
                                    float lower_bound, int head_dim, int n_head, int T,
                                    float* __restrict__ g1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = head_dim * n_head * T;
    if (idx >= total) return;
    const int e = idx % head_dim;
    const int h = (idx / head_dim) % n_head;
    const int t = idx / (head_dim * n_head);
    // g arrives (d_inner, T) in ggml head order: row e + head_dim*h
    const float v = g[(size_t)(e + head_dim * h) + (size_t) t * head_dim * n_head];
    g1[idx] = lower_bound * dsigmoid(-v * ssm_a[h]);
}

__global__ void glm_kda_recurrence_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                          const float* __restrict__ v, const float* __restrict__ g1,
                                          const float* __restrict__ beta, float* __restrict__ state,
                                          int n_head, int head_dim, int T, float* __restrict__ out) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int dk = head_dim;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float scale = rsqrtf((float) dk);

    float* S = state + (size_t) h * dk * dk;   // S[i*dk + j], row i = KEY axis
    extern __shared__ float smem[];            // u (dk) then delta (dk)
    float* s_u = smem;
    float* s_delta = smem + dk;

    for (int t = 0; t < T; ++t) {
        const float* qt = q + ((size_t) t * n_head + h) * dk;
        const float* kt = k + ((size_t) t * n_head + h) * dk;
        const float* vt = v + ((size_t) t * n_head + h) * dk;
        const float* gt = g1 + ((size_t) t * n_head + h) * dk;
        const float b = beta[(size_t) t * n_head + h];

        // the gate scales the KEY axis: S[i][:] *= exp(g1[i])
        for (int i = tid; i < dk; i += nt) {
            const float decay = __expf(gt[i]);
            for (int j = 0; j < dk; ++j) S[(size_t) i * dk + j] *= decay;
        }
        __syncthreads();

        // u[j] = sum_i S[i][j] * k[i]   (= (S^T k)[j])
        for (int j = tid; j < dk; j += nt) {
            float acc = 0.0f;
            for (int i = 0; i < dk; ++i) acc += S[(size_t) i * dk + j] * kt[i];
            s_u[j] = acc;
        }
        __syncthreads();

        // delta[j] = beta * (v[j] - u[j])
        for (int j = tid; j < dk; j += nt) s_delta[j] = b * (vt[j] - s_u[j]);
        __syncthreads();

        // S[i][j] += k[i] * delta[j]
        for (int idx = tid; idx < dk * dk; idx += nt) {
            const int i = idx / dk, j = idx % dk;
            S[(size_t) i * dk + j] += kt[i] * s_delta[j];
        }
        __syncthreads();

        // o[j] = (1/sqrt(dk)) * sum_i S[i][j] * q[i]   (= (1/sqrt(dv)) * (S^T q)[j])
        for (int j = tid; j < dk; j += nt) {
            float acc = 0.0f;
            for (int i = 0; i < dk; ++i) acc += S[(size_t) i * dk + j] * qt[i];
            out[((size_t) t * n_head + h) * dk + j] = acc * scale;
        }
        __syncthreads();
    }
}

__global__ void glm_kda_out_gate_kernel(const float* __restrict__ o, const float* __restrict__ norm_w,
                                        const float* __restrict__ g2, int head_dim, int n_head, int T,
                                        float eps, float* __restrict__ gated) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_head * T) return;
    const int h = idx % n_head;
    const int t = idx / n_head;
    const float* ot = o + ((size_t) t * n_head + h) * head_dim;
    const float* gt = g2 + ((size_t) t * n_head + h) * head_dim;

    float ss = 0.0f;
    for (int e = 0; e < head_dim; ++e) ss += ot[e] * ot[e];
    const float inv = rsqrtf(ss / (float) head_dim + eps);
    for (int e = 0; e < head_dim; ++e)
        gated[((size_t) t * n_head + h) * head_dim + e] = ot[e] * inv * norm_w[e] * dsigmoid(gt[e]);
}

// (ling-kernels-145 step 2) The fused decode KDA (one launch: causal conv1d + SiLU + L2 norm + the
// full-width decay gate) and its recurrence with the head RMSNorm * norm_w * sigmoid(g2) + Q8 output,
// plus the window / rollback / exact-commit variants a draft verification runs (W <= 4).  Moved from
// src/ling/ling_kernels.cu verbatim - the same launches (the grids and block sizes the engine uses) and
// the same bits.  These are Ling's fused forms; the glm5-next one-token pieces above (glm_kda_conv /
// _gate / _recurrence / _out_gate) are untouched - no family that did not use the fused forms gets them.

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float sigmoid_exact(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ void q8_store_warp(float v, size_t at, int8_t* __restrict__ q, float* __restrict__ d) {
    const float am = warp_max_f(fabsf(v));
    const float sc = am / 127.0f;
    q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if ((threadIdx.x & 31) == 0) d[at >> 5] = sc;
}

// ---- KDA prep (grid: (n_head, 4), block: 128) ----
__global__ void __launch_bounds__(128)
    kda_prep_full_kernel(const float* __restrict__ q_in, const float* __restrict__ k_in,
                         const float* __restrict__ v_in, const float* __restrict__ f_in,
                         const float* __restrict__ conv_q, const float* __restrict__ conv_k,
                         const float* __restrict__ conv_v, float* __restrict__ conv_state,
                         const float* __restrict__ ssm_a, float lb, float eps, int n_head, int head_dim, int d_conv,
                         float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
                         float* __restrict__ g1_out) {
    const int h = blockIdx.x;
    const int role = blockIdx.y;
    const int tid = threadIdx.x;
    const int d_inner = n_head * head_dim;
    if (tid >= head_dim) return;
    const int c = h * head_dim + tid;

    if (role == 3) {
        const float v = f_in[c] * ssm_a[h];
        g1_out[c] = lb * sigmoid_exact(v);
        return;
    }

    const float* in = role == 0 ? q_in : (role == 1 ? k_in : v_in);
    const float* cw = role == 0 ? conv_q : (role == 1 ? conv_k : conv_v);
    float* out = role == 0 ? q_out : (role == 1 ? k_out : v_out);
    const int hist = d_conv - 1;
    float* st = conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
    const float* w = cw + (size_t) d_conv * c;

    const float xp = in[c];
    float acc = 0.0f;
    for (int tap = 0; tap < hist; ++tap) acc += w[tap] * st[tap];
    acc += w[hist] * xp;
    float y = acc * sigmoid_exact(acc);
    for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
    st[hist - 1] = xp;

    if (role < 2) {
        __shared__ double ssum[4];
        const double wv = warp_sum_d((double) y * (double) y);
        if ((tid & 31) == 0) ssum[tid >> 5] = wv;
        __syncthreads();
        const double total = ssum[0] + ssum[1] + ssum[2] + ssum[3];
        y *= 1.0f / fmaxf(sqrtf((float) total), eps);
    }
    out[c] = y;
}

// ---- KDA recurrence + out gate + Q8 (grid: n_head, block: 256, HD == 128) ----
__global__ void __launch_bounds__(256)
    kda_rec_q8_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                      const float* __restrict__ g1, const float* __restrict__ beta_raw, float* __restrict__ state,
                      const float* __restrict__ g2, const float* __restrict__ norm_w, float eps,
                      int8_t* __restrict__ xq_out, float* __restrict__ xd_out, float* __restrict__ raw_o_opt) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int j = t & (HD - 1);
    const int half = t >> 7;

    __shared__ float sq[HD], sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];
    __shared__ float sred[4];

    if (t < HD) {
        sq[t] = q[h * HD + t];
        sk[t] = k[h * HD + t];
        sdec[t] = expf(g1[h * HD + t]);
    }
    const float b = sigmoid_exact(beta_raw[h]);
    __syncthreads();

    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
    float A = 0.0f;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) {
        const int i = half * 64 + ii;
        const float s = Sh[i * HD + j] * sdec[i];
        reg[ii] = s;
        A += s * sk[i];
    }
    sacc[half][j] = A;
    __syncthreads();

    if (half == 0) sdel[j] = b * (v[h * HD + j] - (sacc[0][j] + sacc[1][j]));
    __syncthreads();

    const float dl = sdel[j];
    float O = 0.0f;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) {
        const int i = half * 64 + ii;
        const float s2 = reg[ii] + sk[i] * dl;
        Sh[i * HD + j] = s2;
        O += s2 * sq[i];
    }
    sacc[half][j] = O;
    __syncthreads();

    float o_val = 0.0f;
    if (half == 0) {
        o_val = (sacc[0][j] + sacc[1][j]) * rsqrtf((float) HD);
        if (raw_o_opt != nullptr) raw_o_opt[h * HD + j] = o_val;
        const float wsum = warp_sum_f(o_val * o_val);
        if ((j & 31) == 0) sred[j >> 5] = wsum;
    }
    __syncthreads();
    if (half == 0) {
        const float ss = sred[0] + sred[1] + sred[2] + sred[3];
        const float inv = rsqrtf(ss / (float) HD + eps);
        const float gv = o_val * inv * norm_w[j] * sigmoid_exact(g2[h * HD + j]);
        q8_store_warp(gv, (size_t) h * HD + j, xq_out, xd_out);
    }
}

// ---- Windowed KDA prep + rollback + register-resident recurrence + exact commit (W <= 4) ----
__global__ void __launch_bounds__(128)
    kda_prep_window_kernel(const float* __restrict__ q_in, const float* __restrict__ k_in,
                           const float* __restrict__ v_in, const float* __restrict__ f_in,
                           const float* __restrict__ conv_q, const float* __restrict__ conv_k,
                           const float* __restrict__ conv_v, float* __restrict__ conv_state,
                           float* __restrict__ conv_bak, const float* __restrict__ ssm_a, float lb, float eps, int W,
                           int n_head, int head_dim, int d_conv, float* __restrict__ q_out, float* __restrict__ k_out,
                           float* __restrict__ v_out, float* __restrict__ g1_out) {
    const int h = blockIdx.x;
    const int role = blockIdx.y;
    const int tid = threadIdx.x;
    const int d_inner = n_head * head_dim;
    if (tid >= head_dim) return;
    const int c = h * head_dim + tid;

    if (role == 3) {
        const float sa = ssm_a[h];
        for (int t = 0; t < W; ++t) {
            const float v = f_in[(size_t) t * d_inner + c] * sa;
            g1_out[(size_t) t * d_inner + c] = lb * sigmoid_exact(v);
        }
        return;
    }

    const float* in = role == 0 ? q_in : (role == 1 ? k_in : v_in);
    const float* cw = role == 0 ? conv_q : (role == 1 ? conv_k : conv_v);
    float* out = role == 0 ? q_out : (role == 1 ? k_out : v_out);
    const int hist = d_conv - 1;
    const size_t st_off = (size_t) role * d_inner * hist + (size_t) hist * c;
    float* st = conv_state + st_off;
    const float* w = cw + (size_t) d_conv * c;

    float sh[4];
    for (int tap = 0; tap < hist; ++tap) {
        sh[tap] = st[tap];
        if (conv_bak != nullptr) conv_bak[st_off + tap] = sh[tap];
    }
    float wt[4];
    for (int tap = 0; tap < d_conv; ++tap) wt[tap] = w[tap];

    __shared__ double ssum[4];
    for (int t = 0; t < W; ++t) {
        const float xp = in[(size_t) t * d_inner + c];
        float acc = 0.0f;
        for (int tap = 0; tap < hist; ++tap) acc += wt[tap] * sh[tap];
        acc += wt[hist] * xp;
        float y = acc * sigmoid_exact(acc);
        for (int j = 0; j + 1 < hist; ++j) sh[j] = sh[j + 1];
        sh[hist - 1] = xp;

        if (role < 2) {
            const double wv = warp_sum_d((double) y * (double) y);
            if ((tid & 31) == 0) ssum[tid >> 5] = wv;
            __syncthreads();
            const double total = ssum[0] + ssum[1] + ssum[2] + ssum[3];
            y *= 1.0f / fmaxf(sqrtf((float) total), eps);
            __syncthreads();
        }
        out[(size_t) t * d_inner + c] = y;
    }
    for (int tap = 0; tap < hist; ++tap) st[tap] = sh[tap];
}

__global__ void __launch_bounds__(128)
    kda_conv_rollback_kernel(const float* __restrict__ conv_bak, const float* __restrict__ q_in,
                             const float* __restrict__ k_in, const float* __restrict__ v_in, int a, int n_head,
                             int head_dim, int d_conv, float* __restrict__ conv_state) {
    const int h = blockIdx.x;
    const int role = blockIdx.y;
    const int tid = threadIdx.x;
    const int d_inner = n_head * head_dim;
    if (tid >= head_dim) return;
    const int c = h * head_dim + tid;
    const int hist = d_conv - 1;
    const size_t st_off = (size_t) role * d_inner * hist + (size_t) hist * c;
    const float* in = role == 0 ? q_in : (role == 1 ? k_in : v_in);

    float sh[4];
    for (int tap = 0; tap < hist; ++tap) sh[tap] = conv_bak[st_off + tap];
    for (int t = 0; t < a; ++t) {
        for (int j = 0; j + 1 < hist; ++j) sh[j] = sh[j + 1];
        sh[hist - 1] = in[(size_t) t * d_inner + c];
    }
    for (int tap = 0; tap < hist; ++tap) conv_state[st_off + tap] = sh[tap];
}

__global__ void __launch_bounds__(256)
    kda_rec_window_q8_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                             const float* __restrict__ g1, const float* __restrict__ beta_raw,
                             const float* __restrict__ state, float* __restrict__ state_tmp,
                             const float* __restrict__ g2, const float* __restrict__ norm_w, float eps, int W,
                             int n_head, int8_t* __restrict__ xq_out, float* __restrict__ xd_out) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t_idx = threadIdx.x;
    const int j = t_idx & (HD - 1);
    const int half = t_idx >> 7;
    const int DI = n_head * HD;

    __shared__ float sq[HD], sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];
    __shared__ float sred[4];

    const float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) reg[ii] = Sh[(half * 64 + ii) * HD + j];

    for (int step = 0; step < W; ++step) {
        const size_t base = (size_t) step * DI + (size_t) h * HD;
        if (t_idx < HD) {
            sq[t_idx] = q[base + t_idx];
            sk[t_idx] = k[base + t_idx];
            sdec[t_idx] = expf(g1[base + t_idx]);
        }
        const float b = sigmoid_exact(beta_raw[(size_t) step * n_head + h]);
        __syncthreads();

        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float sv = reg[ii] * sdec[i];
            reg[ii] = sv;
            A += sv * sk[i];
        }
        sacc[half][j] = A;
        __syncthreads();

        if (half == 0) sdel[j] = b * (v[base + j] - (sacc[0][j] + sacc[1][j]));
        __syncthreads();

        const float dl = sdel[j];
        float O = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s2 = reg[ii] + sk[i] * dl;
            reg[ii] = s2;
            O += s2 * sq[i];
        }
        sacc[half][j] = O;
        __syncthreads();

        float o_val = 0.0f;
        if (half == 0) {
            o_val = (sacc[0][j] + sacc[1][j]) * rsqrtf((float) HD);
            const float wsum = warp_sum_f(o_val * o_val);
            if ((j & 31) == 0) sred[j >> 5] = wsum;
        }
        __syncthreads();
        if (half == 0) {
            const float ss = sred[0] + sred[1] + sred[2] + sred[3];
            const float inv = rsqrtf(ss / (float) HD + eps);
            const float gv = o_val * inv * norm_w[j] * sigmoid_exact(g2[base + j]);
            q8_store_warp(gv, base + j, xq_out, xd_out);
        }
        __syncthreads();
    }

    float* Sd = state_tmp + (size_t) h * HD * HD;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) Sd[(half * 64 + ii) * HD + j] = reg[ii];
}

__global__ void __launch_bounds__(256)
    kda_replay_state_kernel(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ g1,
                            const float* __restrict__ beta_raw, float* __restrict__ state, int a, int n_head) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t_idx = threadIdx.x;
    const int j = t_idx & (HD - 1);
    const int half = t_idx >> 7;
    const int DI = n_head * HD;

    __shared__ float sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];

    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) reg[ii] = Sh[(half * 64 + ii) * HD + j];

    for (int step = 0; step < a; ++step) {
        const size_t base = (size_t) step * DI + (size_t) h * HD;
        if (t_idx < HD) {
            sk[t_idx] = k[base + t_idx];
            sdec[t_idx] = expf(g1[base + t_idx]);
        }
        const float b = sigmoid_exact(beta_raw[(size_t) step * n_head + h]);
        __syncthreads();

        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float sv = reg[ii] * sdec[i];
            reg[ii] = sv;
            A += sv * sk[i];
        }
        sacc[half][j] = A;
        __syncthreads();

        if (half == 0) sdel[j] = b * (v[base + j] - (sacc[0][j] + sacc[1][j]));
        __syncthreads();

        const float dl = sdel[j];
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            reg[ii] += sk[i] * dl;
        }
        __syncthreads();
    }
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) Sh[(half * 64 + ii) * HD + j] = reg[ii];
}

}  // namespace

void glm_kda_conv(const float* x_proj, const float* conv_w, float* conv_state, int d_inner, int d_conv,
                  int T, float* out, void* stream) {
    if (d_inner <= 0 || d_conv <= 1 || T <= 0) return;
    if (d_conv > KD_MAX_D_CONV + 1) {
        std::fprintf(stderr, "glm_kda_conv: d_conv %d exceeds the kernel's %d\n", d_conv, KD_MAX_D_CONV + 1);
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    const int total = d_inner * T;
    glm_kda_conv_kernel<<<(total + KD_THREADS - 1) / KD_THREADS, KD_THREADS, 0, st>>>(x_proj, conv_w,
                                                                                      conv_state, d_inner, d_conv,
                                                                                      T, out);
    glm_kda_conv_slide_kernel<<<(d_inner + KD_THREADS - 1) / KD_THREADS, KD_THREADS, 0, st>>>(x_proj,
                                                                                              conv_state, d_inner,
                                                                                              d_conv, T);
}

void glm_kda_gate(const float* g, const float* ssm_a, float lower_bound, int head_dim, int n_head, int T,
                  float* g1, void* stream) {
    if (head_dim <= 0 || n_head <= 0 || T <= 0) return;
    const int total = head_dim * n_head * T;
    glm_kda_gate_kernel<<<(total + KD_THREADS - 1) / KD_THREADS, KD_THREADS, 0, (cudaStream_t) stream>>>(
        g, ssm_a, lower_bound, head_dim, n_head, T, g1);
}

void glm_kda_recurrence(const float* q, const float* k, const float* v, const float* g1, const float* beta,
                        float* state, int n_head, int head_dim, int T, float* out, void* stream) {
    if (n_head <= 0 || head_dim <= 0 || T <= 0) return;
    if (head_dim > KD_THREADS) {
        std::fprintf(stderr, "glm_kda_recurrence: head_dim %d exceeds the kernel's %d threads\n", head_dim,
                     KD_THREADS);
        std::exit(1);
    }
    const size_t smem = (size_t) 2 * head_dim * sizeof(float);
    glm_kda_recurrence_kernel<<<n_head, KD_THREADS, smem, (cudaStream_t) stream>>>(q, k, v, g1, beta, state,
                                                                                   n_head, head_dim, T, out);
}

void glm_kda_out_gate(const float* o, const float* norm_w, const float* g2, int head_dim, int n_head, int T,
                      float eps, float* gated, void* stream) {
    if (head_dim <= 0 || n_head <= 0 || T <= 0) return;
    const int total = n_head * T;
    glm_kda_out_gate_kernel<<<(total + KD_THREADS - 1) / KD_THREADS, KD_THREADS, 0, (cudaStream_t) stream>>>(
        o, norm_w, g2, head_dim, n_head, T, eps, gated);
}


// (ling-kernels-145 step 2) The fused + window KDA host entries, moved from src/ling/ling_kernels.cu
// verbatim - the same launches and arguments.  The stream parameter follows this file's convention
// (void* stream, cast to cudaStream_t at the launch); kda_rec_q8 / kda_rec_window_q8 carry head_dim
// unused (the kernels are head_dim == 128), as before.

void kda_prep_full(const float* q_in, const float* k_in, const float* v_in, const float* f_in, const float* conv_q,
                   const float* conv_k, const float* conv_v, float* conv_state, const float* ssm_a, float lb, float eps,
                   int n_head, int head_dim, int d_conv, float* q_out, float* k_out, float* v_out, float* g1_out,
                   void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    kda_prep_full_kernel<<<dim3((unsigned) n_head, 4u), 128, 0, s>>>(
        q_in, k_in, v_in, f_in, conv_q, conv_k, conv_v, conv_state, ssm_a, lb, eps, n_head, head_dim, d_conv, q_out,
        k_out, v_out, g1_out);
}

void kda_rec_q8(const float* q, const float* k, const float* v, const float* g1, const float* beta_raw, float* state,
                const float* g2, const float* norm_w, float eps, int n_head, int head_dim, int8_t* xq_out,
                float* xd_out, float* raw_o_opt, void* stream) {
    (void) head_dim;
    cudaStream_t s = (cudaStream_t) stream;
    kda_rec_q8_kernel<<<(unsigned) n_head, 256, 0, s>>>(q, k, v, g1, beta_raw, state, g2, norm_w, eps, xq_out, xd_out,
                                                        raw_o_opt);
}

void kda_prep_window(const float* q_in, const float* k_in, const float* v_in, const float* f_in, const float* conv_q,
                     const float* conv_k, const float* conv_v, float* conv_state, float* conv_bak, const float* ssm_a,
                     float lb, float eps, int W, int n_head, int head_dim, int d_conv, float* q_out, float* k_out,
                     float* v_out, float* g1_out, void* stream) {
    if (W <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    kda_prep_window_kernel<<<dim3((unsigned) n_head, 4u), 128, 0, s>>>(
        q_in, k_in, v_in, f_in, conv_q, conv_k, conv_v, conv_state, conv_bak, ssm_a, lb, eps, W, n_head, head_dim,
        d_conv, q_out, k_out, v_out, g1_out);
}

void kda_conv_rollback(const float* conv_bak, const float* q_in, const float* k_in, const float* v_in, int a,
                       int n_head, int head_dim, int d_conv, float* conv_state, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    kda_conv_rollback_kernel<<<dim3((unsigned) n_head, 3u), 128, 0, s>>>(
        conv_bak, q_in, k_in, v_in, a, n_head, head_dim, d_conv, conv_state);
}

void kda_rec_window_q8(const float* q, const float* k, const float* v, const float* g1, const float* beta_raw,
                       const float* state, float* state_tmp, const float* g2, const float* norm_w, float eps, int W,
                       int n_head, int head_dim, int8_t* xq_out, float* xd_out, void* stream) {
    (void) head_dim;
    if (W <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    kda_rec_window_q8_kernel<<<(unsigned) n_head, 256, 0, s>>>(
        q, k, v, g1, beta_raw, state, state_tmp, g2, norm_w, eps, W, n_head, xq_out, xd_out);
}

void kda_commit_window(const float* k, const float* v, const float* g1, const float* beta_raw, float* state,
                       const float* state_tmp, int a, int W, int n_head, int head_dim, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (a == W) {
        const size_t bytes = (size_t) n_head * (size_t) head_dim * (size_t) head_dim * sizeof(float);
        cudaMemcpyAsync(state, state_tmp, bytes, cudaMemcpyDeviceToDevice, s);
        return;
    }
    kda_replay_state_kernel<<<(unsigned) n_head, 256, 0, s>>>(k, v, g1, beta_raw, state, a, n_head);
}

}  // namespace maya::kernels
