// q36_dflash.cu - see q36_dflash.cuh.
#include "q36_dflash.cuh"

#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>

namespace strata::qwen35::dflash {
namespace {

namespace K = strata::kernels;
constexpr int HD = 128;
constexpr int kChunk = 128;                      // keys per attention block
constexpr int kMaxChunks = (2047 + 8 + kChunk - 1) / kChunk;
constexpr int AS = 132, PS = 36;                 // smem strides (QFN's attention tiles)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dflash kernel ") + what + ": " + cudaGetErrorString(e));
}

__global__ void k_tap_mean(const float* __restrict__ x, int r0, int N, int hc, float* __restrict__ out, int64_t ld, int col) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float* xr = x + (size_t) (r0 + r) * hc * N + i;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += xr[(size_t) c * N];
    out[(size_t) r * ld + (size_t) col * N + i] = s / (float) hc;
}

__global__ void k_fill_pos(int32_t* __restrict__ d, int64_t p0, int n) {
    const int i = threadIdx.x;
    if (i < n) d[i] = (int32_t) (p0 + i);
}

__global__ void k_set_i32(int32_t* d, int32_t v) { *d = v; }

// the block's input rows: row 0 (the anchor's embedding: `row0`, or already in h when null), rows 1 .. 7 the mask's
__global__ void k_block_in(float* __restrict__ h, const float* __restrict__ row0, const float* __restrict__ mask, int N) {
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (r == 0) {
        if (row0) h[i] = row0[i];
    } else {
        h[(size_t) r * N + i] = mask[i];
    }
}

__device__ __forceinline__ void quant_block(float v, int blk, int col, int Kw, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    xq[(size_t) col * Kw + blk * 32 + lane] = (int8_t) __float2int_rn(v * inv);
    if (lane == 0) xd[(size_t) col * (Kw / 32) + blk] = d;
}

// ---- the block's attention: 8 rows x NH query heads over the context keys [lo, hi) (ring slots pos % R) and the block's
// own 8 keys (causal: row i sees block keys 0 .. i).  grid (NKV * G / 4, kMaxChunks), 128 threads: a block takes 4 query
// heads of one key head (32 queries) and 128 keys; QFN's tiling (S 4 x 4 per thread, online softmax, PV 4 x 8).
__global__ void __launch_bounds__(128) k_attn_part(const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
                                                   const float* __restrict__ kblk, const float* __restrict__ vblk, int s, int lo, int hi,
                                                   int ring, int window, int causal, int NH, int NKV, float* __restrict__ part) {
    __shared__ __align__(16) float Qs[32 * AS];
    __shared__ __align__(16) float Ks[32 * AS];
    __shared__ __align__(16) float Ps[32 * PS];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    const int G = NH / NKV, qb = G / 4;
    const int kvh = blockIdx.x / qb, h0 = kvh * G + (blockIdx.x % qb) * 4, chunk = blockIdx.y, tid = threadIdx.x;
    const int nctx = hi - lo;
    const int nkeys = nctx + 8;
    const int k_begin = chunk * kChunk;
    float* const pbase = part + (((size_t) chunk * gridDim.x + blockIdx.x) * 32) * 130;
    if (k_begin >= nkeys) {
        for (int i = tid; i < 32 * 130; i += 128) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
        return;
    }
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {   // Q: query a = row * 4 + g (head h0 + g), float4
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * NH + h0 + g) * HD + d4 * 4);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(&Qs[a * AS + d4 * 4]) = v;
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;
    const int k_end = min(k_begin + kChunk, nkeys);
    auto fetch = [&](int k0, float4 (&reg)[8], const float* rb, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(rb + ((size_t) kvh * ring + (lo + k) % ring) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * NKV + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            *reinterpret_cast<float4*>(&Ks[t * AS + d4 * 4]) = reg[u];
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put(kreg);
        fetch(k0, vreg, vring, vblk);
        __syncthreads();
        if (tid < 64) {
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < HD; d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS + d]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = qi >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window);        // s + row - p < window
                    else if (ok && causal) ok = (k - nctx) <= row;                 // the block's own keys, causal
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS + qi] = p;
                psum += p;
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < 32; ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = O[i][j];
    }
}

// the chunks' partials combined; row `row` of head h -> quant block h * 4 + d / 32 of the NH * 128 wide output row
__global__ void k_attn_merge(const float* __restrict__ part, int nblk, int NH, int NKV, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int a = blockIdx.x, blk = a >> 5, qi = a & 31, d = threadIdx.x;
    const int G = NH / NKV, qb = G / 4;
    const int h = (blk / qb) * G + (blk % qb) * 4 + (qi & 3), row = qi >> 2;
    float M = -INFINITY;
    for (int c = 0; c < kMaxChunks; ++c) M = fmaxf(M, part[(((size_t) c * nblk + blk) * 32 + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < kMaxChunks; ++c) {
        const float* p = part + (((size_t) c * nblk + blk) * 32 + qi) * 130;
        const float w = p[0] == -INFINITY ? 0.0f : __expf(p[0] - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    quant_block(L > 0.0f ? o / L : 0.0f, h * (HD / 32) + (d >> 5), row, NH * HD, xq, xd);
}

uint64_t tiled_bytes(int n_out, int n_in) { return (uint64_t) n_out * n_in + (uint64_t) n_out * (n_in / 32) * 2; }

using Clock = std::chrono::steady_clock;

}  // namespace

void tap_mean(const float* x, int r0, int n, int N, int hc, float* out, int64_t ld, int col, cudaStream_t st) {
    if (n <= 0) return;
    k_tap_mean<<<dim3((unsigned) ((N + 255) / 256), (unsigned) n), 256, 0, st>>>(x, r0, N, hc, out, ld, col);
    check("tap_mean");
}

Drafter::~Drafter() {
    if (dev_ < 0) return;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev_);
    cudaDeviceSynchronize();
    auto fr = [](void* p) { if (p) cudaFree(p); };
    for (void* p : {(void*) blob_, (void*) f32_, (void*) pred_, (void*) succ_, (void*) taps_, (void*) mask_, (void*) d_ipos_, (void*) rt_ctx_,
                    (void*) rt_blk_, (void*) xqp_, (void*) xq_, (void*) xdp_, (void*) fcy_, (void*) kc_, (void*) vc_, (void*) h_, (void*) xn_,
                    (void*) dyn_, (void*) q_, (void*) k_, (void*) v_, (void*) qn_, (void*) kb_, (void*) o_, (void*) gate_, (void*) up_, (void*) mlp_,
                    (void*) fn_, (void*) part_, (void*) logits_, (void*) topval_, (void*) hsel_, (void*) toptok_, (void*) out_tok_, (void*) out_prob_,
                    (void*) topscratch_})
        fr(p);
    for (Ring& r : ring_) {
        for (float* p : r.k) fr(p);
        for (float* p : r.v) fr(p);
    }
    if (h_out_) cudaFreeHost(h_out_);
    cudaSetDevice(prev);
}

bool Drafter::load(const std::string& dir, int device, int sessions, std::string& err) {
    const auto t0 = Clock::now();
    Checkpoint ck;
    if (!read_checkpoint(dir, ck, err)) return false;
    c_ = ck.cfg;
    dev_ = device;
    sess_ = std::max(1, sessions);
    int prev = 0;
    cudaGetDevice(&prev);
    struct Back { int d; ~Back() { cudaSetDevice(d); } } back{prev};
    if (cudaSetDevice(dev_) != cudaSuccess) { err = "dflash: no GPU " + std::to_string(dev_); return false; }
    const int N = c_.N, L = c_.L, G = N / c_.group, ntap = (int) c_.taps.size();
    // the matrices: Q8_0, tiled for df2_gemm
    struct Up { Mat* m; std::string name; };
    std::vector<Up> ups;
    uint64_t total = 0;
    auto add = [&](Mat& m, const std::string& name) {
        const Checkpoint::T* t = ck.find(name);
        m.n_out = (int) t->rows();
        m.n_in = (int) t->cols();
        m.off = total;
        total += (tiled_bytes(m.n_out, m.n_in) + 255) / 256 * 256;
        ups.push_back({&m, name});
    };
    lw_.assign((size_t) L, LayerW{});
    add(fc_, "fc.weight");
    add(hp_, "candidate_selector.hidden_projection.weight");
    for (int l = 0; l < L; ++l) {
        LayerW& w = lw_[(size_t) l];
        add(w.akp, lname(l, "attention_conv.kernel_projection.weight"));
        add(w.mkp, lname(l, "mlp_conv.kernel_projection.weight"));
        add(w.q, lname(l, "self_attn.q_proj.weight"));
        add(w.k, lname(l, "self_attn.k_proj.weight"));
        add(w.v, lname(l, "self_attn.v_proj.weight"));
        add(w.o, lname(l, "self_attn.o_proj.weight"));
        add(w.gate, lname(l, "mlp.gate_proj.weight"));
        add(w.up, lname(l, "mlp.up_proj.weight"));
        add(w.down, lname(l, "mlp.down_proj.weight"));
    }
    for (const Up& u : ups)
        if (u.m->n_in % 512 || u.m->n_out % 16) { err = "dflash: " + u.name + ": a shape df2_gemm does not take"; return false; }
    auto dmalloc = [&](void** p, size_t n) {
        if (cudaMalloc(p, n) != cudaSuccess) return false;
        vram_ += n;
        return true;
    };
    if (!dmalloc((void**) &blob_, total)) { err = "dflash: the drafter's matrices do not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    {
        size_t biggest = 0;
        for (const Up& u : ups) biggest = std::max<size_t>(biggest, (size_t) u.m->n_out * u.m->n_in / 32 * 34);
        std::vector<uint8_t> q8(biggest);
        uint8_t* tmp = nullptr;
        if (cudaMalloc((void**) &tmp, biggest) != cudaSuccess) { err = "dflash: upload scratch"; return false; }
        struct F { uint8_t* p; ~F() { cudaFree(p); } } tf{tmp};
        for (const Up& u : ups) {
            const int64_t cnt = (int64_t) u.m->n_out * u.m->n_in;
            quantize_q8_0(ck.bf16(u.name), u.m->n_out, u.m->n_in, q8.data());
            if (cudaMemcpy(tmp, q8.data(), (size_t) cnt / 32 * 34, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash: weight upload"; return false; }
            try {
                K::df2_q8_tile(tmp, blob_ + u.m->off, blob_ + u.m->off + (uint64_t) cnt, u.m->n_in, cnt / 32, nullptr);
            } catch (const std::exception& e) {
                err = e.what();
                return false;
            }
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash: weight tiling failed"; return false; }
        }
    }
    // f32: per layer in / post norm (N), q / k norm (HD), the two base kernels (2 ks N each); hidden_norm, norm
    const size_t per_layer = 2 * (size_t) N + 2 * HD + 4 * (size_t) c_.ks * N;
    std::vector<float> f((size_t) L * per_layer + 2 * (size_t) N);
    size_t at = 0;
    auto put = [&](const std::string& name) {
        const Checkpoint::T* t = ck.find(name);
        const uint16_t* b = ck.bf16(name);
        const size_t o = at;
        for (int64_t i = 0; i < t->count(); ++i) f[at++] = bf16_f32(b[i]);
        return o;
    };
    std::vector<std::array<size_t, 6>> offs((size_t) L);
    for (int l = 0; l < L; ++l)
        offs[(size_t) l] = {put(lname(l, "input_layernorm.weight")), put(lname(l, "post_attention_layernorm.weight")),
                            put(lname(l, "self_attn.q_norm.weight")), put(lname(l, "self_attn.k_norm.weight")),
                            put(lname(l, "attention_conv.base_kernel")), put(lname(l, "mlp_conv.base_kernel"))};
    const size_t o_hn = put("hidden_norm.weight"), o_fn = put("norm.weight");
    if (!dmalloc((void**) &f32_, f.size() * 4) || cudaMemcpy(f32_, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash: norms upload";
        return false;
    }
    for (int l = 0; l < L; ++l) {
        LayerW& w = lw_[(size_t) l];
        const auto& o = offs[(size_t) l];
        w.in_norm = f32_ + o[0]; w.post_norm = f32_ + o[1]; w.q_norm = f32_ + o[2]; w.k_norm = f32_ + o[3]; w.base_a = f32_ + o[4]; w.base_m = f32_ + o[5];
    }
    hidden_norm_ = f32_ + o_hn;
    final_norm_ = f32_ + o_fn;
    // the selector's codebooks stay bf16 (one row of each is read per candidate)
    const size_t cb = (size_t) c_.vocab * c_.rank * 2;
    if (!dmalloc((void**) &pred_, cb) || !dmalloc((void**) &succ_, cb) ||
        cudaMemcpy(pred_, ck.bf16("candidate_selector.predecessor_codebook"), cb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(succ_, ck.bf16("candidate_selector.successor_codebook"), cb, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash: the selector's codebooks do not fit in VRAM";
        return false;
    }
    // buffers (8 rows; the context projection reads up to ntap * N per row)
    const size_t B = kRows, kmax = (size_t) std::max(ntap * N, c_.I);
    const int nblk = c_.NKV * (c_.NH / c_.NKV) / 4;
    bool ok = dmalloc((void**) &mask_, (size_t) N * 4) &&
              dmalloc((void**) &d_ipos_, 32 * 4) && dmalloc((void**) &rt_ctx_, B * 128 * 4) && dmalloc((void**) &rt_blk_, B * 128 * 4) &&
              dmalloc((void**) &xqp_, kmax * B + 4096) && dmalloc((void**) &xdp_, (kmax / 32 * B + 64) * 4) &&
              dmalloc((void**) &xq_, K::native_q8_1_bytes(N, kRows) + 4096) && dmalloc((void**) &fcy_, B * N * 4) &&
              dmalloc((void**) &kc_, B * c_.NKV * HD * 4) && dmalloc((void**) &vc_, B * c_.NKV * HD * 4) && dmalloc((void**) &h_, B * N * 4) &&
              dmalloc((void**) &xn_, B * N * 4) && dmalloc((void**) &dyn_, B * 2 * c_.ks * G * 4) && dmalloc((void**) &q_, B * c_.NH * HD * 4) &&
              dmalloc((void**) &k_, B * c_.NKV * HD * 4) && dmalloc((void**) &v_, B * c_.NKV * HD * 4) && dmalloc((void**) &qn_, B * c_.NH * HD * 4) &&
              dmalloc((void**) &kb_, B * c_.NKV * HD * 4) && dmalloc((void**) &o_, B * N * 4) && dmalloc((void**) &gate_, B * c_.I * 4) &&
              dmalloc((void**) &up_, B * c_.I * 4) && dmalloc((void**) &mlp_, B * N * 4) && dmalloc((void**) &fn_, B * N * 4) &&
              dmalloc((void**) &part_, (size_t) kMaxChunks * nblk * 32 * 130 * 4) && dmalloc((void**) &topval_, kDrafts * 16 * 4) &&
              dmalloc((void**) &toptok_, kDrafts * 16 * 4) && dmalloc((void**) &hsel_, kDrafts * (size_t) c_.rank * 4) &&
              dmalloc((void**) &out_tok_, 16 * 4) && dmalloc((void**) &out_prob_, 16 * 4) &&
              dmalloc((void**) &topscratch_, (size_t) kDrafts * K::kDf2TopBlocks * K::kDf2TopK * 2 * 4);
    if (!ok) { err = "dflash: the drafter's buffers do not fit in VRAM"; return false; }
    cudaMemset(xqp_, 0, kmax * B + 4096);
    cudaMemset(xdp_, 0, (kmax / 32 * B + 64) * 4);
    h_out_n_ = 4 * 8;
    if (cudaHostAlloc((void**) &h_out_, (size_t) h_out_n_ * 32 * 4, cudaHostAllocPortable) != cudaSuccess) { err = "dflash: pinned output"; return false; }
    ring_.assign((size_t) sess_, Ring{});
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash: load"; return false; }
    std::fprintf(stderr, "saguaro dflash: %s: %d layers, hidden %d, %d / %d heads, window %d, %s block of %d, taps after layers", dir.c_str(), L, N,
                 c_.NH, c_.NKV, c_.window, c_.causal ? "causal" : "bidirectional", c_.block);
    for (int t : c_.taps) std::fprintf(stderr, " %d", t);
    std::fprintf(stderr, "; %.0f MiB of VRAM on GPU %d, loaded in %.1f s\n", (double) vram_ / 1048576.0, dev_,
                 std::chrono::duration<double>(Clock::now() - t0).count());
    return true;
}

bool Drafter::set_cap(int rows, std::string& err) {
    rows = std::max(kRows, rows);
    if (taps_ && rows <= cap_) return true;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev_);
    if (taps_) {
        cudaFree(taps_);
        vram_ -= (uint64_t) cap_ * tap_ld() * 4;
    }
    const size_t n = (size_t) rows * tap_ld() * 4;
    const bool ok = cudaMalloc((void**) &taps_, n) == cudaSuccess && cudaMemset(taps_, 0, n) == cudaSuccess;
    cudaSetDevice(prev);
    if (!ok) { taps_ = nullptr; err = "dflash: the tap rows do not fit in VRAM"; return false; }
    cap_ = rows;
    vram_ += n;
    return true;
}

bool Drafter::bind(int head_type, const void* head, int64_t rows, const float* mask_row, std::string& err) {
    if (!K::native_mmvq_supported(head_type)) { err = "dflash: the target head's type " + std::to_string(head_type) + " has no MMVQ kernel"; return false; }
    if ((rows + K::kDf2TopBlocks - 1) / K::kDf2TopBlocks > 4096 || rows < K::kDf2TopK || rows > c_.vocab) { err = "dflash: the head's rows do not fit the top-k"; return false; }
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev_);
    head_type_ = head_type;
    head_ = head;
    head_rows_ = rows;
    bool ok = true;
    if (!logits_) {
        ok = cudaMalloc((void**) &logits_, (size_t) kDrafts * rows * 4) == cudaSuccess;
        if (ok) vram_ += (size_t) kDrafts * rows * 4;
    }
    ok = ok && cudaMemcpy(mask_, mask_row, (size_t) c_.N * 4, cudaMemcpyDefault) == cudaSuccess;
    cudaSetDevice(prev);
    if (!ok) err = "dflash: the draft logits do not fit in VRAM";
    return ok;
}

bool Drafter::ring_of(int s, std::string& err) {
    if (s < 0 || s >= sess_) { err = "dflash: no session " + std::to_string(s); return false; }
    Ring& r = ring_[(size_t) s];
    if (!r.k.empty()) return true;
    const size_t n = (size_t) kRing * c_.NKV * HD * 4;
    for (int l = 0; l < c_.L; ++l) {
        float *k = nullptr, *v = nullptr;
        if (cudaMalloc((void**) &k, n) != cudaSuccess || cudaMalloc((void**) &v, n) != cudaSuccess) {
            if (k) cudaFree(k);
            err = "dflash: a conversation's K / V ring does not fit in VRAM";
            return false;
        }
        cudaMemsetAsync(k, 0, n);
        cudaMemsetAsync(v, 0, n);
        r.k.push_back(k);
        r.v.push_back(v);
        vram_ += 2 * n;
    }
    r.lo = r.hi = 0;
    return true;
}

void Drafter::forget(int s) {
    if (s < 0 || s >= (int) ring_.size()) return;
    ring_[(size_t) s].lo = ring_[(size_t) s].hi = 0;
}

void Drafter::gemm(std::initializer_list<const Mat*> ms, std::initializer_list<float*> outs, int ncols, const void* xq, const float* xd, cudaStream_t st) {
    K::Df2Mat mats[3];
    int n = 0;
    auto o = outs.begin();
    for (const Mat* m : ms) mats[n++] = K::Df2Mat{blob_ + m->off, *o++, m->n_out};
    K::df2_gemm(mats, n, xq, xd, (*ms.begin())->n_in, ncols, st);
}

bool Drafter::push(int s, const float* rows, int64_t pos0, int n, cudaStream_t st, std::string& err) {
    if (n <= 0) return true;
    if (!ring_of(s, err)) return false;
    Ring& r = ring_[(size_t) s];
    if (n > kRing) {   // only the last ring's worth can stay
        rows += (size_t) (n - kRing) * tap_ld();
        pos0 += n - kRing;
        n = kRing;
    }
    if (pos0 > r.hi || pos0 < r.lo || r.hi == r.lo) r.lo = pos0;          // a gap (or a rewind past the kept rows): start over
    else if (pos0 < r.hi) r.lo = std::max<int64_t>(r.lo, r.hi - kRing);   // a rewind: rows after pos0 overwrote older slots
    r.hi = pos0 + n;
    r.lo = std::max<int64_t>(r.lo, r.hi - kRing);
    const int N = c_.N, ld = (int) tap_ld();
    try {
        for (int r0 = 0; r0 < n; r0 += kRows) {
            const int m = std::min(kRows, n - r0);
            k_fill_pos<<<1, 32, 0, st>>>(d_ipos_ + 8, pos0 + r0, m);
            K::df2_rope_table(d_ipos_ + 8, m, c_.theta, rt_ctx_, st);
            K::df2_quant_rows(rows + (size_t) r0 * ld, ld, m, xqp_, xdp_, st);
            gemm({&fc_}, {fcy_}, m, xqp_, xdp_, st);
            K::df2_rms_quant(fcy_, hidden_norm_, nullptr, m, N, c_.eps, xqp_, xdp_, st);
            for (int l = 0; l < c_.L; ++l) {
                const LayerW& w = lw_[(size_t) l];
                gemm({&w.k, &w.v}, {kc_, vc_}, m, xqp_, xdp_, st);
                K::df2_kv_ring(kc_, vc_, w.k_norm, d_ipos_ + 8, rt_ctx_, r.k[(size_t) l], r.v[(size_t) l], kRing, m, c_.NKV, c_.eps, st);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    pushed += n;
    return true;
}

bool Drafter::block(const Req& rq, cudaStream_t st, std::string& err) {
    if (!ring_of(rq.sess, err)) return false;
    const Ring& r = ring_[(size_t) rq.sess];
    const int N = c_.N, G = N / c_.group, dstride = 2 * c_.ks * G, side1 = c_.ks * G;
    // the context this block sees: positions [lo, hi) below its anchor, inside the window and still in the ring
    const int64_t s = rq.pos;
    int64_t hi = std::min(s, r.hi), lo = std::max<int64_t>({s - (c_.window - 1), r.lo, r.hi - kRing});
    if (hi < lo) hi = lo;
    const int nblk = c_.NH / 4;
    try {
        k_fill_pos<<<1, 32, 0, st>>>(d_ipos_, s, kRows);
        k_set_i32<<<1, 1, 0, st>>>(d_ipos_ + 16, rq.anchor);
        K::df2_rope_table(d_ipos_, kRows, c_.theta, rt_blk_, st);
        if (!rq.emb) {
            if (!embed) { err = "dflash: no embedding for the anchor"; return false; }
            embed(d_ipos_ + 16, h_, st);
        }
        k_block_in<<<dim3((unsigned) ((N + 255) / 256), kRows), 256, 0, st>>>(h_, rq.emb, mask_, N);
        check("block_in");
        K::df2_rms_quant(h_, lw_[0].in_norm, xn_, kRows, N, c_.eps, xqp_, xdp_, st);
        for (int l = 0; l < c_.L; ++l) {
            const LayerW& w = lw_[(size_t) l];
            gemm({&w.akp}, {dyn_}, kRows, xqp_, xdp_, st);
            K::df2_conv_quant(xn_, dyn_, dstride, w.base_a, kRows, N, c_.group, xqp_, xdp_, st);
            gemm({&w.q, &w.k, &w.v}, {q_, k_, v_}, kRows, xqp_, xdp_, st);
            K::df2_norm_rope_qk(q_, k_, w.q_norm, w.k_norm, rt_blk_, qn_, kb_, kRows, c_.NH, c_.NKV, c_.eps, st);
            k_attn_part<<<dim3((unsigned) nblk, kMaxChunks), 128, 0, st>>>(qn_, r.k[(size_t) l], r.v[(size_t) l], kb_, v_, (int) s, (int) lo,
                                                                         (int) hi, kRing, c_.window, c_.causal ? 1 : 0, c_.NH, c_.NKV, part_);
            check("attn_part");
            k_attn_merge<<<nblk * 32, HD, 0, st>>>(part_, nblk, c_.NH, c_.NKV, reinterpret_cast<int8_t*>(xqp_), xdp_);
            check("attn_merge");
            gemm({&w.o}, {o_}, kRows, xqp_, xdp_, st);
            K::df2_conv_rms_quant(o_, dyn_ + side1, dstride, w.base_a + (size_t) c_.ks * N, h_, w.post_norm, xn_, kRows, N, c_.group, c_.eps, xqp_,
                                  xdp_, st);
            gemm({&w.mkp}, {dyn_}, kRows, xqp_, xdp_, st);
            K::df2_conv_quant(xn_, dyn_, dstride, w.base_m, kRows, N, c_.group, xqp_, xdp_, st);
            gemm({&w.gate, &w.up}, {gate_, up_}, kRows, xqp_, xdp_, st);
            K::df2_swiglu_quant(gate_, up_, kRows, c_.I, xqp_, xdp_, st);
            gemm({&w.down}, {mlp_}, kRows, xqp_, xdp_, st);
            const bool last = l + 1 == c_.L;
            K::df2_conv_rms_quant(mlp_, dyn_ + side1, dstride, w.base_m + (size_t) c_.ks * N, h_, last ? final_norm_ : lw_[(size_t) l + 1].in_norm,
                                  last ? fn_ : xn_, kRows, N, c_.group, c_.eps, xqp_, xdp_, st);
        }
        // rows 1 .. 7: the target's head (its top-16 the candidates, their logits the unary scores) and the selector's walk
        K::native_quantize_q8_1(fn_ + N, xq_, N, kDrafts, st);
        K::native_mmvq(head_type_, head_, xq_, logits_, N, (int) head_rows_, kDrafts, st);
        K::df2_topk(logits_, (int) head_rows_, nullptr, kDrafts, topscratch_, topval_, toptok_, st);
        K::df2_quant_rows(fn_ + N, N, kDrafts, xqp_, xdp_, st);
        gemm({&hp_}, {hsel_}, kDrafts, xqp_, xdp_, st);
        K::df2_select(hsel_, topval_, toptok_, pred_, succ_, c_.rank, kDrafts, d_ipos_ + 16, out_tok_, out_prob_, st);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Drafter::draft(Req* reqs, int n, cudaStream_t st, std::string& err) {
    if (!head_) { err = "dflash: not bound to the target's head"; return false; }
    if (n > h_out_n_) { err = "dflash: too many blocks in one call"; return false; }
    const auto t0 = Clock::now();
    for (int i = 0; i < n; ++i) {
        if (!block(reqs[i], st, err)) return false;
        if (cudaMemcpyAsync(h_out_ + i * 32, out_tok_, kDrafts * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h_out_ + i * 32 + 16, out_prob_, kDrafts * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            err = "dflash: the picks' copy";
            return false;
        }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) { err = std::string("dflash: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < kDrafts; ++j) {
            reqs[i].drafts[j] = h_out_[i * 32 + j];
            std::memcpy(&reqs[i].probs[j], h_out_ + i * 32 + 16 + j, 4);
        }
    rounds += n;
    ms_round += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return true;
}

bool Drafter::debug_rows(std::vector<float>& rows, std::string& err) const {
    rows.resize((size_t) kRows * c_.N);
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev_);
    const bool ok = cudaMemcpy(rows.data(), fn_, rows.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaSetDevice(prev);
    if (!ok) err = "dflash: debug copy";
    return ok;
}

}  // namespace strata::qwen35::dflash
