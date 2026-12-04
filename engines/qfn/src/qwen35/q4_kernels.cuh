// src/qwen35/q4_kernels.cuh - the Qwen4 (qwen4exp at any size) kernels of the runtime driver: hyper-connections and
// the QSA indexer / selection, every dimension a run-time value.  Included by q36_engine.cu inside its anonymous
// namespace (it uses silu / sigm / block_sum / kThreads / kChunkCells from there).  The math is llama.cpp's qwen4exp
// graph (src/models/qwen4exp.cpp; the cell rules of llama-memory-hybrid-idx.cpp set_input_qsa); the CPU twins in
// include/strata/qwen35/q4_ref.hpp are what tests/core/qwen4_runtime_test.cpp checks.
#pragma once

// ---- hyper-connections: the residual is hc streams [T][hc][N]
/// X[t][c][i] = e[t][i]: the wide residual starts as hc copies of the embedding.  grid1(T * hc * N).
__global__ void k_hc_init(const float* e, float* X, int N, int hc, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t t = i / ((int64_t) hc * N), j = i % N;
    X[i] = e[t * N + j];
}
/// xn[t][c][:] = rms(X[t][c][:]) * w[c][:] (grouped RMS over one stream).  grid (hc, T), block 256.
__global__ void k_hc_norm(const float* X, const float* w, float* xn, int N, float eps) {
    __shared__ float sh[kThreads];
    const int c = blockIdx.x, hc = gridDim.x;
    const size_t o = ((size_t) blockIdx.y * hc + c) * N;
    float s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += X[o + i] * X[o + i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) xn[o + i] = X[o + i] * r * w[(size_t) c * N + i];
}
/// v = silu(v * s) (the mixer's low-rank activation, s = 1 / hc).
__global__ void k_silu_scale(float* v, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = silu(v[i] * s);
}
/// out[t][i] = (1 / hc) sum_c xn[t][c][i] * sigmoid(gate[t][c][i]).  grid1(T * N).
__global__ void k_hc_mix(const float* xn, const float* gate, float* out, int N, int hc, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t t = i / N, j = i % N;
    const size_t b = (size_t) t * hc * N + j;
    float acc = 0.f;
    for (int c = 0; c < hc; ++c) acc += xn[b + (size_t) c * N] * sigm(gate[b + (size_t) c * N]);
    out[i] = acc * (1.0f / (float) hc);
}
/// X[t][c][i] += out[t][i] * 2 sigmoid(inj[t][c] / hc).  grid1(T * hc * N).
__global__ void k_hc_combine(float* X, const float* out, const float* inj, int N, int hc, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t t = i / ((int64_t) hc * N), c = (i / N) % hc, j = i % N;
    X[i] += out[t * N + j] * (2.0f * sigm(inj[t * hc + c] / (float) hc));
}
/// v[i] *= s (the routed weights' expert_weights_scale).
__global__ void k_scale(float* v, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] *= s;
}

// ---- the QSA indexer
/// Batch rows (several sessions, one token each): row t is session slot[t]'s cell cell[t], its caches from the tables.
/// Every field null: one session, the rows its consecutive cells *pos0 + t.
struct Q4Rows {
    const int32_t* cell = nullptr;
    const int32_t* slot = nullptr;
    uint8_t* const* kv = nullptr;   // [n_sessions]: this layer's K / V record in each session's cell 0 (the raw indexer key's too)
    float* const* kpool = nullptr;  // ... its pooled block keys (rows KvFmt::pool bytes apart)
};
__device__ __forceinline__ int q4_pos(const int32_t* pos0, int t, const Q4Rows& rs) { return rs.cell ? rs.cell[t] : *pos0 + t; }
__device__ __forceinline__ uint8_t* q4_kv(uint8_t* own, int t, const Q4Rows& rs) { return rs.kv ? rs.kv[rs.slot[t]] : own; }
__device__ __forceinline__ float* q4_kpool(float* own, int t, const Q4Rows& rs) { return rs.kpool ? rs.kpool[rs.slot[t]] : own; }
/// The rotary positions of a cell (pictures): with `mtab` (the request's prompt cells, [cell][3] = t, h, w) the cell's
/// row of it; else the cell plus the text's offset (a batch row's own, or the session's) on all three streams.
struct Q4Pos {
    const int32_t* mtab = nullptr;   // device [cell][3], set only for a forward over prompt cells of a picture request
    const int32_t* delta = nullptr;  // device scalar: the session's rotary offset (null: 0)
    const int32_t* rdelta = nullptr; // device [T]: batch rows' offsets (instead of delta)
};
__device__ __forceinline__ void q4_rpos(int cell, int t, const Q4Pos& mp, int* tp) {
    if (mp.mtab) {
        tp[0] = __ldg(mp.mtab + (size_t) cell * 3);
        tp[1] = __ldg(mp.mtab + (size_t) cell * 3 + 1);
        tp[2] = __ldg(mp.mtab + (size_t) cell * 3 + 2);
        return;
    }
    const int p = cell + (mp.rdelta ? mp.rdelta[t] : (mp.delta ? *mp.delta : 0));
    tp[0] = tp[1] = tp[2] = p;
}
/// NEOX rope of buf[0 .. n_rot) in place, pair i at position tp[i % 3] (llama.cpp's IMROPE, sections 11 / 11 / 10 over
/// 32 pairs: stream i % 3 for every pair; plain NEOX when the three are equal).  Thread i < n_rot / 2 owns (i, i + n_rot / 2).
__device__ void q4_rope(float* buf, int n_rot, const int* tp, float base) {
    const int half = n_rot / 2;
    __syncthreads();
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float theta = (float) tp[i % 3] * powf(base, -2.0f * (float) i / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float a = buf[i], b = buf[i + half];
        buf[i] = a * cs - b * sn;
        buf[i + half] = a * sn + b * cs;
    }
    __syncthreads();
}
/// The indexer queries in place: q[t][h][:] = rope(rms(q) * w) at the row's position.  grid (Hi, T), block 256.
__global__ void k_idx_q(float* q, const float* w, int D, int n_rot, const int32_t* pos0, float base, float eps, Q4Rows rs,
                        Q4Pos mp) {
    __shared__ float sh[kThreads];
    __shared__ float buf[1024];
    float* r = q + ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += r[i] * r[i];
    s = block_sum(s, sh);
    const float sc = rsqrtf(s / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) buf[i] = r[i] * sc * w[i];
    int tp[3];
    q4_rpos(q4_pos(pos0, blockIdx.y, rs), blockIdx.y, mp, tp);
    q4_rope(buf, n_rot, tp, base);
    for (int i = threadIdx.x; i < D; i += blockDim.x) r[i] = buf[i];
}
__device__ __forceinline__ float q4_key_at(const uint8_t* rec, const KvFmt& f, int i) {
    if (!f.ix8) return ((const float*) (rec + f.ix))[i];
    return (float) ((const int8_t*) (rec + f.ix))[i] * ((const float*) (rec + f.ixs))[i / f.grp];
}
/// The raw indexer keys into the cache: the record's key of the cell = kraw[t][:] (fp32, or int8 in groups of kQ8Group
/// with their scales).  grid T, block 256 (D <= 1024).
__global__ void k_idx_store(const float* kraw, uint8_t* kv, KvFmt f, int D, const int32_t* pos0, Q4Rows rs,
                            const KvView* vw, int s0) {
    __shared__ float buf[1024];
    __shared__ float gs[1024 / 16];
    const int t = blockIdx.x;
    const size_t c = (size_t) q4_pos(pos0, t, rs);
    uint8_t* rec = kv_ring(q4_kv(kv, t, rs), f, (int) c);
    uint8_t* hrec = nullptr;   // (spill: the host copy too)
    if (vw) {
        const KvView& w = vw[rs.slot ? rs.slot[t] : s0];
        if (w.htab) hrec = kv_host(w, f, (int) c);
    }
    const bool q = f.ix8 || f.qdq;
    if (!q) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            ((float*) (rec + f.ix))[i] = kraw[(size_t) t * D + i];
            if (hrec) ((float*) (hrec + f.ix))[i] = kraw[(size_t) t * D + i];
        }
        return;
    }
    const int GR = f.grp;
    for (int i = threadIdx.x; i < D; i += blockDim.x) buf[i] = kraw[(size_t) t * D + i];
    __syncthreads();
    for (int g = threadIdx.x; g < D / GR; g += blockDim.x) {
        float mx = 0.f;
        for (int k = 0; k < GR; ++k) mx = fmaxf(mx, fabsf(buf[g * GR + k]));
        gs[g] = mx / 127.f;
        if (f.ix8) {
            ((float*) (rec + f.ixs))[g] = mx / 127.f;
            if (hrec) ((float*) (hrec + f.ixs))[g] = mx / 127.f;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const int8_t c8 = q8_code(buf[i], gs[i / GR]);
        uint8_t* const rr2[2] = {rec, hrec};
            for (uint8_t* r_ : rr2) {
            if (!r_) continue;
            if (f.ix8) ((int8_t*) (r_ + f.ix))[i] = c8;
            else ((float*) (r_ + f.ix))[i] = (float) c8 * gs[i / GR];
        }
    }
    if (!f.stats) return;
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) {   // (check) the read-back within half a step
        const float s_ = gs[i / GR];
        const float e = fabsf(q4_key_at(rec, f, i) - buf[i]);
        atomic_max_pos(f.stats + 5, s_ > 0.f ? e / s_ : e * 1e6f);
        atomic_max_pos(f.stats + 6, fabsf(buf[i]));
    }
}

/// Row t's cell completes block b = cell / R: pool[b] = rope(rms(mean of its R raw keys) * w) at the rotary position of
/// its first member b * R (the pooled key is normed and rotated after the mean; llama.cpp's build_qsa_sel and
/// set_input_kpool: the M-RoPE planes t, y, x of the first member).  A first member outside this forward's table is text
/// after the pictures (a prompt ends in text: the template closes the turn), at b * R + the offset.  grid T, block 256.
__global__ void k_idx_pool(uint8_t* kv, float* pool, KvFmt f, const float* w, int D, int R, int n_rot, const int32_t* pos0,
                           float base, float eps, Q4Rows rs, Q4Pos mp) {
    __shared__ float sh[kThreads];
    __shared__ float buf[1024];
    const int cell = q4_pos(pos0, blockIdx.x, rs);
    kv = q4_kv(kv, blockIdx.x, rs);
    pool = q4_kpool(pool, blockIdx.x, rs);
    if ((cell + 1) % R != 0) return;
    const int b = cell / R;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float a = 0.f;
        for (int r = 0; r < R; ++r) a += q4_key_at(kv_ring(kv, f, b * R + r), f, i);
        a *= 1.0f / (float) R;
        buf[i] = a;
        s += a * a;
    }
    s = block_sum(s, sh);
    const float sc = rsqrtf(s / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) buf[i] = buf[i] * sc * w[i];
    int tp[3];
    q4_rpos(b * R, blockIdx.x, mp, tp);
    q4_rope(buf, n_rot, tp, base);
    float* row = (float*) ((uint8_t*) pool + (size_t) b * f.pool);
    for (int i = threadIdx.x; i < D; i += blockDim.x) row[i] = buf[i];
}
/// The width of row t's selection: min(n_kv, budget + R - 1) (whole blocks plus the incomplete tail).
__device__ __forceinline__ int q4_width(int n_kv, int topk, int R) { return min(n_kv, topk + R - 1); }
/// Block scores of rows t0 .. t0 + gridDim.y - 1: sc[row][b] = sum_h relu(q[t][h] . pool[b]) for the complete blocks
/// b < n_kv / R; rows that see no more cells than their width (everything is selected) are skipped.  grid
/// (ceil(maxb / 8), rows), block 256 (a warp per block).
__global__ void k_idx_score(const float* q, float* pool, long long pstride, float* sc, int maxb, int Hi, int D, int R,
                            int topk, const int32_t* pos0, int t0, Q4Rows rs) {
    const int t = t0 + blockIdx.y;
    const int n_kv = q4_pos(pos0, t, rs) + 1;
    pool = q4_kpool(pool, t, rs);
    if (n_kv <= topk + R - 1) return;   // everything is selected
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n_kv / R || b >= maxb) return;
    const float* k = (const float*) ((const uint8_t*) pool + (size_t) b * pstride);
    const float* qt = q + (size_t) t * Hi * D;
    float score = 0.f;
    for (int h = 0; h < Hi; ++h) {
        float d = 0.f;
        for (int i = lane; i < D; i += 32) d += qt[(size_t) h * D + i] * k[i];
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.f ? d : 0.f;
    }
    if (lane == 0) sc[(size_t) blockIdx.y * maxb + b] = score;
}
__device__ __forceinline__ uint32_t q4_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
/// Row t's selected cells into sel[t][0 .. nsel[t]): the tail cells (always), then the budget's whole blocks (top_k / R)
/// by score (ties: the lower block first), as llama.cpp master's k-pool indexer.  Everything when the row has no more
/// complete blocks than the budget.  grid rows, block 1024.
__global__ void __launch_bounds__(1024) k_idx_select(const float* sc, int maxb, int R, int topk, const int32_t* pos0,
                                                     int t0, int32_t* sel, int32_t* nsel, int cap, Q4Rows rs) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int part[1024];
    const int t = t0 + blockIdx.x;
    const int n_kv = q4_pos(pos0, t, rs) + 1;
    const int width = q4_width(n_kv, topk, R);
    int32_t* out = sel + (size_t) t * cap;
    const int tid = threadIdx.x, NT = blockDim.x;
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += NT) out[j] = j;
        if (tid == 0) nsel[t] = n_kv;
        return;
    }
    const float* s = sc + (size_t) blockIdx.x * maxb;
    const int nb = n_kv / R, tail0 = nb * R, tail = n_kv - tail0;
    // llama.cpp master's k-pool rule (the reference): the budget's whole blocks, then the tail - no partial block
    const int need = topk / R, rem = 0;
    (void) width;
    // radix select: thr = the need-th largest key; above = the keys strictly greater
    uint32_t prefix = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += NT) hist[i] = 0;
        __syncthreads();
        const uint32_t hi = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int b = tid; b < nb; b += NT) {
            const uint32_t k = q4_key(s[b]);
            if ((k & hi) == (prefix & hi)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = shift == 24 ? 0 : s_above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= need) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_take = need - s_above;   // blocks at the threshold taken, the lowest first; the last of them may be cut
    // each thread owns a contiguous range of blocks: equal-key ranks, then cell counts, by two exclusive scans
    const int per = (nb + NT - 1) / NT, b0 = min(nb, tid * per), b1 = min(nb, b0 + per);
    int eq = 0;
    for (int b = b0; b < b1; ++b) eq += q4_key(s[b]) == thr;
    part[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < NT; ++i) { const int v = part[i]; part[i] = acc; acc += v; }
    }
    __syncthreads();
    int eq_rank = part[tid];
    __syncthreads();
    auto take = [&](int b, int& er) -> int {   // cells of block b taken
        const uint32_t k = q4_key(s[b]);
        if (k > thr) return R;
        if (k != thr) return 0;
        const int r = er++;
        if (r >= eq_take) return 0;
        return (r == eq_take - 1 && rem) ? rem : R;
    };
    int cnt = 0, er = eq_rank;
    for (int b = b0; b < b1; ++b) cnt += take(b, er);
    part[tid] = cnt;
    __syncthreads();
    if (tid == 0) {
        int acc = tail;
        for (int i = 0; i < NT; ++i) { const int v = part[i]; part[i] = acc; acc += v; }
        nsel[t] = acc;
    }
    __syncthreads();
    int w = part[tid];
    er = eq_rank;
    for (int b = b0; b < b1; ++b) {
        const int n = take(b, er);
        for (int j = 0; j < n; ++j) out[w++] = b * R + j;
    }
    for (int j = tid; j < tail; j += NT) out[j] = tail0 + j;
}
/// k_attn_part over row t's selected cells (sel[t][0 .. nsel[t]), chunks of 256 of them).  grid (n_chunk, n_rows),
/// block 256, HD == 256.
__global__ void k_attn_part_sel(const float* q, const uint8_t* kv, KvFmt f, const int32_t* sel, const int32_t* nsel,
                                int cap, int t0, int H, int HKV, float scale, int n_chunk, float* pacc, float* pm,
                                float* pl, RowSel rsel, const int32_t* pos0, const KvView* vw, int s0) {
    constexpr int HD = 256;
    __shared__ float qs[HD], scs[kChunkCells], sh[kThreads];
    __shared__ int cid[kChunkCells];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int n = nsel[t];
    const int p0 = c * kChunkCells;
    if (p0 >= n) return;
    if (rsel.kv) kv = rsel.kv[rsel.slot[t]];
    const int n_kv = (rsel.cell ? rsel.cell[t] : *pos0 + t) + 1;
    const KvView* w = vw ? vw + (rsel.slot ? rsel.slot[t] : s0) : nullptr;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    const bool live = p0 + j < n;
    cid[j] = live ? sel[(size_t) t * cap + p0 + j] : 0;
    __syncthreads();
    float s = -INFINITY;
    if (live) s = kv_qk(qs, kv_read(kv, w, f, cid[j], n_kv), f, kvh, HD) * scale;
    const float mx = block_max(s, sh);
    const float e = live ? expf(s - mx) : 0.f;
    scs[j] = e;
    const float l = block_sum(e, sh);
    const int nn = min(kChunkCells, n - p0);
    float acc = 0.f;
    for (int k = 0; k < nn; ++k) acc += scs[k] * kv_at(kv_read(kv, w, f, cid[k], n_kv), f, f.v, f.vs, kvh, HD, j);
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = mx;
        pl[o] = l;
    }
}
/// kv_qk for the G query heads of KV head h at once (qs [G][256]): every head's sum in kv_qk's own order (the same
/// bits), the record read once for the G heads.
template <int G>
__device__ __forceinline__ void kv_qk_g(const float (*qs)[256], const uint8_t* rec, const KvFmt& f, int h, int HD, float* a) {
#pragma unroll
    for (int g = 0; g < G; ++g) a[g] = 0.f;
    if (!f.q8) {
        const float* kp = (const float*) rec + (size_t) h * HD;
        for (int i = 0; i < HD; ++i) {
            const float k = kp[i];
#pragma unroll
            for (int g = 0; g < G; ++g) a[g] += qs[g][i] * k;
        }
        return;
    }
    if (f.kf16) {
        const __half2* kp = (const __half2*) (rec + (size_t) h * HD * 2);
        for (int i = 0; i < HD / 2; ++i) {
            const float2 k2 = __half22float2(kp[i]);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float2 q2 = *(const float2*) &qs[g][2 * i];
                a[g] += q2.x * k2.x + q2.y * k2.y;
            }
        }
        return;
    }
    const int4* c = (const int4*) (rec + (size_t) h * HD);
    const int GR = f.grp;
    const float* sc = (const float*) (rec + f.ks) + h * (HD / GR);
    for (int gr = 0; gr < HD / GR; ++gr) {
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] = 0.f;
        for (int w = 0; w < GR / 16; ++w) {
            const int4 v = c[gr * (GR / 16) + w];
            const int x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float x0 = (float) (int8_t) (x[k] & 0xff), x1 = (float) (int8_t) ((x[k] >> 8) & 0xff),
                            x2 = (float) (int8_t) ((x[k] >> 16) & 0xff), x3 = (float) (int8_t) (x[k] >> 24);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float4 qq = *(const float4*) &qs[g][gr * GR + w * 16 + 4 * k];
                    s[g] += qq.x * x0 + qq.y * x1 + qq.z * x2 + qq.w * x3;
                }
            }
        }
        const float sg = sc[gr];
#pragma unroll
        for (int g = 0; g < G; ++g) a[g] += s[g] * sg;
    }
}
/// k_attn_part_sel for the G query heads that share a KV head in one block: each selected cell's K and V read once
/// for all G of them (not once per query head), the same bits as G blocks of k_attn_part_sel (kv_qk's order, the
/// same 256-wide max / sum trees, the same value loop).  grid (n_chunk, n_rows * HKV), block 256, HD == 256.
template <int G>
__global__ void __launch_bounds__(256) k_attn_part_sel_g(const float* q, const uint8_t* kv, KvFmt f, const int32_t* sel,
                                                         const int32_t* nsel, int cap, int t0, int H, int HKV, float scale,
                                                         int n_chunk, float* pacc, float* pm, float* pl, RowSel rsel,
                                                         const int32_t* pos0, const KvView* vw, int s0) {
    constexpr int HD = 256;
    __shared__ __align__(16) float qs[G][HD];
    __shared__ float red[G][kChunkCells];
    __shared__ __align__(16) float es[kChunkCells][G];   // [cell][head]: a cell's G weights in G / 4 vector loads
    __shared__ const uint8_t* recs[kChunkCells];         // each cell's record (kv_read once a cell, not once a value)
    const int c = blockIdx.x, tl = blockIdx.y / HKV, kvh = blockIdx.y % HKV;
    const int t = t0 + tl;
    const int n = nsel[t];
    const int p0 = c * kChunkCells;
    if (p0 >= n) return;
    if (rsel.kv) kv = rsel.kv[rsel.slot[t]];
    const int n_kv = (rsel.cell ? rsel.cell[t] : *pos0 + t) + 1;
    const KvView* w = vw ? vw + (rsel.slot ? rsel.slot[t] : s0) : nullptr;
    const int j = threadIdx.x;
#pragma unroll
    for (int g = 0; g < G; ++g) qs[g][j] = q[((size_t) t * H + kvh * G + g) * HD + j];
    const bool live = p0 + j < n;
    recs[j] = kv_read(kv, w, f, live ? sel[(size_t) t * cap + p0 + j] : 0, n_kv);
    __syncthreads();
    float s[G];
    if (live) {
        kv_qk_g<G>(qs, recs[j], f, kvh, HD, s);
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] *= scale;
    } else {
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] = -INFINITY;
    }
    // block_max's tree for each head
#pragma unroll
    for (int g = 0; g < G; ++g) red[g][j] = s[g];
    __syncthreads();
    for (int st = kChunkCells / 2; st > 0; st >>= 1) {
        if (j < st)
#pragma unroll
            for (int g = 0; g < G; ++g) red[g][j] = fmaxf(red[g][j], red[g][j + st]);
        __syncthreads();
    }
    float mx[G];
#pragma unroll
    for (int g = 0; g < G; ++g) mx[g] = red[g][0];
    __syncthreads();
    // block_sum's tree
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float e = live ? expf(s[g] - mx[g]) : 0.f;
        es[j][g] = e;
        red[g][j] = e;
    }
    __syncthreads();
    for (int st = kChunkCells / 2; st > 0; st >>= 1) {
        if (j < st)
#pragma unroll
            for (int g = 0; g < G; ++g) red[g][j] += red[g][j + st];
        __syncthreads();
    }
    const int nn = min(kChunkCells, n - p0);
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g] = 0.f;
#pragma unroll 4
    for (int k = 0; k < nn; ++k) {
        const float v = kv_at(recs[k], f, f.v, f.vs, kvh, HD, j);
        float ek[G];
#pragma unroll
        for (int g = 0; g < G; g += 4) *(float4*) &ek[g] = *(const float4*) &es[k][g];
#pragma unroll
        for (int g = 0; g < G; ++g) acc[g] += ek[g] * v;
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t o = (size_t) (tl * H + kvh * G + g) * n_chunk + c;
        pacc[o * HD + j] = acc[g];
        if (j == 0) {
            pm[o] = mx[g];
            pl[o] = red[g][0];
        }
    }
}
#if !defined(SAGUARO_USE_HIP) && !defined(__HIPCC__)
#include <mma.h>
#endif
/// The prompt's selected-cell attention on tensor cores (sm_70+, int8 K / V with a scale per 64 values): a block per
/// (row, KV head, 256 selected cells), its 8 query heads one m8n32k16 tile.  The int8 codes are exact in FP16; q and
/// the probabilities (times V's scales) go in as FP16 hi + lo pairs, so the products are fp32-accurate and only the
/// summation order moves.  Two passes over the chunk (scores then values: no rescaling); the partials as
/// k_attn_part_sel's (pacc, chunk max pm, sum pl).  grid (n_chunk, n_rows * HKV), block 128 (warp g: 64-value group g).
template <int G>
__global__ void __launch_bounds__(128) k_attn_part_sel_tc(const float* q, const uint8_t* kv, KvFmt f, const int32_t* sel,
                                                          const int32_t* nsel, int cap, int t0, int H, int HKV,
                                                          float scale, int n_chunk, float* pacc, float* pm, float* pl,
                                                          RowSel rsel, const int32_t* pos0, const KvView* vw, int s0) {
#if !defined(SAGUARO_USE_HIP) && !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    constexpr int HD = 256, SUB = 32, LDK = HD + 8, LDS = SUB + 4, LDP = SUB + 8, NG = HD / 64;
    static_assert(G == 8, "m8n32k16: the 8 query heads of a KV head are the tile's rows");
    // (32 KB, two blocks an SM on Turing: q's hi / lo staged in the codes' room and kept as fragments; the scores'
    // partials and the weights' halves share theirs - pass 1 / pass 2)
    static_assert(2 * G * LDK <= SUB * LDK && NG * G * LDS * 4 <= NG * 2 * G * LDP * 2, "the shared unions");
    __shared__ __align__(32) half kvt[SUB][LDK];
    __shared__ __align__(32) half pg[NG][2][G][LDP];
    __shared__ __align__(32) float sall[G][kChunkCells];
    half (*qh)[G][LDK] = (half (*)[G][LDK]) &kvt[0][0];
    float (*sg)[G][LDS] = (float (*)[G][LDS]) &pg[0][0][0][0];
    __shared__ const uint8_t* recs[kChunkCells];
    __shared__ float s_m[G], s_l[G];
    const int c = blockIdx.x, tl = blockIdx.y / HKV, kvh = blockIdx.y % HKV;
    const int t = t0 + tl;
    const int n = nsel[t];
    const int p0 = c * kChunkCells;
    if (p0 >= n) return;
    if (rsel.kv) kv = rsel.kv[rsel.slot[t]];
    const int n_kv = (rsel.cell ? rsel.cell[t] : *pos0 + t) + 1;
    const KvView* w = vw ? vw + (rsel.slot ? rsel.slot[t] : s0) : nullptr;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nn = min(kChunkCells, n - p0);
    for (int i = tid; i < G * HD; i += blockDim.x) {
        const int g = i / HD, d = i % HD;
        const float v = q[((size_t) t * H + kvh * G + g) * HD + d];
        const half hi = __float2half_rn(v);
        qh[0][g][d] = hi;
        qh[1][g][d] = __float2half_rn(v - __half2float(hi));
    }
    for (int i = tid; i < kChunkCells; i += blockDim.x)
        recs[i] = i < nn ? kv_read(kv, w, f, sel[(size_t) t * cap + p0 + i], n_kv) : nullptr;
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> qa[2][4];   // this warp's 64 values of q, hi / lo
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        wmma::load_matrix_sync(qa[0][ks], &qh[0][0][warp * 64 + ks * 16], LDK);
        wmma::load_matrix_sync(qa[1][ks], &qh[1][0][warp * 64 + ks * 16], LDK);
    }
    __syncthreads();
    // 32 cells' int8 codes (K at off 0, V at f.v) of this KV head as FP16 (exact)
    auto load_codes = [&](int sub0, int off) {
        for (int i = tid; i < SUB * (HD / 16); i += blockDim.x) {
            const int cell = i / (HD / 16), q4 = i % (HD / 16);
            int4 v = make_int4(0, 0, 0, 0);
            if (sub0 + cell < nn) v = ((const int4*) (recs[sub0 + cell] + off + (size_t) kvh * HD))[q4];
            const int x[4] = {v.x, v.y, v.z, v.w};
            half2* dst = (half2*) &kvt[cell][q4 * 16];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst[2 * k] = __halves2half2(__int2half_rn((int8_t) (x[k] & 0xff)), __int2half_rn((int8_t) ((x[k] >> 8) & 0xff)));
                dst[2 * k + 1] = __halves2half2(__int2half_rn((int8_t) ((x[k] >> 16) & 0xff)), __int2half_rn((int8_t) (x[k] >> 24)));
            }
        }
    };
    // pass 1: the scores, per 64-value group (warp g) then scaled by each cell's K scales
    for (int sub0 = 0; sub0 < nn; sub0 += SUB) {
        load_codes(sub0, 0);
        __syncthreads();
        {
            wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> b;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                wmma::load_matrix_sync(b, &kvt[0][warp * 64 + ks * 16], LDK);
                wmma::mma_sync(acc, qa[0][ks], b, acc);
                wmma::mma_sync(acc, qa[1][ks], b, acc);
            }
            wmma::store_matrix_sync(&sg[warp][0][0], acc, LDS, wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < G * SUB; i += blockDim.x) {
            const int r = i / SUB, cc = i % SUB, cell = sub0 + cc;
            float v = -INFINITY;
            if (cell < nn) {
                const float* sc = (const float*) (recs[cell] + f.ks) + kvh * NG;
                float a = 0.f;
#pragma unroll
                for (int g = 0; g < NG; ++g) a += sg[g][r][cc] * sc[g];
                v = a * scale;
            }
            if (cell < kChunkCells) sall[r][cell] = v;
        }
    }
    __syncthreads();
    {   // each head's max, the weights, their sum: 16 threads a head
        const int r = tid >> 4, l16 = tid & 15;
        float mx = -INFINITY;
        for (int cc = l16; cc < nn; cc += 16) mx = fmaxf(mx, sall[r][cc]);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, 16));
        float sum = 0.f;
        for (int cc = l16; cc < nn; cc += 16) {
            const float e = expf(sall[r][cc] - mx);
            sall[r][cc] = e;
            sum += e;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o, 16);
        if (l16 == 0) {
            s_m[r] = mx;
            s_l[r] = sum;
        }
    }
    __syncthreads();
    // pass 2: the values; warp g's 64 columns take the weights times V's group-g scales
    wmma::fragment<wmma::accumulator, 8, 32, 16, float> o[2];
    wmma::fill_fragment(o[0], 0.0f);
    wmma::fill_fragment(o[1], 0.0f);
    for (int sub0 = 0; sub0 < nn; sub0 += SUB) {
        load_codes(sub0, f.v);
        for (int i = lane; i < G * SUB; i += 32) {
            const int r = i / SUB, cc = i % SUB, cell = sub0 + cc;
            float p = 0.f;
            if (cell < nn) p = sall[r][cell] * ((const float*) (recs[cell] + f.vs))[kvh * NG + warp];
            const half hi = __float2half_rn(p);
            pg[warp][0][r][cc] = hi;
            pg[warp][1][r][cc] = __float2half_rn(p - __half2float(hi));
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::row_major> b;
#pragma unroll
        for (int ks = 0; ks < SUB / 16; ++ks)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                wmma::load_matrix_sync(b, &kvt[ks * 16][warp * 64 + nt * 32], LDK);
                wmma::load_matrix_sync(a, &pg[warp][0][0][ks * 16], LDP);
                wmma::mma_sync(o[nt], a, b, o[nt]);
                wmma::load_matrix_sync(a, &pg[warp][1][0][ks * 16], LDP);
                wmma::mma_sync(o[nt], a, b, o[nt]);
            }
        __syncthreads();
    }
    float* dst = pacc + ((size_t) (tl * H + kvh * G) * n_chunk + c) * HD + warp * 64;
    wmma::store_matrix_sync(dst, o[0], (unsigned) (n_chunk * HD), wmma::mem_row_major);
    wmma::store_matrix_sync(dst + 32, o[1], (unsigned) (n_chunk * HD), wmma::mem_row_major);
    if (tid < G) {
        const size_t oi = (size_t) (tl * H + kvh * G + tid) * n_chunk + c;
        pm[oi] = s_m[tid];
        pl[oi] = s_l[tid];
    }
#endif
}
/// k_attn_merge for the selected cells: the chunks merged, times sigmoid(gate).  grid (n_rows), block HD.
__global__ void k_attn_merge_sel(const float* pacc, const float* pm, const float* pl, const float* gate, const int32_t* nsel,
                                 int t0, int H, int n_chunk, float* out) {
    constexpr int HD = 256;
    const int row = blockIdx.x, t = t0 + row / H, h = row % H, d = threadIdx.x;
    const int nc = (nsel[t] + kChunkCells - 1) / kChunkCells;
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t o = (size_t) row * n_chunk + c;
        const float w = expf(pm[o] - M);
        num += w * pacc[o * HD + d];
        den += w * pl[o];
    }
    const size_t gi = ((size_t) t * H + h) * HD + d;
    out[gi] = num / den * sigm(gate[gi]);
}

// ---- PLE (llama.cpp qwen4exp build_ple): one linear-attention layer adds a gated n-gram embedding to the streams
/// gate[t][c] = sigmoid(sgn(s) sqrt(max(|s|, 1e-6))), s = (rms(key[t][c]) wk[c]) . (rms(X[t][c]) wq[c]) / sqrt(N).
/// grid (hc, T), block 256.
// ---- the K / V spill's resolve (--kv-resident): before a slice's selected-cell attention, every old block its rows
// selected is made resident in a slot (QFN's kv_stream_resolve, simplified): mark the misses (claim -1 -> -2 in the page
// table, stamp the hits), give each miss a slot round-robin past the slots this call uses (the old owner's entry back to
// -1), copy the block's records of this layer from the host copy (zero-copy).  ctl: [0] epoch [1] misses [2] hand.
__global__ void k_res_begin(int32_t* ctl) {
    ctl[0] += 1;
    ctl[1] = 0;
}
/// grid (ceil(cap / 256), rows), block 256.
__global__ void k_res_mark(const int32_t* sel, const int32_t* nsel, int cap, int t0, const int32_t* pos0, RowSel rs,
                           const KvView* vw, int s0, KvFmt f, int32_t* ctl, int32_t* stamp, int32_t** miss_pt,
                           const uint8_t** miss_src, int max_miss) {
    const int t = t0 + blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nsel[t]) return;
    const int p = sel[(size_t) t * cap + k];
    if (p % f.R) return;   // (an old block is selected whole: its first cell speaks for it)
    const int n_kv = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    const int b = p / f.R;
    if (!kv_old(f, b, n_kv)) return;
    const KvView& w = vw[rs.slot ? rs.slot[t] : s0];
    int32_t* e = w.pt + b;
    const int v = atomicAdd(e, 0);
    if (v >= 0) {
        stamp[v] = ctl[0];
        return;
    }
    if (v == -1 && atomicCAS(e, -1, -2) == -1) {
        const int i = atomicAdd(&ctl[1], 1);
        if (i < max_miss) {
            miss_pt[i] = e;
            miss_src[i] = kv_host(w, f, p);
        }
    }
}
/// One thread a miss: its slot.  grid ceil(max_miss / 256), block 256.
__global__ void k_res_assign(int32_t* ctl, int32_t* stamp, int32_t** slot_pt, int32_t** miss_pt, int32_t* miss_slot,
                             int max_miss, int n_slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= min(ctl[1], max_miss)) return;
    const int ep = ctl[0];
    for (;;) {
        const int s = (int) (atomicAdd((unsigned int*) &ctl[2], 1u) % (unsigned int) n_slots);
        if (stamp[s] == ep) continue;   // (a slot this call reads)
        stamp[s] = ep;
        int32_t* old = slot_pt[s];
        if (old) atomicCAS(old, s, -1);
        slot_pt[s] = miss_pt[i];
        miss_slot[i] = s;
        atomicExch(miss_pt[i], s);
        return;
    }
}
/// A miss's R records of this layer from the host copy into its slot.  grid max_miss, block 128.
__global__ void k_res_copy(const int32_t* ctl, const uint8_t* const* miss_src, const int32_t* miss_slot, KvFmt f, int max_miss) {
    const int i = blockIdx.x;
    if (i >= min(ctl[1], max_miss)) return;
    uint8_t* dst = f.spool + (size_t) miss_slot[i] * f.R * f.rec;
    const int n16 = f.rec / 16;
    for (int x = threadIdx.x; x < f.R * n16; x += blockDim.x) {
        const int r = x / n16, c = x % n16;
        ((int4*) (dst + (size_t) r * f.rec))[c] = ((const int4*) (miss_src[i] + (size_t) r * f.cell))[c];
    }
}

__global__ void k_ple_gate(const float* key, const float* X, const float* wk, const float* wq, float* gate, int N, float eps) {
    __shared__ float sh[kThreads];
    const int c = blockIdx.x, hc = gridDim.x;
    const size_t o = ((size_t) blockIdx.y * hc + c) * N;
    float sk = 0.f, sx = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sk += key[o + i] * key[o + i];
        sx += X[o + i] * X[o + i];
    }
    sk = block_sum(sk, sh);
    sx = block_sum(sx, sh);
    const float rk = rsqrtf(sk / (float) N + eps), rx = rsqrtf(sx / (float) N + eps);
    float d = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        d += (key[o + i] * rk * wk[(size_t) c * N + i]) * (X[o + i] * rx * wq[(size_t) c * N + i]);
    d = block_sum(d, sh);
    if (threadIdx.x == 0) {
        const float sv = d / sqrtf((float) N);
        const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
        const float sg = sv > 0.f ? 1.f : sv < 0.f ? -1.f : 0.f;
        gate[(size_t) blockIdx.y * hc + c] = sigm(sg * mag);
    }
}
/// pn[t][c][:] = rms(value[t] * gate[t][c]) * wc[c] (the conv's input).  grid (hc, T), block 256.
__global__ void k_ple_norm(const float* value, const float* gate, const float* wc, float* pn, int N, float eps) {
    __shared__ float sh[kThreads];
    const int c = blockIdx.x, hc = gridDim.x, t = blockIdx.y;
    const float gt = gate[(size_t) t * hc + c];
    float s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = value[(size_t) t * N + i] * gt;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        pn[((size_t) t * hc + c) * N + i] = value[(size_t) t * N + i] * gt * r * wc[(size_t) c * N + i];
}
/// Per channel ch of the hc N streams: the causal depthwise conv (kern taps, dilation dil) over the history then pn,
/// SiLU; X[t][ch] += value * gate + conv; the history keeps the last `hl` inputs.  grid1(hc N), the tokens in order.
__global__ void k_ple_conv(const float* pn, const float* value, const float* gate, const float* w, float* hist, float* X,
                           int T, int N, int hc, int kern, int dil, int hl, float* const* hist_tab = nullptr,
                           const int32_t* slot = nullptr) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int H = N * hc;
    if (ch >= H) return;
    const int c = ch / N, i = ch % N;
    if (hist_tab) {   // batch rows: each row is one token of its own session (its own history)
        for (int t = 0; t < T; ++t) {
            float* hs = hist_tab[slot[t]];
            float a = 0.f;   // the taps in the single-session order
            for (int k = 0; k < kern; ++k)
                a += w[(size_t) ch * kern + k] *
                     (k == kern - 1 ? pn[(size_t) t * H + ch] : hs[(size_t) (hl - (kern - 1 - k) * dil) * H + ch]);
            X[(size_t) t * H + ch] += value[(size_t) t * N + i] * gate[(size_t) t * hc + c] + silu(a);
            for (int j = 0; j + 1 < hl; ++j) hs[(size_t) j * H + ch] = hs[(size_t) (j + 1) * H + ch];
            if (hl > 0) hs[(size_t) (hl - 1) * H + ch] = pn[(size_t) t * H + ch];
        }
        return;
    }
    float old[64];
    for (int j = 0; j < hl; ++j) old[j] = hist[(size_t) j * H + ch];
    auto in = [&](int t) { return t < 0 ? old[hl + t] : pn[(size_t) t * H + ch]; };
    for (int t = 0; t < T; ++t) {
        float a = 0.f;
        for (int k = 0; k < kern; ++k) a += w[(size_t) ch * kern + k] * in(t - (kern - 1 - k) * dil);
        X[(size_t) t * H + ch] += value[(size_t) t * N + i] * gate[(size_t) t * hc + c] + silu(a);
    }
    for (int j = 0; j < hl; ++j) hist[(size_t) j * H + ch] = in(T - hl + j);
}

/// A merged projection's rows split: src [T][na + nb] -> a [T][na], b [T][nb] (llama.cpp's [down | inject] and
/// [qkv | z] forms).  grid1(T * (na + nb)).
__global__ void k_split_cols(const float* src, float* a, int na, float* b, int nb, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int ld = na + nb;
    const int64_t t = i / ld;
    const int c = (int) (i % ld);
    if (c < na) a[t * na + c] = src[i];
    else b[t * nb + c - na] = src[i];
}

// ---- the MTP block (llama.cpp master graph_mtp)
/// cat[t][s] = [en[t] | rms(h[t][s]) * hn[s]] for the hc streams of the seed rows [T][hc][N]: eh_proj's input per stream.
/// Seed rows 0 .. nA - 1 are hA's, the rest hB's (from its row 0).  grid (hc, T), block 256.
__global__ void k_mtp_cat(const float* en, const float* hA, int nA, const float* hB, const float* hn, float* cat, int N,
                          float eps) {
    __shared__ float sh[kThreads];
    const int s = blockIdx.x, hc = gridDim.x, t = blockIdx.y;
    const float* hr = (t < nA ? hA + (size_t) t * hc * N : hB + (size_t) (t - nA) * hc * N) + (size_t) s * N;
    float* out = cat + ((size_t) t * hc + s) * 2 * N;
    float q = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) q += hr[i] * hr[i];
    q = block_sum(q, sh);
    const float r = rsqrtf(q / (float) N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        out[i] = en[(size_t) t * N + i];
        out[N + i] = hr[i] * r * hn[(size_t) s * N + i];
    }
}
/// The PLE conv history after n kept rows of a verify window: the last hl of (old history ++ pn[0 .. n)).  grid1(H).
__global__ void k_ple_hist_keep(float* hist, const float* pn, int n, int H, int hl) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= H) return;
    float old[64];
    for (int j = 0; j < hl; ++j) old[j] = hist[(size_t) j * H + ch];
    for (int j = 0; j < hl; ++j) {
        const int k = n - hl + j;   // index into (old ++ pn) counted from pn's start
        hist[(size_t) j * H + ch] = k < 0 ? old[hl + k] : pn[(size_t) k * H + ch];
    }
}
