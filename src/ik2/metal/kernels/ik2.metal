// src/ik2/metal/kernels/ik2.metal - Inkling-2-Mini's decode ops on Metal; each kernel's arithmetic is the function of
// the same name in ../ik2_metal_ref.hpp (the parity tests hold them to it).  Compiled at run time by mtl_rt.
//
// Row dots read the GGUF blocks as the file holds them, a "unit" of 16 values a lane: NVFP4's sub-block (8 bytes and
// its UE4M3 scale), half a Q8_0 block; the K-quants (not in UD-Q4_K_XL) go through the generic value decoder.

constant int kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kNVFP4 = 40;
constant float kNV[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float ue4m3(uchar x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF, m = x & 7;
    return e == 0 ? ldexp((float) m, -10) : ldexp(1.0f + (float) m / 8.0f, e - 8);
}
inline float h16(device const uchar* b) { return (float) as_type<half>(ushort(b[0] | (b[1] << 8))); }

// one value of a block row (ref decode_value)
inline float decode_value(int type, device const uchar* blocks, ulong v) {
    if (type == kNVFP4) {
        device const uchar* b = blocks + (v / 64) * 36;
        const int i = (int) (v % 64), sb = i / 16, j = i % 16;
        const uchar byte = b[4 + sb * 8 + (j & 7)];
        return kNV[j < 8 ? (byte & 0xF) : (byte >> 4)] * ue4m3(b[sb]);
    }
    if (type == kQ8_0) {
        device const uchar* b = blocks + (v / 32) * 34;
        return h16(b) * (float) (char) b[2 + v % 32];
    }
    if (type == kQ4_K || type == kQ5_K) {
        const bool five = type == kQ5_K;
        device const uchar* b = blocks + (v / 256) * (five ? 176 : 144);
        const int i = (int) (v % 256), j64 = i / 64, half_ = (i % 64) / 32, l = i % 32;
        const float d = h16(b), mn = h16(b + 2);
        device const uchar* q = b + 4;
        const int is = 2 * j64 + half_;
        int sc, mm;
        if (is < 4) {
            sc = q[is] & 63, mm = q[is + 4] & 63;
        } else {
            sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4), mm = (q[is + 4] >> 4) | ((q[is] >> 6) << 4);
        }
        const uchar lo = b[(five ? 48 : 16) + 32 * j64 + l];
        int val = half_ ? (lo >> 4) : (lo & 0xF);
        if (five) val += ((b[16 + l] >> (2 * j64 + half_)) & 1) ? 16 : 0;
        return d * (float) sc * (float) val - mn * (float) mm;
    }
    if (type == kQ6_K) {
        device const uchar* b = blocks + (v / 256) * 210;
        const int i = (int) (v % 256), n = i / 128, lq = i % 128, qd = lq / 32, l = lq % 32;
        device const uchar* ql = b + n * 64;
        device const uchar* qh = b + 128 + n * 32;
        device const char* sc = (device const char*) b + 192 + n * 8;
        const float d = h16(b + 208);
        const uchar lo = ql[l + ((qd & 1) ? 32 : 0)];
        const int nib = qd >= 2 ? (lo >> 4) : (lo & 0xF);
        const int q = (int) (char) (nib | (((qh[l] >> (2 * qd)) & 3) << 4)) - 32;
        return d * (float) sc[l / 16 + 2 * qd] * (float) q;
    }
    return 0.0f;
}
inline ulong row_bytes(int type, int K) {
    if (type == kNVFP4) return (ulong) K * 36 / 64;
    if (type == kQ8_0) return (ulong) K * 34 / 32;
    if (type == kQ4_K) return (ulong) K * 144 / 256;
    if (type == kQ5_K) return (ulong) K * 176 / 256;
    if (type == kQ6_K) return (ulong) K * 210 / 256;
    return 0;
}

// x as float or half (the down rows read the FP16 activations)
template <typename X> inline float4 ld4(device const X* x, int i) { return float4(*(device const vec<X, 4>*) (x + i)); }

// one 16-value unit's dot (unit u of the row): NVFP4 sub-block u, or half u of Q8_0 block u/2
template <int TY, typename X> inline float unit_dot(device const uchar* row, device const X* x, int u) {
    if (TY == kNVFP4) {
        device const uchar* b = row + (u >> 2) * 36;
        const int sb = u & 3;
        const uint2 q = *(device const uint2*) (b + 4 + sb * 8);   // (36-byte blocks: 4-aligned)
        const int base = u * 16;
        float a = 0.0f;
        for (int w = 0; w < 2; ++w) {
            const uint qq = w ? q.y : q.x;
            const float4 xl = ld4(x, base + w * 4), xh = ld4(x, base + 8 + w * 4);
            a += kNV[qq & 0xF] * xl.x + kNV[(qq >> 4) & 0xF] * xh.x;
            a += kNV[(qq >> 8) & 0xF] * xl.y + kNV[(qq >> 12) & 0xF] * xh.y;
            a += kNV[(qq >> 16) & 0xF] * xl.z + kNV[(qq >> 20) & 0xF] * xh.z;
            a += kNV[(qq >> 24) & 0xF] * xl.w + kNV[(qq >> 28) & 0xF] * xh.w;
        }
        return a * ue4m3(b[sb]);
    } else {   // Q8_0
        device const uchar* b = row + (u >> 1) * 34;
        device const char* q = (device const char*) (b + 2 + (u & 1) * 16);
        const int base = u * 16;
        float a = 0.0f;
        for (int i = 0; i < 16; i += 4) {
            const float4 xv = ld4(x, base + i);
            a += (float) q[i] * xv.x + (float) q[i + 1] * xv.y + (float) q[i + 2] * xv.z + (float) q[i + 3] * xv.w;
        }
        return a * h16(b);
    }
}
// a row's dot by one simdgroup (lane-strided units, simd_sum)
template <int TY, typename X> inline float row_dot_sg(device const uchar* row, device const X* x, int K, ushort lane) {
    float a = 0.0f;
    if (TY == kNVFP4 || TY == kQ8_0) {
        for (int u = lane; u < K / 16; u += 32) a += unit_dot<TY, X>(row, x, u);
    } else {
        for (int v = lane; v < K; v += 32) a += decode_value(TY, row, (ulong) v) * (float) x[v];
    }
    return simd_sum(a);
}
inline float row_dot_any(int ty, device const uchar* row, device const float* x, int K, ushort lane) {
    if (ty == kNVFP4) return row_dot_sg<kNVFP4, float>(row, x, K, lane);
    if (ty == kQ8_0) return row_dot_sg<kQ8_0, float>(row, x, K, lane);
    float a = 0.0f;
    for (int v = lane; v < K; v += 32) a += decode_value(ty, row, (ulong) v) * x[v];
    return simd_sum(a);
}

// ---------------------------------------------------------------- products

struct MvArgs { int N, K, ty; };
// y[N] = W . x, a simdgroup a row, 8 rows a threadgroup of 256
kernel void ik2_mv_blocks(constant MvArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                          device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                          uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg * 8 + sg;
    if (r >= a.N) return;
    const float v = row_dot_any(a.ty, W + (ulong) r * row_bytes(a.ty, a.K), x, a.K, lane);
    if (lane == 0) y[r] = v;
}

kernel void ik2_mv_f16(constant MvArgs& a [[buffer(0)]], device const half* W [[buffer(1)]],
                       device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg * 8 + sg;
    if (r >= a.N) return;
    device const half* w = W + (ulong) r * a.K;
    float s = 0.0f;
    for (int v = lane; v < a.K; v += 32) s += (float) w[v] * x[v];
    s = simd_sum(s);
    if (lane == 0) y[r] = s;
}

// the token embedding row decoded
struct EmbArgs { int K, ty; ulong row; };
kernel void ik2_emb_row(constant EmbArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                        device float* y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if ((int) i >= a.K) return;
    y[i] = decode_value(a.ty, W + a.row * row_bytes(a.ty, a.K), i);
}

// ---------------------------------------------------------------- norms, elementwise

// a threadgroup's sum of v (256 threads: 8 simdgroups), every thread gets it
inline float tg_sum(float v, threadgroup float* sh, ushort sg, ushort lane, ushort nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (ushort i = 0; i < nsg; ++i) t += sh[i];
    return t;
}

struct RmsArgs { int D; float eps; int has_w; };
kernel void ik2_rms(constant RmsArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                    device const float* w [[buffer(2)]], device float* y [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]], ushort t [[thread_position_in_threadgroup]],
                    ushort nt [[threads_per_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[32];
    device const float* xr = x + (ulong) row * a.D;
    device float* yr = y + (ulong) row * a.D;
    float s = 0.0f;
    for (int d = t; d < a.D; d += nt) s += xr[d] * xr[d];
    s = tg_sum(s, sh, sg, lane, nt / 32);
    const float rs = 1.0f / sqrt(s / (float) a.D + a.eps);
    for (int d = t; d < a.D; d += nt) yr[d] = xr[d] * rs * (a.has_w ? w[d] : 1.0f);
}

struct NArgs { uint n; float cap; };
kernel void ik2_softcap(constant NArgs& a [[buffer(0)]], device float* x [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) x[i] = a.cap * tanh(x[i] / a.cap);
}
kernel void ik2_gate_mul(constant NArgs& a [[buffer(0)]], device float* o [[buffer(1)]], device const float* g [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < a.n) o[i] *= 1.0f / (1.0f + exp(-g[i]));
}
kernel void ik2_copy(constant NArgs& a [[buffer(0)]], device const float* s [[buffer(1)]], device float* d [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < a.n) d[i] = s[i];
}

// argmax over n (ties: the lower index); one threadgroup of 1024
kernel void ik2_argmax(constant NArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device int* out [[buffer(2)]],
                       ushort t [[thread_position_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup int si[32];
    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    for (uint i = t; i < a.n; i += 1024)
        if (x[i] > bv) bv = x[i], bi = (int) i;
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const int oi = simd_shuffle_down(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) sv[sg] = bv, si[sg] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        for (int s = 1; s < 32; ++s)
            if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) bv = sv[s], bi = si[s];
        out[0] = bi;
    }
}

// ---------------------------------------------------------------- clips, cache, attention

// the scaled L2 clip of G groups of D in place: v = x sc; x = v min(1, th / (|v| + 1e-6)) tau.  A simdgroup a group.
struct ClipArgs { int G, D; float th, tau; int has_sc; };
kernel void ik2_l2clip(constant ClipArgs& a [[buffer(0)]], device float* x [[buffer(1)]], device const float* sc [[buffer(2)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const int g = (int) tg * 8 + sg;
    if (g >= a.G) return;
    device float* xr = x + (ulong) g * a.D;
    float s = 0.0f;
    for (int d = lane; d < a.D; d += 32) {
        const float v = xr[d] * (a.has_sc ? sc[g * a.D + d] : 1.0f);
        s += v * v;
    }
    s = simd_sum(s);
    const float f = min(1.0f, a.th / (sqrt(s) + 1e-6f)) * a.tau;
    for (int d = lane; d < a.D; d += 32) xr[d] = xr[d] * (a.has_sc ? sc[g * a.D + d] : 1.0f) * f;
}

// k's clip and v's weightless RMS into the cache's slot as FP16 (a simdgroup a K / V head)
struct KvArgs { int KV, D, slot; float th, eps; };
kernel void ik2_kv_write(constant KvArgs& a [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                         device half* kc [[buffer(3)]], device half* vc [[buffer(4)]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (sg >= a.KV) return;
    device const float* kp = k + sg * a.D;
    device const float* vp = v + sg * a.D;
    float sk = 0.0f, sv = 0.0f;
    for (int d = lane; d < a.D; d += 32) sk += kp[d] * kp[d], sv += vp[d] * vp[d];
    sk = simd_sum(sk);
    sv = simd_sum(sv);
    const float f = min(1.0f, a.th / (sqrt(sk) + 1e-6f)), rs = 1.0f / sqrt(sv / (float) a.D + a.eps);
    device half* kd = kc + ((ulong) a.slot * a.KV + sg) * a.D;
    device half* vd = vc + ((ulong) a.slot * a.KV + sg) * a.D;
    for (int d = lane; d < a.D; d += 32) kd[d] = (half) (kp[d] * f), vd[d] = (half) (vp[d] * rs);
}

// bias[h][d] = r[h] . proj[d]
struct BiasArgs { int H, d_rel, extent; };
kernel void ik2_rel_bias(constant BiasArgs& a [[buffer(0)]], device const float* r [[buffer(1)]],
                         device const float* proj [[buffer(2)]], device float* bias [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if ((int) i >= a.H * a.extent) return;
    const int h = (int) i / a.extent, d = (int) i % a.extent;
    float s = 0.0f;
    for (int k = 0; k < a.d_rel; ++k) s += r[h * a.d_rel + k] * proj[d * a.d_rel + k];
    bias[i] = s;
}

// The decode attention, split over the keys: a threadgroup (4 simdgroups, 4 dims a lane, D <= 128) per (head, split)
// keeps an online softmax of its keys; ik2_attn_combine merges the splits with the sink.  part: [H][nsplit][D + 2].
struct AttnArgs { int H, Hkv, D, k0, nk, qpos, kv_cap, extent, window, chunk, nsplit; float qk_scale; };
kernel void ik2_attn_split(constant AttnArgs& a [[buffer(0)]], device const float* q [[buffer(1)]],
                           device const float* bias [[buffer(2)]], device const half* kc [[buffer(3)]],
                           device const half* vc [[buffer(4)]], device float* part [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float shm[4], shl[4];
    threadgroup float4 sha[4][32];
    const int h = (int) tg.x, s = (int) tg.y, g = h / (a.H / a.Hkv);
    const bool on = lane * 4 < a.D;   // (D <= 128, a multiple of 4: four dims a lane)
    const float4 qv = on ? *(device const float4*) (q + h * a.D + lane * 4) : float4(0.0f);
    const int j0 = s * a.chunk, j1 = min(a.nk, j0 + a.chunk);
    float m = -INFINITY, l = 0.0f;
    float4 acc = 0.0f;
    for (int j = j0 + sg; j < j1; j += 4) {
        const int kpos = a.k0 + j, dist = a.qpos - kpos;
        if (dist < 0 || dist >= a.window) continue;
        const int slot = a.kv_cap > 0 ? kpos % a.kv_cap : kpos;
        const ulong off = ((ulong) slot * a.Hkv + g) * a.D + (on ? lane * 4 : 0);
        const float4 kv = on ? float4(*(device const half4*) (kc + off)) : float4(0.0f);
        float lg = simd_sum(dot(qv, kv)) * a.qk_scale + (dist < a.extent ? bias[h * a.extent + dist] : 0.0f);
        const float mn = max(m, lg);
        const float c = exp(m - mn), p = exp(lg - mn);
        const float4 vv = on ? float4(*(device const half4*) (vc + off)) : float4(0.0f);
        acc = acc * c + p * vv;
        l = l * c + p;
        m = mn;
    }
    if (lane == 0) shm[sg] = m, shl[sg] = l;
    sha[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = -INFINITY;
        for (int i = 0; i < 4; ++i) M = max(M, shm[i]);
        float L = 0.0f;
        float4 A = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const float c = shm[i] == -INFINITY ? 0.0f : exp(shm[i] - M);
            L += shl[i] * c;
            A += sha[i][lane] * c;
        }
        device float* p = part + ((ulong) h * a.nsplit + s) * (a.D + 2);
        if (on) *(device float4*) (p + 2 + lane * 4) = A;
        if (lane == 0) p[0] = M, p[1] = L;
    }
}
kernel void ik2_attn_combine(constant AttnArgs& a [[buffer(0)]], device const float* part [[buffer(1)]],
                             device const float* sink [[buffer(2)]], device float* out [[buffer(3)]],
                             uint h [[threadgroup_position_in_grid]], ushort d [[thread_position_in_threadgroup]]) {
    device const float* p = part + (ulong) h * a.nsplit * (a.D + 2);
    float M = sink[h];
    for (int s = 0; s < a.nsplit; ++s) M = max(M, p[s * (a.D + 2)]);
    float L = exp(sink[h] - M), A = 0.0f;
    for (int s = 0; s < a.nsplit; ++s) {
        const float ms = p[s * (a.D + 2)];
        if (ms == -INFINITY) continue;
        const float c = exp(ms - M);
        L += p[s * (a.D + 2) + 1] * c;
        A += p[s * (a.D + 2) + 2 + d] * c;
    }
    out[h * a.D + d] = A / L;
}

// ---------------------------------------------------------------- convs, residuals, loop gates

// the folded short conv over T tokens (ref conv4): a thread a channel
struct ConvArgs { int C, T, heads, has_dyn, has_res; };
kernel void ik2_conv4(constant ConvArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device float* hist [[buffer(2)]],
                      device const float* w [[buffer(3)]], device const float* dyn [[buffer(4)]],
                      device const float* res [[buffer(5)]], device float* y [[buffer(6)]], uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int C = a.C;
    float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
    const float4 wc = *(device const float4*) (w + c * 4);
    const int hd = (int) c / (C / a.heads);
    for (int t = 0; t < a.T; ++t) {
        const ulong tc = (ulong) t * C + c;
        const float xn = x[tc];
        float s = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * xn;
        if (a.has_dyn) {
            device const float* dc = dyn + (ulong) t * a.heads * 4 + hd * 4;
            s += dc[0] * xn + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
        }
        if (a.has_res) s += res[tc];
        y[tc] = s;
        h0 = h1, h1 = h2, h2 = xn;
    }
    hist[c] = h0, hist[C + c] = h1, hist[2 * C + c] = h2;
}

// the attention residual: a threadgroup (256) a query over the n states (stride st_stride floats)
struct ResArgs { int n, C, st_stride; float eps; };
kernel void ik2_attn_res(constant ResArgs& a [[buffer(0)]], device const float* st [[buffer(1)]], device const float* q [[buffer(2)]],
                         device float* out [[buffer(3)]], uint qi [[threadgroup_position_in_grid]],
                         ushort t [[thread_position_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[32];
    threadgroup float p[32];
    const int C = a.C;
    device const float* qr = q + (ulong) qi * C;
    const float isc = 1.0f / sqrt((float) C);
    for (int i = 0; i < a.n; ++i) {
        device const float* s = st + (ulong) i * a.st_stride;
        float ss = 0.0f, dd = 0.0f;
        for (int c = t; c < C; c += 256) ss += s[c] * s[c], dd += qr[c] * s[c];
        ss = tg_sum(ss, sh, sg, lane, 8);
        dd = tg_sum(dd, sh, sg, lane, 8);
        if (t == 0) {
            const float rs = 1.0f / sqrt(ss / (float) C + a.eps);
            p[i] = dd * rs * isc;
            p[16 + i] = rs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY;
    for (int i = 0; i < a.n; ++i) m = max(m, p[i]);
    float sum = 0.0f;
    for (int i = 0; i < a.n; ++i) sum += exp(p[i] - m);
    for (int c = t; c < C; c += 256) {
        float o = 0.0f;
        for (int i = 0; i < a.n; ++i) o += exp(p[i] - m) / sum * p[16 + i] * st[(ulong) i * a.st_stride + c];
        out[(ulong) qi * C + c] = o;
    }
}

// the loop gate's low-rank code g[R] (a threadgroup of 256: the norms, then a simdgroup a rank row)
struct GateArgs { int C, R; float eps; };
kernel void ik2_loop_gate_g(constant GateArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                            device const float* m [[buffer(2)]], device const float* D [[buffer(3)]],
                            device float* g [[buffer(4)]], ushort t [[thread_position_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[32];
    const int C = a.C;
    float sx = 0.0f, sm = 0.0f;
    for (int c = t; c < C; c += 256) sx += x[c] * x[c], sm += m[c] * m[c];
    sx = tg_sum(sx, sh, sg, lane, 8);
    sm = tg_sum(sm, sh, sg, lane, 8);
    const float rx = 1.0f / sqrt(sx / (float) C + a.eps), rm = 1.0f / sqrt(sm / (float) C + a.eps);
    for (int r = sg; r < a.R; r += 8) {
        device const float* dr = D + (ulong) r * 2 * C;
        float ax = 0.0f, am = 0.0f;
        for (int c = lane; c < C; c += 32) ax += dr[c] * x[c], am += dr[C + c] * m[c];
        ax = simd_sum(ax);
        am = simd_sum(am);
        if (lane == 0) g[r] = rx * ax + rm * am;
    }
}
// y = (1 - tanh(F g)) x + tanh(G g) m, a thread a channel (x and y may alias)
kernel void ik2_loop_gate_y(constant GateArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                            device const float* m [[buffer(2)]], device const float* F [[buffer(3)]],
                            device const float* G [[buffer(4)]], device const float* g [[buffer(5)]],
                            device float* y [[buffer(6)]], uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    float f = 0.0f, gn = 0.0f;
    for (int r = 0; r < a.R; ++r) f += F[(ulong) r * a.C + c] * g[r], gn += G[(ulong) r * a.C + c] * g[r];
    y[c] = (1.0f - tanh(f)) * x[c] + tanh(gn) * m[c];
}

// ---------------------------------------------------------------- the MoE

// the router (ref route), one thread: E <= 256, K <= 64.  wt[k] gets the down tensor's per-expert scale folded in,
// sg[k] the gate_up one (1 where the tensor has none: the caller's scale buffers are ones)
struct RouteArgs { int E, K; float scale; };
kernel void ik2_route(constant RouteArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]],
                      device const float* bias [[buffer(2)]], device const float* gu_scale [[buffer(3)]],
                      device const float* dn_scale [[buffer(4)]], device int* top [[buffer(5)]],
                      device float* w [[buffer(6)]], device float* wt [[buffer(7)]], device float* sgu [[buffer(8)]],
                      uint t [[thread_position_in_grid]]) {
    if (t != 0) return;
    float v[256];
    bool taken[256];
    for (int e = 0; e < a.E; ++e) v[e] = 1.0f / (1.0f + exp(-logits[e])) + bias[e], taken[e] = false;
    int tp[64];
    for (int k = 0; k < a.K; ++k) {
        int best = -1;
        for (int e = 0; e < a.E; ++e)
            if (!taken[e] && (best < 0 || v[e] > v[best])) best = e;
        taken[best] = true;
        tp[k] = best;
    }
    for (int i = 1; i < a.K; ++i) {
        const int x = tp[i];
        int b = i - 1;
        for (; b >= 0 && tp[b] > x; --b) tp[b + 1] = tp[b];
        tp[b + 1] = x;
    }
    float sum = 0.0f, ww[64];
    for (int k = 0; k < a.K; ++k) sum += (ww[k] = 1.0f / (1.0f + exp(-logits[tp[k]])));
    for (int k = 0; k < a.K; ++k) {
        const float x = ww[k] / (sum + 1e-20f) * a.scale;
        top[k] = tp[k];
        w[k] = x;
        wt[k] = x * dn_scale[tp[k]];
        sgu[k] = gu_scale[tp[k]];
    }
}

// gate and up rows of the K picked experts and the softcapped SwiGLU: grid (F / 8, K), a simdgroup a row i
// (gate row i and up row F + i of expert top[k]); h16[k][F]
struct ExpArgs { int C, F, ty; ulong per, rb; float gcap, ucap; };
template <int TY>
inline void gate_up_body(constant ExpArgs& a, device const uchar* gu, device const int* top, device const float* sgu,
                         device const float* x, device half* h, uint2 tg, ushort sg, ushort lane) {
    const int i = (int) tg.x * 8 + sg, k = (int) tg.y;
    if (i >= a.F) return;
    device const uchar* ex = gu + (ulong) top[k] * a.per;
    const float s = sgu[k];
    const float gd = row_dot_sg<TY, float>(ex + (ulong) i * a.rb, x, a.C, lane) * s;
    const float ud = row_dot_sg<TY, float>(ex + (ulong) (a.F + i) * a.rb, x, a.C, lane) * s;
    if (lane == 0)
        h[k * a.F + i] = (half) (a.gcap * tanh(gd / a.gcap) * (1.0f / (1.0f + exp(-gd))) * a.ucap * tanh(ud / a.ucap));
}
kernel void ik2_experts_gate_up(constant ExpArgs& a [[buffer(0)]], device const uchar* gu [[buffer(1)]],
                                device const int* top [[buffer(2)]], device const float* sgu [[buffer(3)]],
                                device const float* x [[buffer(4)]], device half* h [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    if (a.ty == kNVFP4) gate_up_body<kNVFP4>(a, gu, top, sgu, x, h, tg, sg, lane);
    else if (a.ty == kQ8_0) gate_up_body<kQ8_0>(a, gu, top, sgu, x, h, tg, sg, lane);
    else gate_up_body<kQ4_K>(a, gu, top, sgu, x, h, tg, sg, lane);   // (any other: the generic decoder)
}

// down rows: y[k][C] = down_e . h16[k], grid (C / 8, K)
template <int TY>
inline void down_body(constant ExpArgs& a, device const uchar* dn, device const int* top, device const half* h,
                      device float* y, uint2 tg, ushort sg, ushort lane) {
    const int r = (int) tg.x * 8 + sg, k = (int) tg.y;
    if (r >= a.C) return;
    device const uchar* ex = dn + (ulong) top[k] * a.per;
    const float v = row_dot_sg<TY, half>(ex + (ulong) r * a.rb, h + k * a.F, a.F, lane);
    if (lane == 0) y[k * a.C + r] = v;
}
kernel void ik2_experts_down(constant ExpArgs& a [[buffer(0)]], device const uchar* dn [[buffer(1)]],
                             device const int* top [[buffer(2)]], device const half* h [[buffer(3)]],
                             device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (a.ty == kNVFP4) down_body<kNVFP4>(a, dn, top, h, y, tg, sg, lane);
    else if (a.ty == kQ8_0) down_body<kQ8_0>(a, dn, top, h, y, tg, sg, lane);
    else down_body<kQ4_K>(a, dn, top, h, y, tg, sg, lane);
}

// out[C] = conv(sum_k wt[k] y[k]) + res; a thread a channel
struct CombArgs { int K, C, has_res; };
kernel void ik2_moe_combine_conv(constant CombArgs& a [[buffer(0)]], device const float* y [[buffer(1)]],
                                 device const float* wt [[buffer(2)]], device float* hist [[buffer(3)]],
                                 device const float* w [[buffer(4)]], device const float* res [[buffer(5)]],
                                 device float* out [[buffer(6)]], uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int C = a.C;
    float s = 0.0f;
    for (int k = 0; k < a.K; ++k) s += wt[k] * y[(ulong) k * C + c];
    const float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
    const float4 wc = *(device const float4*) (w + c * 4);
    float b = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * s;
    if (a.has_res) b += res[c];
    out[c] = b;
    hist[c] = h1, hist[C + c] = h2, hist[2 * C + c] = s;
}
