// src/ik2/metal/kernels/ik2.metal - Inkling-2-Mini's decode ops on Metal; each kernel's arithmetic is the function of
// the same name in ../ik2_metal_ref.hpp (the parity tests hold them to it).  Compiled at run time by mtl_rt.
//
// Row dots read the GGUF blocks as the file holds them, a "unit" of 16 values a lane: NVFP4's sub-block (8 bytes and
// its UE4M3 scale), half a Q8_0 block; the K-quants (not in UD-Q4_K_XL) go through the generic value decoder.

constant int kF16 = 1, kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kNVFP4 = 40;
constant float kNV[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float ue4m3(uchar x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF, m = x & 7;
    return e == 0 ? ldexp((float) m, -10) : ldexp(1.0f + (float) m / 8.0f, e - 8);
}
// the precise tanh: fast math's is off everywhere (Inkling-2-Mini's KL to the CPU ops 2.6e-4 -> 5.7e-6) and zeroed
// a saturated SwiGLU (g / gcap = 43.7) on an M2 Max
inline float tanh_(float x) { return precise::tanh(x); }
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
    if (type == kF16) return (ulong) K * 2;
    return 0;
}

// x as float or half (the down rows read the FP16 activations)
template <typename X> inline float4 ld4(device const X* x, int i) { return float4(*(device const vec<X, 4>*) (x + i)); }

// one 16-value unit (unit u of a row) decoded: lo = values 0..7, hi = 8..15 of the unit (float4 pairs), scale apart -
// NVFP4's sub-block u (its codes; the UE4M3 scale returned), or half u of Q8_0 block u/2 (int8s; the F16 scale)
struct Unit { float4 a, b, c, d; float s; };   // values 0-3, 4-7, 8-11, 12-15
// an NVFP4 code's doubled e2m1 value from the low 4 bits of q: the magnitudes 0 1 2 3 4 6 8 12 packed as nibbles
// (a shift, not a table: a divergent constant-memory lookup serializes the simdgroup)
inline float nv(uint q) {
    const float m = (float) ((0xC8643210u >> ((q & 7u) * 4u)) & 0xFu);
    return (q & 8u) ? -m : m;
}
// the low nibbles of q's four bytes as values x 2^-15: an e2m1 code s|e|m set into FP16's bits as s at 15 and e m at
// 10..9 reads 2^(e-15) (1 + m/2) (e > 0) or m 2^-15 (e = 0) - the doubled e2m1 value times 2^-15, exactly
inline float4 nv4(uint q) {
    const uint t = q & 0x0F0F0F0Fu;
    const uint p01 = (t & 0xFu) | ((t & 0xF00u) << 8), p23 = ((t >> 16) & 0xFu) | ((t >> 8) & 0xF0000u);
    const uint b01 = ((p01 & 0x70007u) << 9) | ((p01 & 0x80008u) << 12);
    const uint b23 = ((p23 & 0x70007u) << 9) | ((p23 & 0x80008u) << 12);
    return float4(float2(as_type<half2>(b01)), float2(as_type<half2>(b23)));
}
template <int TY> inline Unit unit_decode(device const uchar* row, int u) {
    Unit w;
    if (TY == kNVFP4) {
        device const uchar* b = row + (u >> 2) * 36;
        const int sb = u & 3;
        const uint2 q = *(device const uint2*) (b + 4 + sb * 8);   // (36-byte blocks: 4-aligned)
        w.a = nv4(q.x), w.b = nv4(q.y), w.c = nv4(q.x >> 4), w.d = nv4(q.y >> 4);
        w.s = ue4m3(b[sb]) * 32768.0f;   // (nv4's values are the codes x 2^-15)
    } else {   // Q8_0
        device const uchar* b = row + (u >> 1) * 34;
        device const char* q = (device const char*) (b + 2 + (u & 1) * 16);
        w.a = float4(q[0], q[1], q[2], q[3]), w.b = float4(q[4], q[5], q[6], q[7]);
        w.c = float4(q[8], q[9], q[10], q[11]), w.d = float4(q[12], q[13], q[14], q[15]);
        w.s = h16(b);
    }
    return w;
}
template <typename X> inline float unit_dot_x(thread const Unit& w, device const X* x, int u) {
    const int base = u * 16;
    return (dot(w.a, ld4(x, base)) + dot(w.b, ld4(x, base + 4)) + dot(w.c, ld4(x, base + 8)) +
            dot(w.d, ld4(x, base + 12))) * w.s;
}

// a row's dots with NT token rows of x (stride K) by one simdgroup: lane-strided units, simd_sum each (NT a
// compile-time count: the accumulators stay in registers)
template <int TY, typename X, int NT>
inline void row_dots(device const uchar* row, device const X* x, int K, ushort lane, thread float* out) {
    float a[NT];
    for (int j = 0; j < NT; ++j) a[j] = 0.0f;
    if (TY == kNVFP4 || TY == kQ8_0) {
        for (int u = lane; u < K / 16; u += 32) {
            const Unit w = unit_decode<TY>(row, u);
            for (int j = 0; j < NT; ++j) a[j] += unit_dot_x(w, x + (ulong) j * K, u);
        }
    } else {
        for (int v = lane; v < K; v += 32) {
            const float w = decode_value(TY, row, (ulong) v);
            for (int j = 0; j < NT; ++j) a[j] += w * (float) x[(ulong) j * K + v];
        }
    }
    for (int j = 0; j < NT; ++j) out[j] = simd_sum(a[j]);
}
// one token's dots with NR rows at once (x's 16 values loaded once for all of them)
template <int TY, typename X, int NR>
inline void rows_dot(device const uchar* const thread* rows, device const X* x, int K, ushort lane, thread float* out) {
    float a[NR];
    for (int r = 0; r < NR; ++r) a[r] = 0.0f;
    if (TY == kNVFP4 || TY == kQ8_0) {
        for (int u = lane; u < K / 16; u += 32) {
            const int base = u * 16;
            const float4 x0 = ld4(x, base), x1 = ld4(x, base + 4), x2 = ld4(x, base + 8), x3 = ld4(x, base + 12);
            for (int r = 0; r < NR; ++r) {
                const Unit w = unit_decode<TY>(rows[r], u);
                a[r] += (dot(w.a, x0) + dot(w.b, x1) + dot(w.c, x2) + dot(w.d, x3)) * w.s;
            }
        }
    } else {
        for (int v = lane; v < K; v += 32)
            for (int r = 0; r < NR; ++r) a[r] += decode_value(TY, rows[r], (ulong) v) * (float) x[v];
    }
    for (int r = 0; r < NR; ++r) out[r] = simd_sum(a[r]);
}
// the same over gathered rows: token j's x at x + idx[j] * K
template <int TY, typename X, int NT>
inline void row_dots_idx(device const uchar* row, device const X* x, int K, thread const int* idx, ushort lane,
                         thread float* out) {
    float a[NT];
    for (int j = 0; j < NT; ++j) a[j] = 0.0f;
    if (TY == kNVFP4 || TY == kQ8_0) {
        for (int u = lane; u < K / 16; u += 32) {
            const Unit w = unit_decode<TY>(row, u);
            for (int j = 0; j < NT; ++j) a[j] += unit_dot_x(w, x + (ulong) idx[j] * K, u);
        }
    } else {
        for (int v = lane; v < K; v += 32) {
            const float w = decode_value(TY, row, (ulong) v);
            for (int j = 0; j < NT; ++j) a[j] += w * (float) x[(ulong) idx[j] * K + v];
        }
    }
    for (int j = 0; j < NT; ++j) out[j] = simd_sum(a[j]);
}

// ---------------------------------------------------------------- products

struct MvArgs { int N, K, ty, T; };
// y[T][N] = W . x[T][K]: a simdgroup a row (8 tokens at a time), 8 rows a threadgroup of 256
template <int TY>
inline void mv_body(constant MvArgs& a, device const uchar* W, device const float* x, device float* y, int r, ushort lane) {
    device const uchar* row = W + (ulong) r * row_bytes(a.ty, a.K);
    int t0 = 0;
    for (; t0 + 8 <= a.T; t0 += 8) {
        float o[8];
        row_dots<TY, float, 8>(row, x + (ulong) t0 * a.K, a.K, lane, o);
        if (lane == 0)
            for (int j = 0; j < 8; ++j) y[(ulong) (t0 + j) * a.N + r] = o[j];
    }
    for (; t0 < a.T; ++t0) {
        float o;
        row_dots<TY, float, 1>(row, x + (ulong) t0 * a.K, a.K, lane, &o);
        if (lane == 0) y[(ulong) t0 * a.N + r] = o;
    }
}
kernel void ik2_mv_blocks(constant MvArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                          device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                          uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg * 8 + sg;
    if (r >= a.N) return;
    if (a.ty == kNVFP4) mv_body<kNVFP4>(a, W, x, y, r, lane);
    else if (a.ty == kQ8_0) mv_body<kQ8_0>(a, W, x, y, r, lane);
    else if (a.ty == kQ4_K) mv_body<kQ4_K>(a, W, x, y, r, lane);
    else if (a.ty == kQ5_K) mv_body<kQ5_K>(a, W, x, y, r, lane);
    else mv_body<kQ6_K>(a, W, x, y, r, lane);
}
// one token: two rows a simdgroup, 16 a threadgroup
template <int TY>
inline void mv1_body(constant MvArgs& a, device const uchar* W, device const float* x, device float* y, int r, ushort lane) {
    const ulong rb = row_bytes(a.ty, a.K);
    device const uchar* rows[2] = {W + (ulong) r * rb, W + (ulong) min(r + 1, a.N - 1) * rb};
    float o[2];
    rows_dot<TY, float, 2>(rows, x, a.K, lane, o);
    if (lane == 0) {
        y[r] = o[0];
        if (r + 1 < a.N) y[r + 1] = o[1];
    }
}
kernel void ik2_mv1_blocks(constant MvArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                           device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                           uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const int r = ((int) tg * 8 + sg) * 2;
    if (r >= a.N) return;
    if (a.ty == kNVFP4) mv1_body<kNVFP4>(a, W, x, y, r, lane);
    else if (a.ty == kQ8_0) mv1_body<kQ8_0>(a, W, x, y, r, lane);
    else if (a.ty == kQ4_K) mv1_body<kQ4_K>(a, W, x, y, r, lane);
    else if (a.ty == kQ5_K) mv1_body<kQ5_K>(a, W, x, y, r, lane);
    else mv1_body<kQ6_K>(a, W, x, y, r, lane);
}

// one token's y = W . x for an F16 matrix (K % 4 == 0): 4 rows a threadgroup of 128, a simdgroup a row, 4 values a load
kernel void ik2_mv1_f16(constant MvArgs& a [[buffer(0)]], device const half* W [[buffer(1)]],
                        device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                        uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg * 4 + sg;
    if (r >= a.N) return;
    device const half4* w = (device const half4*) (W + (ulong) r * a.K);
    device const float4* xv = (device const float4*) x;
    float s = 0.0f;
    for (int v = lane; v < a.K / 4; v += 32) s += dot(float4(w[v]), xv[v]);
    s = simd_sum(s);
    if (lane == 0) y[r] = s;
}
kernel void ik2_mv_f16(constant MvArgs& a [[buffer(0)]], device const half* W [[buffer(1)]],
                       device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg * 8 + sg;
    if (r >= a.N) return;
    device const half* w = W + (ulong) r * a.K;
    for (int t0 = 0; t0 < a.T; t0 += 8) {
        const int nt = min(8, a.T - t0);
        float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int v = lane; v < a.K; v += 32) {
            const float wv = (float) w[v];
            for (int j = 0; j < nt; ++j) s[j] += wv * x[(ulong) (t0 + j) * a.K + v];
        }
        for (int j = 0; j < nt; ++j) {
            const float o = simd_sum(s[j]);
            if (lane == 0) y[(ulong) (t0 + j) * a.N + r] = o;
        }
    }
}

// the token embedding rows decoded: grid (K / 256, T)
struct EmbArgs { int K, ty; };
kernel void ik2_emb_rows(constant EmbArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                         constant int* ids [[buffer(2)]], device float* y [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int) gid.x >= a.K) return;
    y[(ulong) gid.y * a.K + gid.x] = decode_value(a.ty, W + (ulong) ids[gid.y] * row_bytes(a.ty, a.K), gid.x);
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
    if (i < a.n) x[i] = a.cap * tanh_(x[i] / a.cap);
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

// the scaled L2 clip of n groups of D in place (G groups a token, token t at position pos0 + t): v = x sc;
// x = v min(1, th / (|v| + 1e-6)) tau, tau = 1 + alpha ln max(1, (pos + 1) / n_floor) where log_scale.  A simdgroup
// a group.
struct ClipArgs { int n, G, D; float th, alpha, n_floor; int pos0, log_scale, has_sc; };
kernel void ik2_l2clip(constant ClipArgs& a [[buffer(0)]], device float* x [[buffer(1)]], device const float* sc [[buffer(2)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const int gi = (int) tg * 8 + sg;
    if (gi >= a.n) return;
    const int g = gi % a.G, t = gi / a.G;
    const float tau = a.log_scale ? 1.0f + a.alpha * log(max(1.0f, ((float) (a.pos0 + t) + 1.0f) / a.n_floor)) : 1.0f;
    device float* xr = x + (ulong) gi * a.D;
    float s = 0.0f;
    for (int d = lane; d < a.D; d += 32) {
        const float v = xr[d] * (a.has_sc ? sc[g * a.D + d] : 1.0f);
        s += v * v;
    }
    s = simd_sum(s);
    const float f = min(1.0f, a.th / (sqrt(s) + 1e-6f)) * tau;
    for (int d = lane; d < a.D; d += 32) xr[d] = xr[d] * (a.has_sc ? sc[g * a.D + d] : 1.0f) * f;
}

// k's clip and v's weightless RMS into the cache as FP16: a threadgroup a token (slot (pos0 + t) % ring, ring 0: the
// position itself), a simdgroup a K / V head
struct KvArgs { int KV, D, pos0, ring; float th, eps; };
kernel void ik2_kv_write(constant KvArgs& a [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                         device half* kc [[buffer(3)]], device half* vc [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (sg >= a.KV) return;
    const int pos = a.pos0 + (int) t, slot = a.ring > 0 ? pos % a.ring : pos;
    device const float* kp = k + ((ulong) t * a.KV + sg) * a.D;
    device const float* vp = v + ((ulong) t * a.KV + sg) * a.D;
    float sk = 0.0f, sv = 0.0f;
    for (int d = lane; d < a.D; d += 32) sk += kp[d] * kp[d], sv += vp[d] * vp[d];
    sk = simd_sum(sk);
    sv = simd_sum(sv);
    const float f = min(1.0f, a.th / (sqrt(sk) + 1e-6f)), rs = 1.0f / sqrt(sv / (float) a.D + a.eps);
    device half* kd = kc + ((ulong) slot * a.KV + sg) * a.D;
    device half* vd = vc + ((ulong) slot * a.KV + sg) * a.D;
    for (int d = lane; d < a.D; d += 32) kd[d] = (half) (kp[d] * f), vd[d] = (half) (vp[d] * rs);
}

// The attention, split over the keys: a threadgroup (4 simdgroups, 4 dims a lane, D <= 128) per (head, token, split)
// keeps an online softmax of its keys; ik2_attn_combine merges the splits with the sink.  Query t at pos0 + t reads
// keys lo .. pos (lo = pos - window + 1, at least 0); the relative bias r[t][h] . proj[dist] rides the q . k sum
// (lanes below d_rel / 4 hold r's dims).  part: [T][H][nsplit][D + 2].
struct AttnArgs { int H, Hkv, D, d_rel, pos0, T, kv_cap, extent, window, chunk, nsplit; float qk_scale; };
kernel void ik2_attn_split(constant AttnArgs& a [[buffer(0)]], device const float* q [[buffer(1)]],
                           device const float* r [[buffer(2)]], device const float* proj [[buffer(3)]],
                           device const half* kc [[buffer(4)]], device const half* vc [[buffer(5)]],
                           device float* part [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float shm[4], shl[4];
    threadgroup float4 sha[4][32];
    const int h = (int) tg.x, t = (int) tg.y, s = (int) tg.z, g = h / (a.H / a.Hkv);
    const int qpos = a.pos0 + t, lo = max(0, qpos - a.window + 1), nk = qpos - lo + 1;
    const bool on = lane * 4 < a.D, ron = lane * 4 < a.d_rel;
    const float4 qv = on ? *(device const float4*) (q + ((ulong) t * a.H + h) * a.D + lane * 4) * a.qk_scale : float4(0.0f);
    const float4 rv = ron ? *(device const float4*) (r + ((ulong) t * a.H + h) * a.d_rel + lane * 4) : float4(0.0f);
    const int j0 = s * a.chunk, j1 = min(nk, j0 + a.chunk);
    float m = -INFINITY, l = 0.0f;
    float4 acc = 0.0f;
    for (int j = j0 + sg; j < j1; j += 4) {
        const int kpos = lo + j, dist = qpos - kpos;
        const int slot = a.kv_cap > 0 ? kpos % a.kv_cap : kpos;
        const ulong off = ((ulong) slot * a.Hkv + g) * a.D + (on ? lane * 4 : 0);
        const float4 kv = on ? float4(*(device const half4*) (kc + off)) : float4(0.0f);
        float part_ = dot(qv, kv);
        if (ron && dist < a.extent) part_ += dot(rv, *(device const float4*) (proj + (ulong) dist * a.d_rel + lane * 4));
        const float lg = simd_sum(part_);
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
        device float* p = part + (((ulong) t * a.H + h) * a.nsplit + s) * (a.D + 2);
        if (on) *(device float4*) (p + 2 + lane * 4) = A;
        if (lane == 0) p[0] = M, p[1] = L;
    }
}
// grid (H, T), D threads: out[t][h][D] = the splits merged, the sink (value 0) in the denominator
kernel void ik2_attn_combine(constant AttnArgs& a [[buffer(0)]], device const float* part [[buffer(1)]],
                             device const float* sink [[buffer(2)]], device float* out [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]]) {
    const int h = (int) tg.x, t = (int) tg.y;
    const int qpos = a.pos0 + t, nk = qpos - max(0, qpos - a.window + 1) + 1;
    const int ns = min(a.nsplit, (nk + a.chunk - 1) / a.chunk);
    device const float* p = part + ((ulong) t * a.H + h) * a.nsplit * (a.D + 2);
    const float sk = sink[t * a.H + h];
    float M = sk;
    for (int s = 0; s < ns; ++s) M = max(M, p[s * (a.D + 2)]);
    float L = exp(sk - M), A = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const float ms = p[s * (a.D + 2)];
        if (ms == -INFINITY) continue;
        const float c = exp(ms - M);
        L += p[s * (a.D + 2) + 1] * c;
        A += p[s * (a.D + 2) + 2 + d] * c;
    }
    out[((ulong) t * a.H + h) * a.D + d] = A / L;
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

// the attention residual: a threadgroup (256) a (query, token) over the n states; state i of token t at
// st + i * st_stride + t * C (floats); out [nq][T][C]
struct ResArgs { int n, C, st_stride, T; float eps; };
kernel void ik2_attn_res(constant ResArgs& a [[buffer(0)]], device const float* st [[buffer(1)]], device const float* q [[buffer(2)]],
                         device float* out [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                         ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[32];
    threadgroup float p[32];
    const int C = a.C, qi = (int) tg.x, tok = (int) tg.y;
    device const float* qr = q + (ulong) qi * C;
    device const float* s0 = st + (ulong) tok * C;
    const float isc = 1.0f / sqrt((float) C);
    for (int i = 0; i < a.n; ++i) {
        device const float* s = s0 + (ulong) i * a.st_stride;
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
    device float* o = out + ((ulong) qi * a.T + tok) * C;
    for (int c = t; c < C; c += 256) {
        float v = 0.0f;
        for (int i = 0; i < a.n; ++i) v += exp(p[i] - m) / sum * p[16 + i] * s0[(ulong) i * a.st_stride + c];
        o[c] = v;
    }
}

// the loop gate's low-rank code g[t][R] (a threadgroup of 256 a token: the norms, then a simdgroup a rank row)
struct GateArgs { int C, R; float eps; };
kernel void ik2_loop_gate_g(constant GateArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                            device const float* m [[buffer(2)]], device const float* D [[buffer(3)]],
                            device float* g [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    // grid (R / 4, T), 128 threads: each threadgroup the two norms (cheap, cached) and 4 rank rows, a simdgroup a row
    threadgroup float sh[32];
    const int C = a.C, tok = (int) tg.y, r = (int) tg.x * 4 + sg;
    x += (ulong) tok * C, m += (ulong) tok * C, g += (ulong) tok * a.R;
    float sx = 0.0f, sm = 0.0f;
    for (int c = t * 4; c < C; c += 128 * 4) {
        const float4 xv = *(device const float4*) (x + c), mv = *(device const float4*) (m + c);
        sx += dot(xv, xv), sm += dot(mv, mv);
    }
    sx = tg_sum(sx, sh, sg, lane, 4);
    sm = tg_sum(sm, sh, sg, lane, 4);
    if (r >= a.R) return;
    const float rx = 1.0f / sqrt(sx / (float) C + a.eps), rm = 1.0f / sqrt(sm / (float) C + a.eps);
    device const float* dr = D + (ulong) r * 2 * C;
    float ax = 0.0f, am = 0.0f;
    for (int c = lane * 4; c < C; c += 32 * 4) {
        ax += dot(*(device const float4*) (dr + c), *(device const float4*) (x + c));
        am += dot(*(device const float4*) (dr + C + c), *(device const float4*) (m + c));
    }
    ax = simd_sum(ax);
    am = simd_sum(am);
    if (lane == 0) g[r] = rx * ax + rm * am;
}
// y = (1 - tanh(F g)) x + tanh(G g) m: grid (C / 256, T), a thread a channel (x and y may alias)
kernel void ik2_loop_gate_y(constant GateArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                            device const float* m [[buffer(2)]], device const float* F [[buffer(3)]],
                            device const float* G [[buffer(4)]], device const float* g [[buffer(5)]],
                            device float* y [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x, tok = (int) gid.y;
    if (c >= a.C) return;
    device const float* gt = g + (ulong) tok * a.R;
    float f = 0.0f, gn = 0.0f;
    for (int r = 0; r < a.R; ++r) f += F[(ulong) r * a.C + c] * gt[r], gn += G[(ulong) r * a.C + c] * gt[r];
    const ulong i = (ulong) tok * a.C + c;
    y[i] = (1.0f - tanh_(f)) * x[i] + tanh_(gn) * m[i];
}

// ---------------------------------------------------------------- the MoE

// the router (ref route), a threadgroup (256) a token: E <= 256, K <= 64.  The K picks one at a time, each the largest
// of sigmoid + bias not yet taken (ties: the lower expert), then ascending.  wt[t][k] gets the down tensor's
// per-expert scale folded in, sgu[t][k] the gate_up one (1 where the tensor has none: the caller's buffers are ones)
struct RouteArgs { int E, K, T; float scale; };
kernel void ik2_route(constant RouteArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]],
                      device const float* bias [[buffer(2)]], device const float* gu_scale [[buffer(3)]],
                      device const float* dn_scale [[buffer(4)]], device int* top [[buffer(5)]],
                      device float* w [[buffer(6)]], device float* wt [[buffer(7)]], device float* sgu [[buffer(8)]],
                      uint t [[threadgroup_position_in_grid]], ushort e [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup int picks[64];
    logits += (ulong) t * a.E;
    const bool on = e < a.E;
    const float sig = on ? 1.0f / (1.0f + exp(-logits[e])) : 0.0f;
    float v = on ? sig + bias[e] : -INFINITY;
    for (int k = 0; k < a.K; ++k) {
        float mv = v;
        int mi = on && v > -INFINITY ? (int) e : 0x7FFFFFFF;
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(mv, o);
            const int oi = simd_shuffle_down(mi, o);
            if (ov > mv || (ov == mv && oi < mi)) mv = ov, mi = oi;
        }
        if (lane == 0) bv[sg] = mv, bi[sg] = mi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float best = bv[0];
        int besti = bi[0];
        for (int i = 1; i < 8; ++i)
            if (bv[i] > best || (bv[i] == best && bi[i] < besti)) best = bv[i], besti = bi[i];
        if ((int) e == besti) v = -INFINITY;   // (taken)
        if (e == 0) picks[k] = besti;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (e == 0) {
        int tp[64];
        for (int k = 0; k < a.K; ++k) tp[k] = picks[k];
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
            const int i = (int) t * a.K + k;
            top[i] = tp[k];
            w[i] = x;
            wt[i] = x * dn_scale[tp[k]];
            sgu[i] = gu_scale[tp[k]];
        }
    }
}

inline float swiglu_cap(float g, float u, float gcap, float ucap) {
    return gcap * tanh_(g / gcap) * (1.0f / (1.0f + exp(-g))) * ucap * tanh_(u / ucap);
}

// One token (decode): gate and up rows of its K picked experts and the softcapped SwiGLU: grid (F / 8, K), a
// simdgroup a row i (gate row i and up row F + i of expert top[k]); h16[k][F]
struct ExpArgs { int C, F, ty, T, K; ulong per, rb; float gcap, ucap; };
template <int TY>
inline void gate_up_body(constant ExpArgs& a, device const uchar* gu, device const int* top, device const float* sgu,
                         device const float* x, device half* h, uint2 tg, ushort sg, ushort lane) {
    const int i = (int) tg.x * 8 + sg, k = (int) tg.y;
    if (i >= a.F) return;
    device const uchar* ex = gu + (ulong) top[k] * a.per;
    device const uchar* rows[2] = {ex + (ulong) i * a.rb, ex + (ulong) (a.F + i) * a.rb};   // (gate's, up's)
    float o[2];
    rows_dot<TY, float, 2>(rows, x, a.C, lane, o);
    if (lane == 0) h[k * a.F + i] = (half) swiglu_cap(o[0] * sgu[k], o[1] * sgu[k], a.gcap, a.ucap);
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
// down rows: y[k][C] = down_e . h16[k], grid (C / 16, K): two rows a simdgroup
template <int TY>
inline void down_body(constant ExpArgs& a, device const uchar* dn, device const int* top, device const half* h,
                      device float* y, uint2 tg, ushort sg, ushort lane) {
    const int r = ((int) tg.x * 8 + sg) * 2, k = (int) tg.y;
    if (r >= a.C) return;
    device const uchar* ex = dn + (ulong) top[k] * a.per;
    device const uchar* rows[2] = {ex + (ulong) r * a.rb, ex + (ulong) min(r + 1, a.C - 1) * a.rb};
    float o[2];
    rows_dot<TY, half, 2>(rows, h + k * a.F, a.F, lane, o);
    if (lane == 0) {
        y[k * a.C + r] = o[0];
        if (r + 1 < a.C) y[k * a.C + r + 1] = o[1];
    }
}
kernel void ik2_experts_down(constant ExpArgs& a [[buffer(0)]], device const uchar* dn [[buffer(1)]],
                             device const int* top [[buffer(2)]], device const half* h [[buffer(3)]],
                             device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (a.ty == kNVFP4) down_body<kNVFP4>(a, dn, top, h, y, tg, sg, lane);
    else if (a.ty == kQ8_0) down_body<kQ8_0>(a, dn, top, h, y, tg, sg, lane);
    else down_body<kQ4_K>(a, dn, top, h, y, tg, sg, lane);
}

// A prompt chunk: grid (rows / 8, E), a threadgroup an expert - it gathers the (token, slot) picks of its expert
// (pair p = t K + k; at most one a token) and reads each row once for up to 4 of them at a time.
inline int gather_picks(constant ExpArgs& a, device const int* top, int e, threadgroup ushort* list,
                        threadgroup atomic_int* cnt, ushort tid) {
    if (tid == 0) atomic_store_explicit(cnt, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = tid; p < a.T * a.K; p += 256)
        if (top[p] == e) list[atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed)] = (ushort) p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return atomic_load_explicit(cnt, memory_order_relaxed);
}
template <int TY, int NT>
inline void gate_up_grp_n(constant ExpArgs& a, device const uchar* ex, device const float* sgu, device const float* x,
                          device half* h, threadgroup ushort* list, int j0, int i, ushort lane) {
    int tok[NT], pr[NT];
    for (int j = 0; j < NT; ++j) pr[j] = list[j0 + j], tok[j] = pr[j] / a.K;
    float gd[NT], ud[NT];
    row_dots_idx<TY, float, NT>(ex + (ulong) i * a.rb, x, a.C, tok, lane, gd);
    row_dots_idx<TY, float, NT>(ex + (ulong) (a.F + i) * a.rb, x, a.C, tok, lane, ud);
    if (lane == 0)
        for (int j = 0; j < NT; ++j)
            h[(ulong) pr[j] * a.F + i] = (half) swiglu_cap(gd[j] * sgu[pr[j]], ud[j] * sgu[pr[j]], a.gcap, a.ucap);
}
template <int TY>
inline void gate_up_grp_body(constant ExpArgs& a, device const uchar* gu, device const int* top, device const float* sgu,
                             device const float* x, device half* h, threadgroup ushort* list, int n, int e, int i,
                             ushort lane) {
    device const uchar* ex = gu + (ulong) e * a.per;
    int j0 = 0;
    for (; j0 + 4 <= n; j0 += 4) gate_up_grp_n<TY, 4>(a, ex, sgu, x, h, list, j0, i, lane);
    for (; j0 < n; ++j0) gate_up_grp_n<TY, 1>(a, ex, sgu, x, h, list, j0, i, lane);
}
kernel void ik2_experts_gate_up_grp(constant ExpArgs& a [[buffer(0)]], device const uchar* gu [[buffer(1)]],
                                    device const int* top [[buffer(2)]], device const float* sgu [[buffer(3)]],
                                    device const float* x [[buffer(4)]], device half* h [[buffer(5)]],
                                    uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort list[1024];
    threadgroup atomic_int cnt;
    const int e = (int) tg.y, n = gather_picks(a, top, e, list, &cnt, tid), i = (int) tg.x * 8 + sg;
    if (n == 0 || i >= a.F) return;
    if (a.ty == kNVFP4) gate_up_grp_body<kNVFP4>(a, gu, top, sgu, x, h, list, n, e, i, lane);
    else if (a.ty == kQ8_0) gate_up_grp_body<kQ8_0>(a, gu, top, sgu, x, h, list, n, e, i, lane);
    else gate_up_grp_body<kQ4_K>(a, gu, top, sgu, x, h, list, n, e, i, lane);
}
template <int TY, int NT>
inline void down_grp_n(constant ExpArgs& a, device const uchar* row, device const half* h, device float* y,
                       threadgroup ushort* list, int j0, int r, ushort lane) {
    int pr[NT];
    for (int j = 0; j < NT; ++j) pr[j] = list[j0 + j];
    float v[NT];
    row_dots_idx<TY, half, NT>(row, h, a.F, pr, lane, v);
    if (lane == 0)
        for (int j = 0; j < NT; ++j) y[(ulong) pr[j] * a.C + r] = v[j];
}
template <int TY>
inline void down_grp_body(constant ExpArgs& a, device const uchar* dn, device const half* h, device float* y,
                          threadgroup ushort* list, int n, int e, int r, ushort lane) {
    device const uchar* row = dn + (ulong) e * a.per + (ulong) r * a.rb;
    int j0 = 0;
    for (; j0 + 4 <= n; j0 += 4) down_grp_n<TY, 4>(a, row, h, y, list, j0, r, lane);
    for (; j0 < n; ++j0) down_grp_n<TY, 1>(a, row, h, y, list, j0, r, lane);
}
kernel void ik2_experts_down_grp(constant ExpArgs& a [[buffer(0)]], device const uchar* dn [[buffer(1)]],
                                 device const int* top [[buffer(2)]], device const half* h [[buffer(3)]],
                                 device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort list[1024];
    threadgroup atomic_int cnt;
    const int e = (int) tg.y, n = gather_picks(a, top, e, list, &cnt, tid), r = (int) tg.x * 8 + sg;
    if (n == 0 || r >= a.C) return;
    if (a.ty == kNVFP4) down_grp_body<kNVFP4>(a, dn, h, y, list, n, e, r, lane);
    else if (a.ty == kQ8_0) down_grp_body<kQ8_0>(a, dn, h, y, list, n, e, r, lane);
    else down_grp_body<kQ4_K>(a, dn, h, y, list, n, e, r, lane);
}

// out[t][C] = conv(sum_k wt[t][k] y[t K + k]) + res[t], the tokens in order (the conv's history rolls); a thread a
// channel
struct CombArgs { int K, C, has_res, T; };
kernel void ik2_moe_combine_conv(constant CombArgs& a [[buffer(0)]], device const float* y [[buffer(1)]],
                                 device const float* wt [[buffer(2)]], device float* hist [[buffer(3)]],
                                 device const float* w [[buffer(4)]], device const float* res [[buffer(5)]],
                                 device float* out [[buffer(6)]], uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int C = a.C;
    float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
    const float4 wc = *(device const float4*) (w + c * 4);
    for (int t = 0; t < a.T; ++t) {
        float s = 0.0f;
        for (int k = 0; k < a.K; ++k) s += wt[t * a.K + k] * y[((ulong) t * a.K + k) * C + c];
        float b = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * s;
        if (a.has_res) b += res[(ulong) t * C + c];
        out[(ulong) t * C + c] = b;
        h0 = h1, h1 = h2, h2 = s;
    }
    hist[c] = h0, hist[C + c] = h1, hist[2 * C + c] = h2;
}

// ---------------------------------------------------------------- prompt chunks: tiles on the simdgroup matrices

// A 32-row x 32-token tile of y[t][r] = W[r] . x[t] (F32 matrices, the weights decoded exactly): 4 simdgroups, each a
// 16 x 16 quarter; the K loop takes 32 values at a time into threadgroup memory - W's 64 units (a thread a unit, the
// first 64 threads) and x's 32 x 32 (the other 64 threads, 16 floats each).
template <int TY>
inline void tile_w(device const uchar* W, ulong rb, int r0, int k0, int u_tid, threadgroup float* Ws, int nrows) {
    const int row = u_tid / 2, uk = u_tid % 2;
    threadgroup float* d = Ws + row * 32 + uk * 16;
    if (row >= nrows) {
        for (int i = 0; i < 16; ++i) d[i] = 0.0f;
        return;
    }
    device const uchar* rp = W + (ulong) (r0 + row) * rb;
    if (TY == kNVFP4 || TY == kQ8_0) {
        const Unit w = unit_decode<TY>(rp, k0 / 16 + uk);
        *(threadgroup float4*) (d + 0) = w.a * w.s, *(threadgroup float4*) (d + 4) = w.b * w.s;
        *(threadgroup float4*) (d + 8) = w.c * w.s, *(threadgroup float4*) (d + 12) = w.d * w.s;
    } else if (TY == kF16) {
        device const half4* hp = (device const half4*) ((device const half*) rp + k0 + uk * 16);
        for (int i = 0; i < 4; ++i) *(threadgroup float4*) (d + 4 * i) = float4(hp[i]);
    } else {
        for (int i = 0; i < 16; ++i) d[i] = decode_value(TY, rp, (ulong) (k0 + uk * 16 + i));
    }
}
template <typename X>
inline void tile_x(device const X* x, int K, int k0, int x_tid, threadgroup float* Xs, thread const int* tok, int ntok) {
    const int t = x_tid / 2, part = x_tid % 2;   // (token row t of the tile, values part*16 .. +16)
    threadgroup float* d = Xs + t * 32 + part * 16;
    if (t >= ntok) {
        for (int i = 0; i < 16; i += 4) *(threadgroup float4*) (d + i) = float4(0.0f);
        return;
    }
    device const X* xr = x + (ulong) tok[0] * K + k0 + part * 16;
    for (int i = 0; i < 16; i += 4) *(threadgroup float4*) (d + i) = ld4(xr, i);
}
// the tile's MMA over one 32-wide K step: acc[i][j] += W rows (sr + 8i) . x tokens (st + 8j)
inline void tile_mma(threadgroup const float* Ws, threadgroup const float* Xs, int sr, int st,
                     thread simdgroup_float8x8 (&acc)[2][2]) {
    for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_float8x8 A0, A1, B0, B1;
        simdgroup_load(A0, Ws + (sr + 0) * 32 + kk, 32);
        simdgroup_load(A1, Ws + (sr + 8) * 32 + kk, 32);
        simdgroup_load(B0, Xs + (st + 0) * 32 + kk, 32, ulong2(0, 0), true);
        simdgroup_load(B1, Xs + (st + 8) * 32 + kk, 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], A0, B0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], A0, B1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], A1, B0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], A1, B1, acc[1][1]);
    }
}

// dense: grid (N / 32, ceil(T / 32)), 128 threads
template <int TY>
inline void mm_body(constant MvArgs& a, device const uchar* W, device const float* x, device float* y, uint2 tg,
                    ushort tid, ushort sg, threadgroup float* Ws, threadgroup float* Xs) {
    const int r0 = (int) tg.x * 32, t0 = (int) tg.y * 32, nt = min(32, a.T - t0), nr = min(32, a.N - r0);
    const int sr = (sg / 2) * 16, st = (sg % 2) * 16;
    const ulong rb = row_bytes(a.ty, a.K);
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int tok = t0 + (tid - 64) / 2;
    for (int k0 = 0; k0 < a.K; k0 += 32) {
        if (tid < 64) tile_w<TY>(W, rb, r0, k0, tid, Ws, nr);
        else tile_x<float>(x, a.K, k0, tid - 64, Xs, &tok, nt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tile_mma(Ws, Xs, sr, st, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the tile through threadgroup memory (Ws), [token][row], then the valid part out
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Ws + (st + 8 * j) * 32 + sr + 8 * i, 32, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 32 * 32; i += 128) {
        const int t = i / 32, r = i % 32;
        if (t < nt && r < nr) y[(ulong) (t0 + t) * a.N + r0 + r] = Ws[i];
    }
}
kernel void ik2_mm_blocks(constant MvArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                          device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Ws[32 * 32], Xs[32 * 32];
    if (a.ty == kF16) mm_body<kF16>(a, W, x, y, tg, tid, sg, Ws, Xs);
    else if (a.ty == kNVFP4) mm_body<kNVFP4>(a, W, x, y, tg, tid, sg, Ws, Xs);
    else if (a.ty == kQ8_0) mm_body<kQ8_0>(a, W, x, y, tg, tid, sg, Ws, Xs);
    else if (a.ty == kQ4_K) mm_body<kQ4_K>(a, W, x, y, tg, tid, sg, Ws, Xs);
    else if (a.ty == kQ5_K) mm_body<kQ5_K>(a, W, x, y, tg, tid, sg, Ws, Xs);
    else mm_body<kQ6_K>(a, W, x, y, tg, tid, sg, Ws, Xs);
}

// the by-expert gather for 128 threads
inline int gather_picks128(int TK, device const int* top, int e, threadgroup ushort* list, threadgroup atomic_int* cnt,
                           ushort tid) {
    if (tid == 0) atomic_store_explicit(cnt, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = tid; p < TK; p += 128)
        if (top[p] == e) list[atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed)] = (ushort) p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return atomic_load_explicit(cnt, memory_order_relaxed);
}

// gate / up of a chunk by expert: grid (F / 16, E), 128 threads; a tile = gate rows i0..i0+15 and up rows F+i0.. (the
// 32 tile rows) x 32 of the expert's picks; the SwiGLU on the tile, h16[pair][F]
template <int TY>
inline void mm_gate_up_body(constant ExpArgs& a, device const uchar* gu, device const int* top, device const float* sgu,
                            device const float* x, device half* h, uint2 tg, ushort tid, ushort sg,
                            threadgroup float* Ws, threadgroup float* Xs, threadgroup ushort* list, int n) {
    const int i0 = (int) tg.x * 16, e = (int) tg.y;
    const int sr = (sg / 2) * 16, st = (sg % 2) * 16;
    device const uchar* ex = gu + (ulong) e * a.per;
    for (int j0 = 0; j0 < n; j0 += 32) {
        const int nt = min(32, n - j0);
        simdgroup_float8x8 acc[2][2];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const int jt = (tid - 64) / 2;
        const int tok = jt < nt ? list[j0 + jt] / a.K : 0;
        for (int k0 = 0; k0 < a.C; k0 += 32) {
            if (tid < 64) {   // (tile rows 0..15 gate's i0.., 16..31 up's F + i0..)
                const int row = tid / 2;
                const int fr = row < 16 ? i0 + row : a.F + i0 + row - 16;
                tile_w<TY>(ex + (ulong) fr * a.rb - (ulong) row * a.rb, a.rb, 0, k0, tid, Ws, 32);
            } else {
                tile_x<float>(x, a.C, k0, tid - 64, Xs, &tok, nt);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tile_mma(Ws, Xs, sr, st, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Ws + (sr + 8 * i) * 32 + st + 8 * j, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int q = tid; q < 16 * 32; q += 128) {   // (Ws [row][token]: gate row q/32, up row 16 + q/32)
            const int r = q / 32, t = q % 32;
            if (t < nt) {
                const int pr = list[j0 + t];
                const float s = sgu[pr];
                h[(ulong) pr * a.F + i0 + r] = (half) swiglu_cap(Ws[r * 32 + t] * s, Ws[(16 + r) * 32 + t] * s, a.gcap, a.ucap);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void ik2_mm_gate_up(constant ExpArgs& a [[buffer(0)]], device const uchar* gu [[buffer(1)]],
                           device const int* top [[buffer(2)]], device const float* sgu [[buffer(3)]],
                           device const float* x [[buffer(4)]], device half* h [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Ws[32 * 32], Xs[32 * 32];
    threadgroup ushort list[1024];
    threadgroup atomic_int cnt;
    const int n = gather_picks128(a.T * a.K, top, (int) tg.y, list, &cnt, tid);
    if (n == 0) return;
    if (a.ty == kNVFP4) mm_gate_up_body<kNVFP4>(a, gu, top, sgu, x, h, tg, tid, sg, Ws, Xs, list, n);
    else if (a.ty == kQ8_0) mm_gate_up_body<kQ8_0>(a, gu, top, sgu, x, h, tg, tid, sg, Ws, Xs, list, n);
    else mm_gate_up_body<kQ4_K>(a, gu, top, sgu, x, h, tg, tid, sg, Ws, Xs, list, n);
}

// down of a chunk by expert: grid (C / 32, E), 128 threads; y[pair][C] = down_e . h16[pair]
template <int TY>
inline void mm_down_body(constant ExpArgs& a, device const uchar* dn, device const half* h, device float* y, uint2 tg,
                         ushort tid, ushort sg, threadgroup float* Ws, threadgroup float* Xs, threadgroup ushort* list,
                         int n) {
    const int r0 = (int) tg.x * 32, e = (int) tg.y;
    const int sr = (sg / 2) * 16, st = (sg % 2) * 16;
    device const uchar* ex = dn + (ulong) e * a.per;
    for (int j0 = 0; j0 < n; j0 += 32) {
        const int nt = min(32, n - j0);
        simdgroup_float8x8 acc[2][2];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const int jt = (tid - 64) / 2;
        const int pr = jt < nt ? list[j0 + jt] : 0;
        for (int k0 = 0; k0 < a.F; k0 += 32) {
            if (tid < 64) tile_w<TY>(ex, a.rb, r0, k0, tid, Ws, 32);
            else tile_x<half>(h, a.F, k0, tid - 64, Xs, &pr, nt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tile_mma(Ws, Xs, sr, st, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Ws + (sr + 8 * i) * 32 + st + 8 * j, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int q = tid; q < 32 * 32; q += 128) {
            const int r = q / 32, t = q % 32;
            if (t < nt) y[(ulong) list[j0 + t] * a.C + r0 + r] = Ws[r * 32 + t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void ik2_mm_down(constant ExpArgs& a [[buffer(0)]], device const uchar* dn [[buffer(1)]],
                        device const int* top [[buffer(2)]], device const half* h [[buffer(3)]],
                        device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Ws[32 * 32], Xs[32 * 32];
    threadgroup ushort list[1024];
    threadgroup atomic_int cnt;
    const int n = gather_picks128(a.T * a.K, top, (int) tg.y, list, &cnt, tid);
    if (n == 0) return;
    if (a.ty == kNVFP4) mm_down_body<kNVFP4>(a, dn, h, y, tg, tid, sg, Ws, Xs, list, n);
    else if (a.ty == kQ8_0) mm_down_body<kQ8_0>(a, dn, h, y, tg, tid, sg, Ws, Xs, list, n);
    else mm_down_body<kQ4_K>(a, dn, h, y, tg, tid, sg, Ws, Xs, list, n);
}
