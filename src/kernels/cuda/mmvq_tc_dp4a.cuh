// src/kernels/cuda/mmvq_tc_dp4a.cuh - mmvq_tc's work on cards with INT8 dot products but no integer tensor cores
// (compute capability 6.1 .. 7.2), included by mmvq_tc.cu.  A block takes a tile of rows and a tile of columns: the
// weights are unpacked once into shared memory for all its columns, and a thread holds an R x C piece of the result.
// Few columns take the narrow form instead.  The same integer sums as native_mmvq's; only the order of the float sums differs.
namespace dp4a {

constexpr int kColBytes = 320;  // the activation copy, a column's 256 values: the codes, then 8 float2 {d, code sum}

__global__ void prepare_kernel(const Q81* __restrict__ x, char* __restrict__ out, int nb, int ncols, int cols) {
    const int id = int(blockIdx.x) * int(blockDim.x >> 3) + int(threadIdx.x >> 3);   // 8 threads a 32-value block
    if (id >= cols * nb) return;
    const int l = int(threadIdx.x) & 7, c = id / nb, b = id % nb;
    char* const o = out + (std::size_t(c) * (nb / 8) + b / 8) * kColBytes;
    const int w = c < ncols ? x[std::size_t(c) * nb + b].qs[l] : 0;
    reinterpret_cast<int*>(o)[8 * (b & 7) + l] = w;
    if (l != 0) return;
    float d = 0.0f;
    int s = 0;
    if (c < ncols) {
        const Q81& k = x[std::size_t(c) * nb + b];
        d = __low2float(k.ds);
#if __CUDA_ARCH__ >= 610
        for (int i = 0; i < 8; ++i) s = __dp4a(k.qs[i], 0x01010101, s);
#endif
    }
    reinterpret_cast<float2*>(o + 256)[b & 7] = make_float2(d, float(s));
}

// A 256-value block: its bytes, where the code quads start; the fifth bits stand at byte 16
struct Q4 {
    static constexpr int kBytes = 144, kData = 16;
    static constexpr bool kHigh = false;
};
struct Q5 {
    static constexpr int kBytes = 176, kData = 48;
    static constexpr bool kHigh = true;
};

__device__ __forceinline__ uint32_t low4(uint32_t v, uint32_t hi, int j, bool high) {
    return (v & 0x0f0f0f0fu) | (high ? ((hi >> j) & 0x01010101u) << 4 : 0u);
}

/// S: the 32-value blocks a step.  The next step's global loads are under way while this one is computed.
template <typename F, int R, int TR, int C, int TC, int S>
__global__ __launch_bounds__(TR * TC, 2) void mm_kernel(const char* __restrict__ w, const char* __restrict__ act,
                                                        float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    constexpr int kT = TR * TC, kRows = R * TR, kCols = C * TC;
    // neighbouring lanes read neighbouring 16 bytes: no bank conflicts
    __shared__ int4 s_w[S * 2 * kRows];      // [block, quad][row in thread][thread row]
    __shared__ int4 s_a[S * 2 * kCols];
    __shared__ float2 s_wf[S * kRows];       // {scale, minimum}
    __shared__ float2 s_af[S * kCols];       // {d, code sum}
    constexpr float kBase = 12582912.0f;     // 1.5 * 2^23: an integer sum added to these bits is a float
    const int t = int(threadIdx.x), tr = t / TC, tc = t % TC, bpr = n_in / 256;
    const int row0 = int(blockIdx.y) * kRows, col0 = int(blockIdx.x) * kCols;
    // what this thread stages a step: weight quads, row heads, column quads, column scales (two blocks each)
    constexpr int nw = (S * kRows + kT - 1) / kT, nh = (kRows + kT - 1) / kT, na = (2 * S * kCols + kT - 1) / kT,
                  nf = (S / 2 * kCols + kT - 1) / kT;
    const char *pw[nw], *ph[nh], *pa[na], *pf[nf];
    const auto row_at = [&](int row) { return w + std::size_t(min(row0 + row, n_out - 1)) * (std::size_t(bpr) * F::kBytes); };
    const auto col_at = [&](int c) { return act + std::size_t(col0 + (c % TC) * C + c / TC) * (std::size_t(bpr) * kColBytes); };
#pragma unroll
    for (int i = 0; i < nw; ++i) pw[i] = row_at((t + i * kT) % kRows);
#pragma unroll
    for (int i = 0; i < nh; ++i) ph[i] = row_at((t + i * kT) % kRows);
#pragma unroll
    for (int i = 0; i < na; ++i) pa[i] = col_at((t + i * kT) % kCols) + 16 * ((t + i * kT) / kCols % (2 * S));
#pragma unroll
    for (int i = 0; i < nf; ++i) pf[i] = col_at((t + i * kT) % kCols) + 256 + 16 * ((t + i * kT) / kCols % (S / 2));
    uint4 gw[nw], gx[nw], gh[nh];
    int4 ga[na];
    float4 gf[nf];
    const auto fetch = [&](int st) {
        const int kb = st / (8 / S), part = st % (8 / S);
#pragma unroll
        for (int i = 0; i < nh; ++i) gh[i] = *reinterpret_cast<const uint4*>(ph[i] + kb * F::kBytes);
#pragma unroll
        for (int i = 0; i < nw; ++i) {
            const int q = (t + i * kT) / kRows % S;
            gw[i] = *reinterpret_cast<const uint4*>(pw[i] + (kb * F::kBytes + F::kData + part * (16 * S)) + 16 * q);
            gx[i] = F::kHigh ? *reinterpret_cast<const uint4*>(pw[i] + kb * F::kBytes + 16 + 16 * (q & 1)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < na; ++i) ga[i] = *reinterpret_cast<const int4*>(pa[i] + kb * kColBytes + part * (32 * S));
#pragma unroll
        for (int i = 0; i < nf; ++i) gf[i] = *reinterpret_cast<const float4*>(pf[i] + kb * kColBytes + part * (8 * S));
    };
    float acc[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
    const int steps = bpr * (8 / S);
    fetch(0);
    for (int st = 0; st < steps; ++st) {
        const int part = st % (8 / S);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < nw; ++i) {   // a quad of a 32-byte group is two blocks' quads
            const int u = t + i * kT, row = u % kRows, q = u / kRows % S, h = q & 1, p = q >> 1, j = part * S + 2 * p;
            if (u >= S * kRows) break;
            const uint4 v = gw[i], x = gx[i];
            s_w[(4 * p + h) * kRows + row] = make_int4(low4(v.x, x.x, j, F::kHigh), low4(v.y, x.y, j, F::kHigh),
                                                       low4(v.z, x.z, j, F::kHigh), low4(v.w, x.w, j, F::kHigh));
            s_w[(4 * p + 2 + h) * kRows + row] =
                make_int4(low4(v.x >> 4, x.x, j + 1, F::kHigh), low4(v.y >> 4, x.y, j + 1, F::kHigh),
                          low4(v.z >> 4, x.z, j + 1, F::kHigh), low4(v.w >> 4, x.w, j + 1, F::kHigh));
        }
#pragma unroll
        for (int i = 0; i < nh; ++i) {
            const int row = t + i * kT;
            if (row >= kRows) break;
            const uint4 h = gh[i];
            const half2 dd = *reinterpret_cast<const half2*>(&h.x);
            const float ds = __low2float(dd), dm = __high2float(dd);
            const bool up = part * S >= 4;
            const uint32_t sc = up ? (h.w & 0x0f0f0f0fu) | ((h.y & 0xc0c0c0c0u) >> 2) : h.y & 0x3f3f3f3fu;
            const uint32_t mn = up ? ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z & 0xc0c0c0c0u) >> 2) : h.z & 0x3f3f3f3fu;
#pragma unroll
            for (int j = 0; j < S; ++j) {
                const int at = 8 * ((part * S + j) & 3);
                s_wf[j * kRows + row] = make_float2(ds * float((sc >> at) & 0xffu), dm * float((mn >> at) & 0xffu));
            }
        }
#pragma unroll
        for (int i = 0; i < na; ++i)
            if (t + i * kT < 2 * S * kCols) s_a[t + i * kT] = ga[i];
#pragma unroll
        for (int i = 0; i < nf; ++i) {
            const int u = t + i * kT, c = u % kCols, j = 2 * (u / kCols);
            if (u >= S / 2 * kCols) break;
            s_af[j * kCols + c] = make_float2(gf[i].x, gf[i].y);
            s_af[(j + 1) * kCols + c] = make_float2(gf[i].z, gf[i].w);
        }
        __syncthreads();
        if (st + 1 < steps) fetch(st + 1);
#pragma unroll
        for (int j = 0; j < S; ++j) {
            int4 wq[R][2];
            float2 f[R];
            float base[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wq[r][0] = s_w[(2 * j * R + r) * TR + tr];
                wq[r][1] = s_w[((2 * j + 1) * R + r) * TR + tr];
                f[r] = s_wf[(j * R + r) * TR + tr];
                base[r] = f[r].x * kBase;   // exact: 17 bits times 2
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int4 a0 = s_a[(2 * j * C + c) * TC + tc], a1 = s_a[((2 * j + 1) * C + c) * TC + tc];
                const float2 s = s_af[(j * C + c) * TC + tc];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int d = 0x4b400000;
                    d = __dp4a(wq[r][0].x, a0.x, d);
                    d = __dp4a(wq[r][0].y, a0.y, d);
                    d = __dp4a(wq[r][0].z, a0.z, d);
                    d = __dp4a(wq[r][0].w, a0.w, d);
                    d = __dp4a(wq[r][1].x, a1.x, d);
                    d = __dp4a(wq[r][1].y, a1.y, d);
                    d = __dp4a(wq[r][1].z, a1.z, d);
                    d = __dp4a(wq[r][1].w, a1.w, d);
                    const float v = fmaf(f[r].x, __int_as_float(d), -base[r]);
                    acc[c][r] = fmaf(s.x, fmaf(-f[r].y, s.y, v), acc[c][r]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r * TR + tr, col = col0 + tc * C + c;
            if (row < n_out && col < ncols) y[std::size_t(col) * n_out + row] = acc[c][r];
        }
#endif
}

/// The narrow form: a warp takes R whole rows, a lane 64 values of each at a time, times C columns.  The rows stream
/// through the registers, so the weights' bandwidth is the limit up to about 8 columns.
template <typename F, int R, int C>
__global__ void mv_kernel(const char* __restrict__ w, const char* __restrict__ act, float* __restrict__ y, int n_in,
                          int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    constexpr float kBase = 12582912.0f;
    const int l = int(threadIdx.x) & 31, bpr = n_in / 256;
    const int row0 = (int(blockIdx.x) * int(blockDim.x >> 5) + int(threadIdx.x >> 5)) * R;
    if (row0 >= n_out) return;
    float acc[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
    const int row_bytes = bpr * F::kBytes, col_bytes = bpr * kColBytes;
    const char* pw[R];
#pragma unroll
    for (int r = 0; r < R; ++r) pw[r] = w + std::size_t(min(row0 + r, n_out - 1)) * row_bytes;   // past the end: the last row again
    for (int at = l; at < 4 * bpr; at += 32) {
        const int kb = at >> 2, p = at & 3, wo = kb * F::kBytes, ao = kb * kColBytes;
        uint4 v[R][2], hi[R][2], hd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            hd[r] = *reinterpret_cast<const uint4*>(pw[r] + wo);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                v[r][h] = *reinterpret_cast<const uint4*>(pw[r] + wo + F::kData + 32 * p + 16 * h);
                hi[r][h] = F::kHigh ? *reinterpret_cast<const uint4*>(pw[r] + wo + 16 + 16 * h) : make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int4 a[C][2];
            float2 s[C];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const char* const x = act + std::size_t(c) * col_bytes + ao;
                a[c][0] = *reinterpret_cast<const int4*>(x + 64 * p + 32 * j);
                a[c][1] = *reinterpret_cast<const int4*>(x + 64 * p + 32 * j + 16);
                s[c] = *reinterpret_cast<const float2*>(x + 256 + 16 * p + 8 * j);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const half2 dd = *reinterpret_cast<const half2*>(&hd[r].x);
                const uint32_t sc = p >= 2 ? (hd[r].w & 0x0f0f0f0fu) | ((hd[r].y & 0xc0c0c0c0u) >> 2) : hd[r].y & 0x3f3f3f3fu;
                const uint32_t mn = p >= 2 ? ((hd[r].w >> 4) & 0x0f0f0f0fu) | ((hd[r].z & 0xc0c0c0c0u) >> 2) : hd[r].z & 0x3f3f3f3fu;
                const int bit = 8 * (2 * (p & 1) + j);
                const float fs = __low2float(dd) * float((sc >> bit) & 0xffu), fm = -(__high2float(dd) * float((mn >> bit) & 0xffu));
                const float base = -(fs * kBase);
                int q[8];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    q[4 * h] = low4(v[r][h].x >> (4 * j), hi[r][h].x, 2 * p + j, F::kHigh);
                    q[4 * h + 1] = low4(v[r][h].y >> (4 * j), hi[r][h].y, 2 * p + j, F::kHigh);
                    q[4 * h + 2] = low4(v[r][h].z >> (4 * j), hi[r][h].z, 2 * p + j, F::kHigh);
                    q[4 * h + 3] = low4(v[r][h].w >> (4 * j), hi[r][h].w, 2 * p + j, F::kHigh);
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    int d = 0x4b400000;
                    d = __dp4a(q[0], a[c][0].x, d);
                    d = __dp4a(q[1], a[c][0].y, d);
                    d = __dp4a(q[2], a[c][0].z, d);
                    d = __dp4a(q[3], a[c][0].w, d);
                    d = __dp4a(q[4], a[c][1].x, d);
                    d = __dp4a(q[5], a[c][1].y, d);
                    d = __dp4a(q[6], a[c][1].z, d);
                    d = __dp4a(q[7], a[c][1].w, d);
                    acc[c][r] = fmaf(s[c].x, fmaf(fm, s[c].y, fmaf(fs, __int_as_float(d), base)), acc[c][r]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[c][r] += __shfl_xor_sync(0xffffffffu, acc[c][r], off);
        }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (l == ((c * R + r) & 31) && c < ncols && row0 + r < n_out) y[std::size_t(c) * n_out + row0 + r] = acc[c][r];
#endif
}

/// The form for one to two groups of 16 columns, where the weights' bandwidth still counts: a step is a whole 256-value
/// block, so the weights come in runs of 128 bytes a row (in mm_kernel's runs of 32 they come at a fraction of the
/// card's rate).  They stand packed in shared memory.
template <typename F, int R, int TR, int C, int TC>
__global__ void tile_kernel(const char* __restrict__ w, const char* __restrict__ act,
                                                        float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    constexpr int kT = TR * TC, kRows = R * TR, kCols = C * TC, kHi = F::kHigh ? 2 : 0;
    __shared__ int4 s_w[(8 + kHi) * kRows];   // [quad][row in thread][thread row], packed; the fifth bits last
    __shared__ float2 s_wf[8 * kRows];        // [block][row]: {scale, minimum}
    __shared__ int4 s_a[16 * kCols];          // [quad][column in thread][thread column]
    __shared__ float2 s_af[8 * kCols];        // [block][column]: {d, code sum}
    constexpr float kBase = 12582912.0f;
    const int t = int(threadIdx.x), tr = t / TC, tc = t % TC, bpr = n_in / 256;
    const int row0 = int(blockIdx.y) * kRows, col0 = int(blockIdx.x) * kCols;
    const auto row_at = [&](int row) { return w + std::size_t(min(row0 + row, n_out - 1)) * (std::size_t(bpr) * F::kBytes); };
    const auto col_at = [&](int c) { return act + std::size_t(col0 + c) * (std::size_t(bpr) * kColBytes); };
    // what this thread stages: neighbouring threads take neighbouring bytes
    constexpr int nw = (8 * kRows + kT - 1) / kT, nx = (kHi * kRows + kT - 1) / kT, nh = (kRows + kT - 1) / kT,
                  na = (20 * kCols + kT - 1) / kT;
    uint4 gw[nw], gx[nx + 1], gh[nh];
    int4 ga[na];
    const char *pw[nw], *ph[nh], *pa[na];
#pragma unroll
    for (int i = 0; i < nw; ++i) pw[i] = row_at((t + i * kT) / 8 % kRows) + F::kData + 16 * ((t + i * kT) & 7);
#pragma unroll
    for (int i = 0; i < nh; ++i) ph[i] = row_at((t + i * kT) % kRows);
#pragma unroll
    for (int i = 0; i < na; ++i) pa[i] = col_at((t + i * kT) / 20 % kCols) + 16 * ((t + i * kT) % 20);
    const auto fetch = [&](int kb) {
#pragma unroll
        for (int i = 0; i < nw; ++i) gw[i] = *reinterpret_cast<const uint4*>(pw[i] + kb * F::kBytes);
#pragma unroll
        for (int i = 0; i < nh; ++i) gh[i] = *reinterpret_cast<const uint4*>(ph[i] + kb * F::kBytes);
#pragma unroll
        for (int i = 0; i < nx; ++i)
            gx[i] = *reinterpret_cast<const uint4*>(row_at((t + i * kT) / 2 % kRows) + kb * F::kBytes + 16 + 16 * ((t + i * kT) & 1));
#pragma unroll
        for (int i = 0; i < na; ++i) ga[i] = *reinterpret_cast<const int4*>(pa[i] + kb * kColBytes);
    };
    float acc[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
    fetch(0);
    for (int kb = 0; kb < bpr; ++kb) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < nw; ++i)
            if (t + i * kT < 8 * kRows) s_w[((t + i * kT) & 7) * kRows + (t + i * kT) / 8] = make_int4(gw[i].x, gw[i].y, gw[i].z, gw[i].w);
#pragma unroll
        for (int i = 0; i < nx; ++i)
            if (t + i * kT < kHi * kRows) s_w[(8 + ((t + i * kT) & 1)) * kRows + (t + i * kT) / 2] = make_int4(gx[i].x, gx[i].y, gx[i].z, gx[i].w);
#pragma unroll
        for (int i = 0; i < nh; ++i) {
            const int row = t + i * kT;
            if (row >= kRows) break;
            const uint4 h = gh[i];
            const half2 dd = *reinterpret_cast<const half2*>(&h.x);
            const float ds = __low2float(dd), dm = __high2float(dd);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t sc = j >= 4 ? (h.w & 0x0f0f0f0fu) | ((h.y & 0xc0c0c0c0u) >> 2) : h.y & 0x3f3f3f3fu;
                const uint32_t mn = j >= 4 ? ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z & 0xc0c0c0c0u) >> 2) : h.z & 0x3f3f3f3fu;
                s_wf[j * kRows + row] = make_float2(ds * float((sc >> 8 * (j & 3)) & 0xffu), -(dm * float((mn >> 8 * (j & 3)) & 0xffu)));
            }
        }
#pragma unroll
        for (int i = 0; i < na; ++i) {
            const int u = t + i * kT, q = u % 20, c = u / 20;
            if (c >= kCols) break;
            const int at = (c / C) + (c % C) * TC;
            if (q < 16) s_a[q * kCols + at] = ga[i];
            else {
                s_af[2 * (q - 16) * kCols + at] = make_float2(__int_as_float(ga[i].x), __int_as_float(ga[i].y));
                s_af[(2 * (q - 16) + 1) * kCols + at] = make_float2(__int_as_float(ga[i].z), __int_as_float(ga[i].w));
            }
        }
        __syncthreads();
        if (kb + 1 < bpr) fetch(kb + 1);
        for (int p = 0; p < 4; ++p) {   // a real loop: unrolled it is past the instruction cache
            uint4 v[R][2], hi[R][2];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int4 a = s_w[((2 * p + h) * R + r) * TR + tr], b = F::kHigh ? s_w[((8 + h) * R + r) * TR + tr] : make_int4(0, 0, 0, 0);
                    v[r][h] = make_uint4(a.x, a.y, a.z, a.w), hi[r][h] = make_uint4(b.x, b.y, b.z, b.w);
                }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int q[R][8];
                float2 f[R];
                float base[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    f[r] = s_wf[((2 * p + j) * R + r) * TR + tr];
                    base[r] = -(f[r].x * kBase);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        q[r][4 * h] = low4(v[r][h].x >> (4 * j), hi[r][h].x, 2 * p + j, F::kHigh);
                        q[r][4 * h + 1] = low4(v[r][h].y >> (4 * j), hi[r][h].y, 2 * p + j, F::kHigh);
                        q[r][4 * h + 2] = low4(v[r][h].z >> (4 * j), hi[r][h].z, 2 * p + j, F::kHigh);
                        q[r][4 * h + 3] = low4(v[r][h].w >> (4 * j), hi[r][h].w, 2 * p + j, F::kHigh);
                    }
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const int4 a0 = s_a[((4 * p + 2 * j) * C + c) * TC + tc], a1 = s_a[((4 * p + 2 * j + 1) * C + c) * TC + tc];
                    const float2 s = s_af[((2 * p + j) * C + c) * TC + tc];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int d = 0x4b400000;
                        d = __dp4a(q[r][0], a0.x, d);
                        d = __dp4a(q[r][1], a0.y, d);
                        d = __dp4a(q[r][2], a0.z, d);
                        d = __dp4a(q[r][3], a0.w, d);
                        d = __dp4a(q[r][4], a1.x, d);
                        d = __dp4a(q[r][5], a1.y, d);
                        d = __dp4a(q[r][6], a1.z, d);
                        d = __dp4a(q[r][7], a1.w, d);
                        acc[c][r] = fmaf(s.x, fmaf(f[r].y, s.y, fmaf(f[r].x, __int_as_float(d), base[r])), acc[c][r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r * TR + tr, col = col0 + tc * C + c;
            if (row < n_out && col < ncols) y[std::size_t(col) * n_out + row] = acc[c][r];
        }
#endif
}

struct Form {
    int r, tr, c, tc, s;
};
// Measured on a Tesla P40 (glm_read_bench): the first for most matrices, the other for k / v's few rows
constexpr Form kForms[] = {{4, 16, 8, 4, 2}, {2, 16, 8, 4, 2}};
constexpr int kFormCount = int(sizeof(kForms) / sizeof(Form));

template <typename F, int I = 0>
void launch(int form, const void* w, const char* act, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if constexpr (I < kFormCount) {
        if (form != I) return launch<F, I + 1>(form, w, act, y, n_in, n_out, ncols, s);
        constexpr Form f = kForms[I];
        const dim3 grid(unsigned((ncols + f.c * f.tc - 1) / (f.c * f.tc)), unsigned((n_out + f.r * f.tr - 1) / (f.r * f.tr)));
        mm_kernel<F, f.r, f.tr, f.c, f.tc, f.s><<<grid, unsigned(f.tr * f.tc), 0, s>>>(static_cast<const char*>(w), act, y,
                                                                                 n_in, n_out, ncols);
    }
}

template <typename F, int C>
void launch_narrow(const void* w, const char* act, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    constexpr int kR = 4, kW = 4;   // rows a warp, warps a block
    mv_kernel<F, kR, C><<<unsigned((n_out + kR * kW - 1) / (kR * kW)), kW * 32, 0, s>>>(static_cast<const char*>(w), act, y,
                                                                                   n_in, n_out, ncols);
}

void prepare(const void* xq, void* xt, int n_in, int ncols, int cols, cudaStream_t s) {
    const int nb = n_in / 32;
    prepare_kernel<<<unsigned((cols * nb + 31) / 32), 256, 0, s>>>(static_cast<const Q81*>(xq), static_cast<char*>(xt), nb,
                                                                 ncols, cols);
}

template <typename F>
void launch_tile(const void* w, const char* act, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    constexpr int R = 2, TR = 32, C = 8, TC = 2;
    const dim3 grid(unsigned((ncols + C * TC - 1) / (C * TC)), unsigned((n_out + R * TR - 1) / (R * TR)));
    tile_kernel<F, R, TR, C, TC><<<grid, TR * TC, 0, s>>>(static_cast<const char*>(w), act, y, n_in, n_out, ncols);
}

template <typename F>
void run_as(const void* w, const char* act, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    // Measured on a Tesla P40 (glm_rows_bench): up to 8 columns the narrow form, to 32 the packed tile, then the wide
    // tile; a matrix of few rows has no work for the tiles below 33 columns
    const bool few = n_out < 1024;
    if (g_ksplit > 0 || ncols > 32) {
        const int form = g_ksplit > 0 ? min(g_ksplit, kFormCount) - 1 : few ? 1 : 0;
        return launch<F>(form, w, act, y, n_in, n_out, ncols, s);
    }
    if (ncols > 8 && !few) return launch_tile<F>(w, act, y, n_in, n_out, ncols, s);
    for (int c = 0; c < ncols; c += 8) {
        const int n = min(8, ncols - c);
        const auto go = n == 1 ? launch_narrow<F, 1> : n == 2 ? launch_narrow<F, 2> : n <= 4 ? launch_narrow<F, 4> : launch_narrow<F, 8>;
        go(w, act + std::size_t(c) * (n_in / 256) * kColBytes, y + std::size_t(c) * n_out, n_in, n_out, n, s);
    }
}

// ===========================================================================
// GLM_Q4K_CONST: Lossless Q4_K_CONST Planar kernels + fused projections
//   Layout at dev_ptr:
//     [0 .. n_blocks * 128 - 1]:              qs_plane  (128 B/block, 128B aligned)
//     [n_blocks * 128 .. n_blocks * 136 - 1]: hdr_plane (float2 {d_eff, -m_eff}, 8 B/block)
//   Saves 5.56% weight bytes and VRAM on Q4_K tensors with uniform sub-block scales/mins,
//   eliminates runtime scales[12] bit-unpacking, and factors d_eff/-m_eff out of sub-blocks.
// ===========================================================================

__device__ __forceinline__ uint4 ldcg_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    uint4 v;
    asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ float2 ldcg_f2(const float2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    float2 v;
    asm("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
    return v;
#else
    return *p;
#endif
}

struct Q4KConstSingle {
    static constexpr bool kIsQuad = false;
    const char* qs;
    const float2* hdr;
    float* y;
    int n_out;
    __device__ __forceinline__ void resolve(int row0, const char*& o_qs, const float2*& o_hdr, float*& o_y,
                                            int& o_nout, int& o_lrow0) const {
        o_qs = qs;
        o_hdr = hdr;
        o_y = y;
        o_nout = n_out;
        o_lrow0 = row0;
    }
};

struct Q4KConstQuad {
    static constexpr bool kIsQuad = true;
    const char* qs[4];
    const float2* hdr[4];
    float* y[4];
    int n_out[4];
    int off[4];
    int total;
    __device__ __forceinline__ void resolve(int row0, const char*& o_qs, const float2*& o_hdr, float*& o_y,
                                            int& o_nout, int& o_lrow0) const {
        const int idx = row0 < off[1] ? 0 : row0 < off[2] ? 1 : row0 < off[3] ? 2 : 3;
        o_qs = qs[idx];
        o_hdr = hdr[idx];
        o_y = y[idx];
        o_nout = n_out[idx];
        o_lrow0 = row0 - off[idx];
    }
};

inline Q4KConstSingle make_q4k_single(const void* w, float* y, int n_in, int n_out) {
    const char* base = static_cast<const char*>(w);
    const std::size_t n_blocks = std::size_t(n_out) * std::size_t(n_in / 256);
    return {base, reinterpret_cast<const float2*>(base + n_blocks * 128u), y, n_out};
}

inline Q4KConstQuad make_q4k_quad(const void* w0, const void* w1, const void* w2, const void* w3,
                                  float* y0, float* y1, float* y2, float* y3,
                                  int n_in, int n0, int n1, int n2, int n3) {
    Q4KConstQuad q{};
    const void* ws[4] = {w0, w1, w2, w3};
    float* ys[4] = {y0, y1, y2, y3};
    const int ns[4] = {n0, n1, n2, n3};
    const std::size_t bpr = std::size_t(n_in / 256);
    int off = 0;
    for (int i = 0; i < 4; ++i) {
        const char* base = static_cast<const char*>(ws[i]);
        q.qs[i] = base;
        q.hdr[i] = reinterpret_cast<const float2*>(base + std::size_t(ns[i]) * bpr * 128u);
        q.y[i] = ys[i];
        q.n_out[i] = ns[i];
        q.off[i] = off;
        off += ns[i];
    }
    q.total = off;
    return q;
}

/// W=1 Q4_K_CONST Planar narrow kernel.
template <typename Mat, int R>
__global__ __launch_bounds__(128, 4) void mv_q4k_const_c1_kernel(
    Mat mat, const char* __restrict__ act, int n_in, int total_out, int col_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    const int l = int(threadIdx.x) & 31, bpr = n_in / 256;
    const int grow0 = (int(blockIdx.x) * int(blockDim.x >> 5) + int(threadIdx.x >> 5)) * R;
    if (grow0 >= total_out) return;
    const char* qs_plane;
    const float2* hdr_plane;
    float* y;
    int n_out, row0;
    mat.resolve(grow0, qs_plane, hdr_plane, y, n_out, row0);

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const std::size_t qs_stride = std::size_t(bpr) * 128u;
    const int max_r = n_out - 1 - row0;
    const char* const pqs0 = qs_plane + std::size_t(row0) * qs_stride;
    const float2* const phdr0 = hdr_plane + std::size_t(row0) * std::size_t(bpr);

    for (int at = l; at < 4 * bpr; at += 32) {
        const int kb = at >> 2, p = at & 3;
        const std::size_t qo = std::size_t(kb) * 128u + 32u * p;
        const char* const x = act + std::size_t(kb) * kColBytes;
        const int4 a0 = __ldg(reinterpret_cast<const int4*>(x + 64 * p));
        const int4 a1 = __ldg(reinterpret_cast<const int4*>(x + 64 * p + 16));
        const int4 a2 = __ldg(reinterpret_cast<const int4*>(x + 64 * p + 32));
        const int4 a3 = __ldg(reinterpret_cast<const int4*>(x + 64 * p + 48));
        const float4 sf = __ldg(reinterpret_cast<const float4*>(x + 256 + 16 * p));
        const float sup = fmaf(sf.x, sf.y, sf.z * sf.w);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = r < max_r ? r : max_r;
            const float2 hd = phdr0[std::size_t(rr) * std::size_t(bpr) + kb];
            const uint4 v0 = *reinterpret_cast<const uint4*>(pqs0 + std::size_t(rr) * qs_stride + qo);
            const uint4 v1 = *reinterpret_cast<const uint4*>(pqs0 + std::size_t(rr) * qs_stride + qo + 16u);
            int d0 = 0;
            d0 = __dp4a(int(v0.x & 0x0f0f0f0fu), a0.x, d0);
            d0 = __dp4a(int(v0.y & 0x0f0f0f0fu), a0.y, d0);
            d0 = __dp4a(int(v0.z & 0x0f0f0f0fu), a0.z, d0);
            d0 = __dp4a(int(v0.w & 0x0f0f0f0fu), a0.w, d0);
            d0 = __dp4a(int(v1.x & 0x0f0f0f0fu), a1.x, d0);
            d0 = __dp4a(int(v1.y & 0x0f0f0f0fu), a1.y, d0);
            d0 = __dp4a(int(v1.z & 0x0f0f0f0fu), a1.z, d0);
            d0 = __dp4a(int(v1.w & 0x0f0f0f0fu), a1.w, d0);
            int d1 = 0;
            d1 = __dp4a(int((v0.x >> 4) & 0x0f0f0f0fu), a2.x, d1);
            d1 = __dp4a(int((v0.y >> 4) & 0x0f0f0f0fu), a2.y, d1);
            d1 = __dp4a(int((v0.z >> 4) & 0x0f0f0f0fu), a2.z, d1);
            d1 = __dp4a(int((v0.w >> 4) & 0x0f0f0f0fu), a2.w, d1);
            d1 = __dp4a(int((v1.x >> 4) & 0x0f0f0f0fu), a3.x, d1);
            d1 = __dp4a(int((v1.y >> 4) & 0x0f0f0f0fu), a3.y, d1);
            d1 = __dp4a(int((v1.z >> 4) & 0x0f0f0f0fu), a3.z, d1);
            d1 = __dp4a(int((v1.w >> 4) & 0x0f0f0f0fu), a3.w, d1);
            const float sub = fmaf(sf.x, __int2float_rn(d0), sf.z * __int2float_rn(d1));
            acc[r] = fmaf(hd.x, sub, fmaf(hd.y, sup, acc[r]));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (l == r && row0 + r < n_out) y[std::size_t(col_off) * std::size_t(n_out) + row0 + r] = acc[r];
#endif
}

/// W=2..8 Q4_K_CONST Planar narrow kernel: preloads a[C][2] once per half, unpacks q[8] once per row.
template <typename Mat, int R, int C>
__global__ void mv_q4k_const_kernel(
    Mat mat, const char* __restrict__ act, int n_in, int total_out, int ncols, int col_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    const int l = int(threadIdx.x) & 31, bpr = n_in / 256;
    const int grow0 = (int(blockIdx.x) * int(blockDim.x >> 5) + int(threadIdx.x >> 5)) * R;
    if (grow0 >= total_out) return;
    const char* qs_plane;
    const float2* hdr_plane;
    float* y;
    int n_out, row0;
    mat.resolve(grow0, qs_plane, hdr_plane, y, n_out, row0);

    float acc[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
    const std::size_t qs_stride = std::size_t(bpr) * 128u;
    const std::size_t act_stride = std::size_t(bpr) * kColBytes;
    const char* pqs[R];
    const float2* phdr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = min(row0 + r, n_out - 1);
        pqs[r] = qs_plane + std::size_t(rr) * qs_stride;
        phdr[r] = hdr_plane + std::size_t(rr) * std::size_t(bpr);
    }
    for (int at = l; at < 4 * bpr; at += 32) {
        const int kb = at >> 2, p = at & 3;
        const std::size_t qo = std::size_t(kb) * 128u + 32u * p;
        const std::size_t ao = std::size_t(kb) * kColBytes;
        uint4 v[R][2];
        float2 hd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            hd[r] = phdr[r][kb];
            v[r][0] = *reinterpret_cast<const uint4*>(pqs[r] + qo);
            v[r][1] = *reinterpret_cast<const uint4*>(pqs[r] + qo + 16u);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int4 a[C][2];
            float2 s[C];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const char* const x = act + std::size_t(col_off + c) * act_stride + ao;
                a[c][0] = *reinterpret_cast<const int4*>(x + 64 * p + 32 * j);
                a[c][1] = *reinterpret_cast<const int4*>(x + 64 * p + 32 * j + 16);
                s[c] = *reinterpret_cast<const float2*>(x + 256 + 16 * p + 8 * j);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float fs = hd[r].x, fm = hd[r].y;
                int q[8];
                q[0] = int((v[r][0].x >> (4 * j)) & 0x0f0f0f0fu);
                q[1] = int((v[r][0].y >> (4 * j)) & 0x0f0f0f0fu);
                q[2] = int((v[r][0].z >> (4 * j)) & 0x0f0f0f0fu);
                q[3] = int((v[r][0].w >> (4 * j)) & 0x0f0f0f0fu);
                q[4] = int((v[r][1].x >> (4 * j)) & 0x0f0f0f0fu);
                q[5] = int((v[r][1].y >> (4 * j)) & 0x0f0f0f0fu);
                q[6] = int((v[r][1].z >> (4 * j)) & 0x0f0f0f0fu);
                q[7] = int((v[r][1].w >> (4 * j)) & 0x0f0f0f0fu);
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    int d = 0;
                    d = __dp4a(q[0], a[c][0].x, d);
                    d = __dp4a(q[1], a[c][0].y, d);
                    d = __dp4a(q[2], a[c][0].z, d);
                    d = __dp4a(q[3], a[c][0].w, d);
                    d = __dp4a(q[4], a[c][1].x, d);
                    d = __dp4a(q[5], a[c][1].y, d);
                    d = __dp4a(q[6], a[c][1].z, d);
                    d = __dp4a(q[7], a[c][1].w, d);
                    acc[c][r] = fmaf(s[c].x, fmaf(fm, s[c].y, fs * __int2float_rn(d)), acc[c][r]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[c][r] += __shfl_xor_sync(0xffffffffu, acc[c][r], off);
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (l == ((c * R + r) & 31) && col_off + c < ncols && row0 + r < n_out)
                y[std::size_t(col_off + c) * n_out + row0 + r] = acc[c][r];
#endif
}

/// W=9..32 Q4_K_CONST Planar tile kernel (64x16, 64 threads, 128B full-block weight bursts, 2 __syncthreads()).
template <typename Mat, int R, int TR, int C, int TC>
__global__ void tile_q4k_const_kernel(
    Mat mat, const char* __restrict__ act, int n_in, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    constexpr int kT = TR * TC, kRows = R * TR, kCols = C * TC;
    __shared__ int4 s_w[8 * kRows];
    __shared__ float2 s_wf[kRows];
    __shared__ int4 s_a[16 * kCols];
    __shared__ float s_da[8 * kCols];
    __shared__ float s_sup[kCols];

    const int t = int(threadIdx.x), tr = t / TC, tc = t % TC, bpr = n_in / 256;
    const int grow0 = int(blockIdx.y) * kRows, col0 = int(blockIdx.x) * kCols;
    const char* qs_plane;
    const float2* hdr_plane;
    float* y;
    int n_out, row0;
    mat.resolve(grow0, qs_plane, hdr_plane, y, n_out, row0);

    const auto qs_row = [&](int r) {
        return qs_plane + std::size_t(min(row0 + r, n_out - 1)) * (std::size_t(bpr) * 128u);
    };
    const auto act_col = [&](int k) {
        return act + std::size_t(min(col0 + k, ncols - 1)) * (std::size_t(bpr) * kColBytes);
    };

    constexpr int nw = (8 * kRows + kT - 1) / kT;
    const char* pw[nw];
    const char* pa[4];
#pragma unroll
    for (int i = 0; i < nw; ++i) pw[i] = qs_row((t + i * kT) / 8 % kRows) + 16 * ((t + i * kT) & 7);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int u = t + i * kT;
        pa[i] = act_col(u >> 4) + 16 * (u & 15);
    }
    const float2* const ph = hdr_plane + std::size_t(min(row0 + t, n_out - 1)) * std::size_t(bpr);
    const char* const paf = act_col(t & 15) + 256;

    uint4 gw[nw];
    float2 gh;
    int4 ga[4];
    float4 gf[4];

    const auto fetch = [&](int kb) {
#pragma unroll
        for (int i = 0; i < nw; ++i) gw[i] = ldcg_u4(reinterpret_cast<const uint4*>(pw[i] + std::size_t(kb) * 128u));
        gh = ldcg_f2(ph + kb);
#pragma unroll
        for (int i = 0; i < 4; ++i) ga[i] = *reinterpret_cast<const int4*>(pa[i] + std::size_t(kb) * kColBytes);
        if (t < kCols) {
            const char* const src = paf + std::size_t(kb) * kColBytes;
#pragma unroll
            for (int q = 0; q < 4; ++q) gf[q] = *reinterpret_cast<const float4*>(src + 16 * q);
        }
    };

    float acc[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;

    fetch(0);
    for (int kb = 0; kb < bpr; ++kb) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < nw; ++i) {
            const int u = t + i * kT;
            s_w[(u & 7) * kRows + (u >> 3)] = make_int4(gw[i].x, gw[i].y, gw[i].z, gw[i].w);
        }
        s_wf[t] = gh;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u = t + i * kT, k = u >> 4, q = u & 15;
            const int at = ((k & 7) << 1) | (k >> 3);
            s_a[q * kCols + at] = ga[i];
        }
        if (t < kCols) {
            const int at = ((t & 7) << 1) | (t >> 3);
            float sup = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s_da[(2 * q) * kCols + at] = gf[q].x;
                s_da[(2 * q + 1) * kCols + at] = gf[q].z;
                sup = fmaf(gf[q].x, gf[q].y, fmaf(gf[q].z, gf[q].w, sup));
            }
            s_sup[at] = sup;
        }
        __syncthreads();
        if (kb + 1 < bpr) fetch(kb + 1);

        float sub[C][R];
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) sub[c][r] = 0.0f;

        for (int p = 0; p < 4; ++p) {
            uint4 v[R][2];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int4 a0 = s_w[((2 * p) * R + r) * TR + tr];
                const int4 a1 = s_w[((2 * p + 1) * R + r) * TR + tr];
                v[r][0] = make_uint4(a0.x, a0.y, a0.z, a0.w);
                v[r][1] = make_uint4(a1.x, a1.y, a1.z, a1.w);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int q[R][8];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    q[r][0] = int((v[r][0].x >> (4 * j)) & 0x0f0f0f0fu);
                    q[r][1] = int((v[r][0].y >> (4 * j)) & 0x0f0f0f0fu);
                    q[r][2] = int((v[r][0].z >> (4 * j)) & 0x0f0f0f0fu);
                    q[r][3] = int((v[r][0].w >> (4 * j)) & 0x0f0f0f0fu);
                    q[r][4] = int((v[r][1].x >> (4 * j)) & 0x0f0f0f0fu);
                    q[r][5] = int((v[r][1].y >> (4 * j)) & 0x0f0f0f0fu);
                    q[r][6] = int((v[r][1].z >> (4 * j)) & 0x0f0f0f0fu);
                    q[r][7] = int((v[r][1].w >> (4 * j)) & 0x0f0f0f0fu);
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const int4 a0 = s_a[((4 * p + 2 * j) * C + c) * TC + tc];
                    const int4 a1 = s_a[((4 * p + 2 * j + 1) * C + c) * TC + tc];
                    const float da = s_da[((2 * p + j) * C + c) * TC + tc];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int d = 0;
                        d = __dp4a(q[r][0], a0.x, d);
                        d = __dp4a(q[r][1], a0.y, d);
                        d = __dp4a(q[r][2], a0.z, d);
                        d = __dp4a(q[r][3], a0.w, d);
                        d = __dp4a(q[r][4], a1.x, d);
                        d = __dp4a(q[r][5], a1.y, d);
                        d = __dp4a(q[r][6], a1.z, d);
                        d = __dp4a(q[r][7], a1.w, d);
                        sub[c][r] = fmaf(da, __int2float_rn(d), sub[c][r]);
                    }
                }
            }
        }
        float2 wf[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wf[r] = s_wf[r * TR + tr];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float sup = s_sup[c * TC + tc];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[c][r] = fmaf(wf[r].x, sub[c][r], fmaf(wf[r].y, sup, acc[c][r]));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r * TR + tr, col = col0 + tc * C + c;
            if (row < n_out && col < ncols) y[std::size_t(col) * n_out + row] = acc[c][r];
        }
#endif
}

/// M > 32 Q4_K_CONST Planar wide GEMM: 64x32 (64t) or 32x32 (64t, few rows).
template <typename Mat, int R, int TR, int C, int TC, int S, int MinBlocks>
__global__ __launch_bounds__(TR * TC, MinBlocks) void mm_q4k_const_kernel(
    Mat mat, const char* __restrict__ act, int n_in, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    constexpr int kT = TR * TC, kRows = R * TR, kCols = C * TC;
    __shared__ int4 s_w[S * 2 * kRows];
    __shared__ int4 s_a[S * 2 * kCols];
    __shared__ float s_da[S * kCols];
    __shared__ float s_sup[kCols];
    __shared__ float2 s_wf[kRows];

    const int t = int(threadIdx.x), tr = t / TC, tc = t % TC, bpr = n_in / 256;
    const int grow0 = int(blockIdx.y) * kRows, col0 = int(blockIdx.x) * kCols;
    const char* qs_plane;
    const float2* hdr_plane;
    float* y;
    int n_out, row0;
    mat.resolve(grow0, qs_plane, hdr_plane, y, n_out, row0);

    constexpr int nw = (S * kRows + kT - 1) / kT;
    constexpr int nh = (kRows + kT - 1) / kT;
    constexpr int na = (2 * S * kCols + kT - 1) / kT;
    const char *pw[nw], *pa[na];
    const float2* ph[nh];
    const auto qs_row = [&](int r) {
        return qs_plane + std::size_t(min(row0 + r, n_out - 1)) * (std::size_t(bpr) * 128u);
    };
    const auto act_col = [&](int c) {
        return act + std::size_t(min(col0 + (c % TC) * C + c / TC, ncols - 1)) * (std::size_t(bpr) * kColBytes);
    };
#pragma unroll
    for (int i = 0; i < nw; ++i) {
        const int u = t + i * kT;
        pw[i] = qs_row(u % kRows) + 16 * ((u / kRows) % S);
    }
#pragma unroll
    for (int i = 0; i < nh; ++i)
        ph[i] = hdr_plane + std::size_t(min(row0 + (t + i * kT) % kRows, n_out - 1)) * std::size_t(bpr);
#pragma unroll
    for (int i = 0; i < na; ++i) {
        const int u = t + i * kT;
        pa[i] = act_col(u % kCols) + 16 * ((u / kCols) % (2 * S));
    }
    const char* const paf = act_col(t % kCols) + 256;

    uint4 gw[nw];
    float2 gwf[nh];
    int4 ga[na];
    float4 gf;

    const auto fetch = [&](int st) {
        const int kb = st / (8 / S), part = st % (8 / S);
        if (part == 0) {
#pragma unroll
            for (int i = 0; i < nh; ++i) gwf[i] = ph[i][kb];
        }
#pragma unroll
        for (int i = 0; i < nw; ++i)
            gw[i] = *reinterpret_cast<const uint4*>(pw[i] + std::size_t(kb) * 128u + part * (16 * S));
#pragma unroll
        for (int i = 0; i < na; ++i)
            ga[i] = *reinterpret_cast<const int4*>(pa[i] + std::size_t(kb) * kColBytes + part * (32 * S));
        if (t < kCols)
            gf = *reinterpret_cast<const float4*>(paf + std::size_t(kb) * kColBytes + part * (8 * S));
    };

    float acc[C][R], sub[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;

    const int steps = bpr * (8 / S);
    fetch(0);
    for (int st = 0; st < steps; ++st) {
        const int part = st % (8 / S);
        __syncthreads();
        if (part == 0) {
#pragma unroll
            for (int i = 0; i < nh; ++i) {
                const int row = t + i * kT;
                if (row < kRows) s_wf[row] = gwf[i];
            }
        }
#pragma unroll
        for (int i = 0; i < nw; ++i) {
            const int u = t + i * kT;
            if (u >= S * kRows) break;
            const int row = u % kRows, q = (u / kRows) % S, h = q & 1, p = q >> 1;
            const uint4 v = gw[i];
            s_w[(4 * p + h) * kRows + row] =
                make_int4(v.x & 0x0f0f0f0fu, v.y & 0x0f0f0f0fu, v.z & 0x0f0f0f0fu, v.w & 0x0f0f0f0fu);
            s_w[(4 * p + 2 + h) * kRows + row] = make_int4(
                (v.x >> 4) & 0x0f0f0f0fu, (v.y >> 4) & 0x0f0f0f0fu, (v.z >> 4) & 0x0f0f0f0fu, (v.w >> 4) & 0x0f0f0f0fu);
        }
#pragma unroll
        for (int i = 0; i < na; ++i) {
            const int u = t + i * kT;
            if (u < 2 * S * kCols) s_a[u] = ga[i];
        }
        if (t < kCols) {
            s_da[0 * kCols + t] = gf.x;
            s_da[1 * kCols + t] = gf.z;
            const float ps = fmaf(gf.x, gf.y, gf.z * gf.w);
            s_sup[t] = (part == 0) ? ps : (s_sup[t] + ps);
        }
        __syncthreads();
        if (st + 1 < steps) fetch(st + 1);

        if (part == 0) {
#pragma unroll
            for (int c = 0; c < C; ++c)
#pragma unroll
                for (int r = 0; r < R; ++r) sub[c][r] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < S; ++j) {
            int4 wq[R][2];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wq[r][0] = s_w[(2 * j * R + r) * TR + tr];
                wq[r][1] = s_w[((2 * j + 1) * R + r) * TR + tr];
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int4 a0 = s_a[(2 * j * C + c) * TC + tc];
                const int4 a1 = s_a[((2 * j + 1) * C + c) * TC + tc];
                const float da = s_da[(j * C + c) * TC + tc];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int d = 0;
                    d = __dp4a(wq[r][0].x, a0.x, d);
                    d = __dp4a(wq[r][0].y, a0.y, d);
                    d = __dp4a(wq[r][0].z, a0.z, d);
                    d = __dp4a(wq[r][0].w, a0.w, d);
                    d = __dp4a(wq[r][1].x, a1.x, d);
                    d = __dp4a(wq[r][1].y, a1.y, d);
                    d = __dp4a(wq[r][1].z, a1.z, d);
                    d = __dp4a(wq[r][1].w, a1.w, d);
                    sub[c][r] = fmaf(da, __int2float_rn(d), sub[c][r]);
                }
            }
        }
        if (part == (8 / S) - 1) {
            float2 f[R];
#pragma unroll
            for (int r = 0; r < R; ++r) f[r] = s_wf[r * TR + tr];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const float sup = s_sup[c * TC + tc];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[c][r] = fmaf(f[r].x, sub[c][r], fmaf(f[r].y, sup, acc[c][r]));
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r * TR + tr, col = col0 + tc * C + c;
            if (row < n_out && col < ncols) y[std::size_t(col) * n_out + row] = acc[c][r];
        }
#endif
}

/// Prefill Fused UP + GATE -> SiLU -> dp4a::act (64t, 32+32 rows x 32 cols = 64x32 tile).
/// Eliminates R::UP and R::GT FP32 DRAM round-trip and separate swiglu/prepare launches.
__global__ __launch_bounds__(64, 6) void mm_q4k_const_up_gate_swiglu_kernel(
    const char* __restrict__ qs_up, const float2* __restrict__ hdr_up,
    const char* __restrict__ qs_gt, const float2* __restrict__ hdr_gt,
    const char* __restrict__ act_in, char* __restrict__ act_out,
    int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 750
    constexpr int R = 2, TR = 16, C = 8, TC = 4, S = 2;
    constexpr int kT = 64, kRows = 32, kCols = 32;
    union Smem {
        struct {
            int4 s_w[S * 2 * (2 * kRows)];
            int4 s_a[S * 2 * kCols];
        } mat;
        float s_out[kCols * 32];
    };
    __shared__ Smem sm;
    __shared__ float s_da[S * kCols];
    __shared__ float s_sup[kCols];
    __shared__ float2 s_wf[2 * kRows];

    const int t = int(threadIdx.x), tr = t / TC, tc = t % TC, bpr = n_in / 256;
    const int row0 = int(blockIdx.y) * kRows, col0 = int(blockIdx.x) * kCols;
    if (col0 >= ncols) {
        const int wid = t >> 5, lane = t & 31, nb_out = n_out / 32, b = int(blockIdx.y);
        for (int cl = wid; cl < kCols; cl += 2) {
            char* const o = act_out + (std::size_t(col0 + cl) * (nb_out >> 3) + (b >> 3)) * kColBytes;
            reinterpret_cast<int8_t*>(o)[(b & 7) * 32 + lane] = 0;
            if (lane == 0) reinterpret_cast<float2*>(o + 256)[b & 7] = make_float2(0.0f, 0.0f);
        }
        return;
    }

    const char* pw[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = t + i * kT;
        const int ra = u % (2 * kRows), q = (u / (2 * kRows)) % S;
        pw[i] = (ra >= kRows ? qs_gt : qs_up) +
                std::size_t(min(row0 + (ra & 31), n_out - 1)) * (std::size_t(bpr) * 128u) + 16 * q;
    }
    const float2* const ph =
        (t >= kRows ? hdr_gt : hdr_up) + std::size_t(min(row0 + (t & 31), n_out - 1)) * std::size_t(bpr);

    const auto act_col = [&](int c) {
        return act_in + std::size_t(min(col0 + (c % TC) * C + c / TC, ncols - 1)) * (std::size_t(bpr) * kColBytes);
    };
    const char* pa[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = t + i * kT;
        pa[i] = act_col(u % kCols) + 16 * ((u / kCols) % (2 * S));
    }
    const char* const paf = act_col(t & 31) + 256;

    uint4 gw[2];
    int4 ga[2];
    float4 gf;
    float2 gwf;

    const auto fetch = [&](int st) {
        const int kb = st >> 2, part = st & 3;
        if (part == 0) gwf = ph[kb];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            gw[i] = *reinterpret_cast<const uint4*>(pw[i] + std::size_t(kb) * 128u + part * 32);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            ga[i] = *reinterpret_cast<const int4*>(pa[i] + std::size_t(kb) * kColBytes + part * 64);
        if (t < kCols)
            gf = *reinterpret_cast<const float4*>(paf + std::size_t(kb) * kColBytes + part * 16);
    };

    float acc_u[C][R], acc_g[C][R], sub_u[C][R], sub_g[C][R];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc_u[c][r] = 0.0f;
            acc_g[c][r] = 0.0f;
        }

    const int steps = bpr * 4;
    fetch(0);
    for (int st = 0; st < steps; ++st) {
        const int part = st & 3;
        __syncthreads();
        if (part == 0) s_wf[t] = gwf;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = t + i * kT;
            const int ra = u % (2 * kRows), q = (u / (2 * kRows)) % S;
            const uint4 v = gw[i];
            sm.mat.s_w[q * (2 * kRows) + ra] =
                make_int4(v.x & 0x0f0f0f0fu, v.y & 0x0f0f0f0fu, v.z & 0x0f0f0f0fu, v.w & 0x0f0f0f0fu);
            sm.mat.s_w[(2 + q) * (2 * kRows) + ra] = make_int4(
                (v.x >> 4) & 0x0f0f0f0fu, (v.y >> 4) & 0x0f0f0f0fu, (v.z >> 4) & 0x0f0f0f0fu, (v.w >> 4) & 0x0f0f0f0fu);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = t + i * kT;
            sm.mat.s_a[u] = ga[i];
        }
        if (t < kCols) {
            s_da[0 * kCols + t] = gf.x;
            s_da[1 * kCols + t] = gf.z;
            const float ps = fmaf(gf.x, gf.y, gf.z * gf.w);
            s_sup[t] = (part == 0) ? ps : (s_sup[t] + ps);
        }
        __syncthreads();
        if (st + 1 < steps) fetch(st + 1);

        if (part == 0) {
#pragma unroll
            for (int c = 0; c < C; ++c)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    sub_u[c][r] = 0.0f;
                    sub_g[c][r] = 0.0f;
                }
        }
#pragma unroll
        for (int j = 0; j < S; ++j) {
            int4 wu[R][2], wg[R][2];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wu[r][0] = sm.mat.s_w[(2 * j) * (2 * kRows) + r * TR + tr];
                wu[r][1] = sm.mat.s_w[(2 * j + 1) * (2 * kRows) + r * TR + tr];
                wg[r][0] = sm.mat.s_w[(2 * j) * (2 * kRows) + kRows + r * TR + tr];
                wg[r][1] = sm.mat.s_w[(2 * j + 1) * (2 * kRows) + kRows + r * TR + tr];
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int4 a0 = sm.mat.s_a[(2 * j * C + c) * TC + tc];
                const int4 a1 = sm.mat.s_a[((2 * j + 1) * C + c) * TC + tc];
                const float da = s_da[(j * C + c) * TC + tc];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int du = 0;
                    du = __dp4a(wu[r][0].x, a0.x, du);
                    du = __dp4a(wu[r][0].y, a0.y, du);
                    du = __dp4a(wu[r][0].z, a0.z, du);
                    du = __dp4a(wu[r][0].w, a0.w, du);
                    du = __dp4a(wu[r][1].x, a1.x, du);
                    du = __dp4a(wu[r][1].y, a1.y, du);
                    du = __dp4a(wu[r][1].z, a1.z, du);
                    du = __dp4a(wu[r][1].w, a1.w, du);
                    sub_u[c][r] = fmaf(da, __int2float_rn(du), sub_u[c][r]);

                    int dg = 0;
                    dg = __dp4a(wg[r][0].x, a0.x, dg);
                    dg = __dp4a(wg[r][0].y, a0.y, dg);
                    dg = __dp4a(wg[r][0].z, a0.z, dg);
                    dg = __dp4a(wg[r][0].w, a0.w, dg);
                    dg = __dp4a(wg[r][1].x, a1.x, dg);
                    dg = __dp4a(wg[r][1].y, a1.y, dg);
                    dg = __dp4a(wg[r][1].z, a1.z, dg);
                    dg = __dp4a(wg[r][1].w, a1.w, dg);
                    sub_g[c][r] = fmaf(da, __int2float_rn(dg), sub_g[c][r]);
                }
            }
        }
        if (part == 3) {
            float2 fu[R], fg[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                fu[r] = s_wf[r * TR + tr];
                fg[r] = s_wf[kRows + r * TR + tr];
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const float sup = s_sup[c * TC + tc];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc_u[c][r] = fmaf(fu[r].x, sub_u[c][r], fmaf(fu[r].y, sup, acc_u[c][r]));
                    acc_g[c][r] = fmaf(fg[r].x, sub_g[c][r], fmaf(fg[r].y, sup, acc_g[c][r]));
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const int col_l = tc * C + c;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float g = acc_g[c][r];
            const float sg = __fdiv_rn(g, 1.0f + expf(-g));
            sm.s_out[col_l * 32 + r * TR + tr] = sg * acc_u[c][r];
        }
    }
    __syncthreads();
    const int wid = t >> 5, lane = t & 31;
    const int nb_out = n_out / 32, b = int(blockIdx.y);
    const int cols_pad = (ncols + 63) / 64 * 64;
    for (int cl = wid; cl < kCols; cl += 2) {
        const int col = col0 + cl;
        if (col >= cols_pad) continue;
        char* const o = act_out + (std::size_t(col) * (nb_out >> 3) + (b >> 3)) * kColBytes;
        if (col >= ncols) {
            reinterpret_cast<int8_t*>(o)[(b & 7) * 32 + lane] = 0;
            if (lane == 0) reinterpret_cast<float2*>(o + 256)[b & 7] = make_float2(0.0f, 0.0f);
            continue;
        }
        const float v = sm.s_out[cl * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d_raw = fminf(__fdiv_rn(amax, 127.0f), 65504.0f);
        const int8_t q = amax == 0.0f ? int8_t(0) : int8_t(fmaxf(-127.0f, fminf(127.0f, roundf(__fdiv_rn(v, d_raw)))));
        reinterpret_cast<int8_t*>(o)[(b & 7) * 32 + lane] = q;
        int sum = int(q);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        if (lane == 0) {
            const float d_f16 = __half2float(__float2half_rn(d_raw));
            reinterpret_cast<float2*>(o + 256)[b & 7] = make_float2(d_f16, float(sum));
        }
    }
#endif
}

template <typename Mat, int C>
void launch_q4k_const_mv(const Mat& mat, const char* act, int n_in, int total_out, int ncols, int col_off,
                         cudaStream_t s) {
    constexpr int kW = 4;
    if constexpr (C == 1) {
        constexpr int kR = 4;
        mv_q4k_const_c1_kernel<Mat, kR><<<unsigned((total_out + kR * kW - 1) / (kR * kW)), kW * 32, 0, s>>>(
            mat, act + std::size_t(col_off) * (n_in / 256) * kColBytes, n_in, total_out, col_off);
    } else {
        int r = total_out < 1024 ? 2 : 4;
        if constexpr (Mat::kIsQuad && C == 8) r = 2;
        if (r == 2) {
            constexpr int kR = 2;
            mv_q4k_const_kernel<Mat, kR, C><<<unsigned((total_out + kR * kW - 1) / (kR * kW)), kW * 32, 0, s>>>(
                mat, act, n_in, total_out, ncols, col_off);
        } else {
            constexpr int kR = 4;
            mv_q4k_const_kernel<Mat, kR, C><<<unsigned((total_out + kR * kW - 1) / (kR * kW)), kW * 32, 0, s>>>(
                mat, act, n_in, total_out, ncols, col_off);
        }
    }
}

template <typename Mat>
void run_q4k_const_mat(const Mat& mat, const char* act, int n_in, int total_out, int ncols, cudaStream_t s) {
    const bool few = total_out < 1024;
    if (g_ksplit > 0 || ncols > 32) {
        if (few) {
            constexpr int R = 2, TR = 16, C = 8, TC = 4, S = 2;
            const dim3 grid(unsigned((ncols + C * TC - 1) / (C * TC)), unsigned((total_out + R * TR - 1) / (R * TR)));
            mm_q4k_const_kernel<Mat, R, TR, C, TC, S, 4><<<grid, unsigned(TR * TC), 0, s>>>(mat, act, n_in, ncols);
        } else {
            constexpr int R = 4, TR = 16, C = 8, TC = 4, S = 2;
            const dim3 grid(unsigned((ncols + C * TC - 1) / (C * TC)), unsigned((total_out + R * TR - 1) / (R * TR)));
            mm_q4k_const_kernel<Mat, R, TR, C, TC, S, 6><<<grid, unsigned(TR * TC), 0, s>>>(mat, act, n_in, ncols);
        }
        return;
    }
    if (ncols > 8 && !few) {
        constexpr int R = 2, TR = 32, C = 8, TC = 2;
        const dim3 grid(unsigned((ncols + C * TC - 1) / (C * TC)), unsigned((total_out + R * TR - 1) / (R * TR)));
        tile_q4k_const_kernel<Mat, R, TR, C, TC><<<grid, unsigned(TR * TC), 0, s>>>(mat, act, n_in, ncols);
        return;
    }
    for (int c = 0; c < ncols; c += 8) {
        const int n = min(8, ncols - c);
        switch (n) {
            case 1: launch_q4k_const_mv<Mat, 1>(mat, act, n_in, total_out, ncols, c, s); break;
            case 2: launch_q4k_const_mv<Mat, 2>(mat, act, n_in, total_out, ncols, c, s); break;
            case 3: launch_q4k_const_mv<Mat, 3>(mat, act, n_in, total_out, ncols, c, s); break;
            case 4: launch_q4k_const_mv<Mat, 4>(mat, act, n_in, total_out, ncols, c, s); break;
            case 5: launch_q4k_const_mv<Mat, 5>(mat, act, n_in, total_out, ncols, c, s); break;
            case 6: launch_q4k_const_mv<Mat, 6>(mat, act, n_in, total_out, ncols, c, s); break;
            case 7: launch_q4k_const_mv<Mat, 7>(mat, act, n_in, total_out, ncols, c, s); break;
            default: launch_q4k_const_mv<Mat, 8>(mat, act, n_in, total_out, ncols, c, s); break;
        }
    }
}

void run_q4k_const_quad(const void* w0, const void* w1, const void* w2, const void* w3, const void* xt,
                        float* y0, float* y1, float* y2, float* y3, int n_in, int n0, int n1, int n2, int n3,
                        int ncols, cudaStream_t s) {
    const Q4KConstQuad quad = make_q4k_quad(w0, w1, w2, w3, y0, y1, y2, y3, n_in, n0, n1, n2, n3);
    run_q4k_const_mat(quad, static_cast<const char*>(xt), n_in, quad.total, ncols, s);
}

void run_q4k_const_up_gate_swiglu(const void* w_up, const void* w_gt, const void* act_in, void* act_out,
                                  int n_in, int n_out, int ncols, cudaStream_t s) {
    const Q4KConstSingle up = make_q4k_single(w_up, nullptr, n_in, n_out);
    const Q4KConstSingle gt = make_q4k_single(w_gt, nullptr, n_in, n_out);
    const int cols_pad = (ncols + 63) / 64 * 64;
    const dim3 grid(unsigned(cols_pad / 32), unsigned(n_out / 32));
    mm_q4k_const_up_gate_swiglu_kernel<<<grid, 64, 0, s>>>(
        up.qs, up.hdr, gt.qs, gt.hdr, static_cast<const char*>(act_in), static_cast<char*>(act_out),
        n_in, n_out, ncols);
}

void run(int type, const void* w, const void* xt, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const char* const act = static_cast<const char*>(xt);
    if (type == 12 && q4k_const_flag() && q4k_const_lookup(w, n_in, n_out)) {
        run_q4k_const_mat(make_q4k_single(w, y, n_in, n_out), act, n_in, n_out, ncols, s);
        return;
    }
    if (type == 12) run_as<Q4>(w, act, y, n_in, n_out, ncols, s);
    else run_as<Q5>(w, act, y, n_in, n_out, ncols, s);
}

}  // namespace dp4a
