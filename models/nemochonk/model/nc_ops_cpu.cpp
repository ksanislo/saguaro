// models/nemochonk/model/nc_ops_cpu.cpp - the Model's composite ops on the host (nc_ops.hpp): the N0 libraries'
// host entries - kernels/mm.hpp (F32 / BF16 / Q8_0) and moe.hpp's dense_mm (every other type) for the matmul,
// dsa.cpp's index_scores / index_picks, mqa.cpp's mqa_decode, mtp.hpp's per-head core and rms norm row,
// dsa.hpp's layer_norm and quantizers, and moe.hpp's moe_forward.  The parity tests' backend.
#include "nemochonk/model/nc_ops.hpp"

#include "nemochonk/kernels/dsa.hpp"
#include "nemochonk/kernels/gdp.hpp"
#include "nemochonk/kernels/mm.hpp"
#include "nemochonk/kernels/mqa.hpp"
#include "nemochonk/moe/moe.hpp"
#include "nemochonk/mtp/mtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "nemochonk/kernels/gdp_body.inc"

namespace nemochonk::model::ops {

namespace k = nemochonk::kernels;

void gdp_conv_seq(const float* seq, const float* kW, float* out, int64_t T, int64_t C, int64_t K) {
    if (K < 2 || K > 8) throw std::runtime_error("nemochonk model: the conv kernel width must be 2..8");
    for (int64_t t = 0; t < T; ++t)
        for (int64_t c = 0; c < C; ++c) {
            float st[8];
            for (int64_t i = 0; i < K - 1; ++i) st[i] = seq[(t + i) * C + c];
            out[t * C + c] = gdp_conv_elem(st, 1, kW + c * K, seq[(t + K - 1) * C + c], K);
        }
}

static bool mm_type(uint32_t t, k::MmWeight& w) {
    if (t == moe::kTypeF32) w = k::MmWeight::F32;
    else if (t == moe::kTypeBF16) w = k::MmWeight::BF16;
    else if (t == moe::kTypeQ8_0) w = k::MmWeight::Q8_0;
    else return false;
    return true;
}

bool mat_supported(uint32_t type) {
    k::MmWeight w;
    return mm_type(type, w) || moe::type_supported(type);
}

void matmul(const Mat& m, const float* x, float* y, int64_t rows) {
    if (rows <= 0) return;
    k::MmWeight w;
    if (mm_type(m.type, w)) {
        k::mm(m.w, w, x, y, (size_t) rows, (size_t) m.out, (size_t) m.in, nullptr);
        return;
    }
    if (!moe::type_supported(m.type))
        throw std::runtime_error("nemochonk model: no matmul for ggml type " + std::to_string(m.type));
    moe::dense_mm(m.type, static_cast<const uint8_t*>(m.w), (size_t) m.in, (size_t) m.out, x, y, (size_t) rows);
}

void rms_norm_rows(const float* x, const float* w, float* y, int64_t rows, int64_t n, float eps) {
    for (int64_t r = 0; r < rows; ++r) mtp::mtp_rms_norm(x + r * n, y + r * n, w, n, eps);
}

void layer_norm_rows(const float* x, const float* w, const float* b, float* y, int64_t rows, int64_t n, float eps) {
    for (int64_t r = 0; r < rows; ++r) dsa::layer_norm(x + r * n, w, b, (int) n, eps, y + r * n);
}

void add(float* y, const float* a, const float* b, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] = a[i] + b[i];
}

void scale(float* x, float s, int64_t n) {
    for (int64_t i = 0; i < n; ++i) x[i] = x[i] * s;
}

void kv_store(std::int8_t* code, long long code_stride, float* scale, long long scale_stride, const float* kk,
              const float* v, int64_t rows, int dim) {
    for (int64_t r = 0; r < rows; ++r)
        mqa::quant_kv_token(kk + r * dim, v + r * dim, dim, code + r * code_stride, scale + r * scale_stride);
}

void key_store(std::int8_t* code, float* scale, const float* ik, int64_t rows, int dim) {
    for (int64_t r = 0; r < rows; ++r) dsa::quant_key(ik + r * dim, dim, code + r * dim, scale + r);
}

void index_scores_i8(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0, int T,
                     int n, int heads, int dim, float* out) {
    dsa::index_scores_i8(iq, kcode, kscale, iw, n0, T, n, heads, dim, out);
}

void index_scores_f32(const float* iq, const float* iw, const float* ik, int n0, int T, int n, int heads, int dim,
                      float* out) {
    dsa::index_scores_f32(iq, ik, iw, n0, T, n, heads, dim, out);
}

void index_picks(const float* score, long long stride, int n0, int T, int topk, int* picks, float* margin) {
    std::vector<float> scratch((size_t) n0 + (size_t) T + 1);
    for (int t = 0; t < T; ++t) std::fill(picks + (size_t) t * topk, picks + (size_t) (t + 1) * topk, -1);
    dsa::index_picks(score, stride, n0, T, topk, scratch.data(), picks, margin);
}

void mqa_i8(const float* q, const std::int8_t* code, long long cs, const float* scale, long long ss,
            const int* picks, int n0, int T, const mqa::Config& c, int splits, float* out) {
    std::vector<int> np((size_t) T);
    for (int t = 0; t < T; ++t) np[(size_t) t] = std::min(n0 + t + 1, c.topk);
    if (T == 1) mqa::mqa_decode(q, code, cs, scale, ss, picks, c.topk, np.data(), T, c, splits, out);
    else mqa::mqa_prefill(q, code, cs, scale, ss, picks, c.topk, np.data(), T, c, 64, out);
}

void attn_f32(const float* q, const float* K, const float* V, const int* picks, int T, int heads, int head_dim,
              int topk, float* out) {
    const double sq = std::sqrt((double) head_dim);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < heads; ++h)
            mtp::mtp_attn_head(q + ((size_t) t * heads + h) * head_dim, K, V, picks + (size_t) t * topk, topk,
                               head_dim, sq, out + ((size_t) t * heads + h) * head_dim);
}

struct MoeLayer {
    moe::Layer L;
    moe::MoeResult R;
};
void MoeLayerDeleter::operator()(MoeLayer* p) const { delete p; }

MoeLayerPtr moe_make(const moe::Layer& host, size_t max_T) {
    (void) max_T;
    MoeLayerPtr p(new MoeLayer);
    p->L = host;
    return p;
}

void moe_run(MoeLayer& L, const float* x, const float* routed, size_t T, float* y) {
    if (T == 0) return;
    moe::moe_forward(L.L, x, routed, T, L.R);
    std::memcpy(y, L.R.y.data(), T * L.L.p.dim * sizeof(float));
}

size_t moe_device_bytes(const MoeLayer&) { return 0; }

}  // namespace nemochonk::model::ops
