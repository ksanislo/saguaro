// models/nemochonk/kernels/gdp_cpu.cpp - the GDP kernels' CPU backend: the same per-column body as
// gdp.cu (gdp_body.inc) run as plain host loops.  This is the backend the N0 parity tests run and the
// one a build without CUDA / HIP gets; the API's contracts live in gdp.hpp.
#include "nemochonk/kernels/gdp.hpp"

#include "gdp_body.inc"

#include <cmath>
#include <cstring>

namespace nemochonk::kernels {

void gdp_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t rows,
                   int64_t channels, int64_t d_conv, void* stream) {
    (void) stream;
    if (rows <= 0 || channels <= 0 || d_conv < 2) return;
    for (int64_t row = 0; row < rows; ++row) {
        float* st = conv_state + row * (d_conv - 1) * channels;
        const float* xr = x + row * channels;
        float* orow = out + row * channels;
        for (int64_t c = 0; c < channels; ++c)
            orow[c] = gdp_conv_elem(st + c, channels, kW + c * d_conv, xr[c], d_conv);
    }
}

void gdp_silu_inplace(float* x, int64_t n, void* stream) {
    (void) stream;
    for (int64_t i = 0; i < n; ++i) x[i] = gdp_silu_f(x[i]);
}

void gdp_l2_norm(float* x, int64_t rows, int64_t cols, double eps, void* stream) {
    (void) stream;
    if (rows <= 0 || cols <= 0) return;
    for (int64_t r = 0; r < rows; ++r) {
        float* p = x + r * cols;
        double ss = 0.0;
        for (int64_t i = 0; i < cols; ++i) ss += (double) p[i] * (double) p[i];
        const double den = std::sqrt(ss + eps);
        for (int64_t i = 0; i < cols; ++i) p[i] = (float) ((double) p[i] / den);
    }
}

void gdp_beta_gate(float* beta, int64_t n, void* stream) {
    (void) stream;
    for (int64_t i = 0; i < n; ++i) beta[i] = gdp_sigmoid_f(beta[i]);
}

void gdp_decay_prep(float* gg, const float* raw, const float* dt_bias, const float* a_log, int64_t rows,
                    int64_t h, double lo, bool has_floor, void* stream) {
    (void) stream;
    if (rows <= 0 || h <= 0) return;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t hh = 0; hh < h; ++hh) {
            float g = gdp_softplus_f(raw[r * h + hh] + dt_bias[hh]) * a_log[hh];
            if (has_floor) g = fminf(fmaxf(g, (float) lo), 0.0f);
            gg[r * h + hh] = g;
        }
}

void gdp_step(float* state, const float* q, const float* k, const float* v, const float* decay,
              const float* beta, float* o, const GdpShapes& s, int64_t rows, float* ckpt, int64_t slot0,
              void* stream) {
    (void) stream;
    if (rows <= 0 || s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return;
    if (ckpt != nullptr && slot0 < 0) return;
    const int64_t S = gdp_state_elems(s);
    const float qdiv = (float) std::sqrt((double) s.d);
    for (int64_t row = 0; row < rows; ++row) {
        float* st = state + row * S;
        const float* qrow = q + row * s.h * s.d;
        const float* krow = k + row * s.r * s.h * s.d;
        const float* vrow = v + row * s.r * s.h * s.v;
        const float* brow = beta + row * s.r * s.h;
        const float* drow = decay + row * s.h;
        float* orow = o + row * s.h * s.v;
        for (int64_t hh = 0; hh < s.h; ++hh) {
            const float dec = gdp_decay_f(drow[hh]);
            for (int64_t j = 0; j < s.v; ++j) {
                float* ck = nullptr;
                int64_t ck_stride = 0;
                if (ckpt != nullptr) {
                    ck = ckpt + (slot0 + 1) * rows * S + row * S + hh * s.v + j;
                    ck_stride = rows * S;
                }
                gdp_step_col(st + hh * s.v + j, s.h * s.v, krow + hh * s.d, s.h * s.d,
                             vrow + hh * s.v + j, s.h * s.v, brow + hh, s.h, qrow + hh * s.d,
                             orow + hh * s.v + j, s.d, s.r, dec, qdiv, ck, ck_stride);
            }
        }
    }
}

void gdp_ckpt_save(float* dst, const float* state, int64_t rows, const GdpShapes& s, void* stream) {
    (void) stream;
    if (rows <= 0) return;
    std::memcpy(dst, state, (size_t) rows * (size_t) gdp_state_elems(s) * sizeof(float));
}

void gdp_ckpt_restore(float* state, const float* ckpt, int64_t rows, const GdpShapes& s, void* stream) {
    gdp_ckpt_save(state, ckpt, rows, s, stream);
}

void gdp_rollback(float* state, const float* ckpts, int64_t updates, int64_t rows, const GdpShapes& s,
                  void* stream) {
    if (updates < 0 || rows <= 0) return;
    gdp_ckpt_restore(state, ckpts + (size_t) updates * (size_t) rows * (size_t) gdp_state_elems(s), rows,
                     s, stream);
}

void gdp_out_norm(const float* core, const float* gate, const float* norm_w, float* y, int64_t rows,
                  const GdpShapes& s, float eps, void* stream) {
    (void) stream;
    if (rows <= 0 || s.h <= 0 || s.v <= 0) return;
    for (int64_t row = 0; row < rows; ++row)
        for (int64_t hh = 0; hh < s.h; ++hh) {
            const float* c = core + (row * s.h + hh) * s.v;
            const float* g = gate + (row * s.h + hh) * s.v;
            const float* w = norm_w + hh * s.v;
            float* yp = y + (row * s.h + hh) * s.v;
            double ss = 0.0;
            for (int64_t j = 0; j < s.v; ++j) {
                const float z = gdp_z_elem(c[j], g[j]);
                ss += (double) z * (double) z;
            }
            const float mean = (float) (ss / (double) s.v);
            const float inv = 1.0f / sqrtf(mean + eps);
            for (int64_t j = 0; j < s.v; ++j) yp[j] = gdp_norm_elem(gdp_z_elem(c[j], g[j]), inv, w[j]);
        }
}

}  // namespace nemochonk::kernels