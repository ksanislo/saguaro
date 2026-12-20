// include/maya/kernels/glimmer_linear.hpp - the dense linear layers and norms (GL0.4), SHARED: the five
// rows DESIGN-glimmer-shared.md marks shared - the embedding read with its weightless RMS-norm, the fused
// [q, gate, k, v] projection, the norm + residual + quantise sandwich, SwiGLU and the q8_1 activation
// quantise - plus the gemv / gemv_q / rms_norm / silu_mul entries they are built on.  Q15's rule: "what
// both need goes in the shared registry, not the family" (the 27B fuses the gate into the Q projection and
// carries the same norms / SwiGLU / activation quantise), so the library moved here from
// models/glimmer/kernels/ (GL0.4 as delivered); models/glimmer links it through its own target, never the
// reverse.  The registry's variant table carries the five rows (tools/gen_kernel_registry.py); the parity
// test against the family-local version they moved from is src/kernels/glimmer_linear_parity.cpp.
//
// Everything between the projections' inputs and outputs that ref.py (tools/glimmer) transcribes from
// llama.cpp 3cf03257's muse-glimmer.cpp: the embedding read, the [q, gate, k, v] projections, the two
// post-norm + residual + pre-norm + quantise sandwiches, SwiGLU, and the GEMV / multi-row GEMM they sit
// on.  Activations are llama.cpp's q8_1 (one block per 32 values: an fp16 scale and an fp16 warp sum of
// the ORIGINAL floats, then int8 codes) - Q4 step 1, the format the bring-up parity is held to.
//
// Geometry (30B: n_embd 6656, n_ff 19968, 4096 q / 4096 gate / 256 k / 256 v rows; tiny: 128 / 256):
//
//     x (rows, n_in) --[attn_norm]--> qkv_gate --> q, gate, k, v
//     ... attention ...   o_proj --> y
//     sandwich(y, xin, post_w, pre_w) --> res_out (= ffn_inp), pre, preq
//     preq --[ffn up/gate]--> swiglu --> act --> down
//
// WEIGHT TYPES.  `type` is the stable ggml id, so no ggml runtime dependency enters the library:
// F32 0, F16 1, Q4_0 2, Q5_0 6, Q8_0 8, Q3_K 11, Q4_K 12, Q5_K 13, Q6_K 14, IQ4_NL 20, IQ4_XS 23,
// Q2_0 42.  Weights are row-major GGUF blocks in the caller's buffer, unmodified - the same blocks
// maya::kernels::native_mmvq reads, so a weight tensor needs no conversion to reach either backend.
//
// BACKENDS.  One API, one implementation per build: src/kernels/cpu/glimmer_linear.cpp (host, the backend
// every CPU test runs) or src/kernels/cuda/glimmer_linear.cu (CUDA / HIP, the one source - nvcc sm_75+
// and hipcc wave32).  Both run the same per-element body (glimmer_linear_body.inc), so an element's op
// order is the same on every backend; the reductions (the norms' sums, the q8_1 block sums) are per
// backend.  Pointer space follows the backend: host pointers for the CPU backend, device pointers for the
// CUDA / HIP one - except embd_norm, which dequantizes the embedding row on the HOST by design (the plan's
// "Q4_K row dequant on the host") on both.
//
// NUMERICS.  The CPU backend is the reference every golden is held to: a GEMV row accumulates f32
// products in double and rounds once to f32 (ref.py's mm), and a norm follows ggml-cpu's order - a double
// sum of f32 squares, an f32 mean and scale, then f32 (x * scale) * w.  The GPU backend runs the same
// body; its dot order is per thread and agrees to within an ulp or two, as nemochonk's gdp kernels do.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels {

/// The stable ggml type ids this library accepts.  The same ids maya::kernels::native_mmvq takes, so a
/// weight tensor's type reaches either backend unchanged.
enum WeightType : int {
    kF32 = 0,
    kF16 = 1,
    kQ4_0 = 2,
    kQ5_0 = 6,
    kQ8_0 = 8,
    kQ3_K = 11,
    kQ4_K = 12,
    kQ5_K = 13,
    kQ6_K = 14,
    kIQ4_NL = 20,
    kIQ4_XS = 23,
    kQ2_0 = 42,
};

/// True for a type gemv / gemv_q / embd_norm take.  The capability query only; the entries below throw on
/// an id this returns false for.
inline bool supported(int type) noexcept {
    switch (type) {
        case 0: case 1: case 2: case 6: case 8: case 11: case 12: case 13: case 14: case 20: case 23:
        case 42:
            return true;
        default:
            return false;
    }
}

/// The reduction axis's minimum, per type: 256 for the super-block formats (Q3_K, Q4_K, Q5_K, Q6_K,
/// IQ4_XS), 64 for Q2_0, 32 otherwise.  Glimmer's real dims satisfy all of them (6656 = 26 x 256,
/// 19968 = 78 x 256, 4096, 256).
inline int64_t min_n_in(int type) noexcept {
    switch (type) {
        case 11: case 12: case 13: case 14: case 23: return 256;
        case 42: return 64;
        default: return 32;
    }
}

/// One weight tensor's bytes: n_out rows of n_in elements each, GGUF blocks unmodified.
inline std::size_t weight_bytes(int type, int64_t n_in, int64_t n_out) {
    switch (type) {
        case 0: return (std::size_t) n_in * (std::size_t) n_out * 4;
        case 1: return (std::size_t) n_in * (std::size_t) n_out * 2;
        case 2: case 20: return (std::size_t) (n_in / 32) * 18 * (std::size_t) n_out;
        case 6: return (std::size_t) (n_in / 32) * 22 * (std::size_t) n_out;
        case 8: return (std::size_t) (n_in / 32) * 34 * (std::size_t) n_out;
        case 42: return (std::size_t) (n_in / 64) * 18 * (std::size_t) n_out;
        case 11: return (std::size_t) (n_in / 256) * 110 * (std::size_t) n_out;
        case 23: return (std::size_t) (n_in / 256) * 136 * (std::size_t) n_out;
        case 12: return (std::size_t) (n_in / 256) * 144 * (std::size_t) n_out;
        case 13: return (std::size_t) (n_in / 256) * 176 * (std::size_t) n_out;
        case 14: return (std::size_t) (n_in / 256) * 210 * (std::size_t) n_out;
        default: return 0;
    }
}

// ---- q8_1 activations.  36 bytes per 32 values, no row padding: column j of a (rows, n_in) activation
// starts at (const uint8_t *) xq + j * q8_1_row_bytes(n_in).
inline std::size_t q8_1_row_bytes(std::int64_t n_in) {
    return ((std::size_t) n_in / 32) * 36;
}
inline std::size_t q8_1_bytes(int64_t n_in, std::int64_t rows) {
    return (std::size_t) rows * q8_1_row_bytes(n_in);
}

/// x (rows, n_in) -> xq, one q8_1 block per 32 values per column.  n_in must be a positive multiple of
/// 32.  The block's scale is min(amax / 127, 65504) and its sum the warp sum of the ORIGINAL floats,
//  both clamped to +/-65504 - llama.cpp's quantize_q8_1, bit for bit (the CPU backend reproduces the
/// butterfly's add order, so a block's two halves are the same bits on both backends).
void quantize_q8_1(const float* x, void* xq, int64_t n_in, std::int64_t rows, void* stream);

// ---- the projections.  Weights are (n_out, n_in) row-major; x is (rows, n_in); y is (rows, n_out).
/// rows = 1 is decode, 1..16 verify, more are the reads (the GPU chunks them into <=8-column launches).
/// gemv takes f32 activations; gemv_q takes the q8_1 form of the same activations.
void gemv(int type, const void* w, const float* x, float* y, std::int64_t n_in, std::int64_t n_out,
          std::int64_t rows, void* stream);
void gemv_q(int type, const void* w, const void* xq, float* y, std::int64_t n_in, std::int64_t n_out,
            std::int64_t rows, void* stream);

/// One layer's four projections in one call: q (rows, n_q), the attention output gate (rows, n_gate),
/// k and v (rows, n_k / n_v).  The activation is quantised ONCE into xq and all four read that one
//  buffer, which is the fusion's whole point - four projections, one quantisation pass.
///
///   w_q, w_gate, w_k, w_v  (n_q | n_gate | n_k | n_v, n_in) row-major, all of `type`
///   x     (rows, n_in)     f32, the layer's pre-norm input
///   xq    q8_1_bytes(n_in, rows), filled here
void qkv_gate(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
              const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v,
              std::int64_t n_in, std::int64_t n_q, std::int64_t n_gate, std::int64_t n_k,
              std::int64_t n_v, std::int64_t rows, void* stream);

// ---- SwiGLU: act = silu(gate) * up over (rows, n).  actq (optional, q8_1_bytes(n, rows)) gets the
// q8_1 form of act, which is what ffn_down reads.
void swiglu(const float* gate, const float* up, float* act, void* actq, std::int64_t n,
            std::int64_t rows, void* stream);

/// The block every layer closes with, fused: the post-norm of the block's output, the residual add, the
//  next block's pre-norm and its q8_1 quantisation.  This is ref.py's
//
//      pa   = rms_norm(y, null, post_eps) * post_w
//      res  = pa + xin
//      pre  = rms_norm(res, pre_w, eps)
//
// in one pass, so the residual and the pre-norm input never round-trip through memory.
///
///   y, xin (rows, n)   the block's output and its input (the tensor the residual adds to)
///   post_w (n), pre_w (n) - either null is a weightless norm: the element is (x * scale) * 1.0, the
///       CPU backend's tolerated semantics (rms_norm's w null likewise), and the GPU kernel guards the
///       same way (the review's C1: the golden-parity test passes pre_w null at l_out)
///   res_out (rows, n)  pa + xin;  pre (rows, n)  the pre-norm;  preq (optional) q8_1 of pre
void sandwich(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
              float eps, float* res_out, float* pre, void* preq, std::int64_t n, std::int64_t rows,
              void* stream);

/// ggml_rms_norm (+ the ggml_mul the weight is applied with) in ggml-cpu's order: a double sum of f32
/// squares, an f32 mean and scale, then f32 (x * scale) * w.  w null is the weightless norm (the
//  embedding read and the post-norms' first half).
void rms_norm(const float* x, const float* w, float eps, std::int64_t n, std::int64_t rows, float* y,
              void* stream);

/// silu(gate) * up elementwise, f32 in and out.  swiglu's act without the quantisation.
void silu_mul(const float* gate, const float* up, float* act, std::int64_t n, void* stream);

/// Layer 0's input: each token's embedding row dequantized on the host, then the weightless RMS-norm
//  fused into it (ref.py's embd_norm).  Host pointers on every backend - the row is dequantized here,
/// not on the card, so the token gather never touches device memory for a quantised embedding.
///
///   w      (vocab, n_embd) row-major of `type`;  tokens (n_tokens)
///   out    (n_tokens, n_embd)
void embd_norm(int type, const void* w, const std::int32_t* tokens, float eps, std::int64_t n_embd,
              std::int64_t n_tokens, float* out, void* stream);

}  // namespace maya::kernels