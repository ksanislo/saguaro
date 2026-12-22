// models/nemochonk/kernels/mm.hpp - the dense matmul family (N0.9): BF16 / Q8_0 / F32 GEMV-GEMM with
// llama.cpp's activation rounding, the squared-ReLU dense FFN, and the FP32 head logits.
//
// The shapes follow ref.py (tools/nemochonk, transcribed from llama.cpp 3ea58b12's mul_mat and
// build_ffn) and the QFN precedents the plan names (engines/qfn/src/prefill/gemm.cu's BF16 widening,
// its Q8 paths; the dp4a / MMQ tables stay card-side tuning, N0.11).  One API, one implementation per
// build: mm_cpu.cpp (host, the parity tests' backend) or mm.cu (CUDA / HIP single source).  Both run
// the same per-element body (mm_body.inc), so a dot's op order is the same on every backend.
// Pointer space follows the backend: host pointers for mm_cpu.cpp, device pointers for mm.cu (the
// API copies nothing itself).  Every call takes a rows dimension (SCHED-1's shared step): rows == 1
// is the decode GEMV, rows > 1 the prefill GEMM.
#pragma once

#include <cstddef>
#include <cstdint>

namespace nemochonk::kernels {

/// A weight's storage.  W is (out_dim, in_dim), one row per output, `in` contiguous per row (the
/// GGUF order: the GGUF shape's first dim is `in`):
///   F32   in * 4 bytes
///   BF16  in * 2 bytes (ggml BF16: the high 16 bits of an f32)
///   Q8_0  in / 32 * 34 bytes (ggml Q8_0 blocks: an f16 scale + 32 int8, scale first)
enum class MmWeight { F32, BF16, Q8_0 };

/// The activation rounding a matmul applies to its input, decided by the weight's type (ref.py's
/// round_act): F32 weights take the f32 activations as they are, BF16 weights round them to BF16,
/// quantised weights quantise them to Q8_0 blocks the ggml-cpu SIMD way (id = 127/amax, ties to
/// even - the NC BAR's gguf.q8_0_act).
enum class MmAct { None, BF16, Q8_0 };

inline MmAct mm_act_of(MmWeight w) {
    switch (w) {
    case MmWeight::F32: return MmAct::None;
    case MmWeight::BF16: return MmAct::BF16;
    case MmWeight::Q8_0: return MmAct::Q8_0;
    }
    return MmAct::None;
}

/// One W row's bytes (`in` elements).
size_t mm_row_bytes(MmWeight w, size_t in);

/// y = round(x, act), rows * in floats.  Q8_0 requires in % 32 == 0 (a no-op is returned otherwise,
/// the caller's contract); BF16 and None have no such requirement.  Rounding is idempotent, so a
/// caller that pre-rounds (a fused read, hc_read_norm's act) and a matmul that rounds again agree.
void mm_round_act(const float* x, float* y, size_t rows, size_t in, MmAct act, void* stream);

/// y (rows, out_dim) = x (rows, in_dim) @ W^T: the activations rounded per mm_act_of(w), the weight
/// dequantised exactly as stored, the dot accumulated in double and rounded to f32 once (ref.py's
/// mm).  Q8_0 weights require in_dim % 32 == 0 (a no-op is returned otherwise).
///
/// The head is this call with F32 output: the runtime's LogitsWindow (ARCH 3.1) owns the buffer and
/// N1 wires it up - N0 has no runtime dependency, so the logits land in the caller's f32 array.
void mm(const void* W, MmWeight w, const float* x, float* y, size_t rows, size_t out_dim, size_t in_dim,
        void* stream);

/// One weight of a grouped GEMV: y (rows, out_dim; rows ldy floats apart) = x @ W^T.
struct MmSeg {
    const void* W = nullptr;
    float* y = nullptr;
    size_t out_dim = 0, ldy = 0;
};
constexpr int kMmSegMax = 8;
/// Up to kMmSegMax Q8_0 weights over one input (a decode step's q / k / v / gate ... projections): the activations
/// quantised once, one launch for all of them.  false: not taken (another backend, too many rows or weights) - the
/// caller runs mm per weight.
bool mm_q8_multi(const MmSeg* segs, int n, const float* x, size_t rows, size_t in_dim, void* stream);

/// Squared ReLU with the tanh clamp, in place (ref.py's relu2_clamp: build_relu_clamp + ggml_sqr):
/// x = tanh(x / limit) * limit, then relu, then x * x.  The family pins limit = 16
/// (squared_relu_tanh_clamp_scale; geometry.from_params rejects any other value).
void ffn_relu2_clamp(float* x, size_t n, float limit, void* stream);

/// The dense FFN (the 4 dense blocks): y = Wdown @ relu2_clamp(Wup @ x), Wup (H, E), Wdown (E, H),
/// raw rows per each weight's type.  scratch is rows * H floats, caller-owned (device memory under
/// the GPU backends); limit is the pinned 16.
void ffn_dense(const void* Wup, MmWeight wup, const void* Wdown, MmWeight wdown, const float* x,
               float* scratch, float* y, size_t rows, size_t E, size_t H, void* stream);

/// The matmuls' activation scratch on the current card (the GPU backends; grow-only, per host thread): the bytes
/// for products of n = rows x in elements, and that much allocated now (a captured step must not allocate).
size_t mm_scratch_bytes(size_t n);
bool mm_scratch_reserve(size_t n);

}  // namespace nemochonk::kernels
