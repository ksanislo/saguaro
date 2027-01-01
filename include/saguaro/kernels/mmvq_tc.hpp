// include/saguaro/kernels/mmvq_tc.hpp - K-quant weight rows times 2..64 activation rows on int8 tensor cores
// (mma m8n8k16, compute capability 7.5+), for a drafted verify window and the prompt reads.
//
// One warp takes a tile of 16 weight rows and reads each GGUF block once for every column, so the weights'
// bandwidth stays the limit up to 8 rows, and 16 take about 1.25 times as long; past 16 a second form takes 32 or 64 a launch.  The weights are used as they lie in the pack: no repack, no
// extra VRAM beyond the activation copy below.  The terms are native_mmvq's (the exact int32 code products, the
// 6-bit scales, d8 * the code sum for the mins); only the order of the float sums differs, so the outputs agree
// to float rounding.  Every call only enqueues launches on the caller's stream: capturable.
//
// Compute capability 6.1 .. 7.2 has the same entries on INT8 dot products (src/kernels/cuda/mmvq_tc_dp4a.cuh).
#pragma once

#include <cstddef>

namespace maya::kernels {

/// Rows (activation columns) one call takes.
inline constexpr int kMmvqTcMaxRows = 64;

/// True when this build and the current device run the kernel for this shape (Q4_K / Q5_K, 16-byte aligned blocks).
bool mmvq_tc_supported(int ggml_type, const void* weights, int n_in, int ncols);
/// The bytes of the activation copy: columns in groups of 8 (zero-padded), in mma fragment order.
std::size_t mmvq_tc_act_bytes(int n_in, int ncols);
/// Writes that copy from plain q8_1 blocks (quantize_q8_1's layout); one copy serves every matrix reading them.
void mmvq_tc_prepare(const void* x_q8_1, void* x_tc, int n_in, int ncols, void* stream);
/// y[c * n_out + r] = row r of the weights times column c.
void mmvq_tc(int ggml_type, const void* weights, const void* x_tc, float* y, int n_in, int n_out, int ncols,
             void* stream);
/// The prompt reads' form: any number of rows, 64 columns a block (columns past ncols are computed as zeros, so a
/// multiple of 64 wastes nothing).  Its activation copy is its own (mmq_tc_act_bytes / _prepare).
bool mmq_tc_supported(int ggml_type, const void* weights, int n_in);
std::size_t mmq_tc_act_bytes(int n_in, int ncols);
void mmq_tc_prepare(const void* x_q8_1, void* x_tc, int n_in, int ncols, void* stream);
void mmq_tc(int ggml_type, const void* weights, const void* x_tc, float* y, int n_in, int n_out, int ncols,
            void* stream);
/// Benchmarks: (dot products: the first figure is a tile shape, 1 ..) warps sharing a tile's K (1, 2, 4, 8) and groups of 8 columns a launch (1, 2); 0 = the measured choice.
void mmvq_tc_tune(int ksplit, int groups);

/// True on sm_61..72 (DP4A path) when GLM_Q4K_CONST=1 is enabled (load-time lossless Q4_K_CONST Planar repacking
/// and fused Q+GATE+K+V / prefill UP+GATE->SwiGLU->dp4a::act projections).  Off by default.
bool mmvq_tc_q4k_const_on();
void mmvq_tc_set_q4k_const(bool on);
/// Exact lossless check: returns true iff every block in raw_q4k (n_blocks * 144 B) has constant sc[0..7] & mn[0..7].
bool mmvq_tc_q4k_is_const_host(const void* raw_q4k, std::size_t n_blocks);
/// Byte size of a packed Q4_K_CONST Planar tensor: n_blocks * 136 B (128 B qs_plane + 8 B float2 hdr_plane).
inline constexpr std::size_t mmvq_tc_q4k_const_bytes(std::size_t n_blocks) noexcept { return n_blocks * 136u; }
/// Repack raw Q4_K blocks (verified const via mmvq_tc_q4k_is_const_host) into 128B-aligned qs_plane + float2 hdr_plane.
void mmvq_tc_pack_q4k_const_host(const void* raw_q4k, std::size_t n_blocks, void* dst_planar);
/// Single-pass verify + pack: returns true iff every block is const and writes packed planar output into dst_planar.
bool mmvq_tc_try_pack_q4k_const_host(const void* raw_q4k, std::size_t n_blocks, void* dst_planar);
/// Register / unregister a device Q4_K_CONST Planar weight pointer in the DP4A dispatch registry.
void mmvq_tc_register_q4k_const(const void* dev_ptr, int n_in, int n_out);
void mmvq_tc_unregister_q4k_const(const void* dev_ptr);
bool mmvq_tc_is_q4k_const(const void* dev_ptr);

/// Single-launch fused Q+GATE+K+V over 4 registered Q4_K_CONST Planar matrices sharing one dp4a::act buffer.
bool mmvq_tc_qkvg_supported(int ggml_type, const void* wq, const void* wg, const void* wk, const void* wv,
                            int n_in, int nq, int ng, int nk, int nv, int ncols);
void mmvq_tc_qkvg(const void* wq, const void* wg, const void* wk, const void* wv, const void* x_tc,
                  float* yq, float* yg, float* yk, float* yv, int n_in, int nq, int ng, int nk, int nv, int ncols,
                  void* stream);
bool mmq_tc_qkvg_supported(int ggml_type, const void* wq, const void* wg, const void* wk, const void* wv,
                           int n_in, int nq, int ng, int nk, int nv);
void mmq_tc_qkvg(const void* wq, const void* wg, const void* wk, const void* wv, const void* x_tc,
                 float* yq, float* yg, float* yk, float* yv, int n_in, int nq, int ng, int nk, int nv, int ncols,
                 void* stream);
/// Single-launch prefill fused UP+GATE -> SiLU -> dp4a::act over 2 registered Q4_K_CONST Planar matrices.
bool mmq_tc_up_gate_swiglu_supported(int type_up, const void* w_up, int type_gt, const void* w_gt, int n_in,
                                     int n_out, int ncols);
void mmq_tc_up_gate_swiglu(const void* w_up, const void* w_gt, const void* act_in, void* act_out, int n_in,
                           int n_out, int ncols, void* stream);

}  // namespace maya::kernels
