// include/saguaro_qfn/prefill/sm61_hc_fp32_rows.hpp - the prompt path's hyper-connection rows written as FP32 once, on Pascal.
// The setting sm61_hc_fp32_rows, off by default.
//
// The normalized rows are written as BF16 and read by two products (down and inject), and on Pascal each product first
// widens them to FP32 (Gemm::bf16, path 2: no BF16 GEMM below sm_80).  Here the writer stores the widened value itself and
// both products read it.  The value is the BF16 one, so every product's bits are today's.
//
// It costs a buffer of 4 bytes a value beside the prompt path's others (8192 rows of Qwen4-35B-A3B: 256 MiB a card).  The
// expert cache comes first: the path stands down on a card where the buffer would leave it one slot fewer.
//
// Each launcher returns false when it does not take the call; it has launched nothing then and the caller runs today's.
#pragma once

#include "saguaro_qfn/prefill/gemm.hpp"

#include <cstdint>

namespace strata::prefill::hc_fp32 {

/// Gemm::bf16's Pascal rule: a card below sm_70 (`cc` = 10 * major + minor; 0: the query failed) in a build that has the
/// path.  Always false in an AMD build.  Only the P40 (6.1) is measured; 6.0 is untested.
constexpr bool takes_card(bool sm61_hc_fp32_rows, bool pre75_build, int cc) {
#if defined(SAGUARO_USE_HIP) || defined(__HIPCC__)
    (void) sm61_hc_fp32_rows; (void) pre75_build; (void) cc;
    return false;
#else
    return sm61_hc_fp32_rows && pre75_build && cc > 0 && cc < 70;
#endif
}

/// The chunks taken: up to the buffer's rows, contiguous (`ldx` = D; SAGUARO_HC_PAD's stride is not), without BF16X2's low part.
constexpr bool takes_chunk(int64_t T, int64_t buffer_rows, int64_t D, int64_t ldx, bool low_part) {
    return T > 0 && T <= buffer_rows && ldx == D && !low_part;
}

/// The buffer for `rows` rows.
constexpr int64_t buffer_bytes(int64_t rows, int64_t D) {
    return rows * D * 4;
}

/// The expert cache's sizing on one card: the memory free before it, what is kept free of it, a slot, and the most slots
/// there is any use for (every expert, or the profile's pairs: cap_auto_cache_slots).
struct Room { int64_t free_b, keep_b, slot_b, cap; };

/// The slots the cache gets when `taken` bytes are gone.
constexpr int64_t slots(const Room& r, int64_t taken) {
    const int64_t n = r.slot_b > 0 ? (r.free_b - r.keep_b - taken) / r.slot_b : 0;
    return n < 0 ? 0 : n < r.cap ? n : r.cap;
}

/// true when the cache keeps every slot beside a buffer of `extra` bytes.
constexpr bool fits(const Room& r, int64_t extra) {
    return r.free_b - extra >= r.keep_b && slots(r, extra) == slots(r, 0);
}

/// takes_card for the current device, this build and the settings in force.
bool on();

// ---- the four writers of the rows (gr_norm, gr_norm_rs, gr_write_norm_rs, gr_write_cvec_norm_rs), one launch each
bool norm(const float* R, const float* w_norm, float eps, float* xn, float* xn32, int64_t T, void* stream);
bool norm_rs(const float* R, const float* w_norm, float eps, float* rs, float* xn32, int64_t T, void* stream);
bool write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps, float* rs,
                   float* xn32, int64_t T, void* stream);
bool write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l, const float* s_l,
                        const int* on, int mode, const float* w_norm_next, float eps, float* rs, float* xn32, int64_t T,
                        void* stream);

/// Gemm::bf16 with X as those rows: the same slices and the same FP32 GEMMs, without X's conversion launches.
bool product(Gemm& gemm, const float* xn32, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream);

}  // namespace strata::prefill::hc_fp32
