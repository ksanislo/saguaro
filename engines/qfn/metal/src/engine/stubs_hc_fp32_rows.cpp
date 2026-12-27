// metal/src/engine/stubs_hc_fp32_rows.cpp - sm61_hc_fp32_rows (the prompt's hyper-connection rows written as FP32 once) is for
// Pascal cards only (src/prefill/sm61_hc_fp32_rows.cu).  Every call says "not taken", so prefill.cpp keeps its BF16 rows.

#include "saguaro_qfn/prefill/sm61_hc_fp32_rows.hpp"

namespace strata::prefill {
bool Gemm::bf16_widens_x() const { return false; }
namespace hc_fp32 {
bool on() { return false; }
bool norm(const float*, const float*, float, float*, float*, int64_t, void*) { return false; }
bool norm_rs(const float*, const float*, float, float*, float*, int64_t, void*) { return false; }
bool write_norm_rs(float*, const float*, const float*, int64_t, const float*, float, float*, float*, int64_t, void*) { return false; }
bool write_cvec_norm_rs(float*, const float*, const float*, int64_t, const float*, const float*, const int*, int, const float*, float,
                        float*, float*, int64_t, void*) { return false; }
bool product(Gemm&, const float*, const uint16_t*, float*, int64_t, int64_t, int64_t, int64_t, void*) { return false; }
}  // namespace hc_fp32
}  // namespace strata::prefill
