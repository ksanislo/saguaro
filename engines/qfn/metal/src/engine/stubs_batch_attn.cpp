// metal/src/engine/stubs_batch_attn.cpp - sm61_batch_attn (several slots' sparse attention in one launch) is for Pascal cards
// only (src/kernels/cuda/sm61_batch_attn.cu).  Every call says "not taken", so verify.cpp keeps its launches per slot.

#include "saguaro_qfn/kernels/sm61_batch_attn.hpp"

namespace strata::kernels::batch_attn {
bool on() { return false; }
Refusal refusal(const Slots&, int64_t, const QsaShapes&) { return Refusal::kRows; }
bool scores(const Slots&, const float*, const int32_t*, int64_t, const QsaShapes&, float*, void*) { return false; }
bool fetch(const Slots&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, void*) { return false; }
bool attend(const Slots&, const float*, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, float*, void*) {
    return false;
}
}  // namespace strata::kernels::batch_attn
