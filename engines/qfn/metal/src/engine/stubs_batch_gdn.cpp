// metal/src/engine/stubs_batch_gdn.cpp - sm61_batch_gdn (several slots' recurrence in one launch) is for Pascal cards only
// (src/kernels/cuda/sm61_batch_gdn.cu).  Every call says "not taken", so verify.cpp keeps its launches per slot.

#include "saguaro_qfn/kernels/sm61_batch_gdn.hpp"

namespace strata::kernels::batch_gdn {
bool on() { return false; }
bool conv(const GdnGroups&, int64_t, const float*, const float*, float*, int, int, float, void*) { return false; }
bool step(const GdnGroups&, const float*, int, const float*, const float*, const float*, const float*, float, float*, int, int,
          void*) { return false; }
bool commit(const GdnGroups&, int64_t, int64_t, const float*, int64_t, const float*, int64_t, const float*, const float*,
            int64_t, int, int, int, int, void*) { return false; }
}  // namespace strata::kernels::batch_gdn
