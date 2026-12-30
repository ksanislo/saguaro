// models/qfn/piped_mtp_default.hpp - selfcommit-default-145 step 2: SAGUARO_PIPED_MTP_MAX default helper.
// Both qfn_draft.cpp and qfn_engine.cpp read SAGUARO_PIPED_MTP_MAX through this one helper.
// 4 on one card, 2 otherwise (what it is today).
#pragma once

#include <cstdlib>

namespace strata::qfn {

inline int piped_mtp_max_default(bool one_card) {
    if (const char* v = std::getenv("SAGUARO_PIPED_MTP_MAX")) {
        if (v[0] != '\0') {
            int n = std::atoi(v);
            return n > 0 ? n : 2;
        }
    }
    // unset: 4 on one card, 2 otherwise (selfcommit-default-145 D-069)
    return one_card ? 4 : 2;
}

}  // namespace strata::qfn