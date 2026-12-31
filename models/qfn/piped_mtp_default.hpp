// models/qfn/piped_mtp_default.hpp - selfcommit-default-145 step 2: SAGUARO_PIPED_MTP_MAX default helper.
// Both qfn_draft.cpp and qfn_engine.cpp read SAGUARO_PIPED_MTP_MAX through this one helper.
// 4 on one card, 2 otherwise (what it is today) when the env is unset; a positive value set by hand wins, and a
// non-positive one falls back per site as it is today (hand_non_positive: the drafter clamps to 1 - its
// std::max(1, atoi) - the engine passes 0 - its plain atoi).
#pragma once

#include <cstdlib>

namespace strata::qfn {

inline int piped_mtp_max_default(bool one_card, int hand_non_positive) {
    if (const char* v = std::getenv("SAGUARO_PIPED_MTP_MAX")) {
        if (v[0] != '\0') {
            int n = std::atoi(v);
            return n > 0 ? n : hand_non_positive;
        }
    }
    // unset: 4 on one card, 2 otherwise (selfcommit-default-145 D-069)
    return one_card ? 4 : 2;
}

}  // namespace strata::qfn