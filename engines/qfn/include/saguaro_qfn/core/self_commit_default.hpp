// engines/qfn/include/saguaro_qfn/core/self_commit_default.hpp - selfcommit-default-145: the decision of
// SAGUARO_BATCH_SELF_COMMIT in the one place the engine (verify.cpp's Verifier::self_commit_on) and its test
// (models/qfn/tests/qfn_spec_test.cpp) both read.  unset = on when the engine runs on ONE card (this stage holds
// layer 0 and the whole layer range), off on a layer split; 0 and 1 set by hand win.  D-069: decided by the number
// of cards (the layout), never by a card's name.  The place where the layout is known decides: the caller passes
// its own stage's lb/le and the geometry's n_layers (0 before init), so no static read runs before the layout.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::core {

inline bool self_commit_default_on(int64_t lb, int64_t le, int64_t n_layers) {
    if (const char* e = std::getenv("SAGUARO_BATCH_SELF_COMMIT")) return e[0] != 0 && e[0] != '0';
    // unset: on when the engine runs on ONE card, off on a layer split (D-069)
    if (n_layers <= 0) return false;   // before init (no geometry yet): off, as the old static read's false
    return lb == 0 && (le < 0 || le == n_layers);
}

}  // namespace strata::core