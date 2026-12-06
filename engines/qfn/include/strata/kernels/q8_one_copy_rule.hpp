// strata/kernels/q8_one_copy_rule.hpp - which model's Q8_0 dense matrices may take SAGUARO_Q8_SM60's one copy (the
// packed planes alone, native_dense.cpp).  Host-only and dependency-free: tests/q8_one_copy_rule_test.cpp.
//
// Qwen4-35B-A3B only by default: on a P40 the one copy kept Qwen4's 190 matrices bitwise, but changed
// Qwen3.8-Flash-Next's output (its 300 matrices: logits off row 0 by up to 26.9, top-1 wrong) - until pk1b finds the
// reader that still expects the GGUF layout, Flash-Next keeps both copies.  SAGUARO_Q8_ONE_COPY=1 asks for it on any
// model (pk1b's hunt, tests); =0 turns it off everywhere (native_q8_0_one_copy).
#pragma once

namespace strata::kernels {

inline bool q8_one_copy_model_ok(bool qwen4, const char* env) {
    if (env != nullptr && env[0] == '1') return true;
    return qwen4;
}

}  // namespace strata::kernels
