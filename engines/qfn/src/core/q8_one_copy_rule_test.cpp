// src/core/q8_one_copy_rule_test.cpp - the one copy's model gate (strata/kernels/q8_one_copy_rule.hpp): Qwen4 by
// default, Flash-Next not (pk1b: its output changed on a P40), SAGUARO_Q8_ONE_COPY=1 on any model.  No GPU.
#include "strata/kernels/q8_one_copy_rule.hpp"

#include <cstdio>

int main() {
    using strata::kernels::q8_one_copy_model_ok;
    int fails = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", what);
            ++fails;
        }
    };
    check(q8_one_copy_model_ok(true, nullptr), "Qwen4, unset: one copy");
    check(!q8_one_copy_model_ok(false, nullptr), "Flash-Next, unset: both copies");
    check(!q8_one_copy_model_ok(false, ""), "Flash-Next, empty: both copies");
    check(q8_one_copy_model_ok(false, "1"), "Flash-Next, =1: one copy (asked for)");
    check(q8_one_copy_model_ok(true, "1"), "Qwen4, =1: one copy");
    check(q8_one_copy_model_ok(true, "0"), "Qwen4, =0: the model gate passes; native_q8_0_one_copy() turns it off");
    check(!q8_one_copy_model_ok(false, "0"), "Flash-Next, =0: both copies");
    if (fails == 0) std::printf("q8_one_copy_rule_test: ok\n");
    return fails == 0 ? 0 : 1;
}
