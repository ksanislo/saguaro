// src/core/nv_defaults_test.cpp - the per-architecture exact-switch tables (nv_defaults.cpp): sm_75's is the default
// since K1 (SAGUARO_SM75_STACK=0 turns it off), sm_61's is the empty scaffold the P40 sweep fills (its off switch is
// SAGUARO_SM61_DEFAULTS=0).
#include "strata/core/nv_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
}
bool has(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    for (const auto& kv : t)
        if (kv.first == k && kv.second == v) return true;
    return false;
}
}  // namespace

int main() {
    unsetenv("SAGUARO_EMULATE_CC");
    unsetenv("SAGUARO_SM75_STACK");
    const auto t = strata::core::nv_default_env(7, 5);   // K1: the live 4x T4 box's stack is now the sm_75 default
    check(has(t, "SAGUARO_KQ_SPLIT", "1") && has(t, "SAGUARO_EXPERT_V2K", "1") && has(t, "SAGUARO_SM75_Q8ROWS1", "1"),
          "sm_75 table is on by default and has the expert and Q8_0 switches");
    check(has(t, "SAGUARO_MMQ_DIRECT", "1"), "sm_75 table reads resident experts in place (SAGUARO_MMQ_DIRECT)");
    setenv("SAGUARO_SM75_STACK", "0", 1);
    check(strata::core::nv_default_env(7, 5).empty(), "sm_75 table empty with SAGUARO_SM75_STACK=0");
    setenv("SAGUARO_SM75_STACK", "1", 1);
    check(strata::core::nv_default_env(7, 5).size() == t.size(),
          "SAGUARO_SM75_STACK=1 changes nothing: the table is the default");
    unsetenv("SAGUARO_SM75_STACK");
    check(strata::core::nv_default_env(7, 0).empty(), "sm_70 untouched by the sm_75 table");
    check(!strata::core::nv_default_env(8, 6).empty(), "sm_86 table unchanged");

    // sm_61 (Tesla P40 / GTX 10): PATTN_SM60 (issue #4's measurement) and nothing else yet.  Its off switch
    // SAGUARO_SM61_DEFAULTS=0 must be honoured, must not touch sm_60's table, and must not make 6.0 answer as 6.1.
    unsetenv("SAGUARO_SM61_DEFAULTS");
    unsetenv("SAGUARO_SM60_PERF");
    check(!strata::core::nv_default_env(6, 0).empty(), "sm_60 table unchanged");
    check(strata::core::nv_default_env(6, 1).size() == 1 && has(strata::core::nv_default_env(6, 1), "SAGUARO_PATTN_SM60", "1"),
          "sm_61 table: the Pascal prompt attention");
    check(has(strata::core::nv_default_env(6, 0), "SAGUARO_PATTN_SM60", "1"), "sm_60 table: the Pascal prompt attention");
    setenv("SAGUARO_SM61_DEFAULTS", "0", 1);
    check(strata::core::nv_default_env(6, 1).empty(), "sm_61 table empty with SAGUARO_SM61_DEFAULTS=0");
    check(!strata::core::nv_default_env(6, 0).empty(), "SAGUARO_SM61_DEFAULTS=0 leaves the sm_60 table alone");
    setenv("SAGUARO_SM61_DEFAULTS", "1", 1);
    check(strata::core::nv_default_env(6, 1).size() == 1, "sm_61 table back with SAGUARO_SM61_DEFAULTS=1");
    const auto t60 = strata::core::nv_default_env(6, 0);
    check(has(t60, "SAGUARO_ADAPT_NOWAIT", "1") && has(t60, "SAGUARO_GR_UP75", "1"),
          "sm_60 keeps its own stack while sm_61 has only PATTN_SM60");
    unsetenv("SAGUARO_SM61_DEFAULTS");
    std::printf(fails ? "nv_defaults_test: FAIL\n" : "nv_defaults_test: OK\n");
    return fails ? 1 : 0;
}
