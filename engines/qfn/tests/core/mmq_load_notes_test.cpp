// mmq_load_notes_test - batch-line-144 step 2: the three prompt MMQ settings' load line
// (saguaro_qfn/core/mmq_load_notes.hpp, printed by QfnEngine::load for saguaro-qfn and the model host
// alike).  A setting the user turned on says at the load that it is on, or why it is not taken - the wrong
// card, the build without the MMQ code, the other engine, the path the skip list skips for being off; a
// setting left off (a skip list left empty) says nothing.  Header-only, no GPU.  Built three times, as the
// three builds the readers' guards name: the plain build (no MMQ code), the pre-sm_75 CUDA build with the
// MMQ option (SAGUARO_PREFILL_MMQ + SAGUARO_PRE75_BUILD), and an AMD build with it (SAGUARO_USE_HIP +
// SAGUARO_PREFILL_MMQ); each view answers the questions its own guards allow.
#include "saguaro_qfn/core/mmq_load_notes.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int bad = 0;

static void check(bool ok, const char* what) {
    if (ok) return;
    ++bad;
    std::printf("FAIL %s\n", what);
}

static bool has(const std::vector<std::string>& lines, const char* part) {
    for (const std::string& l : lines)
        if (l.find(part) != std::string::npos) return true;
    return false;
}

static bool says(const std::vector<std::string>& lines, size_t i, const char* part) {
    return i < lines.size() && lines[i].find(part) != std::string::npos;
}

static bool starts(const std::string& l, const char* part) {
    return l.find(part) == 0;
}

int main() {
    unsetenv("SAGUARO_DENSE_MMQ");   // the readers' env parse is read at the call: a set environment must not decide
    strata::core::KernelSwitches sw;   // the schema's defaults: all three off
    check(strata::core::mmq_load_notes(sw, 6, 1).empty(), "all off: no line");
    check(strata::core::mmq_load_notes(sw, 0, 0).empty(), "all off, no card: no line");
    // the skip lists alone: off means empty, and an empty list says nothing on any card
    sw.prefill_mmq_skip = "";
    sw.sm61_dense_mmq_skip = "";
    check(strata::core::mmq_load_notes(sw, 61, 1).empty(), "empty skip lists: no line");

    // the order is the settings' order: prefill_mmq_skip, sm61_dense_mmq, sm61_dense_mmq_skip
    sw.prefill_mmq_skip = "attn_q,attn_kv";
    sw.sm61_dense_mmq = true;
    sw.sm61_dense_mmq_skip = "ffn_down";
    const std::vector<std::string> all = strata::core::mmq_load_notes(sw, 6, 1);
    check(all.size() == 3, "all three on: one line each");
    check(all.size() > 0 && starts(all[0], "prefill_mmq_skip"), "the prefill_mmq_skip line comes first");
    check(all.size() > 1 && starts(all[1], "sm61_dense_mmq") && !starts(all[1], "sm61_dense_mmq_skip"),
          "the sm61_dense_mmq line comes second");
    check(all.size() > 2 && starts(all[2], "sm61_dense_mmq_skip"), "the sm61_dense_mmq_skip line comes last");

#if defined(SAGUARO_USE_HIP) && defined(SAGUARO_PREFILL_MMQ)
    // an AMD build with the MMQ option: prefill_mmq_skip's path is native_mmq's - taken only with
    // SAGUARO_DENSE_MMQ=1 (gemm.cu's own parse); the sm_61 pair is refused whatever the card
    unsetenv("SAGUARO_DENSE_MMQ");
    check(has(all, "SAGUARO_DENSE_MMQ=1") && has(all, "not taken"), "HIP: the list says the path is off");
    setenv("SAGUARO_DENSE_MMQ", "1", 1);
    const std::vector<std::string> on = strata::core::mmq_load_notes(sw, 6, 1);
    check(says(on, 0, "prefill_mmq_skip: ACTIVE"), "HIP + SAGUARO_DENSE_MMQ=1: ACTIVE");
    unsetenv("SAGUARO_DENSE_MMQ");
    for (int cc : {0, 6, 7, 8, 9, 10, 12})
        check(has(strata::core::mmq_load_notes(sw, cc, 1), "AMD"), "HIP: the sm_61 pair hears the AMD build's reason");
    check(has(all, "sm61_dense_mmq is on but not taken") && has(all, "does not apply in an AMD build"),
          "HIP: the skip list says the MMQ does not apply");
    sw.sm61_dense_mmq = false;
    check(has(strata::core::mmq_load_notes(sw, 6, 1), "sm61_dense_mmq is off"),
          "HIP: the skip list with the MMQ off says so");
#elif defined(SAGUARO_PREFILL_MMQ) && defined(SAGUARO_PRE75_BUILD)
    // the pre-sm_75 CUDA build with the MMQ option: native_mmq_sm61's code is here, so the card decides
    // (current_cc() == 61 exactly); prefill_mmq_skip's path is native_mmq's - an AMD build's - so it is
    // not taken here even with SAGUARO_DENSE_MMQ=1
    setenv("SAGUARO_DENSE_MMQ", "1", 1);
    check(has(all, "no HIP prompt MMQ path"), "CUDA: prefill_mmq_skip says the build has no HIP MMQ path");
    unsetenv("SAGUARO_DENSE_MMQ");
    check(says(all, 1, "sm61_dense_mmq: ACTIVE") && says(all, 2, "sm61_dense_mmq_skip: ACTIVE"),
          "CUDA sm_61: both ACTIVE");
    for (int cc : {0, 60, 62, 70, 75, 86, 89, 100, 120}) {   // full compute capabilities: 0 = the query failed
        strata::core::KernelSwitches t = sw;
        t.sm61_dense_mmq = true;
        t.sm61_dense_mmq_skip = "ffn_down";
        const std::vector<std::string> lines =
            strata::core::mmq_load_notes(t, cc / 10, cc == 0 ? 0 : cc % 10);
        if (cc == 0) {
            check(has(lines, "could not be read"), "cc 0: the query's failure is said");
        } else {
            check(has(lines, "not taken") && has(lines, "not sm_61"), "the wrong card's reason is said");
            check(!has(lines, "ACTIVE"), "the wrong card takes nothing");
        }
    }
    // sm_60 is Pascal too, but the MMQ is sm_61's alone (native_mmq_sm61's current_cc() != 61)
    {
        strata::core::KernelSwitches t = sw;
        t.sm61_dense_mmq = true;
        const std::vector<std::string> lines = strata::core::mmq_load_notes(t, 6, 0);
        check(has(lines, "not sm_61"), "sm_60: not the MMQ's card");
    }
    // the skip list follows the MMQ: off means it says so, a refused card means the same
    sw.sm61_dense_mmq = false;
    check(has(strata::core::mmq_load_notes(sw, 6, 1), "sm61_dense_mmq is off"), "the skip list with the MMQ off says so");
    sw.sm61_dense_mmq = true;
    check(has(strata::core::mmq_load_notes(sw, 7, 5), "does not apply on this card"),
          "the skip list on the wrong card says so");
#else
    // the plain build: neither MMQ path's code is here, so every on setting says the build has no code
    check(has(all, "no HIP prompt MMQ path"), "plain: prefill_mmq_skip says the build has no HIP MMQ path");
    check(has(all, "no sm_61 int8 MMQ code"), "plain: sm61_dense_mmq says the build has no sm_61 MMQ code");
    check(has(all, "does not apply in this build"), "plain: the skip list follows the MMQ's build");
    sw.sm61_dense_mmq = false;
    check(has(strata::core::mmq_load_notes(sw, 6, 1), "sm61_dense_mmq is off"),
          "plain: the skip list with the MMQ off says so");
#endif
    std::printf("mmq_load_notes_test: %s (%d wrong answers)\n", bad ? "FAIL" : "OK", bad);
    return bad;
}