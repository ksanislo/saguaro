#pragma once
// mmq_load_notes.hpp - batch-line-144 step 2: the three prompt MMQ settings' load line - prefill_mmq_skip,
// sm61_dense_mmq and sm61_dense_mmq_skip, all off by default.  Each that is ON says at the load that it is
// on, or why it is not taken: the wrong card (the sm_61 pair is for the P40's int8 MMQ), the build without
// the MMQ code, the other engine (an AMD build), the path the skip list skips for being off.  A setting
// left off (a skip list left empty) says nothing.
//
// The readers: gemm.cu's native_mmq (prefill_mmq_skip - the HIP prompt MMQ's class exclusion, named once
// when the MMQ first runs) and native_mmq_sm61 (sm61_dense_mmq and its skip list - the sm_61 int8 MMQ, the
// same once).  Those lines name the list at the first eligible prompt; this line says at the load whether
// the setting will be taken at all (spec_pipe's line at qfn_engine.cpp's "on but not taken" is the shape).
// The build gates are the readers' own compile guards read from this build: native_mmq's
// (SAGUARO_PREFILL_MMQ && __HIPCC__ - an AMD build with the MMQ option) and native_mmq_sm61's
// (SAGUARO_PREFILL_MMQ && !__HIPCC__ && SAGUARO_PRE75_BUILD - the pre-sm_75 CUDA build); SAGUARO_USE_HIP
// stands for __HIPCC__ here the way takes_card's does.  The card rule is native_mmq_sm61's own:
// current_cc() == 61 exactly.
//
// Header-only, no GPU: the card comes in as arguments and the environment's two reads are the readers' own
// parses (SAGUARO_DENSE_MMQ's e[0] == '1' at gemm.cu's native_mmq), so the lines are unit-testable on a CPU
// (tests/core/mmq_load_notes_test.cpp, built as the plain build, the pre-sm_75 MMQ build and the AMD build).

#include "saguaro_qfn/core/kernel_settings.hpp"

#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

/// One line per setting that is ON (a bool on, a skip list non-empty), in the settings' order
/// (prefill_mmq_skip, sm61_dense_mmq, sm61_dense_mmq_skip); empty when all three are off.  `cc_major` /
/// `cc_minor`: the card's compute capability (strata::cc_major_of / cc_minor_of); 0 / 0 when the query
/// failed.  The lines carry no "saguaro generate: " prefix - the caller prints it.
inline std::vector<std::string> mmq_load_notes(const KernelSwitches& sw, int cc_major, int cc_minor) {
    std::vector<std::string> lines;
    const std::string card = cc_major > 0 ? "sm_" + std::to_string(cc_major) + std::to_string(cc_minor)
                                          : std::string();
    // prefill_mmq_skip: the HIP prompt MMQ's class exclusion.  The path it skips for is native_mmq's - an AMD
    // build with the MMQ option - gated per call by SAGUARO_DENSE_MMQ=1 (gemm.cu's own parse below).
    if (!sw.prefill_mmq_skip.empty()) {
#if defined(SAGUARO_USE_HIP) && defined(SAGUARO_PREFILL_MMQ)
        const char* e = std::getenv("SAGUARO_DENSE_MMQ");
        if (e == nullptr || e[0] != '1')
            lines.push_back("prefill_mmq_skip is set (" + sw.prefill_mmq_skip + ") but not taken - the MMQ path it "
                            "skips for is off (SAGUARO_DENSE_MMQ=1); the list has nothing to skip");
        else
            lines.push_back("prefill_mmq_skip: ACTIVE - the " + sw.prefill_mmq_skip + " classes stay on the FP16 "
                            "route when the int8 MMQ runs (SAGUARO_DENSE_MMQ=1); its first eligible use names "
                            "the list, as it always has");
#else
        lines.push_back("prefill_mmq_skip is set (" + sw.prefill_mmq_skip + ") but not taken - this build has no "
                        "HIP prompt MMQ path (SAGUARO_PREFILL_MMQ is off, or this build is not for AMD cards); "
                        "the list has nothing to skip");
#endif
    }
    // sm61_dense_mmq: the sm_61 Q8_0 dense projections through the int8 MMQ.  The code is native_mmq_sm61's
    // alone (a pre-sm_75 CUDA build with the MMQ option), and the card rule is current_cc() == 61.
    if (sw.sm61_dense_mmq) {
#if defined(SAGUARO_USE_HIP)
        lines.push_back("sm61_dense_mmq is on but not taken - this build is for AMD cards (HIP); the int8 MMQ is "
                        "for a Pascal card (sm_61) only, the dequantize + cuBLAS route stands");
#elif defined(SAGUARO_PREFILL_MMQ) && defined(SAGUARO_PRE75_BUILD)
        if (cc_major <= 0)
            lines.push_back("sm61_dense_mmq is on but not taken - the card's compute capability could not be "
                            "read; the dequantize + cuBLAS route stands");
        else if (cc_major != 6 || cc_minor != 1)
            lines.push_back("sm61_dense_mmq is on but not taken - the card is not sm_61 (" + card +
                            ": the setting is for the P40's int8 MMQ); the dequantize + cuBLAS route stands");
        else
            lines.push_back("sm61_dense_mmq: ACTIVE - the prompt's eligible Q8_0 dense projections read through "
                            "the int8 MMQ (" + card + "; each tensor's shape gates it per prompt, and the first "
                            "eligible use names the line, as it always has)");
#else
        lines.push_back("sm61_dense_mmq is on but not taken - this build has no sm_61 int8 MMQ code (the "
                        "pre-sm_75 CUDA build with SAGUARO_PREFILL_MMQ carries it); the dequantize + cuBLAS "
                        "route stands");
#endif
    }
    // sm61_dense_mmq_skip: the sm_61 MMQ's class exclusion.  It skips for sm61_dense_mmq's MMQ, so it is
    // taken only where that is taken.
    if (!sw.sm61_dense_mmq_skip.empty()) {
        if (!sw.sm61_dense_mmq) {
            lines.push_back("sm61_dense_mmq_skip is set (" + sw.sm61_dense_mmq_skip + ") but not taken - "
                            "sm61_dense_mmq is off (the list skips for its MMQ); nothing runs through the MMQ "
                            "to skip classes from");
        } else {
#if defined(SAGUARO_USE_HIP)
            lines.push_back("sm61_dense_mmq_skip is set (" + sw.sm61_dense_mmq_skip + ") but not taken - sm61_dense_mmq "
                            "does not apply in an AMD build (its line above); the list has nothing to skip");
#elif defined(SAGUARO_PREFILL_MMQ) && defined(SAGUARO_PRE75_BUILD)
            if (cc_major != 6 || cc_minor != 1)
                lines.push_back("sm61_dense_mmq_skip is set (" + sw.sm61_dense_mmq_skip + ") but not taken - "
                                "sm61_dense_mmq does not apply on this card (" + (card.empty() ? std::string("the card's "
                                "compute capability could not be read") : card) + "; its line above); the list "
                                "has nothing to skip");
            else
                lines.push_back("sm61_dense_mmq_skip: ACTIVE - the " + sw.sm61_dense_mmq_skip + " classes stay on "
                                "the FP16 route when the sm_61 int8 MMQ runs; its first eligible use names the "
                                "list, as it always has");
#else
            lines.push_back("sm61_dense_mmq_skip is set (" + sw.sm61_dense_mmq_skip + ") but not taken - "
                            "sm61_dense_mmq does not apply in this build (no sm_61 int8 MMQ code; its line "
                            "above); the list has nothing to skip");
#endif
        }
    }
    return lines;
}

}  // namespace strata::core