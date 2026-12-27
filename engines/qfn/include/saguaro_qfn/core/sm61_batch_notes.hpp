#pragma once
// sm61_batch_notes.hpp - batch-line-144 step 1: the two decode window settings (sm61_batch_gdn, sm61_batch_attn)
// used to say at the session's end only (engines/qfn/src/program/generate.cpp's batch_gdn_note /
// batch_attn_note, and on the model host perhaps never).  This is the one place their load line comes from:
// QfnEngine::load() (models/qfn/qfn_engine.cpp) prints the lines here, and both saguaro-qfn (generate.cpp's
// main) and the model host (SAGUARO_QFN_HOST's in-process engine) go through that load.
//
// The rule: a setting a user turned on must say at the load that it is on, or why it is not taken - the
// wrong card, an off dependency, an AMD build (spec_pipe's line at qfn_engine.cpp's "on but not taken" is
// the shape).  A setting left off says nothing, as every off-by-default setting.  The card rule is the
// kernels' own (kernels/sm61_batch_gdn.hpp's takes_card, kernels/sm61_batch_attn.hpp's takes_card): a Pascal
// card (compute capability 6.x), the dependency switches on.  Only the P40 (sm_61) is measured; 6.0 is untested.
//
// Header-only, no GPU: the card and the dependencies come in as arguments, so the lines are unit-testable on
// a CPU (tests/core/sm61_batch_notes_test.cpp).

#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/kernels/sm61_batch_attn.hpp"
#include "saguaro_qfn/kernels/sm61_batch_gdn.hpp"

#include <string>
#include <vector>

namespace strata::core {

/// One line per setting that is ON, in the settings' order (sm61_batch_gdn, then sm61_batch_attn); empty
/// when both are off.  `cc_major` / `cc_minor`: the card's compute capability (strata::cc_major_of /
/// cc_minor_of); 0 / 0 when the query failed.  The lines carry no "saguaro generate: " prefix - the caller
/// prints it.
inline std::vector<std::string> sm61_batch_load_notes(const KernelSwitches& sw, int cc_major, int cc_minor) {
    std::vector<std::string> lines;
    const std::string card = cc_major > 0 ? "sm_" + std::to_string(cc_major) + std::to_string(cc_minor)
                                          : std::string();
    // sm61_batch_gdn: the card rule is batch_gdn::takes_card's - the setting on, gdn_p40 on, a Pascal card
    if (sw.sm61_batch_gdn) {
#if defined(SAGUARO_USE_HIP)
        (void) card;
        lines.push_back("sm61_batch_gdn is on but not taken - this build is for AMD cards (HIP); the one-launch "
                        "recurrence is for a Pascal card (compute capability 6.x) only, the launches stay one per slot");
#else
        if (!sw.gdn_p40)
            lines.push_back("sm61_batch_gdn is on but not taken - gdn_p40 is off (the setting needs it); the "
                            "launches stay one per slot");
        else if (cc_major <= 0)
            lines.push_back("sm61_batch_gdn is on but not taken - the card's compute capability could not be read; "
                            "the launches stay one per slot");
        else if (cc_major != 6)
            lines.push_back("sm61_batch_gdn is on but not taken - the card is not Pascal (" + card +
                            ": the setting is for compute capability 6.x); the launches stay one per slot");
        else
            lines.push_back("sm61_batch_gdn: ACTIVE - a decode window of several --batch slots takes one launch "
                            "each for every slot's GatedDeltaNet recurrence, its convolution and the commit, bit "
                            "for bit the per-slot launches (" + card + "; only the P40 is measured; the session's "
                            "end still reports the windows taken)");
#endif
    }
    // sm61_batch_attn: the card rule is batch_attn::takes_card's - the setting on, attn_p40 and scores_p40
    // on, a Pascal card.  The window's K/V (int8 codes, FP32 indexer keys) is read per window, not at the
    // load, so the ACTIVE line says the check happens there.
    if (sw.sm61_batch_attn) {
#if defined(SAGUARO_USE_HIP)
        (void) card;
        lines.push_back("sm61_batch_attn is on but not taken - this build is for AMD cards (HIP); the one-launch "
                        "attention is for a Pascal card (compute capability 6.x) only, the launches stay per row");
#else
        if (!sw.attn_p40)
            lines.push_back("sm61_batch_attn is on but not taken - attn_p40 is off (the setting needs it); the "
                            "launches stay per row");
        else if (!sw.scores_p40)
            lines.push_back("sm61_batch_attn is on but not taken - scores_p40 is off (the setting needs it); the "
                            "launches stay per row");
        else if (cc_major <= 0)
            lines.push_back("sm61_batch_attn is on but not taken - the card's compute capability could not be "
                            "read; the launches stay per row");
        else if (cc_major != 6)
            lines.push_back("sm61_batch_attn is on but not taken - the card is not Pascal (" + card +
                            ": the setting is for compute capability 6.x); the launches stay per row");
        else
            lines.push_back("sm61_batch_attn: ACTIVE - a decode window of several --batch slots takes one launch "
                            "each for every slot's block scores, K/V fetch and attention, bit for bit the per-row "
                            "launches (" + card + "; only the P40 is measured; a window whose K/V is not int8 with "
                            "FP32 indexer keys keeps its per-row launches, checked per window; the session's end "
                            "still reports the windows taken and refused)");
#endif
    }
    return lines;
}

}  // namespace strata::core