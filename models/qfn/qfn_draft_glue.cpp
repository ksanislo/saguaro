// models/qfn/qfn_draft_glue.cpp - the DFlash2 drafter's VRAM note (draft_glue.hpp's df2_vram_note), moved here
// verbatim from engines/qfn/src/spec/draft_glue.cpp by qfn-drafts-145 (S6): the host's --draft dflash2 failure path
// (qfn_engine.cpp) is the host's only strata::spec call, and spec/* leaves saguaro-model's inputs with this job - the
// old program keeps the declaration's home (the header stays engines/qfn's until S10, the S5 pattern) and compiles
// this TU through SAGUARO_QFN_SRC_PROGRAM, one copy for the strata target and the model host, both backends.
#include "saguaro_qfn/spec/draft_glue.hpp"

#include "saguaro_qfn/core/compiled_geo.hpp"   // geo::kQwen4, set at load (select_geometry_for_file)

namespace strata::spec {

std::string df2_vram_note(const std::string& e) {
    return "saguaro generate: --draft dflash2: " + e + ". " +
        (strata::geo::kQwen4
            ? "The Qwen4 DFlash2 drafter is smaller than Flash-Next's (the pack 0.4 GiB as Q4_0 or 0.22 GiB with the Q4_0 "
              "selector, its K/V ring 0.02 GiB, and the block buffers scale with the smaller widths); the Flash-Next "
              "--vram-reserve-mib 1900 advice is conservative here - a smaller reserve, or a smaller --max-context, usually keeps it. "
              "The MTP drafts instead.\n"
            : "It needs about 1.2 GiB of VRAM in all (the pack 0.76 GiB, buffers and K/V ring 0.25 GiB, a draft head 0.2 GiB); "
              "--vram-reserve-mib 1900 keeps it (the expert cache gives up about 2.5% of its experts to the CPU), or a smaller "
              "--max-context. The MTP drafts instead.\n");
}

}  // namespace strata::spec