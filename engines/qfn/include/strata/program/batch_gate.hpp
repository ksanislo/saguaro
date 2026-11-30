// include/strata/program/batch_gate.hpp - why --batch is off, as a rule no GPU is needed to check (MP2).
//
// The Mac build (SAGUARO_GPU_METAL) has no Metal arm for the batch path: the --batch slots would be carved through
// the metal_compat shim, the engine would report batch_slots= to the server, take its first BGEN and die in the
// first batch kernel stub (_Exit(86)) - a crash loop under the server (ref/REPORT-mp1-metal-parallel-audit.md B8).
// So on Metal --batch is refused outright: the engine reports no slots at all (the INFO line's batch_slots= word is
// only said with slots), the driver reads 0 and answers one at a time (engines/qfn/serve/server.py:1348-1352), and
// --bench keeps its "(2, 4 not measured: this engine runs 1 answers at once)" row.  Off Metal: today's gate in
// generate.cpp, every reason said as it was said.
#pragma once

namespace strata::program::batch_gate {

/// Why --batch `batch` is off, or nullptr when it stays on.  `metal`: the Mac build; `serve`: --serve was given;
/// `split_same`: one GPU carries more than one stage of the layer split.  The Mac refusal leads: with it the slots
/// do not exist yet, so --serve and the slot count are beside the point.
inline const char* off_reason(bool metal, bool serve, int batch, bool split_same) {
    if (batch == 0) return nullptr;   // no --batch asked: nothing to switch off, nothing to say
    if (metal) return "several conversations at once are not in the Mac build yet: answering one at a time";
    if (!serve) return "it needs --serve";
    if (batch < 2) return "it needs 2 or more slots";
    if (split_same) return "it needs each stage of a layer split on its own GPU";
    return nullptr;
}

}  // namespace strata::program::batch_gate
