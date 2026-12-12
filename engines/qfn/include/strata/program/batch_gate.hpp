// include/strata/program/batch_gate.hpp - why --batch is off, as a rule no GPU is needed to check (MP2).
//
// The Mac build (SAGUARO_GPU_METAL) runs --batch on its decode window's slots (metal/src/engine/window.cpp: a slot
// per batch session beside the main one, at most kMetalMaxSlots of them).  Its slots draft too (--batch-mtp): a
// window carries one row plus the drafts a slot was given, each slot's accepted prefix folded per slot, and the
// draft layer's K/V is the slots', one set each.  Everything else is the gate generate.cpp always had.
#pragma once

namespace strata::program::batch_gate {

/// Why --batch `batch` is off, or nullptr when it stays on.  `metal`: the Mac build; `serve`: --serve was given;
/// `split_same`: one GPU carries more than one stage of the layer split.
constexpr int kMetalMaxSlots = 3;   // (the window's slots beside the main conversation's: Window::kMaxSlots - 1)
inline const char* off_reason(bool metal, bool serve, int batch, bool split_same) {
    if (batch == 0) return nullptr;   // no --batch asked: nothing to switch off, nothing to say
    if (!serve) return "it needs --serve";
    if (batch < 2) return "it needs 2 or more slots";
    if (metal && batch > kMetalMaxSlots) return "the Mac build runs at most 3 conversations at once";
    if (split_same) return "it needs each stage of a layer split on its own GPU";
    return nullptr;
}

}  // namespace strata::program::batch_gate
