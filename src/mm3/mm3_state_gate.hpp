// src/mm3/mm3_state_gate.hpp - the one rule for which loaded engine may set conversations aside
// (SAGUARO_MM3_SLOT_DIR, mm3_main.cpp's SlotStore), the words said when it may not, and the byte sizes
// of a conversation's file and its park image - shared by BOTH cache layouts.
//
// The resident layout (no KV streaming: every position's K / V in the VRAM caches, the shape --parallel
// runs and --kv-streaming off gives solo) saves beside the streamed one: the .bin's rows are the same
// bytes either way - the streamed path reads them out of the host copy the ring streams from, the
// resident path out of the VRAM cache over the PCIe bus - so a file written by one layout restores on
// the other, and the folder's identity string (.meta) says nothing about which wrote it.  Under
// --parallel it is per conversation: every sequence's cache is set aside as it is displaced and read
// back into a sequence whose prompt continues it.
//
// Left out on purpose: the tensor-parallel path (the caches live in the --tp engine's own body, which
// carries no state_save) and a run that loaded the DSpark drafter (a file covers the target's caches
// alone - a restored conversation would leave the drafter drafting against some other conversation's
// rows; --parallel runs without the drafter anyway, the load turns it off with a NOTE).
//
// Host-only on purpose - tests/mm3_state_gate_test.cpp pins the rule, the notes and the sizes without a card.
#pragma once

#include <cstddef>
#include <string>

namespace mm3 {

/// whether this loaded engine saves and restores conversations: neither --tp nor the drafter loaded.
inline bool state_ok_rule(bool tp, bool drafter) { return !tp && !drafter; }

/// the engine's own words when it may not ("" when it may): SAGUARO_MM3_SLOT_DIR is ignored, and why.
inline std::string state_refusal_note(bool tp, bool drafter) {
    if (tp) return "the tensor-parallel path (--tp) does not save conversations (SAGUARO_MM3_SLOT_DIR ignored)";
    if (drafter) return "conversations are not saved with the DSpark drafter loaded (SAGUARO_MM3_SLOT_DIR ignored)";
    return "";
}

/// One layer's per-position file rows: K's codes, K's scales (0: a BF16 K has none), V's codes, V's
/// scales and the index keys - the .bin's order within a layer, and the park image's order alike
/// (a park writes its staged bytes in one fwrite, so the image and the file must be the same size).
struct StateRows {
    std::size_t kcb = 0, ksb = 0, vcb = 0, vsb = 0, icb = 0;
    std::size_t per_pos() const { return kcb + ksb + vcb + vsb + icb; }
};

/// the bytes of a conversation of n positions in one layer - both layouts: streamed and resident
/// write and read the same rows, out of different memory.
inline std::size_t state_layer_bytes(const StateRows& r, std::size_t n) { return n * r.per_pos(); }

/// the bytes of a conversation's .bin (and of its park's staged image): every layer's rows, back to back.
inline std::size_t state_file_bytes(const StateRows& r, std::size_t n, std::size_t layers) {
    return state_layer_bytes(r, n) * layers;
}

}  // namespace mm3
