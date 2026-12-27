// include/saguaro_qfn/prefill/read_cancel.hpp - qfn-read-stop-144: where a CANCELLED prompt read on the
// model host stops, and what its state stands at when it does.
//
// A cancel (the stop flag: one chat's request gone, or a quit) reaches a running prompt read only between
// chunks today (ReadPath's stop_at_chunk, checked at prefill.cpp's chunk-loop head), so on the model host -
// where a lone read goes on in one call of up to 262,144 tokens - it waits out the chunk in flight (a chunk
// is 6,144 or 8,192 tokens, and on several cards every stage finishes its own): 4.6 s on two and four Tesla
// T4s, 3.1 s on an RX 9070 XT, against saguaro-qfn's 2.5 s.
//
// The fix takes the stop BETWEEN two layers of the chunk, at the layer pass's end (the P125j pause's own
// place, prefill.cpp's layer loop): the run then ends as the between-chunk stop ends it - stopped_at() the
// CUT chunk's first token, run returning true once Prefill::run has drained the later stages (the ring
// between the stages) - so the state stands at the last chunk every stage finished and nothing of the cut
// chunk counts, as after a failed chunk today.  A read that only gives way (ctx.yield) or was cut for card
// memory (cut_short) keeps its chunk and the between-chunk stop stays its stop.
//
// The cut chunk's layers below the stop have already written its K/V cells, GDN/conv state and indexer tails
// INTO THE SESSION.  The position-addressed parts (the K/V cells, the indexer, the PLE history) are rewritten
// with the same values when the next run reads the chunk again from its first layer - the layer pause's own
// rule (layer_pause.hpp: "the chunk is then read again from its first layer, which rewrites the session's
// cells with the same values").  The GDN recurrence state is not position-addressed (the recurrence walks the
// chunk in one kernel and writes the state in place - verify.cpp's spec_commit/spec_rollback save and put it
// back the same way), so the chunk's top saves it and the stop puts it back: the re-read runs the chunk's
// GDN layers over the state the chunk before it left, and the chat's next answer equals an undisturbed one.
//
// Pure (no GPU, no clock, no environment read): the layer loop applies what comes back here, and
// read_cancel_test.cpp walks the scenarios by hand.
#pragma once

#include <cstdint>

namespace strata::prefill::read_cancel {

/// Whether a cancelled run's stop can be taken at the end of the layer pass `layer_done` of a chunk, over a
/// stage's layers [LB, LE): after the pass, but not after the stage's LAST layer (the chunk ends there - the
/// between-chunk stop's job) and not before its first (nothing of the chunk is done yet).  A one-layer stage
/// has no "between layers" at all.  Pure.
inline bool at_layer(int64_t layer_done, int64_t LB, int64_t LE) {
    if (LE - LB < 2) return false;
    if (layer_done < LB) return false;
    return layer_done + 1 < LE;
}

}  // namespace strata::prefill::read_cancel