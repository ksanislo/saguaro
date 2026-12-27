// host_slot.hpp - a window slot over a conversation's memory that the model host owns (conv::Store's parts, which
// models/qfn/qfn_state.cpp points the slot's SessionState at).
//
// The K/V, its scales, the pooled keys, the recurrences and the PLE history are used where they lie.  Two things of a
// layer have a working copy of the slot's own, because a window writes more than the part holds:
//   - the conv history: the step writes the next one beside the committed one (Slot::ghist), the part holds one;
//   - the indexer's tail: a window's rows stand behind it (qsa_tail.hpp), the part holds idx_block - 1 rows and the dead key.
// load(): the part into the working copies, at a new or changed state.  store(): back, once the last fold has run.
#pragma once

#include "qsa_tail.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::metal_engine {

struct HostSlotSizes {
    size_t gst = 0, hist = 0;                        // bytes of a layer's recurrence and conv history: [gst][hist] a layer
    static constexpr size_t kTailRow = 4 * (size_t) kTailDim, kTailKept = (size_t) (kTailCells - 1) * kTailRow;
    size_t gst_at(size_t layer) const { return layer * (gst + hist); }
    size_t hist_at(size_t layer) const { return gst_at(layer) + gst; }
};

// One recurrent layer's committed history, one attention layer's tail and dead key.
inline void host_slot_load_hist(const HostSlotSizes& z, const uint8_t* gdn_part, size_t layer, void* hist) {
    std::memcpy(hist, gdn_part + z.hist_at(layer), z.hist);
}
inline void host_slot_store_hist(const HostSlotSizes& z, uint8_t* gdn_part, size_t layer, const void* hist) {
    std::memcpy(gdn_part + z.hist_at(layer), hist, z.hist);
}
inline void host_slot_load_tail(const uint8_t* part_tail, const uint8_t* part_dead, float* tail, float* dead) {
    std::memcpy(tail, part_tail, HostSlotSizes::kTailKept);
    std::memset((uint8_t*) tail + HostSlotSizes::kTailKept, 0, HostSlotSizes::kTailRow);   // (a block's last cell completes it: never read again)
    std::memcpy(dead, part_dead, HostSlotSizes::kTailRow);
}
inline void host_slot_store_tail(uint8_t* part_tail, uint8_t* part_dead, const float* tail, const float* dead) {
    std::memcpy(part_tail, tail, HostSlotSizes::kTailKept);
    std::memcpy(part_dead, dead, HostSlotSizes::kTailRow);
}

}  // namespace strata::metal_engine
