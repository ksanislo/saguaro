// include/maya/program/slot_persist.hpp - which slot's conversation is saved before its slot is overwritten.
// QFN's rule for --session-dir with --batch (engines/qfn/include/strata/program/slot_persist.hpp), ported here
// with the token lists templated - Inkling 2's histories are vector<int>, QFN's are int32_t - for saguaro-ik2's
// --parallel (bl15): a slot's conversation goes to SAGUARO_IK2_SLOT_DIR before the request that overwrites the
// slot takes it, and when the engine ends.  Header-only: it compares token lists.
#pragma once

#include <algorithm>
#include <vector>

namespace maya::program {

/// `ids` starts with `head` (or is it).
template <typename T>
inline bool slot_ids_continue(const std::vector<T>& ids, const std::vector<T>& head) {
    return head.size() <= ids.size() && std::equal(head.begin(), head.end(), ids.begin());
}

/// A slot's conversation `held` is saved before `next` overwrites the slot, unless it is not kept (`cached` false:
/// running, tainted, pictures, half written), the request writing the slot continues from this slot
/// (`from_this_slot`: the same conversation, perhaps from its turn checkpoint), `next` continues it, or one of
/// `others` (the other slots that will be saved in their turn) holds it or more.
template <typename T>
inline bool slot_persist_wanted(bool cached, bool from_this_slot, const std::vector<T>& held,
                                const std::vector<T>& next,
                                const std::vector<const std::vector<T>*>& others) {
    if (!cached || held.empty() || from_this_slot) return false;
    if (slot_ids_continue(next, held)) return false;
    for (const std::vector<T>* o : others)
        if (o != nullptr && slot_ids_continue(*o, held)) return false;
    return true;
}

} // namespace maya::program