#pragma once
// SAGUARO_ELASTIC_IDLE: how long a --batch slot has kept the same conversation idle.  Pure (slot_idle_test).

#include <cstddef>
#include <vector>

namespace strata::program {

/// One slot as last seen: `stamp` names the request it served last (its start time), `n` the tokens it holds.  An idle
/// stretch starts whenever the slot is not keeping a conversation, or keeps another one (stamp or length changed).
template<class Time>
struct SlotIdleSeen {
    Time stamp{}, since{};
    size_t n = 0;
    bool kept = false;

    /// Records the slot at `now`; true when it has kept the same conversation since `since` (the stretch goes on).
    bool see(Time now, bool keeps, Time stamp_now, size_t n_now) {
        if (keeps && kept && stamp == stamp_now && n == n_now) return true;
        stamp = stamp_now;
        since = now;
        n = n_now;
        kept = keeps;
        return false;
    }
};

/// One slot's say in which idle conversation rests (gives its K/V pages up, its host copy stays).
struct RestSlot {
    bool idle = false;        ///< nothing decodes, reads or waits in it
    bool holds_pages = false;
    long long used = 0;       ///< when its last request started
};

/// The next one to rest: the idle slot used longest ago that holds pages; -1: none.  `keep_newest` leaves the slot of the
/// most recent conversation alone (nobody needs its pages yet).
inline int next_to_rest(const std::vector<RestSlot>& v, bool keep_newest) {
    int oldest = -1, newest = -1;
    for (int b = 0; b < (int) v.size(); ++b) {
        if (newest < 0 || v[(size_t) b].used > v[(size_t) newest].used) newest = b;
        if (!v[(size_t) b].idle || !v[(size_t) b].holds_pages) continue;
        if (oldest < 0 || v[(size_t) b].used < v[(size_t) oldest].used) oldest = b;
    }
    if (keep_newest && oldest == newest) return -1;
    return oldest;
}

}  // namespace strata::program
