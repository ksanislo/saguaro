#pragma once
// include/strata/program/slot_takeover.hpp - PLAN-slot-takeover-stall: the pure policy of the slot
// takeover (SAGUARO_SLOT_TAKEOVER).  A BGEN request's handoff into its batch slot used to run whole on
// the serve thread with the batch windows stopped (the 12-07 stall: a 97K read's slot took ~4 s - the
// slot's pinned host copy grown in steps, the cards' expert caches giving one by one, the solo -> slot
// copy).  With the switch on the host copies grow in the background during the read, the cards give in
// parallel, and the copy rides a worker thread while the windows run.  What is pure lives here: the
// burst's take-in budget (plan item (c)) and the cell count the background grow aims at - the handoff's
// own fit target, so the grow leaves the fit nothing to do.  Header-only, CPU; the threads, the pins and
// the copies themselves are the manager's card test (scratch/slot-takeover/run.sh).
#include "strata/core/slot_sizing.hpp"

#include <algorithm>
#include <cstdlib>

namespace strata::program::slot_takeover {

/// SAGUARO_SLOT_TAKEOVER_BUDGET's value: unset, 0 or nonsense is one take-in at a time - a burst's
/// conversations do not serialise the batch (each restore overlaps the windows), and one worker at a
/// time keeps the restores from competing for the copy streams and the pinned-RAM headroom.
inline int budget_from_env_text(const char* v) {
    if (v == nullptr) return 1;
    const int n = std::atoi(v);
    return std::max(1, n);
}

/// How many of a burst's queued take-ins may start now: the budget's room, never more than are queued.
inline int take_ins_to_start(int queued, int running, int budget) {
    return std::max(0, std::min(queued, std::max(0, budget) - running));
}

/// SAGUARO_SLOT_TAKEOVER_QUEUE's value: the most take-ins that may wait for a worker at once (default 4;
/// unset, 0 or nonsense is that default).  A queued job holds its saved images - plain host memory, a
/// long conversation's share of the K/V - until its restore lands, so a deep queue would pin that memory
/// per waiter; past the cap the handoff runs the serial copy (the old whole-on-this-thread path) instead
/// of queueing.  The budget above is the workers' side of the same burst; this is the waiters'.
inline int queue_cap_from_env_text(const char* v) {
    if (v == nullptr) return 4;
    const int n = std::atoi(v);
    return n > 0 ? n : 4;
}

/// The cells the admit slot's background host-copy grow aims at.  The handoff copies the conversation
/// the slot will take - the prompt's n tokens plus the first token (n + 1 ids) - and its fit always
/// covers one cell past what it copies (slot_admit_fit fits `upto + 1`), rounded to a whole growth step
/// by the fit's own rule (slot_grow_target).  Aiming at the same number leaves the handoff's fit the
/// copies already backed: the grows stay out of the serve thread.
inline int64_t pregrow_target(int64_t prompt_tokens, int64_t step, int64_t max_cells) {
    return strata::core::slot_grow_target(prompt_tokens + 2, step, max_cells);
}

}  // namespace strata::program::slot_takeover