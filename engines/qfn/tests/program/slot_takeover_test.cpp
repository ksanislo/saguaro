// tests/program/slot_takeover_test.cpp - PLAN-slot-takeover-stall: the slot takeover's pure policy
// (include/strata/program/slot_takeover.hpp): the burst's take-in budget and the background grow's
// target.  Synthetic: no model, no GPU, no thread - the takeover's threads, pins and copies are the
// manager's card test (scratch/slot-takeover/run.sh).
#include "strata/program/slot_takeover.hpp"

#include <cstdio>

using namespace strata::program::slot_takeover;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    // ---- the budget: unset, 0 or nonsense is one take-in at a time ------------------------------
    check(budget_from_env_text(nullptr) == 1, "unset: one take-in at a time");
    check(budget_from_env_text("") == 1, "empty: one");
    check(budget_from_env_text("0") == 1, "zero: one (the budget's floor)");
    check(budget_from_env_text("-3") == 1, "negative: one");
    check(budget_from_env_text("1") == 1, "one stays one");
    check(budget_from_env_text("4") == 4, "four cards' worth of gives: four");
    check(budget_from_env_text("nonsense") == 1, "nonsense: one (atoi's 0, floored)");
    check(budget_from_env_text("2x") == 2, "a leading number is the budget (atoi's rule)");

    // ---- the queue's cap: the waiters a burst may leave holding their saved images ----------------
    check(queue_cap_from_env_text(nullptr) == 4, "unset: four waiters");
    check(queue_cap_from_env_text("") == 4, "empty: four");
    check(queue_cap_from_env_text("0") == 4, "zero: four (the cap's floor is the default, not none)");
    check(queue_cap_from_env_text("-2") == 4, "negative: four");
    check(queue_cap_from_env_text("1") == 1, "one waiter: the handoffs serialise past it");
    check(queue_cap_from_env_text("16") == 16, "sixteen waiters");

    // ---- how many of a burst's queued take-ins start now ----------------------------------------
    check(take_ins_to_start(0, 0, 1) == 0, "nothing queued: nothing starts");
    check(take_ins_to_start(3, 0, 1) == 1, "one worker free: one of three starts");
    check(take_ins_to_start(3, 1, 1) == 0, "the worker busy: none start (the burst waits its turn)");
    check(take_ins_to_start(8, 0, 4) == 4, "a restart's burst: the budget's four start, four wait");
    check(take_ins_to_start(2, 0, 4) == 2, "fewer queued than the budget: all start");
    check(take_ins_to_start(2, 4, 1) == 0, "more running than the budget (a lowered env?): none start");
    check(take_ins_to_start(-1, 0, 1) == 0, "a nonsense queue count: none start");
    check(take_ins_to_start(3, 0, 0) == 0, "a zero budget: none start (the floor is in the reader, not here)");

    // ---- the background grow's target is the handoff's own fit target ---------------------------
    // The handoff copies the prompt's n tokens + the first token (n + 1 ids) and its fit covers one cell
    // past what it copies (slot_admit_fit fits `upto + 1`), rounded by the fit's own rule: the grow aims
    // at the same number, so the handoff finds the copies already backed.
    const int64_t step = 4096, max_cells = 262144;
    for (int64_t n : {int64_t(1), int64_t(100), int64_t(97054), int64_t(4094), int64_t(4095), int64_t(4096),
                      int64_t(262142), int64_t(262143), int64_t(300000)}) {
        // slot_admit_fit(b, n + 1) -> slot_fit(b, n + 2) -> slot_grow_target(n + 2, step, max_cells)
        const int64_t fit = strata::core::slot_grow_target(n + 2, step, max_cells);
        check(pregrow_target(n, step, max_cells) == fit, "the grow aims at the handoff's fit target");
        check(pregrow_target(n, step, max_cells) >= std::min(n + 1, max_cells),
              "the target covers the conversation it takes (capped at the context)");
        check(pregrow_target(n, step, max_cells) <= max_cells, "never past the context");
    }
    check(pregrow_target(97054, 0, 262144) == 97056, "no step: the need plus the fit's one cell");

    if (failures == 0) std::printf("slot_takeover_test: all passed\n");
    return failures == 0 ? 0 : 1;
}