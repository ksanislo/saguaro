# REVIEW-RESULT-experts-tier-review-143

VERDICT: MERGE-WITH-NITS

Diff reviewed: `git diff 0850f77da94fd6f08b58870b91afb140ca44a5aa..HEAD` (2 commits: 8f20e7469d the step-6 test
fix, c0c5cf2b2e the report), against PLAN-experts-tier-review-143.md and REPORT-experts-tier-review-143.md.
Read-only review; the only file written is this one. The code change is a single CPU test file; the report is the
review deliverable. No correctness bug in the change; the nits are citation defects in the report.

## Plan conformance

Every numbered item the PLAN requires, and its state (commit named where the plan asked for a commit):

| PLAN item | Status |
|---|---|
| 1. QFN uses moved copies now - prove behaviour unchanged, hunk by hunk | done - REPORT section 1; re-verified here: `runtime/experts/include/saguaro/experts/reader_fence.hpp` differs from the pre-move QFN copy (192874ebea^) only in the header comment, the namespace (`strata::core` to `saguaro::experts`) and two reworded comments - every statement identical (diffed the whole files) |
| 2. The store and the SSD tier - the listed hazards | done - REPORT section 2; spot re-verified: `busy()` runs every mutator call on the main thread (source_test.cpp:547-556), so the test exercises reader-beside-give-way, not mutator-beside-mutator |
| 3. The two new Placement fields - both 0 nothing changes; set, every byte booked once | done - REPORT section 3 |
| 4. `SAGUARO_NC_EXPERT_TIER` off is today's path exactly | done - REPORT section 4; re-verified: the tier path is gated by `expert_tier_on()` (nc_experts.cpp:391), the old in-memory copies run when `!tier` (:397), `build()` resets `tier_` (:258) |
| 5. The named gaps - which must close before a family uses it by default | done - REPORT section 5 (the Ledger and the free-RAM check must close; the refill may stay open) |
| 6. `source_test.cpp` gives each run its own folder below EXPERTS_TEST_DIR and removes it; commit that | done - commit 8f20e7469d; verified here (rebuilt from HEAD, ran it, ran two copies at once) |
| 7. The Inkling flake at source_test.cpp:496 - closed by 50410ff7fd / 0850f77da9, or a torn read | done - REPORT "Step 7"; re-verified: 40b280829f:496 is the cited `CHECK(g.noted(...)==s.ram().bytes())`; `give_way` now opens with `free_left()` (ram_store.cpp:243) and `take_back` gained the re-serve-`leaving` loop (:278-288) |

No item is left undone or put off by the coder; the one code item (6) is committed and re-run here.

Rules checked: none touched - there is no `plans/arch-next/SPEC-saguaro.md` in this tree and the diff is a
test-folder isolation fix that touches no SPEC rule; `ref/RULES.md` (binding per the plan) is conformed to:
commit-per-piece and no-push observed (8f20e7469d, c0c5cf2b2e, nothing pushed), and the switch-OFF /
bit-identical rule holds for the feature the report reviews (item 4).

## Verification run here (CPU only - no GPU, no engine, no card)

- `experts_source_test` rebuilt from HEAD (scratch/build, RelWithDebInfo, g++ 14.2.0): **904 checks, 0 failed** -
  matches the report.
- Step 6, two copies at once from the one build: both **904 checks, 0 failed**, and the parent
  `experts_source_test_files` folder is left empty afterwards (each run removes only its own `run-<ns>-<n>`
  folder). Before this commit two side-by-side runs shared one folder and destroyed each other's files; the fix
  is what makes that safe, and it holds.
- CUDA: the only code file in the diff is `runtime/experts/tests/source_test.cpp`, a plain CPU executable
  (CMakeLists.txt:1084-1089, "No GPU", no `.cu` source, no CUDA link). No CUDA target is touched by the change,
  so there is nothing to build. Stated, not deferred.
- HIP: `source_test.cpp` has no HIP part (a host C++ test; the target compiles no HIP source). No HIP check is
  needed for the changed file, stated as required. The branch's engine files were syntax-checked in the branch's
  own report and are not in this diff.
- GPU tests left to the manager (none run here, per the no-GPU rule): the report's "Left to the manager" list -
  the five per-family card checks, and the `SAGUARO_NC_EXPERT_TIER` 0-vs-1 A/B with clocks locked.

## Findings

No correctness bug in the change under review. The step-6 fix is correct and the test passes. The nits are in the
report's citations, not in any code; they should be corrected before anyone acts on the report's fault list.

### Nits (report citations)

1. **REPORT fault 1's line numbers do not exist.** It cites `reader_fence.hpp:449-453` (`tls()`), `:375-394`
   (`enter()`) and `:442-444` (`~ThreadState`), but that file runs to line 305 (it was 304 at the move and before
   it, so no version carries those lines). The substance is right - I confirmed the mechanism against the code:
   `tls()` binds `ts.fence = &global()` (reader_fence.hpp:253-257), `enter()` draws the slot from `this` fence's
   free list (`acquire_slot()`, :179-198 with :259-265), and `~ThreadState` retires the slot to `ts.fence`, i.e.
   `global()` (:246-248) - so a slot drawn from a per-store fence is retired into global's free list, which still
   holds it, and can be handed to two threads. Correct cites: `tls()` :253-257, `enter()` :179-198, `~ThreadState`
   :246-248. Latency of the fault also confirmed: the only non-test `enter()` call is
   `reader_fence::global().enter()` (engines/qfn/include/saguaro_qfn/core/expert_source.hpp:945), and
   `TieredSource` guards readers with `hold_async()` (source.cpp:111,175), which never touches the slot table.
2. **REPORT fault 1's suggested one-line fix is incomplete as written.** `enter()` calls `tls()` first, which
   already sets `ts.fence = &global()`, so the proposed `if (ts.fence == nullptr) ts.fence = this;` would never
   fire; the fix must also drop (or bypass) `tls()`'s global binding so the thread state binds to the fence the
   slot came from. The report's "plus a test that enters a second ReaderFence instance" would catch this, but the
   one-liner alone does not fix it.
3. **REPORT fault 4's cite stops short.** It cites `expert_source.cpp:2763-2769`; the guard it describes,
   `if (handles.empty()) return false;`, is at :2771 (the Linux `pdirect_` selection is the cited :2769). Minor.

### The report's findings, re-checked against the tree (the feature, not this diff)

- Fault 1 (latent slot-table corruption): substance CONFIRMED, and latent confirmed (nit 1). Not fixed here -
  correct for a review job; it wants its own commit and test, as the report says.
- Fault 2 (`take_back` reads `Place::key` outside `mu_`, ram_store.cpp:299-301, against `replace`'s rename at
  :213-214): CONFIRMED, and its cites are right. Latent: `busy()` calls `give_way`/`replace`/`take_back` only
  from the main thread (source_test.cpp:547-556), so no current user races two mutators at once.
- Fault 3 (`put()` competes for read-cache slots `expert_file_slots()` does not count): cites correct
  (nc_place.hpp:1122 `2 * (lane_threads() + 1)`; nc_experts.cpp:422-424 cache sizing and
  `OsHostMem(nullptr, nullptr, nullptr)`); a latency item, and the mapping fallback keeps it minor.
- Fault 4 (`read_direct` empty-handle guard, the one intended behaviour change of the move): CONFIRMED at
  expert_source.cpp:2771.

## The brief's other checks

- Behaviour with the feature OFF: the diff touches no feature code; the feature's off-path is bit-identical (plan
  item 4, re-verified above).
- Locks: the diff adds none; the report's step-2 lock walk holds - the fence's `slot_mu_`/`async_mu_` and the
  store's `mu_` are each taken one at a time, no nested acquire of a non-reentrant lock.
- Threads and stdout interleaving: the diff adds no threads and changes no `printf`; the test's output lines are
  unchanged.
- Generated file: `serve/qfn_engine.py` is not in the diff (and is edited directly since 12-05, its generator
  gone), so the source-plus-generator rule is not engaged.
- Tests really exercise the change: yes - `experts_source_test` runs and passes, and two concurrent copies
  confirm the step-6 isolation.
- No paths outside the repo: the change builds its folder from `EXPERTS_TEST_DIR`, which CMake sets inside the
  build tree (CMakeLists.txt:1087), inside the worktree; nothing points outside it.
- No secrets: none in the diff.
- D-069: no decision by a card's product name anywhere in the diff or the report.
- No test was turned from answered to refused/fails and no assertion was weakened: the step-6 change only renames
  the run's folder; every `CHECK` is untouched and the count is unchanged (904).