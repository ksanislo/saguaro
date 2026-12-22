VERDICT: FIX-FIRST

# REVIEW-RESULT - batch-slots-regrow (re-review after the FIX-FIRST pass)

Review of `git diff 44f97cb49..HEAD` (the four code commits f44f02b20, 27baa2df8, f7fb9dae9, ded0a1695, the report
0b34b302a, the previous review 1eb293d5c, the FIX-FIRST pass 5bcead57f, 0ca5a3de6, 4bff2d31f, 410ab48ac and its
report 74b41be74) against PLAN-batch-slots-regrow.md, REPORT-batch-slots-regrow.md and FIX-REPORT.md. Every plan
item is done (conformance table below) and every mandatory gate passes here, re-run by this review (no card
touched): HIP syntax check 101/101 + 82/82 clean for gfx1201 rc 0; the CUDA 13.1 sm_75 build rc 0 with 0 errors and
`saguaro-qfn` relinked (117,773,576 bytes) with the branch's own translation units force-recompiled; the plan's
gpu::fake test slot_regrow_test 30 checks 0 fails, ctest rc 0; py_compile clean on both driver files. Logs under
scratch/review2/.

The verdict is FIX-FIRST on ONE new correctness bug, introduced by the FIX-FIRST pass's own finding-1 fix
(commit 5bcead57f): the re-callable `init_slots` now frees the OLD commit staging and arena BEFORE the new ones
are allocated, so when the re-call's allocation fails - under exactly the memory pressure this feature targets -
the verifier is left with a null staging, a null arena and an emptied `slot_sp_` while `slots_` still holds the
old, valid session list, and the next batch window segfaults. The fix is small and local (allocate-before-free,
keep `slot_sp_` until the allocation succeeds), it is the coder's to make, and it is not a manager action, a
missing tool or a scope decision - so no BLOCKED.md. The previous review's three findings are each verified fixed
in code (below); finding 1's fix mechanism is otherwise sound.

## Finding

### MEDIUM (crash on the error path) - a failed re-call of init_slots frees the batch buffers before re-allocating them, leaving the verifier unsafe to serve (verify.cpp)

The FIX-FIRST fix for the previous review's finding 1 (commit 5bcead57f) added a re-call block to
`Verifier::init_slots` that, on a re-call (`h_commitb_ != nullptr && !released_`, engines/qfn/src/core/verify.cpp:4527),
settles the stream, destroys the batch graph pairs (`exec_bm_`/`commit_bm_`/`bm_used_`, 4530-4536), frees the OLD
pinned staging (`host_free_guarded(h_commitb_)`, 4537-4539) and the OLD arena (`cudaFree(arena_b_)`, 4540-4543),
and resets all five pointers to null. The new staging and arena are then allocated AFTER the free:

- `mapped(...)` at verify.cpp:4566 - on failure it returns false at 4567-4568 with `h_commitb_`/`m_commitb_` still
  null (a failed `alloc_locked`/`numa_host_alloc` installs no pointer - pin_budget.hpp:80-86, 197-213);
- `routed_cudaMalloc` for the arena at verify.cpp:4571 - on failure it returns false at 4572-4573 with
  `arena_b_`/`commitb_`/`tail_snap_b_` null;
- and `kept_sp.swap(slot_sp_)` at verify.cpp:4551 has already EMPTIED `slot_sp_` - `kept_sp` is a local, destroyed
  at the return, so the kept sampling figures are lost too.

`slots_ = slots` runs only on success (verify.cpp:4578), so on failure the verifier keeps the OLD, still-valid
session list - and the place hook's `undo()` (generate.cpp:17700-17703) restores the session vectors but nothing
of the verifier. The book keeps the debt and backs off `retry_s` (slot_regrow.hpp `step`), so for the whole retry
window (10 s, and the engine is under pressure precisely then) the serve loop keeps running batch windows over
the OLD slots against this broken verifier:

- `stage_batch` passes its checks (`batch_rows_error` validates against the old `slots_`, verify.cpp:4933) and
  then writes the commit record at verify.cpp:5050 (`int32_t* c = h_commitb_ + rows[first]*CB; c[0] = n;`) - a
  write through null, SIGSEGV (or, when `mapped` succeeded and only the arena failed, the capture at 4657 reads
  null `commitb_`/`m_commitb_` and `spec_spans` reads null `tail_snap_b_`, verify.cpp:5419-5473);
- `sample_rows` indexes the emptied vector at verify.cpp:5130/5200/5266 (`slot_sp_[(size_t) b]`, no bounds check -
  contrast the bounds-checked `slot_bias_`/`slot_hist_` reads beside it): undefined behaviour.

This breaks the branch's own design promise - "a failed attempt leaves the engine exactly as it was"
(generate.cpp place-hook comment; slot_regrow.hpp `place` hook contract; FIX-REPORT's guard discussion) - and it
is NEW: before commit 5bcead57f the re-call never freed, so a failed allocation left the OLD staging/arena
allocated and valid (the leak the review had folded into the fix) with `slots_` and `slot_sp_` untouched, and a
window during the retry ran consistently against the old buffers. The consequence here is worse than the incident
the branch fixes: a serving engine segfaults under the very pressure the feature exists for (the phase-1 carves
succeed on a partially-freed card, then the small arena/staging allocation fails while the card is still tight).

The fix is local: allocate the new staging and arena into locals FIRST; only on success settle the stream,
destroy the batch graph pairs, free the old buffers and install the new ones (and move `kept_sp.swap(slot_sp_)`
after the allocations, or swap it back on failure). On any failure the verifier keeps its old, working state and
the book's retry is honest. The dwin_ guard (4471-4475), the `released_` skip (4527) and the idempotence of the
free block (`h_commitb_ != nullptr`) all stay correct under that reordering.

### Nits (non-blocking)

1. The still-short warning (slot_regrow.hpp `step`, warn hook) says "while the memory is held" - but a
   gate-blocked attempt (`regrow_ok` false because an admission read is beside the slots, generate.cpp:17614,
   24366-24372) also returns -1 and warns with that text. The behaviour (back off, retry, never refuse) is right;
   the text just misnames the cause when a read, not the memory, is the blocker. One field or one line in the
   hook would tell them apart; not worth a cycle on its own.
2. Grouped mode and window-clamped loads book no debt (generate.cpp:17803-17804 `!grouped && !window_clamped`;
   the REPORT's open questions 1-2, documented, and `regrow_ok`'s `grouped` check at 24367 is belt-and-braces).
   The plan does not name grouped mode and the REPORT says the incident was ungrouped; ref/prod-1slot-20261220.log
   carries the six shortfall lines but not the command line, so grouped-ness is not provable from the worktree.
   If the manager's production run was grouped, this fix does nothing there - worth one look at the full prod log
   or the process cmdline before the branch is credited with closing the incident. Scope decision, not a coder fix.
3. No CPU test exercises the driver's `_grow_slots` directly (serve/qfn_engine.py:1420-1441; the shared server's
   `_slots_grow`, serve/server.py:12347-12355): the plan's own test requirement is the gpu::fake book test (done,
   passing) and the driver growth is list-extension + `slot_cv.notify_all()` under the lock, the room waiters'
   live `range(self.batch)` re-check (serve/qfn_engine.py:2757, 2770) picking the new slots up - reviewed correct.
   The manager's card item 5 (the driver's room wait, both paths) covers it end to end.

## The FIX-FIRST pass's findings - each verified fixed in code

- **Finding 1 (stale batch graphs, verify.cpp)** - fixed by 5bcead57f, mechanism verified: the re-call settles
  `cs_` first (4528 - the commit graph, `commit_done_` and the watch path all ride `cs_`, so queued commits are
  waited out), destroys only the batch pairs keyed by the unchanged `bkey` (4530-4536; the single-window graphs
  bake the sessions' own host bases, which a re-call does not move, and `host_epoch_` stays valid for them),
  frees the old staging/arena (4537-4543), and the next window re-captures - `capture_batch`/`capture_commit_batch`
  find the key missing (verify.cpp:4585, 4977-4978) and `commit_deferred` re-captures a missing commit graph
  (verify.cpp:5651-5653). The new `dwin_` guard (4471-4475) is correct: `dwin_` entries are erased when the
  deferred window commits or is accepted (verify.cpp:5535, 5711), so it blocks only a genuinely pending one, and
  it sits before any mutation. The `released_` skip and the `h_commitb_ != nullptr` idempotence are right. The
  error-path regression above is the only defect this fix introduces.
- **Finding 2 (sampling wiped, verify.cpp)** - fixed by 0ca5a3de6: `slot_sp_` is preserved across the re-call
  exactly as `slot_bias_` is - swapped out at 4550-4551, kept figures copied back for the slots already there on
  both the Metal (4556-4557) and the CUDA/HIP (4580-4581) paths, new slots at the verifier's default. First-init
  behaviour byte-unchanged (nothing kept). (The error path that loses the kept figures is the finding above.)
- **Finding 3 (TurnHold dir dropped, generate.cpp)** - fixed by 4bff2d31f: the place hook wires
  `turn_slot[(size_t) slot].dir = sdir.get()` right after the table grows (generate.cpp:17770-17776); `sdir` is
  in scope (captured by reference) and null `sdir` leaves the hold's dir null, exactly as the setup wiring does.
  `turn_slot` grows only at this one site, so no other wiring is owed.
- **Nits** - the old host-mapping leak is closed by the finding-1 fix (4537-4539, `host_free_guarded` - the pair
  `mapped()` allocates through and ~Verifier frees through, verify.cpp:784); the report's warning claim is made
  precise (REPORT check 3, 410ab48ac) and open question 5 marked superseded - this review's force-recompile
  re-confirms exactly the three claimed pre-existing verify.cpp unused-variable warnings (1478, 1485, 4229 - all
  in `record_window`/`raise_flag`, untouched by this branch; byte-identical in base) and none in generate.cpp.

## What is right, checked

- **Feature OFF / everything-fits is byte-unchanged**: `note_load` books nothing unless `placed >= 1 && wanted >
  placed` (slot_regrow.hpp), `step` is a no-op when the book is empty, the place hook never runs without a debt,
  no `INFO batch_slots` line is said, and the driver grows only when `batch_slots` outgrows `self.batch`
  (serve/qfn_engine.py:1500-1504, serve/server.py:12353-12355). `init_slots`' FIRST-call path is behaviour-
  identical: `kept_bias`/`kept_rows`/`kept_sp` are empty, the free block is skipped (`h_commitb_ == nullptr`),
  the store loops and the `slot_sp_` assign reduce to the old lines. The test's scenario C pins it.
- **Locks, threads, stdout**: `SlotRegrow` is lock-free and driven only from the serve thread (`note_load` at the
  load region, `note_freed` in the pressure drain beside `Broker::regrow()` - generate.cpp:17850-17854, `step`
  from the park tick - 24084); the two late hooks are set (24366/24373) before the first `park_tick()` call
  (first call site 24901), so the gate is never consulted empty; the `regrow_ok` gate is the engine's own
  `slot_waits`-shape predicate (20818-20821) and the serve thread launches the reads, so a clean gate means no
  resize races one. `log_line`/`warn` are one `fprintf(stderr)` + `fflush` each; the driver's carrier is
  `protocol_printf` - one `write(2)` per line (strata/platform/protocol_out.hpp:7, 109); the driver's grow line
  is one `print(..., flush=True)` outside the `slot_cv` lock (serve/qfn_engine.py:1440-1441). `_grow_slots`
  grows the five slot lists IN PLACE under `slot_cv` (the pump's captures hold those very lists) and the room
  waiters re-check `range(self.batch)` live under the same condition (2757, 2770) - no orphaned list, no lost
  wake. `_VlenLines.__init__`'s new `grow_cb` is optional - the one construction site passes it, any other user
  keeps working.
- **The generated-file rule does not bite here**: `serve/qfn_engine.py` IS the driver's source - its header says
  "This file is the source: edit it directly" - and neither `engines/qfn/serve/server.py` nor
  `tools/saguaro/extract_qfn_engine.py` exists in this tree (the REPORT's brief note is accurate; the task-brief
  naming those paths does not apply to this worktree). `serve/server.py` is the shared server's source. Both
  edited files are sources; py_compile clean.
- **The test exercises the change on the card's own figures**: the load and the place hook both carve with
  `gpu::fake`'s `malloc_device` and the foreign grab counts against the card (`live_device_bytes`), so "starts
  short" and "frees later" are real card figures; the placed-late line is asserted verbatim ("--batch: slot 4
  placed late: 5 of 16" ... "slot 15 placed late: 16 of 16"), one-slot-per-step is asserted, the waiting request
  is served on the first LATE slot through the busy-vector room gate, the periodic fallback runs with NO event,
  and the fits-at-load and batch-off shapes say nothing. 30 checks, 0 fails (re-run here: direct binary and
  `ctest -R ^slot_regrow_test$`, rc 0 both, cards hidden, TMPDIR under scratch/).
- **No test was weakened or turned from answered to refused** - the only test change is the new file.
- **No paths outside the repo, no secrets** in the diff; the CMake addition follows the `slot_fit_pair_test`
  pattern (CMakeLists.txt:592-603).

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | Read how 1.4's memory runtime (runtime/mem, the P3 ledger) and the QFN slot-session code allocate first | done (f44f02b20 - the book's header maps the runtime's CLEAR event face and the serve loop's pace; the REPORT answers the ask in full) |
| 2 | Port QFN's own design, say where it has none | done (f44f02b20 - slot_regrow.hpp's header says plainly QFN has NO late-placement design to port and this book is the first; the REPORT repeats it) |
| 3 | Slots that did not fit at load are owed, not dropped; retry when the memory frees (on the runtime's free/give-back events where 1.4 has them; a periodic retry otherwise, e.g. every 10 s while short) | done (f44f02b20 the book - `note_freed` rides the pressure CLEAR, `retry_s` 10 s fallback; f7fb9dae9 the wiring - generate.cpp:17804 `note_load`, 17853 `note_freed`, 24084 `step` on the park tick; test scenarios A and B) |
| 4 | One slot session per card at a time | done (f44f02b20 - `step` places at most one per call, the next owed slot due at the next step; the test asserts one-per-step and the table growing with it) |
| 5 | Log each one placed ("--batch: slot N placed late: 16 of 16") | done (f44f02b20 - the line verbatim in `step`; f7fb9dae9 - the engine's `log_line` hook prefixes "saguaro serve: " and writes where the load's lines go; the test asserts the exact lines) |
| 6 | Never refuse or stop over it (D-041/D-044: warn and go on) | done (f44f02b20 - the book never refuses, failure keeps the debt and warns once per episode; f7fb9dae9 - a gate-blocked attempt retries, a clamped/grouped load books nothing; ded0a1695 - the driver's answer is one line and the waiters wake) |
| 7 | Tests: gpu::fake card that starts short and frees later -> all slots placed, a request served on a late slot; no change when everything fits at load | done (27baa2df8 - slot_regrow_test scenarios A/B/C; re-run by this review: 30 checks 0 fails, ctest rc 0) |
| 8 | CUDA build + CPU tests, no card | done (re-run by this review: CUDA 13.1 sm_75 configure, full ninja rc 0, 0 errors, `saguaro-qfn` relinked 117,773,576 bytes, the branch's translation units force-recompiled with exactly the three claimed pre-existing warnings; HIP syntax check 101/101 + 82/82 rc 0; slot_regrow_test CPU-only; no GPU binary run, no card touched) |
| 9 | Commits on the local branch (the push is the manager's, per the brief) | done (eleven commits on saguaro/q1-batch-slots-regrow, f44f02b20 through 74b41be74; nothing pushed, as the brief directs) |
| 10 | The previous review's FIX-FIRST findings 1-3 and its two nits (binding via the brief's plan-conformance rule) | done (5bcead57f, 0ca5a3de6, 4bff2d31f, 410ab48ac - each verified fixed in code above; finding 1's fix introduces the one new error-path finding, which is what this review is FIX-FIRST on) |

Rules checked: D-041, D-044 (warn and go on; never refuse or stop over the shortfall - the book never refuses, a
failed or gate-blocked attempt keeps the debt and retries, the driver grows and wakes without a refusal), D-008
(K/V first, then experts - `note_freed` rides beside `Broker::regrow()` in the CLEAR branch, generate.cpp:17850-17854,
the give order untouched). plans/arch-next/SPEC-saguaro.md is not in this worktree (no plans/ directory); the ids
are the ones the PLAN and REPORT name, as the previous review recorded.

## Left to the manager's cards (no card here)

The REPORT's five stand (the late budget add against an open expert cache; `init_slots` re-init under a live
serve with a biased request; the gate under continuous load; the MTP drafter's late bind; the driver's room wait
end to end, both INFO paths), and FIX-REPORT's four stand (the stale-graph re-capture after a grow; the sampling
kept across a grow; the late slot's turn save landed; the deferred-window guard under spec-pipe load). This review
adds one for the finding above, once it is fixed:

- **The failed re-call's retry window**: with the allocate-before-free fix in, a late placement whose staging or
  arena allocation fails (the card still tight after the phase-1 carves) must leave the verifier's OLD staging,
  arena, `slots_` and `slot_sp_` intact - batch windows over the old slots keep answering through the whole retry
  window (no fault, no sampling flip), and the next attempt places once the memory is there. An ASan pass on the
  re-call path, if the manager has one, would pin the free.