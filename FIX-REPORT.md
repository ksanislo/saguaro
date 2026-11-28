# FIX-REPORT - P124q stage-regrow, review round 1 (REVIEW-RESULT.md at HEAD c7d062f64 -> fixed HEAD 0582a0a28)

Eight findings: 7 TAKEN with code/evidence commits, finding 3 taken within the limits of a CPU-only
harness (stated where it bites). One commit per finding, in review order except that finding 4's code
precedes finding 3's tests (the tests pin it). Every line ref below re-grepped at this tree.

## Finding 1 - BLOCKER, step 3 (the refusal HANG) - TAKEN: commit `c20741fd0`
The refusal path now leaves no device wait pending before it returns the request's error:
- `engines/qfn/include/strata/core/read_backing.hpp:116` - new pure `refusal_leaves_no_wait(refusal,
  device_sick)`: the drain is owed exactly where the fate table keeps the engine alive. Both
  generate.cpp refusal sites drain under it, so header and call sites share one decision (the
  review's "pin the refusal-path-drains call sequence", as far as a CPU test can pin it).
- `engines/qfn/src/program/generate.cpp:17769` (`adm_read`): on a survivable read failure the serve
  thread `pipe_drain()`s (the pump serves the doorbells the in-flight windows wait on), THEN
  `sync_stages()`s the streams the refused read itself launched - both BEFORE the BRE. A failed
  drain/sync is the device: ERR/exit as before (the pump's own ERR line covers the drain fail).
- `engines/qfn/src/program/generate.cpp:18547` (`finish()`): the refused job's still-queued pieces are
  already cancelled by the latch this run itself relies on (`pj->should_stop` reads `failed`, and the
  run reaches `finish` only with the job's `inflight` back at 0 - so nothing of it stays QUEUED); what
  it LAUNCHED is drained with `pipe_drain()` before the BRE. No `sync_stages()` here on purpose: other
  reads' pieces legitimately stand on those streams (noted in the comment).
- Honest limit: no GPU here, so the drain itself is not live-exercised - what IS committed is the
  decision helper + its 5 checks (the drain fires exactly on the survivable branch, never where the
  engine exits) and the two call sites under that one predicate.

## Finding 2 - MEDIUM (the run's failed LEND still exited) - TAKEN: commit `b2b2ccc86`
`engines/qfn/src/program/generate.cpp:18211-18238`: the queued run's failed lend now mirrors
`adm_read`'s lend site - stderr note, every HELD read (the admissions that needed this loan) gets
`BRE <slot> lending the prompt path its slots failed: ...`, its slot is given back (`reading=false`,
ids/checks cleared, ckpt-pool returned) and its `adm_stop_of` pointer is nulled, `cy_held` empties,
and the run goes on; ERR + `return false` only when the CUDA context is poisoned. Reads admitted
after a failed lend fail their own requests downstream (gate refusal per finding-2-of-round-0, or
the next run's BRE here) instead of the engine taking exit 1.
Pair note: the review's "read_refusal/read_failure_fatal on e" cannot be literal here - `lend`'s own
errors ("no chunk of this request fits the slots that can be lent (#2090)", relayout fails) never
match `read_refusal`'s gate words, and `read_failure_fatal(read_refusal(e), false)` would stay fatal
and leave the finding open. The committed pair is `read_failure_fatal(true, device_sick)` - the
failed lend IS the refusal of the reads that needed the loan (the choice the report already made at
`adm_read`'s site and the review adopted); it is written through the helper and pinned by a check.

## Finding 3 - MEDIUM (tests test the helpers, not the change) - TAKEN within the harness: commit `2d55b3fed`
(+5 checks already in `c20741fd0`)
`engines/qfn/src/core/read_backing_test.cpp` now exercises the DECISIONS the generate.cpp change
runs on, with the live/counterexample numbers rather than restating the helpers: 132 checks.
- the drain decision incl. the full equivalence with the fate table (`c20741fd0`);
- the lend-site fate pair (`read_failure_fatal(true, healthy/sick)`) - finding 2's rule;
- finding 4's whole counterexample: `stage_cells_elastic(65000,70000,786432)=201072 >
  (65537,65538)=196610`, `run_far_read` picks by need (order, tie, single), the OLD furthest-read loan
  provably fails the hungrier read's gate (`stage_loan_covers` false) and the need-sized loan covers
  every held read (`2d55b3fed`).
Not taken, stated: the index-wiring of `rses`/`adm_slot_ses`, the BRE+done serve-loop continuation
and the live drain cannot be unit-tested in this CPU-only, header-only harness - the review itself
graded them as its own by-hand checks (its "Checks that passed" section re-derived the same wiring)
and the no-GPU rule bars a live run; that gap is carried, not papered over.

## Finding 4 - LOW (run_far monotonicity not strictly sound) - TAKEN: commit `6a724e108`
The run sizes its ONE loan from the held read with the LARGEST elastic need, not the largest prompt:
`read_backing.hpp:100` `run_far_read(needs)` (pure, tested) and `generate.cpp:18171-18199`, where each
held read's need is computed exactly as its feeding gate will ask it (`Prefill::stage_cells_elastic`
of its OWN slot's session, per stage, max). The review's example now lays out 201,072 (covers both
gates) instead of 196,610 (A starves every run). The multi-stage per-participant residual (a second
stage whose own backing flips the winner) stays covered by the bounded piece-boundary yield - the
same LOW class as before, strictly rarer; the comment and the report (open question 3, now RESOLVED)
say so instead of claiming per-session monotonicity across sessions.

## Finding 5 - LOW (raw peek conflates transient with poisoned) - TAKEN: commit `e2e04c035`
`generate.cpp:2774` `device_poisoned()`: peek, clear via `cudaGetLastError()`, re-peek - a last error
that SURVIVES the clear is sticky (poisoned); one that only stands uncleared (the healed-OOM class
`vram_short` at 2758 clears) is cleared and no longer reads sick. Used at all four P124q sites
(17458, 17761, 18219, 18537 - both lend fails, both read fails). The pre-existing #224 solo `_Exit`
check (22466) is a different, already-correct path and stays.

## Finding 6 - NIT (report refs/hashes drifted) - TAKEN: commit `0582a0a28`
REPORT-p124q-stage-regrow.md: commit names `d72f04e32`/`e5946d15a` (pre-rebase hashes kept in
parentheses), pf_parts pin 9690 -> 9710, `adm_read` `set_session` 17432 -> 17481 (re-grepped;
prefill.cpp:3301 verified exact), the monotonicity sentence rewritten for the max-need rule, open
question 3 marked RESOLVED, and the test line carries this round's 132 checks.

## Finding 7 - INFO (gdb dump at the repo root) - TAKEN: commit `ed54095fb`
`hang-0749-gdb.txt` -> `scratch/hang-0749-gdb.txt` (gitignored, verified `git status` clean); the
report note and the two code comments that cite the dump now name `scratch/hang-0749-gdb.txt`.

## Finding 8 - INFO (cited log never reaches the tree) - TAKEN: commit `9f914be5c`
New `serve/fixtures/mangonel-p124q-refusals.txt` (the P124v2 timeline-fixture pattern): both live
deaths' verbatim lines - engine refusal, server reaction, ERR, `done: 0 tokens ... (error)` - at
163840/165888 and 196608/202050, with a header pointing at the machine-local `ref/` log and the
scratch gdb dump. REPORT's "What was wrong" now cites the committed fixture beside it.

## Verification (this round)
- `cmake --build scratch/p124q-sm75 --target strata` -> saguaro-qfn (sm_75) links, 0 errors;
  generate.cpp only the pre-existing unused-variable warning (now 16277). Re-built at every
  generate.cpp commit and once more at the final tree.
- The module the plan names, run one at a time: `scratch/p124q-sm75/read_backing_test` ->
  `read_backing_test: 132 checks OK`, exit 0 (125 after finding 1, 132 after finding 3). No GPU runs.
- `git diff d72f04e32~1..HEAD -- '*.py'` empty: no driver change, `serve/qfn_engine.py` untouched and
  its extractor input `engines/qfn/serve/server.py` untouched, so no re-extraction was owed.
- Commits: one per finding, each staging only its own files; `git log bdc5130db..HEAD` shows no
  Co-Authored-By / Claude-Session / Assisted-by trailers; scratch artifacts only under `scratch/`.
