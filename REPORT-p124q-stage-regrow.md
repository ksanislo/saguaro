# P124q - report: a growing conversation's read refused by the staging gate ended the engine (1.2.4 blocker)

Branch `saguaro/q1-p124q-stage-regrow`, two commits per the plan's two defects.

## What was wrong (from ref/mangonel-refusals.txt, machine-local; the cited lines are kept in the tree as
serve/fixtures/mangonel-p124q-refusals.txt - review round 1, Info 8)

Both deaths are slot admissions (`saguaro batch: slot N: the prompt read failed: prefill: the K/V
staging and the backed context hold 163840 cells, the chunk reaches 165888 (its loan was laid out
for a shorter read)`; the second 196608 / 202050), each followed by `ERR ...` and `exit code 1`.

- **Defect 1 (the refusal itself).** P124e round 8 sizes an elastic staging loan from what the
  conversation is BACKED for (`stage_cells_elastic`), and prefill's gate (`run_impl`,
  prefill.cpp:3301) checks the session the read RUNS ON. The lend side, though, asked its coverage
  question of `pf_parts[].ses` - the MAIN session fixed at construction (generate.cpp:9710, re-grepped).
  Beside the slots (`SAGUARO_SLOT_ADMIT`) the prompt path reads into the slot's own `SessionState`
  (`adm_read`'s `set_session`, generate.cpp:17481, re-grepped), which the admission's fit (`slot_fit(b, n+1)`
  in `adm_prepare`) has just backed past the chunk - the log's "the host copy backs 176128 cells".
  Sized from the idle main session's backing instead, the stale loan (163840 = 32768-backed + one
  step) still "covered" the 165888-cell turn, `lend` kept it (`want <= lent_chunk && stage_covers`)
  and prefill's gate - reading the slot's session - refused the chunk. So for a continued
  conversation `reach` (n, the whole prompt) was right, but the BACKED figure it was paired with
  came from the wrong conversation, and the regrow never happened.
- **Defect 2 (the exit).** `adm_read` answered a failed read with `BRE` (already the server's
  request error) + `ERR` + `AdmEnd::fatal`, and the queued path's `finish()` with `BRE` + `ERR` +
  `return false`; either ends `adm_run` -> `return 1` -> exit code 1. Nothing mapped the refusal
  back to "just this request".

## What changed

### Commit 1 `d72f04e32` - defect 1: the coverage decision per read session (pre-rebase hash `3d353f265`)
- `engines/qfn/include/strata/core/read_backing.hpp`: new pure `stage_loan_covers(have, need, full)`
  (nothing staged: covered; `need` 0 - reach off / `SAGUARO_STAGE_REACH=0` - only a whole-context
  loan covers).
- `engines/qfn/src/program/generate.cpp`: `stage_covers`, `lend`, `adm_lend_covers` and
  `lent_reaches` take the read's session per participant (index-aligned with `pf_parts`: beside the
  slots the slot's own `bslot_ss[k][slot]`, null entries / null list: the main session, exactly
  today's solo behavior). The `cells` a relayout lays out is sized from the read's session too.
  - `adm_read` builds the slot's per-stage session vector and passes it to the coverage test and
    the lend, so a continued turn relays the loan out (grow first) instead of reaching the refusal.
  - the `adm_multi_run` (queued reads / SAGUARO_READ_YIELD) run sizes the loan from the held read's
    session. As first committed it picked the read that reaches FURTHEST, arguing the need is
    monotonic in the reach - true per session only (review finding 4): a slot grown ahead by its
    previous turn can need more than a furthest, freshly-backed one. The review-fix round
    (`run_far_read`) sizes from the LARGEST elastic need instead; the per-job feeding gates
    (`lent_reaches(j.n)`) ask each read's own slot (precomputed `adm_slot_ses` table), and a read
    set up past the loan still yields the run for the next lend, as the comment already promised.
  - the solo path's lend (reach = piece end, `p.ses` = the session it reads) is unchanged.
- `engines/qfn/src/core/read_backing_test.cpp` (+9 checks): the two live refusals' exact numbers -
  first loan from 32768 / 65536-cell backing == 163840 / 196608; asked of the OTHER (idle)
  conversation the stale loan "covers" (the defect's shape), asked of the conversation being read
  it does not (so it relays out); the regrown loan and the backing hold the chunk (gate passes);
  for every turn position to the context, a loan laid out for a backed-ahead read always covers it.

### Commit 2 `e5946d15a` - defect 2: a refusal fails its request, the engine goes on (pre-rebase hash `c631b0d13`)
- `engines/qfn/include/strata/core/read_backing.hpp`: `read_refusal(e)` (the staging / backed
  gate's own words) and `read_failure_fatal(refusal, device_sick)` (fatal only for a poisoned CUDA
  context or a non-refusal failure), plus `<string>`.
- `engines/qfn/src/program/generate.cpp`:
  - `adm_read`'s failed read: `BRE` + decision - on a refusal with a healthy card the slot is
    dropped and `AdmEnd::done` returns (loan given back as after a cancel, serve loop reads its
    next line); `ERR` + fatal only per `read_failure_fatal`.
  - the queued path's `finish()`: same shape (`BRE`, `return !fatal`).
  - `adm_read`'s failed LEND: `BRE lending the prompt path its slots failed: ...` + `end_slot()` +
    done, ERR + fatal only with a sticky CUDA error.
  - No `ERR` is printed on the survivable paths (see open question 1).
- `read_backing_test.cpp` (+9 checks): the live refusal line and the read loop's matching refusals
  classify as refusals; an upload failure and a device fault do not; the fate table pins
  refused+healthy -> request error, poisoned -> engine ends (refusal words or not), unknown ->
  fatal stays fatal.
- No Python changes: the server already fails the request at `BRE` (`_admission_wait` ->
  `engine_refusal`) and only `ERR verify: ...` prefixes kill the pump. `tools/saguaro/extract_qfn_engine.py`
  re-run: `serve/qfn_engine.py` byte-identical (confirmed no drift).

## Files
- engines/qfn/include/strata/core/read_backing.hpp
- engines/qfn/src/program/generate.cpp
- engines/qfn/src/core/read_backing_test.cpp

## Build and tests
- NEW build dir `scratch/p124q-sm75`:
  `cmake -S engines/qfn -B scratch/p124q-sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DSTRATA_BUILD_CONVERSATION_TESTS=ON`
  (the last flag is what registers the header-only CPU tests incl. read_backing_test).
- `ninja strata` (sm_75): links `saguaro-qfn` clean; the only warnings are pre-existing unused-
  variable ones in untouched code (generate.cpp:16247, layer.cpp, verify.cpp).
- Tests run (the module the plan names, one at a time): `scratch/p124q-sm75/read_backing_test` -
  111 checks OK at commit 1, **120 checks OK** at the reviewed HEAD; the review-fix round takes it to
  **132 checks OK** (drain decision, run_far counterexample, lend-site fate pair - see FIX-REPORT.md).
  No GPU runs.

## Open questions
1. The plan says the refusal must give "an ERR to the server". On the batch protocol the request's
   error is the `BRE <slot> <why>` line (the server raises it as `engine_refusal`), and that is
   what survives; a bare `ERR` stays on the control stream, where the pump only logs it but the
   NEXT control-lines request waiting for its DONE would read it as its own answer - so the
   survivable paths print no ERR (the stderr note still names the failure). If the plan's wording
   wants the literal ERR, the Python pump would need to attribute ERR lines per request first.
2. The solo (control-lines) read path is unchanged: its `run()` loop already cuts pieces at the
   staged/backed end and its capacity words ("... (out of memory: ...)") are already rescued by
   `vram_short` (request fails with DONE `vram`, engine goes on); after commit 1 its pieces never
   pass the staging, so prefill's segment gate cannot fire there. A dedicated DONE refusal tag
   (instead of `vram`) would need a protocol addition on the server side.
3. RESOLVED in the review-fix round (review finding 4 took it): the monotonicity argument held per
   session only, so the queued-reads run now sizes its one loan from the MAX of the held reads'
   elastic needs (`run_far_read`, the report's own former open-question wording made the rule); a
   per-stage participant whose own backing dominates is still covered by the piece-boundary yield,
   bounded, and the decision is pinned by tests - still not GPU-exercised.
4. `SAGUARO_STAGE_HEADROOM=0` / `SAGUARO_STAGE_REACH=0` keep their meaning: the reach/env clamp
   stays in `Prefill::stage_cells_elastic`, and `stage_loan_covers` receives the already-clamped
   `need`.
5. A `hang-0749-gdb.txt` appeared in the worktree mid-session (an external gdb dump, not from this
   work); untracked, and now kept under `scratch/` (gitignored) so no later `git add` can sweep an
   718-line gdb dump with full paths and PIDs into the tree (review round 1, Info 7).
