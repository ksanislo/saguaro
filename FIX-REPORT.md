# FIX-REPORT - G10 review (REVIEW-RESULT.md) fixes, one commit per finding

Branch `saguaro/q1-g10-qfn-batch-keep`, fixes on top of `7d42191f9`.
Verdict handled: FIX-FIRST (finding 1) plus every nit that was cheap.

| # | finding | what changed (commit) |
|---|---------|------------------------|
| 1 | CRITICAL - the mid-run cancel keeps at `j.at`, but the stopped run's committed chunks left the slot's recurrent session state PAST `j.at` -> the next BGEN double-folds | **Fixed** in `engines/qfn/src/program/generate.cpp` (870dc9960). In the `!read_ok && adm_stop` branch of `adm_read`, after the drain + stage sync, the deepest checkpoint at or below `j.at` - from the slot's own `sl.checks`, the read's `j.grid_ck`, `j.msg_ck`, `j.turn_ck`; text-only, whole (`stage_parts.size() == stages.size()`), and prefix-matching THIS prompt - is restored back into the slot's sessions on every stage (the solo path's P124b, same per-stage `OnDevice` + `checkpoint_restore` loop the read's own start uses), and `keep_stopped_read` now keeps at *that checkpoint's* position, not `j.at`. No candidate, or a restore that fails -> keep nothing (`end_slot()`, plain `BRA 0 cancel`), which is the review's "refuse unless provably at j.at" alternative. The stderr keep line prints the kept figure, not `j.at`; the branch's comment and `keep_stopped_read`'s contract comment (caller must have brought the sessions back to exactly `kept`) now say what actually happens. Checkpoints deeper than the landing point are not carried (the caller's `<= kept` filter): the keep never claims more than the restored position. The other three keep sites were left as the review found them (position-consistent). |
| 2 | MEDIUM - queued-phase release blocks up to 2 s and touches wrap-spill state with the feature OFF | **Fixed** in `engines/qfn/serve/server.py` (e65493d88, regenerated `serve/qfn_engine.py`). The `queued` finally's `stream = list(prompt)` and the `sync_s = 2.0` both ride on `self.slot_keepread` now: without the INFO word the code is byte-for-byte the old behaviour (`stream=None`, `sync_s=0.0` -> return at once, fall back to the background wait). With the gate off, the `spill is not None and stream` spill block can never fire for a queued cancel either, so the "wrap spill: waited ... BDONE" line, the `slot_kept` refresh and `self._next_pass.spill = []` stay exactly as before on non-G10 engines; with the word on they keep the step-2 shape (`spill = []` = "nothing ran past the stop", consistent with the keep). |
| 3 | LOW - the driver's continue-line figure is optimistic and never corrected | **Fixed** in `engines/qfn/serve/server.py` (a14c5855d, regenerated). Where the batch path learns the engine's real figure - `BRA <slot> 1 reused=R` through `_admission_wait` - `generate_batched` now sets `self.reused = adm["figures"]["reused"]` next to `self.last = adm["figures"]`. A kept slot reclaimed or a prompt re-read from 0 therefore logs the honest number (0) in `Service._sliced`'s P124b line instead of the stale booking. (Old-school BADM admissions carry no reused= line; their figure only arrives at BDONE, after the continue line has been consumed - left as is, same as before G10.) |
| 4 | LOW / card question - `slot_keepread=1` said by every `--batch` engine | **Fixed the conservative way** in `engines/qfn/src/program/generate.cpp` (d442f0169): the word now rides with `slot_admit` (`" slot_admit=1 slot_keepread=1"` as one emission) - it describes the slot-admit machine's keep, and the comment says why the old-school read (#1620's main-session keep, a shape the driver's slot bookkeeping does not follow) does not advertise: those reads are not cut, exactly as before G10. This takes the review's second option; the card's old-school slot-bookkeeping watch (REPORT card test 2) stays relevant for the #1620 path itself. |
| 5 | NIT - stale commit hash in the report | **Fixed** in `REPORT-g10-qfn-batch-keep.md` (cf453c2cd): step 1 cites `b6c8946d1`, the step-1 commit actually in the diff range (the `3aaf14378` object was a pre-rebase leftover). |
| 6 | NITs - `sl.img = r.img` "dead"; keep-failure checkpoints freed without `ckpt_pool.give` | **Fixed, with one correction to the nit** (537552230). (a) The pool: `keep_stopped_read` gives the moved-in `grid` / `msg` / `turn` to `ckpt_pool` on the refusal path (before its early `return 0`), and gives a message/turn checkpoint above `kept` that was not taken along after the settle - one fix covers every caller (mid-run, paused, held-drop, MULTI), whose locals used to die unrenewed. (b) `sl.img = r.img` is NOT dead as a statement of no effect: `r.img` is indeed always false there, but `sl.img` can arrive TRUE (a slot that held a picture conversation keeps its flag through `adm_prepare` - only a completed read's `sl = BSlot{}` clears it), and the keep must clear it or the slot is cached for text yet marked for pictures and never matched again. It is now the honest `sl.img = false` with that reason in the comment - the misleading `r.img` is gone, the clearing stays. |

## Not changed, and why

- Findings the review itself graded "clean" (wire compat, locks/threads/stdout, keep refusals, the other three keep
  sites) - untouched.
- The paused-read / held-drop / MULTI-`finish()` keeps: the review verified their drain+sync lands exactly at the
  claimed position (`sp.stopped_at()` recorded by the run lambda / nothing in flight / `inflight == 0`); they keep
  at `j.at` / `done_at` as they were. Only the mid-run site needed the restore.
- `serve/server.py` (the shared server) needed no edit for any of this: the driver-side gate already reads only the
  INFO word, which findings 2 and 4 now make truthful.

## What ran after the fixes

- `ninja -C scratch/build-sm75` (CUDA sm_75, the plan's dir): clean relink of `saguaro-qfn` after each generate.cpp
  commit; no warnings from the touched lines. No servers started, no model loaded.
- `tools/saguaro/extract_qfn_engine.py` re-run after each `engines/qfn/serve/server.py` edit (qfn_engine.py is only
  ever the generated closure) and once more at the end: no diff, 153 definitions.
- Python modules, one at a time, as the plan names them: `serve.test_priority` **81/81 OK** (also run once after
  each of fixes 2 and 3), `serve.test_server` **186/186 OK**, `tools/run_qfn_serve_tests.py test_slot_admit`
  **8/8 OK**.
- Engine unit tests for the touched code, one at a time via `ctest -R` in the rebuilt `scratch/build-sm75`:
  `slot_grid_test`, `read_progress_test`, `message_boundary_test`, `vlen_pause_test`, `vlen_preempt_test`,
  `slot_idle_test`, `slot_persist_test`, `batch_groups_test`, `split_ring_test`, `draft_kv_plan_test`,
  `conv_cache_test` - **11/11 pass**. (The 7 environmental failures the REPORT lists are unrelated GPU-ulimit /
  CPU-topology cases and were not re-run here.)

## Still for the card (unchanged obligations)

1. REPORT card tests 1-3 with a real card: the keep's `kept=` must equal the resumed read's `reused=`, and the
   resumed answer must be exact (test 3 is the "never a wrong-token continuation" check finding 1 was about - it
   is now structurally impossible by position, but only a card run exercises the real GDN state).
2. HIP syntax check (`-DSTRATA_ENABLE_HIP=ON`) - this PC has no ROCm, as the REPORT says; the new restore loop is
   the same `OnDevice` + `device_sync` + `checkpoint_restore` API the HIP path already uses in this function.
3. Card test 2 (old-school admissions unchanged) now also has the simpler shape to check: such an engine prints no
   `slot_keepread=1`, so the server must never cut its batch reads.
