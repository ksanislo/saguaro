# Code review - P125v admit-beside reuse

Reviewed `git diff 463c09b2682109c2e4ab6db1806a16e28c2bc31d..HEAD` (4 commits: `b472aee4a`, `d300182f6`,
`91f4ee06e`, `f5aea448e`; 6 files) against PLAN-p125v-admit-reuse.md, REPORT-p125v-admit-reuse.md and
REPORT-p125v-step1-trace.md. All line numbers are at HEAD unless said otherwise.

**FIX-FIRST** - the committed code passes every check below; the worktree does not match HEAD (finding 1).

## Blocker

1. **The worktree carries an uncommitted change to `engines/qfn/src/program/generate.cpp`** -
   `git status` shows `M engines/qfn/src/program/generate.cpp`; one hunk at 17495-17499 replaces HEAD's
   `if (src.tokens > 0 && copy_slot_into(...))` (HEAD:17495) with an `src.tokens <= 0` message plus an
   `else if`. Consequences: (a) it is in no commit, against the plan's "commit after each numbered step";
   (b) REPORT-p125v-admit-reuse.md:89-90 ("the re-run says *ninja: no work to do*, so the binary is this
   tree") no longer describes the tree, and mtime shows `scratch/build-p125v/CMakeFiles/strata.dir/src/
   program/generate.cpp.o` (12:57:29) was built from the *edited* file (source mtime 12:53:45, step-3 commit
   12:49) - so the shipped binary is not HEAD either; (c) the report's `-fsyntax-only` and ctest runs were
   recorded against pre-edit content. The edit itself is benign (the branch it rewords is unreachable -
   `adm_source` returns `src.checkpoint` as an index into the same `bs[src.slot].checks` read two lines
   later, HEAD:17488-17492, single-threaded), so the fix is small: commit it or revert it, rebuild
   `scratch/build-p125v`, and restate the report lines.

## Medium

2. **"A copy that cannot be done ... the prompt reads from where the slot stands, as before"
   (REPORT:40-42) holds only for pre-write refusals.** Logical refusals write nothing
   (`conversation_state.cpp:268-272`, `conversation_snapshot.cpp:427-435`), but once writing starts a
   CUDA-level failure leaves the target mixed and the failure path (HEAD:17508-17510) keeps `j.resume`
   where the slot stood: `conversation_checkpoint_copy` assigns `to.rope_level = from.rope_level` at
   `conversation_state.cpp:274` before any copy that can fail, and `conversation_kv_copy` writes part by
   part (`conversation_snapshot.cpp:443-451`) after validation. If the target also held its own state
   (`j.resume > 0` from 17467-17478), the read then continues over cells that are part source, part target.
   The pre-existing `copy_from_slot`/`copy_to_slot` callers abort the request instead of continuing.
   Suggest `j.resume = 0` (re-read whole) on copy failure, not only on refusal.
3. **A new refusal path under VRAM pressure.** With `keep` set, `slot_admit_fit` can no longer evict the
   source to make room (14863-14864), so when it was the only droppable idle slot the admission is refused
   (17456-17459, `BRE %d`) where before it succeeded by dropping the conversation. Mitigated server-side
   (server.py:2523-2541 re-parks, re-picks, `GpuBusy` after `BGEN_REFUSALS_MAX`) but worth a second fit
   pass with `keep = -1` before refusing.
4. **Plan step 2's ladder is only partly built** (PLAN:15-18 "else a parked conversation; else a
   checkpoint"): slot-to-slot only; parked-cache and session-dir sources stay out
   (REPORT:118-127, with the reason - they restore into the main session and its #2409 RAM admission, not
   a slot's carve). Acceptable, but it is a deviation from the plan text and should be accepted as such;
   cases >= `SAGUARO_SLOT_ADMIT_GAIN` still route the old way (16823-16826, `batch_read.hpp:108-111`).

## Low / nits

5. Report line drift: REPORT:63 cites the fast-lane bail-out at `:18036` (actual 18039) and the
   unused-`w` warning at `:16385` (actual 16388, matching `scratch/build-p125v.build4.log`); `scratch/`
   also holds a `build-p125v.build4.log` the report's log list (REPORT:90) does not mention.
6. `Source::self` is dead in production: the only caller excludes the requested slot
   (`admit_reuse.hpp:81`, `generate.cpp:17372`), so the "tie goes to the requested slot" branch
   (`admit_reuse.hpp:99-100`) and `admit_reuse_test.cpp:86-92` test a path the engine never builds.
7. The post-fit checkpoint-index guard at HEAD:17491-17492 is unreachable (single-threaded, same vector),
   and on that path HEAD's else-branch prints `failed ()` with an empty reason; the uncommitted hunk
   (finding 1) is exactly the reword of it.
8. `pick`'s `deepest` (admit_reuse.hpp:91-93) counts only checkpoints, not the slot's whole conversation,
   while `conversation_cache.hpp:224-225` says "the longest of its conversation"; it matches the existing
   own-slot search (17471-17472), so it is a wording nit, but the two conventions should be reconciled.
9. Tests cover `pick` only (as PLAN step 3 permits - "a pure function choosing the source ... like
   park_policy_test"): `copy_slot_into`, the fit's `keep`, the fl_take bail-out and the log clause are
   unexercised; REPORT:100-104 hands those to the manager's card test, which is still open.
10. `adm_decide`'s `SAGUARO_TRACE` own/other line now understates what the read got - documented
    (REPORT:128-131); consider a docs note when the trace is next touched.

## Checked and clean

- **Feature OFF is byte-identical.** Every new statement sits inside the SAGUARO_SLOT_ADMIT machinery
  (`adm_prepare` 17390, `fl_take` 18002, the two admit finishes). `slot_admit_fit`'s new `keep` defaults
  to -1 (14848) so `j == keep` never fires for the two old callers (14958, 22198); `plain = yarn_adm`
  (17470) is the same expression as before (17425); the admitted line prints `""` when `adm_src` is empty
  (13870-13872); the temporary `(", reused from " + sl.adm_src)` lives to the end of the full expression
  of the `fprintf` - the same pattern the old way already uses at 24084-24086.
- **`adm_src` cannot go stale**: all three `sl.adm_log = true` sites (17927, 18114, 18648) follow a
  `sl = BSlot{}` reset (17911, 18098, 18632) and the two copy finishes set it from `j.src_note`
  (17934, 18655); the lane path prints no clause and 18039 sends copy-worth admissions to the queued way.
- **Ordering/ownership**: source chosen before the fit and protected through it (17444 + 14863-14864),
  re-picked after (17486), the copy (17495) lands before the YaRN decision reads `rope_level` (17516) and
  before `sl.reading = true` (17551), after the target's old conversation was saved (17427-17437); the
  source keeps ids/checkpoints/memory; paused jobs are never re-prepared (19099-19109) so the copy runs
  once; `slot_grid_settle` drops the target's stale checkpoints by token equality (17287-17289).
- **Guards** match the solo `slot_source` rule (prefix + `c.imgs.empty()` + cvec, 20343-20348, 20483) and
  add reading/partial/tainted/img/queued/paused (17372-17374); no decoding slot is ever a source, so
  `SAGUARO_SLOT_CKPT_MOVE` is untouched; `fl_take` hard-codes `images=false` safely (it rejects `r.img`
  at 18007).
- **Locks/threads/stdout**: `copy_slot_into` takes no lock and `adm_prepare` holds none; the mutexes in
  `conversation_snapshot.cpp:224-246` are function-local; no nested acquire of a non-reentrant lock; BRA
  (17937) untouched, new lines are single `fprintf(stderr, ...)`.
- **Monitor compat**: `tools/saguaro/check_monitor.py:45-46` searches through "read in M ms", so both the
  old and the clause-carrying line match; fixtures untouched.
- **Generated file**: neither `serve/qfn_engine.py` nor `engines/qfn/serve/server.py` is in the diff -
  nothing for `tools/saguaro/extract_qfn_engine.py` (REPORT:68-70).
- **pick() arithmetic** verified against `conversation_cache.hpp:226-230` (n-1 cap, `is_prefix`,
  checkpoint depth/yarn rules, tie to lower index); no secrets and no out-of-repo paths in added lines;
  `scratch/` is gitignored; no Co-Authored-By / Claude-Session / Assisted-by trailers in the 4 commits.

## Runs (one at a time, as the plan names; no GPU, no servers, no full suite)

- `ctest -R "^admit_reuse_test$" --output-on-failure --test-dir scratch/build-p125v` - **Passed** (0.01 s).
- `cmake --build scratch/build-p125v --target admit_reuse_test` - "ninja: no work to do" (header and test
  unchanged since the build; the binary matches them - the stray generate.cpp edit does not affect this TU).
