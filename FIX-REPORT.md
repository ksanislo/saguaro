# FIX-REPORT - bl16-ik2-multi-readback (review: REVIEW-RESULT.md, diff 4cb345952..b26819ee1)

Every FIX-FIRST finding and every nit addressed; findings -> what changed (commit) or why not. Observations owed no
action and none was taken. All work CPU-only, inside this worktree; no GPU touched.

## The blocking finding - FIXED (`5af14d3ed`)

**Stale `sn.last` in the multi ring after a read-back (wrong answers after a restart).**
`sn.last.clear();` added in the multi `prompt_done`'s ring reuse (`src/ik2/ik2_main.cu:15250`, between the
`sn.pos`/`sn.slot` assignment and `bind_slot`/`snap_copy`) - the house pattern the review cites (`:15556` the multi
STOP-keep, `:16084`/`:16124` solo). One line, as the review asks; it covers every reuse path since `prompt_done` and
the `place` lambda - which fully assigns - are the only ring writers. The alternative the review mentions
(`sn.last = S.last`, mirroring solo's `:16175`) was NOT taken: a behaviour change beyond the review's ask.
Verified: `saguaro-ik2` rebuilt (`nice -n 19`, nvcc sm_75, clean - the 9 pre-existing `warning #177-D`
unused-function warnings only, `scratch/fix-build.log`), then `ctest --test-dir scratch/build -R ik2`: **5/5 passed**
(ik2_tier_test, ik2_slot_persist_test, ik2_metal_ref_test, ik2_gguf_ik2_test, ik2_metal_engine_test; `TMPDIR` must
resolve inside the build dir - a relative `TMPDIR=scratch` from the test cwd, the review's note re-confirmed the hard
way). No unit test can cover the ring (engine-internal), as the review says.

## Nits

1. **Trailing newlines - FIXED (`4b60f8084`).** `\n` appended to `include/maya/program/slot_persist.hpp` and
   `tests/ik2_slot_persist_test.cpp`; no content change (both now end the way every other file in the tree does).
2. **CMakeLists indentation - FIXED (`5e47661f0`).** The nit read the direction backwards: the 3-space block is the
   *pre-existing* `ik2_tier_test` block (bl15 step 2 re-indented it from the surrounding 2), while the new
   `ik2_slot_persist_test` block already used the surrounding 2. The tier block (`CMakeLists.txt:428-431`) is back to
   its original 2-space indent, so the diff against the base `4cb345952` is now purely the five added lines
   (verified with `git diff 4cb345952 -- CMakeLists.txt`); `cmake` re-configure of `scratch/build` clean (rc=0).
3. **REPORT's `slot_head_join` over-description - FIXED in the report file (uncommitted, per the house rule that
   REPORT/PLAN files are never committed).** `REPORT-bl16-ik2-multi-readback.md:17` now says what the code does:
   the latest qualifying snapshot place, and 0 when none qualifies - no shared-start fallback
   (`include/maya/program/slot_persist.hpp:52-56`), with the review's own note that the code's shape is the cleaner
   one. No code change (behaviourally moot, as the review says).
4. **The two docs' bl15 step 5 sentences - FIXED (`155cad920`).** `docs/INKLING2-MINI.md`'s "a slot a request was
   still on is saved up to its last snapshot" now carries the qualifier the busy-slot code has (the last snapshot
   must mark `SAGUARO_IK2_SLOT_MIN` tokens or more; a slot with none is skipped and said so,
   `ik2_main.cu:15684-15688`). `docs/INKLING2.md` section 9's "a solo start reads the files back" now says the
   files are read back at a start both ways: a solo start restores them, and under `--parallel` a request that
   continues a saved conversation reads it back into its slot (bl16). Disclosure only, as the review notes: the
   bl16 plan carried no docs step.

## Observations

No action owed (review's own verdict); none taken. Notably left alone, per the review: the `ur == 1` path's missing
`kv_give_back`/`n_busy` handling (unreachable under `--parallel`, moot today), and the bl15 intermediate commits
that do not compile (history, not the diff under review).

## GPU tests for the manager (built, NOT run here)

- `scratch/build/ik2_kernels_test`, `scratch/build/ik2_off_test` (not ctest-registered; card harness).
- The bl15+bl16 card batch (the plan's): restart the `--parallel 3` engine, resend each of the four conversations'
  next turn - PP `cached=` equals the saved length, greedy answer equal to the pre-restart continuation for a temp 0
  turn; watch for `read back a saved conversation of N tokens into slot s in X ms` and the save lines. The `X ms` of
  the largest conversation is the plan's step-4 measurement (the 1M-token read-back's cost on the serve thread).
- Shape the fix makes worth one extra check (the review's note, now that the fix has landed): the batch exercises
  multi-saved files only (no `last`), so it neither catches nor is corrupted by the blocking finding. To exercise
  the fixed path: read back a *solo-saved* file (its prompt-end checkpoint carries logits) under `--parallel`, let
  the ring turn onto that slot (`n_snaps - k` prompt completions), save (overwrite or QUIT), restart, and send a
  request ending exactly at the saved place - it must re-read its tail, not answer from the read-back's logits.
  Pre-fix this answered silently wrong; post-fix the clear makes the answer come from the re-read.

## Commits (this run, on top of `b26819ee1`)

- `5af14d3ed` - the blocking fix (`sn.last.clear()` in the multi `prompt_done`) + rebuild + ctest 5/5
- `4b60f8084` - nit 1 (trailing newlines)
- `5e47661f0` - nit 2 (CMakeLists indentation)
- `155cad920` - nit 4 (the two docs)
- (this file) - FIX-REPORT, force-added past the shared info/exclude, the house way; nit 3's edit lives in the
  uncommitted REPORT-bl16-ik2-multi-readback.md