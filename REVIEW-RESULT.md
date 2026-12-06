# REVIEW-RESULT - bl16-ik2-multi-readback (diff 4cb345952..HEAD, bl15 steps 0-5 + bl16)

**Verdict: FIX-FIRST** - one blocking finding: bl16's read-back placement is the first writer of a non-empty
`Snap::last` into the `--parallel` snapshot ring, and the ring's reuse in the multi `prompt_done` never clears it,
so a read-back's logits can outlive their position and leak - through `slot_to_conv`'s file write - into a saved
conversation that answers a later exact-position request from another conversation's logits (a silent wrong
answer). One-line fix; everything else is nits and observations. The diff is otherwise solid: the refactor, the
rule and the engine change match the plan and the report, the tests re-run green here, and the feature-OFF paths
are unchanged.

## The blocking finding

**Stale `sn.last` in the multi ring after a read-back (wrong answers after a restart).**

- bl16's read-back `place` lambda moves the file's snapshots into the ring verbatim
  (`src/ik2/ik2_main.cu:15332` whole case, `:15338` partial case). A solo-saved file's snapshots carry logits -
  every solo conversation's prompt-end checkpoint does (`sn.last = last` at `:16175`, read back at `:14445`) - so
  after a read-back of a solo file under `--parallel`, ring slots hold non-empty `sn.last` for the first time
  (before bl16 the multi ring's `last` was always empty: nothing under `--parallel` ever set it - `prompt_done`
  `:15243-15256` never does, the STOP-keep path clears it at `:15556`, and `slot_reset` only kills `pos`).
- The multi `prompt_done` reuses a ring slot without clearing `last` (`:15247-15251`: `Snap& sn = snaps[snap_next]`
  then sets `pos`/`slot` only; `snap_copy(sn, true)` `:14239-14300` writes `h`/the KV rings/`dr`, never `last`).
  When the ring turns back onto a slot a read-back placed a logits-carrying snapshot in - after `n_snaps - k`
  prompt completions, or immediately when the file carried all `n_snaps` snapshots - the new ring snapshot carries
  the read-back file's logits at the wrong position. The house pattern clears on reuse everywhere else
  (`:14647` park_active's end snapshot, `:15556` the multi STOP-keep, `:16084`/`:16124` solo).
- The stale snapshot leaks into files: `slot_to_conv` copies the ring's snapshots for the slot
  (`:15183-15187`) and `conv_write` writes each snapshot's `last` (`:14382-14385`) - on the overwrite save-first
  (`:15388-15396`), the read-back save-first (`:15308-15317`) or the QUIT save (`:15660-15706`).
- After a restart, the head's `points` say `(pos, has-logits)`; a request ending exactly at `pos` joins there
  (`slot_head_join`'s `pt.second` arm, `include/maya/program/slot_persist.hpp:53-56`), the restore sets
  `S.last = join.last` (`:14687`) and the "same tokens again" block answers from those logits
  (`:15397-15398`) - logits of whichever conversation the stale snapshot came from. Silent wrong answer on the
  retry/regenerate path the feature exists for.
- Reachability is documented usage, not exotic: INKLING2.md's bullet says solo and multi read each other's files,
  so a solo conversation (prompt-end checkpoint with logits) read back under `--parallel` is the normal mixed
  start. The manager's card batch will NOT catch it: its four conversations are multi-saved (no `last`), so its
  read-backs carry none.
- Fix: `sn.last.clear();` in the multi `prompt_done` beside `:15249` (one line; covers every reuse path, since
  `prompt_done` and the `place` lambda - which fully assigns - are the only ring writers). No unit test can cover
  the ring (engine-internal); the fix is a clear, so the risk of the change itself is nil. An alternative - also
  setting `sn.last = S.last` there, mirroring solo's `:16175` - would give multi files the answer-from-logits
  ability OQ3 notes they lack, but that is a behaviour change beyond this review's ask; the clear is the fix.

## Nits

1. `include/maya/program/slot_persist.hpp` and `tests/ik2_slot_persist_test.cpp` lack the trailing newline every
   other file in the tree carries (checked a dozen `include/maya/**/*.hpp` and `tests/*.cpp` - all end `\n`).
2. `CMakeLists.txt:428-431` re-indents the pre-existing `ik2_tier_test` block (whitespace-only noise) and the new
   test block uses 3-space indent where the surrounding lines use 2.
3. REPORT-bl16 :17 describes `slot_head_join` as "...else the latest snapshot place at or before the shared start
   that leaves a token to run, **else the shared start itself**, else 0" - the code has no shared-start fallback
   (`slot_persist.hpp:52-56`: no qualifying place -> join 0 -> the head loses). Behaviourally moot (a restore at
   a place with no snapshot returns -1 and leaves the slot as it was either way, and the code's shape is the
   cleaner one - no save-first for a head that cannot be restored), but the report over-describes.
4. bl15 step 5's docs: INKLING2-MINI.md:171-173 says a busy slot "is saved up to its last snapshot" - the code
   requires the last snapshot to carry `SAGUARO_IK2_SLOT_MIN` tokens or more and skips (and says so) without one
   (`ik2_main.cu:15683-15688`). And INKLING2.md:611-612's "a solo start reads the files back" is now incomplete -
   bl16 made multi read them back too (the bl16 plan carried no docs step, so this is disclosure, not a miss
   against the plan).

## Observations (no action owed)

- **bl15's intermediate commits do not compile**: `3cf020958` (step 3) called `slot_to_conv(s)` against the
  2-arg lambda (`ik2_main.cu:15273` at `653f2155e`), so the bl15 tip `653f2155e` is broken; bl16's base
  `5e138b445` fixed it to `slot_to_conv(s, -1)` (REPORT :10-11 discloses this). The diff under review compiles -
  the build dir's `ik2_main.cu.o` (19:16) postdates the last commit (19:08) and `scratch/build.log` shows only
  the 9 pre-existing `warning #177-D` unused-function warnings (6 in `ik2_main.cu` untouched regions, 3 in
  `ik2_kernels.cu`; none in any line the diff touches).
- The `ur == 1` failure path (`:15346-15359`) is unreachable under `--parallel` - elastic K/V excludes parallel
  (`src/ik2/ik2_plan.hpp:42-43`) and `kv_grow` is a no-op without VMM (`:616`) - defensive exactly as the report
  says. Were it ever reachable it would not `kv_give_back` the way solo's does (`:15888`) and would leave
  `n_busy` inflated for the pass (`:15517-15521`); both moot today. Its ERR+DONE shape matches the existing multi
  refusals (`:15480`, `:15490`) and the server's multi ERR handling (`serve/server.py:2712-2713`).
- The report's OQs 2-6 verified as stated: files written during a run are not re-scanned (start-scan heads only,
  `:14489-14518`); multi snapshots carry no `.last` (OQ3 - `prompt_done` never sets it vs solo's `:16175`);
  a free slot's end snapshot is taken off the device state (`:15190-15193`); the same conversation can be read
  back into two slots (the head stays, `used` bumped, `:15363`); the `place` lambda can turn the ring over other
  slots' live snapshots (`:15331-15341`, best-effort as `prompt_done` already is).
- The order deviation (REPORT :34: `conv_read` before the save-first) is an improvement over the plan's literal
  order - an unreadable file no longer saves the slot's conversation needlessly - and the save-first still
  precedes any state mutation of the slot (`:15299` read, `:15311` save, `:15322` restore).
- `slot_persist_wanted`/`slot_ids_continue` are a faithful template port of QFN's
  `engines/qfn/include/strata/program/slot_persist.hpp` (logic identical, `vector<int>` vs `int32_t`); the unit
  test pins both shapes.
- The plan's "past `slot_min/2`, as solo" is implemented literally as `join > slot_min / 2` inside the admit
  comparison (OQ1) - matches the plan's words; solo has no half-threshold, as the report says.
- The `restore_into_bound` factoring is behaviour-preserving for solo: compared line by line against the removed
  body (`unpark` `:14696-14736` vs the diff's removed lines) - same order (`at` check, `full_rows`, snapshot
  placement, `snap_copy`, hist/sig assign), same `say` wording (`upto` == the old `n`), same error returns.
- `serve/qfn_engine.py` and `serve/server.py` are absent from the diff - nothing to re-extract. No new locks, no
  new threads; the new `say`/`printf` lines run on the serve thread like every other line (no interleaving).
  No attribution trailers on any of the 9 commits; single author. PLAN/REPORT files stay uncommitted (ignored).
  The `ref/REPORT-a2-parity-127.md` added by bl15 step 0 mentions an off-limits worktree path in prose only
  (disclosed as off-limits); no code path or secret outside the repo.

## What was verified by running (CPU-only, one at a time)

- Build current at HEAD: `ninja -n` on the ten ik2 targets shows only the always-run build-id step (output
  stable, `MAYA_BUILD_ID "503f2dd2dc05"` = HEAD); the objects postdate the last commit. sm_75
  (`CMAKE_CUDA_ARCHITECTURES=75`, nvcc) per CMakeCache; no GPU touched.
- `ctest --test-dir scratch/build -R ik2` (TMPDIR inside the build tree): **5/5 passed** - ik2_tier_test,
  ik2_slot_persist_test, ik2_metal_ref_test, ik2_gguf_ik2_test, ik2_metal_engine_test (matches the report).
- `ik2_plan_test`: ok. `ik2_cpu_test`: all passed. `ik2_slot_persist_test`: ok (standalone).
- `g++ -std=c++20 -Wall -Wextra -Werror -Iinclude tests/ik2_slot_persist_test.cpp`: clean, test runs ok
  (the report's compile claim re-executed).
- The test's bl16 checks pin the whole / below-threshold / diverging / place-past-start / ends-exactly with and
  without logits / sig-mismatch / empty-head shapes and the admit comparison (a join past the slots' best wins,
  a join at it does not) - `tests/ik2_slot_persist_test.cpp:51-87`, the plan's "admit prefers a folder head
  longer than every slot" included.

## GPU tests for the manager (built, NOT run here)

- `scratch/build/ik2_kernels_test`, `scratch/build/ik2_off_test` (not ctest-registered; card harness).
- The bl15+bl16 card batch (the plan's): restart the `--parallel 3` engine, resend each of the four
  conversations' next turn - PP `cached=` equals the saved length, greedy answer equal to the pre-restart
  continuation for a temp 0 turn; watch for `read back a saved conversation of N tokens into slot s in X ms`
  and the save lines. The `X ms` of the largest conversation is the plan's step-4 measurement (the 1M-token
  read-back's cost on the serve thread).
- Note for the batch: it exercises multi-saved files only (no `last`), so it neither catches nor is corrupted by
  the blocking finding above; if a solo-saved file with a prompt-end checkpoint is ever read back under
  `--parallel` before the fix lands, that is the shape to watch for.