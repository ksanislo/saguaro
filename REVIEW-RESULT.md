# REVIEW-RESULT - bl16-ik2-multi-readback (diff 4cb345952..HEAD, second round)

**Verdict: MERGE-WITH-NITS** - the first round's blocking finding is fixed and the fix is complete (every ring
writer under `--parallel` is accounted for), and all four nits are fixed and verified here. Re-auditing the whole
diff afresh found no correctness bug reachable through the engine's own writes: the four new findings below are
defensive/robustness nits that need a malformed or legacy `.ik2c` file to bite, plus observations. The feature-OFF
paths are unchanged, the refactor is behaviour-preserving for solo, no generated file is in the diff, no new locks
or threads, and every CPU test the plan names passes here (re-run, not taken on trust). The merge decision does
rest on the manager's card batch: the engine half of the change has no CPU test (the plan's tests step conditions
the unit-test extension on bl15 lifting a slot table, which it did not).

Range reviewed: `git diff 4cb34595265702b5f8750de9c12e2ca02c827845..5f90de2c0` - 15 commits (bl15 steps 0-5,
bl16's base/rule/engine, then this branch's review-fix commits `5af14d3ed`, `4b60f8084`, `5e47661f0`, `155cad920`,
`5f90de2c0`). Files: `CMakeLists.txt`, `docs/{FEATURES,INKLING2-MINI,INKLING2}.md`,
`include/maya/program/slot_persist.hpp`, `ref/REPORT-a2-parity-127.md`, `src/ik2/ik2_main.cu`,
`tests/ik2_slot_persist_test.cpp`, `FIX-REPORT.md`, `REVIEW-RESULT.md`.

## The first round's blocking finding - FIXED, and the fix is complete

**Stale `sn.last` in the multi ring after a read-back.** `sn.last.clear();` is in the multi `prompt_done`'s ring
reuse at `src/ik2/ik2_main.cu:15250`, between the `sn.pos`/`sn.slot` assignment and `bind_slot`/`snap_copy` - the
house pattern (`:14647` park_active's end snapshot, `:15557` the multi STOP-keep, `:16085`/`:16125` solo). I
re-derived the claim independently rather than checking the line: the ring's writers under `--parallel` are exactly
four, and all are now sound.

- `prompt_done` `:15247-15252` - reuses a ring slot, sets `pos`/`slot`, **now clears `last`** (`snap_copy`
  `:14239-14300` writes `h`, the windowed KV rings and `dr`, never `last`, so the clear is the only thing that can
  empty it);
- the bl16 read-back's `place` lambda `:15333`/`:15339` - a **full assignment** from the file, so `last` comes from
  the file's own snapshot at that position. That is correct, not stale: the slot now holds that conversation and
  the rows under `[0, n)` were restored from the same file (`:15323-15346`), so those logits belong to the
  conversation and position they are stored at;
- the STOP-keep path `:15554-15558` - already cleared (`:15557`);
- `slot_reset` `:15161-15162` - kills `pos` only, leaving `last`. Harmless: every consumer filters `pos >= 0`
  (`:15184` slot_to_conv, `:15375`, `:15681`) and the next `prompt_done` or `place` fully re-assigns the slot.

So the leak chain the first round traced (read-back places logits-carrying snapshots -> `prompt_done` reuse keeps
them -> `slot_to_conv` `:15183-15187` copies them out -> `conv_write` `:14382-14385` writes each snapshot's `last`
-> after a restart `slot_head_join`'s `pt.second` arm joins there -> `S.last = join.last` `:14687` -> the
"same tokens again" block `:15398-15399` answers from another conversation's logits) is closed at its only
uncleared link. The answer-from-logits path itself is sound post-fix: `S.last` is written in exactly two places -
the join snapshot via `last_out` (`:14687`, at `pos == n == L`, and `:15398` requires `L == r.ids.size()`) and the
last prompt pass (`:15589`) - and cleared on every rollback (`:15407`), every STOP-keep (`:15552`) and every
`slot_reset` (`:15163`). No unit test can cover the ring (engine-internal), as the first round said; the fix is a
clear, so the risk of the change itself is nil.

## Nits (new, all LOW - none blocks the merge)

1. **`put` can stay `-1` and `return snaps[put]` is then an out-of-bounds index** - `src/ik2/ik2_main.cu:15328`
   (`int put = -1;`) and `:15344` (`return snaps[put];`). The whole-conversation branch places only the file's top
   `n_snaps` snapshots (`:15332`, sorted by `pos` descending at `:15330-15331`) and sets `put` only for the one
   whose `pos == n`. `n` is `cv.hist.size()` (`:14675`), and every snapshot this engine writes carries
   `pos <= hist.size()` - `park_active`'s end snapshot at `hist.size()` (`:14643-14649`), `slot_to_conv`'s filter
   `sn.pos <= n` plus its end snapshot (`:15184`, `:15188-15194`) - so the snapshot at `n` sorts first and is
   always among those placed. The exception is a file whose snapshots carry a `pos` past `hist.size()`, which
   `conv_read` does not check: `:14435-14454` validates the magic, the ident, `ns <= 4096`, a non-empty hist,
   `sn.h.size() == snap_h` and the row counts, but never `pos`'s range or its order. A hand-edited, truncated or
   legacy file of that shape turns a refusal into undefined behaviour (`std::vector::operator[]` at `-1`). One term
   closes it (`if (put < 0) put = 0;`, or fall back to the `at` the caller already found). Unreachable through the
   engine's own writes, so a nit - but it is the one place in the new code where bad input becomes UB rather than
   the `-1`/`ERR` path the rest of the block is careful to use. The partial branch cannot hit it (`:15339-15341`
   places exactly `c2.snaps[at]`, whose `pos == n` by construction).

2. **The read-back's save-first runs before the restore is known to succeed** - `:15309-15318` (the save) then
   `:15323` (the restore). On `ur == 1` (`:15347-15360`) or `ur == -1` (`:15368-15369`) the slot is *not*
   overwritten, yet its conversation has already been written to the folder - a file nobody asked for. The REPORT's
   order-deviation note (`REPORT-bl16:34`) says the save-first "still precedes any state mutation of the slot",
   which is true, but it also precedes knowing whether the read-back will happen. Harmless in effect:
   `conv_write` names the file by a hash of `cv.hist` alone (`:14368-14372`), so a retry rewrites the same path
   instead of piling up files, and `slot_to_conv` only reads the slot's device state (`:15176-15199`). Both failure
   paths are also effectively unreachable - `ur == 1` needs the elastic K/V, which excludes `--parallel`
   (`src/ik2/ik2_plan.hpp:42-43`; `kv_grow` returns true at once without VMM, `ik2_main.cu:616`), and `ur == -1`
   needs a file with no snapshot at the join, which `park_active` and `slot_to_conv` both guarantee. Moving the
   save-first below a successful `restore_into_bound` is not quite possible as written (the restore overwrites
   `S.hist`), so this is disclosure, not a demanded change.

3. **A head that cannot be restored is retried - and its whole file re-read - on every request that continues
   it.** `:15368-15369` leaves the head in `parked` on `ur == -1`; only an unreadable file erases it (`:15300-15303`).
   `slot_head_join` is recomputed per admit (`:15277-15283`) and the head still wins (`join > bestL`), so every
   later request continuing that conversation pays a full `conv_read` of the file - rows and snapshots included -
    on the serve thread, for nothing, and pays nit 2's redundant save each time. Reachable only through the
    malformed/legacy file of nit 1's shape, so LOW; erasing the head on `ur == -1` (or remembering the file as
    un-restorable) would retire nits 2 and 3 together.

4. **Two gaps in the new rule's unit test** - `tests/ik2_slot_persist_test.cpp:51-87` pins the whole /
   below-threshold / diverging / place-past-start / ends-exactly with and without logits / sig-mismatch /
   empty-head shapes and the admit comparison well, but not (a) a head whose `sig` is shorter than its `hist` - the
   `(n < sig.size() ? sig[n] : 0)` arm at `include/maya/program/slot_persist.hpp:49`, which is what makes a
   text-only head continue a request whose `sig` is all zeros; nor (b) the points path's own `min_join` gate -
   `:62-63` cover the whole-conversation arm (`:51`) only, so a join that comes from a snapshot place and lands at
   or below `min_join` (`:56`'s `join > min_join ? join : 0`) is unpinned. Both are one-line checks.

## Observations (no action owed)

- **The read-back stalls every slot, and the watchdog counts while it does.** `admit` runs on the serve thread
  inside the admission loop (`:15518-15522`), so a read-back blocks the other slots' prompt passes and decode steps
  for its whole duration, and no `beat()` is taken (`:15582`/`:15633` are the multi loop's only beat sites) while
  `g_wd_busy` still holds the previous pass's `!act.empty()` (`:15524`, `:15658`). `StallRule::stalled` never fires
  while `busy` is false (`src/ds4/ds4_watchdog.hpp:18-24`), so a read-back on an idle engine is safe whatever it
  costs; with requests in flight the engine is killed (exit 3) once `SAGUARO_IK2_WATCHDOG_S` (600) passes without a
  beat. The REPORT's step-4 note (`REPORT-bl16:57`) reaches "not a concern at 1M tokens" - right conclusion, for
  the stronger reason above; the card batch should still record the `X ms` against 600 s. Plan step 4 puts restore
  off the serve thread out of scope, so nothing is owed here.
- **No RAM cache for a read-back under `--parallel`.** `keep_n` is 0 with the slots (`:14343-14345`), so a
  read-back always goes to disk. In the normal flow that is once per conversation per engine life: after the slot
  holds the conversation its own `bestL` outruns the head's join and `:15282`'s `join > bestL` fails. Worth knowing
  for the batch's timings, not a defect.
- **A request that ends exactly at the cached length prints no `PP` line.** `:15413-15414` sets `r.cached`/`r.p0`
  and calls `prompt_done` straight away, and the pass loop skips `phase != 1` (`:15577`) - pre-existing (the same
  line at `4cb345952:src/ik2/ik2_main.cu:15235`), but bl16 makes the shape more likely, so the batch's "PP
  `cached=` equals the saved length" check only applies to a resend that goes *past* the saved place (which is the
  documented next-turn usage).
- **bl15's tip does not compile** - `653f2155e:src/ik2/ik2_main.cu:15273` calls `slot_to_conv(s)` against the
  two-argument lambda; bl16's base `5e138b445` fixes it to `slot_to_conv(s, -1)` (disclosed at `REPORT-bl16:10-11`).
  The diff under review builds (re-run here), but the branch is not bisectable across bl15's tip. History, not the
  diff.
- **The `ur == 1` path's side effects, carried from the first round and still moot.** Were it reachable it would
  not `kv_give_back` the way solo's OOM path does (`:15889`) and would leave `n_busy` inflated for the pass (the
  caller's `++n_busy` at `:15522` runs after `admit` popped the request at `:15358`), and it sets `sh[s].busy =
  false` without `done_line`'s `used` update. Unreachable under `--parallel` (above), so disclosed only.
- **The `restore_into_bound` factoring is behaviour-preserving for solo** - re-checked line by line against the
  removed body (`unpark` `:14696-14736` vs the diff's removed lines): same order (`at` search, `full_rows`, snapshot
  placement, `snap_copy`, `hist`/`sig` assign), same `say` wording (`upto` == the old `n` in the partial branch,
  `cv.hist.size()` in both), same error returns *before* `last.clear()` (`:14727-14728`), and `place`'s
  `snaps.assign(n_snaps, Snap{})` still happens after `full_rows` exactly as before. And the `Snap&` the `place`
  lambda hands back is taken after that `assign` has already reallocated (`:14712`), so nothing dangles.
- **`slot_persist_wanted`/`slot_ids_continue` are a faithful port** of QFN's
  `engines/qfn/include/strata/program/slot_persist.hpp:12-28` - logic identical, templated over the token type, and
  the test instantiates both `int` and `int32_t` (`tests/ik2_slot_persist_test.cpp:45-49`). `slot_head_join`
  (`include/maya/program/slot_persist.hpp:44-57`) has no QFN counterpart; it matches the solo reach's shape and its
  `min_join` gate, and its `sig_req[n]` read is in bounds because `r.sig` is sized to `r.ids.size()` and
  `load_pictures` only writes `sig[i]` for `i < ids.size()` without resizing (`:15487`, `:2156-2167`) - the same
  assumption the pre-existing admit loop makes at `:15265-15266`.
- **The plan's "past `slot_min/2`, as solo"** is implemented literally as `slot_min / 2` passed at `:15281`
  (`REPORT-bl16:61` OQ1: ik2 solo has no half-threshold). Matches the plan's words.
- **The plan's "take the chosen slot (still saving its old conversation first)"** is what `:15292-15318` does, and
  the save-first's `from_this_slot` is `bestL == S.hist.size()` (`:15310`) - the same test the bl15 overwrite path
  makes with `L` (`:15390`), and `L == bestL` at that point. The case it could worry about (the head wins with
  `bestL == S.hist.size()`, so the rule declines to save a conversation about to be overwritten) loses nothing:
  `bestL == S.hist.size()` means the request's own `ids` carry the whole held conversation, and `join > bestL`
  means the head's file carries it as a prefix too.
- **`ur == -1` and `whole_join` are coherent** - `whole_join` (`:15322`) is true only when the join is the whole
  conversation's end *and* the request goes past it, so the exact-end shape takes the partial branch and the
  snapshot it needs; a re-send of a *completed* solo conversation (whose end snapshot `park_active` takes with
  `last` cleared, `:14643-14648`) joins at the highest earlier place instead, per `slot_persist.hpp:53-55`'s
  `pt.first < ids.size()` arm, and reads its tail over the restored prefix. That is the efficient answer, not a
  miss.
- **Feature OFF is unchanged.** `save_ok` (`:14344`) equals `conv_ok` (`:14343`) at `g_par <= 1`, and `slot_dir`
  (`:14347`) is `""` without `SAGUARO_IK2_SLOT_DIR` either way; `slot_on` stays false (`:14363`, `:14496`), so the
  head scan (`:15276`), the read-back (`:15292`), bl15's save-first (`:15389`) and the QUIT save (`:15666`) are all
  skipped. `keep_n` still keys off `conv_ok`, so the RAM keeping is solo's alone. The one line that runs regardless
  of the folder is `sn.last.clear()` (`:15250`) - under `--parallel` without bl16's read-back nothing ever writes a
  non-empty `sn.last` into that ring (the four writers above), so it is a no-op on an empty vector: no observable
  change.
- **Locks, threads, stdout.** The change adds no lock and no thread. `admit` runs with `in_m` released (held only
  at `:15002-15033` on the input thread and `:15503-15508` on the serve thread, unlocked at `:15508` before the
  admission loop), so no nested acquire of the non-reentrant mutex; `g_wd_busy`/`g_beat` are atomics. Every new
  output - the read-back's `say` lines (`:15301`, `:15313-15317`, `:15365`) and the `ERR`+`DONE` pair
  (`:15351-15356`, `fflush`ed, matching the existing multi refusals at `:15481`/`:15491` and the server's handling)
  - runs on the serve thread like every other line, so no interleaving; `say`'s stderr-then-stdout-with-flush shape
  (`:14350-14353`) is unchanged.
- **No generated file in the diff.** `serve/qfn_engine.py` and `serve/server.py` are absent (`git diff --stat`), so
  there is nothing to re-extract through `tools/saguaro/extract_qfn_engine.py`. The CMakeLists change is purely
  additive - `5 0` on `--numstat`, zero removed lines - so the first round's indentation nit is genuinely reverted
  and bl15 step 2's re-indent of the `ik2_tier_test` block is gone; the new block sits at `CMakeLists.txt:432-436`.
- **No paths outside the repo, no secrets.** The only out-of-tree string in the diff is prose in
  `ref/REPORT-a2-parity-127.md:4` naming a1's worktree as off-limits (disclosed, and nothing reads it); the diff
  carries no credential, key or token. `FIX-REPORT.md` and `REVIEW-RESULT.md` are committed, which is the house
  pattern here (354 and 187 other commits across the branches carry each); the plan's "never commit REPORT/PLAN
  files" rule holds - `PLAN-bl16-*`/`REPORT-bl16-*` are uncommitted (shared `info/exclude`). No attribution
  trailers on any of the 15 commits, single author.
- **The docs the first round asked for are now accurate.** `docs/INKLING2-MINI.md:171-174` carries the
  `SAGUARO_IK2_SLOT_MIN` qualifier the busy-slot code has (`:15684-15688` skips and says so), and
  `docs/INKLING2.md:611-614` now says the files are read back at a start both ways. `docs/FEATURES.md:481`'s Inkling
  cell matches `:15389-15397` and `:15666-15706`. The bl16 plan carried no docs step, so this is disclosure, not a
  miss against the plan.

## What was verified by running (CPU-only, one at a time, inside this worktree)

- **Build current at HEAD**: `nice -n 19 ninja` on the ten ik2 targets, `rc=0`. It was *not* current when I started
  (`slot_persist.hpp`'s trailing-newline commit postdated the objects), so this recompiled `ik2_main.cu` and
  `ik2_slot_persist_test` - which also confirms the `sn.last.clear()` fix is in the binary I tested, its source
  edit (21:47) predating the objects (21:49) and the commit (21:50). Config per `CMakeCache.txt`:
  `CMAKE_CUDA_ARCHITECTURES=75`, `CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`, `MAYA_ENABLE_CUDA=ON`,
  `MAYA_BUILD_TESTS=ON`, Release. **No GPU touched** - compilation only, no binary run.
- **Warnings**: 6, all pre-existing `warning #177-D` (unused function/variable) at `ik2_main.cu:217, 1953, 3943,
  3951, 4022, 6970` - none inside any region the diff touches (`14336-14350`, `14660-14740`, `15162-15200`,
  `15247-15400`, `15658-15710`). No other warning, no error (`scratch/review-build.log`).
- `ctest --test-dir scratch/build -R ik2` with `TMPDIR=scratch` (inside the build tree): **5/5 passed** -
  ik2_tier_test, ik2_slot_persist_test, ik2_metal_ref_test, ik2_gguf_ik2_test, ik2_metal_engine_test. Matches the
  REPORT's claim.
- `./ik2_slot_persist_test`: `ok`. `./ik2_plan_test`: `ok`. `./ik2_cpu_test`: `all passed` (nvfp4 rows K
  64/1152/2304 avx+scalar, chunk == whole, one expert through the 7-thread pool).
- The test's bl16 checks were re-read against the rule and hand-evaluated: whole / below-threshold (min_join 10 and
  9) / diverging / place-past-start / ends-exactly with and without logits / sig-mismatch / empty head / the admit
  comparison (`j_at == 6` does not beat `bestL == 6`, `j_past == 10` does) - all correct
  (`tests/ik2_slot_persist_test.cpp:51-87`), including the plan's "admit prefers a folder head longer than every
  slot".

## GPU tests for the manager (built, NOT run here)

- `scratch/build/ik2_kernels_test`, `scratch/build/ik2_off_test` - not ctest-registered; run via the card harness
  (e.g. `t4_check.sh`). Both are current at HEAD from the build above.
- The bl15+bl16 card batch (the plan's): restart the `--parallel 3` engine, resend each of the four conversations'
  next turn - PP `cached=` equals the saved length, greedy answer equal to the pre-restart continuation for a temp 0
  turn; watch for `read back a saved conversation of N tokens into slot s in X ms` and the save lines. The `X ms` of
  the largest conversation is the plan's step-4 measurement, and should be recorded against
  `SAGUARO_IK2_WATCHDOG_S` (600) per the first observation above.
- The shape that exercises the fixed path (the first round's note, now that the fix has landed): the batch's four
  conversations are multi-saved and carry no `last`, so it neither catches nor is corrupted by the stale-logits
  bug. To exercise it: read back a *solo-saved* file under `--parallel`, let the ring turn onto that slot
  (`n_snaps - k` prompt completions), save (overwrite or QUIT), restart, and send a request ending exactly at the
  saved place - it must re-read its tail, not answer from the read-back's logits.
- One more the batch can pick up cheaply, given nit 1: a folder head whose file the engine did not write (a legacy
  or truncated `.ik2c`) must produce `a saved conversation could not be read` or a silent fall-through to the slot's
  own state - never an engine crash. That is the only input shape that reaches `snaps[-1]`.