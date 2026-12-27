# mac-read-turns-review-143 - review report

Verdict: **TAKE WITH FIXES** - the two fixes are applied on this branch (55a9032aea, d1499ffec5);
the reviewed commit 25e3dad9d0 itself is sound except for the two gaps below.

Base: `saguaro/q1-mac-read-turns` (25e3dad9d0, one commit on 10f5843da1). CPU only: no card run,
no engine, no `nvidia-smi`/ROCm load. Builds/tests in `scratch/`.

## Step 1 - default on exactly when the staged source alone makes the slots wait

Yes, with one log gap, now fixed. `default_on(hip, metal) = !hip` (engines/qfn/include/saguaro_qfn/program/read_turns.hpp:30);
`kDefaultOn` takes the HIP arm first, then Metal, else CUDA (read_turns.hpp:31-37), so HIP stays off
and CUDA is unchanged. The default only bites where `on()` is called with `file_only`:
unset/empty falls back to `dflt && file_only`, any other value is `atoi(e) != 0` (read_turns.hpp:41-43) -
so an explicit `SAGUARO_READ_TURNS=0`/`1` wins over every default, and `1` on a non-serial setup still
does nothing, because `turns_apply` requires `adm_serial != nullptr` (generate.cpp:21280-21282).
`file_only` is `serial_by_file_only` (engines/qfn/include/saguaro_qfn/program/batch_read.hpp:123-127):
`staged_source` (`srcp == &src && src.stages_blobs()`, generate.cpp:14288) and PLE scratch, with no
other `concurrent_read_off` reason. Both call sites (generate.cpp:14310, :21280) use it.

Gap: when off (HIP, a further reason, or explicit `=0`) nothing was logged - only the `on` line existed,
beside the preceding "the slots waiting for each read" line (generate.cpp:14307). Fixed in d1499ffec5:
the serial case now also prints the plain "do not take turns (SAGUARO_READ_TURNS=1: on)" line.

## Step 2 - the price, and starvation

Price: a leg runs at least `kReadMs` (2000 ms, 1000 ms for a sized chunk) before giving way
(read_turns.hpp:54-56); the answer turn is `min(leg, kAnswerMs)` (10000 ms), a fresh answer at most
`kAnswerMs` (read_turns.hpp:70-73). On the Mac the small-chunk sizing is compiled out
(generate.cpp:21591-21594), so legs are the read's own chunks (~3.4 s measured): per leg the wall time is
at most `leg + min(leg, 10 s)`, i.e. at most 2x the leg once the first fresh turn (up to 10 s) is
amortised - matching the M2 Max numbers (347/187 and 341/174, ~1.9x) and the test's `l_on <= 2 * l_off`
(read_turns_test.cpp:138-141). The P40 run's 223/109 is a shade over 2x; the first fresh turn is the
only term the per-leg bound does not cover.

Two answers: no double budget. One `answers_turn` pumps all batch slots (generate.cpp:21288-21309), and
`answer_ms` is capped by `kAnswerMs - waited`, where `waited` runs from the long read's own last chunk
(`pj.t_ran`, generate.cpp:23013, 23028-23029) - a second fresh answer cannot push the wait past 10 s
from that chunk (`still_fresh`, read_turns.hpp:75-77).

A stream of short chats: each preempting admission must be at most half of the read in flight's
remaining length (`adm_find_short`, generate.cpp:20402-20413), so successive preemptors halve and the
chain is bounded geometrically - not indefinite starvation, but also no absolute seconds bound: a
pause waits at most 10 s plus the rest of the one shorter prompt then in flight (the SETTINGS wording).
The test pins the per-job accounting: `longest_wait(true, ...) <= kAnswerMs + 9*2*2000` for its
9-chunk model, and shows the old any-read accounting starves (read_turns_test.cpp:48-74). A stuck turn
(no slot could decode) sends the read on for `kStuckReadMs` (30 s) in full chunks (read_turns.hpp:23, 54-56, 61-62).

## Step 3 - a lone read never stops (for turns)

Yes. `read_gives_way` is only called with `batch_on()` (any active slot, generate.cpp:15126, 21630-21632),
`small_chunk` is guarded by `batch_on()` (generate.cpp:21592), and the paused-resume path requires it
too (generate.cpp:23026). No active slot: no give-way, own chunks - pinned by
read_turns_test.cpp:102, 119 and the lone simulation (132-133). Two exceptions are not turns:
a shorter admission (`adm_find_short`, generate.cpp:21624) and a BSTOP pause through the same
`stop_at_chunk` hook (generate.cpp:21555-21558; read_stop.hpp:19) - pre-existing BYIELD/stop behaviour.
An active slot that cannot decode is not a lone read: it takes the 30 s stuck rule.

## Step 4 - a test for the default with the variable unset, per build kind

It was missing. `default_on(false/true, ...)` for all three kinds was pinned, but `kDefaultOn` - what
`on()` actually falls back to - was only compared with itself (`on(nullptr, true) == rt::kDefaultOn`).
Added in 55a9032aea: per build kind (`SAGUARO_USE_HIP`/`SAGUARO_HIP_GFX906`, `SAGUARO_GPU_METAL`,
else CUDA/plain), pin `kDefaultOn` and the unset/empty paths through the default argument, with and
without the file source alone.

Results, one at a time: plain 55 checks, 0 bad; `-DSAGUARO_GPU_METAL=1` 55 checks, 0 bad;
`-DSAGUARO_USE_HIP=1` 55 checks, 0 bad. A mutant (Metal expectation flipped) fails as required.

## Step 5 - merge with saguaro/q1-merge-142c

Clean. `git merge-tree --write-tree HEAD saguaro/q1-merge-142c` exits 0 with no conflict files
(tree 4467043bb5). The old-form `merge-tree` shows only "changed in both" auto-merges for
`config/names.csv` and `engines/qfn/src/program/generate.cpp` (disjoint hunks); the merged tree keeps
the Mac `SAGUARO_READ_TURNS` default and `default_on` unchanged.

## What changed (this review, 2 commits)

- `engines/qfn/src/program/read_turns_test.cpp`: pin the compiled-in default per build kind (55a9032aea).
- `engines/qfn/src/program/generate.cpp`: log the off case when the slots wait (d1499ffec5).

`serve/qfn_engine.py` untouched; no switch added.

## Builds (compile only, no GPU load)

- HIP: configured once via `tools/hip_syntax_check.py`'s `prepare`/`run_configure` (gfx1201,
  syntax toolchain, pinned ggml; 673-entry database), then `-fsyntax-only` via its `entry_command`
  for the only changed file with a HIP part, `engines/qfn/src/program/generate.cpp` - rc 0.
  The full 668-file sweep was not run (integration runs it once).
- CUDA: configured with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  `-DCMAKE_CUDA_ARCHITECTURES=75` (958-entry database), then `-fsyntax-only` on
  `engines/qfn/src/program/generate.cpp` from its `compile_commands.json` entry - rc 0.
- `read_turns_test.cpp` has no HIP entry (the HIP configure sets `MAYA_BUILD_TESTS=OFF`); it is
  header-only and was compiled directly under all three defines instead.

## Open questions / manager's checks (not run here)

1. Mac, variable unset: the start log shows "the slots waiting for each read: an expert source that
   stages its blobs" and the turns-on line (or the new off line if another reason is present).
2. Mac, lone read: time it - the author did not (ref/MAC-MESSAGE.txt:12); code says it keeps its own
   chunks, so it should match the `off` runs.
3. HIP stays default-off (unmeasured); CUDA/HIP full builds and the HIP sweep (integration).
4. A stream of short chats longer than the tested 9-chunk model: confirm the 10 s + one-short bound
   live, and whether `longest_wait`'s model should be extended.
