# REPORT-port-piped-loan-graph - the pipelined window launches the wrong graph while a prompt borrows expert slots (Strata PR 9342)

Base: saguaro/q1-rel-136-rc4 (v1.3.6-rc4, cb90505ea7). Four code commits + this report (force-added past the
shared REPORT-*.md exclude, the house way cf. 3ed8498dad). No GPU touched: no CUDA/HIP test binaries, no engine,
no nvidia-smi; the card tests are the manager's (section 6). Scratch under ./scratch only; no sub-agents; no
questions asked; every path relative.

## 0. The source diff is not in this worktree

The plan names `plans/q1/upstream-1211/diffs/strata-9342.{diff,md}` as the source. Those files are **not** in the
worktree, not on any branch, and not anywhere in the git history (`git log --all -- '*strata-9342*'` and a
per-commit `git ls-tree` sweep over the recent history both come up empty; `ref/` carries no such file). The step
"copy the named diffs/notes into your worktree first" therefore had nothing to copy. The port below follows the
plan's own description of the bug and of our tree's code (the plan's line numbers - pl_launch ~5514,
capture_all ~5455, fl_ext_ ~5565 - match engines/qfn/src/core/verify.cpp at HEAD exactly, which is what the plan
was written against). If the manager has the real strata-9342 diff, the one thing worth cross-checking is whether
upstream stored the launch decision (as here) or re-refreshed at service time; see open question Q1.

## 1. What was ported, and what differs from theirs

**The bug (Strata PR 9342's symptom, seen here on the 4-T4 split 12-05 as a #267 abort):**
`pl_launch()` never called `refresh_ar()`. It captured/launched `exec_[lv()][T]` only - the variant `capture()`
had stored under whatever `ar_off_` held when the last `run()` / `stage_batch()` refreshed it (and `capture_all()`
took every size once, under the verdict it found then). `service()`, meanwhile, decided by the **live** `ar_on()`
at service time. A prompt borrowing expert slots (or a VRAM shrink, or an adaptive swap) marks the host residency
table -1; the next `refresh_ar()` anywhere flips `ar_off_`. A pipelined window launched under the stale verdict
runs the zero-doorbell graph (it plans from the device's residency table alone and raises no host doorbells) while
`service()` - reading the live flag - takes the doorbell branch and waits for layer rings that graph never raises
(or the reverse: the doorbell graph waits for flag layers the server now believes it must not raise). The window
dies on the 20 s timeout at its first layer - "verify: timed out at layer 0" - its GPU waits are released and the
GPU finishes: #267. 17 of 50 jobs failed there, 0 of 50 after.

`run()` / `prelaunch()` already chose `exec_nr_` by `ar_off_` at their launch (verify.cpp:3594, 3625, 3737, 3750);
the pipelined path did not, and neither did the batch path's service side.

**The fix - one decision at launch, stored, served by the stored decision:**

- `pl_launch()` (verify.cpp:5525): `refresh_ar()` first, then the verdict is taken once
  (`const bool fl_ar = ar_on()`), stored in the new `fl_ar_`, and the launch captures/launches the variant that
  verdict names (`fl_ar ? exec_[lv()][T] : exec_nr_[lv()][T]`). The re-capture paths take the needed variant: the
  pre-launch stale check drops and re-captures under the same fresh `ar_off_` (no window is in flight on this
  verifier there - the `fl_active_` check above - so the capture is allowed), and `solo_gated_launch`'s
  recapture calls `capture(T)`, which reads the same `ar_off_`. `fl_ext_` takes the stored verdict
  (`!fl_ar && external_window()`), so an external server is only started for a doorbell window. The
  `launched_[lv()][T]` / `launched_nr_[lv()][T]` cold-first-launch bookkeeping `run()`'s `early_ple_flag_mode`
  reads is now set for the launched variant (pl_launch launched the graph; it is no longer a cold first).
- `service()` (verify.cpp:5617, 5635): both decision points - the no-ring-yet fast path and the zero-doorbell
  branch - read the stored `fl_ar_`, never the live `ar_on()`.
- `ar_on()` (verify.hpp:626) now reads the new header-only helper `window_zero_doorbell(all_resident, ar_off)`
  (include/strata/core/window_graph.hpp) - the pure form the CPU test pins. Semantics identical
  (`all_resident_ && !ar_off_`).

**The batch path has the same mismatch - fixed too (plan step 1's "fix it there too if so"):** yes, it did.
`stage_batch()` decides once (its `refresh_ar()` at verify.cpp:4744, the `bkey`'s top bit, `record_window`'s
`ar_on()` shapes) and `batch_launch_rows()` replays that graph - but `batch_serve()` re-read the **live** `ar_on()`
at service time (its PLE-flag raise and its per-layer loop break) and `batch_poll()`'s external-serving hang check
skipped on the live `ar_on()` too. The server thread (StageServe, generate.cpp:1828) and the pump thread are
different threads, and `ar_live()` (generate.cpp:26303, the request thread) can flip `ar_off_` under a served
window - the same launch-vs-service hole. Fix: the new `b_ar_` atomic (verify.hpp:484-490) - `batch_launch_rows`
stores `ar_on()` with the rows, **before** `b_k_` resets (`batch_serve` reads `b_k_` first, then `b_ar_`, both
acquire, so a server that sees the new window's count also sees its verdict); `batch_serve` and `batch_poll` serve
the stored verdict. The Metal branch stores it too so `batch_serve`'s shape is unchanged there (under Metal the
verdict is inert: `b_steps_` is 0 and the loop breaks at once, as before).

**What differs from theirs:** unknown in detail - the diff is not in the tree (section 0). What is ours: the
helper header + CPU test (their PR presumably had no test), the batch-path half (the plan asked whether ours has
it; it does, so it is fixed here), the `launched_` bookkeeping, and the `fl_ext_` stored verdict. Our names are
`SAGUARO_*` throughout (no new STRATA_*/MAYA_*/BASALT_* names); the fix adds no switch.

## 2. Plan step 1: the live paths that reach pl_launch today

- **`read_windows_pl`** (generate.cpp:25150; `pl_launch` at 25189/25208, `service` at 25194/25213): the
  `--pipeline-windows` prompt read - one thread, launch and service interleaved per parity verifier, plus
  `pl_drain` (generate.cpp:12140, `service` at 12149) which serves whatever is in flight at a checkpoint/park.
- **The pipelined decode loop** (generate.cpp ~26952-27330; `pl_launch` at 27280/27310/27329, `prestage` at
  27262, `service` via `pump0` at 26960): `--pipeline-windows` decode, A/B speculative windows across the stages.
- **SAGUARO_STAGE_SERVE / `fl_ext_`**: `pl_launch`'s external-server hand-off - the StageServe thread serves the
  doorbell layers through `serve_external()` (generate.cpp:1832); `service()` delegates via `fl_ext_`. The
  external server itself reads no `ar` state (it serves whichever rings arrive), so it needed no change; the
  `fl_ext_` decision now takes the stored verdict.
- **SAGUARO_PIPED_CONCURRENT / SAGUARO_SLOT_ADMIT**: the prompt is read on a thread of its own while the main
  thread keeps the slot groups decoding - on the **batch** path (`batch_launch_rows` / `batch_serve` /
  `batch_poll`), not `pl_launch`. Its design comment (generate.cpp:25584) says the borrowed slots "were lent
  before this read with nothing in flight" - but `pl_launch` never refreshed `ar` at all, so even a loan set up
  cleanly before the read launched the zero-doorbell graph under a stale verdict; and the batch path's live
  `ar_on()` service reads (fixed here) were exposed to `ar_live()` / the next `stage_batch`'s refresh landing
  under a served window. This is the path the 4-T4 split's #267 abort sat on.

`run_batch` (the batch path above) **had the same mismatch and is fixed** (section 1, second bullet).

`run()` / `prelaunch()` (the serial and overlapped-split solo paths) were left as they are: they decide at launch
(`refresh_ar()` at verify.cpp:3656, the variant picked inside the gated launch) and serve on the same thread with
no `refresh_ar` in between on that verifier - the only cross-thread `ar` writer is `ar_live()` (generate.cpp:
26303), whose caller `merge_from` is gated off for `pipe`/`batch_mtp` and documented as "the serial loop with
nothing else reading its windows". See open question Q2 for the robustness note.

## 3. Files changed (four commits, named paths, no attribution lines)

- `76ef137d76` - batch path: `engines/qfn/include/strata/core/verify.hpp` (`b_ar_`), `engines/qfn/src/core/verify.cpp`
  (`batch_launch_rows` x2, `batch_serve` x2, `batch_poll` x1).
- `32d558dd9b` - pipelined path: `engines/qfn/src/core/verify.cpp` (`pl_launch`, `service`),
  `engines/qfn/include/strata/core/verify.hpp` (`fl_ar_`, `ar_on()` -> helper), new
  `engines/qfn/include/strata/core/window_graph.hpp` (`window_zero_doorbell`, header-only).
- `0470f11eb5` - test: new `engines/qfn/src/core/window_graph_test.cpp`, `engines/qfn/CMakeLists.txt` (registered
  beside `window_evict_test` in the `SAGUARO_BUILD_TESTS` block).
- `e377916d6e` - docs: `NOTICE.md` (Strata PR 9342 credit under the existing Strata MIT credit), `CHANGELOG.md`
  (one user-word line under a new unreleased 1.3.6 section above rc4's).

`serve/qfn_engine.py` untouched (a C++-only change; no `engines/qfn/serve/server.py` edit, so nothing to
re-extract). Licenses checked as the plan asked: the top `LICENSE` (Project Maya, "Peasant Smith and the Project
Maya contributors") and `engines/qfn/LICENSE` (Strata, "Niko1221 and the Strata contributors") are **both MIT** -
Maya's is MIT here, not Apache; the plan's "Maya Apache" caution does not apply to this tree.

## 4. Tests run and their results (all CPU, one at a time)

- `window_graph_test` (the plan's step-3 test): built standalone the house way
  (`g++ -std=c++20 -Wall -Wextra -Werror -O2 -Iengines/qfn/include`), run `CUDA_VISIBLE_DEVICES= nice -n 19`:
  **14 checks passed, rc 0**. It pins the helper's truth table and the stored-decision shape: a residency change
  between launch and service (the loan landing, the give-back landing) keeps the launched decision, while a live
  `ar_on()` read would flip the window - the bug.
- `engines/qfn/src/core/verify.cpp` host syntax: `g++ -std=c++20 -fsyntax-only -Wall` - **rc 0**, the only warning
  the pre-existing unused-variable in `raise_flag` (verify.cpp:4100), present at HEAD too (checked with
  `git show HEAD:...`). Run three times: at the step-1 state, at the step-2 state, and at the final tree.
- CUDA syntax: `/usr/local/cuda/bin/nvcc -std=c++20 -c -x c++` of `verify.cpp` (CUDA 13.1) - **rc 0**. (The plan's
  "new build dirs only" respected: no cmake build dir was reused or created; the object went to
  `scratch/port-piped-loan-graph/`. `verify.cpp` is host C++ in the CUDA build - `strata_engine`,
  CMakeLists.txt:856 - so the host pass is its CUDA-build compile.)
- **HIP syntax check: not runnable here** - no ROCm on this host (`/opt/rocm` absent, no `hipcc`), and
  `tools/hip_syntax_check.py` needs it. Precedent (2d7d3edfbd) leaves it to a ROCm host. The change is plain host
  C++ (one pure header, two atomics, a bool member, no CUDA/HIP-specific syntax), and `verify.cpp` compiles in the
  HIP build too - the risk is low, but the gate is owed (section 6).
- Not run (no GPU, no ROCm, no network): the full cmake build, the ctest suite, `test_repo_tidy` / release gate.

## 5. Plan step 4: the VRAM / host cost of the second capture set on the split

**The fix adds no new captures.** The second set (`exec_nr_`, the doorbell variant) already exists and is already
paid for today: `run()`'s `capture(T)` (verify.cpp:3665), `prelaunch()`'s (3606) and `stage_batch`'s
`capture_batch` (keyed by `bkey`, whose top bit is the variant - so a batch layout can hold both variants, bounded
by `batch_graph_limit_`) capture it lazily whenever a loan is in flight. Before this fix the pipelined path simply
never captured it (it always launched `exec_` - the bug). After the fix, the first pipelined window under a loan
captures `exec_nr_[lv()][T]` for that size on demand - one capture per (level, size) actually used under the new
verdict, lazily, exactly as `run()` has always done.

- **VRAM:** a `cudaGraphExec_t`'s device+host footprint is not measurable without a card. What is known: the sets
  are per `[level][T]` with `T <= max_t_` (8, or 64 with `SAGUARO_BURST_WIDE`; `kVerifyGraphSlots` = 65), and the
  capture path already prints its bracket - "saguaro verify: capturing the %d-token window (CUDA%d: %zu MiB of VRAM
  free)" (verify.cpp:3044). On the split (two stages), each stage's verifier carries its own pair of sets; the
  second set's cost is the first set's cost (same recorded kernels, different plan/doorbell nodes). A host-epoch
  bump (`drop_host_graphs`, verify.cpp:3478) frees **both** sets and they re-capture lazily - unchanged by this fix.
- **Host:** one capture per (level, size) on the first window that needs the other variant; a capture synchronises
  its verifier's stream (`begin_capture`/`end_capture`), so the first loan window pays a capture stall on the pump
  thread - the same stall `run()` has always paid under a loan. Captures are not allowed with a window in flight on
  that verifier: `pl_launch`'s `fl_active_` check (verify.cpp:5527) guarantees the pre-launch capture is outside a
  window, and `solo_gated_launch`'s recapture runs between the launch attempts of the same window, as before.
- **To put numbers on it (manager's card):** the diff of "MiB of VRAM free" across the first loan window's
  "capturing" line, and the count of "capturing" lines before/after a loan episode, per stage - section 6.

## 6. The manager's GPU list (nothing GPU was run or built here)

1. **Build** (new build dirs): the sm_75 CUDA build of `saguaro-qfn` (the plan's base toolchain), and the gfx1201
   HIP build + `python tools/hip_syntax_check.py --rocm ...` on a ROCm host (the one gate not runnable here).
2. **`ctest -R window_graph_test`** in the new build dir (the CPU test, registered; passes standalone here).
3. **The incident's scenario - the 50-job benchmark on the 4-T4 split**: concurrent prompt reads borrowing expert
   slots beside decoding groups (`SAGUARO_SLOT_ADMIT=1`, and/or `SAGUARO_PIPED_CONCURRENT=1`), `--pipeline-windows`
   on. Before: 17 of 50 jobs failed with "verify: timed out at layer 0" + #267. Expect 0 of 50. Watch stderr for
   "timed out at layer", "never rang", "#267", and the `refresh_ar` line "layers [a, b) have experts out of VRAM
   ... the doorbell graph runs the windows" flipping back to "... 100% VRAM resident again ...".
4. **First start / all-resident regression:** a clean start and a lone chat decode (zero-doorbell path unchanged -
   the stored verdict equals the live one when nothing moves); `SAGUARO_VERIFY_TRACE=1` shows the window's
   WINDOW/LAUNCHED/SERVED breadcrumbs.
5. **Loan A/B on the pipelined path:** `--pipeline-windows` decode beside a long prompt read (the loan), with
   `SAGUARO_PIPELINE_TRACE` on: the loan window's LAUNCHED must be followed by SERVED lines (doorbell service),
   not a 20 s TIMEOUT; repeat with the give-back landing mid-read.
6. **The second capture set's cost (section 5):** VRAM-free diff across the first loan window's "capturing" line
   per stage, and the capture-line count over a loan episode.
7. The standing release gate (`tools/test_release_gate.py` etc.) on the merged tree - `test_repo_tidy` will see
   this REPORT force-added past the shared exclude until the next merge drops it (disclosed, per 3ed8498dad).

## 7. Open questions

- **Q1.** The strata-9342 diff/notes are not in the tree or its history (section 0). If the manager has them,
  cross-check the upstream fix's shape (stored decision vs re-refresh at service) and whether upstream touched the
  batch path too.
- **Q2.** `run()`'s prelaunched path reads `ar_off_`/`ar_on()` live at serve time (verify.cpp:3697/3716/3799 and
  the `pre` branch): safe today because nothing refreshes `ar` on a verifier mid-window on the serial/chain path
  (section 2), but the stored-decision pattern (`prelaunched_` already pins the variant's *choice* indirectly)
  could carry it for robustness. Left as is - out of scope.
- **Q3.** The pipelined path never checks `h_plan_err_` after a window (`run()` does, verify.cpp:3953/3980, #871):
  a loan landing **mid-window** on a launched zero-doorbell graph sets the device plan error and nobody reads it on
  the pl path. Pre-existing gap, untouched by this fix (the fix makes the launch/service decision consistent; the
  mid-window loan case is #871's per-window refresh's job). Follow-up candidate.
- **Q4.** `batch_serve`'s entry PLE-flag raise happens before its loop: if a new zero-doorbell window is launched
  while a call is mid-flight, the raise lands on the server's next `batch_serve` call (the StageServe loop keeps
  calling while `batch_busy()`). Behaviour unchanged from before this fix; noted for completeness.
- **Q5.** This REPORT is committed per the operator's instruction although the plan says "uncommitted" - the
  instruction wins, per the int-136e precedent (3ed8498dad).