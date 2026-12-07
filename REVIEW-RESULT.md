# REVIEW-RESULT.md - bl49 (Inkling 2: the CPU lane's size self-tuned on the answers' own tokens + load awareness)

**Verdict: MERGE-WITH-NITS** - no correctness bug found; the port is faithful to upstream (checked against the
upstream commits kept in this repo's object store, not just the report's description); the plan's CPU test passes
and `saguaro-ik2` builds clean at HEAD. The nits are all in the REPORT's wording or cosmetic; none blocks the merge.
The GPU behaviour is for the manager's card batch (listed at the end).

Reviewed: `git diff 787bbb30ae92f11b535138bbd6fdb074f922e3e4..HEAD` (10 files, +1022/-12: CMakeLists.txt,
docs/SETTINGS.md, src/hy4/hy4_lane.{hpp,cpp}, src/ik2/ik2_lane.{hpp,cpp}, src/ik2/ik2_lane_tune.hpp (new),
src/ik2/ik2_main.cu, tests/ik2_lane_tune_test.cpp (new), REPORT-bl49-ik2-lane-selftune.md) against
PLAN-bl49-ik2-lane-selftune.md and REPORT-bl49-ik2-lane-selftune.md. Commits: 37b75f05c (step 1, worker-own-copy,
ik2_lane.cpp only), 85ab94aba (step 2, the trial + the lane's machinery + the test + the doc row), 420b7fe65
(step 3, the load rules), f391562f5 (the REPORT) - one step per commit, as the plan asks.

## What was checked, and how

**Faithfulness to upstream (the plan's central rule: ported by hand, never merged).** The upstream commits are in
this repo's object store (`git cat-file -t` confirms 180ebe40c, e3161035d, a9132b27d, d16c7f7a1, 9a80ef01c,
fbec109ea, 87921685a), so the port was diffed against them, not taken on trust:

- Step 1, src/ik2/ik2_lane.cpp:786-843 `Server::compute` - the worker-own-copy change is 180ebe40c's text
  verbatim (the `jobs` counter, the `thread_local Own`, `local(xin, C_, -1)` for the gate/up pieces only when
  `parts_ > 1`, `local(hk, F_, k)` for the down pieces unconditionally).
- Step 2/3's lane machinery, src/hy4/hy4_lane.cpp:346-377 `cpu_times_own`, :428-449 `Lane::set_active/active/cpus`
  and src/ik2/ik2_lane.cpp:779-783 - fbec109ea's text verbatim.
- The trial: src/ik2/ik2_lane_tune.hpp's `block/climb/round/take/begin/others/mean/diff/drop` and ik2_main.cu's
  `lane_tune_size/break/cpu/setup/done/round/round_begin/round_dirty/token` (:7060-7270) against upstream's
  ik2_main.cu at fbec109ea (:6419-6786): every `kLt*` constant identical (6/2/32/4/40/16; 1.4/1.08/0.015/0.0075/
  0.004/0.02; 1.25/0.75/1.0; 2000/300; 1500), and every rule identical - the climb's Retry/Cut/Redo, the round's
  best-block early drop (`kLtFar`, never after one round, never a kept size in a look again's first rounds) and
  mean/se late drop (`2.5 + 6.0/R`), the end (`kLtTol`/`kLtRes`/`kLtMaxR`), `take()`'s smallest-within-noise and
  the `kLtTop` gate on `logi - 1`, the up/down round alternation, the wait/quiet/beside flow, the reduction floor
  (`max(max((pick+1)/2, min(pick, phys-1)), pick - max(0, need))`, fbec109ea's floor replacing 9a80ef01c's). The
  only differences are the `IK2_*` -> `SAGUARO_IK2_*` names and the decisions extracted to a header so the CPU test
  reads them (the engine asks the header for every decision; nothing is duplicated inline). The extraction is
  faithful: upstream's inline climb block (up :6756-6773) is exactly the header's `climb()` plus the engine's
  switch, with the same `n = j` effect (after `drop` down to j, `cand.size() == j`).
- The omission of `relax()` / `IK2_LANE_WAIT` (up :6447-6449, ik2_lane) matches the REPORT's Notes: not among the
  plan's steps, and nothing in this tree calls it (the build is clean, so no dangling reference).
- Upstream 87921685a (decode mode under forced `IK2_TIER_ORDER`): not ported, as the REPORT says - this tree's
  `ik2::tier::forced_order` has no decode-mode prediction block in ik2_main.cu for it to touch (grep: no hit).
- Hook sites match upstream's one for one: lane_init's tail (ik2_main.cu:7430-7436 vs up :6945-6951), the start
  line's `active()` (:7439 vs up :6954), `fast_token`'s `lane_tune_token(out_mode != OutMode::kNone)` (:7456 vs up
  :6971), `fast_block`'s break (:8282 vs up :7736), `forward`'s (:9798 vs up :8942), the two request-start sites
  (:15629, :15868 vs up :14360, :14611). `SAGUARO_IK2_LANE_THREADS` unset -> `threads < 0` at :14332, and the
  explicit-threads path resets `g_lt` (:7434-7436).

**Correctness of the new code beyond faithfulness (the port could still be wrong in our tree):**

- The calib round-trip: `lane_tune_done` writes `key now_pick ms_take ms_best R noise 0 0 0` (ik2_main.cu:7124-
  7126); `lane_calib_read` (:6995-7009) parses it back with `th = now_pick` (the kept size, guarded `th > 0`) and
  `fetch[0] = R` - which is exactly what `lane_tune_setup` reads (`kept`, and `d.fetch[0] >= kLtMinR` for the next
  check interval, :7082-7096). The size key (`...|size|h<host_pct>`) cannot collide with the base lane-cost key,
  and the `SAGUARO_IK2_CALIB=0` path (`path == "0"`) is guarded on both read and write.
- The worker-own-copy is race-free: `parallel_for` is synchronous (hy4_lane.cpp:521-531 - the caller waits for
  `done == n` and `active == 0` before returning), so the gate/up pieces' `h_` writes all complete before the down
  phase copies `hk`; the copy reads the same values the in-place read would, so the same bits. `job` is a monotonic
  function-local static (thread-safe magic static), unique across lanes and threads, so a worker's `thread_local Own`
  can never mistake one job's input for another's; the `k = -1` marker cannot collide with an expert index.
- `set_active` while a job runs cannot deadlock the lane: items are drained by `fetch_add`, so the workers still
  under the limit take them all, and the caller itself works too (hy4_lane.cpp:528); `lane_tune_size` clamps to
  >= 1 anyway (ik2_main.cu:7059-7062).
- `Server::set_threads` inside `lane_tune_setup` (:7083) recreates the lane while the Server's polling thread is
  idle - no job has been issued yet at lane_init's tail; the same pattern the existing timing code already uses
  (:7342, :7353).
- Locks: the only new lock acquisition is `Impl::set_limit` taking `p->mu` alone (hy4_lane.cpp:166-170) - no
  nesting of a non-reentrant lock anywhere in the new code; `lane_tune_size` is called from the decode thread with
  no lock held.
- Threads / line interleaving: every new diagnostic is one `fprintf(stderr, ...)` (the engine's convention for
  such notes - the pre-existing hy4 reserve lines likewise); the only stdout line touched is the start line, whose
  argument changes from `threads()` to `active()` (ik2_main.cu:7439) - identical with the feature off (see below),
  so no interleaving or formatting change beyond that.
- `g_lt` is written by the decode/serve thread only (setup at lane_init, before any thread but the main one runs;
  `lane_tune_break` from the same thread that calls `fast_block`/`forward`/the request sites) - the same
  single-threaded assumption upstream's code makes.

**Behaviour with the feature OFF is unchanged.** `SAGUARO_IK2_LANE_THREADS` set, or `SAGUARO_IK2_LANE_TUNE=0`:
`g_lt.on` stays false, so `lane_tune_token` is never called (:7456); `lane_tune_break` only zeroes `g_lt.t_last`
on a default-constructed global - no observable effect. The start line's `active()` equals `threads()` whenever the
lane is not a measured-reserve one: an explicit size or a calibration hit builds `hy4::Lane(n)` with n >= 0 ->
`reserve_mode = kNever` (hy4_lane.cpp:399-407) -> `limit = th.size()` -> `active() == threads()`. The two
exceptions are both upstream-identical and noted as observations below. Step 1's copy is unconditional by design
(the plan's step 1 has no switch; 180ebe40c is unconditional) and changes values in no path - the same bits.

**Generated file / repo hygiene.** `serve/qfn_engine.py` is not in the diff and nothing in it depends on the
changed code (it is the Qwen3.8-Flash-Next driver; its own header says "This file is the source: edit it
directly", and `tools/saguaro/extract_qfn_engine.py` does not exist in this tree - the standing rule owes nothing
here). No paths outside the repo in the new code (the reads are `/proc/stat`, `/sys` and the `$HOME` calibration
file - the pre-existing hy4/calib pattern); no secrets; no attribution lines in any of the four commits (checked
each commit body). The PLAN file is uncommitted (the shared exclude names it), the REPORT committed per house
precedent.

**Tests really exercise the change.** tests/ik2_lane_tune_test.cpp drives the header's every decision on synthetic
timings - the block's median cap, the climb's Retry-then-Cut (with the cut size's block kept and the ones above
"never tried"), Go, Redo; the early drop (nothing after one round; one slow block drops none; the best-block rule);
the late drop at the fourth round and a size within the cap staying; the end at `kLtRes`/`kLtTol`/`max_rounds`;
the look-again's kept-size-on-evidence-only rule; `take()`'s three cases; the `others()` ring; `begin()`'s
look-again sizes; and two whole trials through a `run_trial` simulator of the engine's flow (up/down alternation
and the first round's climb included). Re-run here, CPU-only, one at a time:
- `ctest --test-dir scratch/build-ik2-lane-tune -R "^ik2_lane_tune_test$"`: 1/1 passed (Test #23).
- `g++ -std=c++20 -Wall -Wextra -Isrc tests/ik2_lane_tune_test.cpp` and ran: "ik2_lane_tune_test: ok", no warning.
- The engine-side state machine (`lane_tune_token` and friends) is compile-verified only - it needs a GPU and a
  clock; that is the manager's card batch (listed at the end), as the REPORT says.

**Build.** `saguaro-ik2` re-built at HEAD in the coder's dir (`nice -n 19 cmake --build
scratch/build-ik2-lane-tune --target saguaro-ik2 -j 8`, CUDA 13.1 / sm_75): success; the only warnings are the
six pre-existing ik2_main.cu `#177-D` unused-function/variable remarks - none from the ported code, matching the
REPORT's claim.

## Findings by severity

### MEDIUM
None.

### NIT 1 - the REPORT's "nine of the twenty physical cores" does not follow from the formula
REPORT-bl49-ik2-lane-selftune.md:91-92: "a kept size never falls below nine of the twenty physical cores while
stress or a build runs beside the engine". The floor is `max((pick + 1) / 2, min(pick, phys - 1))`
(ik2_main.cu:7186) - on mangonel (phys = 20) that is 19-20 lane threads, i.e. a thread a core but one at least,
never 9. The code is right (fbec109ea verbatim); the number in the report looks like a typo for 19 (or a loose
floor meant as safe). Fix the wording at the next touch.

### NIT 2 - the REPORT's exclude claim for its own file is not what the tree shows
REPORT-bl49-ik2-lane-selftune.md:178-179 and commit f391562f5's body say the REPORT is "named by the shared
info/exclude (line 563), so it is force-added past it". `git check-ignore -v REPORT-bl49-ik2-lane-selftune.md`
returns nothing (rc 1): the file is not ignored; what the shared exclude names is PLAN-bl49-ik2-lane-selftune.md
(:562) and REVIEW-RESULT.md (:42). Committing the REPORT is the house way regardless (precedent: 60040e79d,
87f4bb919, 41b2b832b, 99f173ff4, 0a7bb2a3d, and FIX-REPORT's 459d7af9a / 4871f2afb / 36eb4c794), and the PLAN
stays uncommitted per the plan's rule - so the commit itself is right; only the exclude claim is off (the exclude
file is shared and outside the worktree, so its state at commit time is unverifiable from here).

### NIT 3 - no trailing newline in two new files
src/ik2/ik2_lane_tune.hpp and tests/ik2_lane_tune_test.cpp both end without a newline (`\ No newline at end of
file` in the diff; verified with `tail -c`). Cosmetic - the same nit was raised for the bs1p5 port (2605da3be).

### Observations (not findings)
- The plan's rule line says "never commit REPORT/PLAN files", yet REPORT-bl49 is committed (f391562f5). The house
  way is to commit the task's REPORT past the exclude (the precedents above; the bl5 review 65e0c6062 noted the
  same and "noted, not judged"), and the PLAN remains uncommitted - following that precedent, noted only.
- The start line now prints `active()` not `threads()` (ik2_main.cu:7439). With the feature off the two are equal
  except under `HY4_LANE_RESERVE=1`, where the lane really runs with fewer workers than `threads()` and the printed
  figure becomes the running one - upstream-identical (up :6954), arguably truer.
- Under `HY4_LANE_RESERVE=auto` the trial's `set_active` is a no-op (hy4_lane.cpp:429's measured-reserve early
  return): the trial would run without the lane's size ever changing. Upstream-identical, reachable only through
  that hy4-level override, and the docs row already scopes `SAGUARO_IK2_LANE_TUNE` against
  `SAGUARO_IK2_LANE_THREADS` only.
- The trial's reduction formula and the wait/beside flow live in the engine (ik2_main.cu:7183-7220), not the
  header - as upstream has them; the REPORT's "every decision ... as pure functions" covers the header's list
  (block/climb/round/take/others/begin/mean/diff/drop), so nothing is claimed that is not there.

## GPU / card-machine tests left to the manager (none run here - no GPU, no engine, no nvidia-smi)

The plan's card batch, on mangonel (2 x 10-core AVX1 Xeons), Inkling 2 Mini, the plan's card (gpu01 - the shipped
configs/Inkling-2-Mini-UD-Q4_K_XL.1card.json points at card 2, so set its `"gpu"`), the engine built from this
branch (the REPORT's exact commands, section "GPU / card-machine tests left for the manager"):

1. Build: `saguaro-ik2` (CUDA 13.1 nvcc, `-DCMAKE_CUDA_ARCHITECTURES=75`, nice 19) into a new build dir; copy to
   `bin/saguaro-ik2` for the config's exe.
2. Idle arms: `SAGUARO_IK2_LANE=1 SAGUARO_IK2_CALIB=0 python3 saguaro.py --config
   configs/Inkling-2-Mini-UD-Q4_K_XL.1card.json --bench --bench-tokens scratch/bench-tuned-idle.json`, and the
   same with `SAGUARO_IK2_LANE_TUNE=0` for the fixed arm.
3. Load arms: `stress-ng -c 10` beside the server; the same greedy (temperature 0) 256+-token request to each
   arm's port; tok/s from the DONE line; then kill the stressors.
4. Greedy identical: the two arms' token streams equal (`--bench-tokens` JSONs compared, and the load arms'
   recorded streams too) - a lane's size changes who computes a row, never the row.
5. Record per arm: decode tok/s, the engine's stderr "lane size:" lines (start, "trying ...", "N threads kept ...
   after R rounds ... noise X%", the load waits and the "N of M threads while other programs use X CPUs" lines),
   stress-ng's bogo-ops. Expectations: identical greedy tokens; tuned >= fixed under load (the trial never gives a
   whole core away - a thread a core but one at least, per NIT 1's corrected figure); tuned >= fixed idle or
   within noise (the trial keeps the smallest size within its own noise of the best).
6. Worth a look while the card runs: with `SAGUARO_IK2_CALIB` unset (a real calibration file), a second start
   reads the kept size back and skips the trial (the `...|size|h<pct>` key) - check the kept line appears and the
   "looked again" fires around 2,000 decoded tokens.

(End of review - REVIEW-RESULT.md is the only file written; nothing else edited or committed.)