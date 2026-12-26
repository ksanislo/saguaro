# REVIEW-RESULT - nc-ram-experts-142

Verdict: MERGE-WITH-NITS

Rules checked: none touched (no plans/arch-next/SPEC-saguaro.md in this worktree)

Re-review of the FIX-FIRST in a580e036d0, against commits 9111c287e5, 65708785e7,
f5bd22a2b2 and 1ba7093560 on top of cb7477162d7f8b39ad58bb5280c0c967d64b3317.
No GPU was used: no CUDA/HIP test binary, engine, or nvidia-smi was run.

## Plan conformance (PLAN-nc-ram-experts-142.md)

1. One-step / one-prompt-read trace with file:line + estimates - done, commit 3d45a842e7
   (models/nemochonk/ref/ram-experts-trace-142.md). The moe_start citation was
   corrected to nc_model.cpp:1854 in f5bd22a2b2; a few pre-step-3 line numbers
   elsewhere are stale but traceable (see nits).
2. QFN comparison - done, same commit. The run_split citation now points at the
   declaration, engines/qfn/include/saguaro_qfn/kernels/cpu/pool.hpp:252-256
   (verified in the tree), in the trace, nc_model.cpp:1803 and REPORT:10.
3. First testable gain behind a switch, bit-identical - done, commits 9134af73d6
   and 9111c287e5 (nc_model.cpp:1906-2021, NEMOCHONK_LANE_SPLIT, default off).
4. CPU tests: 1, 2 and many threads; no experts in RAM; all in RAM; nice'd timing -
   done. The fake test's residency section runs under every ctest arm, and the
   all-in-RAM case added in 65708785e7 (tests/model_place_fake_test.cpp:371-381,
   vram_experts=0, default ram_experts=-1) asserts lane_ram > 0, lane_file == 0,
   resident(0) == 0 and in_ram() == total. Verified directly under split/1:
   "48 in the RAM tier ... lane RAM 644, lane file 0", 837 checks, 0 failed.
   The timing is a scratch-only micro-benchmark, stated as one nice'd measurement
   in REPORT-nc-ram-experts-142.md:45-51 (see nits).
5. The rest as a short ordered list with estimates - done,
   REPORT-nc-ram-experts-142.md:57-75.
Finish / REPORT - done, commits cffda11047 and 1ba7093560 (plus FIX-REPORT.md).

No required item is missing or deferred; no test was weakened or changed from
"answered" to "refused/fails". The plan's push step is satisfied by the local
commits (manager pushes).

## Fixes from the previous FIX-FIRST

- All-in-RAM split case - fixed (65708785e7), see item 4 above.
- Barrier skipped on a pre-try exception in split_worker - fixed (9111c287e5).
  The worker body is now one outer try (nc_model.cpp:1946-2010): allocations sit
  inside it, each phase has its own try/catch recording into werr, and the outer
  catch arrives at any barrier not yet arrived at (arrived1/arrived2 set before
  each arrive_and_wait, lines 1969 and 1980) before returning. A bad_alloc
  therefore cannot wedge the pooled or spawned arms.
- act_quant re-run per 256-row chunk - fixed (9111c287e5), by hoisting: the up
  activation is quantised once per pick before dispatch (nc_model.cpp:1929-1934);
  after the first barrier a distributed quant phase quantises each pick's up row
  exactly once via next_q (nc_model.cpp:1971-1979), separated from the down
  chunks by a second std::barrier (sync2, line 1939). Chunk loops now read the
  shared quantisation only.
- Nits from the previous review - fixed: upbuf comment corrected to "10 MiB a
  64-row step at 4096 wide" (nc_model.cpp:1922); lane_split_on() and
  lane_pool_on() use function-local statics (nc_model.cpp:1807, 1822), so the
  once-only env read and log line are thread-safe; the NEMOCHONK_LANE_THREADS
  effect on the split-off arm is stated in REPORT-nc-ram-experts-142.md:15-17.

## Findings

### High / Medium

None.

### Low / nits

- models/nemochonk/ref/ram-experts-trace-142.md:18-31,44-50 - several
  pre-step-3 line numbers (work(), stream_in, moe_finish) are stale by ~50-100
  lines after the split block was inserted. Traceable, but worth a refresh if
  the trace is cited again.
- The step-4 timing harness lives only in scratch/lane_timing.cpp (uncommitted),
  as the report states. Acceptable for a one-measurement A-B, but it cannot be
  re-run from the branch.
- nc_model.cpp:2001-2008 - if std::barrier::arrive_and_wait itself threw, the
  arrived flags (already set) would suppress a second arrival. Not a realistic
  path (barrier arrival does not fail in practice), and inner phase errors are
  caught before the barrier, so no action is needed.

## What I checked

- Feature OFF unchanged: with NEMOCHONK_LANE_SPLIT unset, work() falls through
  to the untouched whole-expert worker (nc_model.cpp:2022ff) - the only removals
  in the diff are the lane_threads() default formula (preserved when the env var
  is unset) and the g_lane_pool global, replaced by an equivalent static. The
  non-rows lane_pick arm and the NEMOCHONK_LANE_POOL dispatch are unchanged.
  serve/qfn_engine.py is untouched; the diff touches only nc_model.cpp,
  CMakeLists.txt, model_place_fake_test.cpp and .md files.
- Split correctness: each (pick, row) is written by exactly one chunk; up
  chunks write upbuf[i][r0..r1] (nc_model.cpp:1962), down chunks read the whole
  up row only after sync (line 1970) and write j.slots[i][r0..r1] (line 1994).
  Row accumulation stays in block order inside lane::up/down, so results are
  bit-identical - confirmed by the fake test's same(r, ref) checks under all
  split arms. Worker-local stage/cached_e is safe: host_rows fills the
  worker-local stage synchronously before the pointers are used.
- Locks / threads / stdout: no nested lock acquisition; record() takes emu
  briefly; barrier counts match both arms (spawned: nw-1 threads + the calling
  thread; pooled: LanePool::dispatch runs the callable once per pool worker,
  moe_lane_pool.hpp:62,106, and the pool is sized by the same lane_threads(),
  nc_model.cpp:1888). The only new output is one stderr line at first enable
  (nc_model.cpp:1810), printed once.
- No paths outside the repo, no secrets, and no D-069 product-name decision in
  code (P40 / gfx1201 appear only in docs and estimates).

## Verification run (CPU only, nice -n 10, scratch/build, CUDA/HIP off)

- Rebuilt nemochonk_model_place_fake_test from HEAD (forced recompile of
  nc_model.cpp / model_place_fake_test.cpp); other targets were up to date.
- nemochonk_moe_cpu_lane_test: 3986 checks, 0 failed.
- nemochonk_lane_pool_test: 81 checks ok.
- ctest, one at a time: nemochonk_model_place_fake_test,
  ..._split, ..._split_1, ..._split_2, ..._split_pooled - all Passed.

CUDA / HIP: not run, correctly - the diff changes only host C++ (nc_model.cpp,
model_place_fake_test.cpp), CMakeLists.txt and docs; no .cu / .hip / .cuh file
changed, so there is no CUDA target and no HIP -fsyntax-only file set. The
full hip_syntax_check.py sweep was not run (integration's job).

## GPU tests for the manager (not run here)

From REPORT-nc-ram-experts-142.md:77-85: A/B NEMOCHONK_LANE_SPLIT=1 vs off on
the P40 (UD-IQ2_XXS, 4,246 experts in RAM) for decode-step ms and a 2,000-token
read with first-step logits unchanged; the same on the RX 9070 XT (gfx1201),
single card then two chats; the same with NEMOCHONK_LANE_POOL=1 + split; and a
NEMOCHONK_LANE_THREADS sweep (1, 2, 4, all) on the P40 host.
