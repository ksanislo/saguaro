# REVIEW-RESULT - nc-ram-experts-142

Verdict: FIX-FIRST

Rules checked: none touched (no plans/arch-next/SPEC-saguaro.md in this worktree)

## Plan conformance (PLAN-nc-ram-experts-142.md)

1. One-step / one-prompt-read trace with file:line + estimates - done, commit 3d45a842e7
   (models/nemochonk/ref/ram-experts-trace-142.md). Line numbers are pre-step-3 (e.g. moe_start
   cited at :1832, now :1854) - stale but traceable.
2. QFN comparison - done, same commit, same file. One citation is wrong: run_split is declared at
   engines/qfn/include/saguaro_qfn/kernels/cpu/pool.hpp:252-256 and called at
   engines/qfn/src/core/expert_source.cpp:5528; the doc and nc_model.cpp:1803 cite
   pool.hpp:5527, which does not exist there. Substance (bitwise-same row split) is right.
3. First testable gain behind a switch, bit-identical - done, commit 9134af73d6
   (models/nemochonk/model/nc_model.cpp:1906-1987, NEMOCHONK_LANE_SPLIT, default off).
4. CPU tests: 1, 2 and many threads; no experts in RAM; all in RAM; nice'd timing - PARTLY DONE.
   The split ctest arms pass (see below) and cover 1 / 2 / default worker counts over the
   residency mixes. No run has all experts in RAM: the mixes are all-VRAM, 8 VRAM + RAM tier
   (models/nemochonk/tests/model_place_fake_test.cpp:363-370), ram_experts=0 file tier, and
   4 VRAM per card - no vram_experts=0 run exists in the test. The report's claim
   ("all in RAM ... produce the single-card logits bit for bit under the split", REPORT:39-40)
   overstates what the test does. The timing is a scratch-only micro-benchmark
   (scratch/lane_timing.cpp, uncommitted), whole-expert vs split, not a committed before/after.
5. The rest as a short ordered list with estimates - done, REPORT-nc-ram-experts-142.md:53-71.
Finish / REPORT - done, commit cffda11047.

Per the brief, a required item missing is FIX-FIRST regardless of the reason given. Item 4's
all-in-RAM case is missing, so this cannot be MERGE / MERGE-WITH-NITS. The code itself looks
correct (below); the fix is a vram_experts=0 split run in the fake test plus a corrected
report claim, not a code rewrite.

## Findings

### High

- models/nemochonk/tests/model_place_fake_test.cpp - no all-in-RAM split case (plan item 4).
  Add a res_run with vram_experts=0 (default ram_experts=-1 puts every non-VRAM expert in RAM)
  under NEMOCHONK_LANE_SPLIT (at least the 1- and default-worker arms) and assert lane_ram > 0
  and the same logits. Until then the report's "all in RAM" claim is untested.

### Medium

- models/nemochonk/model/nc_model.cpp:1927-1955,1956-1977 - allocations (stage, ac, ad) happen
  before the try blocks in split_worker, but the std::barrier at :1955 is reached only from
  inside/outside those trys. A bad_alloc before the try (or any exception escaping the
  allocation lines) skips the barrier: in the pooled arm LanePool counts the worker back and
  the other nw-1 workers hang at sync forever; in the spawned arm the exception terminates the
  process. Move the allocations inside the try, or arrive at the barrier from a guard that
  runs on every exit. The whole-expert arm has the same pre-try allocations but no barrier,
  so this hang is new with the split.
- models/nemochonk/model/nc_model.cpp:1935-1950,1957-1972 - act_quant is re-run for every
  256-row chunk (16x for the up input, 3x for the down input), whereas QFN quantises the
  activation once per batch (engines/qfn/include/saguaro_qfn/kernels/cpu/pool.hpp:48-55) and
  the whole-expert arm quantises once per pick-group. Deterministic, so still bit-identical
  (tests pass), but it is a deviation from the reference design and eats part of the
  parallelism gain. Hoist the quantisation out of the chunk loop, or record the cost.

### Low / nits

- models/nemochonk/model/nc_model.cpp:1921-1922 (comment) - upbuf is T*k*fexp floats, i.e.
  10 MiB for T=64, k=10, ffn=4096, not "1 MiB a 64-row step".
- models/nemochonk/model/nc_model.cpp:1806-1814 - g_lane_split (like the pre-existing
  g_lane_pool) is initialised without synchronisation; two NcModels running concurrently
  could race the first read. Pre-existing pattern, but the new flag inherits it.
- models/nemochonk/model/nc_model.cpp:1803, REPORT:10 - the QFN run_split citation
  pool.hpp:5527 is the expert_source.cpp call site; the declaration is pool.hpp:252-256.
- models/nemochonk/model/nc_model.cpp:1789-1800 - NEMOCHONK_LANE_THREADS now also changes
  the whole-expert (split-off) arm when set. That is the intended knob, but the report does
  not state that the off-by-default path is unchanged only when the env var is unset.

## What I checked

- Feature OFF unchanged: with NEMOCHONK_LANE_SPLIT unset the code falls through to the
  untouched whole-expert worker at nc_model.cpp:1989ff; lane_threads() defaults to the old
  hardware_concurrency()/2 formula. serve/qfn_engine.py untouched; diff touches only
  nc_model.cpp, CMakeLists.txt, and two .md files. No paths outside the repo, no secrets,
  no product-name decision (P40 / gfx1201 appear only in docs and estimates).
- Split correctness: rows write y[i][r-r0] offset by c.r0 (moe/moe_cpu_lane.cpp:162,188);
  each (pick, row) is written by exactly one chunk; the std::barrier (nc_model.cpp:1926)
  separates up and down phases with proper synchronisation. Barrier count matches the
  invocation count: pooled dispatch runs the callable once per pool worker
  (models/nemochonk/moe/moe_lane_pool.hpp:62,106), the spawned arm runs nw-1 threads plus
  the calling thread. Worker-local stage/cached_e is safe: host_rows fills a worker-local
  stage synchronously (models/nemochonk/model/nc_experts.cpp:384-408) and pointers are used
  before the next host_rows call. Exception paths take emu before the barrier, so a throwing
  chunk does not wedge the phase (except the allocation-before-try case above).
- Locks / threads / stdout: no nested lock acquisition in the new code; the only new output
  is one stderr log line at first enable (nc_model.cpp:1811), cached after that.
- Generated file: serve/qfn_engine.py not touched.

## Verification run (CPU only, nice -n 10, scratch/build, CUDA/HIP off)

- Built with cmake --build scratch/build -j6: nemochonk_moe_cpu_lane_test,
  nemochonk_lane_pool_test, nemochonk_model_place_fake_test (all up to date).
- nemochonk_moe_cpu_lane_test: 3986 checks, 0 failed.
- nemochonk_lane_pool_test: 81 checks ok.
- ctest, one at a time: nemochonk_model_place_fake_test (baseline), ..._split,
  ..._split_1, ..._split_2, ..._split_pooled - all Passed.

CUDA / HIP: not run, correctly - the diff changes only host C++ (nc_model.cpp,
CMakeLists.txt) and docs; no .cu / .hip / .cuh file changed, so there is no CUDA target
and no HIP -fsyntax-only file set. The full hip_syntax_check.py sweep was not run.

## GPU tests for the manager (not run here)

From REPORT-nc-ram-experts-142.md:73-81: A/B NEMOCHONK_LANE_SPLIT=1 vs off on the P40
(UD-IQ2_XXS, 4,246 experts in RAM) for decode-step ms and a 2,000-token read with first-step
logits unchanged; the same on the RX 9070 XT (gfx1201), single card then two chats; the
same with NEMOCHONK_LANE_POOL=1 + split; and a NEMOCHONK_LANE_THREADS sweep (1, 2, 4, all)
on the P40 host.
