# FIX-REPORT.md - p4-unit-13: disposition of REVIEW-RESULT.md's findings (the ninth review at HEAD)

Scope: `REVIEW-RESULT.md` (the ninth review, `05351fbcd`, verdict FIX-FIRST) against `PLAN-p4-unit-13.md`. Each finding
below maps to what I changed or why I did not. This file replaces the eighth fix pass's disposition (`d10f1477c`); this
pass re-verified its load-bearing claims first-hand again and re-ran the house lints and the plan-named CPU checks at
this tip - the results are one for one with the review's. Every Python invocation ran under
`/opt/llm/saguaro/.venv/bin/python` (the house interpreter).

Constraints observed this run: no GPU work at all (no CUDA/HIP test binaries, no engine, no nvidia-smi load - the CUDA
sm_75 build was run build-only, the binary never run); the only FIX-FIRST ground (B1) has no code fix, in the review's
own words ("There is no code fix for this ground on this branch (the eight fix dispositions agree)"), and the review's
nits section says "No new nits" - so there was no fix commit to make this pass, and this disposition is the deliverable;
stayed inside the worktree (no path outside it read, listed or written - `/opt/rocm` was never touched, and the one tool
invocation below points `--rocm` at an in-worktree path with `TMPDIR` under scratch/); no sub-agents; relative paths in
shell; this pass's outputs under `scratch/fix9/` (gitignored); named-path `git add` (never `git add -A`); no attribution
trailers; no push; the house lints and the plan-named checks run one at a time.

## Summary

- **B1** - the plan-named HIP syntax check, the verdict's only FIX-FIRST ground: not fixable within this run's
  constraints, verified first-hand below; left to the manager with its exact command. Ninth round on this ground - the
  review states plainly that the manager's run is the only path to green: "the manager runs the report §5 command
  (`python3 tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp
  engines/qfn/src/program/generate.cpp`) and the map's G1 on-card split-plan identity."
- **G1-G4** - the manager-owed GPU/HIP work: listed, not run (none of them is a GPU test I may run: this run's brief
  leaves GPU work to the manager and forbids anything that uses a GPU).
- **I1-I5** - informational: noted; each is a manager/integration fact, no unit action. I5's wording (`ad71b53a8`)
  re-verified first-hand this pass - the three getenv readers of `SAGUARO_PREFILL_LEND_PCT` stand.
- **Nits** - none new ("No new nits" in the review); the first review's N1-N3 stand as fixed (`f96a4e8d1`) and were
  spot-checked again here.

## B1 - HIP syntax check not run (the verdict's only FIX-FIRST ground) - not fixed here; manager-owed

Finding: the plan names the HIP syntax check among the unit's checks; the coder deferred it (report sections 3/5), so
per the brief's binding plan-conformance rule a deferred required item is FIX-FIRST whatever the reason given.

Why not fixed here - verified first-hand this pass, not taken on the report's or the reviews' word (the tool read in
full this pass; every line below re-checked against the tree):

1. The check is `python3 tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp
   engines/qfn/src/program/generate.cpp` (report section 5; the explicit files: the tool's default glob is the
   top-level `src/*.cu` only, hip_syntax_check.py:66-70). The tool drives ROCm's clang - `<rocm>/llvm/bin/clang++`
   (hip_syntax_check.py:94) - and raises `FileNotFoundError` when it is absent (hip_syntax_check.py:96-97); `--rocm`
   defaults to `/opt/rocm` (hip_syntax_check.py:118, or the `SAGUARO_HIP_SYNTAX_ROCM`/`ROCM_PATH` env - neither is set
   on this host, checked with printenv this pass: both empty, rc 1). That ROCm install is outside this worktree, and
   this run may not read, list or write any path outside it, so the command as named cannot be invoked here. The
   reviewer shares the constraint and did not attempt it either.
2. No ROCm tree exists inside the worktree either (searched this pass: `find` over the whole tree, excluding scratch/
   and .git, for `clang++*` files, `hipcc*` files and `llvm` directories - no hits), so there is no in-tree substitute
   for the compiler.
3. Demonstration, in-worktree only: `TMPDIR=scratch/fix9 /opt/llm/saguaro/.venv/bin/python tools/hip_syntax_check.py
   --rocm scratch/fix9/rocm-absent engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp` -> rc 1,
   `FileNotFoundError: scratch/fix9/rocm-absent/llvm/bin/clang++ not found` raised at hip_syntax_check.py:97 (log:
   `scratch/fix9/hip_syntax_check_demo.log`). The tool's own first gate is the ROCm compiler; without it nothing else
   runs. The tool's tempdir (hip_syntax_check.py:100, `/tmp` by default) was never reached - the failure is raised
   before it - and `TMPDIR` was pointed under scratch/ anyway. `/opt/rocm` was never touched.
4. A second prerequisite the named command relies on: `--ggml` defaults to `third_party/llama.cpp`
   (hip_syntax_check.py:95, existence-checked at :98-99). That checkout is gitignored (.gitignore:34 =
   `/third_party/llama.cpp/`, re-checked this pass) and fetched by setup.py's `get_llama_cpp` at the pinned commit
   (setup.py:773, `LLAMA_CPP_COMMIT = 3cf03257f2...` at setup.py:30, both re-checked this pass); it is absent from
   this worktree (third_party/ carries only beellama.cpp, exllamav3, ggml and the wheels - listed this pass), so the
   manager's tree needs it too (a setup.py-set-up tree has it).
5. No code fix exists and none is owed by this branch: the review's own words - "There is no code fix for this ground
   on this branch (the eight fix dispositions agree); the manager runs the report §5 command ... and the map's G1
   on-card split-plan identity." The substitute evidence is green in the tree and re-verified this pass:
   `check_hip_compat` rc 0, the CUDA sm_75 saguaro-qfn build current at HEAD (build-only, never run), the house lints
   rc 0, the CPU suite at the known 141/143.

Manager action: run the command above on a host with ROCm and the llama.cpp checkout, plus the on-card split-plan
identity (G1).

## G1-G4 - manager-owed GPU/HIP work (listed, not run)

Listed per the brief's "leave GPU tests to the manager (list them in your REPORT)". I ran none of them - no GPU work
at all in this pass.

- **G1.** The on-card split-plan identity after R30's move (map section 9 / G1: stage_room's cudaMemGetInfo decides
  placement, so the plan must come out identical on the card). The sm_75 build here is build-only.
- **G2.** The HIP syntax check (B1's command).
- **G3.** The Metal/macOS and Windows builds with the new sources (engines/qfn/metal/CMakeLists.txt's source-list line
  edited; no macOS/clang-cl here) and the `SAGUARO_QFN=ON` parent build.
- **G4.** G0 on the CUDA/HIP arms (the engine build/link itself, CB1).

## I1-I5 - informational (noted; no unit action)

- **I1.** The seam: the map's row 116 assigns R30 to exec/ alone and its "must split" note is caveat (b)'s about the
  R17 GpuStage type (map lines 343-346), a separate region whose wholesale move this plan's "touch ONLY your unit's
  region" forbids here. The coder's seam (`stage_dev` callable + `stage_count`, report sections 7.1-7.2) is the reading
  consistent with both plan constraints, verified against the map's rows by the review this pass; the manager
  ratifies. Nothing left undone on this branch.
- **I2.** The CPU suite verifies no regressions but does not exercise the moved code: the moved TUs are GPU-gated
  (excluded from the CPU build, as for units 5/6/12), so the compile evidence is the CUDA sm_75 build and the stub
  syntax gate, and the behavioural evidence is the on-card split-plan identity (G1). Inherent to moving device-coupled
  code, not a defect.
- **I3.** The branch carries nine review records (`742c6c5bc`/`3eda7e441`/`5cdb514a3`/`df67c8a23`/`c4b90c3ba`/
  `743ba5fb6`/`82ab96b33`/`65478bb7e`/`05351fbcd`) and eight fix dispositions (`5eff5218b`/`d611caace`/`8b40c66b4`/
  `ee1bd8f1d`/`b49a7093d`/`18d259bad`/`c49076de7`/`d10f1477c`), and with this file a ninth; all nine reviews reached
  FIX-FIRST on the same B1 ground. At integration each unit branch carries its own REVIEW-RESULT.md at the same path -
  an add/add the manager resolves; an integration-process fact, not a unit defect.
- **I4.** The merge simulations re-run by the review at every active branch's CURRENT tip (unit-8 `9f3ca0bd4`, unit-9
  `67d6ad059`, unit-10 `529851491`, unit-11 `cffc57256`, unit-12 `0056e718e`; all share base `e4bfb933b6`, all tips
  unchanged since the eighth review's survey): the report's predicted shapes hold (the include-slot keep-both at
  generate.cpp:44 for units 8/9/11, unit-10's generate.cpp clean, the ledger SPLIT_* adjacent-drop keep-all for
  unit-12, the MOVED dict's append-vs-append converging at integration). Integration-process fact, no unit action; not
  re-run here (the review's simulations stand at the unchanged tips).
- **I5.** The report §1 wording (three getenv readers of `SAGUARO_PREFILL_LEND_PCT`, fixed in `ad71b53a8`):
  re-verified first-hand this pass - generate.cpp:9685 (the split-probe pre-flight's kPct), generate.cpp:10758 (R35's
  kAutoLendPct) and split_search.cpp:214 (the region's kAutoLendPct), the grep this pass returning exactly those three
  `std::getenv` lines; the ledger pairs are per file+name, so `(generate.cpp, SAGUARO_PREFILL_LEND_PCT)` stays for both
  of its readers and the region's gate read is the new `(exec/split_search.cpp, ...)` pair - `check_env_ban` rc 0
  re-run this pass (3144 reads, 2289 pairs). No code or ledger consequence.

## Nits - none new; the first review's N1-N3 stand as fixed

The review's nits section: "No new nits." The first review's N1-N3 (the region's lambda count 25, run_split_search's
move figure, the header's 121 lines and the region's 6544-7171) were fixed in `f96a4e8d1` and re-verified by the review
at this tip. Spot-checked again this pass against the tree: the header 121 lines
(engines/qfn/include/strata/exec/split_search.hpp, `grep -c ''`) and split_search.cpp 688 lines, generate.cpp 32,842
lines, my own extract of the base region (generate.cpp 6544-7171 at base `e4bfb933b`, 628 lines) carrying 25 `= [`
lambda definitions against split_search.cpp's 21 + the four accessor functions, the extract byte-identical to the map's
base (generate.cpp 5951-6578 at `618d88c56b`, my own git extract, `cmp` clean), the base anchors (6543 `}();`, 6544 the
gdn_snapshot_bytes lambda, 7171 `};`), the include at generate.cpp:44 (after `strata/sched/group_policy.hpp` at :43),
the entry call at :6585-6586, 13 `strata::exec::` references, 0 `<<<` in split_search.cpp, and the launch-order
substitute arm's premise (0 matches for launch-trace/launch-order/kernel-order over tests/ engines/qfn/tests/ serve/
tools/).

## Checks run this pass (CPU-only, one at a time)

- The house lints: `/opt/llm/saguaro/.venv/bin/python tools/check_env_ban.py` rc 0 (3144 reads, all in the allowlist,
  2289 pairs); `tools/gen_env_switch_table.py --check` rc 0; `tools/gen_region_map.py --check` rc 0 (R30 resolved in
  its new home - "R30 carve_bytes def@61 range 61-82 (moved: engines/qfn/src/exec/split_search.cpp)" - and R17 GpuStage
  intact at 1899-1922); `tools/check_hip_compat.py` rc 0. Logs `scratch/fix9/check_env_ban.log`,
  `scratch/fix9/gen_env_switch_table.log`, `scratch/fix9/gen_region_map.log`, `scratch/fix9/check_hip_compat.log`.
  (The lints' own test scripts - tools/test_gen_region_map.py, tools/test_hip_compat.py - are not plan-named modules,
  so this pass ran the plan's named test suite only; the ninth review ran both at this tip: 26 tests OK / OK.)
- The plan-named CPU checks re-run at this tip: `cmake --build scratch/build-p4u13-base` rc 0 current ("ninja: no work
  to do"; cache verified CPU-only: Release, SAGUARO_BUILD_TESTS=ON, CUDA/HIP OFF); `ctest --test-dir
  scratch/build-p4u13-base -j4` 141/143 (99% passed) - exactly the known host-env pair (#113 pool_tasks_test Timeout
  180.16s, #130 pool_cores_test Failed on the host's topology assertion, "the pool's threads span 1 NUMA node(s), the
  NUMA split supports exactly 2", re-verified in LastTest.log:13) and the 4 GPU-gated skips (#124 expert_multi_test,
  #126 native_hadamard_test, #127 tq_cpu_parity, #128 tq_cpu_parity_avx2); #58 platform_numa_test passed (0.17s) this
  run; logs `scratch/fix9/base_build.log`, `scratch/fix9/ctest.log`.
- The CUDA sm_75 build, build-only: `cmake --build scratch/build-p4u13-cuda --target strata` rc 0 current ("ninja: no
  work to do"; cache verified nvcc 13.1 at /usr/local/cuda-13.1/bin/nvcc + arch 75 + SAGUARO_ENABLE_CUDA=ON, tests
  OFF; log `scratch/fix9/cuda_build.log`); split_search.cpp.o stamped against the sources (73,184 bytes, Dec 18 22:23
  vs the source's 20:58 and the header's 22:22); saguaro-qfn linked (117,539,040 bytes), never run.
- The B1 demonstration above (the tool's own first gate, in-worktree, /opt/rocm never touched; log
  `scratch/fix9/hip_syntax_check_demo.log`).
- The I5 and N1-N3 / structural spot-checks above, and the base check (`git merge-base --is-ancestor e4bfb933b HEAD`:
  the branch sits on int-14f; tree clean at `05351fbcd` before this pass).

## Why no code changed

The review found no bugs ("No correctness bugs found"), no new nits, and no code fix for its only FIX-FIRST ground -
and this run's brief forbids the GPU/ROCm work that ground needs. Nothing in the findings was cheaply correctable in
the tree: the one prose correction the branch ever needed from a review (I5) already landed in `ad71b53a8` and the
ninth review confirms it first-hand ("the report's I5 wording, correct"). The move itself was verified
byte-identical by the coder and all nine reviews, and this pass re-ran the house lints and the plan-named CPU checks at
this tip with results one for one with the review's.

## Commits

This pass's one commit (named-path; no code, no tests - there was no fix commit to make, per "Why no code changed"):

- This FIX-REPORT.md - the ninth review's dispositions.

The branch's earlier commits stand: `c876574dc` (the move), `3ffa36ffe` (the report), `f96a4e8d1` (the first review's
prose fixes), `742c6c5bc` (the first review), `5eff5218b` (the first disposition), `3eda7e441` (the re-review),
`d611caace` (the second disposition), `5cdb514a3` (the third review), `8b40c66b4` (the third disposition), `df67c8a23`
(the fourth review), `ee1bd8f1d` (the fourth disposition), `c4b90c3ba` (the fifth review), `ad71b53a8` (the I5 wording
fix), `b49a7093d` (the fifth disposition), `743ba5fb6` (the sixth review), `18d259bad` (the sixth disposition),
`82ab96b33` (the seventh review), `c49076de7` (the seventh disposition), `65478bb7e` (the eighth review), `d10f1477c`
(the eighth disposition), `05351fbcd` (this review).