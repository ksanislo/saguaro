# FIX-REPORT.md - p4-unit-13: disposition of REVIEW-RESULT.md's findings (the fourth review at HEAD)

Scope: `REVIEW-RESULT.md` (the fourth review, `df67c8a23`, verdict FIX-FIRST) against `PLAN-p4-unit-13.md`. Each finding
below maps to what I changed or why I did not. This file replaces the third fix pass's disposition (`8b40c66b4`); this
pass re-verified its load-bearing claims first-hand again and re-ran the plan-named CPU checks at this tip - the results
are one for one with the review's.

Constraints observed this run: no GPU work at all (no CUDA/HIP test binaries, no engine, no nvidia-smi load - the CUDA
sm_75 build was run build-only, the binary never run); no code was changed - the review's only FIX-FIRST ground (B1)
has no code fix, in the review's own words ("There is no code fix for this ground on this branch"), and its Nits
section says "None new"; stayed inside the worktree (no path outside it read, listed or written - `/opt/rocm` was never
touched, and the one tool invocation below points `--rocm` at an in-worktree path with `TMPDIR` under scratch/); no
sub-agents; relative paths in shell; this pass's outputs under `scratch/fix4/` (gitignored, `.gitignore:22`);
named-path `git add` (never `git add -A`); no attribution trailers; no push; the plan-named checks run one at a time.

## Summary

- **B1** - the plan-named HIP syntax check, the verdict's only FIX-FIRST ground: not fixable within this run's
  constraints, verified first-hand below; left to the manager with its exact command. Fourth round on this ground - the
  review states plainly that the only path to green is the manager's: "the manager runs the one command named in report
  §5 and, per the map's G1, the on-card split-plan identity; with those green the unit merges."
- **G1-G4** - the manager-owed GPU/HIP work: listed, not run.
- **I1-I4** - informational: noted; each is a manager/integration fact, no unit action.
- **Nits** - none new; the first review's N1-N3 stand as fixed and were spot-checked again here.

## B1 - HIP syntax check not run (the verdict's only FIX-FIRST ground) - not fixed here; manager-owed

Finding: the plan names the HIP syntax check among the unit's checks; the coder deferred it (report sections 3/5), so
per the brief's rule a deferred required item is FIX-FIRST whatever the reason given.

Why not fixed here - verified first-hand this pass, not taken on the report's or the reviews' word:

1. The check is `python3 tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp
   engines/qfn/src/program/generate.cpp` (report section 5; the explicit files: the tool's default glob is the
   top-level `src/*.cu` only, hip_syntax_check.py:66-70). The tool drives ROCm's clang - `<rocm>/llvm/bin/clang++`
   (hip_syntax_check.py:94) - and raises `FileNotFoundError` when it is absent (hip_syntax_check.py:96-97); `--rocm`
   defaults to `/opt/rocm` (hip_syntax_check.py:118, or the `SAGUARO_HIP_SYNTAX_ROCM`/`ROCM_PATH` env - neither is set
   on this host, checked with printenv this pass). That ROCm install is outside this worktree, and this run may not
   read, list or write any path outside it, so the command as named cannot be invoked here. The reviewer shares the
   constraint and did not attempt it either.
2. No ROCm tree exists inside the worktree either (searched this pass: no `clang++`, no `clang-20*`, no `llvm/`
   directory anywhere in the tree outside scratch/), so there is no in-tree substitute for the compiler.
3. Demonstration, in-worktree only: `TMPDIR=scratch/fix4 python3 tools/hip_syntax_check.py --rocm
   scratch/fix4/rocm-absent engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp` -> rc 1,
   `FileNotFoundError: scratch/fix4/rocm-absent/llvm/bin/clang++ not found` raised at hip_syntax_check.py:97 (log:
   `scratch/fix4/hip_syntax_check_demo.log`). The tool's own first gate is the ROCm compiler; without it nothing else
   runs. The tool's tempdir (hip_syntax_check.py:100, `/tmp` by default) was never reached - the failure is raised
   before it - and `TMPDIR` was pointed under scratch/ anyway. `/opt/rocm` was never touched.
4. A second prerequisite the named command relies on: `--ggml` defaults to `third_party/llama.cpp`
   (hip_syntax_check.py:95, existence-checked at :98-99). That checkout is gitignored (.gitignore:34) and fetched by
   setup.py's `get_llama_cpp` (setup.py:773, at the pinned commit `3cf03257f2`, setup.py:30); it is absent from this
   worktree (third_party/ carries only beellama.cpp, exllamav3, ggml and the wheels), so the manager's tree needs it
   too (a setup.py-set-up tree has it).
5. No code fix exists and none is owed by this branch: the review's own words - "There is no code fix for this ground
   on this branch: the manager runs the one command named in report §5 and, per the map's G1, the on-card split-plan
   identity; with those green the unit merges." The substitute evidence is green in the tree and re-verified this pass:
   `check_hip_compat` rc 0, the CUDA sm_75 saguaro-qfn build current at HEAD (build-only, never run), the four house
   lints rc 0, the CPU suite at the known 141/143.

Manager action: run the command above on a host with ROCm and the llama.cpp checkout, plus the on-card split-plan
identity (G1).

## G1-G4 - manager-owed GPU/HIP work (listed, not run)

Listed per the brief's "leave GPU tests to the manager." I ran none of them - no GPU work at all in this pass.

- **G1.** The on-card split-plan identity after R30's move (map section 9 / G1: stage_room's cudaMemGetInfo decides
  placement, so the plan must come out identical on the card). The sm_75 build here is build-only.
- **G2.** The HIP syntax check (B1's command).
- **G3.** The Metal/macOS and Windows builds with the new sources (engines/qfn/metal/CMakeLists.txt:169 edited; no
  macOS/clang-cl here) and the `SAGUARO_QFN=ON` parent build.
- **G4.** G0 on the CUDA/HIP arms (the engine build/link itself, CB1).

## I1-I4 - informational (noted; no unit action)

- **I1.** The seam: the map's table assigns R30 to exec/ alone (row 116) and its "must split" note is caveat (b)'s
  about the R17 GpuStage type (map lines 343-346), a separate region whose wholesale move this plan's "touch ONLY your
  unit's region" forbids here. The coder's seam (report sections 7.1-7.2) is the reading consistent with both plan
  constraints, verified against the map's rows by the review; the manager ratifies. Nothing left undone on this branch.
- **I2.** The CPU suite verifies no regressions but does not exercise the moved code: the moved TUs are GPU-gated
  (excluded from the CPU build, as for units 5/6/12), so the compile evidence is the CUDA sm_75 build and the
  behavioural evidence is the on-card split-plan identity (G1). Inherent to moving device-coupled code, not a defect;
  the stub syntax gate is the CPU-side compile substitute.
- **I3.** The branch carries four prior review records (`742c6c5bc`/`3eda7e441`/`5cdb514a3`/`df67c8a23`) and, with this
  file, four fix dispositions (`5eff5218b`/`d611caace`/`8b40c66b4`/this commit); all four reviews reached FIX-FIRST on
  the same B1 ground. At integration each unit branch carries its own REVIEW-RESULT.md at the same path - an add/add
  the manager resolves; an integration-process fact, not a unit defect.
- **I4.** The merge simulations at every active branch's current tip (unit-8 `9f3ca0bd4`, unit-10 `529851491`, unit-11
  `cffc57256`, unit-12 `0056e718e`, unit-9 `a98d8f161`): the report's predicted shapes hold (the include-slot keep-both
  at generate.cpp:44, unit-10 clean apart from the REVIEW-RESULT.md add/add, the ledger SPLIT_* adjacent-drop keep-all
  at :866-872). Integration-process fact, no unit action.

## Nits - none new; the first review's N1-N3 stand as fixed

The review's Nits section: "None new." The first review's N1-N3 (the region's lambda count 25, run_split_search's move
figure, the header's 121 lines and the region's 6544-7171) were fixed in `f96a4e8d1` and re-verified by the review at
this tip. Spot-checked again this pass against the tree: 25 `= [` definitions in the base extract
(`scratch/p4/base_region_u13.txt`, 628 lines) against 21 `= [` in split_search.cpp (+ the four accessors = 25); the
header 121 lines (`grep -c ''`); the base anchors (`scratch/p4/base_generate.cpp`: 6543 `}();` closes the previous
lambda, 6544 opens gdn_snapshot_bytes, 7171 closes stage_of, 7172 is the next section's comment); generate.cpp 33,427
(base `e4bfb933b`) -> 32,842 (HEAD). The structural anchors re-verified too: the include at generate.cpp:44 (after
unit-8's at :43), the designated-initializer `SplitSearchState` construction at :6550, the entry call at :6585-6586,
13 `strata::exec::` references (the 11 qualified call sites + the construction + the entry call), and 0 `<<<` in
split_search.cpp.

## Checks run this pass (CPU-only, one at a time)

- The four house lints: `python3 tools/check_env_ban.py` rc 0 (3144 reads, 2289 pairs);
  `python3 tools/gen_env_switch_table.py --check` rc 0; `python3 tools/gen_region_map.py --check` rc 0 (R30 resolved in
  its new home - "R30 carve_bytes def@61 range 61-82 (moved: engines/qfn/src/exec/split_search.cpp)");
  `python3 tools/check_hip_compat.py` rc 0.
- The plan-named CPU checks re-run at this tip: `cmake --build scratch/build-p4u13-base` current ("ninja: no work to
  do"; cache verified CPU-only: Release, SAGUARO_BUILD_TESTS=ON, CUDA/HIP OFF); `ctest --test-dir
  scratch/build-p4u13-base -j4` 141/143 (99% passed) - exactly the known host-env pair (#113 pool_tasks_test Timeout
  at 180.17s, #130 pool_cores_test Failed in 0.04s on the host's topology assertion, "the workers sit on the
  topology's cores, in its order", re-verified in LastTest.log) and the 4 GPU-gated skips (#124/#126/#127/#128); log
  `scratch/fix4/ctest.log`.
- The CUDA sm_75 build, build-only: `cmake --build scratch/build-p4u13-cuda --target strata` rc 0 current ("ninja: no
  work to do"; cache verified nvcc 13.1 + arch 75 + SAGUARO_ENABLE_CUDA=ON; log `scratch/fix4/cuda_build.log`);
  split_search.cpp.o stamped against the source (newer); saguaro-qfn linked (117,539,040 bytes), never run.
- The B1 demonstration above (the tool's own first gate, in-worktree, /opt/rocm never touched).
- The N1-N3 and structural spot-checks above.

## Why no code changed

The review found no bugs ("Correctness review - no bugs found"), no new nits, and no code fix for its only FIX-FIRST
ground - and this run's brief forbids the GPU work that ground needs. The move itself was verified byte-identical by
the coder and all four reviews, and this pass re-ran the plan-named CPU checks at this tip with results one for one
with the review's. A prose-only edit to FIX-REPORT.md cannot affect the build.

## Commits

- This FIX-REPORT.md is the only commit of this pass (named-path add; no code, no tests). The branch's earlier commits
  stand: `c876574dc` (the move), `3ffa36ffe` (the report), `f96a4e8d1` (the prose fixes), `742c6c5bc` (the first
  review), `5eff5218b` (the first disposition), `3eda7e441` (the re-review), `d611caace` (the second disposition),
  `5cdb514a3` (the third review), `8b40c66b4` (the third disposition), `df67c8a23` (this review).