# FIX-REPORT.md - p4-unit-13: disposition of REVIEW-RESULT.md's findings (the re-review at HEAD)

Scope: `REVIEW-RESULT.md` (the re-review, verdict FIX-FIRST) against `PLAN-p4-unit-13.md`. Each finding below maps to
what I changed or why I did not. This file replaces the first fix pass's disposition (`5eff5218b`); that pass's prose
fixes to `REPORT-p4-unit-13.md` (`f96a4e8d1`, the first review's N1-N3) stand - the re-review re-verified each
corrected figure against the tree and found them correct as fixed.

Constraints observed this run: no GPU work at all (no CUDA/HIP test binaries, no engine, no nvidia-smi load); no code
was changed - the re-review's only FIX-FIRST ground (B1) has no code fix, in the review's own words ("There is no code
fix for this"), and its Nits section says "No new nits found" - so no build and no test was re-run (the re-review
re-ran every plan-named check at this tip: CPU build rc 0, ctest 141/143 with the known host pair only, CUDA sm_75
build rc 0 build-only, the tool checks green); stayed inside the worktree (no path outside it read, listed or
written - `/opt/rocm` was never touched, and the one tool invocation below points `--rocm` at an in-worktree path);
no sub-agents; relative paths in shell; this pass's outputs under `scratch/fix2/`; named-path `git add` (never
`git add -A`); no attribution trailers; no push.

## Summary

- **B1** - the plan-named HIP syntax check, the verdict's only FIX-FIRST ground: not fixable within this run's
  constraints, verified first-hand below; left to the manager with its exact command. No code fix exists, and the
  substitute evidence is green in the tree.
- **G1-G4** - the manager-owed GPU/HIP work: listed, not run.
- **I1-I4** - informational: noted; each is a manager/integration fact, no unit action.
- **Nits** - none new; the first review's N1-N3 stand as fixed and were spot-checked again here.

## B1 - HIP syntax check not run (the verdict's only FIX-FIRST ground) - not fixed here; manager-owed

Finding: the plan names the HIP syntax check among the unit's checks; the coder deferred it (report sections 3/5), so
per the brief's rule a deferred required item is FIX-FIRST whatever the reason given.

Why not fixed here - verified first-hand this pass, not taken on the report's or the first review's word:

1. The check is `python3 tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp
   engines/qfn/src/program/generate.cpp` (the explicit files: the tool's default glob is the top-level `src/*.cu`
   only, hip_syntax_check.py:66-70). The tool drives ROCm's clang - `<rocm>/llvm/bin/clang++` (hip_syntax_check.py:94)
   - and raises `FileNotFoundError` when it is absent (hip_syntax_check.py:96-97); `--rocm` defaults to `/opt/rocm`
   (hip_syntax_check.py:118). That ROCm install is outside this worktree, and this run may not read, list or write
   any path outside it, so the command as named cannot be invoked here. The reviewer shares the constraint and did
   not attempt it either.
2. No ROCm tree exists inside the worktree either (searched: no `clang++`, no `clang-20*`, no `llvm` directory
   anywhere in the tree; the only "rocm" hits are `docs/ROCM-DEVICE-ALLOWLIST.md` and CI/dockerfiles inside the
   `_deps` llama.cpp checkouts under scratch/), so there is no in-tree substitute for the compiler.
3. Demonstration, in-worktree only: `TMPDIR=scratch/fix2 python3 tools/hip_syntax_check.py --rocm
   scratch/fix2/rocm-absent engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp` -> rc 1,
   `FileNotFoundError: scratch/fix2/rocm-absent/llvm/bin/clang++ not found` raised at hip_syntax_check.py:97 (log:
   `scratch/fix2/hip_syntax_check_demo.log`). The tool's own first gate is the ROCm compiler; without it nothing
   else runs. The tool's tempdir (hip_syntax_check.py:100, `/tmp` by default) was never reached - the failure is
   raised before it - and `TMPDIR` was pointed under scratch/ anyway. `/opt/rocm` was never touched.
4. A second prerequisite the named command relies on: `--ggml` defaults to `third_party/llama.cpp`
   (hip_syntax_check.py:95, existence-checked at :98-99). That checkout is gitignored (.gitignore:34) and fetched by
   setup.py's `get_llama_cpp` (setup.py:773, at the pinned commit `3cf03257f2`); it is absent from this worktree, so
   the manager's tree needs it too (a setup.py-set-up tree has it).

Manager action: run the command above on a host with ROCm and the llama.cpp checkout, plus the on-card split-plan
identity (G1); per the re-review, "with those green the unit merges". Substitute evidence already green in the tree,
re-verified by the reviewer at this tip: `check_hip_compat` rc 0 + `test_hip_compat` 10 OK, the CUDA sm_75
saguaro-qfn build rc 0 (build-only, never run), the stub syntax gate rc 0 on both TUs.

## G1-G4 - manager-owed GPU/HIP work (listed, not run)

Listed per the brief's "leave GPU tests to the manager." I ran none of them - no GPU work at all in this pass.

- **G1.** The on-card split-plan identity after R30's move (map section 9, G1: stage_room's cudaMemGetInfo decides
  placement, so the plan must come out identical on the card). The sm_75 build is build-only.
- **G2.** The HIP syntax check (B1's command).
- **G3.** The Metal/macOS and Windows builds with the new sources (engines/qfn/metal/CMakeLists.txt edited; no
  macOS/clang-cl here) and the `SAGUARO_QFN=ON` parent build.
- **G4.** G0 on the CUDA/HIP arms (the engine build/link itself, CB1).

## I1-I4 - informational (noted; no unit action)

- **I1.** The merge simulations hold at every active branch's current tip; the new fact since the report's survey -
  `REVIEW-RESULT.md` is an add/add conflict at every sibling tip (each unit branch carries its own review record at
  the same path) - is an integration-process fact for the manager, not a unit defect. Nothing to change on this
  branch: the file is written per every unit's brief, and the siblings' own reviews found only benign classes.
- **I2.** The seam (R30 to exec/ alone; the map's "must split" note is R17's - a separate region whose wholesale
  move this plan's "touch ONLY your unit's region" forbids here): the reading consistent with both plan constraints,
  disclosed in the report sections 7.1-7.2; the manager ratifies. Nothing left undone on this branch.
- **I3.** unit-9's branch ref points at unit-8's tip - an alias with no unit-9 work of its own; no impact on this
  unit.
- **I4.** The previous fix pass was prose-only (verified by the re-review) - consistent with this pass, which
  changes no code either.

## Nits - none new; the first review's N1-N3 stand as fixed

The re-review's Nits section: "No new nits found." The first review's N1-N3 (the region's lambda count 25,
run_split_search's 20, the header's 121 lines and the region's 6544-7171) were fixed in `f96a4e8d1` and each figure
re-verified by the re-review. Spot-checked again this pass against the tree: 25 `= [` definitions in the base
extract (`grep -c '= \[' scratch/p4/base_region_u13.txt`); the header 121 lines (`grep -c ''` 121, `wc -l` 120 - the
last line has no trailing newline); the base anchors (`scratch/p4/base_generate.cpp`: 6543 `}();` closes
kPostCacheMib, 6544 opens gdn_snapshot_bytes, 7171 closes stage_of, 7172 is the next section's comment); the region
628 lines; generate.cpp 33,427 -> 32,842 (base `e4bfb933b6` vs HEAD).

## Why no code changed and no test re-run

The re-review found no bugs ("Correctness review - no bugs found"), no new nits, and no code fix for its only
FIX-FIRST ground. The move itself was verified byte-identical and re-checked by the coder and the reviewer (CPU build
+ ctest 141/143, CUDA sm_75 build rc 0, the tool checks green - all re-run at this tip by the reviewer). A
prose-only edit to FIX-REPORT.md cannot affect the build, so no test was re-run (the previous fix pass's reasoning,
which the re-review's I4 records as consistent).

## Commits

- This FIX-REPORT.md is the only commit of this pass (named-path add; no code, no tests). The branch's earlier
  commits stand: `c876574dc` (the move), `3ffa36ffe` (the report), `742c6c5bc` (the first review), `f96a4e8d1` (the
  prose fixes), `5eff5218b` (the first disposition), `3eda7e441` (the re-review).