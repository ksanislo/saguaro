# FIX-REPORT.md - p4-unit-13: disposition of REVIEW-RESULT.md's findings

Scope: `REVIEW-RESULT.md` (verdict FIX-FIRST) for this branch (`git diff e4bfb933..HEAD`). Each finding below maps to
what I changed or why I did not.

Constraints observed this run: no GPU work at all (no CUDA/HIP test binaries, no engine, no nvidia-smi load); no code
was changed - the fixes are prose-only to `REPORT-p4-unit-13.md` - so no build and no test was run (the plan-named
CPU checks were already green from the coder and re-run by the reviewer); stayed inside the worktree (no path outside
it read, listed or written); no sub-agents; relative paths in shell; named-path `git add` (never `git add -A`); no
attribution trailers; no push.

## Summary

- The review's single FIX-FIRST ground is **B1** (the plan-named HIP syntax check, deferred by the coder). It needs a
  ROCm tree outside this worktree, so it is not runnable here; it is left to the manager with its exact command. There
  is no code fix - the review says so itself ("There is no code fix for this").
- **G1-G4** are the manager-owed GPU/HIP work items: listed, not run.
- **N1-N3** are report-prose nits: all three fixed in `REPORT-p4-unit-13.md` (commit `f96a4e8d1`). Each figure was
  re-verified against the tree before editing, not taken on the review's word.

## B1 - HIP syntax check not run (the verdict's only FIX-FIRST ground) - not fixed; manager-owed

Finding: the plan names the HIP syntax check among the unit's checks; the coder deferred it (report sections 3/5), so
per the brief's rule a deferred required item is FIX-FIRST whatever the reason given.

Why not fixed here: the check is
`python3 tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp`.
`tools/hip_syntax_check.py` drives ROCm's clang (`<rocm>/llvm/bin/clang++`, hip_syntax_check.py:94) and raises
`FileNotFoundError` when it is absent (hip_syntax_check.py:96-97); `--rocm` defaults to `/opt/rocm`
(hip_syntax_check.py:118). That ROCm install is outside this worktree, and this run may not read, list or write any
path outside it, so the tool cannot be invoked here. It is also a HIP tool, which the brief leaves to the manager.

Manager action: run the command above (explicit files - the tool's default glob is `src/*.cu` only, so engines/qfn
needs them named). Substitute evidence already green in the tree: `check_hip_compat` rc 0 + `test_hip_compat` OK, the
CUDA sm_75 saguaro-qfn build rc 0 (build-only), the stub syntax gate rc 0 on both TUs.

## G1-G4 - manager-owed GPU/HIP work (listed, not run)

Listed per the brief's "leave GPU tests to the manager." I ran none of them in this fix pass - no GPU work at all (no
builds, no binaries, no engine, no nvidia-smi load).

- **G1.** The on-card split-plan identity after R30's move (map section 9, G1: stage_room's cudaMemGetInfo decides
  placement, so the plan must come out identical on the card). The sm_75 build is build-only.
- **G2.** The HIP syntax check (B1's command).
- **G3.** The Metal/macOS and Windows builds with the new sources (engines/qfn/metal/CMakeLists.txt edited; no
  macOS/clang-cl here) and the `SAGUARO_QFN=ON` parent build.
- **G4.** G0 on the CUDA/HIP arms (the engine build/link itself, CB1).

## N1 - region lambda count 22 -> 25 - fixed

Changed in `REPORT-p4-unit-13.md` section 1 ("Contents as found") and section 7.3. The base region carries 25 `= [`
lambda definitions, not 22: 21 auto-named + the 4 const-typed immediates `place_with_reserve`, `link_abs`,
`split_uniform` and `kAutoLendPct`. Re-verified by counting `= [` over the base extract
(`scratch/p4/base_region_u13.txt`): 25. The map's "25 lambdas" is therefore exact; section 7.3's "25-vs-22"
reconciliation was itself the miscount and now states the tree matches the map.

## N2 - run_split_search move count 19 -> 20 - fixed

Changed in `REPORT-p4-unit-13.md` section 1. The lambdas that moved verbatim into `run_split_search` number 20, not 19:
the 17 nested `auto` lambdas (`chunk_bytes` is one of the 17, so the old "17 + kAutoLendPct + chunk_bytes"
double-counted `chunk_bytes`) plus `link_abs` and `split_uniform` (uncounted before) and `kAutoLendPct`.
`place_with_reserve` is the 21st non-accessor lambda and moved into `stage_room`, not `run_split_search`. Re-verified
in `engines/qfn/src/exec/split_search.cpp`: 17 `auto <name> = [` lambdas nested in `run_split_search` (lines 116-597)
+ `link_abs` (:155) + `split_uniform` (:156) + `kAutoLendPct` (:213) = 20; `place_with_reserve` (:89) is inside
`stage_room`. 4 accessors + 1 + 20 = 25.

## N3 - header line count 120 -> 121 and region coords 6545-7172 -> 6544-7171 - fixed

Changed in `REPORT-p4-unit-13.md` sections 1, 2 and 7.7.

- **Header:** `engines/qfn/include/strata/exec/split_search.hpp` is 121 lines, not 120. Its last line
  (`}  // namespace strata::exec`) has no trailing newline, so `wc -l` reads 120 while `grep -c ''`,
  `awk 'END{print NR}'` and the editor read 121. The report now says 121. (The header file itself was not touched -
  the review classes the nits as report prose with no code impact.)
- **Region:** the moved region is generate.cpp 6544-7171, not 6545-7172. Re-verified against the base
  (`scratch/p4/base_generate.cpp`): `gdn_snapshot_bytes` opens at 6544 (6543 is `kPostCacheMib`'s closing `}();`,
  R29's), and `stage_of` closes at 7171 (7172 is the next section's comment). One line off at each end; the 628-line
  count and the +593 shift are unchanged.

## Why no code changed and no test re-run

Every finding was either a manager-owed GPU/HIP item (B1, G1-G4) or a report-prose nit (N1-N3). The review's
correctness review found no bugs ("Correctness review - no bugs found"), and the move itself was already verified
(byte-identical region; CPU build + ctest 141/143; CUDA sm_75 build rc 0; tool checks green) by the coder and
re-verified by the reviewer. A prose-only edit to `REPORT-p4-unit-13.md` cannot affect the build, so no test was
re-run.

## Commits

- `f96a4e8d1` REPORT-p4-unit-13.md: the review's three prose nits corrected - no code touched (fixes N1, N2, N3).
- This FIX-REPORT.md is committed as the follow-up (no code, no tests).