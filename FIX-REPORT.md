# FIX-REPORT — ci-gpuless-1 (fixes for REVIEW-RESULT.md)

Scope: one High finding and two nits. No code was changed, so no tests were re-run (the review had
already verified 76/76 CPU ctest passing on the code as committed; this fix round touches only git
history and the untracked report file). No GPU code built or run, no `nvidia-smi`, nothing outside the
worktree.

## Findings

### 1. High — plan violation: `REPORT-ci-gpuless-1.md` was committed (FIX-FIRST) — FIXED

`cf99340e2` added `REPORT-ci-gpuless-1.md` to the branch, against `PLAN-ci-gpuless-1.md:2` ("never commit
REPORT/PLAN files"). Per the review's prescribed fix, the commit was dropped from the branch: it was the
branch tip and touched only that one file, so `git reset HEAD~1` (mixed) removed it while leaving the
report content in the worktree as an untracked file. `REPORT-ci-gpuless-1.md` is listed in the shared
git exclude file (`.git/info/exclude`), so it stays untracked and out of `git status`. The branch is now
exactly the three named-path code/doc commits the report describes (`bf3d6e6ea`, `dcf16de8f`,
`078901047`) on top of `ec20e9978`, which also makes the report's "Three named-path commits" and
"Files changed" claims accurate again (the review's sub-point about the omitted row is moot). The branch
has no upstream, so no force-push or remote rewrite is involved.

### 2. Nit — report cited test files without their real directory — FIXED

In `REPORT-ci-gpuless-1.md` (now untracked, content preserved per the manager's process): the two bare
citations were given their real directories — `engines/qfn/src/kernels/cpu/pool_cores_test.cpp:43` and
`engines/qfn/src/kernels/cpu/pool_tasks_test.cpp:354-364`. The cited line numbers were already verified
correct by the review and were not changed; `pool.cpp:791` was already cited with its full path.

### 3. Nit — `ik2_convs_test` 5-second save deadline can expire under CI load — NOT CHANGED (by design)

No code change: the review explicitly leaves this to the manager ("noted here so the first CI red is not
mistaken for a regression"), and changing the test's deadline or adding a retry is a behaviour change
outside the plan's GPU-less mechanisms — the same reasoning the report itself applied to the multi-NUMA
pool-test failures. The test is one of the 76 registrations the new `cpu-ctest` job runs on every
push/PR; if it fails there under load, treat it as the disclosed pre-existing flakiness (the report's
Open questions §2 suggests a longer deadline or one retry as the follow-up), not a regression.

## GPU tests left to the manager (confirmed not built or run in this fix round)

Carried over from `REPORT-ci-gpuless-1.md` §"GPU tests left to the manager":

- Top-level ctest GPU block (`CMakeLists.txt:690-2075`, 88 registrations): all `*_parity`, engine gates
  (`glm_model_test`), device selftests, the HIP suite, `glm_model_big_*`, mm3/hy4/ling GPU tests, oracle
  parity. Runbook: `CONTRIBUTING.md:58-61` (V100s before merge).
- `engines/qfn` GPU block (`:519-1653`, 131) + CUDA/HIP prefill (`:2278-2325`, `:2408-2425`) +
  `native_expert_parity_*` (`:2458-2513`). Runbook: `tools/qfn/build_hip.sh:7-8`.
- `expert_parity` (both copies) — runs only where `pack/full/experts.bin` exists (manager hardware).
- Metal suites beyond `metal_sampler_test` / `metal_model_test_cpu` / `arena_budget_test`.
- `dequant_bf16_test` (both projects) — needs the 38 GB model shards.
- `tools/ci/` T1, `tools/card_tests/` checks, `tools/accuracy/` card half, nightly GPU runs, and the 18
  orphan `tests/` programs (inventory §2.7).