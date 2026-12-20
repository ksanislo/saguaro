# REVIEW-RESULT.md - p4-unit-17 local agent review

VERDICT: FIX-FIRST

Read-only review of `git diff 7dba61084..HEAD` (two commits: db4c0bf8e the move, 29b78b727 the report) against
PLAN-p4-unit-17.md, REPORT-p4-unit-17.md, ref/unit-17-section.md and ref/REPORT-p4-split-map-3.md (sections 7, 7.1).
Nothing taken on the report's word: the verbatim chain re-run against the base commit, the qfn ctest re-run twice,
the serve and tools suites re-run, the CUDA sm_75 log/cache/artifacts inspected, the CMake/Metal/region-map seats and
every generate.cpp hunk read at the source. CPU only: no GPU binary, no engine, no nvidia-smi, no card time; the CUDA
build was not re-run (its nvcc path is outside the worktree - this run's rule); this review's logs and script are
under scratch/review_u17/.

The move itself is clean - no correctness finding, no behaviour change, the feature-OFF path source-identical, every
plan-named suite re-running to the report's figures - but the review cannot pass: the plan's required HIP syntax check
was deferred by the coder (REPORT sections 4, 6.6), and a required item deferred by the coder is FIX-FIRST whatever
the reason (REVIEW-BRIEF's binding plan-conformance rule; the plan's MANAGER 12-19 note says the check is "required,
not the manager's"). The ground is one the coder cannot fix on this branch - the check's --rocm/--ggml trees live
outside the worktree and this run's worktree-only rule refuses such paths, so the check was not run here either - so
./BLOCKED.md is written: the manager must run the check (the report names the exact files) or amend the plan item in
writing.

## FIX-FIRST

**B1. The plan's required HIP syntax check is deferred - manager action, ./BLOCKED.md written.**

- The plan requires it: PLAN-p4-unit-17.md:11-12 names the check ("the HIP syntax check (python3
  tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
  --arch gfx1201 -j 16)"), and the MANAGER note (PLAN-p4-unit-17.md:15) makes it binding for the agent: "Run both in
  the next stage - they are required, not the manager's."
- The coder's disposition: REPORT-p4-unit-17.md:158-166 (section 4) and :229-231 (section 6, open question 6) defer
  it to the manager - the tool would read the two toolchain trees outside the worktree, which the agent run rule
  ("never read, list or write any path outside it ... such a command is refused AND ends your run") forbids.
- This review's verification: the same rule binds this review, so the check was not run here either. The code-side
  risk is nil on inspection - the moved region is a pure host-thread move with zero device names (the report's house
  grep at the base; stage_serve.hpp:50-172 carries no <<<, no device call, and the diff touches no .cu) - but the item
  is procedural, and the brief is explicit: "Any required item missing or 'deferred' by the coder is FIX-FIRST, never
  MERGE / MERGE-WITH-NITS, whatever the reason given."
- What the manager must do (either): run the check over the two touched translation units - the tool's default glob
  covers REPO/src/*.cu only (tools/hip_syntax_check.py:66-70), so the files must be named explicitly:
  `python3 tools/hip_syntax_check.py <the plan's --rocm/--ggml tree paths> --arch gfx1201 -j 16
  engines/qfn/src/exec/stage_serve.cpp engines/qfn/src/program/generate.cpp` - or amend/waive the plan's HIP item in
  writing, noting the conflict between the plan's MANAGER note (the sandbox allows the trees now) and the agent run
  rule (one of the two is stale). See ./BLOCKED.md.

## Nits and observations (non-blocking)

**N1. turn_save_test is a load flake on this host - seen once in two full passes, passed on re-run.** This review's
first ctest pass (-j 40, GPU hidden) failed ctest #33 turn_save_test; the second pass and the test run alone both
passed. It is the same load-flake class as the documented session_dir_test flake (REPORT-int-14i.md:127), and the
same source set - turn_save_test builds from session_dir.cpp + session_log.cpp (engines/qfn/CMakeLists.txt:407-408),
none of which this unit touches. Recorded so the manager is not surprised when a third known-failure name appears
under load; no action on this branch.

**N2. The coder's verbatim-chain script is pinned to HEAD and cannot re-run as written.** scratch/u17/verify_move.py:11
reads `git show HEAD:engines/qfn/src/program/generate.cpp` and asserts the region's first line - at HEAD (29b78b727)
the region is gone, so the script now fails its own assertion. It worked when written (HEAD was then the base). This
review re-verified the chain against the base commit instead: scratch/review_u17/verify_move_review.py (same 7
disclosed pairs, base pinned to 7dba61084) prints "OK: the header region is the base region (120 lines) through the
7 asserted rewrite pairs, nothing else". Nit: pin the base commit in the script so the chain stays re-runnable.

**N3. The cu75 build log ends at [439/440] with no rc line.** scratch/u17/cu75_build.log's last line is the
saguaro-qfn link; there is no [440/440] line and no recorded rc. The artifacts exist at exactly the report's sizes
(scratch/build-cu75/libstrata_exec.a 1,020 bytes; saguaro-qfn 117,566,040 bytes) and the log carries no FAILED/error
line, so the build completed - log truncation only. Everything else the report claims about the build checks out at
the source: cache verified (CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, CMAKE_CUDA_ARCHITECTURES=75,
SAGUARO_ENABLE_CUDA=ON, SAGUARO_BUILD_TESTS=OFF); stage_serve.cpp compiled at [167/440] with zero warnings; the one
generate.cpp warning is the pre-existing -Waddress at generate.cpp:19306, byte-identical to base 19423
(`if (why == "no VRAM for its YaRN RoPE rows") {` - re-verified against git show), outside every hunk; the remaining
300 warning lines are in files the unit does not touch (split_lend_complement_test, layer.cpp, conversation_file.cpp,
the parity kernels).

**N4. serve_fn's binding invariant is held by the call site, not by the type.** The member is nullable
(stage_serve.hpp:69, `serve_fn = nullptr`) and the loop calls it unconditionally once serving
(stage_serve.hpp:124,128). With the current single call site a null call is unreachable - main binds it at
generate.cpp:19412 and calls start() at :19427, same loop iteration, both inside the SAGUARO_STAGE_SERVE gate
(generate.cpp:19364) - but the base's direct `&drive_pool_stage` reference made the invariant structural, and the
move replaces it with a convention. A one-line assert in start() (or taking the fn in the constructor, the unit-13
shape) would make it mechanical. The report discloses the choice (REPORT sections 2, 6, open question 4) - flagged
for the manager, not a defect.

**N5. The dropped `struct StageServe;` fwd decl (base 1539) sits in R14's claimed contents.** REPORT section 6, open
question 2, discloses it: ref/unit-17-section.md:2 lists "the StageServe fwd decl" among unit 17's contents, while
the map's R14 row (ref/REPORT-p4-split-map-3.md:103) also lists it. The decl is dead once Drive::stage names the
header's type - grep confirms no unqualified StageServe/StagePools reference survives in generate.cpp (only comments
at :1697-1698, :1701, :19350) - so dropping it is behaviour-free; the manager may want it restored for R14's
bookkeeping. Observation only.

**N6. The plan's "the same 3 known base failures only" vs the per-suite counts.** qfn: 2 failures (the host-NUMA
pair - pool_tasks_test Timeout, pool_cores_test Failed); tools: 3 (test_rename_upstream RealTree x2 +
test_repo_tidy); serve: 0. The coder's per-suite figures match REPORT-int-14i.md:79-82 one for one, and neither of
this review's two full ctest passes nor the two suite re-runs produced any failure beyond the known set. The plan's
"3" reads as the tools suite's known set (or an approximation spanning suites); no action.

**N7. C3's seat: the map's line-range approximation put the add_library block with the CPU-block libraries; the GPU
gate is the correct seat and the report says so.** ref/REPORT-p4-split-map-3.md:333-334 places C3's block
"~:2218-2260, where strata_spec/.../strata_mem sit", but strata_mem is in fact inside the GPU gate
(engines/qfn/CMakeLists.txt:1367) and its header dependency is device-typed the same way this unit's is
(verify.hpp:33 includes <cuda_runtime.h> unconditionally; the strata executable that compiles generate.cpp is
likewise in the gate, :1402). strata_exec at :1378 follows the strata_mem precedent exactly (REPORT section 6, open
question 3, the unit-12 shape), and the CPU build's 466-target parity (re-verified: ninja no-work; cache tests ON,
CUDA/HIP OFF) confirms no CPU target gained a device-typed dependency. Observation only.

## Re-verification summary (this review, CPU only)

- Verbatim chain: re-run against the base commit - OK, 120 lines through the 7 disclosed pairs, nothing else
  (scratch/review_u17/verify_move_review.py; N2 covers the coder script's HEAD pinning).
- qfn ctest (scratch/build-qfn - cache verified Release/tests ON/conversation ON/CUDA OFF/HIP OFF; CUDA hidden,
  TMPDIR in-worktree, -j 40): pass 1 - 173 passed / 4 skipped / 3 failed (the N1 turn_save_test load flake);
  pass 2 - 174 passed / 4 skipped / 2 failed = the known NUMA pair one for one with the report; the 4 skips are the
  same four as the base (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2 - no AVX-512 on
  this host).
- serve suite (venv python, `unittest discover -s serve -t .`, GPU hidden): Ran 2458, OK (skipped=24) - one for one
  with the report (scratch/review_u17/serve_suite_review.log).
- tools suite (venv python, `tools/run_tests.py`): Ran 3758 - 3715 ok / 40 skipped / 3 failed = the known base set
  one for one (test_rename_upstream RealTree x2 + test_repo_tidy; the FAIL headers re-checked at
  scratch/review_u17/tools_suite_review.log). The 40-vs-51 skip count is the documented environment difference
  (REVIEW-RESULT F4 at the base).
- CUDA sm_75 build: not re-run here (nvcc's path is outside the worktree - this run's rule); log + cache + artifacts
  inspected and consistent with the report (N3); the artifacts were never run, by the coder or by this review.
- HIP syntax check: not run - see B1 and ./BLOCKED.md.
- House lints (the coder's logs, spot-checked): check_env_ban rc 0 (3125 reads / 2272 pairs - unchanged, no env
  reads moved, config/env_reads_allow.txt untouched); gen_region_map --check rc 0 (R16 resolves in its new home);
  check_hip_compat rc 0; check_non_linux rc 0 with the two documented SKIPs (kernels/cpu/pool.cpp,
  program/generate.cpp - the same two as the base); gen_env_switch_table --check rc 0.
- Source reads: serve_fn binding order (generate.cpp:19412 before :19427, same iteration, both inside the gate at
  :19364 - the feature-OFF path skips the whole block as at base); PoolMultiFn's signature matches
  drive_pool_stage's (verify.hpp:72-73); no unqualified StageServe/StagePools left in generate.cpp; the member-order
  change (serve_fn after drives) is inert (no aggregate initialisation anywhere - make_unique + field assignment);
  the lock/thread logic is verbatim (mu/cv unchanged, no nested acquire of a non-reentrant lock, no stdout in the
  moved code); the header's Clock alias is the same steady_clock generate.cpp uses; serve/qfn_engine.py untouched
  (the generated-file rule does not engage - no serve/ code was edited); no test file changed or weakened; no paths
  outside the repo in the diff (third_party/llama.cpp is gitignored and inside the worktree); no secrets; commits
  carry no attribution trailers (re-verified with %(trailers)); the branch has no upstream (not pushed).

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | The unit verbatim from the map (ref/unit-17-section.md: R16), the region re-found at this base by its first/last statements | done - db4c0bf8e; region 1697-1816 (120 lines) re-found and re-verified against the base by this review (N2) |
| 2 | One unit per commit | done - db4c0bf8e is the only unit commit; 29b78b727 is the report |
| 3 | The move separate from any change | done - db4c0bf8e carries the 6 move files only (stat re-verified); no behaviour/test/ledger change |
| 4 | State structs hold main()'s locals by reference | n/a - the map: "State struct: none beyond the types"; no new state struct added |
| 5 | The namespace the map names | done - strata::exec (stage_serve.hpp:44) |
| 6 | The region's env reads land in the unit's .cpp under src/ (C5) | done/n-a - no env reads moved (the map's "Env: none"); config/env_reads_allow.txt untouched; check_env_ban rc 0 |
| 7 | qfn ctest as at base (the same known base failures only) | done - re-run twice by this review: 174/4/2 = the known NUMA pair (N1's load flake aside) |
| 8 | serve suite as at base | done - 2458 OK skipped=24, re-run by this review |
| 9 | tools suite as at base (the same 3 known base failures) | done - 3758: 3715/40/3 = the known set, re-run by this review |
| 10 | CUDA sm_75 build of the touched files (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done by the coder - build-only (log/cache/artifacts inspected, N3); not re-run by this review: the nvcc path is outside the worktree |
| 11 | HIP syntax check (plan line 12; MANAGER note line 15: required, not the manager's) | missing - deferred by the coder (REPORT sections 4, 6.6); the agent cannot run it under the worktree-only rule; FIX-FIRST, ./BLOCKED.md |
| 12 | REPORT-p4-unit-17.md (git add -f) | done - 29b78b727 |
| 13 | Named paths, plain messages, no attribution, no push | done - the commit file lists match the named files; no trailers (re-verified); no upstream on the branch |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent; spec.lock's pins name test files, and this diff -
engines/qfn C++/CMake + tools/gen_region_map.py + the report - touches none of them).

Review hygiene: REVIEW-RESULT.md and ./BLOCKED.md are the only files written; named-path `git add -f` past the shared
exclude that names REVIEW-RESULT.md (the house pattern - the base commit 7dba61084 is exactly that); no code edited;
no GPU/engine/nvidia-smi/card time; no project path outside the worktree read, listed or written (the git common
dir's info/exclude was grepped once, via git rev-parse --git-common-dir, to confirm the house add -f pattern the
coder's report names - the repo's own plumbing, which every git command reads; relative paths only otherwise); no
cd / cd .., no git stash, no pkill -f / pgrep -f; scratch/review_u17/ for this review's logs and script; no
git add -A; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no push.
