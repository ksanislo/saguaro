FIX-FIRST

Read-only review of `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` against PLAN-merge-142c.md and REPORT-merge-142c.md. CPU/compile only, one test at a time, no GPU test binary, engine, or nvidia-smi load. Logs and build dirs under scratch/.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this tree, verified by ls; ref/RULES.md holds for the new host lines, on stderr)

## Plan conformance

| Item | Status |
|---|---|
| 1. Merge in plan order, one `--no-ff` commit each; skip a branch already contained, not existing, or whose REVIEW-RESULT.md does not say MERGE / MERGE-WITH-NITS; conflicts keep both intents | MISSING - `saguaro/q1-relief-reader-fence-142` was skipped, but its tip `8a4b163a5e` carries `REVIEW-RESULT.md` saying `MERGE-WITH-NITS` (re-review after fix commits 983a8b4bea, 88882b25d7, 0f452e7e98, f98e555e0f), and it is not an ancestor of HEAD. The other six merges are in plan order with one `--no-ff` commit each (f08e80e4fa, cb9aeb0f9d, acfaea9047, a507f2c2b6, a917507f21, 4ed621612a, parents checked). `saguaro/q1-gate-disk-full-142` was correctly skipped: no `REVIEW-RESULT.md` at its tip `49a8375b0b` (REPORT only). Conflicts in `app/model_host/tests/host_loop_test.cpp` kept both intents: `Rig::submit` takes `lp_top`/penalties and `root_doc` (host_loop_test.cpp:277-288), and `main()` calls both `lp_cases` and `root_doc_cases` (host_loop_test.cpp:2039). |
| 2. After each merge build what it touches (CPU targets) and run the tests its report names; fix the merge, not the test | done - merge fixes c2137f0ac9 (switch-table evidence pins: `nc_model.cpp:2456` is the `NEMOCHONK_GDP_ROLLBACK` getenv, `glm_model.cpp:256` the `GLM_TP_FUSE` getenv) and 4be1763fc9 (`near` -> `lp_near`, rename only, no assertion weakened). Re-run below. |
| 3. Unmeasured switches stay off; nothing of this list may change a default | done - `root_doc` defaults false (runtime/sched/include/saguaro/sched/host_loop.hpp:73, app/model_host/host_main.cpp:109; only `--root-doc` sets it); `NEMOCHONK_LANE_SPLIT` is getenv-only, off when unset (models/nemochonk/model/nc_model.cpp:1808); `SAGUARO_METAL_UNIFIED_DRAIN` keeps its 1.4 default (engines/qfn/src/program/generate.cpp:16221). Off-paths: with `lp_top == -1` `pick.logprobs` stays false and `emit` writes plain tokens (runtime/sched/src/host_loop.cpp:899, 1333-1337); with `root_doc` off `open()` falls through to `root_scan` exactly as before (runtime/sched/src/host_loop.cpp:619-626). |
| 4. At the end the Python tests of serve/ and tools/ in parts and the CPU ctest set, compared with the base; remove the REPORT/REVIEW files from the root in one last commit; no push | done (as far as the six merged branches) - cleanup commit bcb5e7d31f removes the merged branches' REPORT/REVIEW/FIX files, then REPORT-merge-142c.md is the final report (the 142b pattern); no push. The coder's full counts (serve 2923/15 failed all in `serve.test_stop`, tools 5269, ctest 244/244) were not re-run wholesale by me; I re-ran the branch-named modules and C++ tests below, all passing. Note: `tools.test_repo_tidy.test_no_task_files_tracked` still flags `REPORT-merge-142c.md` itself at HEAD, as the coder's report discloses; that is the final-report artefact, not a regression. |
| 5. Finish with REPORT-merge-142c.md: a line per branch, test counts, and one list of every card check still owed | MISSING for relief-reader-fence-142 - no line, no card-check entry, because the branch was not merged (see High finding). The six merged branches and the gate skip are covered. |

## Findings

High - FIX-FIRST

- H1. Eligible branch skipped on a false premise. REPORT-merge-142c.md:16-18 says `saguaro/q1-relief-reader-fence-142` was skipped because it has "No `REVIEW-RESULT.md` at the tip". Verified false: `git show saguaro/q1-relief-reader-fence-142:REVIEW-RESULT.md` exists and says `MERGE-WITH-NITS`, and `git merge-base --is-ancestor saguaro/q1-relief-reader-fence-142 HEAD` is false. Its code is absent from HEAD: no `engines/qfn/include/saguaro_qfn/core/reader_fence.hpp`, no `engines/qfn/tests/core/relief_fence_test.cpp`, and `engines/qfn/src/core/expert_source.cpp` is unchanged from the base. The reader fence - the fix for the silent-wrong-weights / process-kill fault in `FileExpertSource::relieve_ram_floor` - is therefore not in this merge. Per the brief, a required item missing or deferred is FIX-FIRST whatever the reason given. Fix: merge `saguaro/q1-relief-reader-fence-142` with `git merge --no-ff`, keeping both intents on any conflict (read its plan/report and REVIEW-RESULT first; abort and write why only if you cannot be sure, per plan step 1), build what it touches, run the tests its report names (`relief_fence_test` etc.), then re-run the step-4 suites and update REPORT-merge-142c.md with a line for the branch and its card checks. This is a coder action, not a manager action - no BLOCKED.md is written.

Medium - none.

Low / nits

- N1. REPORT-merge-142c.md:19-20 discusses `saguaro/q1-shared-openings-142` (without `-gl`), which is not a plan branch; the plan names only `saguaro/q1-shared-openings-gl-142`, which was merged. Harmless, but the "already contained" claim for the unlisted branch is unneeded.
- N2. No new nested non-reentrant lock acquire was introduced by the merged diff; the `std::lock_guard<std::mutex> g(emu)` sites in models/nemochonk/model/nc_model.cpp:1942,2060 guard short sections, not nested. `serve/qfn_engine.py` was not touched by this diff, so the generator rule is moot. No product-name (D-069) decision in added code, and no paths outside the repo or secrets in the diff.

## Checks re-run by me

Python (one module at a time except the first combined run): `serve.test_model_host`, `serve.test_logprobs`, `serve.test_glimmer_encoding`, `serve.test_mistral5_encoding` - 151 tests OK (53 skipped); `tools.test_check_win_macros` 16 OK; `tools.test_cfg7_completeness` 15 OK.

CPU C++: `host_loop_test` rebuilt in scratch/build-cpu and run - OK (both seats, including `lp_cases` and `root_doc_cases`); ctest `nemochonk_(fixtures|moe_cpu_lane_test|model_place_fake)` - 8/8 passed.

CUDA (scratch/review-cuda, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, sm_75, `-j 6`, `SAGUARO_QFN_GGML_DIR` pinned to the toolchain llama.cpp because `third_party/llama.cpp` is absent from this worktree): targets `saguaro_host`, `nemochonk_model`, `saguaro-qfn` - rc 0, including `engines/qfn/src/program/generate.cpp.o` and the linked `qfn/saguaro-qfn`. Compile only; the binary was not run.

HIP: configured once via `tools/hip_syntax_check.py`'s own `prepare`/`run_configure` (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`, 676 entries) and ran `-fsyntax-only` through `compile_commands.json` only for the changed non-test files that have an entry: `app/model_host/host_main.cpp`, `engines/qfn/src/program/generate.cpp`, `models/nemochonk/model/nc_model.cpp`, `runtime/sched/src/host_loop.cpp`, `runtime/serve/src/engine_server.cpp`, `runtime/wire/wire_gen.cpp` - all rc 0. No HIP entry exists for any `*_test.cpp` (MAYA_BUILD_TESTS=OFF in that configure) or for the Metal-only `engines/qfn/metal/**` files - those need no HIP check. The full 668/676-file sweep was not run (integration runs it once).

## Card checks still owed (manager, after the FIX-FIRST merge)

The coder's list in REPORT-merge-142c.md stands for the six merged branches (host-logprobs card run, `--root-doc` A/B, `NEMOCHONK_LANE_SPLIT` A/B on P40 / RX 9070 XT, mac-both-review Metal and soak, the 668-file HIP sweep / full CUDA+HIP builds, and the merge-142b carry-over). After relief-reader-fence-142 is merged, its branch report's card checks (relief under load on a card, async-fence residual sites) must be added to that single list and the merged tree re-verified.
