MERGE-WITH-NITS

Read-only re-review of `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (HEAD 9f29de6a99) against PLAN-merge-142c.md, REPORT-merge-142c.md and FIX-REPORT.md. This re-review follows the FIX-FIRST at 291a426332 (H1: relief-reader-fence-142 skipped on a false premise); the fix pass merged it (52fd149d19) and I verified the merge below. CPU/compile only: no GPU test binary, engine, or nvidia-smi was run; logs under scratch/.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this tree, verified by ls; ref/RULES.md holds for the new host lines; D-069 checked per REVIEW-BRIEF.md - no card-product-name decision in added code)

## Plan conformance

| Item | Status |
|---|---|
| 1. Merge in plan order, one `--no-ff` commit each; skip a branch already contained, not existing, or whose REVIEW-RESULT.md does not say MERGE / MERGE-WITH-NITS; conflicts keep both intents | done - seven merges in plan order: f08e80e4fa (host-logprobs), cb9aeb0f9d (gl-tool-name), acfaea9047 (glimmer-docs), a507f2c2b6 (shared-openings-gl), a917507f21 (nc-ram-experts), 4ed621612a (mac-both-review), 52fd149d19 (relief-reader-fence, the fix pass for the previous review's H1). `saguaro/q1-gate-disk-full-142` correctly skipped: its tip 49a8375b0b carries only REPORT-gate-disk-full-142.md, no REVIEW-RESULT.md (verified). The previous review's H1 is fixed: relief-reader-fence's tip 8a4b163a5e does say MERGE-WITH-NITS and is now merged (52fd149d19). Conflicts keep both intents: `Rig::submit` takes both `lp_top`/penalty and `root_doc` params (app/model_host/tests/host_loop_test.cpp:278-292) and `main()` calls both `lp_cases` and `root_doc_cases` (:2039); the `REVIEW-RESULT.md` add/add conflicts kept the incoming reviews (the six earlier merges' pattern). |
| 2. After each merge build what it touches (CPU targets) and run the tests its report names; fix the merge, not the test | done - merge fixes c2137f0ac9 (switch-table evidence pins: drift from the nc-ram-experts insertion plus the pre-existing GLM_TP_FUSE pin) and 4be1763fc9 (`near` -> `lp_near` rename only, no assertion weakened); the branch-named tests re-run by me below all pass. |
| 3. Unmeasured switches stay off; nothing of this list may change a default | done - `root_doc` defaults false (runtime/sched/include/saguaro/sched/host_loop.hpp:73, app/model_host/host_main.cpp:109; only `--root-doc` or the settings' `root_doc` sets it); `NEMOCHONK_LANE_SPLIT` is getenv-only, off when unset (models/nemochonk/model/nc_model.cpp:1808); `SAGUARO_METAL_UNIFIED_DRAIN` keeps its 1.4 default (engines/qfn/src/program/generate.cpp:16254). The removal of `SAGUARO_KV_RELIEF_GRACE_MS` (config/env_reads_allow.txt, config/names.csv) is the relief branch's own replacement of the guessed sleep with the reader-driven wait - its plan's item, not a default flip. Off-paths: with `lp_top == -1` `pick.logprobs` stays false and `emit` calls the plain `ev_.token` (runtime/sched/src/host_loop.cpp:899, 1333-1336); with `root_doc` off `open()` falls through to `root_scan` (runtime/sched/src/host_loop.cpp:619-624). |
| 4. At the end the Python tests of serve/ and tools/ in parts and the CPU ctest set, compared with the base; remove the REPORT/REVIEW files from the root in one last commit; no push | done - cleanup commits bcb5e7d31f and b043e043f9 remove the merged branches' REPORT/REVIEW/FIX files; the root keeps REPORT-merge-142a/b/c.md, which the base itself already carried (142a, 142b at d4bdf7d066) and which the plan's closing instruction requires (item 5). My re-runs: full CPU ctest 245/245 (scratch/build-cpu, -j 6); the named Python modules below all OK. `tools.test_repo_tidy.test_no_task_files_tracked` fails at HEAD listing FIX-REPORT.md and the three merge REPORTs - the same class the base already had (its tree carries 142a/b's reports); disclosed in the report, not a regression. No push (the manager's job). |
| 5. Finish with REPORT-merge-142c.md: a line per branch, test counts, and one list of every card check still owed | done - 6eb128b540 adds the relief-reader-fence-142 line, the re-run counts and the branch's card checks to the single manager list (REPORT-merge-142c.md:66-83, 134-143); every merged branch and the gate skip has a line. |

## Findings

Medium (carried from the branch's accepted MERGE-WITH-NITS, not introduced by this merge):

- M1. `open_with_root`'s copy-failure path broadens the OFF path. runtime/sched/src/host_loop.cpp:775-779: on a `mount_root` failure the row now sets `root_tried`, clears `root_at` and reads anew - the old `store_.short_of_memory()` hold-and-retry is gone for system roots too, so this fires with `root_doc` OFF as well and the OFF behaviour is not byte-identical to the base. Answers are unchanged (host_loop_test passes on both seats including `wait_shortfall_cases`, re-run by me), and the branch's own review (4dc2d787e7, MERGE-WITH-NITS) accepted it with the suggested one-line gate (`cfg_.root_doc && r.req.root_doc >= 0`). Carried as the branch left it, per the plan's step 1 (merge branches whose verdict is MERGE / MERGE-WITH-NITS).

Low:

- L1. The HIP check lists over-claim: REPORT-merge-142c.md:77-79 and FIX-REPORT.md name `remote_expert_opt.cu`, `src/core/glm_model.cu`, `src/hy4/hy4_model.cu` as checked, but none of the three is changed in `d4bdf7d..HEAD` (verified against the merge diff and the branch's own diff `4844f1ff..8a4b163a5e`, which touches only `src/mm3/mm3_model.cu` of those). Harmless over-reporting - my own `-fsyntax-only` of every actually-changed file passes (below).
- L2. FIX-REPORT.md (9f29de6a99) re-enters the root after the cleanup commits; `tools.test_repo_tidy` lists it with the merge REPORTs. The merge reports are the plan's closing artefacts and match the base pattern; FIX-REPORT.md is the fix pass's record - the manager may drop it at push time.
- L3. The disclosed `serve.test_stop` failures do not reproduce: run alone on HEAD it passes (21 tests OK, 1 skipped) and `serve/test_stop.py` is untouched by this diff (empty `git diff --stat`). The 6-part run's 15 failures look load-induced flakiness of a signal/timeout-sensitive module; the count is better than reported, not worse.

No FIX-FIRST ground remains: the previous review's H1 is merged and verified; every other required check was reachable in this worktree and done. No BLOCKED.md is written - nothing needed a manager action, a missing tool or file, or a scope decision.

## Checks re-run by me (this review)

CUDA, compile-only (nvcc 13.1, sm_75, `-j 6`, no binary run), with the changed objects force-deleted so every changed file really recompiled:
- scratch/build-cuda: `saguaro_host` (host_main.cpp, host_loop.cpp, engine_server.cpp), `saguaro_wire` (wire_gen.cpp), `maya_engine` (expert_source.cpp, remote_experts.cpp), `nemochonk_model` (nc_model.cpp), `maya-mm3` (mm3_model.cu) - all rc 0.
- scratch/build-qfn-cuda: `saguaro-qfn` (expert_source.cpp, peer_experts.cpp, remote_experts.cpp, prefill.cpp, generate.cpp) - rc 0, linked.

HIP `-fsyntax-only` through the coder's single configure (scratch/hip-syntax/configure/compile_commands.json, 676 entries, gfx1201, post-merge with no source change since; the full sweep was NOT run - integration runs it once): all 11 changed non-test files with an entry pass rc 0 - host_main.cpp, expert_source.cpp, peer_experts.cpp, remote_experts.cpp, prefill.cpp, generate.cpp, nc_model.cpp, host_loop.cpp, engine_server.cpp, wire_gen.cpp, mm3_model.cu. The other 12 changed files (the test sources and the Metal-only engines/qfn/metal/src/engine/window.cpp) have no HIP entry (MAYA_BUILD_TESTS=OFF in that configure; Metal sources are outside the HIP build) - no HIP check applies to them.

CPU ctest (scratch/build-cpu, CUDA/HIP off): 245/245 passed (`ctest -j 6`, scratch/review-ctest.log).

Python (one module at a time, /opt/llm/saguaro/.venv/bin/python): serve.test_model_host + serve.test_logprobs + serve.test_glimmer_encoding + serve.test_mistral5_encoding - 151 OK (53 skipped); tools.test_models_doc + tools.test_docs_new_engines + tools.test_setup_quant_choices + tools.test_cfg7_completeness + tools.test_repeatable_switches + tools.test_check_env_ban + tools.test_check_win_macros - 70 OK; serve.test_legacy_env_warn + serve.test_dashboard - 127 OK; serve.test_wire_codec + serve.test_wire_replay + tools.test_wire_cpp_codec - 18 OK; serve.test_stop - 21 OK (1 skipped). The coder's full serve 6-part and tools-suite counts were not re-run wholesale; the failures they disclose are pre-existing or (L3) not reproducing.

Other brief checks:
- Locks: no nested acquire of a non-reentrant lock in the diff - `reader_fence.hpp`'s `async_mu_` and `slot_mu_` are each taken alone (`wait_quiet` releases `async_mu_` before the slot scan, engines/qfn/include/saguaro_qfn/core/reader_fence.hpp:216-229); the `nc_model.cpp` `emu` lock_guards are short, unnested sections.
- Threads / stdout: `EngineServer::token_lp` (runtime/serve/src/engine_server.cpp:332-335) writes the blp frame then the batch_token frame, each a whole `io_.write`; the host loop stays single-writer per row group as before.
- Generated file: serve/qfn_engine.py is not in the diff (generator rule moot).
- Tests exercise the change: relief_fence_test (held reader, storm, never-ending reader, the `copy_blob` storm), host_loop_test's `lp_cases`/`root_doc_cases`, sample_logprobs_test - all re-run or built and passing.
- No paths outside the repo and no secrets in added code (absolute toolchain paths appear only in report prose); no D-069 product-name decision in added code (P40/9070/T4 appear only in the reports' card-check lists as measurement platforms and in pre-existing doc text).

## GPU tests left to the manager (none run here)

The card-check list in REPORT-merge-142c.md:113-158 stands in full: the host-logprobs card run, the `--root-doc` A/B, the `NEMOCHONK_LANE_SPLIT` A/B (P40 / RX 9070 XT), mac-both-review's Metal and soak checks, the relief give-way-under-load checks, the 668-file HIP sweep and the full CUDA+HIP builds (integration), and the merge-142b carry-overs. I ran no CUDA/HIP binary, no engine, and no nvidia-smi; every GPU artefact above was compile-only.