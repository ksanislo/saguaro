MERGE

# REVIEW-RESULT - caught-up-tests2-144, re-review after fixes (diff d09c93f8..HEAD)

The previous review (REVIEW-RESULT.md at 280f850c78) was FIX-FIRST on F1 (the GPU-tests-left-to-manager
list omitted five card-side modules) with N1 (two nemochonk device-test paths wrong) and N2 (disclosed
observation, not a defect). Since then the branch carries 5c679e2b89 (F1 fix), d964051891 (N1 fix) and
c4c0b657ee (FIX-REPORT.md). Both fix commits touch REPORT-caught-up-tests2-144.md only; no code, test,
generated or build file changed anywhere in d09c93f8..HEAD, so no HIP syntax check and no CUDA build is
needed (no file the branch changed has a HIP or CUDA part), and no GPU test was run by this review.

## F1 - fixed, verified (5c679e2b89)

The five omissions are now in REPORT-caught-up-tests2-144.md:157-169, each checked by this review against
its CMake registration before accepting the addition:

- glm_decode_bench - models/glimmer/CMakeLists.txt:295-299 (add_executable + add_test, LABELS
  glimmer-device SKIP_RETURN_CODE 77). Present in the Glimmer line, whose own convention already lists the
  benches (glm_read_bench et al.).
- nemochonk_mm_native_route_device_test - models/nemochonk/CMakeLists.txt:660-665 (add_test, LABELS
  nemochonk-device; the comment says the manager runs it on a card). Present.
- nemochonk_moe_read_device_test - models/nemochonk/CMakeLists.txt:176-177 (EXCLUDE_FROM_ALL inside
  `if(TARGET nemochonk_moe_read)`); the report notes that condition. Present.
- nemochonk_model_seams - models/nemochonk/CMakeLists.txt:484-485; models/nemochonk/tests/model_seams.cpp:1
  ("G1's bisection on a card"); no add_test, marked run-by-hand in the report. Present.
- nemochonk_speed_ab - models/nemochonk/CMakeLists.txt:171-173 (EXCLUDE_FROM_ALL);
  models/nemochonk/tests/speed_ab_main.cpp:1; no add_test, marked run-by-hand. Present.

Completeness re-swept by this review: every card-side registration under the branch's scope is now named -
the six glimmer-device targets in models/glimmer/CMakeLists.txt (glm_mmvq_device_test:271, glm_rows_bench:279,
glm_read_bench:286, glm_read_split_bench:291, glm_decode_bench:298, glm_fast_routes_device_test:308,
glm_lanes_device_test:552), the two at the root (glm_read_device_test, glm_read_beside_test,
CMakeLists.txt:3962-3976), the four metal tests (cmake/metal_kernels.cmake:43-58+), and the seven nemochonk
card-side targets (CMakeLists.txt:171-177, 484-485, 632-665). None of the 95 mutation-checked modules is
card-side, so the checked set is unaffected.

## N1 - fixed, verified (d964051891)

The two entries now name their ctest targets with the real sources: nemochonk_ep_merge_device_test
(tests/ep_merge_device_test.cpp, models/nemochonk/CMakeLists.txt:641-644) and
nemochonk_mm_gemv_parity_device_test (tests/mm_gemv_parity_device_test.cpp, CMakeLists.txt:650-655).
Confirmed: models/nemochonk/tests/device/ holds only dsa_device_test.cpp, mqa_device_test.cpp and
mm_device_test.cpp (the three that DID run here as cardless stub builds); the two sources sit directly in
models/nemochonk/tests/. The sibling "dsa_topk_launch_test.cu" (target nemochonk_dsa_topk_launch_test,
CMakeLists.txt:632-639) is left by file name - unambiguous, the source exists at that exact path; not a defect.

## N2 - unchanged, correctly

The review itself marked it "observation, disclosed - not a defect"; FIX-REPORT.md's reasoning (no code or
test file changed in the fix session, so no new run logs were owed) is sound.

## Verification this review did (all CPU-only, inside the worktree)

- Diff scope: `git diff d09c93f8..HEAD` = REPORT-caught-up-tests2-144.md, REVIEW-RESULT.md, FIX-REPORT.md -
  markdown only; `git status` clean; the fix commits touch only the report (git show --stat).
- No planted fault stays: scratch/fault diffs clean against the worktree for models, src, include, runtime,
  serve and engines (diff -rq, __pycache__ excluded) - re-checked this review.
- Baseline evidence: scratch/baseline-cpp-real.log has 83 rc=0 lines plus the ALLDONE marker (the 82 C++
  baselines + the appended glm_draft_loop_test), matching the report.
- The report's table is untouched by the fixes (the fix diff touches only the GPU-list section, lines
  157-169); the 95 rows and the nine replaced fault choices stand as the previous review verified them
  (coverage: serve ten = ten biggest serve/test_*.py minus test_model_host.py; qfn 5/5; glimmer cardless
  37/37; nemochonk cardless 43/43; guarded-line spot checks all matched).
- No tests re-run: no code, test or generated file changed since the report's own runs; serve/qfn_engine.py
  unchanged (no generator involvement). No locks, threads or stdout changes (no code changed). No paths
  outside the repo (scratch/ only), no secrets. D-069: no decision by a card's product name anywhere in the
  diff - the report names labels and targets, not cards.
- Observations, not defects: the root-level GPU tests outside the branch's scope (mm3_link_test,
  rt_device_arena_card_test, device_picker_test, the metal-backend tests in cmake/metal_backend.cmake) are
  not in the manager list - they guard no module this branch mutation-checked, so they are outside the
  report's "GPU tests left to the manager" scope, as in the previous review.

## Plan conformance

| item | requirement (PLAN-caught-up-tests2-144.md / task instructions) | status |
|---|---|---|
| P1 | Scope: cardless tests of models/{qfn,glimmer,nemochonk}/tests + the ten biggest serve/test_*.py | done (8c3c4bccb9) - 95 modules, coverage verified by the previous review, re-confirmed here |
| P2 | Method: name the guarded product line per test, plant a fault in a scratch copy, the test must fail | done (8c3c4bccb9) - table carries guarded line + fault + catch for all 95; scratch/fault, build and baseline logs present; fault tree clean (re-checked) |
| P3 | Repair anything that passes with a fault in, one commit a file | done (vacuous) - no module passed, so no repair commits, correctly |
| P4 | No planted fault stays | done - scratch/fault diffs clean vs the worktree (models, src, include, runtime, serve, engines), re-checked this review |
| P5 | REPORT with the same table as part one | done (8c3c4bccb9) |
| P6 | Task instruction: GPU tests left to the manager are listed in the REPORT | done (5c679e2b89, d964051891) - the five omissions added and the two paths corrected, each verified against its CMake registration; completeness re-swept by this review |
| P7 | Task instruction: no GPU work by the coder; GPU tests listed, not run | done - the report ran none; the list (now complete) is what the manager runs |

Rules checked: none touched (the diff adds only markdown; plans/arch-next/SPEC-saguaro.md is not present in
this worktree; ref/RULES.md binds the speed jobs, none of its rules is engaged by a report-only diff).