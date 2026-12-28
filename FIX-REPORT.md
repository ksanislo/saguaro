# FIX-REPORT - caught-up-tests2-144 (fixes for REVIEW-RESULT.md)

Both commits touch only REPORT-caught-up-tests2-144.md; no code, test, generated or build file changed.

## F1 - the GPU-tests-left-to-manager list omitted five card-side modules - FIXED (5c679e2b89)

Each omission was verified against its CMakeLists registration before being added to the section
"GPU tests left to the manager (none run here)" of REPORT-caught-up-tests2-144.md:

- glm_decode_bench - models/glimmer/CMakeLists.txt:295-299 (add_executable + add_test, LABELS
  glimmer-device, SKIP_RETURN_CODE 77). Added to the Glimmer line, which the section already labels
  "glimmer-device / metal / bench" - the review is right that the report's own convention puts benches
  (glm_read_bench et al.) here.
- nemochonk_mm_native_route_device_test - models/nemochonk/CMakeLists.txt:660-665 (add_executable at :660,
  add_test + LABELS nemochonk-device at :664-665); the CMake comment says "It needs a card: ... the manager
  runs it". Added.
- nemochonk_moe_read_device_test - models/nemochonk/CMakeLists.txt:176-177 (EXCLUDE_FROM_ALL, inside
  `if(TARGET nemochonk_moe_read)`); its source's first line says "on a card: the experts' three paths ...
  against the CPU rows of moe.hpp". Added, with the registration condition noted so the manager knows it
  only exists in a build where nemochonk_moe_read is a target.
- nemochonk_model_seams - models/nemochonk/CMakeLists.txt:484-485; models/nemochonk/tests/model_seams.cpp:1
  "G1's bisection on a card", CMake comment "a debugging entry, run by hand on a card" (no add_test). Added,
  marked run-by-hand.
- nemochonk_speed_ab - models/nemochonk/CMakeLists.txt:171-173 (EXCLUDE_FROM_ALL); tests/speed_ab_main.cpp:1
  is the family's speed A/B tool, invoked with --devices on a card (no add_test). Added, marked run-by-hand.

All five confirmed absent from the report's table and list before the edit (grep), and all five are
card-side: none of the 95 mutation-checked modules was one of them. Report-only change, one commit.

## N1 - two nemochonk device tests carried the wrong directory - FIXED (d964051891)

The list said "tests/device/ep_merge_device_test, tests/device/mm_gemv_parity_device_test"; verified:
models/nemochonk/tests/device/ holds only dsa_device_test.cpp, mqa_device_test.cpp, mm_device_test.cpp
(plus CMakeLists.txt and cuda_runtime.h), while the two sources sit directly in models/nemochonk/tests/
and register as ctest targets nemochonk_ep_merge_device_test (CMakeLists.txt:641-644) and
nemochonk_mm_gemv_parity_device_test (CMakeLists.txt:650-655). Rewritten by ctest target name with the
real source in parentheses, matching the target-name style of the five F1 additions. The sibling entry
"dsa_topk_launch_test.cu" (target nemochonk_dsa_topk_launch_test, CMakeLists.txt:632-639) was not flagged
and is unambiguous, so it was left as it stood.

## N2 - no per-fault run logs retained - NOT CHANGED (no defect to fix)

The review itself marks this "observation, disclosed - not a defect": the report discloses that the serve
ten and eleven glimmer/qfn re-runs had fresh faults whose lines were not recoverable, and the reviewer's
own spot checks found the record consistent (baseline log all rc=0, evidence files present, fault tree
clean). There is no code or report change that would repair an observation; the scratch/ run logs of the
original session were the coder's evidence, and this fix session changed no product or test file, so no
new run logs were owed.

## HIP / CUDA

The branch diff (d09c93f8..HEAD, including both fix commits) is REPORT-caught-up-tests2-144.md and
REVIEW-RESULT.md only - markdown. No file the branch changed has a HIP part, so no HIP syntax check was
needed (none run; the configure-once sweep was likewise unnecessary). No CUDA target is touched, so there
is no CUDA build to run - nothing deferred, nothing to build.

## Tests run

None needed: both fixes are report-only (markdown). No CPU test module was re-run - the plan's cardless
modules were all run and recorded by the report's own commits, and no code changed since. No GPU test,
CUDA/HIP binary, engine or nvidia-smi load was run here; the cards were left untouched.

## GPU tests left to the manager (the complete list, now in the fixed report)

None were run here. Glimmer (labels glimmer-device / metal / bench): glm_read_device_test,
glm_read_beside_test, glm_lanes_device_test, glm_mmvq_device_test, glm_fast_routes_device_test,
glm_attn_metal_test, glm_dflash2_metal_test, glm_head_metal_test, glm_read_metal_test, glm_read_bench,
glm_rows_bench, glm_read_split_bench, glm_decode_bench. Nemochonk: nemochonk_ep_merge_device_test
(tests/ep_merge_device_test.cpp), nemochonk_mm_gemv_parity_device_test
(tests/mm_gemv_parity_device_test.cpp), nemochonk_dsa_topk_launch_test (tests/dsa_topk_launch_test.cu),
nemochonk_mm_native_route_device_test (tests/mm_native_route_device_test.cpp), nemochonk_moe_read_device_test
(tests/moe_read_device_test.cpp, only when nemochonk_moe_read is a target), nemochonk_model_seams
(tests/model_seams.cpp, by hand on a card), nemochonk_speed_ab (tests/speed_ab_main.cpp, by hand on a
card). Also for the manager, from the report's Open questions (not a GPU test): glm_stage_gate_test's
fault is caught by a hang (rc=124); a deadline assertion in the test would turn it into a named failure -
a test change, left there deliberately.

## Blocked

Nothing was blocked; every finding was actionable inside this worktree.