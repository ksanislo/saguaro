# BLOCKED.md - p4-unit-17

The plan's required HIP syntax check cannot be run by the agent - its --rocm/--ggml toolchain trees live outside the
worktree and the agent run rule refuses any path outside it - so the manager must run it over the two touched
translation units or amend the plan item in writing.

## What is blocked

- PLAN-p4-unit-17.md:11-12 requires the HIP syntax check as part of the byte-identical-behaviour evidence:
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`.
- PLAN-p4-unit-17.md:15 (MANAGER 12-19) makes it binding for the agent: "Run both in the next stage - they are
  required, not the manager's."
- The coder ran the CUDA sm_75 build but deferred the HIP check (REPORT-p4-unit-17.md:158-166 section 4, :229-231
  section 6 open question 6): the two toolchain trees are outside the worktree, and the agent run rule ("never read,
  list or write any path outside it ... such a command is refused AND ends your run") forbids the command. The same
  rule binds the reviewer, so the review did not run it either.
- Per REVIEW-BRIEF.md's binding plan-conformance rule ("Any required item missing or 'deferred' by the coder is
  FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the reason given"), the review's verdict is FIX-FIRST on this
  ground alone (REVIEW-RESULT.md B1). It is the only missing item - the other twelve plan items are done with
  commits, re-verified by this review.

## What the manager must do (either)

1. Run the check over the files this unit touches. The tool's default glob covers REPO/src/*.cu only
   (tools/hip_syntax_check.py:66-70), so the two translation units must be named explicitly:
   `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
   /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16 engines/qfn/src/exec/stage_serve.cpp
   engines/qfn/src/program/generate.cpp`
   (the plan's exact tree paths; the plan notes the toolchain is on mangonel, and this host is mangonel).
2. Or amend/waive PLAN-p4-unit-17.md's HIP item in writing, noting the conflict: the plan's MANAGER note (12-19) says
   the sandbox allows the two trees now, while the agent run rule forbids paths outside the worktree - one of the two
   is stale and should be corrected.

Code-side risk is nil on inspection: the unit is a pure host-thread move (zero device names in the moved region, no
.cu touched, the map's "GPU owed: none" holds for the code), so a pass is the expected outcome - but closing the item
is the manager's.

## Standing owed list (unchanged, listed here so the manager has it in one place)

- The real macOS build (qfn-metal CI) - owed since unit 8; the new Metal seat (engines/qfn/metal/CMakeLists.txt's
  host-source list) compiles in check_non_linux's Mac-approximation world only.
- The on-card SAGUARO_STAGE_SERVE A/B - standing: the feature is opt-in and GPU-gated, and no CPU test executable
  links strata_exec (REPORT-p4-unit-17.md section 6 open question 3, the unit-9 O4 class).
- Unit 13's G1 (the on-card split-plan identity), unit 9's HIP/Metal/Windows/SAGUARO_QFN=ON list, the 13 CONFLICT
  branches' merge decisions, the device-heavy successors' card gates.
