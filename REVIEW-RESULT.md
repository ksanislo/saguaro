# REVIEW-RESULT: qfn-saves-145 (S1 - the engine's session files out of the host's build)

FIX-FIRST

`git diff 2cc156995325fd1aa2b26d6c51ae3f2673994a8b..HEAD` (11 files, +609/-483: step 1 `60196f077c` + the report
`4621cc626f`) read against PLAN-qfn-saves-145.md and REPORT-qfn-saves-145.md. Step 1 is clean and I re-ran its gates
here CPU-only with no GPU of any kind. The branch is FIX-FIRST because the plan's required items 2, 3 and 4 are
missing and the plan's `qfn_store_test` "one new case for each wire cut" is deferred - per the brief, a required
item missing or deferred is FIX-FIRST whatever the reason. The step-1 work itself has no correctness bug at any
severity; the findings below are conformance (the unfinished plan), not defects in what was committed.

## What step 1 changed, and why it is sound (verified, no finding)

- `conversation_memory.cpp` -> header-only. The .cpp's bodies moved verbatim into
  `engines/qfn/include/saguaro_qfn/core/conversation_memory.hpp` (I compared all 16 moved functions old-vs-new:
  identical modulo the `detail::` qualification and `inline`). The file-scope anonymous-namespace atomic became one
  inline variable `detail::g_memory_limit_bytes` (conversation_memory.hpp:73) - one instance program-wide, same
  semantics as the old single-TU static; the once-warned `static std::atomic<bool> warned` inside
  `sample_host_memory` is a function-local static in an inline function, still one instance. The new
  `#include "platform/mac/mac_memory.hpp"` resolves through the engine's `runtime/mem` include root
  (engines/qfn/CMakeLists.txt:46) exactly as the old .cpp resolved it, and mac_memory.hpp is header-only and inert
  off-Apple, so every TU that includes the sampler now pulls it safely (the CUDA build compiled
  qfn_engine.cpp -> conversation_memory.hpp -> mac_memory.hpp green).
- `conversation_file.hpp:39-43,59-122`: the identity-hash constants (P1..P5, rotl, round1, load64) and the
  SessionHasher / SessionIdentityBuilder method bodies moved out of conversation_file.cpp's anonymous namespace to
  `strata::core` scope as inline - verbatim, so the session digest's value is unchanged. No ODR collision: the only
  other `rotl`/`round1`/`P1..` in the tree are runtime/conv/src/session_log.cpp:31-32, inside
  `saguaro::conv`'s anonymous namespace - a different namespace, not a redefinition. control_vectors.cpp (the host's
  session-digest reader) now reads them from the header; it is in the HIP database and compiles rc0 (below).
- `step_cuda.cpp:149-156`: `window_checkpoint_save/restore` now refuse with `kSeat` like the file's other seats.
  Verified dead on CUDA/HIP: the seam pair's only callers are conversation_state.cpp:224 and :260, both inside
  `#if defined(SAGUARO_GPU_METAL)`, so on a CUDA/HIP build no call site reaches CudaStep's overrides; no test
  exercises them (grep over engines/qfn/src, engines/qfn/tests, models, runtime: none). The strata program calls the
  free functions directly (generate.cpp:2157/7709-7715/17380/17412), which step 1 does not touch. No behaviour
  change, no test weakened.
- `qfn_engine.cpp:67,91-93,276-283`: seven session includes it never called dropped (session_identity,
  conversation_snapshot, conversation_file, session_save_reclaim, session_dir, checkpoint, read_beat). The CUDA build
  compiled and linked qfn_engine.cpp into both saguaro_qfn_host and strata with 0 errors - no dangling reference.
- CMake source lists: `conversation_memory.cpp` removed from SAGUARO_QFN_SRC_ENGINE
  (qfn_host_sources.cmake) and from the three test targets that compiled it (root CMakeLists.txt:3071
  relief_fence_test, engines/qfn/CMakeLists.txt:317 conversation_memory_test, :1311 memory_guard_test). No stale
  reference anywhere (grep over every CMakeLists/*.cmake: only a comment names the deleted file), and the rebuilt
  libstrata_engine.a carries no conversation_memory member. The test sources themselves are unchanged - the diff adds
  no assertion and removes none.
- Old code deleted in the SAME commit that replaces it (conversation_memory.cpp -378 in 60196f077c, bodies moved to
  the header, no wrapper, no second copy); the old program (strata / qfn/saguaro-qfn) still builds and links.

## Gates I re-ran here (CPU-only, no GPU of any kind)

- CUDA build of the changed targets, nvcc 13.1, arch 75, MAYA_GGML_DIR the pin 3cf03257, tests off, `nice -n 10
  ninja -j6 saguaro-model strata`, with the changed sources' objects deleted first so they recompile fresh: rc 0.
  step_cuda.cpp + conversation_file.cpp (strata_engine), qfn_engine.cpp (saguaro_qfn_host AND strata) all rebuilt;
  qfn/saguaro-qfn and saguaro-model both linked. The only warnings are pre-existing and in code the diff does not
  change: conversation_file.cpp:1501/1665 `-Wmissing-field-initializers` for `In::keep` (the `In in{...}` lines are
  unchanged base..HEAD, line numbers merely shifted up by the removed hasher bodies - present at base :1553/:1717),
  and moe_fused_iq.cu / mmq_nvfp4_w4a8.cu unused-function/redefinition warnings in untouched files. (review-cuda-build.log)
- HIP `-fsyntax-only` through the one-time configure's 757-entry database (tools/hip_syntax_check.py, rocm-7.1-syntax,
  ggml pin, gfx1201; the 668-file sweep stopped after configure and left to the integration): the three changed
  sources' 4 entries (conversation_file.cpp, step_cuda.cpp, qfn_engine.cpp x2) all rc 0, AND every other TU that
  includes the two changed headers and is compiled in the HIP build - session_identity.cpp, expert_source.cpp,
  layer.cpp, chunk_plan.cpp, control_vectors.cpp, host_telemetry.cpp, generate.cpp, qfn_resident.cpp x2 - all rc 0
  (13 entries, 0 fails). The engine .cpp files compile under the host CXX compiler with the HIP-compat environment
  (SAGUARO_USE_HIP=1, hip_compat cuda_runtime.h shim, gfx1201) - that is what the database records and what the build
  does for them. `conversation_memory.cpp` is deleted: no HIP part, nothing to check. `mac_memory.hpp` is a
  comment-only change in a Mac header (every function inert off-__APPLE__): no HIP part. The changed tests are absent
  from the database (MAYA_BUILD_TESTS=OFF) and have no HIP part. Warnings only: the pre-existing `In::keep` and
  pinned_ring.hpp:52/59 nodiscard (untouched file). (review-hip-configure.log)
- `qfn_store_test` (the plan-named module), CPU build, run once: OK. The full Store round-trip - create, ensure,
  feed, write, checkpoint, restore, park, make_resident, save, a NEW store load_dir, make_resident, every part
  byte-identical - plus the chat-restore-direct "never twice in RAM" proof (one copy 72831040 B < the chat 78172288 B
  < the bound 97715360 B) and the older-saves fallback (the 300-token older save came back against the 330 the index
  knew). (review-qfn-store-test.log)
- `relief_fence_test` built (CPU): rc 0 - it compiles expert_source.cpp -> conversation_memory.hpp, proving the
  header-only sampler and the dropped .cpp from its source list work in a test target. `conversation_memory_test`
  and `memory_guard_test` are gated behind the GPU backend (engines/qfn is only added under a CUDA/HIP/Metal
  branch, CMakeLists.txt:4295/4316/4329) and memory_guard_test additionally behind CUDA/HIP, so a plain CPU build
  cannot reach them; their one-line source-list change is verified by inspection plus the relief_fence_test build and
  the CUDA/HIP gates above. I did not run them (not plan-named).
- `tools/check_env_ban.py`: rc 1 on the one site `tools/gate/small_ram.py:677` (SAGUARO_IK2_SLOT_DIR), pre-existing
  and unchanged base..HEAD - not this branch's. The diff adds no env read (its `SAGUARO_*` hits are CMake variable
  and macro names in comments and report prose). `gen_env_switch_table.py --check` and `gen_settings_doc.py --check`
  both rc 0 - no settings/env drift. (review-env-ban.log, review-env-switch.log, review-settings-doc.log)

## Findings

### FIX-FIRST - the plan's required items, missing or deferred

1. **Plan item 2 - the five session files do not leave saguaro-model's inputs (MISSING, blocked).** The mechanism is
   built and preserved at `scratch/step2-cmake-session.diff` but not committed; the tree is reverted to the clean
   step-1 state (REPORT:9-12,38-90). The blocker is real and I traced it: the host's link still needs
   `conversation_state.o` because `read_run.o` (strata_sched, which the host links via
   engines/qfn/CMakeLists.txt:1660 -> :1678-1679) carries the inline checkpoint wrappers
   (src/conv/checkpoint.hpp:227/245/250) that reference `strata::core::conversation_checkpoint_save/restore`,
   defined in conversation_state.cpp:220/256 and called from read_run.cpp:37-38,61,187,215. `read_run.o` is pulled
   into the host by models/qfn/qfn_read.cpp:94 (`strata::sched::br_dec_windows()`). **The wire is link-time only -
   the checkpoint path is dead at host runtime:** the only caller of `strata::sched::read` (which holds the
   checkpoint calls) is generate.cpp:11364, which the host does not compile. **I also answered the verification the
   report left open:** `nm -uC` on the built conversation_state.cpp.o shows 73 undefined symbols, all cuda / C++
   runtime / libc - **zero references to conversation_snapshot / conversation_file / session_dir / session_log** - so
   once the conversation_state wire is resolved the other four can leave with confidence (matching the failed link's
   report that only conversation_state's two symbols were undefined). This is coder-fixable, two ways: (a) the
   largest partial piece the plan asks for - move conversation_snapshot/conversation_file/session_dir/session_log out
   of the host's inputs and keep conversation_state.o (the host needs it only for read_run's refs); or (b) the full
   step - sever the read_run wire so all five leave, e.g. move the read-beat statics (br_dec_windows, br_max,
   adm_multi, br_chunk, br_fast) into their own TU so the host links that without read_run.o's checkpoint machinery.
   Either way the strata program must keep building and running (it uses the checkpoint machinery through
   generate.cpp -> sched::read), so the severing must not touch the strata program's path.

2. **Plan item 1 - "cut each wire" is not fully done (PARTIAL).** Step 1 (60196f077c) cut the conversation_memory,
   step_cuda-checkpoint-seat, SessionHasher/Builder, qfn_engine-include and test-seat wires, each naming the Store
   call. The one wire still uncut is the read_run.cpp -> conversation_state.cpp checkpoint wire above (finding 1) -
   the host still reaches conversation_state through it.

3. **Plan item 3 - old save files read once and carried over, a test per format (MISSING, not started).** Nothing in
   the diff addresses `.sessionlog` and the earlier whole-file host saves (REPORT:92-96).

4. **Plan item 4 - CPU build + ctest, CUDA build of saguaro-model and the old program, HIP syntax of every changed
   file, tools/check_env_ban.py, settings docs regenerated (MISSING, not started by the coder).** The coder ran only
   step 1's CUDA build (REPORT:107-114); no ctest, no settings-doc regeneration. (My re-runs above are review
   verification, not the coder's completion of the item - the full ctest and the settings-doc regeneration are still
   owed.)

5. **Plan item B - "models/qfn/tests/qfn_store_test, one new case for each wire cut" (MISSING, deferred).** The diff
   does not touch qfn_store_test.cpp; no new case was added. The step-1 commit message defers them ("the
   qfn_store_test case for each wire cut ... follow this commit"), and the brief counts a deferred required item as
   missing. qfn_store_test still passes as-is (I ran it), but the plan's per-wire-cut cases are not there.

### Nits (non-blocking, no action required to merge - listed for the record)

- N1: `engines/qfn/include/saguaro_qfn/core/conversation_memory.hpp` has no trailing newline (the diff's last line
  is `\ No newline at end of file`). Same shape as the prior branch's disclosed nit N4.
- N2: step 2 reverted entirely rather than taking the largest partial piece the plan asks for ("do the largest part
  that deletes code"). Disclosed with reason (budget + the then-unverified conversation_state.o dependency); my
  finding 1 shows the partial piece (move four, keep conversation_state) is viable, so the coder can take it next.
- N3: REPORT-/REVIEW-RESULT files are committed into the branch's tree with a named-path `git add`, against
  ref/RULES.md 12-28 line 14 ("never committed into the branch's tree") - but this is the disclosed standing pattern
  every prior branch on this line of work used; REVIEW-RESULT.md is tracked and not git-ignored here.
- N4: `conversation_memory_test` / `memory_guard_test` (two of the three test targets whose source lists the diff
  changed) are gated behind the GPU backend and were not built in the CPU build; their change is inspection-verified
  plus the relief_fence_test build and the CUDA/HIP gates. Not a defect - a coverage note.

## Plan conformance

| PLAN item (PLAN-qfn-saves-145.md) | status |
|---|---|
| 1. List what the host still reaches of the engine's session files; cut each wire, naming the Store call | missing (partial: 60196f077c cut the conversation_memory / step_cuda-seat / SessionHasher / qfn_engine-include / test-seat wires; the read_run.cpp -> conversation_state.cpp checkpoint wire remains uncut - finding 2) |
| 2. Those five files leave saguaro-model's inputs; strata keeps them to S10 | missing (blocked on the read_run wire; mechanism at scratch/step2-cmake-session.diff, tree reverted, not committed - finding 1) |
| 3. Old save files (.sessionlog and earlier host files) read once and carried over, a test per format | missing (not started - finding 3) |
| 4. CPU build + ctest, CUDA build of saguaro-model and the old program (arch 75), HIP syntax of every changed file, tools/check_env_ban.py, settings docs regenerated; no GPU | missing (coder ran only step 1's CUDA build; no ctest, no settings-doc regen - finding 4) |
| A. Each step deletes the old code in the SAME commit; no wrapper, no second copy; the old program still builds and runs | done (step 1: conversation_memory.cpp -378 deleted in 60196f077c, bodies moved verbatim to the header, no second copy; strata / qfn/saguaro-qfn still links) |
| B. If a step does not fit: say the dependency and do the largest part that deletes code; ALSO qfn_store_test one new case per wire cut | missing (no partial step 2 taken - nit N2; no qfn_store_test cases added - finding 5) |
| C. One commit per step; REPORT with old lines before/after and card runs owed (G4 save/restart/restore; a 200K chat) | done (step 1 = 60196f077c, one commit; REPORT 4621cc626f carries the before/after via git show and lists the G4 / 200K card runs owed) |

The binding conformance rule (REVIEW-BRIEF: a required item missing or deferred is FIX-FIRST whatever the reason) is
what sets the verdict: items 1 (partial), 2, 3, 4 and B are missing or deferred. No test changed from answered to
refused/fails and no assertion was weakened (the diff adds no test change at all), so that separate FIX-FIRST trigger
does not additionally apply.

## Card runs owed (the manager's - GPU, none run here)

Restated from REPORT:98-105, unrun in this review (no GPU of any kind): G4 - save a conversation, restart, restore it
whole, on a card, for the Qwen host; a 200K-token chat through the host's save/restore path; and the full HIP sweep
(668 files) plus any CUDA builds beyond the arch-75 one done here. The host's save/restore is the Store's (proven
CPU-side by qfn_store_test, which I ran green), but these card runs are the manager's to schedule and nothing here
substitutes for them.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 12-28 (the env-switch
procedure - no new SAGUARO_* read, check_env_ban rc 1 on the one pre-existing site only - and commit hygiene - no
Co-Authored-By / Claude-Session / Assisted-by trailers on 60196f077c or 4621cc626f) and the brief's D-069 (clean -
no card-product-name decision in the diff) checked instead.

Process: REVIEW-RESULT.md is the only file I wrote or committed (named path); no code edited; scratch/ holds every
log and the two helper scripts (review-cuda-build.log, review-hip-configure.log, review-qfn-store-test.log,
review-env-ban.log, review-env-switch.log, review-settings-doc.log, scratch/hip_configure_only.py,
scratch/review-old-conv-memory.cpp); relative paths only; no cd out, no git stash, no pkill -f / pgrep -f; no
sub-agents; test modules run one at a time (qfn_store_test only); no GPU test binary, no engine, no nvidia-smi /
rocm-smi load; no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; nothing pushed (the manager's
job).