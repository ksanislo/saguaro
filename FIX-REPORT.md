# FIX-REPORT: qfn-saves-145 - the review's FIX-FIRST findings fixed

The review (REVIEW-RESULT.md, tip 6cacce72a8) is FIX-FIRST on the plan's required items 1 (partial), 2, 3 and 4
missing/deferred and the plan's item B (qfn_store_test, one new case for each wire cut) deferred. Every finding
below is fixed and committed; the nits are fixed or answered. No GPU of any kind was used - every build here is an
arch-75 cross-compile (nvcc 13.1), a CPU build, a `-fsyntax-only` compile or analysis; the card runs are owed and
listed at the end.

## Finding 1 + 2 (plan items 2 and 1 - the five session files leave saguaro-model's inputs; the last wire cut)

**Fixed - `bdb712bc03`.** The review's option (b), the full step: the wire is severed and all five leave.

- The wire: `read_run.o` (strata_sched) carries the inline checkpoint wrappers (`src/conv/checkpoint.hpp:227/245/250`)
  that reference `strata::core::conversation_checkpoint_save/restore` (defined in `conversation_state.cpp`, one of the
  five); the host pulled `read_run.o` in through `models/qfn/qfn_read.cpp:94`'s `strata::sched::br_dec_windows()`.
  Link-time only, dead at host runtime (the only caller of `strata::sched::read` is `generate.cpp:11364`, which the
  host does not compile) - the review traced it, and `nm -uC` on the built `conversation_state.cpp.o` (73 undefined,
  zero references to the other four) answered the report's open verification.
- The cut: the region's five read-beat accessors (`adm_multi`, `br_max`, `br_fast`, `br_chunk`, `br_dec_windows`) and
  the three env reads inside their first-call statics move verbatim out of `read_run.cpp` into the new
  `engines/qfn/src/sched/read_beats.cpp` (+96 lines; `read_run.cpp` +9/-74: the five definitions out, the
  now-unused `<cstdlib>`/repeatable.hpp includes out, the comments aligned). The declarations stay in `read_run.hpp`
  (comment aligned); the file joins the GPU gate beside `read_run.cpp` (`strata_sched`'s `target_sources` on
  CUDA/HIP, `SAGUARO_QFN_SRC_SCHED_GPU` on Metal - `br_max` reaches `Prefill`, whose header reaches
  `<cuda_runtime.h>`). The host's `br_dec_windows` call now pulls `read_beats.o` out of strata_sched, and
  `read_run.o` - with the checkpoint machinery - stays out of the host's link. The strata program's path
  (generate.cpp -> sched::read -> the checkpoint machinery) is untouched: strata still compiles and links it.
- The five leave the host's build (plan item 2): `qfn_host_sources.cmake` gains `SAGUARO_QFN_SRC_SESSION`
  (conversation_snapshot, conversation_state, conversation_file, session_dir, session_log) and they leave
  `SAGUARO_QFN_SRC_ENGINE`, so `strata_engine` (CUDA/HIP) and `strata_metal_host` (Metal) lose them; they ride
  `strata`'s SOURCES on every backend (engines/qfn/CMakeLists.txt's strata target, backend_metal.cmake's strata
  target) - not its LINK_LIBRARIES, which `saguaro_qfn_host` takes as `_qfn_program_libs`. The engine's three
  conversation tests compile the SESSION list directly; the nine direct-compile session tests never linked
  `strata_engine` and are untouched; `session_identity.cpp` stays in `strata_conv` (leaves at S5; the host never
  pulls its object in).
- Verified, no GPU: the CUDA build (nvcc 13.1, arch 75, ggml pin 3cf03257, the changed sources' objects deleted
  first, nice -j6) of **saguaro-model AND strata** rc 0 - `nm` on the built `saguaro-model`: `br_dec_windows`
  present (from read_beats.o), `conversation_checkpoint_save/restore` and `strata::sched::read` absent;
  `libstrata_engine.a` carries none of the five; `strata` compiles all five from its SOURCES and still links
  (saguaro-qfn). The three conversation tests and the ten direct-compile session tests all build and link
  (scratch/fix-step2-conv-tests-build.log, scratch/fix-step2-session-tests-build.log; the only warnings the
  pre-existing `In::keep` missing-field-initializers). The Metal change is inspection-verified (no Mac here) -
  the same shape the review's own step-2 attempt carried.

Old lines: `git show bdb712bc03` (6 files, +159/-88; read_beats.cpp new).

## Finding 3 (plan item 3 - old save files read once and carried over, a test per format)

**Fixed - `b1a04c39ec` (the tests) + the runs below.** What "read once and carried over, as today" is, per format:

- **The host's earlier whole-file saves** (`.sgcv`, `SGCV00`, append off - the format before the appending log):
  the Store reads them once (`load_dir` indexes them, `read_file` takes the whole-file path) and carries them over -
  the next save writes the current format (`SGCVLOG1`), and the chat reads back whole after. This is the mechanism
  store_test's `old_format` case pins at the runtime level ("a file of the version before is read, and written new");
  the new qfn_store_test case pins it on the family's parts: save whole -> a restart under the appending setting
  reads it once and the chat comes back whole (G4) -> the next save is the appending format -> a further restart reads
  the carried-over chat whole.
- **The older program's `.sessionlog` / `.session` files**: not the host's to read - the Store never reads them
  (store.hpp:83-85: "nothing here reads them"; `load_dir`'s own line: "such a chat is read once in full when it goes
  on"). The reading and carrying over is the older program's, and it stands as today: the branch keeps the engine's
  session files in `strata`'s sources to S10 (plan item 2), so saguaro-qfn still reads `.sessionlog` (format v3) and
  `.session` (v1/v2) exactly as before - proven by running the two per-format tests, unchanged: **session_log_test
  86 checks passed** (.sessionlog: append, rewind, torn saves, the old format) and **conversation_file_test 293
  checks passed** (.session v1/v2, the frozen golden) - both CPU-only, one at a time, TMPDIR under scratch/
  (scratch/fix-session-log-test.log, scratch/fix-conversation-file-test.log). The host's side is pinned by the new
  qfn_store_test old-files case: the files are not indexed, a save leaves them alone, the aged one drops at the
  folder's open (`old_days`) and the recent one leaves first for the cap's room (`start_room`), the Store's own file
  and the chat staying whole.

Why the host does not itself read `.sessionlog` and carry it over: that would put the engine's session-file readers
(conversation_file.cpp / session_log.cpp) back into the host's build - the very thing plan items 1-2 cut - and the
two formats do not share a layout (the Store's parts are the family's eight declared state parts; the engine's files
hold the engine's own encodings). The migration decision (when a user's old folder moves to the host) is the
manager's at the switch-over (S10), not this branch's; this branch preserves today's behavior per format and tests
each.

Old lines: `git show b1a04c39ec` (2 files, +442/-1).

## Finding 4 (plan item 4 - the gates; not run by the coder)

**Done - every gate run here, CPU-only, no GPU of any kind:**

- **CPU build + ctest**: the full CPU build rc 0 (823 steps; scratch/fix-cpu-build.log; the warnings all in files
  the branch does not change - moe_cpu_lane.cpp, engine_server.cpp, store.cpp:1538, ik2_model.cpp, ...). The full
  ctest, one at a time (TMPDIR under scratch/, CUDA_VISIBLE_DEVICES empty): **279 passed, 0 genuine failures, the 12
  "Not Run" the pre-existing EXCLUDE_FROM_ALL set** (ds4_engram_reader_test ... granule_arena_lock_test - the
  binaries are absent from a CPU build, the same 12 the sister branch's reviews record; scratch/fix-ctest-full.log).
  The plan-named and family modules all pass: **qfn_store_test** (19.87 s, with the eight new cases),
  **host_loop_test** (96.62 s), **store_test** (32.98 s), **store_stress_test** (22.49 s), **relief_fence_test**
  (6.11 s - the expert_source seat reading the header-only sampler), qfn_spec_test, qfn_engine_test,
  qfn_host_slot_test, qfn_open_windows_test, qfn_arena_host_test.
- **CUDA build of saguaro-model and the old program (arch 75)**: rc 0 at the step-2 tip with the changed sources'
  objects deleted first (scratch/fix-step2-cuda-build.log) and re-run at the final tip (scratch/fix-cuda-build-final.log,
  both linked fresh; the only warnings the pre-existing `In::keep` and the untouched-file moe_fused/mmq ones).
  nvcc 13.1, MAYA_GGML_DIR the pin 3cf03257, nice -j6.
- **HIP -fsyntax-only of every changed file**: the one-time configure re-run through tools/hip_syntax_check.py's
  own prepare+run_configure (scratch/hip_configure_only.py; rocm-7.1-syntax, ggml pin, gfx1201) -> a 758-entry
  database (+1: read_beats.cpp), **the 668-file sweep stopped after configure, as the brief says** (the integration
  runs it once). The 17 database entries of the branch's changed sources and of every TU compiled in the HIP build
  that includes the changed headers - conversation_file.cpp, step_cuda.cpp, qfn_engine.cpp x2, read_run.cpp,
  read_beats.cpp, session_identity.cpp, expert_source.cpp x2, layer.cpp, chunk_plan.cpp, control_vectors.cpp,
  host_telemetry.cpp, generate.cpp x2, qfn_resident.cpp x2 - **all rc 0** (scratch/fix-hip-syntax.log,
  scratch/hip_syntax_entries.py); the warnings all in untouched files' headers (the pinned_ring/vram_mark
  hipError_t nodiscard, the glm_pack_generate missing-field-initializers) or the pre-existing `In::keep` pair.
  Files with **no HIP part** (nothing to check, named per the brief): `conversation_memory.cpp` (deleted - step 1);
  `conversation_memory.hpp` (this round's change is the trailing newline, a whitespace; every TU that includes it
  is in the 17 above, rc 0); `mac_memory.hpp` (step 1's comment-only change, inert off-__APPLE__);
  `conversation_file.hpp` / `read_run.hpp` (headers - their TUs are in the 17, rc 0); the four CMake files
  (qfn_host_sources.cmake, engines/qfn/CMakeLists.txt, backend_metal.cmake, models/qfn/CMakeLists.txt);
  `qfn_store_test.cpp` (a test - absent from the database, MAYA_BUILD_TESTS=OFF); `config/env_reads_allow.txt`;
  the reports. The Metal seat change (backend_metal.cmake + read_beats.cpp under SAGUARO_QFN_SRC_SCHED_GPU) is
  inspection-verified - no Mac here.
- **tools/check_env_ban.py**: rc 1 on the one pre-existing site only (tools/gate/small_ram.py:677
  SAGUARO_IK2_SLOT_DIR, unchanged base..HEAD - not this branch's, left as the base stands; the review recorded the
  same). The branch's own three env reads moved with their code (read_run.cpp -> read_beats.cpp), and the allowlist
  holds (file, name) pairs, so the pairs moved with them - `5912a5ead8`, the reviewed diff CFG-2 asks for
  (config/env_reads_allow.txt, 3 pairs over, nothing else; `--write`'s extra blessing of the pre-existing
  small_ram.py site was NOT taken into the commit - that site stays red as at base).
- **Settings docs regenerated**: gen_env_switch_table.py --check rc 0 and gen_settings_doc.py --check rc 0
  (scratch/fix-env-switch.log, scratch/fix-settings-doc.log) - the env-switch table and the settings docs carry no
  per-file sites and no drift: the docs are current as committed, nothing to change (the same result the review
  recorded; plan item 4's "regenerated" is satisfied by the check - regenerating would write the same bytes).

## Finding 5 (plan item B - qfn_store_test, one new case for each wire cut)

**Fixed - `b1a04c39ec`.** Eight new cases (the six wires + the two old formats above), each naming the Store call
that does the work (plan item 1's "naming the Store call that does it"):

| wire cut (step 1: 60196f077c; step 2: bdb712bc03) | the Store call | the new case |
|---|---|---|
| conversation_memory - the RAM sampler, header-only; the give-way it fed | `Store::give_saved_copies()` / `StoreConfig::host_free` (host_free's proof is the chat-restore-direct section already in the test) | give-way: two saved-and-parked chats, the coldest one's RAM copy leaves for its file, the newer stays, the copy that left reads back whole |
| step_cuda.cpp's window_checkpoint seat (refused as the file's other seats) | `Store::checkpoint()` / `restore_checkpoint()` / `keep_point()` | points: point_every on, the state at a grown length kept as a point, overwritten, rolled back to it (bytes), the point standing as the checkpoint for the next rollback |
| SessionHasher / SessionIdentityBuilder + the identity hash's constants (inline in conversation_file.hpp) | the session digest's value unchanged - pinned | digest: the control-vector digest's shape over a fixed input at 0xef3ca4ca841f69c9 - the value the base revision's own conversation_file.cpp code gives (scratch/identity_pin.cpp compiled both halves, old and new: equal) |
| qfn_engine.cpp's seven session includes (dropped, never called) | the host's saves are the Store's only | folder: save, restart, make_resident, grow, save again - the folder holds the Store's files (.sgcv) and nothing else, no engine session artifact (.session, .sessionlog, a tmp) appearing |
| the test seats (the sampler read through the header) | the header-only sampler in a TU with no conversation_memory.cpp | sampler: a fixture meminfo + a cgroup with no memory controller files (MemAvailable the sample; the operator's cap the flag term), the cap one for the program (detail::g_memory_limit_bytes), the machine's own files sampling |
| read_run.cpp's checkpoint path (step 2's cut) | the host's read-path checkpoints: `save_root()` / `find_root()` / `mount_root()` | roots: the root checkpoint saved at the prompt's root, found by a continuation, mounted into a new record - every part the root's, whole |

Plus the two format cases (finding 3). The test's include seats `runtime/mem` (the engine's own include root for
`platform/mac/mac_memory.hpp`, the sampler's include), the standalone build comment beside it. Run once, CPU only:
**OK** - the new cases' checks all pass and the older sections reproduce their figures (the direct section's one
copy 72831040 B < the chat 78172288 B < the bound 97715360 B; the older save 300 of the 330 the index knew)
(scratch/fix-qfn-store-test.log).

## Nits

- **N1 (conversation_memory.hpp no trailing newline)**: fixed - `b3bc66c771` (a newline appended, no other change;
  the CUDA build's dependent TUs rebuild and both targets relink rc 0).
- **N2 (step 2 reverted rather than the largest partial piece)**: moot - the full step 2 is taken (finding 1): all
  five leave the host's inputs, the largest part that deletes code, the review's option (b).
- **N3 (REPORT-/REVIEW- files committed named-path against ref/RULES.md 12-28 line 14)**: no action - the review
  records it as the disclosed standing pattern every prior branch on this line used, "not a defect", and REVIEW-RESULT.md
  is tracked and not git-ignored here. This FIX-REPORT follows the same standing pattern (named path).
- **N4 (conversation_memory_test / memory_guard_test gated behind the GPU backend, not built in a CPU build)**:
  coverage strengthened - both targets now BUILD in the GPU-backend (CUDA) config: conversation_memory_test in the
  step-2 verification batch (scratch/fix-step2-session-tests-build.log, rc 0) and memory_guard_test
  (scratch/fix-memory-guard-build.log, rc 0). Their RUNS stay with the manager (not plan-named; the review did not
  run them either) - listed below.

## Card runs owed and GPU tests left to the manager (none run here - no GPU of any kind)

- **G4 on a card**: save a conversation, restart, restore it whole - for the Qwen host (the CPU-side proof is
  qfn_store_test's round trip, green).
- **A 200K-token chat** through the host's save/restore path.
- **The full HIP sweep** (668 files) and any CUDA builds beyond the arch-75 one done here - the integration runs
  the sweep once (this round stopped after the configure, per the brief).
- **The GPU-gated engine tests** (built, not run, here): conversation_memory_test, memory_guard_test
  (nit N4's two), and the three conversation tests whose source lists changed (conversation_snapshot_test,
  conversation_validation_test, conversation_transfer_test - built and linked rc 0, scratch/fix-step2-conv-tests-build.log).
- **The Metal verification**: backend_metal.cmake's strata SOURCES change + read_beats.cpp under
  SAGUARO_QFN_SRC_SCHED_GPU are inspection-verified (no Mac here).
- The card runs REPORT-qfn-saves-145.md listed stand (the G4 save/restart/restore, the 200K chat, the full HIP
  sweep and CUDA builds).

## Process and rules

Worktree-relative paths only (the sanctioned toolchains outside: rocm-7.1-syntax, the ggml pin, nvcc 13.1, the
venv python for the tools - compilers and headers, never a card); scratch/ for every log and the two helper
scripts (scratch/identity_pin.cpp, scratch/hip_syntax_entries.py); no `cd` out, no `git stash`, no
`pkill -f`/`pgrep -f`; no sub-agents; test modules run one at a time (qfn_store_test, session_log_test,
conversation_file_test - the plan-named module and the two per-format tests; the full ctest one at a time);
one commit per fix with named-path `git add` (never `git add -A`): bdb712bc03 (findings 1-2), b3bc66c771 (nit N1),
b1a04c39ec (findings 3 + 5, the tests), 5912a5ead8 (the env allowlist's moved pairs); no
Co-Authored-By/Claude-Session/Assisted-by lines; nothing pushed (the manager's job). No new SAGUARO_* env read
(the three moved pairs are the allowlist's reviewed diff); D-069 clean (no card-product-name decision in the diff);
serve/qfn_engine.py untouched; no secrets; no test changed from answered to refused and no assertion weakened (the
new cases add checks only). ref/RULES.md 12-28 checked (the env-switch procedure - check_env_ban rc 1 on the one
pre-existing site only; commit hygiene - no attribution lines on any of the four commits).