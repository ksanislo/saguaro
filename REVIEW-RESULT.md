# REVIEW-RESULT: qfn-saves-145 (S1 - the engine's session files out of the host's build)

MERGE-WITH-NITS

`git diff 2cc156995325fd1aa2b26d6c51ae3f2673994a8b..HEAD` (20 files, +1574/-998: step 1 `60196f077c`, the report
`4621cc626f`, the previous review `6cacce72a8`, the fix round `bdb712bc03` + `b3bc66c771` + `b1a04c39ec` +
`5912a5ead8`, the FIX-REPORT `215ca1b4ac`) read against PLAN-qfn-saves-145.md, REPORT-qfn-saves-145.md,
FIX-REPORT.md and the previous review's five FIX-FIRST findings + four nits. Every one of those findings is fixed
and committed, and I re-ran every gate myself here CPU-only with no GPU of any kind. The branch is mergeable:
no correctness bug at any severity, every plan item done on a commit, no test turned from answered to
refused/fails and no assertion weakened. The nits below are for the record only.

## What the fix round changed, and why it is sound (verified, no finding)

- **The step-2 wire cut (`bdb712bc03`)** - the previous review's finding 1/2, taken as its option (b), the full
  severing. The region's five read-beat accessors (`adm_multi`, `br_max`, `br_fast`, `br_chunk`,
  `br_dec_windows`) and the three env reads inside their first-call statics move out of `read_run.cpp` into the
  new `engines/qfn/src/sched/read_beats.cpp`; the declarations stay in `read_run.hpp:142-155`. I compared the
  whole moved region old-vs-new byte for byte (base `read_run.cpp` lines 266-330 vs `read_beats.cpp:30-95`:
  65 lines, identical - the same first-call statics, the same env reads, the same two stderr lines), so the
  values and the read timing are unchanged; the magic statics keep their thread-safe one-time init, no lock is
  introduced or nested, and the stderr saying still fires once on the first call from the same call sites -
  stdout/stderr interleaving is untouched. The host's one call into the region (`models/qfn/qfn_read.cpp`'s
  `br_dec_windows`) now pulls `read_beats.o` out of `strata_sched` and not `read_run.o`, so the checkpoint
  machinery (`src/conv/checkpoint.hpp`'s wrappers -> `conversation_state.cpp`) stays engine-side. The strata
  program's path (generate.cpp -> sched::read -> the checkpoint machinery) is untouched.
- **The five leave saguaro-model's inputs (plan item 2)** - `qfn_host_sources.cmake:65-100`: the five
  (conversation_snapshot, conversation_state, conversation_file, session_dir, session_log) leave
  `SAGUARO_QFN_SRC_ENGINE` into the new `SAGUARO_QFN_SRC_SESSION`, which rides `strata`'s SOURCES on every
  backend (`engines/qfn/CMakeLists.txt:1643`, `backend_metal.cmake:238`) and not its LINK_LIBRARIES, so
  `saguaro_qfn_host` (which takes strata's LINK_LIBRARIES as `_qfn_program_libs`) never sees them.
  `session_identity.cpp` stays in `strata_conv`; the host never pulls its object in (only generate.cpp, which
  the host does not compile, references it). The three conversation tests compile the SESSION list directly
  (`engines/qfn/CMakeLists.txt:1494/1500/1505`); the nine direct-compile session tests never linked
  `strata_engine` and are untouched. I verified the claim on my own rebuild: `libstrata_engine.a` carries none
  of the five (`ar t`), `saguaro-model` carries `br_dec_windows` (from read_beats.o) and ZERO session-file
  symbols (`nm -C` for SavedConversation / session_log / session_dir / conversation_snapshot /
  conversation_state / session_hash64 / SessionFileIdentity: 0 hits; no `conversation_checkpoint_save/restore`,
  no `strata::sched::read`), while `saguaro-qfn` compiles all five from its SOURCES and still links (174 session
  symbols - it keeps them to S10, per plan item 2).
- **The old-code discipline holds** - the five bodies are deleted from `read_run.cpp` in the same commit that
  adds `read_beats.cpp` (no wrapper, no second copy: the header/accessors exist in exactly one place each);
  step 1's `conversation_memory.cpp` -378 was likewise deleted in the commit that moved its bodies. The old
  program (strata / qfn/saguaro-qfn) still builds and links (my CUDA build, below).
- **Step 1's moves stay sound** - the previous review compared all 16 sampler bodies and the identity-hash
  bodies verbatim; I re-confirmed the two structural points it raised: `detail::g_memory_limit_bytes`
  (`conversation_memory.hpp:72`) is one `inline` variable program-wide (the old file-scope atomic's single
  instance), and the once-warned `static std::atomic<bool> warned` inside the inline `sample_host_memory` is
  still one instance (function-local static in an inline function). The new
  `#include "platform/mac/mac_memory.hpp"` (`conversation_memory.hpp:30`) resolves through the engine's
  `runtime/mem` include root and the test's added `-I runtime/mem` (`models/qfn/CMakeLists.txt:58`);
  mac_memory.hpp is header-only and inert off-`__APPLE__`, so every TU that includes the sampler pulls it
  safely. `rotl`/`round1`/`P1..P5` at `strata::core` scope (`conversation_file.hpp:39-43`) have no ODR
  collision - the tree's other `rotl`s are `saguaro::conv`'s anonymous-namespace one
  (`runtime/conv/src/session_log.cpp:31`) and a class member (`runtime/conv/include/saguaro/conv/file_hash.hpp:45`).
- **The step_cuda seat refusal is unchanged from step 1** and was verified dead on CUDA/HIP by the previous
  review (the seam pair's only callers are conversation_state.cpp's Metal arm, compiled out on CUDA/HIP; no
  test exercises them) - behaviour with the engine's session files out of the picture is byte-identical, and
  this branch adds no runtime feature flag whose OFF path could drift.
- **`qfn_engine.cpp`'s dropped includes** (`models/qfn/qfn_engine.cpp:67,91-95,276-283`): seven session
  includes it never called are gone; both CUDA targets compile and link it with 0 errors (my build, below) -
  no dangling reference. `serve/qfn_engine.py` is untouched by the branch (diff stat: not in it).
- **The env allowlist moves with the reads** (`5912a5ead8`): the three pairs
  (SAGUARO_SLOT_ADMIT_MULTI, SAGUARO_BATCH_READS_CHUNK, SAGUARO_BATCH_READS_DECODE_WINDOWS) move from
  `read_run.cpp` to `read_beats.cpp` in `config/env_reads_allow.txt:778-780`, matching the three `getenv`
  sites now in `read_beats.cpp:39,74,90`. No new env read anywhere in the diff.

## The tests really exercise the change (`b1a04c39ec`)

`models/qfn/tests/qfn_store_test.cpp` gains eight cases, one per wire cut naming the Store call that does the
work (plan item 1's requirement) plus one per old save format (plan item 3): the give-way
(`Store::give_saved_copies()`, the copy that left reads back whole); the points
(`Store::checkpoint()/restore_checkpoint()/keep_point()`, bytes rolled back); the session digest pinned at
`0xef3ca4ca841f69c9` from the base revision's own code (`scratch/identity_pin.cpp` compiles both halves -
base's anonymous-namespace code and the header's inline code - and the test asserts they agree); the folder
holds the Store's files and nothing else; the header-only sampler read through the header in a TU that compiles
no `conversation_memory.cpp` (fixture meminfo + cgroup, the cap one for the program); the read-path
checkpoints' replacement (`Store::save_root()/find_root()/mount_root()`); and the two format cases (the
host's earlier whole-file SGCV00 read once and carried over into SGCVLOG1, chat whole after G4; the older
program's `.sessionlog`/`.session` not indexed, left alone by a save, the aged one dropped at the open, the
recent one leaving first for the cap's room, the chat whole after). The diff's only removal is a comment line
(the standalone-build hint gains `-I runtime/mem`); every check is an addition - no assertion weakened, no
test turned from answered to refused. The two per-format tests are the unchanged engine tests, run below.
The new cases' temp folders are RAII-guarded (`Guard` structs at `qfn_store_test.cpp`'s two temp-dir cases),
so they leave even on a failure path - RULES 12-28's /tmp rule.

## Gates I re-ran here (CPU-only, no GPU of any kind)

- **CUDA build of the changed targets** - nvcc 13.1 (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`),
  arch 75, MAYA_GGML_DIR the pin 3cf03257, `nice -j6`, in the configured `scratch/build-cuda` tree, with the
  changed sources' objects deleted first so they recompile fresh: `strata_sched` (read_run.cpp + read_beats.cpp),
  `strata_engine` (step_cuda.cpp), `strata` (the five session files + qfn_engine.cpp) and `saguaro_qfn_host`
  (qfn_engine.cpp) rebuilt, `qfn/saguaro-qfn` and `saguaro-model` both linked fresh: **rc 0**. The only
  warnings are the pre-existing `In::keep` `-Wmissing-field-initializers` at `conversation_file.cpp:1501/1665`
  (lines unchanged base..HEAD, shifted by the removed hasher bodies - the previous review recorded the same at
  base :1553/:1717). The nm/ar proofs above come from these binaries. (scratch/review-cuda-build.log,
  scratch/review-cuda-build2.log)
- **HIP `-fsyntax-only` of the changed files** - through the one-time configure's 758-entry database
  (tools/hip_syntax_check.py, rocm-7.1-syntax, ggml pin 3cf03257, gfx1201; the configure postdates every code
  commit; the 668-file sweep stopped after configure, per the brief - the integration runs it once): the 17
  entries of the branch's changed sources AND of every TU compiled in the HIP build that includes the changed
  headers - conversation_file.cpp, step_cuda.cpp, qfn_engine.cpp x2, read_run.cpp, read_beats.cpp,
  session_identity.cpp, expert_source.cpp x2, layer.cpp, chunk_plan.cpp, control_vectors.cpp,
  host_telemetry.cpp, generate.cpp x2, qfn_resident.cpp x2 - **all rc 0, 0 fails**; the warnings all sit in
  untouched files' headers (pinned_ring/on_device nodiscard, glm_pack_generate). **No HIP part, named per the
  brief**: `conversation_memory.cpp` (deleted - step 1), `conversation_memory.hpp` (this round's change is the
  trailing newline, whitespace; every TU that includes it is in the 17), `mac_memory.hpp` (comment-only, inert
  off-`__APPLE__`), `conversation_file.hpp` / `read_run.hpp` / `read_run.hpp` (headers - their TUs are in the
  17), `read_beats.cpp` is in the 17 (rc 0), the four CMake files, `qfn_store_test.cpp` (a test - absent from
  the database, MAYA_BUILD_TESTS=OFF), `config/env_reads_allow.txt`, the reports. The Metal seat change
  (`backend_metal.cmake`'s strata SOURCES + read_beats.cpp under `SAGUARO_QFN_SRC_SCHED_GPU`) is
  inspection-verified - no Mac here (the same shape the previous review's step-2 attempt carried; the CUDA/HIP
  gates prove the list mechanics). (scratch/hip_syntax_entries.py run; scratch/fix-hip-syntax.log is the
  coder's earlier identical run)
- **The plan-named test modules, one at a time** (TMPDIR under scratch/, CUDA_VISIBLE_DEVICES empty):
  **`qfn_store_test`** (the plan-named module) rc 0 - OK, the eight new cases' checks all pass and the older
  sections reproduce their figures (one copy 72831040 B < the chat 78172288 B < the bound 97715360 B; the
  older save 300 of the 330 the index knew); **`session_log_test`** 86 checks passed (.sessionlog format);
  **`conversation_file_test`** 293 checks passed (.session v1/v2, the frozen golden). All three rebuilt first
  against the current tree (no work to do / relinked). (scratch/review-qfn-store-test.log,
  scratch/review-session-log-test.log, scratch/review-conversation-file-test.log)
- **The changed test targets build in the GPU-backend config** (the previous review's nit N4's two plus the
  three whose source lists changed): `conversation_snapshot_test`, `conversation_validation_test`,
  `conversation_transfer_test`, `conversation_memory_test`, `memory_guard_test` - all build and link rc 0
  (their runs stay with the manager, not plan-named).
- **CPU build + ctest (plan item 4, the coder's run)**: the CPU tree is current (`ninja -n`: no work to do),
  and the coder's full-ctest log holds to its claim - 291 tests, 279 passed, the 12 "failed" are all
  "Not Run", and I verified all twelve binaries are absent from the CPU build (the pre-existing
  EXCLUDE_FROM_ALL set; the branch touches none of their CMake). (scratch/fix-cpu-build.log,
  scratch/fix-ctest-full.log)
- **`tools/check_env_ban.py`**: rc 1 on the one site `tools/gate/small_ram.py:677` (SAGUARO_IK2_SLOT_DIR) -
  pre-existing, the file is unchanged base..HEAD (diff stat empty), left as at base; the branch's own three env
  reads moved with their code and the allowlist holds. **`gen_env_switch_table.py --check` and
  `gen_settings_doc.py --check`: rc 0** - no settings/env drift, so the docs are current as committed and
  plan item 4's "settings docs regenerated" is satisfied by the check (regenerating would write the same
  bytes). (scratch/review-check-env-ban.log, scratch/review-env-switch.log, scratch/review-settings-doc.log)

## Findings

### FIX-FIRST

None. The previous review's five findings are all closed on commits (1+2: `bdb712bc03`, verified by my rebuild
and the nm/ar proofs above; 3: `b1a04c39ec`, the per-format tests run green; 4: every gate re-run above; 5: the
eight cases added and passing), and no required item is left open.

### Nits (non-blocking, no action required to merge - listed for the record)

- **N1'**: `engines/qfn/src/sched/read_beats.cpp` ends without a trailing newline (the diff's last line is
  `\ No newline at end of file`) - the same class as the previous review's N1, which the coder fixed for
  `conversation_memory.hpp` in `b3bc66c771`. Cosmetic; the file compiles clean in both GPU builds.
- **N3 (restated from the previous review)**: REPORT-/REVIEW-RESULT/FIX-REPORT files are committed into the
  branch's tree with named-path `git add`, against ref/RULES.md 12-28's "never committed into the branch's
  tree" - the disclosed standing pattern every prior branch on this line used, the previous review recorded it
  as "not a defect", and the harness workflow requires the report committed. Left to the manager's standing
  call, as before.
- **N5 (coverage note, not a defect)**: the Metal seat (`backend_metal.cmake` + read_beats.cpp under Metal's
  sched list) and the Windows seat (conversation_memory.hpp's moved `#include <windows.h>` guard) are
  inspection-verified - no Mac and no Windows host here; the CUDA/HIP and CPU gates prove the list mechanics
  and the header's portability structure.

## Plan conformance

| PLAN item (PLAN-qfn-saves-145.md) | status |
|---|---|
| 1. List what the host still reaches of the engine's session files; cut each wire, naming the Store call that does it | done (commits 60196f077c + bdb712bc03: the six wires - conversation_memory sampler, step_cuda's window-checkpoint seat, SessionHasher/Builder, qfn_engine.cpp's seven includes, the test seats, read_run.cpp's checkpoint path - each cut onto its named Store call: give_saved_copies/host_free; checkpoint/restore_checkpoint/keep_point; the digest unchanged; the Store's saves only; the header's sampler; save_root/find_root/mount_root. The enumeration is in qfn_host_sources.cmake's comment, the FIX-REPORT's table and the test's case comments) |
| 2. The five files leave saguaro-model's inputs; the strata program keeps them in ITS sources until S10 | done (commit bdb712bc03: SAGUARO_QFN_SRC_SESSION leaves SAGUARO_QFN_SRC_ENGINE and rides strata's SOURCES on every backend; verified on my rebuild - libstrata_engine.a carries none of the five, saguaro-model carries zero session-file symbols, saguaro-qfn compiles all five and links) |
| 3. Old save files (.sessionlog and earlier host files) still read once and carried over, as today; a test per format | done (commit b1a04c39ec + the runs above: the host's earlier whole-file saves (SGCV00) are read once by the Store and carried over into the appending format - the new whole-format case, chat whole after G4; the older program's .sessionlog/.session stay the older program's to read - plan item 2 keeps them in strata's sources to S10, so the reading stands as today, pinned by the two per-format tests run unchanged: session_log_test 86 checks, conversation_file_test 293 checks - and the host's side pinned by the new old-files case: not indexed, a save leaves them alone, the aged drops at the open, the recent leaves first for the cap's room, the chat whole after. The user-folder migration decision is the manager's at the S10 switch-over, per the FIX-REPORT) |
| 4. CPU build + ctest, CUDA build of saguaro-model and the old program (arch 75), HIP syntax of every changed file, tools/check_env_ban.py, settings docs regenerated; no GPU use of any kind | done (the coder's run: CPU build rc 0 / ctest 279 passed + the 12 pre-existing Not Run; CUDA arch-75 rc 0; HIP 17 entries rc 0; check_env_ban rc 1 on the one pre-existing site; both doc checks rc 0. Every gate re-run by me above, all green, no GPU of any kind used by either side) |
| A. Each step deletes the old code in the SAME commit that replaces it; no wrapper, no second copy; the old program still builds and runs until its switch-over | done (conversation_memory.cpp -378 in 60196f077c; the five accessors out of read_run.cpp in the same commit as read_beats.cpp (bdb712bc03); no wrapper, no second copy anywhere in the diff; strata / qfn/saguaro-qfn still builds and links - my CUDA build) |
| B. A step that does not fit: say the exact dependency and do the largest part that deletes code; ALSO models/qfn/tests/qfn_store_test, one new case for each wire cut | done (the step-2 dependency was said exactly - REPORT 56-90, and traced to the line by the previous review - and the largest part is now the FULL step (option (b), bdb712bc03), nothing partial left; qfn_store_test carries one new case for each of the six wire cuts naming the Store call, plus the two format cases - b1a04c39ec, run green) |
| C. One commit per step; REPORT-qfn-saves-145.md with old lines before/after and the card runs owed (G4 save/restart/restore; a 200K chat) | done (step 1 = 60196f077c, step 2 = bdb712bc03, the review fixes one commit each: b3bc66c771 / b1a04c39ec / 5912a5ead8; REPORT + FIX-REPORT carry the before/after via git show references and list the G4 / 200K card runs owed) |

No test changed from answered to refused/fails and no assertion was weakened anywhere in the diff (the only
test change adds checks; the two per-format tests are unchanged and pass), so that separate FIX-FIRST trigger
does not apply either.

## Card runs owed (the manager's - GPU, none run here)

Restated from REPORT 98-105 and the FIX-REPORT, unrun in this review (no GPU of any kind - no GPU test binary,
no engine, no nvidia-smi/rocm-smi load): **G4** - save a conversation, restart, restore it whole, on a card, for
the Qwen host; a **200K-token chat** through the host's save/restore path; the **full HIP sweep** (668 files -
the integration runs it once) and any CUDA builds beyond the arch-75 one done here; the **GPU-gated engine
tests** built but not run here (conversation_memory_test, memory_guard_test, and the three conversation tests
whose source lists changed - all build rc 0, runs not plan-named); and the **Metal verification** (nit N5). The
host's save/restore is the Store's (proven CPU-side by qfn_store_test, which I ran green), but these card runs
are the manager's to schedule and nothing here substitutes for them.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 12-28 (the
env-switch procedure - the three moved allowlist pairs match the moved reads, check_env_ban rc 1 on the one
pre-existing site only, no new SAGUARO_* read; the /tmp cleanup rule - the new cases' RAII guards; and commit
hygiene - no Co-Authored-By / Claude-Session / Assisted-by trailers on any of the eight commits, named-path
`git add`, no `git add -A`) and the brief's D-069 (clean - no card-product-name decision in the diff) checked
instead.

Process: REVIEW-RESULT.md is the only file I wrote or committed (named path); no code edited; scratch/ holds
every log of this review (review-cuda-build.log, review-cuda-build2.log, review-qfn-store-test.log,
review-session-log-test.log, review-conversation-file-test.log, review-check-env-ban.log, review-env-switch.log,
review-settings-doc.log, the three rev_*.txt comparison files); relative paths only; no cd out, no git stash, no
pkill -f / pgrep -f; no sub-agents; the plan-named test modules run one at a time; no GPU test binary, no
engine, no nvidia-smi / rocm-smi load; no Co-Authored-By / Claude-Session / Assisted-by lines; no `git add -A`;
nothing pushed (the manager's job - the branch's commits on the local branch satisfy the plan's push step).