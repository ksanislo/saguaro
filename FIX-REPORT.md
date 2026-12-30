# FIX-REPORT - selfcommit-default-145 (the fix pass over REVIEW-RESULT.md's FIX-FIRST verdict)

Role: fix. Read REVIEW-RESULT.md against PLAN-selfcommit-default-145.md, fixed every FIX-FIRST finding and the
cheap nits, committed each fix, then re-ran every gate the plan names - all CPU-only, no GPU of any kind.
Commits on top of the review (ffb9a5ffa5): 31d5809f2e (F1), c4efae08e8 (N2), 4508117ebf (N1), a345a1eb16 (F2),
4fdec888b3 (allowlist regeneration), ac5af3b396 (VERSION / server-test gate), plus this report.

## Findings -> what changed or why not

### F1 HIGH - the build break (FIXED - 31d5809f2e)

verify.cpp's `class Verifier;` forward declaration sat inside `namespace strata::core`'s anonymous namespace, so it
declared an incomplete `strata::core::{anonymous}::Verifier` that shadowed the real `strata::core::Verifier` for the
rest of the TU (the review's CUDA build: 2206 error lines, the only failed edge of 452; the HIP entry failed
identically). And even without the shadowing, `batch_self_commit_on` read Verifier's private `g_`/`lb_`/`le_` with no
friend declaration - it could not compile as written either.

Changed, the review's own suggested shape ("a member function or plain-argument decision helper; the :296 forward
declaration goes away either way"):

- New header `engines/qfn/include/saguaro_qfn/core/self_commit_default.hpp`: the decision as one plain-argument
  function `strata::core::self_commit_default_on(lb, le, n_layers)` - a hand value wins (`e[0] != 0 && e[0] != '0'`,
  byte-equal to the old `env_on`), unset = on on one card (`lb == 0 && (le < 0 || le == n_layers)`), off on a layer
  split, off before init (`n_layers <= 0`, as the old static read's false). Putting it in a header (rather than
  inside verify.cpp) is what lets F2's test exercise the SAME function the engine reads - one decision, two readers,
  no duplicated logic.
- `verify.hpp`: the new private `Verifier::self_commit_on() const` passes the stage's own `lb_`, `le_` and
  `g_->n_layers` (0 when `g_` is null - the pre-init case) to the header.
- `verify.cpp`: the forward declaration, the private-reading free function and the `const Verifier*` parameters are
  gone; the anonymous namespace's `batch_self_commits`/`lone_rows` take the decided bool; all six call sites (every
  one a Verifier member - record_window, the init_slots log, capture_commit_batch x2, batch_launch_rows x2) pass
  `self_commit_on()`. Semantics unchanged; the review's measured invariances (env=0 byte-equal, unset+split false,
  post-init call sites) all hold by construction.

Verified: HIP -fsyntax-only through the tool's own `entry_command` on the once-configured database (reused -
`scratch/rv/hip/configure`, same flags, no CMake file of the branch changed): verify.cpp 1/1 OK (the review's FAIL),
qfn_draft.cpp 1/1 and qfn_engine.cpp 2/2 still OK (scratch/fix/hip-changed.log). CUDA build of the plan's targets -
`ninja -C scratch/rv/build-cuda saguaro-model saguaro-qfn -j6` (nvcc 13.1, arch 75, SAGUARO_QFN/QFN_HOST ON, the
review's fresh configure against the pinned ggml): 247/247 tasks, 0 errors, both binaries linked
(scratch/fix/cuda-build.log; scratch/rv/build-cuda/saguaro-model, qfn/saguaro-qfn). The review's 2206-line failure
is gone. The build's 43 warnings are pre-existing (the three verify.cpp ones are unused variables at :1484/:1491/
:4356 - `side_proj`, `sidem`, `raise_flag`'s `f` - code the branch never touches).

### F2 HIGH - the plan's required tests did not exist (FIXED - a345a1eb16)

`models/qfn/tests/qfn_spec_test.cpp` - the plan's first-named home - gains `test_selfcommit_defaults()`: the plan's
matrix, unset / 0 / 1 on one card and on a layer split, for BOTH settings:

- SAGUARO_BATCH_SELF_COMMIT through `self_commit_default_on` (the engine's own function via `Verifier::
  self_commit_on`): one-card layouts (0,-1,48) and (0,48,48), a two-way 24/24 layer split's BOTH stages, and the
  pre-init case (n_layers 0). unset -> on one card / off split / off pre-init; "0" -> off everywhere; "1" -> on
  everywhere.
- SAGUARO_PIPED_MTP_MAX through `piped_mtp_max_default` (both read sites' function, with each site's non-positive
  fallback): unset -> 4 one card / 2 split; "1" -> 1 everywhere; "0" -> the per-site fallback (N2's behaviour);
  "" -> no value (the default stands). The process env is saved and restored around the test (the test writes no
  files).

No CMake change needed: qfn_spec_test's target already carries both include roots (`models`, `engines/qfn/include`)
and the ctest registration. Verified: built standalone with the file's house g++ pattern and run rc 0
(scratch/fix/qfn_spec_test); inside the full ctest run below, Test #272 qfn_spec_test Passed (scratch/fix/ctest.log).

### N1 MEDIUM - the start line claimed the defaults under a hand value (FIXED - 4508117ebf)

qfn_engine.cpp's `--batch-mtp` line now builds its note from the two envs' ACTUAL values: both unset keeps the old
"(defaults: selfcommit on, MTP_MAX 4)"; each hand value is named as set by hand (the MTP_MAX value in force is
already printed by the line's own "at most %d decode (SAGUARO_PIPED_MTP_MAX)", so the two agree by construction).
The four cases: both default / selfcommit default + MTP_MAX hand / MTP_MAX default + selfcommit hand / both hand.
Plan item 3's "which defaults are in force" is now true under an override. No behaviour beyond the printed note
changes; the selfcommit half still mirrors verify.cpp's init_slots line, which reflects the real decision.

### N2 MEDIUM - the helper changed hand-set non-positive behaviour (FIXED - c4efae08e8, the review's option 1)

`piped_mtp_max_default` keeps ONE function (the plan's requirement) and gains the site's own non-positive fallback
as a second argument: a positive hand value wins everywhere; a non-positive one falls back per site AS IT IS TODAY -
the drafter passes 1 (its `std::max(1, atoi)` clamp), the engine passes 0 (its plain `atoi` pass-through). Both call
sites updated (qfn_draft.cpp `(..., 1)`, qfn_engine.cpp `(..., 0)`); the header's trailing newline added; the new
docs/SETTINGS.md row now says what happens for a non-positive hand value instead of claiming "0 ... win" (the review
offered either keeping today's clamps or rewording the row - this does both, so code and doc agree and the plan's
"what it is today otherwise" is kept for the degenerate values too). `tools/gen_settings_doc.py --check` rc 0 after
the edit (scratch/fix/gen_settings.log).

### N3 LOW - "one card" read as layer coverage, not card count (NOT changed - the manager's glance, per the review)

The review itself calls this "not a defect against the plan's letter" and asks for "a glance from the manager since
the measurements (one card vs four T4s) did not cover split_same". The decision matches the plan's "off on a layer
split" wording literally, both new call sites are consistent, and D-069 is clean (the layout is read, never a card's
name). Changing it (a card-COUNT decision would need a card count the layout figures do not carry) is a scope
decision, not a fix - left to the manager (also the review's "Card runs owed" item 4).

### N4 LOW - the batch notes stay silent for now-default selfcommit windows (NOT changed - pre-existing, out of scope)

generate.cpp:7917-7922/:7937-7942 gate the sm61_batch_gdn / sm61_batch_attn notes on the env being explicitly set -
pre-existing code, observability only (the review's own words); the decision and the kSelfCommit counts are
unaffected. generate.cpp is not in the branch's diff; changing note gating is outside this plan's scope.

### S1 (new - found by running the plan's gates) - the server-test gate's VERSION failure (FIXED - ac5af3b396)

The plan's server tests ran here for the first time (CI's recipe, `unittest discover -s serve -p "test_*.py" -t .`,
on the house .venv python): 3235 tests, 106 skipped, 2 failures (scratch/fix/server-tests.log).

- `serve.test_update.Pieces.test_version_file_is_the_changelog_s_release` - THE BRANCH'S: the test pins VERSION's
  release against the CHANGELOG's newest "### Saguaro X.Y.Z" heading; the branch's step 3 added the 1.4.5 (draft)
  section and left VERSION at 1.4.4-beta.1. It passes at the base 63563bcf70 (verified in a scratch/ worktree, since
  removed). Fixed: VERSION -> 1.4.5-beta.1 - the suffix keeps saying the release is not out yet, the 1.4.4-beta.1
  pattern. Re-ran after the bump: the test OK; the two modules that read VERSION (tools.test_bench 99 tests,
  tools.test_maya_hip 68 tests) both OK.
- `serve.test_heap_trim.HeapTrimmerTest.test_switch_on_starts_one_thread_and_logs_one_line` - NOT fixed, proven
  PRE-EXISTING and unrelated: `start_heap_trim()`'s process-global singleton (`_heap_trimmer`, serve/server.py:
  11801-11808) is set by ANY earlier module that starts the server in-process, so the test's `assertIsNotNone` sees
  None in a full run. Reproduced on base content alone: `unittest serve.test_damaged_chats_ui serve.test_heap_trim`
  and `serve.test_glimmer_encoding serve.test_heap_trim` each fail (either module in either order sets the
  singleton); test_heap_trim alone passes at HEAD AND at the base. The branch's entire diff under serve/ is the
  generated serve/env_switches.py (a frozenset of names); serve/server.py and all three test modules are
  byte-identical to base, so a full-suite run fails the same way at base. Fixing it means editing unrelated test
  infrastructure (singleton save/restore in test_heap_trim or its callers) - a scope decision for the manager, not a
  fix this plan owes.

## Gates (all CPU-only: no GPU test binary, no engine, no nvidia-smi/rocm-smi load; ctest ran with CUDA_VISIBLE_DEVICES= and HIP_VISIBLE_DEVICES= emptied, CI's recipe)

| Gate | Result | Log |
|---|---|---|
| CUDA build, the plan's targets (saguaro-model + saguaro-qfn, nvcc 13.1, arch 75, SAGUARO_QFN/QFN_HOST ON, -j6, the review's configured scratch/rv/build-cuda) | 247/247 tasks, 0 errors, both linked; the review's verify.cpp.o failure gone | scratch/fix/cuda-build.log |
| HIP -fsyntax-only, ONLY the branch's changed files, through the tool's own entry_command on the once-configured database (reused: scratch/rv/hip/configure - the tool's own prepare+run_configure the review ran once; the 668-file sweep left to integration per the brief) | verify.cpp 1/1 OK, qfn_draft.cpp 1/1 OK, qfn_engine.cpp 2/2 OK. piped_mtp_default.hpp and self_commit_default.hpp are headers - no direct entries; both are reached through qfn_draft.cpp's / qfn_engine.cpp's / verify.cpp's includes, all clean. CHANGELOG.md, docs/SETTINGS.md, VERSION, config/env_reads_allow.txt, serve/env_switches.py are not C-family - no HIP part needed, said per the brief | scratch/fix/hip-changed.log |
| tools/check_env_ban.py | --write regenerated config/env_reads_allow.txt (the SAGUARO_BATCH_SELF_COMMIT read moved verify.cpp -> self_commit_default.hpp; qfn_engine.cpp reads both settings again - N1; the test's env save/restore pairs too), committed (4fdec888b3); --check rc 0: 3211 reads, all in the allowlist (2357 pairs) | scratch/fix/check_env_ban.log |
| tools/gen_env_switch_table.py --check | rc 0 (serve/env_switches.py unchanged by the fix - the name set is the same) | scratch/fix/gen_env_switches.log |
| tools/gen_settings_doc.py --check | rc 0 (after the N2 row edit) | scratch/fix/gen_settings.log |
| tools/names_check.py --check | rc 1 with the SAME 63 problems as at base and in the review - the problem LINES are identical (only the site count moved 3884 -> 3888: the fix's five new reads minus the one removed); none names a file the fix changed | scratch/fix/names_check.log |
| qfn_spec_test standalone (the file's house g++ pattern) | rc 0 | scratch/fix/qfn_spec_test |
| ctest (the plan's gate): CPU build scratch/fix/build-cpu, CI's cpu-ctest recipe - Ninja, Release, MAYA_BUILD_TESTS=ON, no CUDA/HIP, MAYA_GGML_DIR the pinned llama.cpp-3cf03257, plus CI's 11 named EXCLUDE_FROM_ALL targets; run with the GPU hidden | 291 registered, 290 passed, 0 logic failures; the 1 "Not Run" is granule_arena_lock_test - an EXCLUDE_FROM_ALL binary CI's own recipe does not build (the base report's same class of "Not Run"; pre-existing repo config, top-level CMakeLists untouched). qfn_spec_test #272 Passed | scratch/fix/ctest.log |
| server tests (the plan's gate): CI's recipe on the house .venv python | 3235 ran, 106 skipped, 2 failures: the VERSION one fixed (S1 above, ac5af3b396, re-run OK); the heap-trim one proven pre-existing (S1 above, not fixed - manager's) | scratch/fix/server-tests.log |

## Corrections to REPORT-selfcommit-default-145.md (the review's F2 evidence, restated as fixed)

The old report's three "Could not run" claims are each superseded: the CUDA build did not merely "take long" - it
FAILED at F1 (the review proved it; here it now builds clean); "hipcc not available" was wrong - the brief's HIP
syntax toolchain is here and was used (twice: after F1, and again on the final tree); and the tests "never written"
now exist, pass standalone and inside ctest. The old report is left as committed history; this report is the record.

## Card runs owed (the manager's - none run here, per the brief)

1. The plan's measurement re-confirmed with the DEFAULTS in force (not hand-set env): one card 4/1 against the old
   default (the +3 to +17 % from 4 chats up, level at 1-2) and the layer split MAX=4 stays / MAX=8 loses. The
   plan's ref/*-run*.out figures were taken on 1.4.4 with the settings set by hand; the quality check (KL, 48
   questions) is recorded PASSED in the plan and needs no re-run.
2. The full 668-file HIP sweep at integration (this pass ran the changed files' entries only, per the brief; the
   once-configured database is at scratch/rv/hip/configure).
3. The GPU parity tests and engine gates on the maintainers' cards (CONTRIBUTING.md: "Before merging we also build
   every target and run the GPU tests on our own cards") - the engine-linked GPU tests the CPU ctest registrations
   exclude (e.g. ple_parity, whose fixtures are external/absent here).
4. The N3 split_same glance if the manager wants the D-069 "number of cards" wording honoured literally (the review's
   item 4).
5. (Optional, unrelated) the heap-trim test isolation of S1's second failure - test-infrastructure debt, not this
   plan's.

## Process

- One commit per fix (six above + this report); `git add` named paths only, never `git add -A`; no Co-Authored-By /
  Claude-Session / Assisted-by lines; nothing pushed (the manager's job).
- No GPU used anywhere: no CUDA/HIP test binary, no engine run, no nvidia-smi/rocm-smi load; GPU code was only
  BUILT (the CUDA targets, the HIP -fsyntax-only entries).
- Paths: relative only, plus the brief's own exceptions - /opt/llm/saguaro/.venv/bin/python for the server-test run,
  and the pinned toolchain /data/llm/toolchains/llama.cpp-3cf03257 as MAYA_GGML_DIR (the same pin the review's CUDA
  configure and the HIP tool use; third_party/llama.cpp is absent from this worktree, the CI job checks the same pin
  out). No path outside the worktree was read, listed or written otherwise; no cd out; no git stash; no pkill -f /
  pgrep -f; no sub-agents.
- Test modules run one at a time, in the plan's order: the new-default tests (standalone, then inside ctest), ctest,
  server tests. Every log and helper under scratch/fix/ (hip_check_changed.py - the changed-files HIP runner reusing
  the review's database; the base worktree for the two server-test provenance checks was created under scratch/fix/
  and removed after; qfn_engine.final.cpp / n2-engine.patch were the N1/N2 commit-split aids - the patch unused).
- serve/qfn_engine.py untouched (not in the diff, per the brief). The branch's generated files stayed generator-only
  (env_reads_allow.txt via check_env_ban --write - the tool's own output, committed; the other two --check clean).