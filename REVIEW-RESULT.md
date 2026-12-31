# REVIEW-RESULT - selfcommit-default-145 (base 63563bcf70..HEAD fc5ea45c6a; second review, after the fix pass)

VERDICT: MERGE-WITH-NITS

The previous review (REVIEW-RESULT.md at ffb9a5ffa5) was FIX-FIRST on F1 (the step-1 build break) and F2 (the plan's
required tests did not exist), with N1/N2 MEDIUM and N3/N4 LOW. This review covers the whole diff
63563bcf70e3cdc080edc234e061e069f047f680..fc5ea45c6a - the four step commits, the review commit, and the six fix
commits on top (31d5809f2e F1, c4efae08e8 N2, 4508117ebf N1, a345a1eb16 F2, 4fdec888b3 allowlist regen,
ac5af3b396 VERSION). Every prior finding is fixed and verified here; every gate the plan names was re-executed by
me, CPU-only, no GPU of any kind. The remaining notes are LOW observations and pre-existing items for the manager.
No BLOCKED.md: nothing required is blocked or unfixable here.

## The prior findings, verified fixed

### F1 (HIGH, was: verify.cpp does not compile) - FIXED (31d5809f2e), verified

The shadowing anonymous-namespace forward declaration and the private-reading free function are gone. The decision
now lives in one plain-argument header, engines/qfn/include/saguaro_qfn/core/self_commit_default.hpp:14-20
(`self_commit_default_on(lb, le, n_layers)`), read by the new private member `Verifier::self_commit_on`
(engines/qfn/include/saguaro_qfn/core/verify.hpp:752-756, passing the stage's own `lb_`, `le_`, and
`g_ != nullptr ? g_->n_layers : 0`), and the anonymous-namespace helpers `batch_self_commits`/`lone_rows`
(verify.cpp:311-318) take the decided bool. All six call sites are Verifier members passing `self_commit_on()`
(verify.cpp:1531-1533, 4718, 4795, 4824, 5566, 5578) - post-init, no free function reaches private state.
Semantics re-checked against the plan: the hand branch (`e[0] != 0 && e[0] != '0'`) is byte-equal to the old
`env_on` (verify.cpp:278-281); unset = on one card (`lb == 0 && (le < 0 || le == n_layers)`), off on a layer split,
off before init (`n_layers <= 0`); D-069 clean - decided by the layout, never a card's name (grep of added code
lines for card product names: 0 hits).
Verified: CUDA build of the plan's targets - `ninja -C scratch/rv/build-cuda saguaro-model saguaro-qfn -j6`
(nvcc 13.1, arch 75, SAGUARO_QFN/QFN_HOST ON, the once-configured build against the pinned ggml) reports
"no work to do" at HEAD, i.e. the tree is fully built and current: 247/247 tasks, 0 errors in the build log
(scratch/fix/cuda-build.log), both binaries linked, and `verify.cpp.o` is newer than `verify.cpp`
(scratch/rv2/cuda-build.log). HIP -fsyntax-only on ONLY the branch's changed files, through the tool's own
`entry_command` on the once-configured database (scratch/rv/hip/configure; the 668-file sweep left to integration
per the brief) - re-run here, not just the fix pass's: verify.cpp 1/1 OK, qfn_draft.cpp 1/1 OK, qfn_engine.cpp
2/2 OK, rc 0 (scratch/rv2/hip-changed.log). The previous 2206-line failure is gone.

### F2 (HIGH, was: the plan's required tests did not exist) - FIXED (a345a1eb16), verified

models/qfn/tests/qfn_spec_test.cpp gains `test_selfcommit_defaults()` (:234-286) - the plan item 4's matrix, unset
/ 0 / 1 on one card and on a layer split, for BOTH settings, through the SAME functions the engine reads:
`self_commit_default_on` for one-card layouts (0,-1,48) and (0,48,48), a two-way 24/24 split's BOTH stages, and the
pre-init case (n_layers 0); `piped_mtp_max_default` with each read site's own non-positive fallback. The process
env is saved and restored around the test; no files written. No CMake change needed (the target already carries
both include roots and the ctest registration).
Verified: built standalone with the file's house g++ pattern, rc 0, `qfn_spec_test: OK` (scratch/rv2/); inside my
full ctest run below, Test #272 qfn_spec_test Passed. The assertions exercise the change (the helpers ARE the
decision); the only unwired piece is the three-line member wrapper in verify.hpp:754-756 (see LOW-1).

### N1 (MEDIUM, was: the start line claimed defaults under a hand value) - FIXED (4508117ebf), verified

qfn_engine.cpp:4604-4621 now builds the note from the two envs' ACTUAL values, four cases: both unset keeps
"(defaults: selfcommit on, MTP_MAX 4)"; each hand value is named as set by hand; the on/off reading of a hand
`SAGUARO_BATCH_SELF_COMMIT` (`sc[0] == '0' ? "off" : "on"`) matches `self_commit_default_on`'s rule exactly; the
MTP_MAX value in force is already printed by the line's own "at most %d decode (SAGUARO_PIPED_MTP_MAX)" and agrees
by construction (the helper returns the hand value when set). The note prints only when `stages.size() <= 1` -
where the defaults exist. Plan item 3's "which defaults are in force" is now true under an override.

### N2 (MEDIUM, was: hand non-positive PIPED_MTP_MAX behaviour changed) - FIXED (c4efae08e8), verified

models/qfn/piped_mtp_default.hpp:11-18 keeps ONE function (the plan's requirement) and takes the site's own
non-positive fallback as a second argument: a positive hand value wins; a non-positive one falls back per site AS
IT IS TODAY - the drafter passes 1 (qfn_draft.cpp:185, its old `std::max(1, atoi)` clamp), the engine passes 0
(qfn_engine.cpp:4150, its old plain `atoi` pass-through). The SETTINGS.md row was reworded to say exactly this
instead of the old "0 ... set by hand win"; code and doc agree. Both headers now end with a newline.

### N3 / N4 (LOW) - left as the previous review directed, for the manager (see LOW-2, manager item 4)

## Gates re-executed here (all CPU-only: no GPU test binary, no engine, no nvidia-smi/rocm-smi load; ctest run with
CUDA_VISIBLE_DEVICES= and HIP_VISIBLE_DEVICES= emptied)

| Gate | Result (this review) | Log |
|---|---|---|
| CUDA build, the plan's targets (saguaro-model + saguaro-qfn, nvcc 13.1, arch 75, SAGUARO_QFN/QFN_HOST ON, -j6) | up to date at HEAD ("no work to do"); the build log behind it: 247/247 tasks, 0 errors, both binaries linked; verify.cpp.o newer than its source | scratch/rv2/cuda-build.log, scratch/fix/cuda-build.log |
| HIP -fsyntax-only, ONLY the branch's changed files, the tool's own entry_command on the once-configured database (reused; the 668-file sweep stopped per the brief - integration runs it once) | verify.cpp 1/1 OK, qfn_draft.cpp 1/1 OK, qfn_engine.cpp 2/2 OK, rc 0. piped_mtp_default.hpp / self_commit_default.hpp / verify.hpp are headers - no direct DB entries; all are reached through the three checked TUs' includes, clean. qfn_spec_test.cpp has no HIP entry (CPU-only test; builds clean under g++, above). CHANGELOG.md, VERSION, docs/SETTINGS.md, config/env_reads_allow.txt, serve/env_switches.py are not C-family - no HIP part, said per the brief | scratch/rv2/hip-changed.log |
| qfn_spec_test standalone (the file's house g++ pattern) | build rc 0, run rc 0, "qfn_spec_test: OK" - includes the new test_selfcommit_defaults | scratch/rv2/qfn_spec_test*.log |
| ctest (the plan's gate), full run on the CPU build scratch/fix/build-cpu (rebuilt first: up to date at HEAD) | 291 registered, 290 passed, qfn_spec_test #272 Passed; the 1 "Not Run" is granule_arena_lock_test - an EXCLUDE_FROM_ALL binary (CMakeLists.txt:1272, untouched by the branch) CI's recipe does not build; the same class as the base and both prior runs | scratch/rv2/ctest.log |
| server tests (the plan's gate) | the fix pass's full run: 3235 ran, 106 skipped, 2 failures - (a) the VERSION-vs-CHANGELOG pin: the branch's, FIXED by ac5af3b396 (VERSION -> 1.4.5-beta.1), re-verified here: serve.test_update 31 tests OK; (b) serve.test_heap_trim's singleton-ordering failure: proven PRE-EXISTING and unrelated - serve/server.py and all test modules are byte-identical to base (the branch's entire serve/ diff is the generated serve/env_switches.py's +1 name, which no test sets), test_heap_trim passes ALONE at HEAD (5 tests OK), and I reproduced the ordering failure at HEAD with two base-identical modules (`unittest serve.test_damaged_chats_ui serve.test_heap_trim` -> 1 failure). Fixing it means editing unrelated test infrastructure - a scope decision for the manager, not this plan's | scratch/fix/server-tests.log; my runs above |
| tools/check_env_ban.py | rc 0: 3211 reads, all in the allowlist (2357 pairs). The branch's regenerated config/env_reads_allow.txt pairs the moved/new reads correctly (the decision read moved verify.cpp -> self_commit_default.hpp; qfn_engine.cpp reads both settings again for N1; the test's save/restore pairs; the helper's read) | scratch/rv2/check_env_ban.log |
| tools/names_check.py --check | rc 1 with the SAME 63 problems as at base and in both prior reviews - my log's problem lines are byte-identical to the fix pass's; none is caused by the branch (the one hit naming a branch-touched file, qfn_draft.cpp:144 SAGUARO_QFN_STEP_TRACE, is a pre-existing read on a line the branch never touches, and it is in the prior review's log too) | scratch/rv2/names_check.log |
| tools/gen_env_switch_table.py --check | rc 0 (serve/env_switches.py current; serve.test_legacy_env_warn 18 tests OK - the generated set agrees with the scanner) | scratch/rv2/gen_env_switches.log |
| tools/gen_settings_doc.py --check | rc 0 (docs/SETTINGS.md current after the N2 row edit) | scratch/rv2/gen_settings.log |

## Plan conformance

| PLAN item | Status |
|---|---|
| 1. SAGUARO_BATCH_SELF_COMMIT: unset = on one card / off layer split, decided where the layout is known, hand 0/1 win, D-069 by card count, BATCH_GDN_GROUPS stays off | done - b5c2f8b5ea + fix 31d5809f2e; the decision is one header function read by the layout-knowing member (self_commit_default.hpp, verify.hpp:752-756); hand branch byte-equal to the old env_on; CUDA + HIP verified above; BATCH_GDN_GROUPS untouched |
| 2. SAGUARO_PIPED_MTP_MAX: ONE helper read by both sites; 4 on one card, today's value otherwise; families/qfn.py SPLIT_ENV stays 4; saguaro-qfn's serve loop untouched | done - 4a936c8978 + fix c4efae08e8; piped_mtp_default.hpp is the one helper; qfn_draft.cpp:185 passes `last <= 1` (= stages.size(), qfn_draft.cpp:176) and qfn_engine.cpp:4150 `stages.size() <= 1` - consistent one-card tests; non-positive hand values keep each site's today behaviour; families/ is not in the diff; the serve loop is not in the diff |
| 3. The start line names the defaults in force; docs/SETTINGS.md rows for both settings; one CHANGELOG line under 1.4.5 | done - 1fd931f862 + fixes 4508117ebf (N1: the note reflects hand values) and ac5af3b396 (VERSION follows the CHANGELOG's new 1.4.5 (draft) section - the server-test pin); both SETTINGS.md rows present and tool-checked; the CHANGELOG entry carries the plan's measured figures |
| 4. Tests: unset / 0 / 1 on one card and on a split for both settings; ctest, server tests, CUDA build saguaro-model + saguaro-qfn (arch 75), HIP syntax, check_env_ban.py, names_check.py --check | done - a345a1eb16 (the matrix in qfn_spec_test, both settings, verified above); every named gate re-executed here: ctest 290/291 (the 1 Not Run pre-existing), server tests (the branch's one failure fixed and re-verified; the other proven pre-existing), CUDA build 0 errors, HIP changed files rc 0, check_env_ban rc 0, names_check the same 63 pre-existing problems as base |

Nothing required by the PLAN (or by the FIX-REPORT it is read against) is absent or deferred by the coder. The
fix pass's own six commits each address one prior finding or one gate failure, committed per step, named paths
only.

## Findings (severity order) - all LOW, none blocks the merge

- LOW-1 (observation, no action owed): the new test exercises the two decision functions directly - the same code
  the engine runs - but not the three-line wiring in `Verifier::self_commit_on` (verify.hpp:754-756, passing
  `lb_`/`le_`/`g_->n_layers`); a wiring regression there would not fail qfn_spec_test. The wiring is trivial and
  every call site is a member; noted for completeness only.
- LOW-2 (the prior N3, restated for the manager): "one card" is read as layer coverage - a stage holding layer 0
  and the whole range - so `split_same` (two stages, one card) reads as a split and selfcommit stays off there.
  This matches the plan's "off on a layer split" wording literally and is D-069-clean (the layout is read, never a
  card's name), but the plan's measurements covered one card and a four-T4 split, not split_same. The fix pass
  left it as a scope decision (a card-COUNT test would need a figure the layout figures do not carry) - the
  manager's glance is owed (item 4 below), not a coder fix.
- LOW-3 (pre-existing, unrelated): the base's config/env_reads_allow.txt lacked the pair for
  tools/gate/small_ram.py's SAGUARO_IK2_SLOT_DIR read (the read exists at base, small_ram.py:677; the tool is
  unchanged by the branch), so the base's own allowlist was stale; the branch's `--write` regeneration added it -
  the tool's own output, HEAD is rc 0. Harmless repair, noted so the diff's one off-plan line is accounted for.
- LOW-4 (pre-existing, the manager's): serve.test_heap_trim's full-suite ordering failure (S1's second failure in
  FIX-REPORT.md) - proven above not the branch's; test-infrastructure debt (singleton save/restore), a scope
  decision for the manager.
- LOW-5 (pre-existing): names_check's 63 problems and granule_arena_lock_test's "Not Run" (EXCLUDE_FROM_ALL) -
  identical at base; neither names a branch-changed file nor a branch-changed target.

Passed, no finding: feature-OFF invariant (hand "0" -> false on every layout, byte-equal to the old env_on path;
unset + split -> false as the old static's false; `lone_rows(false, ...)` = `S >= 1`, the old OFF shape - the OFF
paths are the base's by construction); no lock/thread change (the decision is a per-call read-only getenv in a
const member; the plan explicitly wants the layout-time read, not a static one); stdout interleaving unchanged
(the two fprintf sites are the same init-time single-threaded lines, the init_slots line now prints the real
decision via `self_commit_on()`, verify.cpp:4718); generated files only via their generators (env_reads_allow.txt
by check_env_ban --write, the other two --check rc 0; serve/qfn_engine.py untouched - not in the diff, its
generator is gone since 12-05 and the file is edited directly when needed); no paths outside the repo, no secrets,
no card product name in any added code line (D-069 clean; the CHANGELOG/SETTINGS mentions of 9070 XT / P40 are the
plan's own measured-figures text, documentation not a decision); the test weakens nothing (it adds assertions; no
existing assertion changed - the diff to qfn_spec_test.cpp is purely additive plus the new call in main).

## GPU tests left to the manager (none run here, per the brief)

1. The plan's measurement re-confirmed with the DEFAULTS in force (not hand-set env): one card 4/1 against the old
   default (+3 to +17 % from 4 chats up, level at 1-2) and the layer split MAX=4 stays / MAX=8 loses.
2. The full 668-file HIP sweep at integration (the once-configured database is at scratch/rv/hip/configure; this
   review and the fix pass ran the changed files' entries only, per the brief).
3. The GPU parity tests and engine gates on the maintainers' cards (CONTRIBUTING.md: every target built and the GPU
   tests run on their own cards) - the engine-linked GPU tests the CPU ctest registrations exclude (e.g.
   ple_parity, fixtures external/absent here).
4. The LOW-2 split_same glance (the D-069 "number of cards" wording), if the manager wants it honoured literally.
5. The LOW-4 heap-trim test isolation - unrelated test-infrastructure debt.
6. Pushing the branch (the manager's job; the harness denies git push by design - the commits on the local branch
   satisfy the plan).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified - no plans/ dir); ref/RULES.md (the
env-read ban, generated files via their generators) and the brief's D-069 checked instead; tools/review_lint.py run
on this file.

## Process

REVIEW-RESULT.md the only file written and committed (named path; the standing pattern - the manager's merge drops
it); no code edited. Every log under scratch/rv2/ (the fix pass's scratch/fix/ and the first review's scratch/rv/
read as evidence, not re-run blindly: the CUDA and CPU builds were confirmed current at HEAD by ninja, the HIP
check, qfn_spec_test, ctest, check_env_ban, names_check and both generator checks were re-executed here).
Relative paths only; no cd out (ctest ran via --test-dir), no git stash, no pkill -f / pgrep -f; no sub-agents;
test modules run one at a time, in the plan's order (qfn_spec_test standalone, ctest, then the server modules); no
GPU test binary, no engine, no nvidia-smi/rocm-smi load - GPU code was only BUILT (the CUDA targets, the HIP
-fsyntax-only entries); no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; nothing pushed
(the manager's job).