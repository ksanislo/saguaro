# REVIEW-RESULT-qfn-probes-145 - re-review of a13b49abf2..HEAD (step + report + the three fixes + FIX-REPORT) against PLAN-qfn-probes-145.md

VERDICT: FIX-FIRST

Scope reviewed: `git diff a13b49abf21a212ceab3eb2979c13bb91e326247..HEAD` - the step (87e0f4d40e), the report
(50274142d3), the previous review (ffdb7bb90a, FIX-FIRST on F1), the fixes (F1 12cb0628ea, F3 d45848b75a, F4
7ebdf48eac) and the FIX-REPORT - against PLAN-qfn-probes-145.md, REPORT-qfn-probes-145.md, FIX-REPORT.md,
ref/MAP-qfn.md (S5, D5, D8), ref/RULES.md, ref/PORTS.md. Every gate below was run by me in this worktree,
CPU-only, no GPU of any kind; the card runs stay the manager's (last section). Logs under scratch/rv-*.

The previous review's F1 (the blocker) is fixed and verified; F3/F4 are fixed and verified; F2 stands as the
previous review ruled it - a disclosed scope deviation, the manager's merge call, not coder-fixable. This re-review
adds one new blocker the previous review and the coder's gate runs both missed: the branch leaves CI's tools test
job red (F5 - the same class as F1, a moved file whose tool-side reference was not followed), plus one comment
nit (F6). FIX-FIRST on F5.

## Findings

### F5 - HIGH (blocker, coder-fixable): the branch leaves CI's tools test job red - tools/gen_region_map.py's MOVED table was not re-anchored for the five moved files

The step moved five implementation files out of engines/qfn; tools/gen_region_map.py's MOVED table (the tool's
region -> where-the-anchor-now-lives map, tools/gen_region_map.py:257) still points five of its entries at the old
paths: :290 R21 -> engines/qfn/src/obs/batch_stall.cpp, :294 R41 -> engines/qfn/src/conv/session_identity.cpp,
:305 R09 and :306 R13 -> engines/qfn/src/config/options.cpp, :307 R05 -> engines/qfn/src/config/env.cpp. The tool's
MOVED fallback (:327-332, `if home.exists()`) skips the missing files, so the five anchors R05/R09/R13/R21/R41
report MISSING and `python tools/gen_region_map.py --check` exits rc 1 (scratch/rv-gen-region-map-check.log).

The tool's own test module asserts the opposite and fails: TestMainCLI's test_check_mode_ok_on_real_file
(tools/test_gen_region_map.py:183, "every manifest anchor should resolve") and test_check_json_ok_on_real_file (:204,
"on the real file every anchor resolves, rc 0") run the tool's --check over the real generate.cpp - 2 of 26 tests
fail at HEAD (scratch/rv-test-gen-region_map.log: the two TestMainCLI real-file tests; the other 24 pass). CI runs
this module: .github/workflows/tests.yml:134-137, the "Installer and tools tests" job,
`unittest discover -s tools -p "test_*.py"` - so the branch's CI tools job goes red. I ran the full discovery (the
CI's own command, scratch/rv-tools-discover.log): 5529 tests, 4 failures - these 2 (branch-introduced) plus the two
pre-existing ones below (Observations).

This is a regression the branch introduced, verified three ways: (a) the tool and its test module are unchanged by
the branch (git diff empty for both); (b) at the base all five MOVED targets existed and defined their anchors
(git show a13b49abf2: env.cpp carries elastic_slots_mode, options.cpp apply_repeatable + parse_i64_list,
batch_stall.cpp stall_report, session_identity.cpp session_identity), so the fallback resolved and the module was
green; (c) the failure is deterministic - the files are gone, the table is stale, on any machine.

FIX-REPORT.md:137-142 disclosed the stale table but ruled it ungated: "no gate checks those paths' existence (its
own test module pins generate.cpp's anchors, not the table's files)". That claim is falsified by the run above -
the module's TestMainCLI is exactly the gate (it exercises the MOVED fallback over the real files), and the coder
did not run the module (nor did the previous review; both ran single tool tests, never `discover -s tools`). The
coder's cited process supports fixing it now, not later: docs/dev/P4-SPLIT-MAP.md:8 - the map "is re-anchored by
tools/gen_region_map.py (deliverable 2) as the file moves". And the step already took this exact obligation for the
same move in the other ledger: config/names.csv's 20 rows were re-pointed to the new paths (verified below).

Fix direction (verified to work): re-point the five MOVED entries to the new seats - R05 -> models/qfn/qfn_env.cpp
(elastic_slots_mode defined at :29), R09/R13 -> models/qfn/qfn_options.cpp (apply_repeatable :28, parse_i64_list
:69), R21 -> models/qfn/qfn_batch_stall.cpp (stall_report :32), R41 -> models/qfn/qfn_session_identity.cpp
(session_identity :40) - the same re-point names.csv got; then run `python -m unittest tools.test_gen_region_map`
(26/26) and `python tools/gen_region_map.py --check` (rc 0) and confirm. F6's comments can ride the same commit.
The test module's expectation does not change - it still says every anchor resolves.

### F1 - HIGH (previous review's blocker) - FIXED (12cb0628ea), verified

METAL_HOST_SETS (tools/check_non_linux.py:122-126) and the fixture QFN_SRC_SETS
(tools/test_check_non_linux.py:131-135) lost the four sets the step deleted from qfn_host_sources.cmake
(SAGUARO_QFN_SRC_TURBO/OBS/CONV/EXEC); the remaining thirteen all exist in the cmake file (re-verified against its
`set(SAGUARO_QFN_SRC_*)` lines). I re-ran all three verifications myself: `check_non_linux.py --defs-only` rc 0
(658 entry points declared, 579 called, all defined in every backend; scratch/rv-check-non-linux-defs.log), the
full run - the release gate's stubs pre-check (tools/release_gate.py:3313-3320) - rc 0, 36 of 37 sources checked
with the two pre-existing SDK/ggml skips (scratch/rv-check-non-linux-full.log), and
`python -m unittest tools.test_check_non_linux` 28/28 OK (scratch/rv-test-check-non-linux.log). The red is gone.

### F2 - MEDIUM (previous review, disclosed scope deviation) - UNCHANGED, stands as ruled: the manager's merge call, not coder-fixable, not an independent FIX-FIRST ground

PLAN step 2's full form ("the engine's file leaves saguaro-model's inputs") is still not met: the five TUs remain
in saguaro-model's inputs under models/qfn (SAGUARO_QFN_SRC_PROGRAM, engines/qfn/CMakeLists.txt:1636), and only
stage_serve.cpp (9 lines) left the host's compile set; ref/PORTS.md:5 - "A folder moved under a new name does not
count" - so the -716 is relocation, and the manager should read it as such. The plan's own rule 9 sanctions the
delivered form ("say the exact dependency and do the largest part that deletes code"), and the coder met it: exact
dependencies per caller (REPORT section 3), the largest delete-able part, the remainder disclosed (OQ2/OQ5). I
re-verified every blocking fact myself, independently of the previous review: runtime/serve has no stall coverage
(no hit for stall under runtime/serve); app/model_host/host_plan.hpp is the planner's card/topology facts, not a
seat for the engine's load-time probes (its probe_ttm_pinned_limit at :223 is a TTM card fact - the REPORT's own
wording); runtime/conv's store.hpp has no preflight/disk_checks/session_identity (it parks conversations at
runtime, :8-104 - not the load-time disk preflight); ref/MAP-qfn.md:93 (D8) - "the engine's split search stays the
engine's until then" (M1/S7) - and :49 - "the backend knobs stay"; the named callers are alive:
engines/qfn/src/core/pinned.cu calls four platform/memory functions, models/qfn/qfn_engine.cpp calls
run_split_search twice. The remaining -2,375 (platform/* 1,687 + split_search 688) needs shared seats the map does
not scope (REPORT OQ2: "creating them is invention the map's D8 does not yet scope") - a scope decision, not work
available here. The direct_file merge (-373) was correctly left: it changes the IO threads' affinity and wants a
card run this no-GPU step cannot perform. No action for the coder; the merge decision is the manager's, disclosed
here and in the previous review and FIX-REPORT.

### F3 - LOW (previous review's nit) - FIXED (d45848b75a), verified

REPORT-qfn-probes-145.md:46, :172, :180 now say 20 (the three spots the previous review named). I re-counted from
the diff itself: the step's config/env_reads_allow.txt diff adds exactly 20 lines, all models/qfn (env.cpp 13 +
batch_stall.cpp 4 + session_identity.cpp 1 + registry.cpp 2), no stray addition; config/names.csv carries exactly
20 re-pointed rows; spot-checked line numbers exact against the files (qfn_env.cpp:31 SAGUARO_ELASTIC_SLOTS,
:117 SAGUARO_CKPT_POOL; qfn_batch_stall.cpp:103 SAGUARO_ADAPT_LAG; qfn_session_identity.cpp:87 SAGUARO_KV_ROT;
qfn_turbo_registry.cpp:26-27 SAGUARO_ROUTE_PRIOR/RESIDENT). The step commit's message still carries the "19" -
history is not rewritten for it; the report file and this review carry the corrected count.

### F4 - LOW (previous review's nit) - FIXED (7ebdf48eac), verified

All six sites plus the one same-class site the coder's own grep found (models/qfn/qfn_engine.cpp:282) now name the
models/qfn seat and keep the old path as the "then" it moved from: generate.cpp:275, :341-342, :411-412, :423-424,
:1872-1873; config/env.hpp:2-4; config/options.hpp:7-10. A whole-tree grep (C-family, cmake, py) confirms the only
remaining mentions of the six old paths are those intentional historical notes and gen_region_map.py's MOVED table
- which is F5 above, not a comment. The five moved TUs' bodies are byte-identical to the base (comment-stripped
cmp: all five identical); generate.cpp's whole-branch diff is comment-only.

### F6 - LOW (nit): stale comments name the deleted archives (the F4 fix's grep targeted the six file paths, not the five archive names)

engines/qfn/CMakeLists.txt:962 - "(the definition rides the runtime target, as the comments beside strata_platform
/ strata_obs note)" - strata_obs is gone with its archive; :968 - "the same crossing strata_config takes above, so
the archive takes the path too" - strata_config and the "above" block are gone; engines/qfn/cmake/backend_metal.cmake:199
- "the same crossing strata_config's PUBLIC path carries on the CUDA / HIP side - and the host list's
config/options.cpp is compiled here" - strata_config's PUBLIC path is gone from the CUDA/HIP side and
config/options.cpp is no longer in strata_metal_host's list (the step moved it out; the TUs ride the program list).
The path line at backend_metal.cmake:201 itself may still be needed (the program list's TUs include options.hpp,
which reaches strata_fmt/sf_json.h) - Metal is not build-verifiable here, Mac CI is the referee - but the comment
is stale either way. Comment-only; ride it with F5's commit.

## Observations (verified, no action owed)

- The tools discovery's other two failures are pre-existing, not this branch's: test_repo_tidy's
  test_no_task_files_tracked (tools/test_repo_tidy.py:22) - the tracked report files (now FIX-REPORT.md,
  REPORT-int-145-prep.md, REPORT-qfn-probes-145.md, REVIEW-RESULT.md), the int-145-prep review's N1 pattern, the
  house answer the manager drops them at the merge, disclosed at REPORT-qfn-probes-145.md:261; and
  test_check_env_ban's test_the_tree_passes_today - the pre-existing tools/gate/small_ram.py:677
  SAGUARO_IK2_SLOT_DIR site (the pair is absent from the base allowlist - only serve/families/ik2.py and
  src/ik2/ik2_main.cu carry that name - and small_ram.py is untouched by the branch; verified).
- Top CPU build at HEAD: one TU that includes a changed header recompiled - relief_fence_test via
  engines/qfn/src/platform/numa_placement.cpp <- options.hpp (numa_placement.hpp reaches it) - rc 0
  (scratch/rv-build-cpu.log); nothing else rebuilt, so the five moved TUs and qfn_engine.cpp are not in the top
  graph - the report's claim confirmed from the build side.
- The five moved TUs other than registry have no CPU test compiling them; registry_test compiles
  models/qfn/qfn_turbo_registry.cpp directly (engines/qfn/CMakeLists.txt:2624-2627) and passes. The move's proof
  is the CUDA build of both targets (fresh compiles), the HIP 13/13 and the byte-identical bodies - proportionate
  for a pure move; the card runs are owed and disclosed (REPORT section 6).
- The Metal CMake change (the five variables off strata_metal_host; the TUs ride the program list under
  metal_compat) is not build-verified here - no Apple toolchain - Mac CI is the referee (disclosed, REPORT
  section 4); F1's fix is the Linux-side guard that list.
- FIX-REPORT's "REPORT section 4's gate list omits check_non_linux ... this FIX-REPORT carries the gate instead" -
  honest record-keeping, fine. The same class of omission (the coder never ran `unittest discover -s tools`, and
  the previous review did not either) is what let F5 through; this review now carries the full discovery
  (scratch/rv-tools-discover.log) so the coder fixes F5 once and the manager sees the whole picture.
- serve suite: the branch's diff touches no serve/ file (empty diff stat); the report's 177/177
  (scratch/serve-suite-results.txt) stands.
- serve/qfn_engine.py: untouched (not in the diff). Generated artifacts current: gen_settings_doc --check rc 0,
  gen_env_switch_table --check rc 0; env_reads_allow.txt / names.csv are the tool-managed ledgers, verified above.
- D-069: no decision by a card's product name anywhere in the diff (T4/P40/RTX/9070/Tesla appear only in
  pre-existing test fixtures and card-run targets); no secrets in any added line; no absolute path in any added
  code line (the report prose names the harness-specified toolchain paths - build-gate descriptions, not repo
  paths).
- Locks/threads/stdout: no code change beyond comments - the moved bodies are byte-identical, so no lock, thread
  or stdout path changed anywhere in the diff; no nested acquire of a non-reentrant lock introduced.
- Feature OFF: the branch carries no feature switch; the move is behaviour-identical by construction and ctest
  passes 291/291 at HEAD.

## Gates I ran (all CPU, no GPU of any kind; logs under scratch/rv-*)

| Gate | Result |
|---|---|
| tools/check_non_linux.py --defs-only (F1) | rc 0 - 658 declared / 579 called, all defined in every backend (scratch/rv-check-non-linux-defs.log) |
| tools/check_non_linux.py full run = the release gate's stubs pre-check (F1) | rc 0, 36/37 sources, the two pre-existing skips (scratch/rv-check-non-linux-full.log) |
| python -m unittest tools.test_check_non_linux (the CI module, one at a time) | 28/28 OK (scratch/rv-test-check-non-linux.log) |
| CUDA build, the targets the change touches (scratch/build-cuda: nvcc /usr/local/cuda-13.1/bin/nvcc, -DCMAKE_CUDA_ARCHITECTURES=75, SAGUARO_QFN=ON, SAGUARO_QFN_HOST=ON, the pinned MAYA_GGML_DIR, -j 6, nice): the 13 changed-TU objects deleted first, all 13 recompiled fresh in strata.dir + saguaro_qfn_host.dir, both targets relinked | rc 0, zero warnings (scratch/rv-build-cuda.log) |
| HIP -fsyntax-only gfx1201, the tool's own entry_command on the up-to-date 762-entry database (new paths present, old absent): every database entry of the branch's changed C-family files - the five moved TUs x {strata, host} + qfn_engine.cpp x 2 + generate.cpp x 1 | 13/13 rc 0 (scratch/rv-hip-changed.log). The two changed headers have no entry of their own (headers are not compile entries) - parsed through those TUs' includes. Files with no HIP part, said so per the brief: stage_serve.cpp (deleted; no entry), registry_test.cpp (unchanged; no entry - the configure runs the tests off), the CMake/Python/CSV/Markdown files (not C-family). The 668-file sweep stays stopped - the integration's |
| Top ctest (the plan's named gate), at HEAD | 291/291 pass (scratch/rv-ctest.log) |
| engines/qfn standalone, one at a time: registry_test / watchdog_test / park_stage0_device_test / qfn_lookup_test / qfn_faults_test | all OK (park 45 checks; scratch/rv-*.log) |
| mem_planner_test (the plan's figures) | inside the 291/291; the fixtures untouched by the diff |
| tools/check_env_ban.py | rc 1 on exactly the one pre-existing base site (tools/gate/small_ram.py:677); the 20 moved pairs re-paired, none new, none stale (scratch/rv-check_env_ban.log) |
| tools/gen_settings_doc.py --check / tools/gen_env_switch_table.py --check | rc 0 / rc 0 |
| tools/names_check.py --check | the same 63 pre-existing problems, diff-identical to the step's run; none of the 20 moved reads flagged (scratch/rv-names-check.log) |
| Full tools unittest discover (the CI's own command, tests.yml:137) | 5529 tests, 4 failures: 2 new = F5, 2 pre-existing (Observations) (scratch/rv-tools-discover.log) |
| Report metric: ninja -t inputs saguaro-model, engines/qfn sources | reproduced: 163 files / 113,856 lines after (source-only convention; a broader filter adds two non-source inputs the branch does not touch - mmq_tab_instance.cmake + its .cu.in template - 165 / 113,882; the before/after delta holds either way) |
| Byte-identity: comment-stripped cmp of all five moved TUs against the base | identical; generate.cpp's whole-branch diff comment-only |

## Plan conformance

| PLAN item | Status | Evidence |
|---|---|---|
| 1. Audit every file S5 names (host/strata/driver/tests; CUDA/HIP/Metal/Windows), listed in the report | done (50274142d3) | REPORT section 1: all fourteen S5 files - the six moved/deleted and the eight that stay - with users and platforms |
| 2. The host takes the shared parts; the engine's file leaves saguaro-model's inputs; strata-only files stay in strata's sources alone | done per the plan's rule 9 - F2 stands (the manager's merge call) | Rule 9's form met: the largest delete-able part delivered (716 lines + the dead TU), exact dependencies per caller (REPORT section 3), the remainder disclosed (OQ2/OQ5); the full form's remainder needs shared seats the map does not scope and MAP D8 scopes to S2/S3/S7/S8 - not coder-fixable here; every blocking fact re-verified true by the reviewer; PORTS.md:5 read - the -716 is relocation |
| 3. Same numbers (work/offload/pinned bytes, slots, context) before and after, side by side in the report | done (50274142d3) | REPORT section 2; mem_planner_test inside the reviewer's ctest 291/291; the fixtures untouched by the diff |
| 4. CPU build + ctest; CUDA build of saguaro-model and the old program (arch 75); HIP syntax of every changed file; tools/check_env_ban.py; settings docs regenerated; no GPU of any kind | done, with two gate omissions - F1's fixed (12cb0628ea, verified rc 0 three ways), F5's is this review's FIX-FIRST ground | Reviewer re-ran all of it at HEAD (table above); the coder never ran `unittest discover -s tools` - gen_region_map's CI module is red at HEAD (F5), the one branch-introduced tools red |
| Rule 8: deletion in the same commit as the replacement; no wrapper; no second copy; the old program still builds and runs | done (87e0f4d40e) | One commit moves and deletes together; one TU per file (old paths gone - verified); strata relinked rc 0 with fresh compiles of every changed TU; "still runs" is a card run - owed, disclosed (REPORT section 6) |
| Rule 9: exact dependency + the largest part that deletes code | done (50274142d3) | REPORT section 3 names each remaining caller (pinned.cu, expert_source.cpp, layer.cpp, weights.cpp, pool.cpp, ngram.cpp, ple_reader.cpp, qfn_prompt.cpp, qfn_tier.hpp, qfn_engine.cpp) and the seat each lacks; OQ5 names the -2,375 remainder to S2/S3/S7/S8 |
| REPORT contents: old lines before/after (ninja -t inputs saguaro-model), what stayed and why, card runs owed | done (50274142d3; F3/F4 nits fixed d45848b75a / 7ebdf48eac; F6 remains) | Section 5 reproduced exactly (163 / 113,856 after); section 3; section 6 |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent - no plans/ directory, verified);
ref/RULES.md 5 (QFN is the reference - the moved units are QFN's own, verbatim), 7 (no new switch: the move is
behaviour-identical by construction), 8 (no new buffer), 12-28 (the env-read chain re-run in full: check_env_ban
rc 1 only on the pre-existing base site; the 20 pairs re-paired; gen_env_switch_table + gen_settings_doc --check
rc 0; names_check unchanged), 12-29 (the report-file rule - the standing named-path pattern); ref/PORTS.md:5
(a folder moved under a new name does not count - F2); REVIEW-BRIEF D-069 (no card-product-name decision - none
added). review_lint: OK (this file).

## Card runs owed (the manager's - none run here)

REPORT section 6's list stands: the old program's G1 greedy-identical + the engine's parity gates on the RULES
targets (1x/2x/4x T4 - P2P only inside 0-1 / 2-3, 1x P40 sm_61, 1x RX 9070 XT gfx1201); the host's G1/G4/G3 (the
host library's source list changed - the five TUs ride it now); the 668-file HIP syntax sweep at integration; the
Mac build (the Metal CMake change) rides the Mac CI job. The fixes add no card run of their own (F5 is a data
table, F6 comments - no new behaviour); the moved TUs are byte-identical, so the runs vouch for the link-line
change, not for new behaviour.

## Process note

No GPU of any kind this session: no CUDA/HIP test binary, no engine start, no nvidia-smi/rocm-smi load - the
CUDA work is a build (nvcc, arch 75) and the HIP work is -fsyntax-only through the tool's own entry_command; the
668-file sweep was not run (the integration's). Relative paths only; scratch/ for every log and script
(scratch/rv-*); no cd out, no git stash, no pkill -f/pgrep -f; no sub-agents; test modules run one at a time;
REVIEW-RESULT.md the only file written and committed; nothing pushed (the manager's job).