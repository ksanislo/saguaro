# FIX-REPORT-qfn-probes-145 - the review's findings (REVIEW-RESULT.md, 87e0f4d40e + 50274142d3) and what each fix changed

One commit per fix, in the review's finding order. Every gate below ran in this worktree, CPU-only, no GPU of any
kind (no CUDA/HIP test binary, no engine, no nvidia-smi/rocm-smi load); the card runs are the manager's (last
section). Logs under scratch/fix-*. Relative paths only; scratch/ for every log; test modules one at a time;
`git add` per fix, never `git add -A`; no sub-agents; nothing pushed.

| Finding | Verdict here | Commit |
|---|---|---|
| F1 - HIGH, the blocker | fixed | 12cb0628ea |
| F2 - MEDIUM, disclosed scope deviation | not changed - the manager's merge call, not a coder fix (why below) | - |
| F3 - LOW nit, the 19-vs-20 count | fixed | d45848b75a |
| F4 - LOW nit, stale comments | fixed (plus one same-class site the review's list did not carry) | 7ebdf48eac |

Part 2 below answers the re-review (REVIEW-RESULT.md at 3cd74812d1): its F5 (the new blocker) and F6 (the nit),
plus the standing verdicts on F1-F4 (fixed and verified by the reviewer - no action) and F2 (unchanged, the
manager's merge call).

## F1 - the branch broke tools/check_non_linux.py and its CI test - FIXED (12cb0628ea)

Changed, exactly the direction the review and the tool's own message name ("update this check to follow it"):

- tools/check_non_linux.py:122-127 - `METAL_HOST_SETS` lost the four sets the step deleted from
  engines/qfn/cmake/qfn_host_sources.cmake: SAGUARO_QFN_SRC_TURBO, SAGUARO_QFN_SRC_OBS, SAGUARO_QFN_SRC_CONV,
  SAGUARO_QFN_SRC_EXEC. The remaining thirteen sets are the ones the file still defines (re-verified against the
  file's `set(SAGUARO_QFN_SRC_*)` lines).
- tools/test_check_non_linux.py:131-136 - the fixture list `QFN_SRC_SETS` lost the same four, so the fixture's
  generated qfn_host_sources.cmake and the tool's expectation stay in step.

No other reference to the four sets exists anywhere in the tree (grepped: cmake, CMakeLists, py). The five moved
TUs leave the tool's host set with no phase-2 gap, as the review verified: they define no kernel entry point, and
the tool reads engines/qfn/src plus models/qfn/qfn_engine.cpp only. SAGUARO_QFN_SRC_CONFIG stays out as before -
the pre-existing divergence the step resolved; no action owed there, per the review.

Verified three ways, all rc 0:

1. `python tools/check_non_linux.py --defs-only` - rc 0; "658 entry point(s) declared in saguaro_qfn/kernels/*.hpp,
   579 called by the sources the builds compile, all defined in every backend (CUDA, HIP, Metal)"
   (scratch/fix-check-non-linux-defs.log).
2. `python tools/check_non_linux.py` - the full run, which is what the release gate's stubs pre-check does
   (tools/release_gate.py:3313-3314, no --defs-only) - rc 0 (scratch/fix-check-non-linux-full.log).
3. `python -m unittest tools.test_check_non_linux` - 28/28 OK, the module CI runs via
   `unittest discover -s tools` (.github/workflows/tests.yml:137) (scratch/fix-test-check-non-linux.log). The
   RealTree test the review saw fail now passes (error None, no CUDA/HIP gap).

The red the branch introduced is gone; the CI job and the release gate's pre-check are green on this checkout.

## F2 - the plan step 2's full form not met (the -716 is relocation) - NOT CHANGED, deliberately

No code change, for the reasons the review itself gives, and one the coder cannot close:

- The review rules it "not ... an independent FIX-FIRST ground" and assigns it to the manager: "The manager should
  read the -716 as relocation, and the remaining -2,375 (platform/* 1,687 + split_search 688) needs shared-seat
  design the map does not scope - a scope decision, not something the coder can close here."
- The plan's own rule 9 sanctions the delivered part: "say the exact dependency and do the largest part that
  deletes code". REPORT-qfn-probes-145.md section 3 names every remaining caller and the seat each lacks; section 7
  OQ2/OQ5 disclose the remainder; ref/MAP-qfn.md's D8 itself keeps split_search until M1/S7 and says "the backend
  knobs stay".
- The reviewer spot-verified the blocking facts true (no stall coverage under runtime/serve, host_plan.hpp is
  topology/planner only, runtime/conv's store.hpp is not the load-time preflight, the map keeps split_search), and
  verified the direct_file merge (-373) was correctly left: it changes the IO threads' affinity and wants a card
  run this no-GPU step cannot perform.

What would unblock it is the manager's merge call plus the shared-seat design (S2/S3/S7/S8 per REPORT OQ5) - not
work available in this session. Nothing in the review asks the coder to change code for F2, so none was changed.

## F3 - the report's moved-pair count is 19, the truth is 20 - FIXED (d45848b75a)

Re-counted first, independently of the review: `git diff a13b49abf2 87e0f4d40e -- config/env_reads_allow.txt`
adds 20 lines (env.cpp 13 + batch_stall.cpp 4 + session_identity.cpp 1 + registry.cpp 2), and the same diff's
config/names.csv half carries exactly 20 re-pointed rows (grep -c over models/qfn). Then the three spots the
review names, REPORT-qfn-probes-145.md:46-47 ("the 19 moved (file, name) pairs" -> 20), :172 ("The 19 moved pairs
are re-paired" -> 20) and :180 ("none of the 19 moved reads is flagged" -> 20). No other "19 moved" occurrence in
the report (grepped). No tool result is affected, per the review: check_env_ban.py still flags only the
pre-existing tools/gate/small_ram.py:677 site (absent from the base allowlist, file untouched by this branch), and
gen_env_switch_table/gen_settings_doc --check were rc 0 at the review's run. The step commit's own message carries
the same "19" - history is not rewritten for it; this report and the report file carry the corrected count.

## F4 - stale comments name the old implementation paths - FIXED (7ebdf48eac)

The step moved the implementations to models/qfn/qfn_*.cpp; the comments still said the reads/definitions ride
src/config/env.cpp / src/config/options.cpp / engines/qfn/src/conv/session_identity.cpp. Each site now names the
new seat and keeps the old name as the "then" it moved from, so the P4-split provenance the comments carry stays
true. The headers deliberately stay engines/qfn's until S10 (REPORT section 7 OQ1), so the header banners ride
with them - comment-only, as the review says.

The six sites the review names:

- engines/qfn/src/program/generate.cpp:275 - the env.hpp include's tail: "the env reads ride models/qfn/qfn_env.cpp".
- engines/qfn/src/program/generate.cpp:341 (now :341-342) - the M1/R05 block: the .cpp "src/config/env.cpp then,
  models/qfn/qfn_env.cpp since the qfn-probes-145 step".
- engines/qfn/src/program/generate.cpp:410 (now :411-412) - the M1/R85+R09 block: same form, qfn_options.cpp.
- engines/qfn/src/program/generate.cpp:421 (now :423-424) - the R13 block: same form, qfn_options.cpp.
- engines/qfn/src/program/generate.cpp:1869 (now :1872-1873) - the conv/ unit-14 block: the session_identity .cpp
  "engines/qfn/src/conv/session_identity.cpp then, models/qfn/qfn_session_identity.cpp since the qfn-probes-145
  step".
- engines/qfn/include/saguaro_qfn/config/env.hpp:2-3 - "models/qfn/qfn_env.cpp holds the definitions and the env
  reads (src/config/env.cpp until the qfn-probes-145 step)"; the "under src/" clause dropped with the move (the
  reads ride the .cpp, never this header - the C5 point unchanged).
- engines/qfn/include/saguaro_qfn/config/options.hpp:7-9 - "the definitions in models/qfn/qfn_options.cpp,
  src/config/options.cpp until the qfn-probes-145 step".

One site the review's list did not carry, found by the fix's own grep over the whole tree for the six deleted
paths (src/config/env.cpp, src/config/options.cpp, src/turbo/registry.cpp, src/obs/batch_stall.cpp,
src/conv/session_identity.cpp, src/exec/stage_serve.cpp) across all C-family, cmake and py files:

- models/qfn/qfn_engine.cpp:282 - the env.hpp include with the identical stale tail as generate.cpp's :275. The
  file is not in the step's diff (a diff-scoped scan misses it), but the step's move is what made the comment
  stale, and it is the same one-line class - fixed the same way, disclosed here.

After the fix, the only remaining mentions of the old paths in the tree are (a) the intentional "then/since"
historical notes just written, and (b) tools/gen_region_map.py's region table (R05/R09/R13/R21/R41 -> old paths) -
see Observations; not a comment, not fixed here.

## Gates run in this session (all CPU, no GPU; logs under scratch/)

| Gate | Result |
|---|---|
| tools/check_non_linux.py --defs-only (F1) | rc 0 - 658 declared / 579 called, all defined in every backend (scratch/fix-check-non-linux-defs.log) |
| tools/check_non_linux.py full run = the release gate's stubs pre-check (F1) | rc 0 (scratch/fix-check-non-linux-full.log) |
| python -m unittest tools.test_check_non_linux (F1, the CI module, one at a time) | 28/28 OK (scratch/fix-test-check-non-linux.log) |
| HIP -fsyntax-only gfx1201, the files this fix changed, through the tool's own entry_command on the up-to-date 762-entry database (scratch/hip-syntax/configure/compile_commands.json - new paths present, old absent, re-verified) | 3/3 rc 0: engines/qfn/src/program/generate.cpp (strata entry), models/qfn/qfn_engine.cpp (strata + host entries). The two changed headers have no database entry of their own - headers are not compile entries - and are parsed through those TUs' includes during the syntax pass |
| CUDA build, the targets the change touches (scratch/build-cuda: nvcc /usr/local/cuda-13.1/bin/nvcc, -DCMAKE_CUDA_ARCHITECTURES=75, SAGUARO_QFN=ON, SAGUARO_QFN_HOST=ON, the pinned MAYA_GGML_DIR, -j 6): saguaro-model + strata | rc 0 - the header change recompiled every including TU in saguaro_qfn_host and strata (34 edges), both targets relinked, zero warnings in the whole log (scratch/fix-build-cuda.log) |

Files with no HIP part, said so per the brief: the CMake files, the Python files and the Markdown of the fixes are
not C-family - no HIP check applies. engines/qfn/src/program/generate.cpp and models/qfn/qfn_engine.cpp have
database entries and were checked (above). The branch's other changed files were already checked at the review
(10/10 on the five moved TUs' strata+host entries); registry_test.cpp and the deleted stage_serve.cpp have no
database entry - no HIP part (the review verified; the database re-verified current here). The 668-file sweep
stays stopped and is the integration's, per the brief.

Not re-run here, and why: the top ctest (291/291) and the engines/qfn modules - the review ran them green at
50274142d3, and this session's diff is two Python files, one Markdown file and comment-only C++ (the CUDA rebuild
above recompiled every TU the comment and header changes touch, rc 0); re-running 291 tests for comment changes
adds nothing. check_env_ban / gen_env_switch_table / gen_settings_doc --check - untouched by the fixes (the F3
count is a report number; the allowlist and the generated files are not in the diff); the review's rc 0/rc 1
(pre-existing site) stands.

## Observations (no action owed here, named so the manager sees them)

- tools/gen_region_map.py:290-307's region table still maps R05/R09/R13 -> engines/qfn/src/config/{env,options}.cpp
  and R21/R41 -> src/obs/batch_stall.cpp, src/conv/session_identity.cpp - the paths the step moved. Not fixed: it
  is the map tool's data table, not a comment (F4's class); no gate checks those paths' existence (its own test
  module pins generate.cpp's anchors, not the table's files); and re-anchoring as files move is
  docs/dev/P4-SPLIT-MAP.md's deliverable-2 process, which the step's report already leaves its own drift to.
  Flagged here so it is not lost; the fix belongs with the map's own re-anchor, not with this review's nits.
  [SUPERSEDED by the re-review's F5: the "no gate" claim above is falsified - the module's TestMainCLI real-file
  tests ARE the gate over the table's files, and they were red. Fixed in 29a9257447; see Part 2.]
- REPORT-qfn-probes-145.md section 4's gate list omits check_non_linux (F1's finding notes "the break was not
  seen"). The report is the step's record of what the step ran; correcting it to claim a run it never did would
  falsify the record - this FIX-REPORT carries the gate instead.
- The F2 remainder (-2,375: platform/* 1,687 + split_search 688) and the direct_file merge (-373) stand as the
  review states them: shared-seat design the map does not scope, and a card-run-gated affinity change
  respectively. Neither is coder-fixable here.

## Card runs owed - the manager's (none run here; the fixes add none of their own)

The fixes are Python, Markdown and comment-only C++ - no new behaviour to vouch for - so the branch's owed runs
stand exactly as REVIEW-RESULT.md's last section lists them:

- The old program's G1 greedy-identical + the engine's parity gates on the RULES targets (1x/2x/4x T4 - P2P only
  inside 0-1 / 2-3, 1x P40 sm_61, 1x RX 9070 XT gfx1201).
- The host's G1/G4/G3 - the host library's source list changed (the five TUs ride it now).
- The 668-file HIP syntax sweep at integration (this session ran the three entries the fix touched, 3/3 rc 0, on
  the same up-to-date database).
- The Mac build - the Metal CMake change rides the Mac CI job (and the check_non_linux fix above is the Linux-side
  guard that list).

The moved TUs are byte-identical, so these vouch for the link-line change, not for new behaviour.

---

# Part 2 - the re-review's findings (REVIEW-RESULT.md at 3cd74812d1) and what each fix changed

The re-review's verdict is FIX-FIRST on one new blocker (F5) plus one comment nit (F6); F1/F3/F4 are confirmed
fixed and verified by the reviewer, and F2 stands as ruled (the manager's merge call - no action, see Part 1).
One commit per fix. Every gate ran in this worktree, CPU-only, no GPU of any kind; the card runs are the
manager's. Logs under scratch/fix-f5-*. Relative paths only; test modules one at a time; `git add` per fix, never
`git add -A`; no sub-agents; nothing pushed.

| Finding | Verdict here | Commit |
|---|---|---|
| F5 - HIGH, the blocker (the stale MOVED table leaves CI's tools job red) | fixed | 29a9257447 |
| F6 - LOW nit (stale comments name the deleted archives) | fixed | f32bb4e5c9 |
| F1 / F3 / F4 | fixed and verified by the reviewer - no action this round | - |
| F2 - MEDIUM, disclosed scope deviation | unchanged - the manager's merge call, not coder-fixable (Part 1) | - |

## F5 - tools/gen_region_map.py's MOVED table was not re-anchored for the five moved files - FIXED (29a9257447)

The review is right on every fact, and the Part-1 observation above ("no gate checks those paths' existence")
was wrong - the module's TestMainCLI real-file tests are exactly that gate, and the branch left them red. Changed,
exactly the re-point the review verified:

- tools/gen_region_map.py's MOVED table - five entries re-pointed to the new seats, the same re-point
  config/names.csv's 20 rows got:
  - R05 -> models/qfn/qfn_env.cpp (elastic_slots_mode, defined at :29)
  - R09 -> models/qfn/qfn_options.cpp (apply_repeatable, :28)
  - R13 -> models/qfn/qfn_options.cpp (parse_i64_list, :69)
  - R21 -> models/qfn/qfn_batch_stall.cpp (stall_report, :32)
  - R41 -> models/qfn/qfn_session_identity.cpp (session_identity, :40)
- The five entries' comments carry the move's history (the P4 move + the qfn-probes-145 seat), as the table's
  other entries do. The R20/R86 "no MOVED entry needed" notes and the M1/M2 block comments are updated to match
  (the "two .cpp seats" are models/qfn's now). The test module's expectation does not change - it still says
  every anchor resolves.

Verified, all at HEAD after the fix:

1. `python tools/gen_region_map.py --check` - rc 0; all five anchors resolve in the new seats (R05 def@29,
   R09 def@28, R13 def@69, R21 def@32, R41 def@40, each "(moved: models/qfn/...)")
   (scratch/fix-f5-gen-region-map-check.log).
2. `python -m unittest tools.test_gen_region_map` - 26/26 OK, the two TestMainCLI real-file tests included
   (scratch/fix-f5-test-gen-region-map.log).
3. The CI's own discovery command, `python -m unittest discover -s tools -p "test_*.py"` with the venv python
   (the system python lacks jinja2 for one serve-importing module) - the two F5 failures are gone. 5529 tests,
   3 failures, all three accounted for below (scratch/fix-f5-tools-discover.log).

The three remaining discovery failures, none of them this branch's or this fix's:

- test_check_env_ban's test_the_tree_passes_today - the pre-existing tools/gate/small_ram.py:677
  SAGUARO_IK2_SLOT_DIR site, absent from the base allowlist; the review verified it pre-existing and the file is
  untouched by the branch (its Observations, line 127-129).
- test_repo_tidy's test_no_task_files_tracked - the tracked report files (FIX-REPORT.md,
  REPORT-int-145-prep.md, REPORT-qfn-probes-145.md, REVIEW-RESULT.md and this file's own kind), the
  int-145-prep N1 pattern the manager drops at the merge (the review's Observations, line 123-126; disclosed at
  REPORT-qfn-probes-145.md:261).
- test_setup_matrix144's test_python_3_9_is_turned_away_by_one_plain_line - NEW this session, but environment,
  not the branch: saguaro.sh's raise_memlock gate (saguaro.sh:13-26) stops setup on this session's shell before
  the ok_py check the test exercises, because this shell's HARD `ulimit -l` is 8192 KiB, under the 8 GiB the gate
  demands. The branch touches neither saguaro.sh nor tools/test_setup_matrix144.py (git diff empty for both over
  the whole branch range), the test's own assertions are about the python-3.9 refusal path the gate now hides,
  and the reviewer's discovery run in this same worktree passes it (the failure is absent from
  scratch/rv-tools-discover.log). It is deterministic in this shell and would vanish in one with a higher
  memlock hard limit; no code change is owed for it. Disclosed here so the manager sees it and is not surprised
  if CI (whose runners set their own limits) or a later session shows the same.

One housekeeping note: the discovery's saguaro.sh invocation left a stale .saguaro-install.lock in the tree root
(pid 2521725, process gone) - removed, untracked, never committed.

## F6 - stale comments name the deleted archives - FIXED (f32bb4e5c9)

The F4 fix's grep targeted the six moved file paths, not the five archive names, so three comments still pointed
at targets qfn-probes-145 deleted. Comment-only; no build line changed:

- engines/qfn/CMakeLists.txt:962 - "(the definition rides the runtime target, as the comments beside strata_platform
  / strata_obs note)" -> names only strata_platform, whose block comment (the strata_platform section) still
  carries the same SAGUARO_USE_HIP/runtime-target pattern the note points at. strata_obs is gone with its archive.
- engines/qfn/CMakeLists.txt:968 - "the same crossing strata_config takes above, so the archive takes the path
  too" -> the crossing is now named as the strata target's own PRIVATE ../../src path (at the strata target
  below), with qfn-probes-145 named as the deletion of the strata_config block that used to take the path here.
- engines/qfn/cmake/backend_metal.cmake:199-201 - "the same crossing strata_config's PUBLIC path carries on the
  CUDA / HIP side - and the host list's config/options.cpp is compiled here" -> both halves were stale. The
  CUDA/HIP-side counterpart is now named as the strata target's PRIVATE ../../src path (qfn-probes-145 deleted
  strata_config's PUBLIC block), and the reason the path line itself stays is now true: this archive's platform
  TUs include numa_placement.hpp, which carries options.hpp (verified through SAGUARO_QFN_SRC_PLATFORM ->
  src/platform/numa_placement.cpp -> numa_placement.hpp:19's options.hpp include). config/options.cpp itself
  left strata_metal_host's list with strata_config at qfn-probes-145 - the comment now says so instead of
  claiming it is compiled here.

The path line at backend_metal.cmake:202 stays, per the review ("may still be needed ... but the comment is stale
either way"); whether the Metal build still needs it is Mac CI's call, as the review and REPORT section 4 disclose.

## Gates run this round (all CPU, no GPU; logs under scratch/)

| Gate | Result |
|---|---|
| tools/gen_region_map.py --check (F5) | rc 0 - all five re-pointed anchors resolve in the new seats (scratch/fix-f5-gen-region-map-check.log) |
| python -m unittest tools.test_gen_region_map (F5, the CI module, one at a time) | 26/26 OK (scratch/fix-f5-test-gen-region-map.log) |
| python -m unittest discover -s tools -p "test_*.py" (the CI's own command, venv python) | 5529 tests, 3 failures: the two pre-existing disclosed ones + the environment-bound test_setup_matrix144 site (all three accounted for under F5 above); the two F5 failures gone (scratch/fix-f5-tools-discover.log) |

HIP: no HIP part this round, said so per the brief - the fixes change one Python data table and CMake comments;
no C-family file is touched, so no -fsyntax-only entry applies (the branch's changed C-family files were already
checked 13/13 by the reviewer, and the Part-1 fixes' three entries by the Part-1 session). The 668-file sweep
stays stopped and is the integration's.

CUDA: no target the change touches - the fixes touch no compiled source, so no CUDA build is owed for this delta
(the reviewer's fresh-compile rebuild of the 13 changed TUs in both targets stands over the branch's C-family
changes). "Never deferred" applies to changes that touch a target; this delta touches none.

Not re-run here, and why: the top ctest (291/291) and the engines/qfn modules - the reviewer ran them green at
HEAD (3cd74812d1), and this round's diff is a Python data table and CMake comments; nothing compiled changed.
check_env_ban / gen_env_switch_table / gen_settings_doc / names_check --check - untouched by the fixes (the
reviewer ran them at HEAD: rc 1 only on the pre-existing base site, rc 0 / rc 0 / the 63 pre-existing problems).

## Observations for the manager (no action owed here)

- The re-review's process point stands and is owned: the coder (Part 1) never ran `unittest discover -s tools`,
  and the previous review did not either, which is what let F5 through. This round ran the full discovery (the
  CI's own command) and the result above is the whole picture.
- The test_setup_matrix144 failure is environment-bound to this session's shell (hard ulimit -l 8192 KiB); it is
  not a branch regression and needs no code change. If a future session's shell has the same hard limit, the
  same single test will fail there for the same reason.
- F2's remainder (-2,375: platform/* 1,687 + split_search 688) and the direct_file merge (-373) stand as the
  re-review states them: the manager's merge call and a card-run-gated affinity change respectively.

## Card runs owed - the manager's (the fixes add none of their own)

The fixes are a Python data table and CMake comments - no new behaviour to vouch for - so the branch's owed runs
stand exactly as the re-review's last section lists them: the old program's G1 greedy-identical + the engine's
parity gates on the RULES targets (1x/2x/4x T4 - P2P only inside 0-1 / 2-3, 1x P40 sm_61, 1x RX 9070 XT
gfx1201); the host's G1/G4/G3 (the host library's source list changed - the five TUs ride it now); the 668-file
HIP syntax sweep at integration; the Mac build via the Mac CI job (the Metal CMake change). The moved TUs are
byte-identical, so these vouch for the link-line change, not for new behaviour.