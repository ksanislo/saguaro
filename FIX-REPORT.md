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