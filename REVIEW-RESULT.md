# REVIEW-RESULT-qfn-probes-145 - review of 87e0f4d40e + 50274142d3 against PLAN-qfn-probes-145.md

VERDICT: FIX-FIRST

Scope reviewed: `git diff a13b49abf21a212ceab3eb2979c13bb91e326247..HEAD` (the step commit 87e0f4d40e and the report
commit 50274142d3) against PLAN-qfn-probes-145.md, REPORT-qfn-probes-145.md, ref/MAP-qfn.md (S5, D5, D8),
ref/RULES.md, ref/PORTS.md. Every gate below was run by me in this worktree, CPU-only, no GPU of any kind; the
card runs stay the manager's (listed at the end). Logs under scratch/review-*.

## Findings

### F1 - HIGH (blocker, coder-fixable): the branch breaks tools/check_non_linux.py and its CI test

The step deletes the `set(SAGUARO_QFN_SRC_TURBO/OBS/CONV/EXEC ...)` definitions from
engines/qfn/cmake/qfn_host_sources.cmake, but tools/check_non_linux.py:122-127 (`METAL_HOST_SETS`) still names
those four sets and hard-fails when any is missing (tools/check_non_linux.py:147-151). Verified on this branch:

- `python tools/check_non_linux.py --defs-only` -> rc 1: "FAIL backend definitions: ... has no set(...) for
  SAGUARO_QFN_SRC_TURBO, SAGUARO_QFN_SRC_OBS, SAGUARO_QFN_SRC_CONV, SAGUARO_QFN_SRC_EXEC - the Mac build's source
  list moved; update this check to follow it" (scratch/review-check-non-linux.log).
- `python -m unittest tools.test_check_non_linux.RealTree` -> FAILED: the tool catches that SystemExit and returns
  it as `error` (tools/check_non_linux.py:651-653), and the test asserts `assertIsNone(error)`
  (tools/test_check_non_linux.py:623-628). CI runs this module (.github/workflows/tests.yml:137,
  `unittest discover -s tools`), so the branch's CI test job goes red.
- The release gate runs the tool as a pre-check on the checkout it deploys from (tools/release_gate.py:3313-3314;
  docs/RELEASE-CHECKS.md:17: a failure "fails here before the merge").
- REPORT-qfn-probes-145.md section 4's gate list omits check_non_linux entirely - the break was not seen.

The tool's own message names the fix: "update this check to follow it". Direction: drop the four dead sets from
`METAL_HOST_SETS` (tools/check_non_linux.py:122-127) and from the fixture list `QFN_SRC_SETS`
(tools/test_check_non_linux.py:131-136), then run the tool and the module and confirm rc 0. The five moved TUs can
safely leave the tool's host set: they define no kernel entry point (the only kernel references are
qfn_session_identity.cpp's calls to rope_scaling/qsa_idx_fp16/loop_adapter at models/qfn/qfn_session_identity.cpp:89,
106-108, defined under engines/qfn/src/kernels, and the tool no longer scans that file - it reads engines/qfn/src
plus models/qfn/qfn_engine.cpp only, tools/check_non_linux.py:649-650), so removing them from the Metal host set
creates no phase-2 gap. Note (no action owed): SAGUARO_QFN_SRC_CONFIG was never in METAL_HOST_SETS although
backend_metal.cmake compiled it at base - a pre-existing divergence this branch resolves. This is the very check
that guards the Mac-side source-list changes this step makes (backend_metal.cmake), so it must pass again before
merge.

### F2 - MEDIUM (disclosed scope deviation - the manager's merge call, not an independent FIX-FIRST ground)

PLAN step 2's full form ("the engine's file leaves saguaro-model's inputs") is not met for any unit: the five TUs
moved to models/qfn but are still compiled into saguaro-model (REPORT section 5: "the five moved TUs remain build
inputs under models/qfn"; engines/qfn/CMakeLists.txt:1651 - saguaro_qfn_host takes them via SAGUARO_QFN_SRC_PROGRAM),
and only stage_serve.cpp (9 lines) actually left the host's compile set. ref/PORTS.md:5 (Ken 12-29): "A folder moved
under a new name does not count" - the -716 is relocation under the map's S8 accounting, not removal. This is not
ruled FIX-FIRST here because the plan's own rule 9 sanctions exactly this delivery ("say the exact dependency and do
the largest part that deletes code"), the report states the dependencies (section 3, per caller) and discloses the
remainder (section 7 OQ2/OQ5), and I spot-verified the blocking facts are true: runtime/serve has no stall coverage
(no hit for stall/Stall under runtime/serve); app/model_host/host_plan.hpp is topology/planner facts only, not a
seat for the engine's load-time probes; runtime/conv's store.hpp parks conversations at runtime, not the load-time
disk preflight session_identity.cpp does; the map's own D8 keeps split_search until M1/S7 and says of config "the
backend knobs stay". The manager should read the -716 as relocation, and the remaining -2,375 (platform/* 1,687 +
split_search 688) needs shared-seat design the map does not scope - a scope decision, not something the coder can
close here. The direct_file merge (-373, REPORT OQ5's one independent piece) was correctly left: it changes the IO
threads' affinity and wants a card run, which this no-GPU step cannot perform.

### F3 - LOW (nit): the report's moved-pair count is off by one

REPORT-qfn-probes-145.md:47-48, 172, 180 say "19 moved (file, name) pairs"; the actual count is 20 - the
config/env_reads_allow.txt diff moves env.cpp 13 + batch_stall.cpp 4 + session_identity.cpp 1 + registry.cpp 2 = 20
pairs (verified by count), and config/names.csv carries exactly 20 re-pointed rows with line numbers I spot-checked
exact against the files (models/qfn/qfn_env.cpp:117, qfn_batch_stall.cpp:103, qfn_session_identity.cpp:87,
qfn_turbo_registry.cpp:26). No tool result is affected: check_env_ban.py flags only the pre-existing
tools/gate/small_ram.py:677 site (absent from the base allowlist, file untouched here), and
gen_env_switch_table/gen_settings_doc --check are rc 0.

### F4 - LOW (nit): stale comments name the old implementation paths

engines/qfn/src/program/generate.cpp:275, 341, 410, 421, 1869 and the headers engines/qfn/include/saguaro_qfn/config/env.hpp:2
and options.hpp:8 still say the reads/definitions ride src/config/env.cpp / src/config/options.cpp /
engines/qfn/src/conv/session_identity.cpp; the implementation is models/qfn/qfn_*.cpp now. The headers deliberately
stay engines/qfn's until S10 (REPORT section 7 OQ1), so the comments ride with them - cosmetic only.

## Observations (verified, no action owed)

- The four moved TUs other than registry have no CPU test compiling them (they enter only the GPU-gated strata /
  saguaro_qfn_host, engines/qfn/CMakeLists.txt:1618, 1651); their proof is the CUDA build of both targets + the HIP
  10/10 + byte-identical bodies (git diff -M shows header-comment changes only, no call site touched). Proportionate
  for a pure move; the card runs are owed and disclosed (REPORT section 6).
- REPORT section 4's "top CPU build byte-identical (ninja: no work to do)": the coder's build dir had only the named
  targets built. My full `ninja` built 815 edges - first-time builds of targets never built, none of them a file
  this branch changed (no changed file in the rebuild log; engines/qfn joins the top build only under GPU backends,
  CMakeLists.txt:4295/4316/4329; the moved TUs are not in the top graph). The substantive claim holds, and I went
  further: the full top ctest passes 291/291 at HEAD (279 from the default build + the 12 EXCLUDE_FROM_ALL built
  explicitly - scratch/review-ctest.log, scratch/review-ctest-extra.log).
- Metal side consistent: backend_metal.cmake's strata_metal_host lost the five variables (168-183) and the TUs ride
  SAGUARO_QFN_SRC_PROGRAM on the metal strata executable (234) and the metal saguaro_qfn_host (257-261) - the same
  shape as the CUDA/HIP side. Not build-verified here (no Apple toolchain), disclosed (REPORT section 4), Mac CI is
  the referee - but note the Linux-side check that guards exactly this list is the one F1 breaks.
- registry_test now compiles models/qfn/qfn_turbo_registry.cpp directly (engines/qfn/CMakeLists.txt:2624-2627):
  builds and runs OK, tail byte-identical to the base run (scratch/review-registry_test.log).
- D-069: no decision by a card's product name - the diff adds none; T4/P40/9070 appear only in pre-existing test
  fixtures and card-run targets.
- No new locks/threads/stdout paths; no generated file changed (serve/qfn_engine.py and the generated headers are
  not in the diff); no paths outside the repo; no secrets; no wrapper, no second copy (one TU per file, old paths
  gone); deletion and replacement in the same commit (87e0f4d40e); the old program still builds (strata relinked,
  rc 0) - "still runs" is a card run, owed and disclosed.

## Gates I ran (all CPU, no GPU; logs under scratch/)

| Gate | Result |
|---|---|
| CUDA build, the changed targets (scratch/build-cuda: nvcc /usr/local/cuda-13.1/bin/nvcc, -DCMAKE_CUDA_ARCHITECTURES=75, SAGUARO_QFN=ON, SAGUARO_QFN_HOST=ON): the five changed TUs deleted and recompiled in both strata.dir and saguaro_qfn_host.dir, both targets relinked | rc 0, zero warnings (scratch/review-build-cuda2.log) |
| HIP syntax, the changed files: the up-to-date 762-entry database (new paths present, old paths absent), the tool's own entry_command, -fsyntax-only, gfx1201 flags - 5 files x {strata, host} | 10/10 rc 0 |
| Full top CPU build (scratch/build-cpu, 815 + 25 edges) | rc 0 |
| Top ctest (the plan's named gate) | 291/291 pass (scratch/review-ctest.log, scratch/review-ctest-extra.log) |
| engines/qfn standalone: registry_test, watchdog_test, park_stage0_device_test, qfn_lookup_test, qfn_faults_test, one at a time | all OK (45 checks / tail byte-identical to base where comparable) |
| mem_planner_test (the plan's figures) | 294 checks OK, byte-identical to the base run |
| tools/check_env_ban.py | rc 1 on exactly the one pre-existing base site (tools/gate/small_ram.py:677); the 20 moved pairs re-paired, none new, none stale |
| tools/gen_settings_doc.py --check / tools/gen_env_switch_table.py --check | rc 0 / rc 0 |
| tools/check_non_linux.py --defs-only | rc 1 - F1 |
| Report metric: ninja -t inputs saguaro-model, engines/qfn sources | reproduced: 163 files / 113,856 lines after; base six = 716 map / 713 raw lines -> before 169 / 114,569; delta -6 / -713 raw / -716 map, exactly as reported |

## Plan conformance

| PLAN item | Status | Evidence |
|---|---|---|
| 1. Audit every file S5 names (host/strata/driver/tests; CUDA/HIP/Metal/Windows), listed in the report | done | REPORT section 1 (commit 50274142d3): all fourteen S5 files - the six moved/deleted and the eight that stay - with users and platforms |
| 2. The host takes the shared parts; the engine's file leaves saguaro-model's inputs; strata-only files stay in strata's sources alone | partial, per rule 9 - see F2 | Five units moved to the family seat but still in saguaro-model's inputs; only stage_serve.cpp (9 lines) left; split_search + platform/* stay with exact dependencies named (REPORT section 3); the map's D8 itself keeps split_search until M1/S7 and says "the backend knobs stay"; seat-absence claims spot-verified true by the reviewer; the remainder needs shared seats the map does not scope - the manager's merge call |
| 3. Same numbers (work/offload/pinned bytes, slots, context) before and after, side by side in the report | done | REPORT section 2; reviewer re-ran mem_planner_test: 294 checks OK, byte-identical to the base run; the fixtures are untouched by the diff |
| 4. CPU build + ctest; CUDA build of saguaro-model and the old program (arch 75); HIP syntax of every changed file; tools/check_env_ban.py; settings docs regenerated; no GPU of any kind | done, with the F1 omission | Reviewer ran all of it: full top build + ctest 291/291; CUDA rebuild of the changed TUs in both targets rc 0; HIP 10/10 rc 0 (stage_serve.cpp deleted - no HIP part; registry_test.cpp unchanged, no database entry - no HIP part; the CMake files are not C-family); check_env_ban rc 1 = the one pre-existing base site; gen_settings_doc + gen_env_switch_table --check rc 0; no GPU anywhere. Omission: the coder did not run tools/check_non_linux.py, and it now fails - F1 |
| Rule 8: deletion in the same commit as the replacement; no wrapper; no second copy; the old program still builds and runs | done | One commit (87e0f4d40e) moves and deletes together; one TU per file (old paths gone, verified); strata relinked rc 0; "still runs" is a card run - owed, disclosed (REPORT section 6) |
| Rule 9: exact dependency + the largest part that deletes code | done | REPORT section 3 names each remaining caller (pinned.cu, expert_source.cpp, layer.cpp, weights.cpp, pool.cpp, ngram.cpp, ple_reader.cpp, qfn_prompt.cpp, qfn_tier.hpp, qfn_engine.cpp) and the seat each lacks; OQ5 names the -2,375 remainder to S2/S3/S7/S8 |
| REPORT contents: old lines before/after (ninja -t inputs saguaro-model), what stayed and why, card runs owed | done | Section 5 reproduced exactly by the reviewer (169/114,569 -> 163/113,856); section 3; section 6. Nits: F3 (the 19-vs-20 count), F4 (stale comments) |

Rules checked: ref/RULES.md 5 (QFN is the reference - the moved units are QFN's own, verbatim), 7 (no new switch:
the move is behaviour-identical by construction - byte-identical bodies, no call site changed), 8 (no new buffer),
12-28 (the env-read chain: check_env_ban rc 1 only on the pre-existing base site; the 20 pairs re-paired;
gen_env_switch_table + gen_settings_doc --check rc 0), 12-29 (the report-file rule - this report committed on the
manager's standing named-path instruction, like the coder's); ref/PORTS.md:5 (a folder moved under a new name does
not count - F2); REVIEW-BRIEF D-069 (no card-product-name decision - none added). plans/arch-next/SPEC-saguaro.md
is not in this worktree (no plans/ directory), so no SPEC rule ids apply.

## Card runs owed (the manager's - none run here)

REPORT section 6's list stands: the old program's G1 greedy-identical + the engine's parity gates on the RULES
targets (1x/2x/4x T4 - P2P only inside 0-1 / 2-3, 1x P40 sm_61, 1x RX 9070 XT gfx1201); the host's G1/G4/G3 (the
host library's source list changed - the five TUs ride it now); the 668-file HIP syntax sweep at integration; the
Mac build (the Metal CMake change) rides the Mac CI job. The moved TUs are byte-identical, so these vouch for the
link-line change, not for new behaviour.