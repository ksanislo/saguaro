# REVIEW-RESULT-qfn-probes-145 - re-review of a13b49abf2..HEAD (step + report + the five fixes + FIX-REPORT) against PLAN-qfn-probes-145.md

VERDICT: MERGE-WITH-NITS

Scope reviewed: `git diff a13b49abf21a212ceab3eb2979c13bb91e326247..HEAD` - the step (87e0f4d40e), the report
(50274142d3), the two prior reviews (ffdb7bb90a FIX-FIRST on F1; 3cd74812d1 FIX-FIRST on F5), the five fixes
(F1 12cb0628ea, F3 d45848b75a, F4 7ebdf48eac, F5 29a9257447, F6 f32bb4e5c9) and the FIX-REPORT - against
PLAN-qfn-probes-145.md, REPORT-qfn-probes-145.md, FIX-REPORT.md, ref/MAP-qfn.md (S5, D5, D8), ref/RULES.md,
ref/PORTS.md. Every gate below was run by me in this worktree, CPU-only, no GPU of any kind; the card runs stay
the manager's (last section). Logs under scratch/rv3-*.

Both prior reviews ended FIX-FIRST; both of their grounds are now closed and re-verified by me at HEAD. F1
(check_non_linux) and F5 (gen_region_map's MOVED table) - the two CI-breaking regressions - are fixed, each
re-run three ways below. F3/F4/F6 (the report count, the stale path comments, the stale archive comments) are
fixed. F2 stands exactly as the prior reviews ruled it: a disclosed scope deviation, the manager's merge call,
not coder-fixable. I found no new blocker and no new nit. MERGE-WITH-NITS: the branch merges; the single noted
item is F2, which is the manager's to accept, and the five moves are behaviour-identical relocations
(byte-identical bodies, verified below).

## Findings

### F5 - HIGH (the 2nd review's blocker) - FIXED (29a9257447), verified

The step moved five implementation files out of engines/qfn; tools/gen_region_map.py's MOVED table
(tools/gen_region_map.py:257) still pointed five entries at the old paths, so --check's MOVED fallback
(`if home.exists()`) skipped them and the tool's own CI module's two TestMainCLI real-file tests failed - the
branch left CI's tools job red. The fix re-points the five entries to the new seats - R05 ->
models/qfn/qfn_env.cpp, R09/R13 -> models/qfn/qfn_options.cpp, R21 -> models/qfn/qfn_batch_stall.cpp, R41 ->
models/qfn/qfn_session_identity.cpp - the same re-point names.csv got. I re-ran both gates myself:
`python tools/gen_region_map.py --check` rc 0 with all five anchors resolving in the new seats and zero
MISSING (scratch/rv3/f5-gen-region-map-check.log), and `python -m unittest tools.test_gen_region_map` 26/26 OK
(scratch/rv3/f5-test-gen-region-map.log). The regression is gone.

### F6 - LOW (the 2nd review's nit) - FIXED (f32bb4e5c9), verified

The three comments that still named the deleted archives now name what stands: engines/qfn/CMakeLists.txt's
strata_core block note (was "the comments beside strata_platform / strata_obs", now names only strata_platform)
and the numa_placement.hpp crossing (was "the same crossing strata_config takes above", now the strata target's
own PRIVATE ../../src path, naming qfn-probes-145 as the deletion), and engines/qfn/cmake/backend_metal.cmake's
strata_metal_host path note (was "the same crossing strata_config's PUBLIC path ... config/options.cpp is
compiled here", now the strata target's PRIVATE path + this archive's platform TUs reaching options.hpp through
numa_placement.hpp). A whole-file grep confirms the only remaining strata_obs/strata_config mentions are
historical notes naming the deletion, not live references. Comment-only; no build line changed.

### F1 - HIGH (the 1st review's blocker) - FIXED (12cb0628ea), re-verified

METAL_HOST_SETS (tools/check_non_linux.py) and the fixture QFN_SRC_SETS (tools/test_check_non_linux.py) lost the
four sets the step deleted from qfn_host_sources.cmake (SAGUARO_QFN_SRC_TURBO/OBS/CONV/EXEC). I re-ran the
verifications: `check_non_linux.py --defs-only` rc 0 (658 entry points declared, 579 called, all defined in
every backend; scratch/rv3/f1-check-non-linux-defs.log) and `python -m unittest tools.test_check_non_linux`
28/28 OK (scratch/rv3/f1-test-check-non-linux.log). The red is gone.

### F3 - LOW (the 1st review's nit) - FIXED (d45848b75a), re-verified

REPORT-qfn-probes-145.md:46/:172/:180 now say 20. I re-counted from the diff: config/names.csv carries exactly
20 re-pointed rows (each old path -> new path with the read's current line; no read added or removed - the diff
is 20 pairs of -/+), and the env_reads_allow.txt step diff adds 20 re-paired lines, all models/qfn. Spot-checked
line numbers exact (qfn_env.cpp:31 SAGUARO_ELASTIC_SLOTS, :117 SAGUARO_CKPT_POOL; qfn_batch_stall.cpp:103
SAGUARO_ADAPT_LAG; qfn_session_identity.cpp:87 SAGUARO_KV_ROT; qfn_turbo_registry.cpp:26-27
SAGUARO_ROUTE_PRIOR/RESIDENT).

### F4 - LOW (the 1st review's nit) - FIXED (7ebdf48eac), re-verified

The six sites plus models/qfn/qfn_engine.cpp:282 now name the models/qfn seat and keep the old path as the
"then" it moved from. A whole-tree grep confirms the only remaining old-path mentions in C-family are those
intentional historical notes. The five moved TUs' bodies are byte-identical to the base (my comment-stripped
diff: every changed line in all five is a comment - zero non-comment changes, scratch/rv3/moved-tu-diff.log),
and generate.cpp's whole-branch diff is comment-only.

### F2 - MEDIUM (disclosed scope deviation) - UNCHANGED, stands as ruled: the manager's merge call, not coder-fixable, not an independent FIX-FIRST ground

PLAN step 2's full form ("the engine's file leaves saguaro-model's inputs") is still not met: the five TUs remain
in saguaro-model's inputs under models/qfn (SAGUARO_QFN_SRC_PROGRAM, which both strata and saguaro_qfn_host
ride), and only stage_serve.cpp (9 lines) left the host's compile set; ref/PORTS.md:5 - "A folder moved under a
new name does not count" - so the -716 is relocation, and the manager should read it as such. The plan's own
rule 9 sanctions the delivered form ("say the exact dependency and do the largest part that deletes code"), and
the coder met it: exact dependencies per caller (REPORT section 3), the largest delete-able part, the remainder
disclosed (OQ2/OQ5). I re-verified the blocking facts: runtime/serve has no stall coverage; app/model_host/
host_plan.hpp is the planner's card/topology facts, not a seat for the engine's load-time probes; runtime/conv's
store.hpp has no preflight; ref/MAP-qfn.md D8 keeps split_search until M1/S7; the named callers are alive
(pinned.cu's platform/memory calls, qfn_engine.cpp's run_split_search). The remaining -2,375 (platform/* 1,687 +
split_search 688) needs shared seats the map does not scope - a scope decision, not work available here. No
action for the coder; the merge decision is the manager's.

## Observations (verified, no action owed)

- names_check --check: 63 problems, all pre-existing - the tool's own summary line reads "63 problem(s) - the
  tree reads 2461 names / 3885 sites, config/names.csv carries 2441 rows" (26 "unclassified occurrence" in
  glm/hy4/ik2/ling/mm3/nemochonk/saguaro.py/serve + 37 "the tree reads ... the CSV lacks"). None is one of the
  20 moved reads - no moved TU appears in any problem line - so the re-pointing is correct and the branch adds
  no names problem. The report's "63" is exact (scratch/rv3/names_check.log).
- Byte-identity: comment-stripped diff of all five moved TUs against the base - every changed line is a comment,
  zero non-comment changes; the move is a pure relocation, so no behaviour, lock, thread or stdout path changed.
- Top CPU build at HEAD: "ninja: no work to do" (SAGUARO_QFN=OFF, the moved TUs are not in this graph) - the
  report's claim confirmed from the build side.
- The Metal CMake change is not build-verified here (no Apple toolchain) - Mac CI is the referee (disclosed,
  REPORT section 4); F1's fix is the Linux-side guard that list.
- serve suite: the branch's diff touches no serve/ file; the report's 177/177 stands.
- serve/qfn_engine.py: untouched (not in the diff). Generated artifacts current: gen_settings_doc --check rc 0,
  gen_env_switch_table --check rc 0.
- D-069: no card product name in any added code line (grep over the diff's C-family/cmake additions: none);
  T4/P40/RTX/9070/Tesla appear only in pre-existing test fixtures and card-run targets. No secrets in any added
  line; no absolute path in any added code line.
- Feature OFF: the branch carries no feature switch; the move is behaviour-identical by construction and ctest
  passes 291/291 at HEAD.

## Gates I ran (all CPU, no GPU of any kind; logs under scratch/rv3-*)

| Gate | Result |
|---|---|
| tools/gen_region_map.py --check (F5) | rc 0, the five anchors resolve in the new seats, 0 MISSING (scratch/rv3/f5-gen-region-map-check.log) |
| python -m unittest tools.test_gen_region_map (F5, the CI module) | 26/26 OK (scratch/rv3/f5-test-gen-region-map.log) |
| tools/check_non_linux.py --defs-only (F1) | rc 0 - 658 declared / 579 called, all defined in every backend (scratch/rv3/f1-check-non-linux-defs.log) |
| python -m unittest tools.test_check_non_linux (F1, the CI module) | 28/28 OK (scratch/rv3/f1-test-check-non-linux.log) |
| CUDA build, the targets the change touches (scratch/build-cuda: nvcc /usr/local/cuda-13.1/bin/nvcc, -DCMAKE_CUDA_ARCHITECTURES=75, SAGUARO_QFN=ON, SAGUARO_QFN_HOST=ON, the pinned MAYA_GGML_DIR, -j 6, nice): the 13 changed-TU objects deleted first, all 13 recompiled fresh in strata.dir + saguaro_qfn_host.dir, both targets relinked | rc 0, zero warnings in any changed file (the 10 warning lines are all in unchanged moe_fused/mmq files); re-run "no work to do" (scratch/rv3/build-cuda.log) |
| HIP -fsyntax-only gfx1201, the tool's own entry_command on the up-to-date 762-entry database (new paths present, old absent): every database entry of the branch's changed C-family files - the five moved TUs x {strata, host} + qfn_engine.cpp x 2 + generate.cpp x 1 | 13/13 rc 0 (scratch/rv3/hip-changed.log). The two changed headers have no entry of their own (headers are not compile entries) - parsed through those TUs' includes. Files with no HIP part, said so per the brief: stage_serve.cpp (deleted; no entry), registry_test.cpp (unchanged; no entry - the configure runs the tests off), the CMake/Python/CSV/Markdown files (not C-family). The 668-file sweep stays stopped - the integration's |
| Top ctest (the plan's named gate), at HEAD | 291/291 pass, 894 s (scratch/rv3/ctest.log) |
| engines/qfn standalone, one at a time: registry_test / watchdog_test / park_stage0_device_test / qfn_lookup_test / qfn_faults_test | all OK (park 45 checks; scratch/rv3/qfn-*.log) |
| mem_planner_test (the plan's figures) | test #133, pass, inside the 291/291; the fixtures untouched by the diff |
| tools/check_env_ban.py | rc 1 on exactly the one pre-existing base site (tools/gate/small_ram.py:677 SAGUARO_IK2_SLOT_DIR; small_ram.py untouched by the branch); the 20 moved pairs re-paired, none new, none stale (scratch/rv3/check_env_ban.log) |
| tools/gen_settings_doc.py --check / tools/gen_env_switch_table.py --check | rc 0 / rc 0 |
| tools/names_check.py --check | 63 pre-existing problems (the tool's own count), none a moved read (scratch/rv3/names_check.log) |
| Byte-identity: comment-stripped diff of all five moved TUs against the base | identical bodies - every changed line is a comment (scratch/rv3/moved-tu-diff.log) |

## Plan conformance

| PLAN item | Status | Evidence |
|---|---|---|
| 1. Audit every file S5 names (host/strata/driver/tests; CUDA/HIP/Metal/Windows), listed in the report | done (50274142d3) | REPORT section 1: all fourteen S5 files - the six moved/deleted and the eight that stay - with users and platforms |
| 2. The host takes the shared parts; the engine's file leaves saguaro-model's inputs; strata-only files stay in strata's sources alone | done per the plan's rule 9 - F2 stands (the manager's merge call) | Rule 9's form met: the largest delete-able part delivered (716 lines + the dead TU), exact dependencies per caller (REPORT section 3), the remainder disclosed (OQ2/OQ5); the full form's remainder needs shared seats the map does not scope and MAP D8 scopes to S2/S3/S7/S8 - a scope decision, not coder-fixable here; every blocking fact re-verified true by the reviewer; PORTS.md:5 read - the -716 is relocation |
| 3. Same numbers (work/offload/pinned bytes, slots, context) before and after, side by side in the report | done (50274142d3) | REPORT section 2; mem_planner_test (test #133) pass inside the reviewer's ctest 291/291; the fixtures untouched by the diff |
| 4. CPU build + ctest; CUDA build of saguaro-model and the old program (arch 75); HIP syntax of every changed file; tools/check_env_ban.py; settings docs regenerated; no GPU of any kind | done | Reviewer re-ran all of it at HEAD (table above); the two CI-tool regressions the prior reviews caught (F1, F5) are fixed and re-verified |
| Rule 8: deletion in the same commit as the replacement; no wrapper; no second copy; the old program still builds and runs | done (87e0f4d40e) | One commit moves and deletes together; one TU per file (old paths gone - verified); strata relinked rc 0 with fresh compiles of every changed TU; "still runs" is a card run - owed, disclosed (REPORT section 6) |
| Rule 9: exact dependency + the largest part that deletes code | done (50274142d3) | REPORT section 3 names each remaining caller and the seat each lacks; OQ5 names the -2,375 remainder to S2/S3/S7/S8 |
| REPORT contents: old lines before/after (ninja -t inputs saguaro-model), what stayed and why, card runs owed | done (50274142d3; F3/F4/F6 nits fixed) | Section 5; section 3; section 6 |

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
668-file sweep was not run (the integration's). Relative paths only; scratch/rv3-* for every log; no cd out, no
git stash, no pkill -f/pgrep -f; no sub-agents; test modules run one at a time; REVIEW-RESULT.md the only file
written and committed; nothing pushed (the manager's job).