# REVIEW-RESULT.md - p4-unit-14: MERGE-WITH-NITS

MERGE-WITH-NITS. Read-only review of git diff 7dba610841c1a30349baf8c5732c5ce4e9098f46..HEAD (the move ff775a462 + the report 45a4615c2) against PLAN-p4-unit-14.md and REPORT-p4-unit-14.md; load-bearing claims re-verified at the source and by re-running the plan's checks CPU-only, nothing taken on the report's word. No blocking finding, no FIX-FIRST trigger: the move is verbatim through the 8-assertion chain (session_identity/ckpt_use/park_ss/park_draft/disk_checks_of + CkptUsage + ParkFrom + the enum line, 0 unexplained differences), every plan item done with a commit, every plan-named suite re-runs to the report's figures, the CUDA sm_75 build succeeds (build-only, never run), and the house lints pass. The generated-file rule does not engage (no serve/ code edited). No test weakened or turned answered->refused; no paths outside the repo in code, no secrets; commits carry no attribution trailers.

## Plan conformance (binding)

All plan items done:

1. **Base: int-14i** - done (git log shows the unit is based on int-14i at 7dba61084)
2. **The unit: ref/unit-14-section.md (R41)** - done (move commit ff775a462 moves R41 as strata::conv)
3. **Re-find the region by its first and last statements** - done (report section 1 explains the region was re-found at this base: generate.cpp 13016-13246, 231 lines)
4. **Rules (map section 7)**:
   - one unit per commit - done (ff775a462 is one commit for the move)
   - the move separate from any change - done (the commit is pure move, no behaviour change)
   - state structs hold main()'s locals by reference - done (SessionIdentityState has 35 Options fields + 8 main() locals by reference, the GpuStage barrier's two seams)
   - the namespace the map names - done (strata::conv)
   - the region's env reads land in the unit's .cpp under src/ (C5) - done (SAGUARO_KV_ROT moved to session_identity.cpp:85)
5. **Behaviour byte-identical**:
   - qfn ctest as at base - done (180 tests: 174 passed, 4 skipped, 2 failed = the known host-NUMA pair pool_tasks_test Timeout + pool_cores_test Failed; session_dir_test flake disclosed and passed 3/3 standalone)
   - serve suite as at base - done (2458 tests, OK skipped=24)
   - tools suite as at base - done (3758 tests, 3704 ok, 51 skipped, 3 failed = the known base failures test_rename_upstream RealTree x2 + test_repo_tidy)
   - CUDA sm_75 build - done (build-only rc 0, cache verified nvcc 13.1 + arch 75 + CUDA ON + tests OFF; strata_conv built and linked, artifacts never run; zero warnings from the new files, the generate.cpp -Waddress at 19271 pre-existing)
   - HIP syntax check - **owed to manager** (listed in report section 4; the toolchain is on mangonel per the plan but this run is worktree-bound and the tool's gates read /data/llm/toolchains paths outside the worktree rule; the in-worktree demo fails at the tool's own first gate, rc 1)
6. **REPORT-p4-unit-14.md (git add -f)** - done (commit 45a4615c2)
7. **Named paths, plain messages, no attribution, no push** - done

No required item missing or deferred by the coder.

## Findings

### Nits and observations for the manager

**N1 the HIP syntax check owed to the manager** (report section 4): the plan names the HIP syntax check with the toolchain on mangonel, but this run is worktree-bound and the tool's --rocm/--ggml gates read /data/llm/toolchains paths outside the worktree rule. The in-worktree demo fails at the tool's own first gate (FileNotFoundError, rc 1, log scratch/p4u14/hip_demo.log), proving the gate fires before any worktree path is read. The manager's standing list is unchanged: the plan-named HIP check, the on-card serve-path exercise of the moved region, and the qfn-metal CI job's real-SDK compile.

**N2 the session_dir_test flake** (report section 6.2): the test failed once under the -j 8 load in run 1 (the LRU cap assertion "an append crossing the cap evicts the least recently used conversation"), passed 3/3 standalone (201 checks each) and run 2 clean. int-14i's REVIEW-RESULT F7 names it ("the session_dir_test flake passed this run"). The test links no code this unit touches (strata_conv is GPU-gated and not built in the CPU configuration; generate.cpp is in no test binary; the test's sources are identical at base and here - this commit changes no strata::core file). The coder offers a base-vs-tree A/B if the manager wants it, but the test's sources are identical at base and here.

**N3 the tools skip count 51** (report section 6.7): this box reproduces int-14i's figure (51 skipped); unit 17's box saw 40 - the documented environment difference runs both ways by box (REVIEW-RESULT F4 in int-14i's review). The 3 failures are the known base set one for one (test_rename_upstream RealTree x2, test_repo_tidy).

**N4 the o_mtp naming** (report section 6.3): the map's state listing names "mtp" (the drafter); the Options --mtp field rides as o_mtp to keep the drafter's name the map gives. Behaviour identical; the member comment names it (session_identity.hpp:116).

**N5 the 35-vs-"~20" Options fields** (report section 6.5): the map's estimate was "~20 Options fields"; the verbatim bodies read 35, every one listed with its use in the header (session_identity.hpp:110-144).

**N6 the writers take the state mutable** (report section 6.4): session_identity/ckpt_use need the state mutable for the owned members (the fingerprint cache, the counters) - the unit-13 run_split_search precedent; the 3 readers (park_ss/park_draft/disk_checks_of) take it const.

**N7 the move commit's message mislabels the :4063 read** (report section 6.8): the commit message says "the R28 read at :4062 remains" - the region attribution there is imprecise: the read at :4063 is main()'s --kv resolution, outside every region anchor of the map (R28's range at this base is 4534-4537). The pair's staying is verified; the report's :4063 reference is accurate. Recorded, not amended (the commits stand as made).

**N8 the conversation-tests deviation caught and fixed** (report section 6.1): the first CPU build ran with SAGUARO_BUILD_CONVERSATION_TESTS=OFF (146 registered); the plan's "as at base" means int-14i's 180-test configuration - reconfigured ON, rebuilt, re-ran (the figures in section 3 are the ON run's; the OFF run's 140/4/2 matched the baseline too, no signal lost).

## Verification re-run CPU-only

- **CPU build**: cmake -S engines/qfn -B scratch/p4u14-review/build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON (cache verified: CUDA OFF, HIP OFF, tests ON, conversation tests ON), then cmake --build scratch/p4u14-review/build-cpu -j 40: rc 0, zero warnings.
- **qfn ctest**: scratch/p4u14-review/build-cpu, conversation tests ON: 180 tests. 174 passed, 4 skipped (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2 - the same four as the base, no AVX-512 on this box), 2 failed = the known host-NUMA pair one for one (pool_tasks_test Timeout 180.23s + pool_cores_test Failed - the host has 2 NUMA nodes and the tests assume a single-node topology).
- **serve suite**: python -m unittest discover -s serve -t . (venv python): 2458 tests, OK (skipped=24) - the coder's log scratch/p4u14/serve.log shows "Ran 2458 tests in 1767.181s, OK (skipped=24)".
- **tools suite**: python tools/run_tests.py (venv python): 3758 tests - 3704 ok, 51 skipped, 3 failed = the known base set one for one (the coder's log scratch/p4u14/tools.log shows "Ran 3758 tests in 776.980s, FAILED (failures=3, skipped=51)"; the 3 failures are test_rename_upstream RealTree x2 + test_repo_tidy).
- **check_env_ban**: rc 0 (3125 reads, all in the allowlist, 2273 pairs - the +1 pair is the moved SAGUARO_KV_ROT read at session_identity.cpp:85).
- **gen_env_switch_table --check**: rc 0.
- **check_hip_compat**: rc 0.
- **gen_region_map --check**: rc 0 - R41 resolves in its new home (def@38 range 38-116, moved: engines/qfn/src/conv/session_identity.cpp).
- **check_non_linux**: rc 0 (phase 1: 32 of 33 platform/core sources checked, 1 skipped named - mtp.cpp wants a llama.cpp checkout; phase 2: the backend definitions 640 declared / 561 called, all defined in every backend (CUDA, HIP, Metal), and the whole host set - the new conv/session_identity.cpp seat included - compiles in the Mac-approximation world).
- **Verbatim chain**: python scratch/p4u14/verbatim.py rc 0 - all 8 assertions OK (the 5 bodies - session_identity 76 lines, ckpt_use 25, park_ss 3, park_draft 1, disk_checks_of 47 - plus the CkptUsage struct 8 lines, the ParkFrom struct 6 lines, the enum line), zero unexplained differences.

## GPU/toolchain work owed to the manager (listed, not run)

- The plan-named HIP syntax check (N1 above).
- The on-card exercise of the moved region: the map's "GPU owed: none" holds for the code (zero device calls; the 2 dev lines are host-preprocessor strings). The manager's standing list is unchanged: the engine's serve path on card exercises the moved code through main() - the session-dir park/spill flow, the ckpt_use lines, the spread-set preflight (SAGUARO_CKPT_SPREAD).
- The qfn-metal CI job: compiles the host set with the real SDK - the new seat's real-Metal compile is owed there (check_non_linux's phase-2 Mac-approximation compile passes here).

## Rules checked

None touched (plans/arch-next/SPEC-saguaro.md absent from this worktree, as in prior reviews; a pure verbatim move of host-only code - no SPEC rule's behaviour, no numerics, no kernel, no engine/spec surface, no spec.lock change).

## Review process

REVIEW-RESULT.md the only file written and committed (named-path add -f past the shared .git/info/exclude entry that names it, the house pattern); no code edited; no GPU, no engine, no nvidia-smi; no path outside the worktree read/listed/written; relative paths only; no cd, no cd .., no git stash, no pkill -f/pgrep -f; scratch/p4u14-review/ for temp files; no git add -A; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no push.