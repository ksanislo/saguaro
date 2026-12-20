# REPORT-int-14o - the 1.4 integration after int-14n: the six passed reviews, the plan's checks

Base: saguaro/q1-int-14n's newest tip 5d6c5fccc (the test-race fix; the saguaro remote's int-14n was one
commit behind at b782e8616 - the fix commit is on the remote's q1-gate-longctx-capacity-14 line). Branch
saguaro/q1-int-14o started there; six --no-ff merges in the plan's order; the plan's checks run CPU-only.
The plan's final step - the branch's push to saguaro/q1-int-14o - is the one thing this run could not
complete: the run environment denies every git push command (BLOCKED.md records it). The branch is
complete and ready locally; the manager pushes it.

## The six merges

Provenance first, because it shaped every merge: the plan says "each branch from the saguaro remote", but
a direct `git ls-remote saguaro` (286 heads, the authoritative answer) carries only ONE of the six -
saguaro/q1-env-reads-1313-settings (b95d573cb). The other five are not on the remote under the plan's
names; they exist as local branches of this repository (checked out in sibling worktrees), each tip
carrying its passed review's REVIEW-RESULT commit. The task brief's "everything you need is in the
worktree (git history included)" covers them, so the merges ran from the local refs rather than stopping
on a provenance detail - the content is verifiably the reviewed branches (names, review verdicts, the
plan's own conflict preview matching the tree). The first branch needed one step more:
q1-port-cuda-batch-penalties-14 exists under no ref anywhere; its content is the local branch
saguaro/q1-batch-logit-bias's top four commits (dcc8182b8 the port, 12b22d827 the tests, 1c0a75fca the
report, a6f495dc4 the review - every commit message prefixed "port-cuda-batch-penalties-14:", the review
verdict MERGE-WITH-NITS on top, the worktree folder named after the branch). It was materialized locally
under the plan's name at a6f495dc4 and merged from there. If the manager meant different branches, the
fix is to re-point the six merge parents - nothing here depends on the local refs beyond what the
commits' own messages and reviews carry.

plans/q1/CARD-BATCHES.md (the plan's review reference, lines 12-20) is in no worktree file and no fetched
ref; the passed-review verdicts were taken from each branch's own committed evidence instead (below).

1. 505c4fba2  Merge branch 'saguaro/q1-port-cuda-batch-penalties-14' (a6f495dc4) - the branch's code is
   already in the base: 7f12a5bb2 merged the batch-logit-bias line into q1-int-14l carrying dcc8182b8 /
   12b22d827 / 1c0a75fca (the merge-base with the branch is 1c0a75fca), so the only new content was the
   review commit a6f495dc4's REVIEW-RESULT.md (MERGE-WITH-NITS). The review is branch task paper: dropped
   from the merge per the plan (modify/delete conflict against HEAD's deletion resolved to deleted). The
   merge commit's tree equals the base's - the step records the plan's first merge, nothing else.
2. 628a70b41  Merge branch 'saguaro/q1-pool-tests-under-load' (4141e5751) - pool_cores_test's membership
   check under the NUMA split, pool_tasks_test's split-off one-node reference, the ctest timeout
   180 -> 1800; papers dropped (REPORT-pool-tests-under-load.md, REVIEW-RESULT.md - MERGE-WITH-NITS).
3. 243432f19  Merge branch 'saguaro/q1-p4-split-map-4' (86d405108) - the fourth map pass's survey and its
   review (MERGE), no code; papers dropped (REPORT-p4-split-map-4.md, REVIEW-RESULT.md).
4. caa02f407  Merge branch 'saguaro/q1-p3-exit-l1-tests' (f2abc7e48) - the P3 exit's two
   DESIGN-metal-unify 4 L1 cases on gpu::fake's unified pool (unified_drain_test's
   regrow-to-target-on-one-conversation-end, idle-parks-before-arena) + the spec.lock MEM-14 pin; papers
   dropped (REPORT-p3-exit-l1-tests.md, REVIEW-RESULT.md - MERGE-WITH-NITS).
5. 1ac88d8c9  Merge branch 'saguaro/q1-p3-refusals-row6' (48a9fd807) - the four memory finish-word sites
   become holds and retries (kHold, BWAIT heartbeats), the driver's stray ram/vram branches go, the wiring
   pins follow; papers dropped (REPORT-p3-refusals-row6.md, REVIEW-RESULT.md - MERGE-WITH-NITS). One
   conflict - see the calls below.
6. 263eedac8  Merge branch 'saguaro/q1-env-reads-1313-settings' (b95d573cb) - the six 1.3.12/1.3.13 env
   reads become settings.toml keys (dirty_cap_mb / qsa_beside / gdn_p40 / prefill_mmq_skip /
   sm61_dense_mmq / sm61_dense_mmq_skip) with the reader's old-form shim; the ledgers, schema pins, tests
   and docs follow. Papers dropped (BLOCKED.md - the branch's own "not pushed" note, stale: the branch is
   on the remote - and REPORT-env-reads-1313-settings.md). The plan's one branch that was on the
   saguaro remote; merged from the remote's ref.

Every merge commit carries the branch's name in the house "Merge branch 'X' into saguaro/q1-int-14o"
form, named paths only, no attribution trailers.

## The conflict calls (the plan's "say each call")

1. p3-refusals-row6 vs the base's BDONE handling (serve/qfn_engine.py, the slot reader's held-read drop):
   HEAD (xtalk 739ef0234, carried by int-14m/14n) had hardened the driver's `elif f[3:4] == ["vram"]`
   branch to `and mine`; the branch removed the branch outright (the engine's vram/ram ends are gone - it
   holds and retries). The branch side was taken, per the plan's standing call (D-041: over-allocation
   warns and goes on; refuse only where the alternative is a crash) and the merged tree's own facts: the
   merged generate.cpp's slot_end words are cancel / nonfinite / stop / length only (the fin variables at
   generate.cpp:19076 and :19203, the nonfinite sites :19018/:19188 - no vram/ram emission remains), so
   HEAD's branch could never fire. Both intents survive: D-041's warn-and-go-on is the engine's merged
   behaviour (BWAIT heartbeats, holds and retries), and xtalk's ownership fix stands where a word can
   still arrive - the nonfinite branch keeps HEAD's `if mine` (auto-merged), and the branch's tail-capture
   hunk (`in (["nonfinite"], ["vram"])` -> `== ["nonfinite"]`) merged clean. The code matches the
   reviewed branch verbatim; the call is recorded here and in the merge commit's message.
2. port-cuda-batch-penalties-14's REVIEW-RESULT.md modify/delete conflict (merge 1): HEAD deleted the
   root task papers (int-14m 81d23df45 dropped 28 of them); the branch modified its review's copy. The
   plan's rule (task papers git rm --cached in the merge) decides: deleted. Same shape resolved without
   comment in merges 2-6.

No other conflict occurred in the six merges.

## The plan's checks (all CPU-only, one at a time, nice; logs under scratch/logs/)

Host: 40-core 2-socket Intel Xeon E5-2660 v2 (Ivy Bridge, AVX1-only, 2 NUMA nodes - the pool-tests branch's
own box), loadavg 29-64 from the other tenants throughout the run; the NVIDIA cards present but never
touched.

1. CUDA sm_75 ninja - rc 0. The setup's own configure line (tools/build.py --print: -G Ninja,
   -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc (13.1.115), -DCMAKE_CUDA_ARCHITECTURES=75,
   -DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON -DSAGUARO_QFN=ON, ggml at the pin via
   /data/llm/toolchains/llama.cpp-3cf03257 - the plan-named toolchain, passed as the build's --llama-dir),
   plus -DMAYA_BUILD_TESTS=ON over build.py's OFF so the plan's CPU ctest had the top-level suite too.
   nice -n 10, -j 16: 249 targets, qfn/saguaro-qfn linked (117,741,008 bytes), 0 errors. The 10 warnings
   are all pre-existing code outside every merged hunk (verify.cpp:1478/:1485/:4229 unused variables in
   the side-mixer/raise_flag paths - the merged env-reads hunk is at :2208; layer.cpp x5;
   conversation_file.cpp x2). The binary was built and never run (no GPU work here).
   The test programs: 490 test binaries built (the 1206-target first build graph, 0 errors, plus the two
   models' describe binaries - nemochonk_describe, glimmer_describe - built by name when the first
   target-list extraction missed them: the loader_py tests name the binary in a later argument).
2. CPU ctest - 370 of 372 passed (99%), serial, the cards hidden (CUDA_VISIBLE_DEVICES=), TMPDIR under
   scratch/. 521 entries registered in the tree (372 CPU by ldd classification - 360 binaries + 12 script
   tests, 149 GPU-linked left to the manager, 0 missing). The two failures are both environmental and
   neither is the merge's:
   - ggml_tq_overlay (Failed): the known CMake 3.31.6 script-mode error - "CONFIGURE_DEPENDS is invalid
     for script and find package modes" at engines/qfn/cmake/strata_ggml_tq_overlay.cmake:73 (the test
     runs /usr/bin/cmake -P); the same failure every recent record names (the port review, int-1312e).
   - mm3_lane_test (ILLEGAL): SIGILL in 0.02 s - the test is compiled -mavx2 -mfma -mf16c unconditionally
     (CMakeLists.txt:1812, since 45bc0a93a 2026-10-26) and this E5-2660 v2 has no AVX2 (the binary carries
     269k ymm/zmm instructions, /proc/cpuinfo has no avx2). Pre-existing, untouched by the merge (the diff
     touches no mm3 source); it surfaces only because this run built the whole top-level suite
     (MAYA_BUILD_TESTS=ON) - the earlier reviews' builds (build.py's MAYA_BUILD_TESTS=OFF) never had it.
   The plan's "known: pool_tasks/pool_cores - pool-tests-under-load may fix them: say" - SAY: fixed, both
   pass on this box. pool_tasks_test Passed 687.19 s (inside the branch's new 1800 s bound; the old 180 s
   would have killed it at ~3 min) and pool_cores_test Passed 0.03 s (the membership check live: 2 NUMA
   nodes, the interleaved worker cores verified as topology members). platform_memory_test Passed (the
   baseline's mlock failure does not reproduce here). ple_reader_selftest Passed serially - it flaked once
   under -j 4 (the keep-alive timing checks at ple_reader_test.cpp:621/:633, "6 reads in 300 ms at a 20 ms
   period") and passes alone (18.24 s): the load flake the port review's ledger already recorded (O2).
   Disclosures: the first -j 4 run (342/372) carried 25 "Subprocess aborted" failures that were the
   runner's own bug - a relative TMPDIR=scratch that the tests' working directories (the build folders)
   had no scratch/ under (std::filesystem::temp_directory_path throws: "No such file or directory [scratch]");
   pool_tasks_test was among them and had run to completion (863 s, every section passing) before aborting
   in teardown on it. Fixed by creating scratch/ under the build directories (inside the worktree) and
   re-running: every one of the 25 passes, the two loader_py tests pass once the models' describe binaries
   are built (they were missed by the first target-list extraction - the loader tests name the binary in a
   later argument), and the definitive serial run above is clean. The final tally counts each test's best
   verified run; no test was weakened or skipped.
3. HIP syntax check - rc 0 clean: the plan-named command as the brief writes it (python3
   tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
   --arch gfx1201 -j 16, under nice): "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for
   gfx1201", 0 FAIL - the same 101/82 shape the p3-refusals-row6 review re-ran first-hand. (The branch
   coders' "unrunnable here" notes predate this box's rocm-7.1-syntax toolchain; it runs.)
4. check_non_linux - rc 0: "33 of 33 source(s) checked (the Linux and non-Linux worlds compile and define
   the same strata:: symbols)"; backend definitions 642 declared / 564 called / all defined in every
   backend. The two SKIPs are pre-existing and outside every merged hunk: pool.cpp (compiles as it lands
   but not in this box's Mac-approximation world - a platform header declares nothing for it there; the
   qfn-metal CI job compiles it with the real SDK) and generate.cpp (its settings_file.hpp ->
   strata_fmt/sf_json.h include chain - both lines present at the base 5d6c5fccc - has no include-path
   seat in that world). Same shape int-14i's review recorded ("rc 0 33/33 with the two documented SKIPs").
5. check_env_ban - rc 0: "3126 reads, all in the allowlist (2275 pairs)" (the env-reads branch took six
   pairs off; int-14n added one - 2275 from 3126 is the merged tree's shape).
6. The five gen_* --check - all rc 0: gen_env_switch_table, gen_kernel_registry, gen_region_map (every
   anchor resolves - the R27 main anchor now at generate.cpp:2776 after the merges moved it),
   gen_settings_doc (the env-reads branch's regenerated table stands), gen_tuning_table.
7. serve suite - rc 0: Ran 2527 tests, OK (skipped=24), zero FAIL/ERROR in 958.9 s (the tree's growth
   since the last records: int-14i's review ran 2458 OK skipped=24, the port review's smaller base 2074 -
   the skip count 24 matches every record). Run as the house pattern: unittest discover -s serve -p
   "test_*.py" -t . on the venv python, against the 0-symbol NVML stub (scratch/nvml-stub - verified ELF,
   every nvml API symbol missing, _open_nvml loads it), the cards hidden (CUDA_VISIBLE_DEVICES=), TMPDIR
   under scratch/.
8. tools suite - tools/run_tests.py on the venv python (the sanctioned runner): 3962 tests in 950.4 s -
   3872 ok, 85 skipped, 5 failed. The five:
   - test_rename_upstream RealTree x2 (test_check_passes_over_the_worktree,
     test_internal_tool_check_passes_over_the_worktree) - the plan's known failures, exactly.
    - test_setup_tui.Screen x2 (the ctrl-c pair) and test_p40_sweep_disk's ctrl-c trap - the house-recorded
      load-flake classes (int-1312e's ledger names all three), on this box under load; re-run one
     at a time they pass (3 tests, 6.5 s, OK), so load flakes, not regressions. test_setup_ling's sha256
     cache flake did not appear this run.
   test_repo_tidy passes (0 tracked task papers at the run - the report was committed after the suite,
   open question 5). The 85 skips are environment gates, as the house records' skip counts always were
   (int-14i's review F4: "the tools skip count 40 vs the report's 51 (environment)"): verified for the
   four gated modules run one at a time - test_iq_pack, test_ds4_ref_gguf, test_inkling2v_patch skip on
   the absent third_party/llama.cpp (its gguf-py / tools/mtmd, which tools/_paths.py looks for) and
   test_alloc_recovery skips on no installed model (no maya-*.json in this worktree - its GPU gate behind
   it never engages; the tree's build carries no third_party/llama.cpp and the build's --llama-dir pointed
   at the plan-named toolchain instead). The rest are the suite's standing optional-dependency and
   platform gates on this box.

No card time was taken: no GPU test binary run, the engine binary built and never executed, no
nvidia-smi or NVML load (the serve suite ran against a 0-symbol NVML stub - scratch/nvml-stub, verified
ELF with every nvml API symbol missing - with the cards hidden via CUDA_VISIBLE_DEVICES=).

## GPU / card work left to the manager (none run here)

- The 149 GPU-linked ctest entries (scratch/logs/gpu-tests.txt) from this tree's build - the ldd pass left
  the sampler/parity families (the port branch's review's eight named parity tests are of this kind), the
  qsa/gemm/gdn/iq parity tests and p40_gdn_step_test (its env-reads arms) GPU-linked, and the engine
  binary itself (saguaro-qfn linked, never run) is the first thing a card box owes.
- The port branch's review's owed list: the mangonel greedy byte-identity and looping-prompt A/B, the
  Metal build, an unstubbed serve run if wanted.
- p3-refusals-row6's card checks: CB2 per hold site, the pace/launch-clear under pressure, the re-run's
  row-idempotence, the BWAIT -1 heartbeat (the report's GPU-owed section stands).
- env-reads-1313-settings' card list: the full engine build on a card box, p40_gdn_step_test's arms, the
  sm61/HIP MMQ's KL arms, qsa_beside's 0/2 arms, dirty_cap_mb's pacing, one start with a legacy name set
  to see the shim's notice line, the Metal/Windows builds with the edited headers.
- p3-exit-l1-tests' L3 items: GM/G1/G3/G4 + GS per host, the Mac's MU-1 reconcile, arena-regrow scenario
  and MU-3 pressure test, the macOS CI run of the Mac L1 cases.
- pool-tests-under-load: the VBMI-gated interleaved section stays owed to a VBMI machine.
- The card_checks (tools/card_tests/) and the release hardware round stay the manager's.

## Open questions for the manager

1. The branch provenance (above): five of the six were merged from local refs because the saguaro remote
   does not carry them under the plan's names. If the intended branches differ, re-point the merge
   parents; the commits' messages and reviews are the evidence used here.
2. mm3_lane_test's unconditional -mavx2 (CMakeLists.txt:1812) breaks every top-level-suite run on an
   AVX1-only box - gate it on a runtime/compiler probe or the MAYA_PORTABLE detection, or record the box
   as excluded, the manager's call.
3. ple_reader_selftest's keep-alive timing checks (ple_reader_test.cpp:621/:633) flake under parallel
   load on this box (port review O2, now twice recorded) - the manager's coverage call on sizing or
   serializing them.
4. Carried branch nits, unchanged: refusals-row6 N1 (the stale slot_yarn doc comment at
   generate.cpp:18683-18685) and N3 (the BWAIT -1 tail - pause_waiting[-1] never popped, the line
   misroutes on a --batch engine - riding the report's open question 1, the manager's protocol call);
   pool-tests-under-load N3 (the 1800 s sizing vs the smaller-workload alternative); p3-exit-l1-tests'
   PERF-7a spec.lock gap; the port review's F3/N2 (slot_hist_ not cleared on CUDA after use - safe by the
   traced readers, the copy option the manager's call).
5. The report itself: committed per the task message with git add -f past the shared info/exclude (the
   house pattern for the integration reports, int-1312e's disclosed deviation). It is the tree's only
   tracked task paper - test_repo_tidy would name it if run after this commit; the tools suite was run
   before the commit so its failure set is the plan's. The rc-final untracking stays the manager's call.
6. env-reads-1313-settings' branch tip is a BLOCKED commit ("not pushed to any remote ... the manager
   must push and merge it") - stale on both counts now (the branch is on the remote at b95d573cb; this
   merge is the merge). Its REVIEW-RESULT.md is not committed on the branch (the plan lists it passed;
   the BLOCKED commit's text carries the "complete, correct and fully verified" verdict).

## Run discipline

CPU only throughout: no GPU test binary run, no engine run, no nvidia-smi run as a command, no NVML load
(the serve suite's stub; the cards hidden via CUDA_VISIBLE_DEVICES= in the ctest and serve runs). One
disclosure: the tools suite's own GPU-gate probe (test_alloc_recovery's import-time gpu_present()) invoked
nvidia-smi once - it died at once without reaching a driver (this box's loader cache carries no
libnvidia-ml: nvidia-smi dlopens it and the ldconfig lookup finds no NVIDIA library), and the test was
skipped by its model-config gate regardless. The worktree only, plus the two plan-named toolchain paths
passed as arguments to the plan-named tools (the build's --llama-dir, the HIP check's --rocm/--ggml);
scratch/ for every log and temp file (including the build tree, scratch/build-t4); named-path commits, no
git add -A; no attribution lines; no sub-agents; no questions asked; no git stash, no pkill -f/pgrep -f;
relative paths only except the sanctioned venv python and the plan-named toolchain arguments.