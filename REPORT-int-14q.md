# REPORT-int-14q - the 1.4 integration after int-14o: eight reviewed branches + rel/140-beta14 (int-14p)

Base: saguaro/q1-int-14o (44f97cb49). Branch saguaro/q1-int-14q, worktree /data/llm/saguaro-q1-int-14q.
Every merge is --no-ff, from the saguaro remote's ref, named paths only, no push (the manager pushes).
Task papers (REPORT-*, REVIEW-RESULT, REVIEW-BRIEF, FIX-REPORT, BLOCKED, PLAN-*) were git rm --cached in each
merge commit; `git ls-files` carries none at the root (REPORT-int-14o.md, tracked in the base, dropped by 079e4865d;
this report is the one tracked paper, committed last).

## The merges (first-parent order)

1. 3a5431f3a  saguaro/q1-p6-names-classify (78ceac1f6). Papers dropped. Nit 1 folded (names_scan.py's docstring
   now says the KEEP suffixes are checked after the DEBUG tokens - the code's order). No conflicts.
2. 692d198fe  saguaro/q1-p6-delete-names (055799995). Papers dropped (FIX-REPORT, REPORT).
   Conflicts:
   - config/env_reads_allow.txt: both pairs kept (HEAD's tools/p3_exit.py SAGUARO_CLOCK_CMD, the branch's
     tools/names_scan.py SAGUARO_X).
   - docs/GLM-KDA-GRAPHS.md (modify/delete): deleted - the branch drops it under the plan's Follow-up 5 (its
     review's FIX-FIRST 2); HEAD's change was attribution prose only, and no link to it is left.
   The review's manager decision folded: SAGUARO_OFFLINE stays dropped (Ken 12-17), so serve/qfn_engine.py's
   ImportError-fallback write of it is deleted too (the file says it is hand-maintained). names_scan.py's ledger
   and the CSV row now say both writes are gone.
3. 8f461d24b  saguaro/q1-gate-wait-cards-empty (974eb9c3b). Nit 1 folded (test_cards.py trailing newline).
   Conflicts: tools/release_gate.py _prod_wrap and tools/p3_exit.py _wrap - both sides kept. HEAD keeps
   _hold_block(host, a), the /tmp leftover scan and _save_room_block (gate-tool-fixes). The branch adds
   _paul_recheck(beta) and _cards_wait_block(host, beta) before _vram_block (the order its tests pin). The
   docstring covers both. test_release_gate, test_p3_exit and gate.test_cards pass.
4. e361e527a  saguaro/q1-hang-2111-stall-followups (c625128db), steps 1-2 only; step 3 was deferred by its coder.
   Papers dropped (BLOCKED, FIX-REPORT, REVIEW-RESULT). host_give_wait.hpp's comment pointed at BLOCKED.md, which
   does not land. It now says what that note said (the 12-19 re-pin was cross-slot) and names kv_host_growth.hpp.
   No conflicts.
5. 0762fdddf  saguaro/q1-g3-compare-parallel (f73fa72c1). The branch also brings main's beta.11-13 commits
   (VERSION -> 1.4.0-beta.13 at that point, the Metal stub fix, the AMD link fix, the telemetry fixes). Paper
   dropped. Nit N1 folded (the solo --bench reuses cfg_places). No conflicts.
6. 2421e06ad  saguaro/q1-metal-stub-sig-check (404d67254). Papers dropped. Its two nits are follow-ups, not
   one-liners, so they were not folded. No conflicts.
7. 261ebe360  saguaro/q1-metal-decode-slowdown (ead0855aa): the SAGUARO_METAL_UNIFIED_DRAIN switch. Paper dropped.
   The nits are observations; the fix itself is q1-mac-mu-fixes (it arrives with beta.14 below). No conflicts.
8. 03e455909  saguaro/q1-sm61-q5k-q6k-experts (6cb6cc5db). Review MERGE, no papers in the branch. No conflicts.
9. e2de39a9a  saguaro/rel/140-beta14 (713c1b294 = tag v1.4.0-beta.14). It contains saguaro/q1-int-14p (adea18068),
   v1.4.0-beta.13's AMD strata_exec link and telemetry fixes, and VERSION/CHANGELOG 1.4.0-beta.14. It was merged
   in place of int-14p alone, as the manager asked.
   Conflicts:
   - CHANGELOG.md: both blocks kept. beta.14's "Fixed since beta.13" stays as released. The sm61 branch's P40
     grouped-kernel entry sits above it, relabelled "Changed since beta.14" because it is not in beta.14.
     VERSION merged clean as 1.4.0-beta.14 (the manager bumps it).
   - engines/qfn/src/program/generate.cpp (Metal arm): beta.14's mac-mu-fixes rework of the unified arena is
     taken as is (udrain declared there, uregrow_limit, the drain made beside foreign_unified_tick).
     metal-decode-slowdown's SAGUARO_METAL_UNIFIED_DRAIN=0 gate is kept on both halves: the arena/Broker block
     and the drain's creation are now `if (unified_drain_on)`, and foreign_unified_tick already returns on a
     null udrain. So 0 still means no unified drain and no Mac sampler. Metal-arm `-fsyntax-only` rc 0.

## Fixes after the merges (each names the merge it repairs)

- f579071e9  check_env_ban: allowlist layer.cpp's SAGUARO_KV_HOST_PIN_STEP_MIB (hang-2111). The branch
  regenerated env_switches.py but not the allowlist, so its own tree failed the ban. The read is allowlisted like
  the other reviewed A/B switches. The --write order also sorts the p6 merge's two pairs. A settings.toml key for
  it is the manager's call.
- 4569c8cee  check_non_linux phase 3 (metal-stub-sig-check x beta.14). MU-5 dropped stream.cpp's
  <sys/sysctl.h>, so stream.cpp no longer SKIPped on the missing header and failed on Darwin-only libc names.
  F_NOCACHE / F_RDAHEAD / MINCORE_INCORE are now defined in the stub world with Darwin values. A source whose only
  errors are mincore's char* vector SKIPs, named in the output. The rest of stream.cpp is now checked, and a real
  declaration/definition mismatch still FAILs. tools.test_check_non_linux OK.
- a03c6910c  tools/test_hang_2111_grow_beats.py (from beta.14, interacting with hang-2111): the pin follows the
  bounded give-back's `host_unpin_locked(p, pin_pages);`. The beat-after-unpin intent is unchanged.
- 267276d2b  tools/test_repeatable_switches.py: SAGUARO_KV_HOST_PIN_STEP_MIB and SAGUARO_METAL_UNIFIED_DRAIN are
  classified NEUTRAL (they change timing and memory, not numerics).
- 42577d261  tools/saguaro/rename_rules.py (p6-names-classify). tools/names_scan.py and config/names.csv spell
  the old names on purpose. rename_env counted those literals as settings and flagged 36 uses of 4 build/comment
  names, which turned RealTree's env check red. Both files now join SKIP_PATHS.
  DISCLOSURE: while diagnosing, I ran `rename_env.py` once WITHOUT --check, and it rewrote 15 files. Every one
  was restored with `git checkout -- <paths>` before any commit; no commit carries that rewrite.

## The checks (CPU only; no GPU, engine or nvidia-smi; the cards hidden, the NVML stub)

The host rebooted at ~16:11 PST (a power fault) during the run. The committed state survived. The build tree and
logs are on ZFS under scratch/, so they survived too; only /tmp was lost. Checks that were cut off were run again.
Load average was 70-95 for most of the run (other agents).

1. CUDA sm_75 build: rc 0. The stock configure line (tools/build.py --print: Ninja, nvcc 13.1, arch 75,
   MAYA_ENABLE_CUDA / MAYA_NATIVE_EXPERTS / SAGUARO_QFN, ggml from /data/llm/toolchains/llama.cpp-3cf03257) plus
   -DMAYA_BUILD_TESTS=ON, into scratch/build-14q, -j 16 under nice. Then every qfn executable target except the 10
   EXCLUDE_FROM_ALL benches, plus the 11 top-level test binaries ctest needs. qfn/saguaro-qfn linked
   (117,769,448 bytes), built and never run. Two of the EXCLUDE_FROM_ALL benches fail to compile:
   dflash2_launch_bench and dflash2_bw_bench (strata/core/mem_route.hpp not on their include path). No test uses
   them, int-14o never built them, and no merge touches them - pre-existing. The warnings are all in test/parity
   sources that no merged hunk touches.
2. CPU ctest: 372 of 375 passed (524 registered: 375 CPU by ldd, 149 GPU left to the manager, 0 missing; the 3
   new CPU tests host_give_wait_test, kv_grow_test and sm61_grp_exact_test pass). Run -j 4.
   - mm3_lane_test (ILLEGAL: an AVX2 binary on this AVX1 box) and ggml_tq_overlay (CMake script mode): known, as
     briefed.
   - ple_reader_selftest: its keep-alive / held-back timing checks fail at load 75-90, in the suite and when run
     alone. No merge touches its sources (git diff 44f97cb49..HEAD over ple_reader* is empty). int-14o's own
     ple_reader_test binary, run beside this one at the same load, fails too (rc 1). So it is load timing, not the
     merge. It passed for int-14o at a quieter time; a rerun on a quiet box is owed.
3. HIP syntax check (the briefed command): rc 0, "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for
   gfx1201".
4. tools/check_non_linux.py --ggml-dir <toolchain>: rc 0 after 4569c8cee. 33/33 sources checked. Stub syntax: 15
   of 17 (stream.cpp: the Darwin libc SKIP; window.cpp: mach-o/dyld.h). pool.cpp and generate.cpp: the same SKIPs
   int-14o recorded. Backend definitions: 642 declared / 564 called / all defined.
5. check_env_ban: rc 0, "3127 reads, all in the allowlist (2276 pairs)".
6. gen_* --check: gen_env_switch_table, gen_kernel_registry, gen_region_map, gen_settings_doc and
   gen_tuning_table all rc 0.
7. serve suite (discover -s serve, the venv python, NVML stub): 2533 tests, 1 failure, 24 skipped.
   serve.test_dashboard.GpuRelease.test_waits_until_no_gpu_lists_the_engine counted 3 sleeps instead of 2: it
   patches time.sleep process-wide, and a stray thread from another test calls it. It passed 5/5 run alone and 3/3
   as the whole test_dashboard module: a load/thread flake. serve/ is untouched after this run.
8. tools suite (tools/run_tests.py): 4031 tests: 3943 ok, 85 skipped, 3 failed (final run, after the fixes).
   - test_rename_upstream RealTree x2 (test_check_passes_over_the_worktree,
     test_internal_tool_check_passes_over_the_worktree): the known pair, as briefed.
   - test_page_check.RealPage.test_every_page_load_passes: the headless page check missed the #models view once
     ("no class 'mdl' in the DOM"). It passed in the first full run and passed when re-run alone: a load flake.
   The first full run, before the fixes, also showed failures the fixes repair: the rename_env RealTree case,
   test_repeatable_switches and test_hang_2111_grow_beats (all pass now). test_setup_dash.IdleScreen failed once
   under load and passed 3/3 alone (the briefed TUI flake class). The 85 skips are environment gates, as in
   int-14o.

## Not merge failures, recorded

- tools/names_check.py --check (p6-names-classify's lint) reports 56 problems on the merged tree: the reads moved
  since the branch's base 8136ddd99 (new read shapes; the CSV is stale). The branch's own tree is clean. The lint
  is in no runner or suite yet (its review's nit 5). Regenerating the CSV needs a reviewed --csv run plus scanner
  shapes - a follow-up, not one line.
- rename_upstream / rename_internal_maya (the known RealTree pair) have a few more findings than beta.14's tree:
  docs/RELEASE-CHECKS.md +1 and tools/check_non_linux.py +7 strata:: mentions (metal-stub-sig-check), and the two
  hang-2111 test modules. They are the same class as the existing findings in an already-red check.
- p6-delete-names nit 2 (the names_scan.py SAGUARO_X allowlist pair vs a docstring reword), gate-wait nits 2-6,
  hang-2111 F2 (card check), metal-stub nits 1-2, metal-decode N1-N4: not one-liners or manager calls; not folded.

## GPU / card work left to the manager (none run here)

- The 149 GPU-linked ctest entries, and the first run of the saguaro-qfn binary built here.
- hang-2111 F2: a large re-pin under decode with the default 256 MiB step; give-back completion and host-RAM
  accounting in both modes; the SAGUARO_KV_HOST_PIN_STEP_MIB=0 control.
- metal-decode-slowdown: the Mac A/B (SAGUARO_METAL_UNIFIED_DRAIN 0 vs 1), now on top of mac-mu-fixes. The Mac
  build of the merged generate.cpp and stream.cpp (the real SDK).
- sm61: the P40 parity arms, speed and greedy identity on Paul's box.
- gate-wait-cards-empty: the ROCm --showpidgpus parser on a real ROCm host.
- g3-compare-parallel: the gate's 1/2/4-at-once rounds on a card host.
