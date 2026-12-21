# REPORT-int-14r - the 1.4 integration after int-14q: six reviewed branches (the 1.4.0 rc1 candidate)

Base: saguaro/q1-int-14q (ca9a857fb). Branch saguaro/q1-int-14r, worktree /data/llm/saguaro-q1-int-14r.
Every merge is --no-ff, in the brief's order, no push (the manager pushes). Task papers (REPORT-*, REVIEW-RESULT,
FIX-REPORT, PLAN-*) were git rm --cached in each merge commit. REPORT-int-14q.md, tracked in the base, is dropped by
951905255 (as int-14q dropped REPORT-int-14o.md). This report is the one tracked paper, committed last.
VERSION stays 1.4.0-beta.14.

The merges were made by a local agent, stopped by the manager before its checks. A Claude agent took over. That
agent checked each merge, folded the one-line nits the first agent had left, and ran every check. The host lost
power 12-20 18:49 to 12-21 11:58 PST in the middle of the checks. The commits survived. The build resumed in its
scratch dir; the cut-off checks were run again. Load was 150-200 for most of the run (other agents).

## The merges (first-parent order; each branch tip is an ancestor of HEAD)

1. d6bfaf519  saguaro/q1-hip-full-build-check (b3ea3a7a0). Papers dropped. No conflicts. Review nits 1-3 and 6
   are tool follow-ups, not one-liners (see Owed).
2. a2466046b  saguaro/q1-p9-branch-decode-measure (0bd90d409). Papers dropped. generate.cpp auto-merged; both
   by-T prints sit beside their profile_report sites. Nit 1 folded afterwards (2eca3e7b3, below).
3. d6bf21740  saguaro/q1-bench-hold-unloaded (4038d50f1). Paper dropped. Conflicts in tools/p3_exit.py and
   tools/test_p3_exit.py, both sides kept (HEAD's g3-metrics beta server and --start-timeout; the branch's
   --hold-unloaded; both imports; the branch's hold tests beside HEAD's). The merge message says the branch had no
   REVIEW-RESULT.md. That is wrong: the worktree has an untracked one (MERGE-WITH-NITS). Its nit 2 is folded by
   9d514513f.
4. 5c528033e  saguaro/q1-p40-beta-divergence (69a72d50f). Papers dropped (FIX-REPORT, REPORT, REVIEW-RESULT);
   ref/forced-paul.out stays tracked. No conflicts. N3/N4 were prose in the dropped report, so there is nothing to
   fold. Its pin test broke on this base; repaired by b2c5fcdb2.
5. 93a33c509  saguaro/q1-mu-6a-step-seam (d23afee10). Papers dropped. N1 folded in the merge (step.hpp's
   make_step comment). generate.cpp: two conflicts, checked with --remerge-diff. Both keep HEAD's Metal guards
   (uregrow_limit's min on the Broker's regrow offer; `if (unified_drain_on)` around the Mac sampler) and use the
   branch's model_step() calls. Correct.
6. 5605b777a  saguaro/q1-rel-140-notes (94dfc603e). Papers dropped. CHANGELOG: one `### Saguaro 1.4.0` section
   above the beta blocks. int-14q's "Changed since beta.14" entry (the P40 grouped-kernel row_dot bits +
   p40_expert default off) is folded in as its last feature bullet. No "Changed since beta.14" heading is left.
   M1 is settled: int-14q carries p6-delete-names. Re-checked here: none of the 13 Deleted names
   (ALLOWED_HOSTS, DROP_CACHE_ON_EXIT, GLM_CPU_PIN, GLM_KDA_GRAPH, GLM_MULTI_BOUNDARY, KEEP_EMPTY_TURNS,
   NO_PRESET, OFFLINE, OWNER_ATTEST_KEY, REPLICA_START, REPLY_REUSE, SM75_Q8G_ROWS, TELEMETRY_KEY) is read or
   written in code. Code hits are deletion comments only; outside code: DELETED_ENV_NAMES, the names ledger and
   CSV, tests, and docs.

## Fixes after the merges (one commit each)

- 2eca3e7b3  tools/qfn/decode_branches.py (p9-branch-decode-measure nit 1). RE_MTP now also matches dmtp/dflash2's
  "(N rounds, GPU x)". The old pattern could never match those lines. 19/19 tests pass.
- 9d514513f  tools/gate/hold_unloaded.py (bench-hold-unloaded nit 2). `_record`'s not-ok log line uses
  ev.get('detail', ''). That was a latent KeyError. tools.gate.test_hold_unloaded OK.
- b2c5fcdb2  tools/test_resolved_settings.py (repairs merge 5c528033e). The branch was cut from int-14n. On this
  base, two pins moved by design. SAGUARO_P40_EXPERT now defaults off (sm61-q5k-q6k-experts, the CHANGELOG's P40
  bullet), so it is pinned to false with the reason. The 1.3.12/1.3.13 six are settings keys now
  (env-reads-1313-settings), so the stay-env test is now a pin. It checks that the six resolve from the store at
  their v1.3.13 env-unset values: dirty_cap 512 (session_dir.hpp), qsa_beside 2, gdn_p40 true, dense MMQ false,
  both skip lists empty. Values traced to the v1.3.13 read sites. 6/6 tests pass.
- 951905255  REPORT-int-14q.md git rm --cached (test_repo_tidy flagged it).
- 473b1661d  serve/test_read_rate_true.py. This bug was already in the base, not caused by any merge here.
  p5-engine-client moved heartbeat_due into serve/engine_client.py, and that module reads the real clock.
  BeatClock patches only QE's clock (1e6 + 10 s a call). So on a host up less than ~11.6 days, an empty hand-fed
  queue spins forever in _admission_wait. CardTrueReadout hung the serve suite here (uptime 2 h after the power
  loss), and a fresh CI runner would hang the same way. The fix patches engine_client's clock too, for that step
  only. 18/18 in 10 s.

## The checks (CPU only; no GPU, engine or nvidia-smi; cards hidden, the NVML stub for the serve suite)

1. CUDA sm_75 build: rc 0. The stock configure line (tools/build.py --print: Ninja, Release, arch 75,
   MAYA_ENABLE_CUDA / MAYA_NATIVE_EXPERTS / SAGUARO_QFN, ggml at /data/llm/toolchains/llama.cpp-3cf03257, nvcc
   /usr/local/cuda-13.1) plus -DMAYA_BUILD_TESTS=ON, into scratch/build-14r, nice -j 16. It built `all`, then the
   296 qfn executable targets except the 10 EXCLUDE_FROM_ALL benches (the same set as int-14q), then the 11
   top-level test binaries ctest needs. qfn/saguaro-qfn links (117,772,880 bytes); it was never run. No FAILED
   step.
2. CPU ctest (-j 4, the cards hidden): 375 CPU / 149 GPU by ldd, 0 missing; 369 passed or skipped, 6 failed.
   - mm3_lane_test (ILLEGAL, AVX2 on this AVX1 box) and ggml_tq_overlay (CMake script mode): known.
   - ple_reader_selftest (failed, 485 s) and ple_reader_stress (300 s timeout): the known ple load class. No
     merge touches ple_reader*.
   - async_log_test: "a stalled log reader costs the engine no waiting step" is a timing check. Run alone 3x at
     load ~180 it passed 1 of 3. No merge touches async_log*. Load flake.
   - pool_tasks_test: timed out (1800 s in ctest; 900 s alone). int-14q's own binary, run beside it at the same
     load, also times out with the same output (311/312 lines). No merge touches the CPU pool. Load, not the
     merge.
   A rerun of the ple pair, async_log_test and pool_tasks_test on a quiet box is owed.
3. HIP syntax check (the briefed command: --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml <toolchain> --arch
   gfx1201 -j 16): rc 0. "engines/qfn 264 of 264, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of
   6, src/ 186 of 186, tests/ 75 of 75, tools/ 2 of 2 HIP compiles clean for gfx1201" (612; mu-6a's step TUs
   included).
4. tools/check_non_linux.py --ggml-dir <toolchain>: rc 0. 35/35 sources (mu-6a's step.cpp / step_metal.cpp
   added). Stub syntax 15 of 17 (the stream.cpp and window.cpp SKIPs int-14q recorded). Backend definitions:
   642 declared / 564 called / all defined.
5. check_env_ban: rc 0, "3127 reads, all in the allowlist (2276 pairs)".
6. gen_* --check: gen_env_switch_table, gen_kernel_registry, gen_region_map, gen_settings_doc,
   gen_tuning_table all rc 0.
7. serve suite (venv python, NVML stub). The single discover run hung in test_read_rate_true (fixed above,
   473b1661d). It was then run module by module (144 modules, 6 at a time): 2515 tests + test_read_rate_true's
   18, 24 skipped.
   - serve.test_dashboard.GpuRelease.test_mac_waits_until_free_memory_stops_rising: sleep count 112 != 3 (the
     process-wide time.sleep patch class int-14q recorded). Passed as GpuRelease and as the whole module, alone.
   - serve.test_qfn_read_beats.Qwen4LiveReadRate: rate 0.0 under load; passed alone.
   No int-14r merge touches serve/.
8. tools suite (tools/run_tests.py): 4066 tests in 4016 s - 3975 ok, 85 skipped, 6 failed (before the fixes).
   - test_rename_upstream RealTree x2: the known pair.
   - test_repo_tidy: REPORT-int-14q.md tracked. Fixed (951905255). By construction it now flags this report,
     the one tracked paper, as it would have flagged int-14q's.
   - test_resolved_settings x2: fixed (b2c5fcdb2).
   - test_setup_dash.Start (TUI NoMatches '#card'): the briefed TUI flake class; 46/46 with test_repo_tidy alone.
   The full suite was not re-run after the fixes, which change only tests and the tracked paper. The changed
   modules were re-run and pass.

## Not merge failures, recorded

- docs/DIVERGENCE.md:125 still says "`SAGUARO_GLM_CPU_PIN=1` forces it". The name was deleted in int-14q
  (p6-delete-names). Its :119, :129 and :632 mention KDA_GRAPH / MULTI_BOUNDARY / SM75_Q8G_ROWS as history. A
  docs touch-up is owed, not part of these merges.
- p40-beta-divergence's verdict ("no changed sm_61 default") was reached against int-14n. On this base
  p40_expert defaults off (int-14q's sm61 branch, documented in the CHANGELOG). The P40 parity arms should be
  read with that in mind.

## Owed (review findings not folded: not one-liners, or the manager's call)

- hip-full-build-check: nit 1 (split_top splits AND/OR/NOT at '_' boundaries - no live hit), nit 2 (a target
  defined twice keeps the last definition's sources - strata_mmq; no live miss), nit 3 (gate 1 scans only
  engines/qfn/CMakeLists.txt), nit 6 (ds4_index_score_tc.cu's edge path dormant in all eight cases: the
  manager's call).
- p9-branch-decode-measure: nit 2 (a merged 2>&1 capture can drop a by-T block when another thread interleaves),
  nit 3 (the engine's by-rows .substr(0, 5) truncation, pre-existing).
- bench-hold-unloaded: nit 1 (no live log= callback in run_gate), nit 3 (summary() reads under two lock
  acquisitions; harmless after stop()). Observations 4-5: the live llama-swap /api/models/running shape, and the
  verdict policy for "disturbed" rows.
- p40-beta-divergence: N3/N4 (prose in its dropped report).
- mu-6a-step-seam: S1 (CudaStep is a seat; model_step() is dead code on CUDA/HIP until MU-6's routing unit). Also
  owed: int-14q's post-fork direct seam calls inside Metal guards (uidle_kv's window_kv_holds, the drain's
  arena_given / cap_room).
- rel-140-notes: N1 (the 1.4.0 heading has no date - added at the cut), N2 (the "about 28,000 lines" citation is
  still true). M2: the greedy byte-identity cause (CHANGELOG "under investigation") is to be filled before rc1.
  M3: docs/SETTINGS-TOML.md still lists force_config.

## GPU / card work left to the manager (none run here)

- The 149 GPU-linked ctest entries, and the first run of the saguaro-qfn built here.
- p9: the decode-branch arms (SAGUARO_VERIFY_PROFILE=1 SAGUARO_DECODE_TIMING=1, rows 1/2/4, pipelined T4) per
  its report.
- bench-hold-unloaded: the real hold against mangonel's llama-swap; the P3 exit with the hold.
- p40-beta-divergence: the P40 prompt-read follow-ups on Paul's box.
- mu-6a: the Mac build of the merged tree (mu-6b); the HIP link of the step TUs on a ROCm host.
- hip-full-build-check: a real gfx1201 build/link on mortar.
- Quiet-box reruns: ple_reader_selftest / ple_reader_stress, async_log_test, pool_tasks_test.
