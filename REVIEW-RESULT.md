VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - the 1.3.6 integration (git diff 39e2655..HEAD, HEAD = cc523d5811)

Reviewed 2026-12-10, read-only per REVIEW-BRIEF.md; this file is the only artifact written. The integration is
sound. Every structural claim in REPORT-int-136b.md was re-verified against the tree and matches; every
merge-conflict resolution and the one semantic fix (the LoopGraphs resize) were checked hunk by hunk; the
feature-OFF paths fall back to the old expressions byte-for-byte; the sm_75 build artifact, the 81-test CPU
ctest suite and the tools suite reproduce; and the four C++ tests that cover the merged loop-adapter /
conversation-persistence / PLE-auto changes were built and run by this reviewer and are green. One MEDIUM
finding: the report commit itself tracks REPORT-int-136b.md, which trips the repo_tidy gate this merge imported -
the tools suite is red at HEAD for that reason alone. The fix is one index command at the merge, which is exactly
what the gate's own assertion message prescribes. No code defect found.

## Findings

### MEDIUM-1 - the report commit leaves the tools suite red: REPORT-int-136b.md is tracked

- tools/test_repo_tidy.py:12 flags any tracked path matching `(REPORT-|REVIEW-|PLAN-|FIX-REPORT|CARD-)*.md` or
  `scratch/`. cc523d5811 tracks REPORT-int-136b.md, so at HEAD the module fails:
  `AssertionError: Lists differ: ['REPORT-int-136b.md'] != []` ("agent task files in the tree - drop them at the
  merge", tools/test_repo_tidy.py:22). It is the only tracked path the gate's regex matches.
- The report's suite claim (§7c: 2652 tests, 2627 ok, 22 skipped, 3 environmental) was measured at 76b318d6b3,
  before the report file was committed - accurate for that commit, stale at HEAD. The reviewer's full-suite run
  at HEAD: 2652 tests, 2629 ok, 22 skipped, 1 failed (this one); the report's 3 environmental failures
  (test_setup_tui x2, test_p40_sweep_disk x1) passed in this run, consistent with their signal/pty-timing nature.
- This is the old house convention colliding with the gate the merge itself imported: the report was committed
  with `git add -f` per the long-standing convention (§9), while the gate arrived with int-136 in the base merge,
  and int-136's own tip 8f1aa89c1c dropped its force-added task files from the index precisely to keep this gate
  green. The HEAD commit message applies the house rule to every merged branch's report files ("dropped per the
  house rule") but keeps this task's own report tracked - the one file the gate then flags. Note this
  REVIEW-RESULT.md matches the same regex and is committed per the same convention.
- Fix (no code touched): `git rm --cached REPORT-int-136b.md` - keep the file on disk and in history - at HEAD or
  as part of the merge, per the gate's message; same for REVIEW-RESULT.md if the manager wants the gate green on
  this branch before merging. Until then the suite is red for a documentation-file reason only.

### INFO-1 - build-engine.log carries ~231 nvcc #NNN-D diagnostics beyond the report's 9 warnings

- REPORT §7a counts 9 `-W` warning lines; build-engine.log has exactly those 9 (verified: src/strata layer.cpp
  :611/:3854/:4296/:3783/:4146, conversation_file.cpp :1405/:1550, verify.cpp :4084, generate.cpp :18744) plus
  ~231 `#NNN-D` notes (211x #128-D at native_mmvq.cu(1260) and similar). Verified in code no merge in this range
  touched: the base-merge hunks sit far from the warning sites and the `NW - 1` pattern pre-exists at 39e2655;
  verify.cpp:4084's blame is 4f780fe7140 (2026-11-18), exactly as the report claims. No action; noted so the
  manager is not surprised by the log's size.

### INFO-2 - the conversation tests covering the merged changes are option-gated and were not run by the task

- loop_adapter_test, conversation_cache_test, conversation_file_test and ple_auto_test register only under
  SAGUARO_BUILD_CONVERSATION_TESTS (engines/qfn/CMakeLists.txt:159, default OFF; the block runs :165-251, the
  loop-adapter registration at :195-197). The plan's CPU ctest (scratch/build-cputest-int136b, 81 tests) does
  not include them; the engine build configured them ON (scratch/build-int136b/qfn/CMakeCache.txt) but built
  only the 91 engine targets, so none of the four binaries existed at review time.
- This reviewer built all four (standalone CPU compiles, no engine libs) and ran each with CUDA_VISIBLE_DEVICES=:
  loop_adapter_test 344 checks 0 failed; conversation_cache_test 4855 checks passed; conversation_file_test 250
  checks passed; ple_auto_test 60 checks passed. The merged loop-adapter / persistence / PLE-auto changes are
  therefore test-covered and green. The report's silence on these four is a coverage observation, not a defect;
  optional follow-up: name them in CI's test build or enable the option in the cpu-ctest job.

### INFO-3 - the "}     else" spacing at engines/qfn/src/core/verify.cpp:3820 is pre-existing branch cosmetics

- Present at the lp1 branch tip (7d1dd9a6a8^2, line 3709), not introduced by the merge resolution. No action.

### INFO-4 - the engine build dir's ninja dry-run shows 201 dirty steps: a missing .ninja_log, not stale sources

- `ninja -n -C scratch/build-int136b/qfn saguaro-qfn` lists recompiles and a relink; `ninja -d explain` answers
  "command line not found in log" for every target because scratch/build-int136b/qfn/.ninja_log does not exist -
  a side effect of the first launch dying on a tool timeout and the build being relaunched (§7a). The artifact
  itself is sound: scratch/build-int136b/qfn/saguaro-qfn = 110,931,720 bytes (the exact report claim),
  build-engine.log:1932 "[91/91] Linking CXX executable saguaro-qfn", no source file newer than the binary, and
  the last commit touching engines/qfn, src or CMakeLists.txt (42a97eef1d, 2026-12-10 00:58:44) precedes the
  build's completion (01:13:29). Not a staleness finding.

## The brief's checklist, item by item

- Correctness bugs: none found. The one semantic merge fix is right and was the merge's most important catch:
  engines/qfn/include/strata/core/verify.hpp's LoopGraphs banks resized from [2][9] to
  [2][strata::kernels::kVerifyGraphSlots] (= 65, kVerifyWideMaxT 64 + 1) because burst-b1 widened the launch
  banks to 65 while the lp1 bank stayed [2][9], and select_loop_bypass (engines/qfn/src/core/verify.cpp:1336-1350)
  swaps banks with sizeof-based memcpys - pre-fix the merged tree carried a latent out-of-bounds write the build
  would not flag. All four verify.cpp conflict hunks keep both sides (fuse_ab terms; shared_expert_multi's new
  loop args passed as -1 when the pass is off, with the params defaulted; drop_host_graphs bounded by
  kVerifyGraphSlots clearing both banks; the destructor's bank swap-back before destroy). generate.cpp: all six
  ParkFrom{ sites (12793, 13197, 18891, 18893, 28416, 28742) carry 6 initializers, the eidle argument is
  preserved, and the fingerprint-switch blocks are merged; the ple-locked double-count fix (!ple_table.locked())
  is present - its "DIFFERS" flag in the merge was a line-shift artifact. conversation_cache.hpp's
  SavedConversation keeps both saved_at and loop_key with the new params defaulted. engines/qfn/CMakeLists.txt
  keeps both sides (_strata_gpu_blas_target link at :689 with its set at :311/:366/:370; basinkv_test at :697).
  tools/release_gate.py's content-aware _config_pick (:374-389, via config_names.list_configs) and the
  gate-mac-setsid fix (setsid / os.setsid at :404-409, pinned by tools/test_release_gate.py:201-203,246-247)
  coexist, and every generated script cds into $BETA first. The ds4_iq tc_ok exact arch list is present in both
  copies (src/ds4/ds4_iq.cu:1684, src/hy4/ds4/ds4_iq.cu:1714). The step-3 fixture fix 76b318d6b3 (the two setup
  modules' fixtures gain "exe") is sound and both modules pass.
- Feature-OFF behaviour unchanged (byte-identical paths): verified for the loop adapter - build_loop_schedule
  returns the identity schedule when the adapter is unloaded or bypassed (engines/qfn/src/kernels/loop_adapter.cu
  :1089-1118), loop_tap_pass returns true when unloaded (loop_adapter.hpp:230-234), the extra gdn/qsa slot
  counts return 0 when unloaded (loop_adapter.hpp), and the pending/fuse_ab/ring-index/balance-stamp/
  commit_batch_eff expressions all fall back to their old forms; loop_cache_key_for returns 0 when !loaded
  (loop_adapter.hpp:165-187). The flag_sets_ widening (2*64*2 -> 2*160*2) is lp1 content (10e6812cdd) and its
  indexing is sizeof-safe.
- Locks, threads, stdout interleaving: the merge resolutions preserve each branch's locking structure (the
  branch-level audits are in the 16 branches' own REVIEW-RESULTs, all present at their tips - the passed-review
  filter verified). The GLM slowload heartbeat writes single-fprintf lines from a joined thread with capped
  intervals; no new lock- or thread-related diagnostics in build-engine.log; the conversation tests - including
  the threaded host-copy worker's suite registrations - build and pass (INFO-2).
- Generated file rule (serve/qfn_engine.py): N/A in this tree - the file's own header declares it the source
  ("this file is the source: edit it directly"); no engines/qfn/serve/server.py and no
  tools/saguaro/extract_qfn_engine.py exist. Its only change in the range is the int-136-lineage re.ASCII
  one-liner in repeatable_env_on (eb4fd4e2e9), with its test pin.
- Tests that really exercise the change: the plan-named modules all pass (below) and pin the new behaviour
  (test_release_gate's setsid assertions, test_config_names' content rule, the step-3 fixtures exercising the
  inheritance path); the four C++ tests covering the merged C++ changes were built and run by this reviewer and
  are green (INFO-2). The gap found: none of them run in the task's own verification - now closed by this
  review.
- No paths outside the repo, no secrets: the only outside-path hits are documentation references, the house
  install-venv convention (/opt/llm/saguaro/.venv/bin/python, /opt/llm/saguaro-beta) and test mktemp templates;
  the only secret-shaped string is a docs placeholder (--api-key some-long-secret). Clean.

## Report claims re-verified (all match)

- Range anatomy: 39e2655 = dev pre-merge HEAD (v1.3.5 tag 4e48ba2871 an ancestor); 24a0fb457c = the base merge
  (365 files, 107,318 insertions); 16 branch merges + the dm1 no-op; 76b318d6b3 = the fixture fix; cc523d5811 =
  HEAD. 697 commits total, 595 non-merge; 81 non-merge at 76b318d6b3; the branch portion is 54 files, 3,855
  insertions, 312 deletions.
- Ledger: every merge's second parent equals its branch tip; all 16 branch tips carry a REVIEW-RESULT (the
  passed-review filter); zero report files added by any merge; the four content-empty merges (685c8ebb8d,
  fb050c6fa6, 768f7a0abb, 7ac76b0c17) are truly empty against their first parents; the dm1 tip 8689ed3f32 equals
  nits-136-a2's tip (no-op); the 3 skipped branches (shutdown-inflight, cfg-legacy-env-warn, kq-lib-rename) have
  no review artifacts; win-check-gnu-ext and ik2-hip-moe-combine tips are ancestors; the int-136/dev merge-base
  is b6d39b4868.
- CHANGELOG: 18 bullets under 1.3.6, 36 under 1.3.5.
- §7a build: 91/91, saguaro-qfn 110,931,720 bytes, the 9 warnings as listed, blame evidence spot-checked
  (verify.cpp:4084 -> 4f780fe7140).
- §7b ctest: the CI recipe reproduced; the glm_live_pf_test gap is real and pre-existing to this integration's
  branch work - the test registration (CMakeLists.txt:679-687, EXCLUDE_FROM_ALL, from be41c8ea8b 2026-12-03) is
  present in the base merge tree while tests.yml never names it (0 mentions at 24a0fb457c and at HEAD); the
  named-build list at tests.yml:140-143 (from 0789010472) omits it. The report's recommendation (add it to the
  list; workflow untouched) is right and it is on the manager's list.
- §7c tools: reproduced below; the "10 red fixed" are the two setup modules' fixture failures 76b318d6b3 cured -
  both modules now pass (19 + 11 = the report's 30/30).

## Tests run by this reviewer (one module at a time, GPUs hidden, output under scratch/)

- CUDA_VISIBLE_DEVICES= ctest --test-dir scratch/build-cputest-int136b: 81/81 passed, 64.64s (the report: 81/81,
  64.25s).
- /opt/llm/saguaro/.venv/bin/python -m unittest: tools.test_setup_find_models 19 OK; tools.test_setup_server_
  settings 11 OK; tools.test_config_names 23 OK; tools.test_update_cli 51 OK; tools.test_release_gate 68 OK;
  tools.test_setup_clangcl 29 OK.
- /opt/llm/saguaro/.venv/bin/python tools/run_tests.py (scratch/int136b/review-tools-suite.log): 2652 tests in
  485.1s - 2629 ok, 22 skipped, 1 failed (MEDIUM-1); exit 1.
- The four option-gated C++ tests, built then run (INFO-2): loop_adapter_test 344/0, conversation_cache_test
  4855, conversation_file_test 250, ple_auto_test 60 - all green.

## What the no-GPU rule leaves the manager

REPORT §8 is accurate and complete against the diff's GPU-side content; confirmed as the manager's list: every
card run the merged branches owe (lp1-loop-adapter's loop graphs / ParkFrom / looped kernels, glm-mortar-
slowload's RAM-tier path + heartbeat, ik3 on card, the HIP low-RAM shape on an AMD card, hip-arch-select-audit's
tc_ok on ROCm, the qsa-tc-sm86 image guard), hip-build-warnings' unexecuted collection on a ROCm host (the
manual qfn-hip-compile CI job is the natural place), the GPU ctest registrations, the macOS (gate-mac-setsid)
and Windows (win-check-llvm) host paths, the glm_live_pf_test addition to tests.yml:140, and the 5 skipped
branches. One addition from this review: drop REPORT-int-136b.md and this REVIEW-RESULT.md from the index at the
merge (MEDIUM-1) so the product tree lands with the repo_tidy gate green.

---

This file is committed with `git add -f` per the house convention (REVIEW-RESULT.md is named by the shared
exclude); it matches tools/test_repo_tidy.py's regex like every task report - see MEDIUM-1 for the drop-at-merge
handling. No code was edited and nothing else was committed.