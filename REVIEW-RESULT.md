# REVIEW-RESULT int-135e - MERGE-WITH-NITS

The last 1.3.5 merge round reviewed over ec20e9978..HEAD (263 commits, 116 files), read-only per
REVIEW-BRIEF.md, this file the one write (force-added past the shared info/exclude that names it -
line 42 - the house way; test_repo_tidy reads it with REPORT-int-135e.md as a tracked-fail until the
next merge drops both, the 93a436141 / cdbbb08c7 pattern). The round's own work is 6b22f4d10..HEAD
(4 commits: the q1-win-builtins merge 25a93f077, the base's report drop 93a436141, the CHANGELOG
line 578138dfc, the report efeab06e9); the base ec20e9978..6b22f4d10 is the 135d tree reviewed in
two prior passes (ef4f9d10a FIX-FIRST, 6b22f4d10 MERGE-WITH-NITS, both in history) and is re-verified
here only for the brief's cross-cutting checks and the report's claims about it. One nit (N1, the
duplicate clang-cl flags the pending branch's N2 fix already rewrites - zero behaviour, not owed
before merge); the rest INFO. Nothing blocks.

## The round's work, checked with file:line

1. **Base.** 6b22f4d10 verified an ancestor of HEAD and the 135d reviewed tip (REVIEW-RESULT round 2
   at that commit); ec20e9978..6b22f4d10 is the 135d tree, untouched by this round (the round's
   diff-vs-parent1 is the six win-builtins files and nothing else).
2. **Merge 25a93f077 (saguaro/q1-win-builtins, 8 commits 6dd0709d7..f9e3469ec).** Both sides kept,
   verified per side: vs parent1 (6b22f4d10) the merge adds only the Windows content - CMakeLists.txt
   (NOMINMAX :17-21, the clang-cl/MSVC split :1877-1891, the closing per-file flag block :2779-2797),
   session_log.cpp's two _WIN32 stubs (:59-71), expert.cpp's VLA-to-vector (:589/:597/:618),
   native_hadamard_test.cpp's bitset popcount (:287), qsa_select.cu's qsa_ctz64 (:23, used :2130),
   moe_mmq_tab.cuh's _MSC_VER guard (:61-70); vs parent2 (f9e3469ec) it adds only the 1.3.5 tree
   (the ple_auto / kv_resident_elastic / slot_takeover / solo_in_place / kv_elastic_vram / stall_watch /
   eidle_park registrations, the expert_parity EXISTS guard). The predicted CMakeLists conflict did not
   materialise; the Windows blocks are byte-identical to the branch parent (no diff hunk touches them),
   and the four pure-branch files (expert.cpp, native_hadamard_test.cpp, qsa_select.cu,
   moe_mmq_tab.cuh) were untouched by 1.3.5 (ec20e9978..6b22f4d10 diff empty for all four), so
   branch-side-as-is loses nothing. session_log.cpp is the one real two-sided merge and both sides are
   present: the stubs (:59-71) beside the 1.3.5 CKPT_LIVE_REUSE work (the live_reuse lambda in
   save_core, vs-parent2 diff). The stub signatures match the header declarations exactly
   (session_log.hpp:80-89; the header's only 1.3.5 change is the checkpoint_live_reuse field, not a
   signature), all six header-declared functions have _WIN32 stubs, and the save_turn stub follows the
   file's own pattern (st->error = SessionError::invalid, as session_log_save/read do :45/:51).
   The POSIX side is byte-identical (the vs-parent1 diff is +13 stub lines only).
3. **The source fixes are behaviour-preserving.** expert.cpp: every xq/ff use converted (indexing
   unchanged, .data() at the two pointer uses :595/:618), same computation, the scalar reference path
   only; native_hadamard_test.cpp: bitset<32>::count parity equals __builtin_popcount for the
   non-negative r & c of the FWHT check (:287); qsa_select.cu: qsa_ctz64 returns the same count as
   __builtin_ctzll for every v >= 1 and the call site guarantees nc >= 1 a power of two (:2129-2130),
   host-side logging only; moe_mmq_tab.cuh: the guard skips the two signature static_asserts under
   _MSC_VER only (:61-70) and the comment's claim checks out - the configure fingerprint (SHA-256 of
   the mirrored mmq.cuh region, CMakeLists.txt:2197-2223, the hash at :2214 and the known-hash gate at
   :2219) still gates the feature on every build, and
   the file's third static_assert (:119) is plain arithmetic, MSVC-safe, unguarded correctly.
4. **CMakeLists.txt logic.** NOMINMAX under WIN32 after project() covers every target below it
   (:17-21); the clang-cl split keeps cl's branch (:1883-1886) and GCC's (:1887-1891) byte-identical -
   on Linux neither MSVC condition is ever true, so the Linux configure path is unchanged. The closing
   block (:2779-2797): the AVX512-before-AVX2-before-AVX match order is correct (the "/arch:AVX"
   substring can only be reached last), `if(NOT _o) continue()` skips every file without a /arch:
   property (the test files, pool, probe - native_hadamard_test.cpp included), the properties are set
   above the block (configure order holds), and the AVX512 flag set it appends is exactly the GCC
   branch's iq_avx512 set (:2006-2007 vs the block's ten /clang: flags - verified flag for flag, as
   9b59a886c's message claims). The 1.3.5 tree added no cpu/*.cpp kernel file in the range, so the
   glob covers the same file set the VM build proved.
5. **93a436141** drops exactly the base's three task files (FIX-REPORT.md, REPORT-int-135d.md,
   REVIEW-RESULT.md - 581 deletions, nothing else). **578138dfc** adds the plan's line verbatim
   (CHANGELOG.md:27, house format - bold lead + description - in the 1.3.5 section beside the other
   Windows line; the doc pins that read the CHANGELOG ran green in the tools suite). **efeab06e9** is
   the report file and nothing else.
6. **q1-win-setup-clangcl PENDING - the git-only reading verified.** The plan's STATUS.md check lives
   outside the worktree (the report discloses it was not read - correct under the run's rule); via git:
   the branch tip e5162a623 is its own FIX-REPORT, the three fix commits (30d8b6866 F1, 521ebfea4 N1,
   0f2d299b3 N2) sit below it, `git log 30d8b6866..saguaro/q1-win-setup-clangcl --grep=REVIEW-RESULT`
   is empty, and the branch tree tracks no REVIEW-RESULT.md - the fixed tip has not passed review, so
   the plan's fallback (list as pending) is right. The report's merge-overlap note stands: the pending
   branch's N2 rewrites the very closing clang-cl block this round merged (see N1 below).
7. **Commit hygiene, whole range.** Single author (Ken Sanislo) across all 263 commits; zero
   attribution trailers (the one grep hit, 2f2ee357c, is the prose "generated with reasoning" in a
   message body, no trailer); this round's four commits are each named-path and match their messages.

## The brief's checks

- **Correctness bugs:** none found in the round's diff (the six files above, site by site).
- **Feature OFF / Linux byte-identical:** the round adds no runtime switch - every change is build
  portability. On Linux: the CMake Windows blocks never fire (WIN32 / MSVC conditions), session_log's
  POSIX side is byte-identical, and the four source changes are semantically identical (N3 above). The
  proof ran: the CUDA build into the NEW dir scratch/build-int-135e-qfn (nice -n 19 per the report;
  log rc 0, binary 108,769,040 B - the report's figure exactly - built 09:19, after the 09:10 merge
  commit, never run), build-engine.log with 0 errors and no warning line in any of the six files
  (verified by grep); the only host warnings are the two known pre-existing ones
  (verify.cpp:3778 unused f, generate.cpp:18259 unused w) and the known nvcc remarks (fused_gr.cu
  #177-D, iq_kernels.cu / native_mmvq.cu #128-D et al). The 1.3.5 range adds no __builtin to
  engines/qfn/src or include (scan: zero added lines), and the runtime gate cpu_avx512_ok
  (expert_layout.cpp:42-72) is unchanged across the whole range.
- **Locks / threads / stdout:** nothing new - no mutex, no thread, no new output line in the round's
  diff; the stubs are pure, qsa's stderr line keeps its single-fprintf shape.
- **Generated file:** serve/qfn_engine.py untouched this round (6b22f4d10..HEAD diff empty); the rule
  is moot as the 135d reviews found - the file is its own source (its header :3), the generator and
  engines/qfn/serve were deleted before the base (3b064de7d), tools/saguaro/extract_qfn_engine.py
  absent. The range's 49+/9- in qfn_engine.py are direct source edits of the 135d tree, reviewed there.
- **Tests that exercise the change:** the Linux compile is the exercise on the Linux side (above);
  tools/test_win_syntax_check.py ran inside the tools suite (11 ok, the live check skipped -
  :120 skipUnless SAGUARO_WIN_SYNTAX); the C++ unit modules (expert_parity, native_hadamard_test,
  prefill_mmq_tab_test) need a tests-on build and the plan names none - they ride the manager's list,
  as in 135d. The Windows side of every change is untestable here and is the manager's (below).
- **win_syntax_check over the merged tree (the plan's item):** cannot run in this worktree - verified
  myself: no clang/clang++/xwin on PATH, no xwin splat dir under scratch/ or anywhere in the tree, the
  module's live check skips without SAGUARO_WIN_SYNTAX. The report's disclosure and deferral are the
  right call under the no-outside-paths rule; the live pass rides the manager.
- **No outside-repo paths, no secrets:** the round's diff carries no absolute path or secret in any
  code file; the only path-like strings are in the report's prose (the plan's STATUS.md path quoted
  from the plan, the build's nvcc path, the disclosed not-read note). The range's scan stands as the
  135d review left it (the card harness's host-protocol files, the venv interpreter in docstrings, the
  isdir-guarded dmtp legacy folder; the fake hf_secret_value fixture).

## The report's claims, re-checked

Build: log and binary size match (above). Tools run: scratch/tools-suite.log - Ran 2491, errors=0,
failures=3 (test_setup_tui x2 + test_p40_sweep_disk x1, the Ctrl-C timing kinds the report names),
skipped=22, 410 s; the run predates the report commit, so test_repo_tidy's green is consistent. Serve
run: scratch/serve-suite.log - Ran 1795, errors=2 (the two p.wait(15) TimeoutExpired in test_load_crash
+ test_starting, the kinds named), skipped=24, 625 s. The "effective 0 errors" framing is fair once
the isolated re-runs (25/13, 42) are credited - and my own re-runs below show the flakes not
recurring. The report's three open questions are all accurate as stated (the STATUS.md reading,
q1-win-docs-135 unmerged, the VM build not re-run on the merged tree).

## Tests I ran (CPU-only, CUDA_VISIBLE_DEVICES empty, nice -n 19, one at a time)

- **tools suite, full** (`python -m unittest discover -s tools -p "test_*.py"`): Ran 2491, errors=0,
  failures=1, skipped=22, 352 s (scratch/review-tools-suite.log). The single failure is
  test_repo_tidy with bad == ['REPORT-int-135e.md'] - the disclosed house state (the report is tracked
  until the next merge drops it; committing this review adds it to the set too). No load-flakes this
  run. test_win_syntax_check's module green inside it (live check skipped).
- **serve suite, full** (`python -m unittest discover -s serve -p "test_*.py" -t .`): Ran 1795, OK,
  errors=0, failures=0, skipped=24, rc 0, 615 s (scratch/review-serve-suite.log) - the coder's two
  load-flakes did not recur; effective state 0 errors, matching the report.
- Not run: the CUDA rebuild (the coder's build of the merged tree stands - log and binary verified
  above, rebuilding adds nothing the log does not show), win_syntax_check (cannot - above), any GPU or
  engine binary (never run), the C++ unit modules (the plan names none).

## Findings by severity

- **N1 (LOW, nit, not owed before merge):** the closing clang-cl block (engines/qfn/CMakeLists.txt:
  2779-2797) re-appends the flags the P6 block (:1877-1882) already named for expert.cpp and
  q2_avx2.cpp (-mavx512vnni, -mavx512vbmi, -mf16c, -mfma said twice). Clang accepts the duplicates and
  the net flag set per file is correct - the pending branch's own N2 commit (0f2d299b3) says exactly
  this - and the pending branch's FIX-REPORT pins the de-duplicated shape with a test that runs the
  real append loop under `cmake -P`. The duplication is the win-builtins branch's own content (VM-proven
  with it), faithfully kept by the merge; when q1-win-setup-clangcl merges, keep the N2 de-duplicated
  block (the report's PENDING entry already says so). No action owed on this tree.
- **N2 (INFO):** the closing block gives every /arch:AVX512 file under clang-cl the full iq_avx512 set
  (:2787-2789) - a superset of what the GCC branch names for tq_avx512.cpp specifically (F/BW/VL/
  VNNI/VBMI, no DQ/VPOPCNTDQ/BMI2, :2013-2014). The exposure would need clang-cl's instruction
  selection to emit a VPOPCNTDQ instruction in a file whose source names none (hand-written intrinsics
  kernels; BMI2 and DQ are present on every AVX-512 CPU anyway), and cpu_avx512_ok (:42-72, unchanged)
  does not check VPOPCNTDQ - but the GCC branch already compiles iq_avx512/nvfp4_avx512 with
  -mavx512vpopcntdq -mbmi2 under the same gate with no reported illegal instruction, so this extends
  an existing, proven pattern Windows-only. The Windows run list below is where it would surface.
- **N3 (INFO, prose only):** REPORT-int-135e.md:67-68's "the 17535 site shifted by the 1.3.5 drift"
  and the H1 fix commit's "generate.cpp:18258" are off by one against the tree: the unused-w warning
  sits at generate.cpp:18259 and generate.cpp is unchanged between ea7da4e78 and HEAD (diff empty), so
  the 18258 figure was already imprecise when published. The tree is right; the same class as the
  disclosed 694-vs-690 slip (135d's N5). Nothing to fix.
- **N4 (INFO, disclosed house state):** test_repo_tidy is red at HEAD on the tracked REPORT-int-135e.md
  (my run: the only tools failure), and this review's commit joins it until the next merge drops both
  (93a436141's pattern). Expected; the next merge round drops them.
- **N5 (INFO):** two plan items were not runnable in this worktree and are disclosed as such - the
  win_syntax_check live pass (no xwin splat / clang 18+ reachable - verified) and the plan's
  STATUS.md check for q1-win-setup-clangcl (outside the worktree; the git-only fallback reading is
  correct, N6-of-the-report's open question 1 stands: if the manager's STATUS says the branch passed,
  merge it next, keeping the N2 de-duplicated clang-cl block).

## GPU / Windows tests left to the manager (nothing here ran a GPU)

1. The real Windows build on the mortar win11 VM over the MERGED tree (the win-builtins branch proved
   its own tip, not this merge - the report's open question 3), and windows.yml's CI on a push: the
   merged engines/qfn Windows blocks, the session_log stubs and the session_dir.cpp MSVC arm (135d's
   H2) included.
2. win_syntax_check live over the merged tree (xwin splat + clang 18+) - the report's item 3.
3. q1-win-setup-clangcl once it passes review: the real-PC stock build with the clang-cl pick (F1's
   end-to-end), --check with and without LLVM, the pre-Turing regression, and its own list - plus the
   N2 de-duplicated block landing with it (N1 above).
4. The 135d report's consolidated card list stands (every branch's card runs, the real HIP build, the
   C++ unit modules under a tests-on build - expert_parity / native_hadamard_test / prefill_mmq_tab_test
   would exercise this round's kernel-side changes at run time, the build only compiled them - and the
   engine binary, including H1's card-run re-verification before the SAGUARO_SLOT_TAKEOVER default flip).
5. The fixed-tree CUDA rebuild superseded: scratch/build-int-135e-qfn (this round's tip, 0 errors) is
   the binary to run when the cards are free; running it is the manager's.

## Process notes

Read-only review: the only write is this file (scratch/review-tools-suite.log and
scratch/review-serve-suite.log are the run outputs, gitignored under scratch/); no code edited, no
other file committed, no git stash, no sub-agents. No GPU of any kind: no CUDA/HIP test binary, no
engine run, no nvidia-smi; both suites CPU-only with CUDA_VISIBLE_DEVICES empty, one at a time, nice
-n 19. No path outside the worktree read, listed or written (one harness refusal on /proc/loadavg -
the check was dropped, load not measured; the two suite runs carry their own wall times). Named-path
commit of this file only (force-added past the shared exclude that names it, the house way), no
attribution lines.