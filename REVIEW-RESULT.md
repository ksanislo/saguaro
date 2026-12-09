# REVIEW-RESULT int-135f - MERGE-WITH-NITS

The final 1.3.5 merge round, reviewed over ec20e9978..HEAD (301 commits) per REVIEW-BRIEF.md, read-only, this file
the one write. Range in three parts: the 264 commits ec20e9978..de15649af are the int-135e round, reviewed at
de15649af (MERGE-WITH-NITS) - unchanged ancestors, that verdict stands; 5172c5b1f is the one-line int() fix
(cherry-pick of d047c29e0, byte-identical, reviewed at 42037f5bc) and dcec8b97a the docs-only SETTINGS.md addition
(+4 rows, additive only - the plan's "audit docs fix"); this round's own work is the 35 commits dcec8b97a..HEAD -
the two merges, the base's report drop and the report (23 files +1030/-337, the report's own 22-file +973/-337
figure plus REPORT-int-135f.md's +57).

## Merge fidelity (verified against git, not only the report)

- **Merge 1 - q1-win-setup-clangcl (f576d1f2e).** The branch's six code/docs/test files are applied on the base
  exactly: per file, diff(e5162a623..f576d1f2e) equals diff(merge-base f9e3469ec..dcec8b97a) content-identical
  (hunk headers shift only where the base added lines above - docs/WINDOWS.md and saguaro.py, verified line by
  line), and tools/build.py + tools/test_setup_clangcl.py are byte-identical to the branch tip. The branch's two
  report files (FIX-REPORT.md, REPORT-win-setup-clangcl.md) went with the merge, the house way. The plan's expected
  CMakeLists conflicts did not materialise because the base side's changes since f9e3469ec are disjoint from the
  branch's hunks - and both intents stand whole, per the plan's rule (ONE flag block, no duplicate flags):
  engines/qfn/CMakeLists.txt keeps HEAD's P6 per-file block (:1877-1891, the win-builtins side) AND the branch's
  de-duplicated closing clang-cl block (:2780-2804); CMakeLists.txt keeps the F1 forwarding block (:2611-2614)
  outside the Pascal / Volta branch with the old in-branch append gone.
- **Merge 2 - q1-gate-read-stall (a753a9850).** All fourteen files the branch touches are byte-identical to the
  branch tip 1d4b13c9f (verified per file: batch_read.hpp, stall_watch.hpp, generate.cpp, stall_watch_test.cpp,
  batch_read_test.cpp, serve/test_qfn_engine_stats.py, cardrun.py, stall_gate.py, stall_gate_run.py,
  test_card_checks.py, test_stall_gate.py, check_monitor.py, test_check_monitor.py, CHANGELOG.md). The merge base
  is 5172c5b1f and the base side's only change since it is docs/SETTINGS.md - disjoint from every file the branch
  touches, so the report's "no file overlap" claim holds and the base's int-135e work stands inside the merge base.
  The branch's task reports and the replaced round-4 REVIEW-RESULT.md went with the merge; the base's
  REVIEW-RESULT.md (int-135e) went with it too; REPORT-int-135e.md dropped at 2247d7ecc. No conflict markers
  anywhere (git grep for `^<<<<<<< `/`^>>>>>>> `/`^=======$` clean); no stale SAGUARO_READ_BESIDE / conc_beside /
  control_read_beside reference in any code file (the only hits are this round's report prose describing the drop).

## The brief's checks, with file:line

- **Correctness: no bug found.** The F1 forwarding (CMakeLists.txt:2611-2614) appends the two compilers exactly
  once in the CUDA branch (test_setup_clangcl's structural pin counts them), reaches CMAKE_ARGS via `_qfn_extra`
  (:2645), and off Windows reduces to the old in-branch condition with `_qfn_extra`'s flag order unchanged
  (CUDA_HOST_COMPILER then C/CXX - nothing appends between, verified in the block's context), so the Linux / Mac
  outcome is byte-identical. The N2 de-dup (engines/qfn/CMakeLists.txt:2787-2801) was re-derived by hand for both
  P6-named files: expert.cpp's P6 set (vnni/vbmi/f16c/fma at :1880-1881) plus the closing block's six new flags
  (f/bw/vl/dq/vpopcntdq/bmi2) = the complete set said once; q2_avx2.cpp adds only mavx2; the bare /arch: files of
  the MSVC block (:1991-2004) still get the whole set; files without an /arch: level are skipped by the `NOT _o`
  guard (:2784-2786), so the test / pool / probe files are untouched. beside_chunk (batch_read.hpp:42-48) is pure
  and correct on every branch (never above the chunk, floored 512, unmeasured 512 tok/s default, degenerate chunk
  guarded to 1 - the nine batch_read_test.cpp cases re-checked by hand, all hold). The five answer_admitted sites
  (generate.cpp:18539 takeover_land, :20365, :20554, :21194, :27643 guarded !takeover) were re-scanned at HEAD:
  exactly five `.active` assignments go active (18540/20366/20555/21195/27644), each preceded by its reset, none
  outside generate.cpp; the decoding predicate guards the null `decoding` function; answer_admitted is a no-op
  with the detector off (warn_ms <= 0, :533). The P cap (:20836, `if (batch_on()) P = beside_chunk(P, 0.0)`)
  covers all three cut sites that consume P - queue_pieces :21061, br_feed :21296, cy_feed :21331, all verified
  to cut by P after the cap - and batch_on() (:15427, any b.active) at sizing time reflects the OTHER slots, this
  run's not yet active. The evidence chain holds: "KV staged from RAM" is printed only at :21231 (the MULTI
  admission's finish), so the real 3.2 s gap's path is the capped one. The (c) drop is complete and the engine's
  thread-read line is the base's "(concurrent, to ...)" verbatim (:25162-25163); the conc_off hoist
  (:24880-24899) is side-effect-free to compute unconditionally - concurrent_read_off returns string literals
  (batch_read.hpp:64-73) and the setup's construction is env reads + const getters - and the warning's condition
  and text are the base's. The gate's test-copy isolation (cardrun.py: test_config :206-247 rewrites the
  expert_profile_save key, the --expert-profile-save argument and the eight STATE_ENV files under out;
  install_state_refusal :159-203 refuses any path-like value still under the install's var/ or under a folder the
  live config names its state in, the copy's own out folder exempt; stall_gate_run.py:211-218 catches the
  ValueError and returns 2 before the start) is sound; the other cardrun-based tools inherit the refusal (the
  exception stops them before any server starts).
- **Feature OFF unchanged.** Merge 1: every new line is WIN-guarded (saguaro.py:3215 `if WIN and target ==
  QFN_TARGET`, :10335 `if WIN and (clang_cl := ...)`, :2518 inside the WIN branch of check_pc, tools/build.py:156
  `if SG.WIN and a.backend == "cuda"`); the other Windows targets keep cl and every Linux / Mac line is untouched,
  pinned by the 27 tests. Merge 2: no new env switch (the branch's only one was dropped with (c)); with
  SAGUARO_STALL_WARN_MS=0 the detector's new code is inert (:533); the beside-chunk cap is the plan's
  unconditional behaviour change with the numerics caveat disclosed (CHANGELOG.md:51: "the chunk size changes the
  prompt's numerics, as --prefill N does").
- **Locks / threads / stdout.** No new mutex or acquire anywhere in the round; every stall_watch field touch is
  on the batch-loop / main thread - the five answer_admitted sites, window_done (:17128/:17961/:18022), the
  concurrent loop's check (:25099, the launching thread's wait loop) and read_part's piece guards (:25273/:25299):
  the reader thread runs `run` only (:25066) and touches none of it, the takeover worker runs the restore only and
  lands via takeover_land on the loop thread. No nested acquire of a non-reentrant lock. The round adds zero
  stdout/stderr lines (the conc warning is the base's line under the base's condition).
- **Generated file.** serve/qfn_engine.py and serve/server.py: zero diff this round; the generator
  (tools/saguaro/extract_qfn_engine.py) and engines/qfn/serve are absent (deleted by 3b064de7d before the base);
  qfn_engine.py:3 "This file is the source" - the rule is moot and was honoured.
- **Tests exercise the change.** tools/test_setup_clangcl.py (27) runs the REAL forwarding block and the REAL
  flag-append loop under `cmake -P` and drives the real compile_engine / compile_vision_qfn / check_tools with WIN
  and the probes mocked; tools/card_tests/test_stall_gate.py (31) pins the gate's reading of all four phase labels
  and the idle-gap rule off-card; test_card_checks.py's three new tests (60 total) drive the real test_config /
  install_state_refusal; stall_watch_test.cpp's seven new CHECKs and batch_read_test.cpp's nine pin the pure rules
  (arithmetic re-verified by hand). The disclosed wiring limit stands: the engine-side wiring (which sites call
  answer_admitted, which path the cap is on) is the card re-run's, not an off-card test's.
- **No paths outside the repo, no secrets.** The round's code paths are repo-relative; the Windows paths are docs
  and test mocks (C:\Program Files\LLVM, C:\LLVM\bin\clang-cl.exe); the one /opt/llm/saguaro mention (a
  test_card_checks.py comment naming mortar's production var dir) matches the repo's existing convention (the same
  path appears in docs/FEATURES.md, RELEASE-CHECKS.md, SETUP.md, USING.md and eight card tools). No api_key, no
  password, no token in the diff.
- **Hygiene.** Single author (Ken Sanislo, author == committer across all 35 round commits), zero attribution
  trailers (grep over the round's commit bodies: 0), named-path commits (two merges, one drop, one report), no
  git add -A; PLAN-int-135f.md uncommitted (shared exclude :870), REPORT-int-135f.md force-added past the exclude
  (:871) and this file past :42 - the house way; test_repo_tidy reads this file and REPORT-int-135f.md as
  tracked-fails until the next merge drops both; worktree clean; scratch/ gitignored (.gitignore:22);
  third_party/llama.cpp gitignored (.gitignore:34).

## Findings by severity

- **N1 (LOW, not owed).** The forwarding block (CMakeLists.txt:2611-2614) appends `-DCMAKE_C_COMPILER=` with an
  EMPTY value when CMAKE_C_COMPILER is unset - reachable only on a Windows manual `cmake -DMAYA_ENABLE_CUDA=ON`
  run that names no C compiler (the top project is LANGUAGES CXX, :11, so CMAKE_C_COMPILER is never self-detected
  there): the sub-build's ggml (project C CXX ASM - third_party/llama.cpp/ggml/CMakeLists.txt:3) then fails
  "No CMAKE_C_COMPILER could be found" (reproduced with cmake 3.31.6 under scratch/review-135f/cmt). Not a
  regression of a working path: that manual flow never built saguaro-qfn on Windows before this round either
  (cl alone fails on generate.cpp - the failure this branch exists to fix, docs/WINDOWS.md:29-31 now says so), and
  both supported entry points hard-require clang-cl on Windows before anything configures (saguaro.py:3222-3225
  fails without it; tools/build.py:156-158 stops first). The old Linux pre-Turing branch forwarded the same empty
  value when unset (pre-existing; the move did not change it). A future touch could guard the append on
  CMAKE_C_COMPILER being set and non-empty; disclosed, non-blocking.
- **INFO.** The piece loop's measured rate divides by the elapsed ms (generate.cpp:25288-25290); a zero-length
  first piece would give rate = +inf and beside_chunk's static_cast<int64_t> of it (batch_read.hpp:46) is
  technically UB - practically unreachable (the first piece is a real read, not sub-nanosecond) and degrading to
  the safe floor (512) on the platforms in play. No action owed.
- **INFO.** cardrun._under_out keeps the file name when moving a state path under out (cardrun.py:109-113), so two
  state files sharing a basename would collide on one out path; theoretical in the gate's single-family runs and
  the backstop exempts anything under out. No action owed.
- **INFO (report wording).** REPORT-int-135f.md's "the Monitor's read-beside tag parses ... and
  serve/test_qfn_engine_stats's mock carries the tag end to end" does not repeat that the engine no longer emits
  the tag after (c) - that disclosure lives in the (c) commit's message ("the engine no longer emits the tag, and
  the FIX-REPORT says so") and the dropped FIX-REPORT; the same paragraph states the engine change is dropped, so
  the report is terse, not misleading. The kept tag arm is backward-compatible parser coverage, deliberate.

## Tests run and results (CPU-only, CUDA_VISIBLE_DEVICES empty, nice -n 19, one at a time; logs scratch/review-135f/)

- tools/test_setup_clangcl.py: Ran 27, OK - re-run at HEAD (the report's count).
- tools/card_tests/test_stall_gate.py: Ran 31, OK - re-run at HEAD (the report's count).
- serve suite (unittest discover -s serve -t ., -X faulthandler): Ran 1795, OK, skipped=24, rc 0, 597 s -
  effective 0 errors; the coder's two disclosed p.wait(15) load-flakes (test_load_crash, test_starting) did not
  recur, as in the int-135e review's run.
- The Linux build not repeated (the house pattern): verified from its artefacts - scratch/build-135f/qfn/saguaro-qfn
  108,769,272 bytes (the report's figure exactly, built 16:50 after both merges), build-engine.log with zero
  warnings in any file the round changed except generate.cpp's one known pre-existing unused 'w' (:18269, outside
  every diff hunk), batch_read.hpp / stall_watch.hpp / their tests none, the rest the known pre-existing host
  warnings (layer.cpp x5, conversation_file.cpp x2, verify.cpp x1); binary BUILT, NEVER RUN.
- win_syntax_check: NOT runnable here, verified with which/ls only (no clang/clang-cl on PATH, no xwin splat dir
  in or reachable from the worktree) - the report's disclosure accurate; tools/test_win_syntax_check.py's live
  check is skipped without SAGUARO_WIN_SYNTAX (verified by reading); the module was not run (the plan names the
  serve suite only).
- test_card_checks (60) / test_check_monitor (16) / test_qfn_engine_stats (5): counts verified by reading; not
  re-run (not plan-named) - green at these exact bytes in the round-4 branch review (1d4b13c9f).

## GPU / Windows tests left to the manager (the report's list verified sensible and carried)

1. The real-PC stock build on the mortar win11 VM - the end-to-end F1 confirmation: engines/qfn's configure line
   carrying clang-cl, generate.cpp compiling with it, saguaro-qfn.exe coming out (expected to FAIL before the F1
   fix on a Turing-or-newer card); a pre-Turing Windows PC regression check; --check with and without LLVM.
2. win_syntax_check's live pass over the merged tree (needs the xwin splat + clang 18+), including N2's
   de-duplicated flag set and gate-read-stall's generate.cpp hunks.
3. The stall gate both cards (mortar SLOTS=4, Paul SLOTS=2): no pause line on EITHER path, beside chunks ~1 s, the
   test copy writing nothing into the install's var/, and record which read path ran ('KV staged' :21231 = the
   MULTI admission path, PP = read_part).
4. The CUDA / HIP builds (STRATA_VERSION string form) and the C++ unit modules under a tests-on build
   (stall_watch_test, batch_read_test; the 135d consolidated card list's expert_parity / native_hadamard_test /
   prefill_mmq_tab_test).
5. Running the scratch/build-135f binary (built, never run here); the full tools + serve suites in CI (windows.yml
   discovers tools/test_*.py on a Windows runner - test_setup_clangcl's platform-patched sides hold there).
6. The branches' own manager lists, verified sensible and carried by the report (the clangcl branch's FIX-REPORT
   content in history at e5162a623; gate-read-stall's at 1d4b13c9f).

## Open questions dispositioned

1. The CHANGELOG decision (no second clang-cl line): agreed. Line 27 (added by int-135e's 578138dfc for exactly
   this pending merge) carries the setup pick's outcome - "Windows: Qwen4/QFN builds from source - MSVC + CUDA, C++
   through clang-cl (LLVM)" - and the plan's "one 1.3.5 line each if missing" is satisfied; a distinct line would
   be redundant.
2. The report's N1 empty-CMAKE_C_COMPILER observation above is new to this review (the four branch reviews did not
   cover the merged tree's manual-cmake edge); it is disclosed, bounded to a path that never worked, and needs no
   pre-merge action.
3. The carried nits of the merged branches (gate-read-stall's NIT-1 'prompt chunk beside' label scope and NIT-2
   sizing-time snapshot; the clangcl branch's vision soft-pick / CUDA_PATH candidate / build-stamp items) stand as
   the branch reviews left them - disclosed, non-blocking, and unchanged by the merge (byte-identical files).

Path to merge: MERGE-WITH-NITS - the round's code is clean, both merges kept their intents whole and byte-exact,
every plan-named CPU test passes at HEAD, and N1 is a rough edge on a path that never worked with every supported
entry point unaffected and pinned. Spend the manager's list above, the stock Windows build first - it is the
end-to-end confirmation of the round's reason to exist. This file force-added past the shared exclude that names
it (:42), the house way; nothing else committed; no attribution lines.