# REPORT-int-135e - the last 1.3.5 merge round: the Windows build

Plan: PLAN-int-135e.md. Branch: saguaro/q1-int-135e. Base: saguaro/q1-int-135d at its
reviewed tip 6b22f4d10 (REVIEW-RESULT round 2, MERGE-WITH-NITS, all blocking findings and
the three cheap nits already fixed in the branch - c78404327, f8ba41a2a, 8df3c73e7,
ca83f3017, adf0cb6a0 - so no fix commits were due first). No GPU run of any kind: no
CUDA/HIP test binary, no engine run, no nvidia-smi; the engine was built, never run;
every test CPU-only with CUDA_VISIBLE_DEVICES empty. Named-path commits, no attribution
lines; scratch under scratch/ only; no path outside the worktree read, listed or written
(the plan's STATUS.md check lives outside it - see the q1-win-setup-clangcl entry below).

## What changed

1. **Base (fast-forward, no new commit).** ec20e9978 -> 6b22f4d10, the whole reviewed
   1.3.5 merge (114 files, +11261/-469): the branch was created at ec20e9978 and
   q1-int-135d was an ancestor-descendant fast-forward, so the base landed clean.
2. **Merge saguaro/q1-win-builtins** (8 manager commits, 6dd0709d7..f9e3469ec; merge
   commit "Merge saguaro/q1-win-builtins: the Windows build fixes ..."). The expected
   engines/qfn/CMakeLists.txt conflict did NOT materialise - ort auto-merged it, and both
   sides were verified kept: vs the 1.3.5 parent the merge adds only the Windows blocks
   (NOMINMAX for every target, the clang-cl /arch: feature-flag blocks), vs the
   win-builtins parent it adds only the 1.3.5 tree's additions (the ple_auto /
   kv_resident_elastic / slot_takeover / solo_in_place / kv_elastic_vram / stall_watch /
   eidle_park test registrations, the expert_parity registration guard). The other five
   files took the branch side as-is: expert.cpp + native_hadamard_test.cpp (GCC builtins
   -> portable), qsa_select.cu, moe_mmq_tab.cuh (static_asserts skipped under MSVC),
   session_log.cpp (the two turn-save entry points' Windows stubs sit beside the 1.3.5
   tree's CKPT_LIVE_REUSE work - both present, verified).
3. **saguaro/q1-win-setup-clangcl: PENDING, not merged.** The plan merges it only if it
   has passed review, checking /data/llm/logs/opencode-dev/sup/STATUS.md / ATTENTION -
   that path is outside this worktree and this run may not read outside it. Via git only:
   the branch tip e5162a623 is its own FIX-REPORT (the review's F1/N1/N2 fixes), and no
   REVIEW-RESULT commit sits after the fixes - the fixed tip has not passed review, so
   the plan's fallback applies and it is listed here as pending. When it passes: it is a
   saguaro.py / docs / tools-test / top-CMakeLists diff (find_clang_cl, the QFN configure
   line's -DCMAKE_C/CXX_COMPILER=clang-cl forwarding to the engines/qfn ExternalProject,
   docs/WINDOWS.md's LLVM prerequisite, tools/test_setup_clangcl.py, the N2 flag
   de-duplication in engines/qfn/CMakeLists.txt) - no conflict with this round's merge is
   expected beyond the engines/qfn/CMakeLists.txt closing clang-cl block (its N2 fix
   edits the very block win-builtins added; keep the N2 de-duplicated shape).
4. **Dropped the base's task report files** (93a436141): FIX-REPORT.md,
   REPORT-int-135d.md, REVIEW-RESULT.md - the cdbbb08c7 pattern.
5. **CHANGELOG** (578138dfc): the 1.3.5 line the plan names - "Windows: Qwen4/QFN builds
   from source - MSVC + CUDA, C++ through clang-cl (LLVM)" - with the body saying what
   the merged tree carries (mortar win11 VM: MSVC 14.44 hosts nvcc for CUDA 13.5,
   clang-cl 23 compiles the engine's C++; the source fixes: builtins portable, VLAs as
   std::vector, MSVC static_assert skips, NOMINMAX, per-file /arch: feature flags plus
   VPOPCNTDQ/BMI2, the session-log Windows stubs) and "Linux identical".

## Files changed (this round's own commits)

- merge commit (win-builtins): engines/qfn/CMakeLists.txt, engines/qfn/src/core/session_log.cpp,
  engines/qfn/src/kernels/cpu/expert.cpp, engines/qfn/src/kernels/cpu/native_hadamard_test.cpp,
  engines/qfn/src/kernels/cuda/qsa_select.cu, engines/qfn/src/prefill/moe_mmq_tab.cuh
- 93a436141: FIX-REPORT.md, REPORT-int-135d.md, REVIEW-RESULT.md (dropped)
- 578138dfc: CHANGELOG.md
- this report (force-added past the shared info/exclude that names REPORT-*.md, the house
  way; droppable at the next merge per the plan's "never commit REPORT/PLAN files")

## Tests run and results (all CPU-only, CUDA_VISIBLE_DEVICES empty, nice -n 19, one at a time)

- **CUDA build into a NEW dir** (the plan's Linux-unchanged proof):
  `tools/build.py scratch/build-int-135e-qfn`, rc 0 - llama.cpp fetched at the pin,
  nvcc /usr/local/cuda/bin/nvcc (CUDA 13.1) with the default g++, sm_75, engine
  scratch/build-int-135e-qfn/qfn/saguaro-qfn, 108,769,040 bytes, built never run.
  Compiler output build-engine.log: 0 errors; the only host-compiler warnings are the two
  known pre-existing ones (verify.cpp:3778 unused f, generate.cpp:18259 unused w - the
  17535 site shifted by the 1.3.5 drift) plus the pre-existing nvcc remarks (fused_gr.cu
  #177-D, iq_kernels.cu / native_mmvq.cu #128-D). Nothing in any file win-builtins
  touched (expert.cpp, qsa_select.cu, moe_mmq_tab.cuh, session_log.cpp) - Linux unchanged.
- **tools suite, full** (`python -m unittest discover -s tools -p "test_*.py"`):
  Ran 2491, errors=0, failures=3, skipped=22, 410 s. The 3 failures are the known
  Ctrl-C timing flakes (test_setup_tui x2, test_p40_sweep_disk x1 - the same set the
  135d fix run disclosed under load); re-run in isolation OK (test_setup_tui 25,
  test_p40_sweep_disk 13). test_repo_tidy GREEN this round (the dropped artefacts were
  the base's only tidy failures). The win_syntax_check live check skipped as always
  ('SAGUARO_WIN_SYNTAX=<xwin dir>:<clang> not set').
- **serve suite, full** (`python -m unittest discover -s serve -p "test_*.py" -t .`):
  Ran 1795, errors=2, skipped=24, 625 s. The 2 errors are the same two subprocess
  p.wait(15) TimeoutExpired load-flakes the 135d fix run disclosed (test_load_crash,
  test_starting); both modules re-run in isolation OK (42). Effective state: 0 errors.
- **tools/win_syntax_check.py over the merged tree: NOT RUN - cannot be.** It needs an
  `xwin splat` output dir and a clang 18+, neither in the worktree and neither reachable
  from it (the run may not go outside it); its 12-test module ran inside the tools suite
  (11 ok, the live check skipped). The live pass rides the manager (also the 135d
  review's H2 item - the session_dir.cpp Windows arm - and win-builtins' own six files).

## GPU / Windows tests left to the manager

1. The 135d report's consolidated card list stands (every branch's card runs, the real
   HIP build, the C++ unit modules under a tests-on build, the engine binary - including
   H1's card-run re-verification before the SAGUARO_SLOT_TAKEOVER default flip).
2. The fixed-tree CUDA rebuild: this round's build (scratch/build-int-135e-qfn) supersedes
   the 135d one - built at this merge's tip, 0 errors; running it is the manager's.
3. win_syntax_check live over the merged tree (xwin splat + clang 18+): the merged
   engines/qfn Windows blocks and the session_dir.cpp MSVC arm included.
4. The real Windows build on the mortar win11 VM (the win-builtins branch's own proof):
   the merged tree's engines/qfn through MSVC 14.44 + CUDA 13.5 + clang-cl 23, and
   windows.yml's CI on a push.
5. q1-win-setup-clangcl's own list once it passes review (the real-PC stock build with
   the clang-cl pick, --check with and without LLVM, the pre-Turing regression).

## Open questions

1. q1-win-setup-clangcl's review state could not be checked the way the plan says
   (STATUS.md outside the worktree); the git-only reading (no REVIEW-RESULT after the
   fix tip) says pending - if the manager's STATUS says it passed, merge it next (the
   engines/qfn/CMakeLists.txt closing clang-cl block is the one overlap with this round).
2. q1-win-docs-135 (docs/WINDOWS.md's full page + the README link) is likewise unmerged -
   the plan names only the builtins merge; win-setup-clangcl's own report raised the same
   question. Its tip is a REPORT commit only (341c3d3a8).
3. This round's CHANGELOG line describes the build the win-builtins branch proved on the
   mortar VM; the merged tree's Windows build itself has not been re-run there (question 4
   above) - if the VM build regresses on the merged tree, the line's wording stands but
   the claim needs the re-run.