VERDICT: MERGE-WITH-NITS

# REVIEW-hip-full-build-check - review of `git diff e395a2760..HEAD` against PLAN-hip-full-build-check.md / REPORT-hip-full-build-check.md

Diff reviewed: 3 commits (c29eadb7a, c99501fd8, 436cad504), 4 files: tools/hip_syntax_check.py (rewrite),
tools/test_hip_syntax_check.py (rewrite beside it), tests/ds4_index_score_tc.cu (one-line fix), the report.
serve/qfn_engine.py untouched; no generated file changed.

## What the reviewer ran (all CPU-only, all in this worktree)

- `TMPDIR=$PWD/scratch/tmp python3 -m unittest tools.test_hip_syntax_check -v` - 21 tests, OK (0.6 s).
- The manager's command, verbatim: `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
  - rc 0, green: `engines/qfn 261 of 261, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of 6,
  src/ 186 of 186, tests/ 75 of 75, tools/ 2 of 2 HIP compiles clean for gfx1201` (609 of 609; log
  scratch/review-hip-check.log). Every compile is `-fsyntax-only`; nothing links or runs, no GPU touched.
- The plan's revert proof, re-run independently: `git revert --no-commit e395a2760` then the same command -
  rc 1, failing at the scan gate with `FAIL engines/qfn: strata_exec - src/exec/stage_serve.cpp reaches
  <cuda_runtime.h>, the target does not link ${_strata_gpu_runtime_target} ...` (scratch/review-revert-check.log);
  restored with `git checkout HEAD -- engines/qfn/CMakeLists.txt`, sequencer state cleared with
  `git revert --quit`, `git status` clean afterwards.
- The coder's compile-level proof artifacts checked: the reverted tree's
  scratch/hip-syntax-rev/configure/compile_commands.json stage_serve.cpp entry carries neither the ROCm
  `-isystem` nor the force-includes; the healthy tree's does (verified by parsing both databases).
- Tree facts behind the scan spot-checked in engines/qfn/CMakeLists.txt: strata_exec's link at :1421-1424 (the
  e395a2760 fix), strata_mmq's HIP branch linking `hip::host` at :3427, the CUDA-only guards around
  strata_mmq :3036 / saguaro_kq :3168 / saguaro_kq_tab :3195 read by the guard-chain reader as decided-false
  (out of scope for the HIP build) - confirmed by running the reader over the file's 282 conditions.

## Findings by severity

### Nits (non-blocking)

1. tools/hip_syntax_check.py:164-181 - `_eval`'s `split_top` splits on AND/OR/NOT at any non-alphanumeric
   boundary, and `_` is non-alphanumeric, so a future `if` condition naming a variable that carries OR/AND/NOT
   as a substring (the tree already has `SAGUARO_ORACLE_BUILD_DIR`, `SAGUARO_ORCA_Q4KS_MMQ`, ...) would be split
   into fragments and could decide wrong. Verified no current condition in engines/qfn/CMakeLists.txt contains
   such an identifier (all 282 scanned), so no live effect today; the failure direction on a future hit is
   usually over-scan (undecided stays in scope), but a fragment that happens to name a known-True variable could
   wrongly pull a CUDA-only target into scope or push a real target out. Worth a word-boundary check that
   rejects `_` as a delimiter.
2. tools/hip_syntax_check.py:250 - `libs[toks[0]] = (kind, srcs)` overwrites on a target defined twice:
   strata_mmq is defined at engines/qfn/CMakeLists.txt:3036 (CUDA branch, explicit sources) and :3408 (HIP
   branch, `${_strata_mmq_sources}` - a variable token the scanner does not expand), so the surviving entry has
   no sources and the library is not scanned at all. The docstring at :236-237 acknowledges the under-flag and
   names the sweep as the authority, and strata_mmq's HIP branch links `hip::host` directly (:3427) so there is
   no live miss - but the merge of two definitions should union sources or at least keep the first's.
3. tools/hip_syntax_check.py:238 - the scan reads only engines/qfn/CMakeLists.txt; libraries defined in
   subdirectory CMakeLists the engine adds (sycl/ at :84, metal/, tools/vision/) are invisible to gate 1. This
   matches the plan's wording (the P4 units' libraries live in the main file) and the sweep still compiles
   whatever the configure records, but a future P4 unit placed in a subdirectory file would skip the static gate.
4. The proof was done with `git revert --no-commit` (working tree) rather than the plan's "scratch commit".
   Identical effect, and both directions re-verified by this review (above); noted only for the record.
5. tools/hip_syntax_check.py:65 - the scan accepts three runtime tokens (`${_strata_gpu_runtime_target}`,
   `strata_hip_runtime`, `hip::host`) where the plan's parenthetical names only `_strata_gpu_runtime_target`.
   The wider set is required - strata_mmq's HIP branch links `hip::host` itself (CMakeLists.txt:3427) and the
   gfx906 branch aliases `CUDA::cudart` to it (:444-445) - and the sweep compiles the authority, so this is not
   a weakening; the acceptance set matches what the tree actually links.
6. tests/ds4_index_score_tc.cu:41 - the fix value-initialises the new `edge` member false for all eight cases
   (three-value aggregate inits), so the edge-scale branch at :50 is dormant in every case. The file never
   compiled before (target EXCLUDE_FROM_ALL, CMakeLists.txt:1585, "built by name"), so nothing that builds
   today changes behaviour; but if upstream #801 meant any case to exercise the edge path, that coverage is
   silently absent rather than flagged. The report names this for the manager's call - agreed, it is the
   manager's, not the coder's.

### Informational

7. Base gap, as disclosed in the report and verified: HEAD sits on e395a2760; int-14n's tip 0bc232cfc is
   exactly one commit ahead ("1.4.0-beta.13: VERSION and CHANGELOG", no code, no file overlap with this
   branch). Push/merge is the manager's job; the merge picks that commit up cleanly.
8. tools/hip_syntax_check.py:519 - the sweep runs entries with `os.environ` + TMPDIR, not the configure's
   `info["env"]` (no shim PATH). Sound because `-fsyntax-only` never reaches amdgcn-link/bundling - confirmed
   by the green 609/609 run with the syntax toolchain - but if a future entry ever needs the device pipeline at
   syntax time, the shims would not be on that PATH.
9. Behaviour with the feature OFF: this is a check tool, not a runtime path - no engine, no server, no
   settings; the only tree change outside tools/ is the ds4 test's one-line struct fix (above), in a file that
   no build compiles. Locks/threads: the sweep's ThreadPoolExecutor workers print nothing (results collected
   and printed by main, :533-540, :579-582); no nested-acquire risk. Paths: the check writes only under
   `--build-dir` (default scratch/hip-syntax, gitignored - verified with git check-ignore) and reads the two
   plan-named toolchain roots; no secrets in the diff.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | HIP check derives per-file flags from a real CMake configure for gfx1201 (the setup's own HIP configure line) | done - c99501fd8; configure_args tools/hip_syntax_check.py:453-465; reviewer's own run green, rc 0 |
| 2 | Run -fsyntax-only per compile_commands.json entry with exactly those flags | done - c99501fd8; entry_command :489-505, sweep :516-541; 609 of 609 clean for gfx1201 in the reviewer's run |
| 3 | Without ROCm headers the check says so and fails loudly, never adding paths of its own | done - c99501fd8; prepare() :403-412 raises naming the paths; pinned by PrepareTests; synthesized include dirs come only from the user's --rocm root (:383-395) |
| 4 | Proof: revert e395a2760 -> the check fails on stage_serve.cpp | done - c99501fd8 (scratch/proof-reverted.log); re-verified by this review: rc 1 naming strata_exec - src/exec/stage_serve.cpp |
| 5 | Proof: restore -> passes | done - reviewer's own full run: rc 0, 609 of 609 (scratch/review-hip-check.log); the compile-level failure mode verified against scratch/hip-syntax-rev's database |
| 6 | Scan every engines/qfn library the P4 units added for the same broken link (a test that each whose sources reach cuda_runtime.h links the runtime target) | done - c99501fd8; scan_missing_gpu_runtime_links :231-326 + the 8 ScanTests fixtures incl. the real-tree-clean test; see nit 5 on the token set |
| 7 | Commits on the local branch (the manager pushes) | done - c29eadb7a, c99501fd8, 436cad504 on saguaro/q1-hip-full-build-check, unpushed by rule |

No item was left undone or pushed to the manager that the plan puts on the coder. The CUDA build is not named
by this plan (the tool stays HIP-only, as the plan scopes it), so there is no CUDA step to run here.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md does not exist in this worktree; no SPEC rule
bears on a build-check tool change)

## Left to the manager (GPU work, per the report - none runnable here)

- Push/merge the branch; pick up int-14n's one-commit-ahead VERSION/CHANGELOG at merge time.
- Card-host build and the GPU runtime tests this check deliberately cannot reach: the ds4_index_score_tc binary
  (and the manager's call on the edge-case coverage, nit 6), the engine's own tests, and any real link/run of
  the HIP build.