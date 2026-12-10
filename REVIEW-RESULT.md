# REVIEW-RESULT - hip-build-warnings

**Verdict: MERGE-WITH-NITS** - the diff is one report file, no source changed, the tree is byte-identical to the
plan's base, and every load-bearing claim I could re-check reproduces. The two nits are a census count that does
not re-run exactly (§3) and the plan's fix step being unexecuted for want of a toolchain - a documented,
well-evidenced hand-off rather than a defect in the diff.

Reviewed: `git diff 4795aed287479ed3fa8e52d77aa309bc3ffecc3b..HEAD` (one commit, `895bc4c86`, +291 lines:
`REPORT-hip-build-warnings.md` only) against `PLAN-hip-build-warnings.md` and the report itself.

## What was verified (all reproduced by me, read-only, CPU-only, inside the worktree)

1. **Diff scope.** `git diff --stat` over the range shows exactly one file: `REPORT-hip-build-warnings.md`.
   No source, no CMake, no generated file touched. `serve/qfn_engine.py` is unchanged (the generated-file rule
   is not engaged); the report's claim that this tree has no `engines/qfn/serve/server.py` nor
   `tools/saguaro/extract_qfn_engine.py` is true (both absent). "Behaviour with the feature OFF unchanged /
   byte-identical paths" holds trivially. No locks, threads or stdout changes to review.
2. **The toolchain finding (report §1).** `command -v hipcc clang clang++` returns nothing (rc 1) on this host,
   consistent with "no ROCm SDK here". The report's decision not to make unverifiable speculative edits to a
   shipping engine is sound: with no HIP compiler and no CUDA-buildable `ggml.h`, neither the fix nor its
   "CUDA side identical" claim could be compile-checked here.
3. **The CPU check (report §5).** Re-ran `tools/check_hip_compat.py`: **pass, rc 0**, with the one documented
   pre-existing `SyntaxWarning` from its own source - exactly as reported.
4. **The scan counts (report §3.1, §6).** Re-ran `scratch/hipwarn/scan_unused_results.py`: 971 bare-call
   statements (`unused_results.txt`), 451 in engine sources (`unused_engine.txt`); `unused_class.count` shows
   81 debug-gated / 370 not-clearly-diagnostic - all match the report.
5. **Every file:line citation spot-checked and correct:**
   - `CMakeLists.txt:214` (`MAYA_WERROR` default OFF), `:354-356` (CUDA flags MSVC-only; HIP gets `-Wall -Wextra`),
     `:2188` (`MAYA_GGML_DIR` cache var), `:2222-2229` (FetchContent pin path), `:51` (`MAYA_ENABLE_HIP` option).
   - `cmake/hip_backend.cmake:14` (`gfx1100` in `_maya_hip_validated`), `~:100-101` (`find_package(hip CONFIG
     REQUIRED)` / `hipblas`), `~:137-149` (tests/bench `.cu` → LANGUAGE HIP).
   - `saguaro.py:3560` (`compile_engine_hip`, whose configure flags match the report's §2.1 recipe).
   - `.github/workflows/tests.yml:37-38` (check_hip_compat on push), `:147-151` (`qfn-hip-compile`,
     `workflow_dispatch`-only, `rocm/dev-ubuntu-24.04:7.1-complete`).
   - `tools/qfn/build_hip.sh`: interface matches §2.2 exactly (build dir as `$1`, `HIP_ARCHS` default gfx1201,
     `QFN_GGML_DIR` default `third_party/llama.cpp`, `TESTS=1` default, log at `$B.build.log`).
   - Recipe target names all exist: `maya` (`CMakeLists.txt:992`), `maya-ds4` (`:1009`), `maya-mm3` (`:1201`),
     `maya-hy4` (`:1221`), `saguaro-ik2` (`:1490`), `saguaro-ling` (`:1657`).
   - Source claims: `engines/qfn/src/prefill/prefill.cpp:4256`/`:4262` (`SAGUARO_HC_UPMIX_CHECK` gate, bare
     `cudaMemcpyAsync`), `:6006`/`:6011` (`SAGUARO_CVEC_FUSE_CHECK` gate, bare `cudaMalloc`/`cudaMemcpyAsync`),
     `:591` and `:929` (production result-checked convention), `engines/qfn/src/kernels/cuda/fused_gr.cu:3063-3074`
     (parity harness, `mt19937`/`normal_distribution`), `src/core/glm_fast_path.cu:1337` (checked `cudaMalloc`),
     `src/core/glm_model.cu:1518`/`:1689` (`(int) devs.size()` benign casts). All as described.
6. **Base / branch claims (report §9).** `VERSION` = `1.3.5-rc6`; `ec20e9978` is an ancestor of `4795aed28`
   (`git merge-base --is-ancestor`), so the fast-forward story holds; `895bc4c86` contains only the report.
7. **Hygiene.** `PLAN-hip-build-warnings.md`, `REVIEW-BRIEF.md`, `REVIEW-RESULT.md` are named in the shared
   `info/exclude` (lines 942/41/42 via `git check-ignore -v`), and `REPORT-hip-build-warnings.md` at line 943
   (`--no-index`), matching the report's force-add disclosure; `scratch/` is gitignored (`.gitignore:22`).
   Commit message has no `Co-Authored-By` / `Claude-Session` / `Assisted-by` lines. No secrets in the diff.
   No GPU used or buildable in the diff; the only compile artifact is the never-run `nvcc` probe
   (`scratch/hipwarn/probe.cu`, untracked).

## Findings by severity

### Nits

1. **`REPORT-hip-build-warnings.md:176-178` (§3 census) does not re-run exactly.** My re-run of the same
   tokens (`MAYA_USE_HIP` / `__HIPCC__` / `SAGUARO_ENABLE_HIP`) over `src/`, `engines/qfn/`, `include/` finds
   **132** files and **894** `#if`-style guard lines, vs the report's 129 and 871. The numbers are context-only
   and do not change any conclusion, but unlike the unused-result scans (kept as scripts under
   `scratch/hipwarn/`) the census greps were not preserved, so they are not reproducible as written. Worth a
   one-line correction or a saved script if the report is ever re-run on mortar.
2. **The plan's fix step is unexecuted** - by design, for want of a toolchain (finding 2 above). Recorded here
   so the merge is not mistaken for "the plan's build-and-fix loop is done": the authoritative before/after
   warning counts still come from the manager's mortar build (report §2 recipe, §8 list). The report's
   reasoning for not editing on a guess (§4) is sound and its precedent (sibling `hip-arch-select-audit`) is
   consistent with the tree's history.

### Observations (no action)

- Report §9's exclude-line citations (generic pattern at line 28, name at line 943): I confirmed the name at
  line 943 via `git check-ignore --no-index`; line 28 was not separately verified (the shared exclude was not
  read directly, per the same rule the report followed). Immaterial.
- The report's §2 recipe configure flags match `saguaro.py:3560`'s own `compile_engine_hip` flag set one-for-one,
  which is the strongest evidence the recipe is tree-derived rather than guessed.

## What I ran (disclosure)

`git log/diff/show/merge-base/check-ignore/status`, `grep`/`sed` reads inside the worktree,
`python3 tools/check_hip_compat.py` (CPU-only, rc 0), re-run of `scratch/hipwarn/scan_unused_results.py`
(CPU-only), `command -v hipcc clang clang++` (PATH lookup). No GPU binary built or run, no engine, no
`nvidia-smi`/`rocm-smi`, no model, nothing outside the worktree read, listed or written.

## Left for the manager (GPU / build work, per the run brief)

Unchanged from the report's §8, all needing mortar (ROCm 7 + RX 9070 XT):

1. Build all seven engines for `gfx1201` (report §2.1 root six + §2.2 QFN), `MAYA_WERROR=OFF`, capture logs.
2. `gfx1100` configure-only check (§2.3).
3. Collect + group warnings per §2.4 (uninitialised under shipped `-Wall -Wextra`; narrowing/shadowing need
   `-Wconversion`/`-Wshadow` re-runs; unused-result needs a scan if actioned at all - §3.1 found no production
   instances).
4. Fix the real ones one commit per cause, then re-verify CUDA-side behaviour parity (the check this host
   could not do), and re-report before/after counts.
5. On an AMD card: `tools/qfn/build_hip.sh`'s `ctest` parity tests and engine smokes if/when fixes touch kernel
   behaviour - none owed by this diff (no source changed).