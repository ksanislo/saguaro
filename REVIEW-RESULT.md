# REVIEW round 2 (local agent, read-only) - the HIP-path fix and its tests, at aa42a49fe

MERGE-WITH-NITS - nothing left to change before the manager's card re-run; the one nit is a report citation, fixable
with step 5's cleanup.

Second pass over `git diff 5aca8d37d0d7e48cead9edf0003a8997bb1e700f..HEAD` after the card round: the FIX-FIRST blocker
(`LING_EXE` stayed on `build/` while the HIP build writes `build-hip/`) is fixed in the range as 052d01e80, the
first pass' nit 1 (a committed test for that path) landed as d17161488, nit 3's citation slips as 8d21485f0, and the
card round's FIX-REPORT.md as aa42a49fe. The code files are byte-identical to what the first pass verified at
533e34507 except the test modules - since then only tools/test_setup_ling.py, tools/test_setup_amd.py and the two
reports changed - so this pass re-verifies the fix and the new tests from scratch and re-runs the plan's CPU modules.

## Verified

1. **The fix (saguaro.py:1176, 1182).** `select_build_backend` now lists `LING_EXE` in its `global` and rebinds
   `LING_EXE = BUILD / "saguaro-ling"`, the same line as every older engine; the import-time form
   (saguaro.py:812) is unchanged, and `cuda` maps `BUILD` back to `build/` / `metal` to `build-metal/`
   (saguaro.py:1177), so NVIDIA and the Mac get exactly the value they had. Every reader takes the global at call
   time: the build's `[ok] engine compiled` line via `exe_for_target` (saguaro.py:2572 cuda / :2866 hip,
   resolved fresh at :861), step 4's existence check (`saguaro.py:10721-10722`), the config's `"exe"`
   (saguaro.py:10604) and `refresh_engine`'s exe-to-target map (saguaro.py:3001). The rest of 052d01e80 is
   comments/docstrings (saguaro.py:804, 857-859, 1170-1174, 10649-10654).
2. **The new tests exercise the fix, not the mock (nit 1 closed).** `Steps.test_the_engine_path_follows_the_backend`
   (tools/test_setup_ling.py:632), `test_the_amd_build_says_the_file_it_built` (:649 - `compile_engine_hip` runs for
   real with `cmake_steps` stubbed to write the target into the `-B` folder it was configured with, and the test pins
   that folder, the `--target`, the `engine compiled:` line the patched `ok` captured,
   `exe_for_target == LING_EXE` and `LING_EXE.is_file()`), `test_the_amd_config_names_the_hip_engine` (:671, with the
   NVIDIA config re-checked unchanged) and `EnginePaths` (tools/test_setup_amd.py:131). I confirmed the
   fail-without-the-fix claim independently **without touching the tree**: scratch/r2-without-fix.py wraps
   `select_build_backend` in memory so `LING_EXE` keeps its old value - all five new test methods FAIL, on
   `.../build/saguaro-ling`, mortar's own symptom (scratch/r2-without-fix.txt); on the committed tree all pass.
   Both classes save and restore every global `select_build_backend` writes (test_setup_ling.py:510-524,
   test_setup_amd.py:136-145), so nothing leaks to the next module in a discover run.
3. **Gate OFF = unchanged.** `family_unavailable` (saguaro.py:9411) still returns `LING_HIP_PENDING` on ling+hip
   for anything but `SAGUARO_LING_HIP_TEST=1` (saguaro.py:9417-9419 - one `os.environ.get` is all an OFF run adds),
   shared by the setup and `--check` (saguaro.py:1869, 1880) and the picker rows (:2319, 2354, 2358), with the
   docs/SETTINGS.md:2184 row. No locks, threads or new stdout lines anywhere in the diff (the added lines that touch
   state are only that `environ.get` and the tests' `mock.patch.dict`).
4. **Step 1's code is unchanged since the first pass re-verified it**: the vision fix (src/ling/ling_vision.cu:520-532,
   HIP `gemm_dt` at :541) is hy4's shipping rule (src/hy4/hy4_vision.cu:446-462: `gcnArchName` decides, FP16 only on
   gfx906 / gfx10xx, `<cstring>` at ling_vision.cu:7), the NVIDIA branch compiles the same text apart from the shared
   `use_bf16` line losing its `const`, and `tools/hip_syntax_check.py:41` still mirrors the ling target exactly -
   defines `MIN_FORMS + MAYA_LING_SWIGLU` = CMakeLists.txt:1284's three, include order = CMakeLists.txt:1277-1278,
   `include` / `third_party/ggml` / `MAYA_HIPBLASLT_AVAILABLE=1` from the check's base (hip_syntax_check.py:84-87),
   with the glmd pair's only HIP compile being this check.
5. **serve/qfn_engine.py is not in the diff** (generator rule N/A); no added out-of-repo path and no secret in any
   added line; this review run left the worktree clean (`git status` empty; scratch output only).

## CPU runs here (the plan's modules, one at a time, no GPU)

* `tools/check_hip_compat.py` - rc=0, the pre-existing SyntaxWarning unchanged (scratch/r2-check-hip-compat.txt).
* `python -m unittest tools.test_setup_ling` - 36 OK (scratch/r2-test-setup-ling.txt).
* `python -m unittest tools.test_setup_amd` - 37 OK (scratch/r2-test-setup-amd.txt).

## Nits (none blocks the card re-run)

1. REPORT-l6-ling-amd.md:97 and FIX-REPORT.md:54 cite the stale CMakeLists note as "1221-1223"; the two sentences are
   CMakeLists.txt:1222-1224. Off by one in a step-5 to-do line - correct the citation when the gate drops.

## Deferred on purpose / left to the card (INFO, no action for the branch)

* CMakeLists.txt:1222-1224 stays stale until step 5: editing it re-hashes the engine sources and would rebuild every
  PC's engine for a comment (FIX-REPORT.md:54-59; first pass' nit 2, agreed).
* The vision dtype path has no host-runnable test without ROCm - the smoke must include **one picture** (a wrong GEMM
  dtype reads as nonsense about the picture, not a crash) - REPORT step 4, FIX-REPORT.md:104.
* `LING_EXE` has no `.exe` on Windows (saguaro.py:812/1182, like HY4_EXE/IK2_EXE) - pre-existing, outside this diff,
  noted in FIX-REPORT.md:74-79 for its own row.

## For the manager (GPU - nothing like this was run here; unchanged order)

`tools/hip_syntax_check.py --rocm /opt/rocm --arch gfx1100` and `--arch gfx1201` -> the mortar re-run
`SAGUARO_LING_HIP_TEST=1 ./saguaro.sh --setup --no-start --yes --model ling-3.2-air-maya-s --model-dir
/storage/llm/models/Ling-3.2-air-Maya-S` (step 4 must now say `engine compiled: <repo>/build-hip/saguaro-ling` and
pass its own check - this range is exactly that fix) -> `ling_kernels_test`, `ling_mixed_gu_test`,
`ling_mv_heads_parity_test` -> one answer **plus one picture** -> CI's `tools` + `serve` suites -> only then the
step-5 gate drop (and with it the CMakeLists note and its citation).
