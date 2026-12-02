# FIX-REPORT (L6 card round, 12-02) - finding -> what was done

Findings taken in: the manager's card note (CARD RESULT, 4b69f3bf6, with CARD-setup-20261202.log), the reviewer's
first pass (b16c2c99d, FIX-FIRST, the same bug found in the source) and its re-review (533e34507, MERGE-WITH-NITS,
nits 1-4). Nothing here ran a GPU: the CPU list and the manager's list are at the end.

## FIX-FIRST - "Ling's setup path still names build/" (card note; review b16c2c99d blocker)

**Fixed: `saguaro.py:1176` + `:1182` (commit 052d01e80).** `select_build_backend` rebinds `LING_EXE` from `BUILD`
alongside `BUILD/EXE/STAMP/DS4_EXE/MM3_EXE/HY4_EXE/IK2_EXE` (QFN already followed, through `qfn_exe()`, which
recomputes per call). One line, plus the docstrings/comments of the constant, `exe_for_target` and `set_up_ling`
saying the folder follows the backend. What that rebinds, because all three read the global at call time:

* the build's line: `compile_engine_hip` / `compile_engine` print `exe_for_target(target)` (`saguaro.py:2866` /
  `:2572`) - on AMD it now says `build-hip/saguaro-ling`, the file `cmake --build build-hip --target saguaro-ling`
  wrote (mortar's run said `build/saguaro-ling`, a path nothing writes).
* step 4's check: `set_up_ling`'s `if not LING_EXE.exists()` (`saguaro.py:10721`) - the `[X] the engine was not built`
  that stopped the run after an rc=0 build.
* the config's `"exe"`: `write_config_ling` (`saguaro.py:10604`), and `refresh_engine`'s own exe→target map
  (`saguaro.py:3001`), so a start of that config refreshes the right target in the right stamp.

Behaviour with the feature OFF / on NVIDIA and the Mac: unchanged - `cuda` maps `BUILD` to `build/` and `metal` to
`build-metal/`, so the rebound `LING_EXE` is exactly the value the import-time assignment gave (`build/saguaro-ling`).
The gate is as it was: `family_unavailable` still returns `LING_HIP_PENDING` on hip unless `SAGUARO_LING_HIP_TEST=1`
(the card note said keep it; untouched). No lock, thread or new stdout line; the CHANGELOG gains nothing (Ling on AMD
is still refused by default, so no user-visible change to announce).

## "check the '[ok] engine compiled' line names the real file"

It is the same path object (`exe_for_target(target)`), so the fix above is the fix; no second source of the string
exists to reconcile. Rather than harden the message, the new test pins it against a build that really writes a file:
`Steps.test_the_amd_build_says_the_file_it_built` runs the real `compile_engine_hip` with `cmake_steps` stubbed to put
the target into the folder it was configured with, then asserts the `-B` folder, the `--target`, the printed
`engine compiled:` line, `exe_for_target(...) == LING_EXE` and `LING_EXE.is_file()` - i.e. the line, step 4's check
and the compiler's product are one path.

## "add a test in tools/test_setup_ling.py / test_setup_amd.py for the HIP path" (also nit 1)

**Done: commit d17161488**, four tests:

* `tools/test_setup_ling.py` `Steps.test_the_engine_path_follows_the_backend` - `select_build_backend("hip")` gives
  `build-hip/saguaro-ling`, `"cuda"` gives `build/saguaro-ling`, both straight and through `exe_for_target`.
* `Steps.test_the_amd_build_says_the_file_it_built` - as above.
* `Steps.test_the_amd_config_names_the_hip_engine` - `write_config_ling` behind the real `select_build_backend`: an
  AMD config's `exe` is the `build-hip` file; the NVIDIA config's is still `build/saguaro-ling`. (`Steps.write`
  gained `backend=`; `backend=None` keeps every existing call's shape, so the 33 older tests are untouched.)
* `tools/test_setup_amd.py` `EnginePaths` - every family in `FAMILIES` has its engine inside the backend's folder
  (hip and cuda), `STAMP` with it, plus the step-4 check of the folder the HIP build wrote. All of them restore the
  module globals `select_build_backend` writes, so nothing leaks into the next test module.

They are tests of the fix, not of the mock: with the `LING_EXE` line taken out of `select_build_backend` again all
four fail, three of them quoting the card's own wrong path (`.../build/saguaro-ling`).

## Nit 2 - CMakeLists.txt:1221-1223 still says the HIP path "has never been compiled"

**Not changed, on purpose.** The note is stale, but `CMakeLists.txt` is in `S.ENGINE_SOURCES`: editing a comment
re-hashes the engine sources and every PC's next start recompiles its engine, on every backend, to fix three comment
lines - during the very card re-run that must test the fixed code. The re-review asked for it in step 5's cleanup
too, so it is written into `REPORT-l6-ling-amd.md` step 5 (with the reason) and lands with the gate drop.

## Nit 3 - the report's two citation slips

**Done: commit 8d21485f0** (which also makes `REPORT-l6-ling-amd.md` ride the branch, `git add -f`, the house way -
it was excluded and untracked). `cudaSetDeviceFlags` is `src/ling/ling_model.cu:1023-1024` inside
`#ifndef MAYA_USE_HIP`, not `ling_main.cu:1023`; step 2 no longer claims the CUDA branch is "untouched text" - it
says what is unchanged (the same compiled text apart from the shared `use_bf16` line losing its `const`). The same
commit adds the card round to step 3 and the four tests to the CPU list.

## Nit 4 - the vision dtype fix has no host-runnable test

Nothing to do here: it needs a HIP build and a picture. Kept in the manager's list as the report's step 4 - one
answer **plus one picture**, since a wrong GEMM dtype reads as nonsense about the picture rather than a crash.

## Also noticed, not touched

`LING_EXE` has no `.exe` suffix on Windows (`saguaro.py:812`, like `HY4_EXE`/`IK2_EXE`) while `LING` is offered on
Windows NVIDIA (L3) - `EXE`/`DS4_EXE`/`MM3_EXE`/`qfn_exe()` do add it, so CMake's `build/saguaro-ling.exe` is not the
file step 4 looks for there. Pre-existing since the u84b intake, outside this diff, and a change to it is a change to
the NVIDIA/Windows path the plan's step 2 protects: left for its own row, no test here claims it works.

## CPU runs here (one module at a time, no GPU, nothing outside the worktree)

* `tools/check_hip_compat.py` - rc=0 (after the fix; the diff touches no CUDA/HIP source).
* `python -m unittest tools.test_setup_ling` - 36 OK (was 33).
* `python -m unittest tools.test_setup_amd` - 37 OK (was 35).
* `py_compile saguaro.py` clean; the two test modules import clean.
* The fix's coverage check: `select_build_backend` reverted in the worktree → `test_setup_amd` FAILED (2),
  `test_setup_ling` FAILED (3), then `git checkout -- saguaro.py` back to the committed fix.
* Not run (the plan names only these modules): the rest of the `tools` suite - `test_bench`,
  `test_maya_refresh_targets` and `test_maya_metal` also exercise the engine paths / `select_build_backend`, and CI
  runs them; `test_maya_metal` already leaves the backend globals pointed at its temp root, which is why my new
  tests restore them themselves.

## Left to the manager (GPU / ROCm - nothing like this was run here)

1. `python tools/hip_syntax_check.py --rocm /opt/rocm --arch gfx1100` and `--arch gfx1201` (ROCm 7.1's clang; the
   glmd pair's first HIP compile ever).
2. The card re-run: `SAGUARO_LING_HIP_TEST=1 ./saguaro.sh --setup --no-start --yes --model ling-3.2-air-maya-s
   --model-dir /storage/llm/models/Ling-3.2-air-Maya-S` on mortar - step 4 should now say
   `engine compiled: <repo>/build-hip/saguaro-ling`, pass its own check, and go on to steps 5-8; the config's `exe`
   should be that same path.
3. The HIP-built ling ctests on the card: `ling_kernels_test`, `ling_mixed_gu_test`, `ling_mv_heads_parity_test`
   (`ling_unit_test` is CPU).
4. The smoke under the switch: one answer, **plus one picture** (the vision tower's BF16/FP16 dtype rule).
5. CI's `tools` + `serve` suites (this run stayed on the two named modules).
6. Only after 1-4 pass: step 5's gate drop (`family_unavailable`'s ling+hip branch and `LING_HIP_PENDING` deleted,
   `docs/AMD_SAGUARO.md`'s table, the MODELS.md row, the two pins in `test_setup_amd.py` / `test_setup_ling.py`, the
   stale CMakeLists.txt:1221-1223 note, the release notes), and `SAGUARO_LING_HIP_TEST` goes with the branch.
