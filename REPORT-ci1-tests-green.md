# CI1 - make tests.yml green (REPORT-ci1-tests-green.md)

Ken turned Actions back on (11-30); every push runs `.github/workflows/tests.yml` again. The manager's local
run of its python job on a clean checkout of dev had two red steps and six red tests. Every step of the python
job now passes on a clean checkout, verified here in `scratch/ci` (`git worktree add` of each fix's HEAD, so
this worktree's untracked files could not hide anything) with a fresh venv built from the workflow's own pip
line (`numpy jinja2 regex pyyaml tqdm psutil 'jsonschema>=4.18,<5'`) and llama.cpp's gguf-py checked out at
the pin `3cf03257f219afbe7334045ff7c6a06ac68c627d` the way the workflow's second step does. (This box only has
CPython 3.13.5; the workflow pins 3.12 - every run below is green on 3.13, see the open questions.)

One commit per failure. Each entry: failure -> cause -> fix.

## 1. Step "GLM memory policy and RAM planner" - compile error

- **Failure:** `c++ ... tests/glm_memory_test.cpp` died on `src/core/glm_memory.hpp:3: 'maya/platform/env_switch.hpp':
  No such file or directory`.
- **Cause:** the header chain reaches the installed-tree header under `include/`, and the workflow's compile line
  had no `-I` for it. The header is right (`include/maya/platform/env_switch.hpp` is the file the engine ships);
  the WORKFLOW line was the wrong side, exactly as the plan said.
- **Fix:** `tests.yml:38` gains `-Iinclude` and nothing else - `grep '#include'` on env_switch.hpp shows only
  `<cstdlib>`, and the line compiles clean with that one flag.
- **Verified (clean checkout):** `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Iinclude
  tests/glm_memory_test.cpp` + run -> "GLM memory policy checks passed (CPU only)". Commit `518631520`.

## 2. tools discovery - ERROR test_iq_pack

- **Failure:** `ERROR test_iq_pack` (import-time) on a clean checkout; 1512-test run red.
- **Cause:** the module import ran `_paths.add_gguf_py()`, and `tools/_paths.py:21` `sys.exit()`s when
  `third_party/llama.cpp/gguf-py` is not there - it is a BUILD ARTEFACT (setup.py clones it), not a pip package,
  and a bare clean checkout has no `third_party/llama.cpp`. unittest turns that exit into a loader ERROR.
  On Actions the workflow's own gguf-py checkout step puts the directory back, which is why this only bit the
  local clean run. Reproduced both ways here: with gguf-py the 9 tests PASS; without it the old code errored.
- **Fix (the skip, not a pip line):** the tests genuinely need gguf-py (they write fixture GGUFs with
  `GGUFWriter`/`quants`), so the file now skips cleanly without it - the exact `_probe_gguf()` pattern
  `tools/test_ds4_ref_gguf.py` already uses (installed `gguf`, then `GGUF_PY`/`SAGUARO_GGUF_PY`, then `_paths`;
  `None` -> `@unittest.skipIf` on the class). tests.yml stands as-is: on CI the checkout step keeps running the
  9 tests for real.
- **Verified:** clean worktree with gguf-py: `Ran 9 tests OK`; without it (directory moved away):
  `Ran 9 tests OK (skipped=9)`, no ERROR. Commit `34c442f78`.

## 3. tools discovery - test_maya_hip.HipSetupTests.test_discrete_r9700_defaults_unchanged

- **Failure:** the whole-env dict the test pins for a discrete R9700 lacked one key the setup now writes:
  `SAGUARO_GLM_ELASTIC: "0"`.
- **Cause:** the CODE is right and the TEST was the stale side. `62a8b862b` (11-28) added the write to
  `write_config`'s HIP block (`saguaro.py:4186`): elastic contexts/K-V are 1.2.5 default-ON and CUDA-only
  (`src/core/glm_multi.cu`), so every AMD config states off explicitly rather than letting the engine's fallback
  decide - the commit message and the in-code comment both say so. The test that pins "discrete defaults" was
  not updated with it.
- **Fix:** the pinned dict gains `"SAGUARO_GLM_ELASTIC": "0"` with a why-comment. It is the only whole-env-dict
  assertion for the HIP path in tools/.
- **Verified:** `tools/test_maya_hip` 64 OK (clean worktree and this tree). Commit `e3adadddf`.

## 4-7. tools discovery - the rename gate over the real tree (test_rename_upstream)

`rename_upstream.py --check`, `rename_env.py --check` and `rename_internal_maya.py --check` all exited 1 over
the committed tree, and M1's line-check failed. Per the plan, each finding says which side was wrong.

- **Finding 4 - the TREE (`0946b2593`): `STRATA_SM60_PERF` -> `SAGUARO_SM60_PERF`.** The sm_60 (Tesla P100)
  table's off switch in engines/qfn's `nv_defaults` came over from the vendored QFN product (`f5ec61040`) with
  the product's own prefix and missed the 1.2.x settings sweep: `rename_env`'s rule is "the settings are
  SAGUARO_*, no aliases", and its three sibling switches beside it are all `SAGUARO_*`. The name reached 4
  places - the `off()` read and the start-up `off_name` in `engines/qfn/src/core/nv_defaults.cpp`, the
  `unsetenv` in `nv_defaults_test.cpp`, the switch list in `engines/qfn/include/strata/core/nv_defaults.hpp`
  and the `docs/SETTINGS.md` table row - renamed in all four (grep: nowhere else; `SAGUARO_SM60_PERF` existed
  nowhere, so no collision).
- **Finding 5 - the GATE (`2eaefa7b5`): the settings pass now honours the shared exception list.**
  `tools/test_setup_qfn.py` quotes the removed CMake gate by its real name twice - the docstring "its
  `STRATA_EXPERIMENTAL_SM60` gate is gone" and the `assertNotIn` that keeps it out of the top CMakeLists (the
  next line checks the bare `EXPERIMENTAL_SM60`, both spellings). `rename_rules.EXC_TEXT` already lists it as
  kept-and-reported, but only the internal family applied the mask, so `rename_env.plan()` read the assertNotIn
  string as a quoted-key proof and wanted to rename both mentions into a name that never existed (a renamed
  assertNotIn would assert a fiction). `plan()` now computes each file's EXC_TEXT spans: inside them a use is
  neither proof nor renameable, and prints as kept ("exception list"). The names here are RIGHT, so the
  allow-list is what got honoured.
- **Finding 6 - the GATE (`2c1ee6bc2`): the internal family stops at engines/qfn's own tree even when OUR files
  point into it.** `R_INC`/`R_DIR` rewrote the docstring path `engines/qfn/include/strata/program/read_progress.hpp`
  in `serve/test_read_rate_true.py` to `include/maya/...` - a file that does not exist. engines/qfn is
  `INTERNAL_SKIP_PATHS` and its CMake project keeps `strata` (`test_the_qfn_tree_itself_stays` holds that), so
  the path mention is a correct reference, not residue; the two rules gained the lookbehinds their siblings use
  (`(?<!engines/qfn/)` on R_INC, `(?<!qfn/)(?<!qfn/include/)` on R_DIR). grep: that docstring was the only
  non-skipped mention in the tree.
- **Finding 7 - the TEST (`3d4c350c8`): M1's `test_name_and_brand_lines_match_our_commit` bench-line entry now
  pins `docs/RELEASE-CHECKS.md` to its intake commit.** The tool was right; the working copy moved:
  `27f3266e0` (P124n nit 8) reworded "All three sit on `./saguaro.sh --bench`" to "The first three" (the table
  grew a fourth tool) and re-wrapped the sentence, so the line stopped equal to what the rename layer produces
  from v1.1.78's text - prose the tool is not asked to undo. The entry compares against
  `committed(rel, "b2e85aa52")` (new helper mirroring `upstream()`; `git show` proves the line there is
  byte-equal to the tool's output and the needle unique); the other four needles stay at HEAD.
- **Verified:** all three `--check`s exit 0; `tools.test_rename_upstream` 37 OK.

## 8. Server tests - no failures found

`python -m unittest discover -s serve -p "test_*.py" -t .` (the workflow's command, same fresh venv, clean
worktree at the fixes' HEAD): **Ran 1330 tests, OK (skipped=17)**, exit 0. The manager's run had not finished;
mine found nothing to fix, so nothing was changed. Notes: `serve/test_dashboard.py:2253` carries a pre-existing
`SyntaxWarning: invalid escape sequence '\/'` (informational - CI has no -W error) and the runs print the usual
scripted `[saguaro]` engine chatter.

## 9. Job qfn-hip-compile - checked by reading (no ROCm box here)

Steps vs `tools/qfn/build_hip.sh` as it is after the SAGUARO_* renames - **consistent, no change made**:
script path/name right; the build dir is `$1` and the step passes `"$RUNNER_TEMP/build-qfn-hip"` (fresh runner,
so the script's refuse-to-reuse `[ -e $B ]` guard cannot fire; its `<dir>.cmake.log`/`.build.log` land beside
it in RUNNER_TEMP); `ROCM=`/`HIP_ARCHS=` are real env knobs with those defaults; `QFN_GGML_DIR` defaults to
`third_party/llama.cpp` and the script requires its `ggml/CMakeLists.txt` - the job's llama.cpp checkout there
is NOT sparse (unlike the python job's gguf-py-only checkout), so it passes; the five `-DSAGUARO_*` options the
script configures all exist in `engines/qfn/CMakeLists.txt` (lines 86, 87, 135, 912, 1845); `TESTS=1` (default)
builds `all` so the step name "and its tests" holds; target `strata` carries `OUTPUT_NAME saguaro-qfn`
(:859), matching the script's `[ -e $B/saguaro-qfn ]`; the image's `/opt/rocm/llvm/bin/clang++` is what the
script checks for; the apt step installs the cmake/ninja/git the script needs. The job stays
`if: github.event_name == 'workflow_dispatch'` (Ken's ~20 GB image call). I could not pull
`rocm/dev-ubuntu-24.04:7.1-complete` or compile HIP here - that leg still has never run.

## Runs (all in the clean worktree, one module/step at a time)

- check_hip_compat: OK (its own eval prints a harmless SyntaxWarning).
- GLM (-Iinclude), ds4 rows + stub, ling unit, hy4 TP: all print their pass lines.
- serve discovery: **Ran 1330, OK (skipped=17)**.
- tools discovery: **Ran 1520, OK (skipped=67)**, exit 0 (was FAILED failures=5 + the import ERROR).
- `tools/saguaro/rename_upstream.py|rename_env.py|rename_internal_maya.py --check`: all exit 0.

## Open questions

- The workflow pins Python 3.12; this box has 3.13.5 and everything above is green there - the 3.12 run is CI's
  first, and the only version-sensitive thing I saw was unittest wrapping `sys.exit`-during-import into a
  loader ERROR (that path is now skipped-over anyway).
- test_iq_pack's skip means a silently missing gguf-py checkout step would now pass CI with the 9 tests skipped
  (the ds4_ref_gguf precedent). Keep an eye on the job's skip count, or assert gguf-py's presence in the step.
- The rename gate still PRINTS two collisions left for review (MAYA_LINK_PICK in `src/mm3/mm3_link.cuh`,
  STRATA_LOGPOS) - "left as they are" by design, they do not fail `--check`; nobody has triaged them.
- `docs/DIVERGENCE.md:661` cites "tests.yml:53" for the qfn-hip-compile job; the job moved to line 73.
  Docs-only, left for the next DIVERGENCE touch.
- `serve/test_dashboard.py:2253`'s `\/` escape wants a raw-string one-character fix sometime.
- The actual gfx1201 HIP compile (job 2) and the ctest parity run on a card still have no evidence from CI.
