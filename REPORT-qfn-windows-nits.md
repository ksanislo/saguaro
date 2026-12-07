# REPORT-qfn-windows-nits.md

The Sonnet review's LOW findings on saguaro/qfn-windows (plan: `PLAN-qfn-windows-nits.md`; base `b7e7fc391`,
verdict MERGE). Five steps, each committed on its own with named paths and no attribution lines. Linux behaviour is
preserved: every change is Windows-only, comment-only, docs, or behaviourally dead. No GPU was run here - the cards
serve other work; the GPU / Windows tests are listed for the manager below.

## Setup note

The worktree branch `saguaro/q1-qfn-windows-nits` was cut at `0c4602e87`, an ancestor of the plan's base. It was
fast-forwarded (`git merge --ff-only saguaro/qfn-windows`) to the plan's base `b7e7fc391` before any change, so the
files the plan names were present - the "built for Windows, being tested" wording step 2 rewrites and the mm3 refusal
step 3 restores were both introduced / removed by `b7e7fc391` itself.

## What changed (per step)

### Step 1 - layer.cpp: a refused registration gives its commit charge back (Windows only)

`engines/qfn/src/core/layer.cpp`, the three `commit_range`-then-`cudaHostRegister` sites of the elastic K/V host
copies: the prefix grow (`host_prefix_reregister_locked`, ~978), the prefix walk-down retry (~1038) and the pieces
grow (`qsa_host_grow`, ~1224). On Windows a range is committed (`VirtualAlloc MEM_COMMIT`) before it is registered;
when the registration (`cudaHostRegister`, i.e. `hipHostRegister` through the HIP shim) then fails, the committed
pages stayed charged - the pressure monitor read RAM the run no longer used. In the pieces path it was worse: the
give-back loop below only walks already-pinned pieces, so the refused piece's charge was never returned at all. Each
site now calls `strata::platform::discard_range` on the range when the registration after a successful commit fails,
inside `#if defined(_WIN32)`. Linux is untouched: `commit_range` is a no-op there (always true) and the discard sits
inside the Windows guard; the ternary-to-if/else restructure is semantically identical on Linux.

### Step 2 - the Windows note says plainly what is true

`saguaro.py` and `docs/WINDOWS.md` (and the repeats in `SETUP.md`, `AMD_SAGUARO.md`, `HY4-FLASH.md`) called the
engines "built for Windows and being tested" / "the sources compile for Windows". Nothing has been compiled by real
MSVC yet - `tools/win_syntax_check.py` only syntax-checks from Linux against the MSVC / Windows SDK headers. The
wording now says the engines are **written for Windows, not yet built or run on a Windows PC**:

- `saguaro.py`: `windows_being_tested`'s warning and docstring, the module docstring (the qfn and hy4 rows),
  `hy4_about`, and `set_up_hy4`'s docstring.
- `docs/WINDOWS.md` (the Qwen4 / Hy4 section), `docs/SETUP.md` (the platform row and the Qwen3.8-Flash-Next line),
  `docs/AMD_SAGUARO.md` (the Windows section), `docs/HY4-FLASH.md` (the GPU row and the Windows note).
- The tests that pin the wording follow: `tools/test_setup_qfn.py` (the Windows-note test) and
  `tools/test_setup_hy4.py` (the offered test).

### Step 3 - MiniMax's Windows refusal restored (out of the branch's scope)

`saguaro.py` `check_pc`: the `mm3 and WIN and not MM3_ALL_PLATFORMS` fail that `b7e7fc391` removed as "dead since
MM3_ALL_PLATFORMS" is restored exactly as it was, together with its comment above `MM3_ALL_PLATFORMS` and
`tools/test_setup_mm3.py`'s `test_windows_waits_for_the_switch`. Its removal was out of this branch's scope (the
branch is qfn / hy4 on Windows). No shipped configuration changes behaviour: the refusal is gated on `WIN` (false on
Linux) and on `not MM3_ALL_PLATFORMS` (`MM3_ALL_PLATFORMS` is True, so it is dead on Windows too) - it only fires if
someone sets `MM3_ALL_PLATFORMS=False` on Windows.

### Step 4 - host_split's Windows comment tells the truth

`src/hy4/hy4_model.cu` ~956: the comment said the caller falls back to `cudaHostAlloc`, but the only caller
(`plan()`, ~3493-3498) sets `err` and returns false when `host_split` answers nullptr. With
`SAGUARO_HY4_TP_PART_NODES=1` on Windows the load therefore refuses ("the partials could not be placed by node"); it
does not fall back. The comment now says so - the plan's first option. The fallback was not implemented: it would
swap a clear refusal for quiet non-node memory on a box the user explicitly asked to place by node. Comment-only: no
code, no Linux behaviour change.

### Step 5 - win_syntax_check.py removes its stub dir

`tools/win_syntax_check.py`: the `mkdtemp(prefix="winsyn-")` dir holding the curand / `cuda_profiler_api` stubs for a
trimmed CUDA toolkit is now a `tempfile.TemporaryDirectory`, cleaned up in a `finally` after the clang sweep (the
`cover_audit.py` pattern), so repeated `--cuda` runs no longer litter the temp dir. The stub is still on the include
path for every check; the exit code is unchanged.

## Files changed (11)

| file | step |
| --- | --- |
| `engines/qfn/src/core/layer.cpp` | 1 |
| `saguaro.py` | 2, 3 |
| `src/hy4/hy4_model.cu` | 4 |
| `tools/win_syntax_check.py` | 5 |
| `docs/WINDOWS.md`, `docs/SETUP.md`, `docs/AMD_SAGUARO.md`, `docs/HY4-FLASH.md` | 2 |
| `tools/test_setup_qfn.py`, `tools/test_setup_hy4.py` | 2 (wording pins) |
| `tools/test_setup_mm3.py` | 3 |

Diff vs base `b7e7fc391`: 11 files, +84 / -48.

## Commits (one per step, named paths, no attribution lines)

- `169739121` - step 1 (layer.cpp commit-charge give-back)
- `40f98b721` - step 2 (the honest Windows note + its test pins)
- `26e393891` - step 3 (mm3 refusal restored)
- `ecb0a50c5` - step 4 (hy4 comment truth)
- `e6d98cc26` - step 5 (win_syntax_check stub-dir cleanup)

## Tests run and their results

Repo root, `/opt/llm/saguaro/.venv/bin/python`, `CUDA_VISIBLE_DEVICES=`, one module at a time. The four modules the
plan names:

| module | result |
| --- | --- |
| `tools.test_setup_mm3` | **37 OK** (includes the restored `test_windows_waits_for_the_switch`) |
| `tools.test_win_syntax_check` | **9 OK**, 1 skipped (the live xwin/clang check needs `SAGUARO_WIN_SYNTAX`, not set here) |
| `tools.test_setup_qfn` | **217 OK**, 1 skipped (a `ResourceWarning` is printed - pre-existing; the run is OK) |
| `tools.test_setup_qwen4` | **106 OK** |

Builds - compile-only, no GPU run, under `nice -n 19`:

- **QFN sm_75 into a NEW dir** (`scratch/build-qfn-windows-nits`; the setup's own getter fetched llama.cpp at the pin
  `3cf03257f`): the engine compiled and linked (ninja reached `[198/198]`, ending in the `saguaro-qfn` link) -
  `scratch/build-qfn-windows-nits/qfn/saguaro-qfn`, 108 MB. `layer.cpp` was compiled
  (`CMakeFiles/strata_engine.dir/src/core/layer.cpp.o`). The five `layer.cpp` warnings are at lines
  609 / 3248 / 3319 / 3611 / 3761 - all outside the edited ranges (977-989, 1046-1056, 1239-1249), which produced no
  warnings: pre-existing, not from this change.
- **The hy4 object with nvcc**: `CMakeFiles/maya-hy4.dir/src/hy4/hy4_model.cu.o` built via the `CUDA_COMPILER` rule
  (`--generate-code=arch=compute_75,code=[compute_75,sm_75]`), 1.9 MB. Its warnings (`hy4_model.cu:8773` / `:8845`,
  `mm3_os.hpp:168`) are far from the comment-only edit at 956-957: pre-existing, not from this change.

Step 5 smoke check (from Linux, a fake clang, `TMPDIR` under `scratch/`): the `winsyn-*` stub dir is created and
passed to clang, then removed - the temp dir is empty afterwards.

Not run here (not among the plan's four modules): `tools.test_setup_hy4` - its wording pin was updated and
`py_compile`'d clean, but the module is not a plan-named check, so it was not run. The manager may want to run it.

## GPU / Windows tests left for the manager

Nothing here ran a GPU, the engine, or `nvidia-smi`. For the manager:

1. **The real-hardware test the reworded note now defers**: build `saguaro-qfn` and `saguaro-hy4` with MSVC on a
   Windows PC and run them on a Windows GPU (NVIDIA CUDA 12.8, sm_75+; and/or the AMD HIP SDK) - they are "written for
   Windows, not yet built or run on a Windows PC". `.github/workflows/windows.yml` is the compile-only CI for this and
   has never gated a run.
2. **Step 1's fix is Windows-only (`#if _WIN32`) and cannot be exercised on Linux**: on a Windows PC, run
   `saguaro-qfn` with the elastic K/V host copy (`SAGUARO_KV_HOST_ELASTIC` on, the default) under memory pressure that
   makes `cudaHostRegister` fail after a successful commit, and confirm the range's commit charge is returned
   (`VirtualFree MEM_DECOMMIT`) - the commit-left / pressure reading should track true use, with no leak across
   repeated grow refusals. The HIP path (`hipHostRegister`, via the shim) takes the same fix.
3. **No Linux GPU regression is possible from step 1** (the change compiles out on Linux); the existing elastic-K/V
   card tests are unaffected by it.

## Open questions

1. `docs/MODELS.md` still says Qwen3.8-Flash-Next is "Linux (not Windows)" / "not built for Windows" (line 43) and
   "Windows is refused: `saguaro-qfn` is not built there yet" (line 341) - it contradicts the 1.3.5 Windows offering
   just like the files step 2 fixed. `MODELS.md` is not among the plan's named files, so it was left untouched. Should
   it get the same "written for Windows, not yet built or run" wording?
2. `windows_being_tested` (and the two test method names) still carry "being_tested" although the note now says "not
   yet built". The plan asked to fix the wording and the tests that pin it (done), not to rename; a rename is
   cosmetic and would ripple through callers. Left as-is.
3. The base commit `b7e7fc391`'s message and its CHANGELOG line still say "built for Windows, being tested" -
   historical; the plan did not ask to rewrite history or the CHANGELOG.
4. `tools/test_setup_hy4.py` was updated but not run (not a plan-named module) - see above.
5. Build artifacts left in the worktree, all git-ignored: `third_party/llama.cpp` (the fetched pin),
   `build-engine.log`, `scratch/build-qfn-windows-nits`. Harmless; the manager may clean `third_party/llama.cpp` if
   not wanted.

## Linux identity

The plan requires Linux behaviour to stay byte-identical. Step 1's added lines are inside `#if defined(_WIN32)`
(compiled out on Linux) and its ternary-to-if/else restructure is semantically identical on Linux (`commit_range` is
always true there); the sm_75 Linux build compiled and linked clean. Step 3's restored refusal is gated on `WIN`
(false on Linux) and is dead under the shipped `MM3_ALL_PLATFORMS=True`. Steps 2 and 4 are docs / comment. Step 5 is a
Linux-side tool's temp-dir cleanup (no engine behaviour). No Linux engine behaviour changes.