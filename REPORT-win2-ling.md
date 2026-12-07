# REPORT-win2-ling.md

Saguaro 1.3.6 · item C of `PART2-ALL.md`: `saguaro-ling` (Ling-3.2-air) builds and is offered on **AMD under Windows**.
Base `saguaro/dev`. Two code commits, both named-path, no attribution lines; no GPU touched (no CUDA/HIP test
binaries, no engine run, no nvidia-smi); nothing outside the worktree read, listed or written; scratch/ (gitignored)
holds the verification artifacts and is not committed; PLAN-win2-ling.md left uncommitted, as the plan asks.
This report is force-added past the shared `info/exclude` that names it - the house way.

## What changed and why

### Commit 45c9b27bd - CMakeLists.txt: the WIN32 gate is lifted (plan clauses 1, 2, 4)

- **The gate.** The build condition's `MAYA_ENABLE_HIP AND NOT WIN32` became `MAYA_ENABLE_HIP`, so a Windows HIP
  build compiles `saguaro-ling` exactly as the Linux one does, and the `"Saguaro: saguaro-ling not built for AMD on
  Windows for now"` status line went with it. `option(SAGUARO_LING_WINDOWS ...)` (:1596) now reads "Build saguaro-ling
  on Windows (NVIDIA and AMD)" - nothing in `.py`/`.md`/`.yml` pinned the old string. The comment block above the
  gate (:1592ff) now says AMD on "Linux and Windows", "NVIDIA with MSVC + CUDA and AMD with the HIP SDK (ROCm's
  clang for the host code too, and its ROCm root and device-library flags, as the setup hands them to the whole
  build - saguaro.py's `compile_engine_hip`)"; the comment at the `_ling_os` block (~:1605) records that the setup
  offers Ling on one AMD GPU under Linux "- and on Windows too since 1.3.6, written for Windows, not yet built or
  run on a Windows PC."
- **Forwarding ROCm clang + HIP flags: no code needed.** `saguaro-ling` is an in-tree `add_executable`, and
  saguaro.py's `compile_engine_hip` hands the *one* top-level configure `CMAKE_C_COMPILER` / `CMAKE_CXX_COMPILER` /
  `CMAKE_HIP_COMPILER`, `CMAKE_HIP_FLAGS` and the ROCm root for the whole build, so the target takes them the way
  every other in-tree engine's does. Only `engines/qfn` is an `ExternalProject_Add` sub-build (CMakeLists.txt:2617,
  :2651) and 1.3.5 had to pass them down to it (`_qfn_hip_extra`); a comment at the gate records this so nobody
  copies the qfn plumbing here.
- **The GPU-VMM K/V growth has no HIP-on-Windows API path.** On Windows the `check_cxx_source_compiles` probe for
  `hipMemCreate` / `hipMemMap` is not run at all and `SAGUARO_LING_HIP_VMM` stays undefined, so
  `src/ling/ling_vmm.hpp` keeps its stub branch and the engine keeps the whole-carve static caches it has always
  kept on AMD. The configure says so in one line (:1680, "Saguaro: HIP on Windows has no hipMemCreate / hipMemMap -
  saguaro-ling keeps its K / V one carve") and the engine's startup line says why at the load
  (`src/ling/ling_model.cu:1243-1273`, `ling elastic: kv=off (no HIP virtual memory management)` - already
  written for exactly this case; no engine source changed). The probe block's `if(TARGET hip::host)` became an
  `elseif(TARGET hip::host)` under the new `if(WIN32)` skip, and the final `else()` became `elseif(NOT WIN32)`
  (Windows said so above; here a ROCm that ships no VMM) - its text unchanged.
- **Linux identical.** The condition change is a no-op where `WIN32` is false (HIP was already allowed on Linux)
  and the VMM's Windows case sits behind `WIN32`.

### Commit 89072faa5 - the setup offers it (plan clause 3), 4 files

- **tools/ling_fit.py** - `unsupported()` (:379) drops the hip branch's
  `"Ling-3.2-air on AMD runs on Linux only for now; on Windows saguaro-ling runs on NVIDIA GPUs only"` refusal: a
  Windows HIP PC is now judged on the same card rules as under Linux (a GPU the engine has no kernels for, a second
  card, under 8 GB - all still refused), and the docstring is rewrapped to "Windows: NVIDIA, and AMD since 1.3.6 on
  the same card rules - its engine is written for Windows, not yet built or run on a Windows PC (the setup warns at
  its step 1, as it does for saguaro-qfn and saguaro-hy4).". `win` is still used by the
  `if win and backend != "cuda"` guard, which is now unreachable on a real Windows PC (Windows has only the cuda
  and hip backends, both handled above) and is left as it was.
- **saguaro.py** - `set_up_ling` (:13625+) gains `windows_being_tested(LING_SHOWN, LING_TARGET)` (:13648)
  immediately after `check_pc(a, "ling")` - the 1.3.5 "written for Windows, not yet built or run on a Windows PC"
  warning (:12099-12106) qfn / qwen4 / hy4 have carried, fired for every backend on Windows, same as theirs
  (`LING_TARGET = "saguaro-ling"` :854 matches the engine name, so the wording reads correctly - hy4 spells a
  literal only because its target differs from its program name). `set_up_ling`'s docstring follows. Nothing else
  was a second refusal point: `family_unavailable` / `NO_ENGINE` (:897-908) has only a `"metal"` key, so ling was
  never refused on hip/cuda through that path, and the Metal refusals are unchanged.
- **tools/test_ling_fit.py** - `test_windows_nvidia_supported_amd_refused` becomes
  `test_windows_nvidia_and_amd_supported` (:273): an AMD Windows PC with a valid arch (gfx1100) is now `None`
  (offered) and one with no arch is still refused, on the "AMD" wording; `test_amd_linux`'s old `assertIn("Linux
  only", ...)` becomes `assertIsNone(...)` with a 1.3.6 comment.
- **tools/test_setup_ling.py** - the Windows half of `test_amd_linux_builds_the_hip_engine` (:576) now mocks
  `tools_step` and expects the run to reach the build (`Built`) instead of `SystemExit`-ing at the refusal, with a
  two-line comment (build is step 4; the model-file step is step 5, so no `models_dir` is needed);
  `test_windows_nvidia_passes_step_one_amd_refused` becomes
  `test_windows_nvidia_passes_step_one_amd_unsupported_refused` (:270) - its logic is unchanged because its hip card
  carries no arch and is refused by the card rule, and the docstring now says so accurately.

No other suite reads `set_up_ling` (grep over `tools/` and `serve/`: only `tools/test_setup_ling.py`), and no suite
pins the old refusal wording (the "Linux only" hits in `tools/test_setup_mm3.py` and `tools/test_maya_models.py`
are MiniMax-M3.1's and the EXL3 quantizer's own, untouched).

## What was run, all CPU-only

- The two touched suites, one at a time from the repo root with `CUDA_VISIBLE_DEVICES=` and the repo venv
  (pytest is not installed in it; these are `unittest` modules run directly): `tools/test_ling_fit.py` -
  **Ran 14 tests, OK**; `tools/test_setup_ling.py` - **Ran 38 tests, OK**. `py_compile saguaro.py
  tools/ling_fit.py` clean.
- A fresh CUDA configure into a NEW dir under `nice -n 19` (the plan's build check, as far as it goes here):
  `cmake -S . -B scratch/cmake-check -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
  -DMAYA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_NATIVE_EXPERTS=OFF -DMAYA_BUILD_TESTS=OFF
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` - exit 0 (`scratch/cmake-configure.log`), and `saguaro-ling`
  is still defined (109 refs in `scratch/cmake-check/build.ninja`). `MAYA_NATIVE_EXPERTS=OFF` because
  `third_party/llama.cpp` is not in the worktree and the ggml FetchContent (CMakeLists.txt:2211) needs network.
- **Not run, blocked here:** a `MAYA_ENABLE_HIP=ON` configure (no ROCm - no `hipcc`, no `/opt/rocm`), so the new
  Windows/HIP CMake branches are verified by inspection only; `tools/win_syntax_check.py`'s live check (needs the
  xwin SDK, which is outside the worktree); any GPU run.

## The manager's list

1. **Windows HIP build** on a real PC or a runner: `START-SAGUARO.bat --backend hip --gpu 0 --setup --model
   ling-3.2-air-maya-s` (or `tools\hip\build_maya_windows.bat` by hand), gfx1100 or newer - the first build ever
   attempted, on the new gate. Expect the configure's "HIP on Windows has no hipMemCreate / hipMemMap" line and the
   engine's `kv=off` startup line.
2. **win_syntax_check live** over the top project's database with `--targets saguaro-ling` (the tool's default
   `TOP_TARGETS` already names it), clang 18+ and the xwin splat, as the house's qfn-windows tasks ran it.
3. **Real-card runs**: an AMD Windows PC (RX 7000 / 9000 or a Strix / Gorgon Halo APU) end to end - the warning at
   step 1, the download, the build, the whole-carve engine loading and generating; and one NVIDIA Windows PC to
   confirm the untouched CUDA path (which now also carries the `windows_being_tested` warning).
4. **Linux HIP regression**: rebuild `saguaro-ling` on the RX 9070 XT box and confirm Linux behaviour is
   byte-identical (the CMake change is a no-op there; the refusal lift changes nothing on Linux, `win` being false).
5. **CI (optional, the manager's call)**: `.github/workflows/windows.yml` has no live ling step today (its only
   ling-adjacent line is a tools comment); a stub build step naming the engine and its state, as win2-ci added for
   hy4 / ik2 / ling's then-state, would keep the runner honest about this branch.

## Flagged leftovers - found, deliberately not changed (outside the plan's named steps)

These strings still say AMD-on-Windows Ling is refused or un-built; the plan named the refusal in the *setup*, not
the user-facing descriptions, and the correct replacement wording depends on the HIP build's actual status, which
cannot be verified from here:

- `saguaro.py:13330-13333` (`ling_about()`): "or one AMD RDNA 3 / 3.5 / 4 GPU under Linux (a Ryzen AI Max APU
  too), where its engine's HIP build is still owed".
- `saguaro.py:14114` (the `--model` CLI help): "on AMD its engine's HIP build is still owed, so there the setup
  stops before it downloads anything" - now false for a Windows AMD PC. Neither string is test-pinned (grep "still
  owed" finds only these two).
- `docs/SETUP.md:13`: "Inkling 2 Mini and Ling on AMD are Linux only for now."
- `docs/MODELS.md`: the Ling glance row :23 and table row :40 ("under Linux"), the note :254-255 ("under Linux"),
  the quant table :270, and :283 ("On AMD it is Linux only").
- `docs/WINDOWS.md`'s "Qwen4, Qwen3.8-Flash-Next and Hy4-Flash on Windows" section (:80-92) - Ling joins them;
  the 1.3.5 wording there is the template.
- `docs/AMD_SAGUARO.md:322`: "older AMD GPUs and AMD under Windows are refused by the setup in one line."
- `docs/LING.md:26`: "AMD on Windows, Mac; several AMD GPUs; older AMD GPUs | not yet: the setup says so in one
  line and stops."
- `tools/ling_fit.py:399-400`: the unreachable "on an AMD GPU it needs Linux for now" catch-all (see above).

## Open questions

1. Whether the description strings and the docs above get a follow-up commit once the manager's Windows HIP build
   reports back ("written for Windows, not yet built or run" vs a measured row).
2. `hipMemCreate` / `hipMemMap` availability under ROCm-on-Windows is unverified - the CMake skip assumes it is
   absent. If the Windows build ever finds the API, the probe block can be re-enabled for Windows and the elastic
   K/V grows there too.
3. The `windows_being_tested` warning is blanket (it fires on Windows NVIDIA too) - identical to qfn / qwen4 / hy4,
   noted for consistency's sake.