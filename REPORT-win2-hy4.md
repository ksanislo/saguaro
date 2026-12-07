# win2-hy4 - Hy4-Flash on Windows (PART2-ALL item A)

Base `saguaro/dev` (`ec20e9978`, "Merge Saguaro 1.3.4 back into dev"); branch `saguaro/q1-win2-hy4`.
`VERSION` is `1.3.5-dev`; the plan labels this work `(1.3.6)` - a version bump is a release action and was not made.

The task: run the Windows cross-check over saguaro-hy4's sources (`src/hy4`, `src/hy4/ds4`, `src/mm3`), fix the
POSIX-only spots through `mm3_os.hpp` / `maya::platform`, check the Windows paths of `src/hy4/hy4_elastic.hpp` and
`HY4_EG_POPULATE`, confirm setup's `family_unavailable` refusal for hy4 on Windows is lifted with the "written for
Windows, not yet built or run on a Windows PC" wording plus the docs line. No GPU runs.

## What changed (two named-path commits, no attribution lines)

**Fix A - `7424907db` - `src/hy4/hy4_main.cpp` (+4).** `self_exe()`'s `_WIN32` branch calls `_get_pgmptr`
(hy4_main.cpp:2078, the program's own path, so its trials can re-run it) but nothing in the file's transitive include
chain declares it - MSVC takes `_get_pgmptr` from `<process.h>`. Added `#include <process.h>` under
`#if defined(_WIN32)` (hy4_main.cpp:112-114). The POSIX `readlink("/proc/self/exe")` beside it already arrives via
`mm3_os.hpp -> ds4/ds4_os.hpp`'s `<unistd.h>`; `_popen`/`_pclose` in `open_pipe`/`close_pipe` already come from
`<stdio.h>`. `mm3_os.hpp` exposes no own-path helper to route through (`read_small`, `ram_avail`, `ram_total`,
`read_stdin`, `seek_cur`, `map_file`, `drop_mapped`, `pin_self`, `populate_mapped` - and `ds4_main.cpp`'s
`shipped_profile` likewise gets its own path inline with `GetModuleFileNameA`), so the header is the fix, not a
re-route. **Windows-only**: the include sits under `#if defined(_WIN32)`, so on Linux the preprocessor drops the
block and hy4_main.cpp is byte-identical.

**Fix B - `6ee6c52c6` - `saguaro.py` + `tools/test_setup_hy4.py`.** `HY4_EXE` was the one engine path that did not
derive `.exe`. `EXE` (saguaro-glm), `DS4_EXE`, `MM3_EXE` and `qfn_exe()` all take `("...exe" if WIN else "...")`;
`HY4_EXE` was `BUILD / "saguaro-hy4"` at both its module default (saguaro.py:821) and in `select_build_backend`
(:1414). On Windows the build lands `saguaro-hy4.exe` (`.github/workflows/windows.yml` compiles `maya-hy4` and runs
`build/saguaro-hy4.exe`), so with the refusal lifted in `b7e7fc391` the hy4 setup would compile the engine and then
stop on `set_up_hy4`'s "the engine was not built" gate (`HY4_EXE.exists()` false for the nameless path, saguaro.py:12453),
write a config whose `"exe"` (saguaro.py:12384) does not exist, and miss `build_step`'s already-compiled shortcut
(`exe_for_target`, :920). `HY4_EXE` now derives `.exe` under `WIN` at both sites, matching the siblings.
**Linux identical**: under `WIN=False` (`os.name != "nt"`, setup.py:28) `HY4_EXE` is `BUILD / "saguaro-hy4"` exactly
as before.

Scope of Fix B: `HY4_EXE` only. `IK2_EXE` is left - ik2 is refused on Windows (`family_unavailable`, saguaro.py:12116,
"saguaro-ik2 is not built on Windows"), so the gap is inert. `LING_EXE` is left too - ling is another family's, but it
**does** build and is offered on Windows/NVIDIA (`SAGUARO_LING_WINDOWS` defaults ON, CMakeLists.txt:1594;
`check_pc`'s ling branch, saguaro.py:2353-2359, says "on an NVIDIA GPU the Ling setup runs"), so the same gap is
latent there. Flagged for the manager below; fixing it belongs to a ling task (it would need `test_setup_ling.py`'s
own cases), not win2-hy4.

## Cross-check results (src/hy4, src/hy4/ds4, src/mm3)

The POSIX-only spots are already guarded or routed through the platform abstraction - no unguarded one was found:
`hy4_lane.cpp` (POSIX includes under `__linux__`; `cpu_times`, `ram_available`, `lower_this_thread`, `localtime_s`
have `_WIN32` branches; `node_cores` falls back to `maya::kernels::cpu::physical_cores`), `hy4_model.cu`
(`unistd.h`/`sys/mman.h` under `__linux__`; `probe_registered_host_pointer` returns false on `_WIN32`; `host_split`,
`munmap`, `MADV_RANDOM` guarded), `hy4_spill.hpp` (`CreateFileA`/`ReadFile`/`WriteFile` vs `pread`/`pwrite`),
`hy4_tp.cpp`, `hy4_vision.cu`, `hy4_kernels.cu`, `src/hy4/ds4/*` (immintrin/intrin/cpuid guarded; `ds4_os.hpp`
defines `WIN32_LEAN_AND_MEAN`), `include/maya/core/granule_arena.hpp` (VirtualAlloc/VirtualFree branches),
`include/maya/platform/fatal_trace.hpp` (`__linux__` only), `include/maya/program/session_cap.hpp` (`::stat` under
`#ifndef _WIN32`).

The only two Windows defects in scope were the two above (Fix A's `_get_pgmptr`/`<process.h>`, Fix B's `HY4_EXE`
`.exe`). The `small`/`far`/`near` macro collision the qfn engine needed `#undef small` for (rpcndr.h / windef.h) does
not reach hy4: no RPC header is in its chain and `ds4_os.hpp` sets `WIN32_LEAN_AND_MEAN`; `hy4_kernels.cuh:335`'s
`bool small` parameter is therefore safe.

`src/mm3`: the headers hy4 includes (`mm3_os.hpp`, `mm3_model.hpp`, `mm3_pack.hpp`, `mm3_sample.hpp`) are
Windows-clean - `mm3_os.hpp` guards its POSIX includes under `#if !defined(_WIN32)` and its `populate_mapped` has a
`_WIN32` branch. `src/mm3`'s own `.cpp`/`.cu` (`mm3_model.cu`, `mm3_link.cuh`, ...) belong to `maya-mm3`, a different
engine that `maya-hy4` does not compile (CMakeLists.txt:1221-1233 builds `maya-hy4` from `src/hy4/*` +
`src/hy4/ds4/*` only); they are out of win2-hy4's scope and were not changed.

## Plan item 3 - hy4_elastic.hpp and HY4_EG_POPULATE (checked, clean)

`src/hy4/hy4_elastic.hpp` is pure arithmetic (granule/page sizing and the elastic K/V growth model) with no OS or
CUDA calls - it is platform-independent. `HY4_EG_POPULATE` (`SAGUARO_HY4_EG_POPULATE`, hy4_model.cu:5519-5535)
routes its touch-through-walk via `mm3::os::populate_mapped`, whose Windows branch (`mm3_os.hpp:153,164-165`) uses
`sys::prefetch` -> `PrefetchVirtualMemory` (and `ds4_os.hpp:443`) before the per-page volatile walk. No Windows gap.

## Plan items 4-5 - setup refusal lift, wording, docs line (confirmed done in base; not changed)

Already satisfied by base commits `b7e7fc391` ("setup: Qwen4 / Qwen3.8-Flash-Next and Hy4-Flash offered on Windows")
and `40f98b721`, both ancestors of HEAD:
- `family_unavailable()` has no hy4 branch (it refuses only `ik2` on Windows) - hy4 is offered on Windows/CUDA and
  Windows/HIP.
- `windows_being_tested(HY4_SHOWN, "saguaro-hy4")` is called in `set_up_hy4` (saguaro.py:12427), warning once with
  the "written for Windows, not yet built or run on a Windows PC" wording.
- The docs carry the line: `docs/WINDOWS.md`, `docs/SETUP.md`, `docs/AMD_SAGUARO.md`, `docs/MODELS.md` (and
  `docs/HY4-FLASH.md`).
- Pinned by tests: `tools/test_setup_qfn.py` `Windows` (:2316), `tools/test_setup_hy4.py`
  `test_windows_offered_not_yet_built` (:249), `tools/test_setup_amd.py` (:122).

No change was needed for items 4-5.

## Tests run and results (from the repo root, `CUDA_VISIBLE_DEVICES=`, `/opt/llm/saguaro/.venv/bin/python`, one at a time)

- `tools.test_setup_hy4` - **37 OK** (includes the updated `test_sizes_and_ids` name assertion and the new
  `test_the_engine_path_derives_exe_on_windows`, which drives `select_build_backend` under `WIN` True/False to pin
  `saguaro-hy4.exe` / `saguaro-hy4`).
- `tools.test_setup_amd` - **38 OK** (its `EnginePaths` re-reads `HY4_EXE` through `select_build_backend`).
- `tools.test_setup_ling` / `tools.test_update_cli` - checked by inspection, not run: they only save or patch
  `HY4_EXE` (`test_setup_ling.py:487`, `test_update_cli.py:116`) and assert no Linux name, so a Windows-only `.exe`
  derivation cannot affect them.

## Engine build (nice -n 19, into the new dir `scratch/win2-hy4-build`)

The build is feasible here and was driven as far as the bounded timeouts allow:
- `get_llama_cpp()` fetched llama.cpp at the pin (`third_party/llama.cpp`, 96 MB, gitignored) and the top-level
  CMake configured cleanly (`-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, nvcc 13.1 + default g++).
- **Every hy4 source compiled on Linux with zero errors**: `hy4_main.cpp.o` (the Fix A file), `hy4_model.cu.o`,
  `hy4_kernels.cu.o`, `hy4_vision.cu.o`, `hy4_lane.cpp.o`, `hy4_tp.cpp.o`, and the ds4 lane objects
  (`ds4_iq_cpu.cpp.o`, `ds4_gguf_cpu.cpp.o`, `ds4_lt.cu.o`), plus all deps (ggml-base/cpu, maya_kernels_cpu, strata).
  The only diagnostic was a pre-existing `hy4_model.cu:8773` `-Wreturn-type` warning, unrelated to these changes.
- The final `saguaro-hy4` link (the strata CUDA device-link / nvlink + the executable link) is a slow mechanical tail
  that did not complete inside three bounded timeouts (~30 min total); it is listed for the manager. It does not bear
  on these changes: both fixes are Windows-only, so the Linux link inputs are byte-identical to base, and Linux
  identity holds by construction.

The build dir (24 MB) and `third_party/llama.cpp` (96 MB) are both gitignored (`.gitignore:22`, `:34`); the working
tree is clean and the two commits carry only their named paths.

## Windows compile check (tools/win_syntax_check.py) - not run here, for the manager

The plan's Windows compile check needs `clang` 18+ (none on `PATH`) and the `xwin` splat SDK at
`/data/llm/scratch-xwin`. That directory is another `/data/llm` folder, outside this worktree, and the run's
constraints forbid touching it, so it was not used and the check was not run - listed for the manager, as the
win2-tools cycle did ("the compile gap is inherently the manager's xwin/clang/MSVC environment"). Two notes for it:
- Fix A is a one-line standard-header include (`<process.h>` for `_get_pgmptr`), correct and safe whether or not the
  symbol was already arriving transitively; `windows.yml` compiles `maya-hy4` with MSVC, whose status the manager can
  read directly.
- The sibling branch `saguaro/q1-win2-crosscheck-all` carries `14e31b437`, which generalises `win_syntax_check.py` to
  the top project (`TOP_TARGETS` includes `maya-hy4`); it is not in HEAD, so in HEAD the tool still defaults to the
  QFN targets and hy4 files would have to be passed explicitly as `FILE` arguments.

## Open questions / for the manager

1. **Windows compile check**: run `tools/win_syntax_check.py` over `src/hy4` (especially `hy4_main.cpp` after Fix A)
   with the clang + xwin SDK at `/data/llm/scratch-xwin`, or read `windows.yml`'s `maya-hy4` job status.
2. **Full engine link**: complete the `saguaro-hy4` link in `scratch/win2-hy4-build` (all objects are built; only the
   strata device-link + executable link remain).
3. **`LING_EXE` has the same `.exe` gap** as `HY4_EXE` did, and ling is offered on Windows/NVIDIA
   (`SAGUARO_LING_WINDOWS=ON`). Out of win2-hy4's scope (another family, its own tests); flagged for a ling task.
4. **`IK2_EXE`** also lacks `.exe` derivation but is inert (ik2 is refused on Windows, never built there).
5. **Version**: the plan labels this `(1.3.6)`; `VERSION` is `1.3.5-dev`. The bump is a release action, not made.
6. **GPU/Windows runs**: none were done (no GPU work, per the task). The real-hardware Windows build+run of
   `saguaro-hy4.exe`, and any Linux GPU regression run, are left to the manager.

## Constraints honoured

No GPU runs (tests and build with `CUDA_VISIBLE_DEVICES=`; compilation only, no `nvidia-smi` load). Stayed inside the
worktree - `/data/llm/scratch-xwin` was not touched. Only relative paths; no `cd`/`cd ..`; no `git stash`; no
`pkill -f`/`pgrep -f`; temp and build output under `./scratch/`. `serve/qfn_engine.py` not touched. Named-path
commits, no `git add -A`, no attribution lines. Linux behaviour identical (both fixes are Windows-only and guarded;
the touched suites pass). The report is force-added past the shared `info/exclude` that names `REPORT-win2-hy4.md` -
the house way; `PLAN-win2-hy4.md` is left uncommitted.