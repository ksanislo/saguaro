# V1 report - ggml is vendored: the engine builds with no llama.cpp download

Base: saguaro/dev (3191ad330). Branch saguaro/q1-v1-vendor-ggml. No GPU touched (no engine run, no GPU test
binary, no nvidia-smi - GPU code only compiled), no network during any configure or build, no path outside the
worktree; every temp file and log under `scratch/`. No serve/server.py or serve/qfn_engine.py change, so
engines/qfn owes no re-extraction.

## What changed (five commits)

**1. The vendored folder (086830c60).** `third_party/ggml/` now holds
`ggml-org/llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d` (Sun Sep 20 16:08:11 2026 +0800) - 391 files:
the ggml core, the CPU backend, GGUF, and the CUDA MMQ sources the engines compile. `VERSION.txt` records the
pin, its date and a machine-checkable `Files:` list (LICENSE, VERSION.txt, `*.patch`, `ggml/CMakeLists.txt`,
two cmake helpers, the eight `include/` headers the sources actually reach - `ggml-cuda.h` included because
`ggml-cuda/common.cuh` includes it -, the top-level `ggml/src/*.c|*.cpp|*.h|*.h.in`, `ggml-cpu/**`,
`ggml-cuda/**`); `cmake/GitVars.cmake`, `FindNCCL.cmake` and every never-built backend stayed out. The
`ggml-cuda/` copy is the same byte-identical upstream subset Maya built with: extracted from git history
(`git archive 7bc1bbb3e engines/hy4/third_party/strata-llama/ggml`), its core files compared byte-identical to
`ref/ggml-3cf03257f`, `mmq.cuh`'s tab-fingerprint region hashes to the known `36e4dc71...`, and
`mmq-fused-swiglu.patch` applies clean. Header unification: `ggml-common.h` existed three byte-identical times
(top, `engines/qfn/third_party/ggml`, the folder's old flat one) - one remains, `ggml/src/ggml-common.h`; the
fork's `ggml-common-tq.h` moved from `engines/qfn/third_party/ggml/` to `ggml/src/` beside it (git tracked the
rename), `engines/qfn/third_party/ggml/{LICENSE,VERSION.txt}` deleted - one pin, one license; VERSION.txt names
by hand that the tq header is NOT from the pinned upstream but agentionai/llama.cpp 073bc9e68.
`engines/qfn/third_party/ggml-tq` (the overlay's tq.cuh set) is a different thing and stays.

**2. The build switch (e650ccba9).** Top `CMakeLists.txt`: `_maya_gg` defaults to `third_party/ggml/ggml`,
`add_subdirectory` once, the CUDA/HIP branches' inner FetchContent removed, all 31
`target_include_directories(... third_party/ggml)` moved to `third_party/ggml/ggml/src`, the swiglu-patch step
and both WARNING texts name the vendored paths, `-DMAYA_GGML_DIR`/`-DSAGUARO_QFN_GGML_DIR` remain overrides.
`engines/qfn/CMakeLists.txt`: `SAGUARO_REPO_DIR`/`SAGUARO_REPO_GGML` from the source dir, vendored `_strata_gg`
default, include dirs to `ggml/src`, the trellis MMQ overlay (`strata_ggml_tq_overlay.cmake`) takes the
vendored folder as its pinned tree and configures `ggml-common-tq.h` from the new path.
`cmake/metal_backend.cmake`: FetchContent gone; the Mac GLM engine still needs a checkout (ggml-metal is not
vendored) and now says so in one message naming the pin. `engines/qfn/metal/{CMakeLists.txt,setup_mac.py,tools/gen_tq_lut.py}`
read the vendored folder (`--check` on the LUT stays green - the quant.metal markers were not touched).

**3. The installer (524d54bd6).** `tools_step()` is packages-only; `get_llama(a, why)` fetches the source
lazily, with a reason, for what reads it (gguf-py at pack time, mtmd for the picture reader, the Mac engine);
`compile_engine{,_hip,_intel}` append the two `*_GGML_DIR` flags only with an explicit `--llama-dir` and stamp
`"llama": "vendored"` otherwise; `llama_in_stamp()` lets `refresh_engine` rebuild a hip/intel/cuda engine whose
stamp names a checkout that is gone; the pack/drafter/vision steps fetch at the `SAGUARO_GGUF_PY` line itself.
`setup.py`'s `get_llama_cpp()` docstring says what it is for now; its `LLAMA_CPP_COMMIT` stays the pin the
vendoring test cross-checks against VERSION.txt.

**4. Tool, test, words (3843a3e1d).** `tools/vendor_ggml.py <commit|path> [--check]` re-makes the folder from a
checkout: copies exactly VERSION.txt's list (per-segment fnmatch, `**` across depths), rewrites the pin and date
lines from the checkout's git (zip unpacks take the commit from the command line; a git tree on another HEAD is
refused), never touches VERSION.txt, the `*.patch` files or the tq header; `--check` exits 1 on drift either way.
`tools/test_vendor_ggml.py`: 10 tests (folder against list, list against setup.py's pin, the fork-header
exception, the matcher, commit_info's three worlds, a git-fixture checkout through the tool, drift caught).
Docs: SETUP step 3, README's ggml credit, DIVERGENCE's FetchContent sentence, one CHANGELOG 1.2.9 line.

**5. (2a2583de2)** `docs/RELEASE-CHECKS.md` count 1849 -> 1859, C2's CHANGELOG line noted at 1849/now 1859.

## Builds, no network, no GPU

- `scratch/b-cpu`: configures, and `--target ggml ggml-base ggml-cpu` built from the folder.
- `scratch/b-cuda` (`-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DSAGUARO_QFN=ON`, Release, no network, no `MAYA_GGML_DIR`): `--target maya` **rc=0** (130 edges, swiglu patch
  applied - its WARNING absent) and `--target saguaro-qfn` **rc=0** (the ExternalProject through the trellis tq
  overlay, strata_mmq/kq/w4a4 and the engine). GPU untouched throughout.
- Trap found on the way (and the reason the commits say what they say): the tq overlay is a *configure-time*
  copy of the pinned headers. A build tree configured before `include/ggml-cuda.h` was added to the folder left
  it out, `common.cuh` fell back to the vendored `ggml-cuda.h`, and that dragged the vendored `ggml.h` in beside
  the overlay's - "ggml_op has already been defined". Deleting the qfn configure stamp and the overlay dir (a
  plain `cmake -S . -B` reconfigure does NOT re-run an ExternalProject's configure) and rebuilding went green.
  A VERSION.txt bump edits CMake files, which re-stamps qfn normally; the trap needs a same-CMakeLists reconfigure.

## Tests run, one at a time, and results (venv python 3.13, CPU only)

1. `tools.test_vendor_ggml`: **Ran 10, OK**.
2. `tools/vendor_ggml.py --check`: **391 files, all on VERSION.txt's list**, rc=0.
3. Round trip for real: re-vendored `ref/ggml-3cf03257f` at the pin over a copy of the folder - `diff -r` shows
   only VERSION.txt's date line ("unknown (no git in the source tree)": the ref has no .git to ask; a git
   checkout rewrites the real date), and the tool correctly says `ggml/src/ggml-cuda/**: the checkout holds
   none` for the subset the ref does not carry. `scratch/vendor-rt` after the run is otherwise identical.
4. `discover -s tools -p "test_*.py"`: **Ran 1859** (= C2's 1849 + the 10), `FAILED (failures=2, skipped=92)` -
   exactly the two C2 documented: `test_maya_metal.test_server_environment_for_metal` (this fenced session's
   ambient `CUDA_VISIBLE_DEVICES=''`; **OK here with `env -u CUDA_VISIBLE_DEVICES`**) and
   `test_p40_sweep_disk.test_ctrl_c_trap_removes_every_session_folder` (a signal-delivery flake under suite
   load; **module OK standalone: 13 tests**). Nothing else moved.
5. `discover -s serve -p "test_*.py" -t .`: **Ran 1400, errors=4** - all four are subprocess signal/timeout
   flakes (`test_stop.test_sighup`, `test_stop.test_sighup_to_maya_alone`, `test_load_crash` direct-start,
   `test_starting` failed-load - `wait(15/60)` TimeoutExpired on processes that must exit on a signal);
   **standalone: test_stop 20 OK (1 skip), test_load_crash + test_starting 42 OK**. None touches ggml; the
   baseline had not been run for serve in this session, so these are said as flakes, not as proven pre-existing.
6. `tools/check_pre75.py`: **167 CUDA source(s), unchanged** from the baseline (it scans the engines' own
   sources; the vendored ggml-cuda is outside its set, as the old copies were).
   `tools/check_hip_compat.py` OK. `tools/saguaro/rename_upstream.py --check` OK.
   `engines/qfn/metal/tools/gen_tq_lut.py --check` rc=0.

## GPU tests - left to the manager

1. The release CUDA build matrix on a normal box (here only sm_75 compiled): the maya and saguaro-qfn targets at
   every release arch, then the live card rows of docs/RELEASE-CHECKS.md - MMQ prompt path with the swiglu-patched
   vendored mmq.cuh (the `SAGUARO_MMQ_TAB` fingerprint check runs against the vendored copy now), the trellis tq
   overlay at run time (trellis prompts through MMQ), the kq DSO, the drafter's q8_0 MMQ.
2. The HIP world: maya-hip and the qfn HIP branch (the tq overlay's HIP path, gfx906 keeping kq in strata_mmq) -
   nothing HIP was compiled here, only `check_hip_compat` ran.
3. A fresh-install walk (`./saguaro.sh` on a clean box): step 3 must show no llama.cpp question at all, step 4
   compiles from the folder, the first pack answers the gguf-py download (or `--llama-dir`), an old stamp naming
   a removed checkout must still refresh (the `llama_in_stamp` path), and the stamp reads `"llama": "vendored"`.
4. A Mac: the GLM metal engine via a checkout (still required), the qfn-metal build (`MTL_GG` vendored default,
   `gen_tq_lut.py --check` there), and setup_mac.py's digest change causing the expected one-time rebuild.
5. The Intel/SYCL configure (`compile_engine_intel` with the flags now conditional).

## Open questions

1. `tools/maya_quant/*` (mtp_gguf, quantize, gptq, hf_map) still default gguf-py to
   `build/_deps/strata_llamacpp-src` - the FetchContent tree no new build makes; they work via
   `SAGUARO_GGUF_PY`/`third_party/llama.cpp` like the other tools. Dev-tool ticket, deliberately untouched here.
2. Three consumers still need the full checkout: ggml-metal (Mac GLM), gguf-py (pack) and mtmd (vision). gguf-py
   is pure Python and the obvious next vendoring; ggml-metal would be the folder's first non-C/C++ content; mtmd
   is the heavy one. Not this plan's scope - the plan's line is that the build needs no download, which holds.
3. The configure-time overlay staleness (above): a follow-up could stamp the overlay dir with the ggml version
   or glob it with CONFIGURE_DEPENDS, so a stale tree fails loudly instead of double-defining ggml.h.
4. `setup.py`'s `ENGINE_SOURCES` already covered `third_party/ggml`, so every existing install rebuilds its
   engines once on the next `./setup.sh` (the source digest moved) - expected, and it doubles as the upgrade
   test of the vendored build.
5. The serve suite's count (1400) is not named in docs/RELEASE-CHECKS.md, same open question as C2's #3.
