# REPORT - S11 (1.2.5): QFN's CMake options: SAGUARO_* names, no "experimental" gate for Pascal / Volta

Branch `saguaro/q1-s11-qfn-cmake-names`, on top of 938e4dcbb. Four commits:

| commit | step |
|---|---|
| ea4fe0ecc | 1: the `STRATA_EXPERIMENTAL_SM60` gate is gone - the Pascal / Volta build follows the arch list |
| be8aeed53 | 2: `STRATA_*` -> `SAGUARO_*` everywhere in engines/qfn, no aliases, one clear refusal |
| 41ffc0069 | 3: every caller updated; saguaro.py re-configures a stale build folder from scratch |
| 7958d955b | guard runs before `project()` (refused before any compiler probe) |

## What changed

### 1. The gate (`engines/qfn/CMakeLists.txt`, 16 C/C++ files)
- `option(STRATA_EXPERIMENTAL_SM60 ...)` and its `FATAL_ERROR` ("upstream does not support it") are **gone**.
  A `CMAKE_CUDA_ARCHITECTURES` naming 60/61/70 - alone or with others - configures and builds those archs with
  **no extra flag**; the only NVIDIA refusal left is the floor (`< 60`: "the oldest GPU architecture this engine
  builds for is compute capability 6.0").
- What the gate switched on now follows the arch list, through a `_strata_pre75` flag computed from it:
  the MSVC shared-CUDA-runtime line (#585), the pre-Turing code-path define for the whole tree (and the
  `strata_core` copy of it), and the pre-Turing test targets (qsa_pattn_parity, the Volta GDN test).
- The define itself: `STRATA_EXPERIMENTAL_SM60` -> **`SAGUARO_PRE75_BUILD`**, defined exactly when the arch list
  asks for a base arch < 75. All 46 C/C++ sites (kernels, layer.cpp, device.cu, prefill, headers) follow; the
  comments and the two runtime strings around them were reworded. No "experimental" / "community build" /
  "upstream does not support" wording is left for these archs in the configure output or comments
  (`grep -i experimental` in engines/qfn now only hits Intel-Arc/SYCL, the older-CPU ISA floor and unrelated
  feature flags; the header comment "Pre-sm_75 is refused" is gone).

### 2. The rename (86 files under engines/qfn)
- Every `STRATA_*` CMake option / cache variable / user-`-D` name and every build-system-derived compile
  define is `SAGUARO_*`: `ENABLE_CUDA`, `ENABLE_HIP`, `HIP_GFX906`, `ENABLE_SYCL`, `PORTABLE`, `ISA_FLOOR`
  (+ `_AVX`/`_NONE` defines), `PREFILL_MMQ` (+ `PREFILL_FUSED`), `MMQ_TQ_OVERLAY`, `MMQ_KQUANTS`, `Q6K_EXPERTS`,
  `ORCA_Q4KS_MMQ`, `MMQ_TAB` (+ `MMQ_TAB_TYPES`, `MMQ_TAB_KQ_TYPES`, `MMQ_TAB_HAS_*` / `KQ_TAB_HAS_*`,
  `TAB_TEST_TYPES`, `KQ_DSO`, `MMQ_TQ`), `BUILD_TESTS`, `BUILD_CONVERSATION_TESTS`, `WERROR`, `NATIVE_EXPERTS`,
  `PARITY_*`, `ORACLE_SOURCE_DIR`/`ORACLE_BUILD_DIR`, `BUILD_ID`, `PLE_FIXTURE_DIR`, `GGML_DIR`, `SDE`,
  `BUILD_DSV41`, `GFX1012_PORTABLE_DOT`, `USE_HIP`, `HIP_ARCHS`, `WMMA_GFX11`, `HIPBLASLT_AVAILABLE`,
  `ROCBLAS_AVAILABLE`, `AVXVNNI`, `HAVE_QWEN35`, `HAVE_DFLASH2`, `DEQUANT_SELFTEST`, `Q36_CPU_POOL`,
  `DSV41_TQ_CPU`, `DSV41` (`BUILD_DSV41`), the metal project (`METAL_ENGINE`, `GPU_METAL`, `GGML_DIR`,
  `*_DEFAULT` defines) and the vision tool (`VISION_CUDA/HIP/SYCL/METAL`, `VISION_HIP_ARCHS`, `PORTABLE`).
  C/C++ counterparts renamed in lockstep (word-boundary, longest-token-first): e.g. `STRATA_USE_HIP` -> 
  `SAGUARO_USE_HIP` (166 sites), `STRATA_HIP_GFX906` (74), `STRATA_GPU_METAL` (67) ...; comments in
  engines/qfn that referenced already-renamed **runtime** names (`STRATA_MMQ_DIRECT`, `STRATA_MMQ_KQ`, ...)
  now say their real `SAGUARO_*` spelling. `cmake/hip_backend.cmake`, `cmake/strata_ggml_tq_overlay.cmake`,
  `cmake/ggml_tq_overlay_test.cmake` included.
- **No aliases.** `engines/qfn/cmake/saguaro_old_names.cmake`, included before `project()` by the engine, the
  metal project and the vision tool, refuses a configure passed an old `-DSTRATA_X` (or a build-folder cache
  that still holds one) with one line per name: `STRATA_ENABLE_CUDA: use SAGUARO_ENABLE_CUDA instead ...`;
  for `STRATA_EXPERIMENTAL_SM60` the line says the gate is gone and nothing replaces it.
- **Kept unchanged** (as the plan requires): target and output names - `strata` with `OUTPUT_NAME saguaro-qfn`
  (CUDA, HIP and Metal), `libstrata_kq.so` / `libstrata_kq_tab.so` and their ABI 2 - and **the engine version
  string**: `project(strata VERSION 0.1.49.2)` and its `STRATA_VERSION` define (saved QFN conversations are
  keyed on it; `STRATA_VERSION` is a version string, not a build option, so the guard excludes it). Also kept:
  the lowercase `strata_*` source/target names, the C++'s internal macros that the build system never defines
  (`STRATA_DP4A`, `STRATA_ATTN_PRE75_BUILT`, `STRATA_MMQ_TAB_PICK`, `STRATA_KQ_LIB_NAME`, ...), the runtime
  tuning-cache header strings `STRATA_HIPBLASLT_TUNING_V1` / `STRATA_ROCBLAS_TUNING_V1` (file data, like the
  version), and `serve/qfn_engine.py` + `engines/qfn/serve/server.py` (they carry no build-system names, so
  no edit and no `extract_qfn_engine.py` re-run were needed).

### 3. Callers
- `CMakeLists.txt` (root): the `SAGUARO_QFN` CUDA and HIP `ExternalProject` blocks pass the `SAGUARO_*` names;
  the all-below-75 branch no longer adds an experimental flag, its STATUS line says "Pascal / Volta tier".
- `saguaro.py`: metal configure (`-DSAGUARO_GGML_DIR`), QFN picture-reader configure
  (`-DSAGUARO_PORTABLE/_VISION_CUDA/_VISION_HIP/_VISION_HIP_ARCHS`); new `fresh_qfn_build()` - before each
  configure of `build/qfn` (CUDA, HIP and Metal paths) and of `build-vision-qfn`, a cache that still holds the
  old names is dropped, so an existing install **re-configures fresh on its next start instead of failing**;
  the old v1.2.1-B review comment reworded.
- `tools/qfn/build.sh`, `tools/qfn/build_hip.sh` (the CI `qfn-hip-compile` job runs the latter - no workflow
  file itself names a QFN option, so `.github/` needed no edit); `tools/qfn_fit.py` comment; `tools/test_setup_qfn.py`
  (`PascalBuild` now asserts the top CMakeLists and engines/qfn carry **no** `STRATA_EXPERIMENTAL_SM60` and
  that engines/qfn defines `SAGUARO_PRE75_BUILD`).
- `docs/SETTINGS.md` (pointer-table build option name; the Pascal family's build description: naming the archs,
  no flag), `docs/DIVERGENCE.md` (item 4 updated to the `SAGUARO_QFN` block; a new "Renamed" item records
  exactly what we changed vs upstream: option names with no aliases and a clear refusal, the
  `STRATA_EXPERIMENTAL_SM60` gate dropped, target/output names and the version string kept; the "Left with the
  old names on purpose" item corrected), `CHANGELOG.md` one line under 1.2.5's Pascal section.
- `tools/maya_bench.py`: **deliberately unchanged** - its `cmake_options()` `MAYA_X` -> `-DSTRATA_X` mirror is
  the *top* project's older spelling (still accepted there by `cmake/maya_old_names.cmake` for pre-1.1.75
  refs); engines/qfn's options never live in the top cache, so nothing there refers to them. `tools/test_bench.py`
  keeps its matching expectation for the same reason.

## Tests run (this box: CMake 3.31.6, ninja, nvcc 13.1 only - no CUDA 12.x)
- `tools/test_setup_qfn.py` (venv python): **157 tests, OK** (1 skipped, as before).
- `tools/test_bench.py`: **50 tests, OK** (pre-existing setup.py `/proc/cpuinfo` ResourceWarning untouched).
- `cmake -S engines/qfn -B scratch/cfg-75 ... -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` with the
  full build.sh option set, **new** scratch dir, no extra flag: **configure + generate OK** ("Strata: CUDA
  enabled, arch 75"; 0 `SAGUARO_PRE75_BUILD` lines in build.ninja - an sm_75 build keeps the old code).
- archs `61` alone and `61;75` (new dirs): the engine accepts both and defines `SAGUARO_PRE75_BUILD=1` on all
  440 compile rules with 123 real sm_61 `--generate-code` rules. One honest caveat: this box has **CUDA 13.1
  only, and CUDA 13's own nvcc refuses compute_61** ("Unsupported gpu architecture 'compute_61'" - exactly
  what engines/qfn's and saguaro.py's hints say these cards need CUDA 12.x for); CMake's compiler/ABI probe
  compiles the arch flags, so the raw 61 configure stops at nvcc, not at the engine (the old gate's message
  is nowhere in the log). Engine-side acceptance was shown with `scratch/nvcc-prefilter.sh`, a wrapper that
  strips only the pre-sm_75 gencode flags from the toolchain probe. On a CUDA 12.x box the plain configure
  needs no wrapper.
- refusals: `-DSTRATA_ENABLE_CUDA=ON` -> the one-line `use SAGUARO_ENABLE_CUDA instead` refusal; same for
  `STRATA_EXPERIMENTAL_SM60` ("the gate is gone ... nothing replaces it"), `-DSTRATA_PORTABLE=ON` in the
  vision project and `-DSTRATA_GGML_DIR=x` in the metal project; arch `52` -> the floor line ("the oldest
  GPU architecture ... 6.0").
- rebuild-path check: a fake `CMakeCache.txt` holding `STRATA_ENABLE_CUDA:BOOL=ON` makes `saguaro.py`'s
  `fresh_qfn_build()` drop the folder (fresh configure next); a `SAGUARO_*` cache is left alone.
- extra smoke: CPU-only configure (`-DSAGUARO_NATIVE_EXPERTS=OFF`) **and a full compile of it** pass, and the
  cfg-75 build.ninja carries the renamed defines (`SAGUARO_MMQ_KQUANTS=1`, `SAGUARO_NATIVE_EXPERTS=1`, ...) -
  the CMake/C++ macro renames are consistent. No full CUDA/HIP build was run (plan: configure only).

## Open questions
1. `STRATA_SM60_PERF` is still the live **runtime env name** in `engines/qfn/src/core/nv_defaults.cpp` (the
   sm_60 defaults-table switch; SETTINGS.md documents it as-is). It looks like a miss of the 11-19 runtime
   rename, not a CMake option - renaming env names is `tools/saguaro/rename_env.py`'s job; left alone here.
2. The top project's mixed-`--gpus` policy is kept as-is (all-archs-below-75 -> the old archs; mixed -> build
   for the newer cards with the existing warning). The plan only required engines/qfn to *accept* mixed lists;
   making a mixed PC one config would be a setup change for another day.
3. The CUDA/HIP compile of the renamed engine beyond the CPU-only smoke test is for the CUDA/HIP CI jobs
   (`qfn-hip-compile`); a GPU/CUDA-12 box should still get the usual `tools/qfn/build.sh` run before release.
