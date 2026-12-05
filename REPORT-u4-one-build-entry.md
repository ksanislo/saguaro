# U4 - one build entry point for every backend and every build (REPORT, draft - step 1)

Base: saguaro/dev (e2ff07527). Plan: PLAN-u4-one-build-entry.md.

## Step 1 - side by side, from the code

### What each recipe configures

**tools/qfn/build.sh (CUDA, engines/qfn standalone - the measured T4 recipe)**

```
cmake -S engines/qfn -B <dir> -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$NVCC \
  -DCMAKE_CUDA_ARCHITECTURES=$ARCHS -DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_ISA_FLOOR=avx -DSAGUARO_BUILD_DSV41=ON \
  -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON -DSAGUARO_GGML_DIR=$GGML \
  -DSAGUARO_MMQ_TAB=ON -DSAGUARO_MMQ_TAB_TYPES= "-DSAGUARO_MMQ_TAB_KQ_TYPES=q4_k;q5_k;q5_1;q8_0" \
  [-DCMAKE_CUDA_HOST_COMPILER=$HC]
ninja -C <dir> strata strata_kq strata_kq_tab        (nice -n 5; QFN_TARGETS= overrides)
VISION=1: cmake -S engines/qfn/tools/vision -B <dir>-vision ... -DSAGUARO_VISION_CUDA=ON -DSAGUARO_PORTABLE=OFF
```

Its own extras: `--cuda`/`--arch` parsing, the Pascal/Volta-on-CUDA-13 refusal with the reason and where 12.x
lives, the g++-cap host-compiler pick (saguaro.cuda_gcc_max, no probe), refusal of an existing build dir,
`QFN_GGML_DIR`, `nice -n 5`.

**The setup's path (saguaro.py) - the top-level CMake, `cmake -S ROOT -B build ... -DSAGUARO_QFN=ON`**

- CUDA (`compile_engine`, saguaro.py:2783): top project with `-DMAYA_ENABLE_CUDA=ON`, the cards'
  `CMAKE_CUDA_ARCHITECTURES` (arch_setting), `-DCMAKE_CUDA_COMPILER`, `CUDAToolkit_ROOT` (toolkit_root_defs),
  `-DMAYA_GGML_DIR`, `-DSAGUARO_QFN=ON -DSAGUARO_QFN_GGML_DIR=...`, `-DSAGUARO_QFN_ISA_FLOOR=...`
  (qfn_isa_floor: probe or --isa-floor), host_compiler_defs (nvcc + POSIX C/CXX), env
  CUDA_DEVICE_ORDER/CUDA_VISIBLE_DEVICES, jobs capped at RAM/4 GB; the top CMakeLists' qfn_engine
  ExternalProject (CMakeLists.txt:2387) then passes engines/qfn: Release, its ninja, the same nvcc,
  archs 75 (or the all-pre-Turing sub-list), `SAGUARO_ENABLE_CUDA=ON`, the ISA floor (avx hardcoded on the
  T4 path; `SAGUARO_QFN_ISA_FLOOR` or none on the Pascal/Volta path), `SAGUARO_BUILD_DSV41=ON`,
  `SAGUARO_BUILD_TESTS=ON`, `SAGUARO_BUILD_CONVERSATION_TESTS=ON`, `SAGUARO_GGML_DIR`, `SAGUARO_MMQ_TAB=ON`,
  `SAGUARO_MMQ_TAB_TYPES=`, `SAGUARO_MMQ_TAB_KQ_TYPES=q4_k;q5_k;q5_1;q8_0`, and (Pascal path only)
  C/CXX/CUDA_HOST_COMPILER; build targets `strata strata_kq strata_kq_tab`.
- HIP (`compile_engine_hip`, saguaro.py:3084): top project `-DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF
  -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=OFF`, `CMAKE_HIP_ARCHITECTURES`,
  `CMAKE_HIP_COMPILER` (ROCm's clang, hip_toolchain), `CMAKE_PREFIX_PATH`, `-DSAGUARO_QFN=ON
  -DSAGUARO_QFN_GGML_DIR=...`; the top CMakeLists' HIP branch (CMakeLists.txt:2447) passes engines/qfn:
  `SAGUARO_ENABLE_HIP=ON -DSAGUARO_PREFILL_MMQ=ON -DSAGUARO_BUILD_DSV41=ON
  -DSAGUARO_BUILD_TESTS=${MAYA_BUILD_TESTS} -DSAGUARO_GGML_DIR=...`; build target `strata` only.
- Metal/QFN (`compile_engine_metal_qfn`, saguaro.py:3168): engines/qfn/metal's own CMake project (the top
  project has no QFN Metal path), `-DMETAL_CPP_DIR` (metal_cpp_step, pinned zip), `-DSAGUARO_GGML_DIR`,
  build target `strata` -> `<build>/qfn/saguaro-qfn`.
- Intel (`compile_engine_intel`, saguaro.py:1773): top project `-DMAYA_ENABLE_SYCL=ON` (ik2 engine; QFN not
  involved), oneAPI's icx/icpx, oneMKL offer/retry.
- Vision (`compile_vision_qfn`, saguaro.py:9023): engines/qfn/tools/vision, `-DSAGUARO_VISION_CUDA=ON` or
  `-DSAGUARO_VISION_HIP=ON`, the engine's archs/nvcc/host compiler, `SAGUARO_PORTABLE=OFF`, into
  build-vision-qfn -> `bin/vision-qfn`(-hip).

**tools/qfn/build_hip.sh (engines/qfn standalone, HIP - the CI compile check)**

```
cmake -S engines/qfn -B <dir> -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_COMPILER=$ROCM/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM -DCMAKE_HIP_ARCHITECTURES=$HIP_ARCHS -DSAGUARO_ENABLE_HIP=ON -DSAGUARO_PREFILL_MMQ=ON \
  -DSAGUARO_BUILD_DSV41=ON -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_GGML_DIR=$GGML
ninja -C <dir> all        (TESTS=1 default; strata alone with TESTS=0)
```

### Flag by flag (CUDA)

| flag | build.sh | setup (top CMake -> engines/qfn) | verdict |
|---|---|---|---|
| CMAKE_BUILD_TYPE=Release | yes | yes | same |
| CMAKE_CUDA_COMPILER | `--cuda`/default 13.1 | nvcc from toolchain_for (probe) or `--nvcc` | setup superset |
| CMAKE_CUDA_ARCHITECTURES | `--arch` list, passed as given | the cards' cc (arch_setting); all-pre-Turing list -> sub-list; a mixed list keeps 75 (warns) | setup differs on mixed lists (by design) |
| SAGUARO_ENABLE_CUDA=ON | yes | yes (top branch) | same |
| SAGUARO_ISA_FLOOR=avx | always (any arch list) | T4 path: hardcoded avx; Pascal/Volta path: only when the setup names it (probe: avx on an AVX1-only CPU; else the host's) or `--isa-floor` | **build.sh-only: the avx pin on any arch list** (see below) |
| SAGUARO_BUILD_DSV41=ON | yes | yes | same |
| SAGUARO_BUILD_TESTS=ON | yes | yes (CUDA branch hardcodes ON) | same |
| SAGUARO_BUILD_CONVERSATION_TESTS=ON | yes | yes (CUDA branch) | same |
| SAGUARO_GGML_DIR | third_party/llama.cpp (QFN_GGML_DIR) | SAGUARO_QFN_GGML_DIR (same pin) | same |
| SAGUARO_MMQ_TAB=ON, MMQ_TAB_TYPES= (empty), MMQ_TAB_KQ_TYPES=q4_k;q5_k;q5_1;q8_0 | yes | yes, the same three values | same |
| kq libraries (strata_kq, strata_kq_tab) | built | built (same targets) | same |
| x3b (Qwen3.6-35B-A3B reference path: strata_qwen35/strata-q36) | no flag of its own | no flag of its own (inside engines/qfn, built with SAGUARO_ENABLE_CUDA, not gfx906) | same; CI builds strata-q36 explicitly |
| CMAKE_CUDA_HOST_COMPILER | g++-cap pick (cuda_gcc_max, no probe) | toolchain_for probe + host_compiler_defs (nvcc + POSIX C/CXX); **passed to the sub-build only on the Pascal path before this step** | setup superset, one gap fixed in step 2 |
| CUDAToolkit_ROOT | no | yes (toolkit_root_defs) | setup-only (build.sh lacks it) |
| Pascal/Volta on CUDA 13 | refused up front, with the reason and where 12.x lives | nvcc_range filters auto-found toolkits; a given `--nvcc` was NOT range-checked | **fixed in step 2** (cuda_arch_refusal in toolchain_for) |
| existing build dir | refused | reconfigured in place (setup owns build/) | build.sh-only guard; kept out of the new tool (a dev build dir is reconfigured by design) |
| nice -n 5, QFN_TARGETS | yes | no (jobs capped at RAM/4 GB; targets fixed) | build.sh-only; not user-relevant tuning |
| CUDA_DEVICE_ORDER / CUDA_VISIBLE_DEVICES | no | yes | setup-only |
| vision (VISION=1) | engines/qfn/tools/vision standalone | compile_vision_qfn: same project/flags + stamp, build-vision-qfn | setup equivalent/superset |

### HIP and Metal

- build_hip.sh vs the top HIP branch: the same SAGUARO_ENABLE_HIP/PREFILL_MMQ/DSV41/GGML_DIR; build_hip.sh
  additionally builds **every test target** (`all`, TESTS=1 default) - the CI `qfn-hip-compile` job's point -
  while the setup passes `-DSAGUARO_BUILD_TESTS=${MAYA_BUILD_TESTS}` (OFF) and builds `strata` alone.
  build_hip.sh stays as it is (the engine-internal HIP compile check CI runs); tools/build.py covers the
  setup's HIP recipe.
- Metal: no build.sh equivalent; the setup's path is engines/qfn/metal's own project (the top CMake has no
  QFN Metal branch) - tools/build.py --backend metal calls that same function.

### T4/AVX1 tuning that exists only in build.sh

1. `-DSAGUARO_ISA_FLOOR=avx` on **any** arch list (including `--arch 61` on an AVX2 host): the top CMake
   hardcodes avx on the T4 (non-pre-Turing) path but leaves the build host's floor on the all-pre-Turing path
   unless the setup names one (its probe: avx only on an AVX1-only CPU; `--isa-floor avx` says it directly -
   the documented setup option for building on one PC to run on an older one). Kept as the setup's behaviour
   (deliberate, per CMakeLists.txt's comment), now reachable with `--isa-floor`.
2. The up-front Pascal/Volta-on-CUDA-13 refusal for a *given* toolkit - moved into the setup's path in step 2
   (cuda_arch_refusal), so `--nvcc` gets the same reason build.sh gave.
3. The existing-build-dir refusal and `nice -n 5` - script manners, not tuning; not carried over (a dev build
   reconfigures its dir by design).

Everything else build.sh set for the measured T4 build (sm_75, the MMQ-tab types, the KQ-tab types, DSV41,
tests, the kq libraries, the avx floor on the T4 path) the top CMake already passes with the same values.

(step 2 and 3 to be filled in below as they land)