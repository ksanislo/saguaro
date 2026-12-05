# U4 - one build entry point for every backend and every build (REPORT)

Base: saguaro/dev (e2ff07527). Plan: PLAN-u4-one-build-entry.md.
Commits: 8c8a97f83 (step 1, this report's side-by-side) - a8b48bb32 (step 2) - a3afba639 (step 3) - this one.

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

## Step 2 - what moved where (commit a8b48bb32)

The top-level CMake (the setup's path) is the only recipe; nothing is retyped anywhere else.

- **`tools/build.py` (new)** - the one build entry point: `<build dir> [--backend cuda|hip|metal] [--arch ...]
  [--nvcc ...] [--host-compiler ...] [--isa-floor ...] [--rocm ...] [--llama-dir ...] [--gpu ...] [--vision]
  [--print]`.  It calls the setup's own functions (saguaro.compile_engine / compile_engine_hip /
  compile_engine_metal_qfn / compile_vision_qfn) with the build dir patched in, so a dev build writes the
  setup's configure lines: the top project with `-DSAGUARO_QFN=ON` for CUDA and HIP (engines/qfn its
  ExternalProject, the measured T4 options named by the top CMakeLists), engines/qfn/metal's project on a Mac.
  Refusals come first and in the old build.sh's order: the setup's own build folders (build, build-hip,
  build-metal, build-sycl) -> the toolkit's (CUDA 13 + sm_6x/sm_70, `cuda_arch_refusal`) -> the llama.cpp
  checkout -> ROCm's clang++.  `--print` shows every line without running anything (no compiler, no GPU).
  The stamp goes to `<dir>/QFN-BUILD.json`; the live build/'s stamp is never touched.
- **`saguaro.py`** - `cuda_arch_refusal(archs, nv_version)` (new, next to nvcc_range/toolkit_hint): why a given
  toolkit cannot build for these archs, with the reason and where the 12.x toolkit lives; `toolchain_for` now
  refuses a given `--nvcc` with it (before: only auto-found toolkits were filtered by nvcc_range, so a given
  CUDA 13 + Pascal pair died mid-compile - what tools/qfn/build.sh refused up front on its own).
- **`CMakeLists.txt`** - the host compiler the outer build pins (`--host-compiler`, or the setup's pick) now
  goes to engines/qfn's sub-build on every CUDA arch list (before, only the all-pre-Turing branch passed
  `CMAKE_CUDA_HOST_COMPILER`, so an explicit host compiler on a T4 build left the sub-build's nvcc on the
  default g++); the Pascal branch keeps pinning C/C++ even with no host compiler given.
- **`tools/qfn/build.sh`** - a thin wrapper over tools/build.py; its CLI kept (`<build dir>`, `--cuda` folder
  or nvcc, `--arch`, `-h`, `VISION=1`, `QFN_GGML_DIR`).  Its own Pascal guard, g++-cap pick, build-dir refusal
  and `nice -n 5` are gone with it: the first two are the setup's now (supersets), the last two were script
  manners (a dev build reconfigures its dir by design).  `QFN_TARGETS=` is gone (the top CMakeLists names the
  targets: strata, strata_kq, strata_kq_tab).
- **`tools/qfn/build_hip.sh`** - stays as it is: the engine-internal standalone HIP recipe the `qfn-hip-compile`
  CI job runs (it builds every test target, `TESTS=1` default; the top HIP branch builds `strata` alone with
  the tests the setup turns off).  The plan named only build.sh; migrating CI is the manager's call (open
  questions).
- **Docs** - `docs/SETUP.md` ("Building without the setup" now names tools/build.py and the wrapper, and what
  each backend takes), `docs/DIVERGENCE.md` item 4 (the helpers paragraph: tools/build.py is the one entry
  point; the host-compiler forwarding), `.github/workflows/windows.yml`'s header comment (build.sh wraps
  build.py; the job's own minimal standalone line is unchanged).

## Step 3 - tests (commit a3afba639)

- **`tools/test_build_py.py` (new, 13 tests)** - the configure lines each backend generates, read with
  `cmake_steps`/`pick_cmake` patched (no compiler runs, no GPU, no network): CUDA sm_75 (the setup's line:
  `-DSAGUARO_QFN=ON`, `CUDAToolkit_ROOT`, target `saguaro-qfn`); Pascal `--arch 61` with the probe's
  `-DSAGUARO_QFN_ISA_FLOOR=avx` and the host compiler's nvcc + C/C++ flags; `--isa-floor none` passed as it
  is; HIP gfx1201 (`-DMAYA_ENABLE_HIP=ON`, ROCm's clang, `-DSAGUARO_QFN=ON`); Metal (engines/qfn/metal,
  `-DMETAL_CPP_DIR`, target `strata`); the picture reader (`-DSAGUARO_VISION_CUDA=ON`, target
  `strata-vision`); `--print` for all three backends (nothing runs, nothing is made); and the refusals:
  CUDA 13 + sm_6x before anything runs (the reason, where 12.x lives, no build dir made), a bad `--arch`,
  the setup's own build folders, no llama.cpp checkout, no ROCm.
- **`tools/test_qfn_build_sh.py` (rewritten, 10 tests)** - the wrapper's own job: its CLI mapped onto
  tools/build.py (`--cuda` folder -> its `bin/nvcc`, a binary kept; `--arch`; `VISION=1` -> `--vision`;
  `QFN_GGML_DIR` -> `--llama-dir`; no `--cuda` -> the setup's probe default), `--help`, the usage errors, and
  the header still sending users to `./saguaro.sh --setup`.  Driven with a fake python3 that records its
  arguments.  The Pascal refusal moved to tools/test_build_py.py (it is the setup's now).
- **`tools/test_qfn_cmake.py` (+1 test, 2 total)** - the host compiler reaches the sub-build on every arch
  list (the forwarding stands before the Pascal branch; the old Pascal-only `set(_qfn_extra ...)` form is
  gone), next to the existing ninja test.

### Tests run (CPU-only, one at a time, with /opt/llm/saguaro/.venv/bin/python)

| module | result |
|---|---|
| tools.test_qfn_build_sh | 10 OK |
| tools.test_build_py | 13 OK |
| tools.test_qfn_cmake | 2 OK |
| tools.test_setup_qfn | 169 OK (1 skipped) |
| tools.test_maya_pascal | 4 OK |
| tools.test_maya_hip | 64 OK |
| tools.test_repo_tidy | 1 FAILED - by design on a task branch: it refuses tracked REPORT-*.md files, and the task instructions say to commit this one (its docstring: "drop them at the merge") |

## Left to the manager (GPU work - none run here)

- A real build per backend through the new entry point: `tools/build.py scratch/build-t4` (T4, sm_75),
  `--arch 61 --nvcc <CUDA 12.x>` (P40), `--backend hip --rocm /opt/rocm` (gfx1201), `--backend metal` on a Mac;
  each with `--vision` where the model reads pictures, and the resulting `saguaro-qfn` started (the card tests'
  `SAGUARO_TEST_EXE` candidate flow is unchanged - it only needs a build dir).
- The `qfn-hip-compile` CI job (tests.yml) and the windows.yml compile job: untouched, but both comment
  references now point at tools/build.py; run them once on the push.
- `tools/build.py` on Windows (the compile_engine .bat path) - written against the setup's own functions, not
  exercised here.

## Open questions

1. `tools/qfn/build_hip.sh` stays the engine-internal HIP recipe (CI builds its test targets; the top HIP
   branch builds `strata` alone).  Migrate CI to `tools/build.py --backend hip` with a tests switch, or keep
   the split?  The plan named only build.sh.
2. The all-pre-Turing ISA floor: build.sh always pinned `avx`; the setup leaves the build host's floor on an
   AVX2 host unless the probe says AVX1 or `--isa-floor`/`SAGUARO_QFN_ISA_FLOOR` says otherwise (deliberate,
   per CMakeLists' comment).  Kept as the setup's; `tools/build.py --isa-floor avx` reproduces build.sh's pin.
   Right default for a P40 build made on a newer PC?
3. The refusal message for a given `--nvcc` now ends with the setup's "Setup stopped..." trailer (it goes
   through setup.fail); build.sh's was a bare echo.  Fine as it is?
4. CHANGELOG.md has no entry for U4 (the plan did not ask for one).
5. `./saguaro.sh --build-only --build-dir <dir>` (the plan's other form) was not wired: the thin tools/build.py
   form was chosen; saguaro.py's main() is untouched.
6. test_repo_tidy fails while this report is tracked (see above) - it must not reach a merge with the report
   in it.

## Files changed

- `tools/build.py` (new) - the one build entry point
- `tools/qfn/build.sh` - thin wrapper over it
- `saguaro.py` - `cuda_arch_refusal` + the `toolchain_for` refusal of a given `--nvcc`
- `CMakeLists.txt` - the pinned host compiler reaches engines/qfn on every CUDA arch list
- `tools/test_build_py.py` (new), `tools/test_qfn_build_sh.py` (rewritten), `tools/test_qfn_cmake.py` (+1)
- `docs/SETUP.md`, `docs/DIVERGENCE.md`, `.github/workflows/windows.yml` (comment)
- `REPORT-u4-one-build-entry.md` (this file)