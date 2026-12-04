# REPORT - CI1: a Windows compile check in GitHub Actions (compile only, no GPU)

Plan: `PLAN-ci1-windows-compile.md`. Branch: `saguaro/q1-ci1-windows-compile`, base `5b832cbf2` (dev/v1.2.9 tip).

## What changed

### `.github/workflows/windows.yml` (new)

One job, `qfn-windows`, on `windows-latest`, `timeout-minutes: 45`, triggered on push to `main` and `saguaro/dev`
plus `workflow_dispatch` (the plan's trigger list; unlike tests.yml/macos.yml it does not run on `pull_request` -
the plan names only those two pushes and dispatch). `permissions: contents: read`, like the other workflows.

Steps, in order:

1. **checkout** - the repo, as the other workflows.
2. **CUDA 12.8** - `Jimver/cuda-toolkit@v0.2.25` with `method: network` and `sub-packages: ["nvcc","cudart","cublas"]`:
   the minimal nvcc + cudart + cublas the plan asks for (engines/qfn links exactly `CUDA::cudart` and `CUDA::cublas`,
   engines/qfn/CMakeLists.txt:234-235/289-290). No `use-gpu-arch`: there is no GPU on the runner to detect. The action
   caches the toolkit install itself - the plan's "cache the toolkit".
3. **llama.cpp, cached tarball** - the pin `3cf03257f219afbe7334045ff7c6a06ac68c627d` (setup.py:29 `LLAMA_CPP_COMMIT`,
   the same commit engines/qfn's own FetchContent fallback pins, engines/qfn/CMakeLists.txt:1909). `actions/cache@v4`
   keys the tarball `third_party/llama-cpp-3cf03257f.tar.gz`; on a miss it downloads from codeload.github.com; then
   `tar -xzf` + `mv` into `third_party/llama.cpp`. That folder serves two consumers, as in tests.yml's python job:
   ggml for the engine build (`-DSAGUARO_GGML_DIR`), and gguf-py + tools/mtmd for the tools suite (tools/_paths.py,
   test_inkling2v_patch.py). The plan's "cache ... ggml fetch".
4. **Python 3.12** (`actions/setup-python@v5`) + a venv with the same packages tests.yml installs (numpy jinja2 regex
   pyyaml tqdm psutil jsonschema) - for the tools suite only; the engine build needs nothing from Python.
5. **Configure** - `cmake -S engines/qfn -B build-qfn -G Ninja -DCMAKE_BUILD_TYPE=Release
   -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_ISA_FLOOR=avx
   -DSAGUARO_GGML_DIR=$GITHUB_WORKSPACE/third_party/llama.cpp`. These are the setup's options for this engine, read
   from saguaro.py's Windows build path (compile_engine -> the top project's qfn_engine ExternalProject,
   CMakeLists.txt:2413, which passes `-DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<archs> -DSAGUARO_GGML_DIR=...`)
   and tools/qfn/build.sh's standalone list; the plan's "engines/qfn standalone with SAGUARO_ENABLE_CUDA=ON,
   CMAKE_CUDA_ARCHITECTURES=75, the AVX floor". sm_75 is the T4 tier build.sh measures on; the AVX floor is
   `-DSAGUARO_ISA_FLOOR=avx` (build.sh:15). MSVC 2022 and CMake/Ninja come from the runner image; CMake finds VS's
   compiler itself (no vcvars step - the setup's vcvars .bat wrapper exists for saguaro.py's own probing, and under
   Actions CMake locates the toolchain from the image directly).
6. **Build** - `cmake --build build-qfn --target strata strata-q36 -j 3`. The plan's two targets: `strata` (whose
   OUTPUT_NAME is saguaro-qfn, engines/qfn/CMakeLists.txt:867) and `strata-q36` (CMakeLists.txt:910, the Qwen3.6 path).
   `-j 3` instead of ninja's default cpu+2 = 6 on the 4-core runner: nvcc/ptxas take 2-4 GB each on the big kernels and
   the runner has 16 GB - saguaro.py's compile_engine caps its own jobs at min(cores/2, RAM/4 GB) for the same reason.
7. **Load smoke, no GPU touched** - `build-qfn/saguaro-qfn.exe --help` (usage text, exit in the option loop,
   generate.cpp:2992, before any device call - the same guarantee macos.yml's qfn-metal job relies on for
   `saguaro-qfn --help`) and `build-qfn/strata-q36.exe` with no arguments (its usage, "saguaro q36: --model is
   required", exit 2, q36_engine.cu:3784 - its argument loop parses and returns before its first CUDA call,
   q36_engine.cu:3722 onward). This catches a link error or a missing DLL (cudart/cublas, on PATH from the toolkit)
   without launching any kernel.
8. **Tools suite on Windows** - `python -m unittest discover -s tools -p "test_*.py"` with `CUDA_VISIBLE_DEVICES=""`,
   the plan's command, Python 3.12 venv. **`continue-on-error: true`** with a 15-minute step timeout: the suite has
   never run on Windows (tests.yml runs it on ubuntu only), and the plan says "if it runs there" - so a first-run
   failure is a warning in the run log, not a red workflow; the compile check is this file's point. Once a green run
   proves it passes, the flag comes out (the comment in the file says so).

### `docs/WINDOWS.md`

One line after the intro paragraph: GitHub Actions compiles the QFN engine on Windows on every push to `main` and
`saguaro/dev` (windows.yml: VS 2022, CUDA 12.8, sm_75 - compile only, no GPU on the runner), with a link to the file.

## Commits

- `306d011a4` CI1: windows.yml - the QFN engine compiled on Windows (the workflow)
- `e895fb558` CI1: docs/WINDOWS.md - one line
- `7ea13c280` CI1: windows.yml - comment line-reference fix (FetchContent pin is at CMakeLists.txt:1909)
- (report commit follows)

## Tests run here, and their results

Actions cannot run locally (the plan says so), so the checks are static:

- **YAML parse**: `.github/workflows/windows.yml` parsed with pyyaml (`/opt/llm/saguaro/.venv/bin/python -c "import yaml; yaml.safe_load(...)"`) - OK, job `qfn-windows` with all 11 steps and their keys read back as intended. actionlint is not installed here (`which actionlint` -> nothing).
- **Line references in the workflow comments re-checked against the tree**: pin `3cf03257...` = setup.py:29 and
  engines/qfn/CMakeLists.txt:1909; `strata` -> OUTPUT_NAME saguaro-qfn at engines/qfn/CMakeLists.txt:867;
  `strata-q36` at :910; `qwen35::run` at src/qwen35/q36_engine.cu:3722 and its usage/return 2 at :3784;
  `--help` -> usage(), return 0, at engines/qfn/src/program/generate.cpp:2992; the cudart/cublas-only link at
  engines/qfn/CMakeLists.txt:234-235, 289-290; the top project's qfn_engine ExternalProject options at
  CMakeLists.txt:2405-2420; AVX floor as `-DSAGUARO_ISA_FLOOR=avx` in tools/qfn/build.sh:15.
- **No test modules were run locally**: the plan names none to run here (the tools suite is a CI step, not a local
  check), and no GPU binary, engine or nvidia-smi was started. The only code the plan changes is the workflow and the
  docs line; `serve/qfn_engine.py` was not touched.
- The three commits contain only `.github/workflows/windows.yml` and `docs/WINDOWS.md` (`git show --stat` per commit).

## GPU tests left to the manager (none run here, as the plan and the run rules require)

- The new workflow itself needs a push to trigger - first Actions run of `windows.yml` on a `windows-latest` runner.
  Expect on the first run: a cold llama.cpp fetch and a cold CUDA toolkit download (~10 min) and the sm_75 build of
  85 .cu files at -j 3; if it exceeds 45 min the timeout or the job count is the knob.
- The engines' real GPU tests are untouched by this workflow and stay where they are: the engine's parity tests
  (`glm_*_parity --selftest`), the QFN ctest parity suites and `tools/qfn/build_hip.sh`'s HIP parity tests
  (tests.yml's `qfn-hip-compile` job, workflow_dispatch-gated), and the V100/RX-9070XT runs CONTRIBUTING.md asks for
  before a merge.
- If the first Windows run fails, the two likely causes to look at first (both are environment, not source):
  CUDA 12.8's MSVC support ceiling vs the runner image's VS 2022 toolset version (the error text says "unsupported
  Microsoft Visual Studio version" - docs/WINDOWS.md:14-20 documents the pairing rules), and the tools suite's
  first-Windows failures (its step is continue-on-error, so its log is separate from the compile verdict).

## Open questions

1. **Jimver/cuda-toolkit@v0.2.25**: pinned to a version this tree's history does not otherwise reference. If the
   manager prefers a different pin (or llama.cpp's current one), only that `uses:` line changes.
2. **The tools suite gate**: `continue-on-error` until a green Windows run. Should it become a hard gate once green
   (the comment in windows.yml says the flag then comes out)?
3. **`-j 3`** is chosen for the 16 GB runner, mirroring saguaro.py's RAM/4 GB rule rather than the measured peak of
   this tree's kernels on MSVC; a first-run OOM (or a comfortable margin the other way) would tune it.
4. **Trigger branches**: the plan names `main` and `saguaro/dev` (both exist: `saguaro/saguaro/dev` on the saguaro
   remote, `saguaro/main` locally); unlike the other workflows there is no `pull_request` trigger, per the plan.
5. Whether the DSV41 target and the parity/bench test binaries (build.sh builds them with
   `-DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_DSV41=ON`) should join the Windows build later: the plan names only
   `strata` and `strata-q36`, so they are out - and their compile would double the job's time.