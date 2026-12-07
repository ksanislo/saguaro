# REPORT-win2-ci.md - item J: windows.yml points at the current QFN target + vision-qfn and the engines that build on Windows today

Date: 2026-12-07 · Branch: `saguaro/q1-win2-ci` (base `ec20e9978`, the tip of `saguaro/dev`) · Role: coder, unattended, CPU only

## What the plan asked for

Item J of PART2-ALL.md (the worktree's `PLAN-win2-ci.md`, a one-paragraph summary - PART2-ALL.md itself is outside
the worktree and unreadable here, the same gap the win2-tools report recorded): windows.yml "still builds the
deleted strata-q36; point it at the current QFN target (saguaro-qfn) + vision-qfn, add --help-only steps for the
engines that build on Windows today (glm, ds4, mm3) and stub steps (commented, with the item letter) for hy4/ik2/ling.
Keep the tools suite step continue-on-error. Do NOT enable Actions (Ken's call); validate the YAML with python yaml +
actionlint if present."

## The plan's premise was stale - and what the job built instead

The job did not build strata-q36 any more: `ea1e81fc0` (2026-12-06, after strata-q36's deletion in 1.3.1) had
already replaced that with `saguaro-qfn maya-hy4` - the top project's configure plus the two engines the Windows
setup offers since 1.3.5. The plan's directions were carried out against that state:

- **saguaro-qfn**: kept - the top project with `-DSAGUARO_QFN=ON` (the setup's own `compile_engine` line, unchanged),
  engines/qfn as its external project at `build/qfn/saguaro-qfn.exe`.
- **vision-qfn** (new): its own configure + build steps - `engines/qfn/tools/vision`, the `strata-vision` target,
  `saguaro.py`'s `compile_vision_qfn` line: `-DLLAMA_DIR` the pinned llama.cpp, `-DSAGUARO_VISION_CUDA=ON`,
  `-DCMAKE_CUDA_ARCHITECTURES=75`, `-DSAGUARO_PORTABLE=OFF`; the reader lands at
  `build-vision-qfn/bin/vision-qfn.exe` (the target's `RUNTIME_OUTPUT_DIRECTORY`/`OUTPUT_NAME`).
- **glm / ds4 / mm3** (new): `maya`, `maya-ds4`, `maya-mm3` (the OUTPUT_NAMEs saguaro-glm / saguaro-ds4 /
  saguaro-mm3) joined the build step - the three engines the Windows setup offers beside QFN - and the load smoke
  covers them.
- **hy4 / ik2 / ling**: commented stub build steps, each naming the engine, its CMake target, the state of its
  Windows path and its task branch (`saguaro/q1-win2-hy4` / `-ik2` / `-ling`):
  - hy4: offered since 1.3.5, "written for Windows, not yet built or run on a Windows PC"; this job compiled
    maya-hy4 until now (`ea1e81fc0` had added it) - the plan stubs it, the hy4 item takes it over (open question 2).
  - ik2: the NVIDIA path does not build it on Windows at all yet (CMakeLists.txt's `NOT WIN32` at the saguaro-ik2
    block, :1472).
  - ling: `SAGUARO_LING_WINDOWS=ON` (the default) defines the target on Windows (:1594-1642), not yet proven by a
    runner.
- **Tools suite step**: unchanged - `continue-on-error: true`, `CUDA_VISIBLE_DEVICES: ""`,
  `unittest discover -s tools -p "test_*.py"`.
- **Triggers**: unchanged (push to main and saguaro/dev, workflow_dispatch); Actions stays off - Ken's call. Nothing
  was enabled, added or removed around the workflow's activation.
- **timeout-minutes 45 -> 120**: the job now runs two separate ggml-cuda compilations (the engine's and
  vision-qfn's are their own build folders) plus three more CUDA engine targets on the 4-core runner at -j 3. The
  old 45 was sized for two engines and has never been exercised (Actions is off) - open question 3.

## What changed

One step, one commit, `14fc99035`, two named paths:

- `.github/workflows/windows.yml` (+68/-19 area): header comment, the timeout, the llama.cpp comment (vision-qfn's
  LLAMA_DIR now reads it too), the configure comment, the build step's target list, the two vision-qfn steps, the
  smoke step, the stub block.
- `docs/WINDOWS.md` (one sentence): the page's CI line said "GitHub Actions compiles the QFN engine and saguaro-hy4
  here" - it now names what the job compiles (the QFN engine, vision-qfn, saguaro-glm, saguaro-ds4, saguaro-mm3).
  No test pins the page (checked: no tools module reads docs/WINDOWS.md; saguaro.py's two mentions are message text
  pointing at the page, not its content).

The smoke step's exit codes were read out of the sources, all five parse loops verified free of CUDA calls before
their handlers:

- saguaro-qfn `--help`: the engine's own parser (the job already ran it; unchanged).
- saguaro-glm `--help`: `generate.cpp:5805` - usage(), return 0.
- saguaro-ds4 `--help`: `ds4_main.cpp:5255` - usage(), return 0.
- saguaro-mm3: knows no `--help` - the unknown-option branch returns usage(), exit 2 (`mm3_main.cpp`'s loop,
  `else return usage()`), the same parse-before-device guarantee; the step checks the code:
  `--help > /dev/null || [ $? -eq 2 ]`. A load failure (missing DLL, any other code) still fails the step - which
  is the point of the smoke.
- vision-qfn: knows no `--help` either; `--version` prints and returns 0 inside its argument loop
  (`strata_vision.cpp`), before `llama_backend_init`.

The exe paths were checked against the sources that name them: `qfn_exe()` (saguaro.py:930, `build/qfn/saguaro-qfn.exe`),
`EXE`/`DS4_EXE`/`MM3_EXE` (saguaro.py:128/607/702, `build/saguaro-{glm,ds4,mm3}.exe`), `qfn_vision_exe`
(saguaro.py:813, `build-vision-qfn/bin/vision-qfn.exe`), and the CMake `OUTPUT_NAME`s / the external project's
`BINARY_DIR`.

## Checks run, and their results

All CPU-only; no GPU, no engine, no nvidia-smi. Repo venv `/opt/llm/saguaro/.venv/bin/python`, from the repo root.

1. **YAML validation (the plan's)**: pyyaml parsed `.github/workflows/windows.yml` and read back the 14 steps in
   order, `timeout-minutes: 120`, and the tools step's `continue-on-error: true` with `CUDA_VISIBLE_DEVICES: ""`;
   tests.yml, macos.yml and badges.yml parse too (untouched). Log: `scratch/yaml-validate.log`.
2. **actionlint**: not installed here (`command -v actionlint` empty, no vendored copy in the repo) - the plan says
   "if present", so it is N/A; the first lint is the manager's.
3. **The bash exit-code idiom**: verified under `set -e -o pipefail` (GitHub's default bash step) with stand-in
   scripts - exit 2 passes the `|| [ $? -eq 2 ]` check, exit 3 fails the step.
4. **The plan's engine build into a NEW dir (nice -n 19): not run** - the diff is a workflow YAML and one doc
   sentence; no C++ or Python source changed, so no Linux behaviour can change and there is nothing to compile that
   did not compile before (the win2-update report skipped the same way for a non-engine diff, reason agreed). The
   Windows run of the job itself is the manager's once Actions is on - listed below.
5. **The touched suites: none** - no Python module changed, and the plan names no test module, so per the run
   instruction none was run. The only tools test that mentions workflows at all (`tools/test_changed.py:105`) uses
   `tests.yml` as a generic path example and reads no workflow content.
6. `ref/` was read as the plan asked: reference forward passes (glm.py, ling.py, load.py) and the upstream-llama.cpp
   note - kernel-parity material for the GLM/Ling engine work, no bearing on windows.yml.

## For the manager (GPU / Windows / Actions)

- The first real run of the job, once Ken enables Actions (or via workflow_dispatch on a branch): the five-target
  build plus vision-qfn on windows-latest, and whether 120 minutes holds - the job has never run, so every timing
  in the file is a guess.
- On a real Windows runner: saguaro-mm3's exit-2 usage and vision-qfn's `--version` (both verified from source only
  here), and the five exes loading their CUDA DLLs without a driver.
- vision-qfn's `-DSAGUARO_PORTABLE=OFF` on a GPU-less runner (GGML_NATIVE with an explicit
  `CMAKE_CUDA_ARCHITECTURES=75`): the setup's own line, but no Windows PC has run compile_vision_qfn yet either
  ("written for Windows, not yet built or run on a Windows PC") - the first dispatch settles it.
- The GPU parity tests stay on the maintainers' cards, unchanged (CONTRIBUTING.md).

## Open questions

1. **The stubs' item letters.** The plan wants the hy4/ik2/ling stubs "with the item letter" from PART2-ALL.md.
   The letters are not recoverable from the worktree: PART2-ALL.md is outside it (unreadable here by rule), and no
   copy exists in the git history (searched every branch's trees and the commit messages; the known letters - F+G
   win2-tools, H win2-update, J win2-ci - come from the sibling reports, which never list the hy4/ik2/ling ones).
   The stubs name the engine, its target, its Windows state and its task branch instead; the manager should fill the
   letters in (three comment lines) or confirm the naming stands.
2. **hy4's removal from the live build.** The plan stubs maya-hy4 out of the job although `ea1e81fc0` - newer than
   the strata-q36 state the plan describes, and the manager's own commit - had just added it, with hy4 "offered on
   Windows as a source build" since 1.3.5. The plan's direction was followed (stub, with the reason and the
   ea1e81fc0 reference in the comment); if the hy4 item wants the compile check kept live until its task lands, it
   is one target in the build step and one line in the smoke.
3. **timeout-minutes 120** is a reasoned guess, never exercised (Actions off). Tune after the first dispatch.
4. **The vision configure's generator line** mirrors the engine's (`-G Ninja`, no `-DCMAKE_MAKE_PROGRAM` - the setup
   passes that only when it finds ninja itself; the runner image has ninja on PATH). If the first run disagrees,
   that is the line to look at.

## Housekeeping

Named-path commit (`14fc99035`: `.github/workflows/windows.yml`, `docs/WINDOWS.md`), no attribution lines, the
PLAN left uncommitted as usual. This report is force-added past the shared info/exclude that names
REPORT-win2-ci.md - the house way (precedent: the win2-tools and win2-update reports). Temp files under
`scratch/` only; no path outside the worktree was read, listed or written.