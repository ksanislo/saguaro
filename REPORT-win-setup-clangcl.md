# REPORT-win-setup-clangcl - the stock Windows setup builds what the 12-08 hand build built

Branch `saguaro/q1-win-setup-clangcl`, base `saguaro/dev` (ec20e9978). Four steps, three commits plus the
merge; everything CPU-only, no GPU touched (no CUDA/HIP binaries, no engine, no nvidia-smi).

## What was merged first

`saguaro/q1-win-builtins` (its 8 commits: the GCC-only builtins MSVC lacks dropped, the VLA -> std::vector fix,
the moe_mmq_tab signature static_asserts skipped under MSVC, NOMINMAX for every target on Windows, the clang-cl
VNNI/VBMI and per-`/arch:` feature flags in engines/qfn's CMakeLists, the session_log Windows stubs) merged as a
fast-forward - the branch sat directly on dev's HEAD, so no merge commit was created.

## What changed

### Step 1 - the compiler pick (commit 755456021: saguaro.py, tools/build.py)

- `find_clang_cl()` (saguaro.py, beside `host_compiler_defs`): LLVM's `clang-cl.exe` under
  `%ProgramFiles%\LLVM\bin` first, then PATH (`shutil.which`), else None. `LLVM_GET` is the one line that says
  how to get it: `winget install -e --id LLVM.LLVM` (or LLVM's own installer).
- `compile_engine` (saguaro.py): on Windows, for `QFN_TARGET` only, the configure line gains
  `-DCMAKE_C_COMPILER=<clang-cl>` and `-DCMAKE_CXX_COMPILER=<clang-cl>`; `-DCMAKE_CUDA_HOST_COMPILER` is NOT
  added, so nvcc's host compiler stays `cl` in the vcvars64 environment - the 12-08 split (the .cpp files by
  clang-cl, CUDA's host code by cl). engines/qfn's ExternalProject takes the two compilers from the top project
  (ExternalProject passes CMAKE_C_COMPILER / CMAKE_CXX_COMPILER down by default, and the top CMakeLists forwards
  them explicitly on its Pascal / Volta branch, CMakeLists.txt:2597-2598), and engines/qfn's
  CMakeLists (from the merge) keys its `/arch:` feature flags off `CMAKE_CXX_COMPILER_ID STREQUAL "Clang"`.
  Without clang-cl the build stops with `LLVM_GET` before anything compiles.
- `compile_vision_qfn` (saguaro.py), the CUDA branch: on Windows the reader's configure line takes the same two
  flags when clang-cl is there; without it the line is exactly as before (cl takes the reader's C++ - the
  reader's sources are not the ones that forced clang-cl, so this stays soft where the engine's is hard).
- `check_pc` (saguaro.py), the Windows block: for the `qfn` / `qwen4` families, a missing clang-cl is a
  problem line with `LLVM_GET` (found: an ok line saying the engine's C++ is clang-cl's and CUDA's host code
  stays cl). The Visual Studio check itself is unchanged.
- `tools/build.py`'s `check_tools`: a Windows CUDA build without clang-cl stops with `LLVM_GET` before anything
  downloads (the cmake/ninja check's pattern); HIP and Metal, and every non-Windows build, ask nothing.
- Deliberately unchanged: the other Windows targets (`maya` / GLM, `maya-ds4`, `maya-mm3`, `maya-hy4`) keep
  Visual Studio's cl exactly as before - windows.yml compiles those with cl today and the plan's goal is the
  saguaro-qfn.exe + vision-qfn.exe build. Linux and Mac configure lines are byte-identical (the new blocks are
  all inside `if WIN` / gated on `WIN`; the tests pin this).

### Step 2 - CUDA_PATH honoured as given (no code change needed)

`nvcc_candidates()` already lists `%CUDA_PATH%\bin\nvcc.exe` (after PATH's nvcc, before the Program Files
glob), so a toolkit unpacked outside Program Files and pointed at by CUDA_PATH is found, version-filtered and
picked like any other (verified by simulation before writing the test, and pinned by `CudaPathToolkit` in the
test module: the candidate is there, `find_nvcc` picks it, and `toolkit_root_defs` names
`-DCUDAToolkit_ROOT` for it so CMake cannot take cudart from another toolkit). Semantics kept as they are:
CUDA_PATH is a candidate, not an override - with several toolkits the newest that fits the GPUs wins, as
before; `--nvcc` remains the explicit pick. Nothing to commit for this step; the tests came with step 4.

### Step 3 - docs (commit b5725d6bb: docs/WINDOWS.md)

- The prerequisites list gains LLVM beside Visual Studio and CUDA: `winget install -e --id LLVM.LLVM`, what
  clang-cl is for (saguaro-qfn's C++ is compiled by it on Windows; MSVC's cl alone does not compile
  engines/qfn's generate.cpp, while the CUDA host code stays Visual Studio's cl) and where the setup looks for
  it (`C:\Program Files\LLVM` or PATH).
- The `--check` note now says Saguaro finds LLVM's clang-cl itself, as it finds Visual Studio's compiler
  environment.
- START-SAGUARO.bat: no change - it only bootstraps Python and creates the .venv, and its header already says a
  missing compiler is reported with where to get it, which is now the clang-cl line saguaro.py's check says.

### Step 4 - tests (commit 2179ef886: tools/test_setup_clangcl.py)

17 tests, CPU-only, WIN and the probes mocked (which/where stand-ins), no GPU, no network, no Windows needed:
`find_clang_cl` (Program Files first, PATH fallback, None); the Windows QFN configure line (clang-cl for C and
C++, CUDA's host unnamed, the winget stop without it); the other Windows targets and the Linux/Mac lines
unchanged; the vision reader's line (clang-cl when present, as before without); CUDA_PATH's toolkit as candidate
and pick with its CUDAToolkit_ROOT; build.py's check_tools (Windows CUDA stops without clang-cl with the winget
line, passes with it, asks nothing off Windows or for HIP).

## Tests run and their results

- `python -m unittest tools.test_setup_clangcl -v` (repo Python 3.13, CUDA_VISIBLE_DEVICES empty): **17 OK**,
  re-run at HEAD after the last commit: 17 OK.
- `py_compile` over saguaro.py, tools/build.py, tools/test_setup_clangcl.py: clean.
- `tools/build.py scratch/build-check --print` (shows the lines, runs nothing): the Linux QFN configure line is
  unchanged by this diff (no clang-cl, no host-compiler flags - WIN is False here).
- No other test module was run: the run's instruction is to run only the plan-named modules, and the plan names
  step 4's tests (this module). The suites that read what changed and are worth a manager pass: tools.test_setup_qfn
  (compile_engine's lines, the P40 recipe), tools.test_build_py (the configure lines and check_tools),
  tools.test_setup_vswhere (find_vcvars, untouched but adjacent).

## GPU / Windows work left to the manager (none run here)

- The real-PC build: the 12-08 recipe end to end through the stock setup on the mortar win11 VM (VS 2022 Build
  Tools MSVC 14.44, CUDA 13.5, LLVM clang-cl 23, CMake 4.4, Ninja, Python 3.12): `START-SAGUARO.bat --setup
  --model qwen3.8-flash-next` (and the qwen4 / vision entries), confirming saguaro-qfn.exe and vision-qfn.exe
  come out, nvcc's host code went through cl and the C++ through clang-cl.
- `--check` on that PC with LLVM absent (the winget problem line) and present (the ok line).
- tools\win_syntax_check.py over the merged engines/qfn changes if a Windows-syntax pass is wanted (the merge's
  own CI run covers it).
- windows.yml is untouched here; whether it should also configure with clang-cl (it compiles with cl today and
  builds the QFN engine with MSVC) is the manager's call - the plan did not name it.
- A HIP-on-Windows QFN build (compile_engine_hip / ROCm clang) is untouched by this diff.

## Open questions

1. The plan's step 3 says "the Windows install page from win-docs-135": branch `saguaro/q1-win-docs-135` (the
   page's Updating / Known limits sections and the README link) is NOT merged into this branch - the plan names
   only the q1-win-builtins merge - so the LLVM prerequisite went into the page this branch has. If win-docs-135
   is merged later, the two edits touch different parts of the same list and should merge cleanly.
2. "Offer to run that" (the winget install): the run chose "say exactly how to get it" - the setup's own rule is
   that it installs nothing system-wide (START-SAGUARO.bat's header, check_pc's closing fail), and winget installs
   system-wide, so offering to run it would cross that line. Easy to add as an ask() if the manager wants it.
3. clang-cl is required (hard stop) for the Windows QFN engine build but soft for the vision reader (falls back
   to cl, which may or may not compile the reader's sources - they are not the generate.cpp that forced
   clang-cl). If the manager's 12-08 run shows the reader also needs clang-cl, make that stop hard too.
4. CUDA_PATH semantics: kept as "a candidate, newest-that-fits wins" rather than "an override". The manager's
   box (one unpacked toolkit) works either way; an override (STRATA_NVCC-style, as another branch carries) was
   not asked for here.
5. The stamp (QFN-BUILD.json) does not record the clang-cl pick: installing LLVM after a failed build and
   re-running re-configures anyway (the configure line changes), but a stamp-diff tool would not see the
   compiler. Left as is - out of the plan's scope.

## Housekeeping notes

- The plan says "never commit REPORT/PLAN files"; the run's instruction says to commit this report. Committed as
  the run says, force-added past the shared exclude that names it (info/exclude line 803) - the house way
  (precedent: the win-docs-135 and win2-update reports), droppable at merge. PLAN-win-setup-clangcl.md left
  uncommitted.
- Named-path commits only (no `git add -A`), no attribution lines, no attribution footers. serve/qfn_engine.py
  and engines/qfn untouched by this run's own edits (the engines/qfn changes came in with the merge).
- Scratch: none left (the `--print` check creates nothing). No path outside the worktree was read, listed or
  written.