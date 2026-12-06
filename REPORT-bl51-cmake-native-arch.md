# REPORT-bl51-cmake-native-arch

bl51: a plain `cmake` configure of the top project with `MAYA_ENABLE_CUDA=ON` now builds for this PC's own GPUs
(`native`) when no CUDA architecture is named, and a `CUDAARCHS` environment variable is kept. One code commit
(`a86711b12`, one file: `CMakeLists.txt`), the plan's caller audit (nothing to change), the plan's configure tests
on mangonel (configure only, `nice -n 19`, new scratch build dirs), and the plan's `tools/test_setup_*` arch-flag
modules. No GPU run, no engine run, no build of any target (the change is configure-time only), no attribution
lines, nothing outside the worktree.

## What changed

`CMakeLists.txt`, the `if(MAYA_ENABLE_CUDA)` block (the two upstream commits ported by hand into this tree's
block - never merged or cherry-picked; read here with `git show` from this repo's own object store, the plan's
`/data/llm/maya` path left untouched per the run's worktree rule; 213711c53 / #1241 was already in, pr-take-2):

1. **The default is `native`, not 120** (upstream 7e6c155ad): `set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING
   "CUDA architectures" FORCE)` before `enable_language(CUDA)`, so a plain configure builds for the building PC's
   own cards. The tree's existing native handling (the #56 block) then resolves it: below sm_60 left out, Pascal
   left out when a Volta or newer card is there, the cache keeps `native` so a later configure resolves again.
2. **A `CUDAARCHS` environment variable is kept** (upstream da8a1e4be): the default fires only under
   `if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")` - `CUDAARCHS` is CMake's own way
   of naming the architectures and `enable_language(CUDA)` reads it; overwriting it with a forced default would
   have swallowed it.
3. **A box with no GPU visible gets its own error** (the plan's "pick one and say why"): the native block's
   condition lost its `AND CMAKE_CUDA_ARCHITECTURES_NATIVE` guard and a new `if(NOT _found)` FATAL_ERROR names
   the fix:

       CMAKE_CUDA_ARCHITECTURES=native, but no GPU of this PC's was detected (nvcc's native detection returned
       'No CUDA devices found.-real'): name the architecture, e.g. -DCMAKE_CUDA_ARCHITECTURES=70 (or CUDAARCHS=70).

   **Why fail, not keep 120 as the no-GPU fallback:** (a) it is the block's own philosophy already - "none left is
   an error that says why" - and the tree's up-front-refusal habit (saguaro.py's `cuda_arch_refusal`,
   tools/build.py refusing a CUDA 13 toolkit for sm_6x/sm_70 before touching a build folder); (b) a silent 120
   fallback is the very mistake 213711c53 fixed - a plain configure building for a card the box does not have,
   which on an RTX 3090 box meant wrong answers past a couple of thousand tokens - one card over; (c) sm_120 needs
   a CUDA 12.8+ toolkit, so on the older toolkits a GPU-less build box actually runs, the "fallback" would only
   move the failure to mid-compile with nvcc's own wording instead of naming the fix at configure time. The
   measured baseline behavior before the change, for the record: a plain configure silently cached `120`
   (`scratch/build-bl51-base-native`: "Saguaro: CUDA enabled, arch 120").

The ported lines are byte-identical to upstream 7e6c155ad's final state (the two added comment lines and the
changed `if`/`set` lines); the no-GPU error and its comment are this tree's addition, in the block's own voice.

## The plan's caller audit - every caller names the arch, none relied on the 120 default

- **saguaro.py**: `compile_engine` always passes `-DCMAKE_CUDA_ARCHITECTURES=` from `arch_setting(archs)` (the
  cards' own compute capabilities - its docstring: never `native`, because that also builds for every other card
  in the PC); the same at the vision line (`:10008`) and the Intel/SYCL and HIP configure lines (the HIP one also
  passes `-DMAYA_ENABLE_CUDA=OFF` with `CMAKE_HIP_ARCHITECTURES` named). Unaffected by the default.
- **tools/build.py**: `DEFAULT_ARCH = {"cuda": "75", ...}` - `--arch` unset still configures through
  `compile_engine` with `75` named explicitly. **tools/qfn/build.sh** is a thin wrapper over it (its `--arch`
  default 75 arrives the same way); **tools/qfn/build_hip.sh** names `HIP_ARCHS` (default gfx1201) for engines/qfn
  directly; **tools/ds4/build_ernie_rx.sh** compiles with hipcc directly, no cmake.
- **CI**: `.github/workflows/windows.yml` configures engines/qfn with `-DCMAKE_CUDA_ARCHITECTURES=75` named (its
  header says so on purpose: "the runner has NO GPU"); `tests.yml` is CPU-only (its one compile job names
  `HIP_ARCHS=gfx1201`); `macos.yml` is Metal; `badges.yml` has no cmake. No workflow relies on the default, so
  none needed the fix the plan allowed for.
- **docs**: no BUILDING.md exists; SETUP.md's "Building without the setup" describes tools/build.py /
  tools/qfn/build.sh (arch named); every hand `cmake -S .` recipe in the docs is a HIP build
  (`MAYA_ENABLE_CUDA=OFF`); RELEASE-CHECKS.md's nightly cron only `cmake --build`s an existing build dir.
  DIVERGENCE.md's sm_60/61/70 passage is about engines/qfn's tiers, not the top default. Nothing stale, nothing
  to change.
- **engines/qfn/CMakeLists.txt:253-254** keeps its own `120` default for standalone configures - left as it is:
  upstream changed the top level only, and both routes into it (windows.yml, the top's ExternalProject
  `-DCMAKE_CUDA_ARCHITECTURES=${_qfn_archs}`) always name the list. Noted as an open question below.

## Tests run and their results (mangonel, configure only, nice -n 19, new scratch dirs)

Environment for every run: `-G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DMAYA_GGML_DIR=scratch/llama.cpp -DMAYA_BUILD_TESTS=OFF`
(the pinned llama.cpp 3cf03257f depth-1-fetched into scratch/ - the house pattern - so the configure runs whole;
cmake 3.31.6, nvcc 13.1.115, g++ 14.2).

- **(a) plain configure -> native, the PC's own cards detected: PASS.** With the session's GPU-hiding
  `CUDA_VISIBLE_DEVICES=` overridden to `0,1,2,3` for this one configure (the plan requires detection to see the
  PC's own cards and states plainly that configure's nvcc native detection is "no GPU use"; what ran was a
  device-property query at configure time - no GPU code, no engine, no nvidia-smi; this is the only place the
  run's env was overridden and why): `CMAKE_CUDA_ARCHITECTURES_NATIVE="75-real"` (the four identical sm_75 cards
  deduplicate to one arch entry), the tree's block resolves it, `-- Saguaro: CUDA enabled, arch 75`,
  maya-mm3 and saguaro-ik2 for 75, Configuring done (16.3s); the cache keeps `CMAKE_CUDA_ARCHITECTURES:STRING=native`
  ("a later configure looks again"), and a re-configure in the same dir re-resolves clean (Configuring done, 0.4s).
  Scratch dirs: `scratch/build-bl51-a-native`.
- **(b) CUDAARCHS=61 configure -> 61: the env var is kept - PASS; a whole configure cannot complete on this
  machine, for a machine reason that predates the change.** `CUDAARCHS=61` + plain configure: the cache holds
  `CMAKE_CUDA_ARCHITECTURES:STRING=61` - the default did not fire and `enable_language` read the env var, which
  is exactly what da8a1e4be keeps. The configure then stops inside `enable_language` at CMake's own compiler
  test: `nvcc fatal : Unsupported gpu architecture 'compute_61'` - CUDA 13 dropped Pascal, so CMake's
  test-program compile for sm_61 fails on mangonel's CUDA 13.1 before any of this tree's code runs. Verified
  orthogonal: `-DCMAKE_CUDA_ARCHITECTURES=61` given explicitly fails identically (`scratch/build-bl51-d61`);
  this is the same fact saguaro.py's `cuda_arch_refusal` states ("CUDA 13 dropped Pascal (sm_6x) and Volta
  (sm_70)") and the reason the tree refuses sm_6x on CUDA 13 up front. A full "configure -> arch 61" STATUS line
  needs a CUDA 12.x host (the sm_61 compile the tree owes since 1.2.5, as bl24/bl38 noted). Scratch dirs:
  `scratch/build-bl51-b61`, `-b61b`, `-b61c`, `-d61`.
- **(c) -DCMAKE_CUDA_ARCHITECTURES=75 -> 75: PASS.** `-- Saguaro: CUDA enabled, arch 75`, Configuring done
  (7.6s), cache `75` (`scratch/build-bl51-c75`). This run also proves the whole edited file parses and executes
  to the end.
- **(d) no GPU visible -> clear message: PASS.** The session env hides the cards (`CUDA_VISIBLE_DEVICES=`), which
  is the plan's "box with no GPU visible": plain configure fails with the new error quoted above, showing nvcc's
  own `No CUDA devices found.` inside it and naming both fixes (`scratch/build-bl51-nogpu`). Before the change
  the same box took the old block's misleading "none of this PC's GPUs ... compute capability 6.0 or newer" error
  (baseline `scratch/build-bl51-base-natexp`, observed pre-change).
- **The plan's test modules, one at a time** (the `tools/test_setup_*` that check arch flags - the grep over
  `tools/test_setup_*.py` for `cuda_arch` / `arch_setting` / `CMAKE_CUDA_ARCHITECTURES` matches exactly these
  two; the other `test_setup_*` files' "arch" is the fake cards' capability field, not an arch flag):
  - `tools.test_setup_qfn`: **Ran 210 tests - OK (skipped=1)** (`/opt/llm/saguaro/.venv/bin/python -m unittest
    tools.test_setup_qfn`). Its CMakeLists.txt string pins (`if(_qfn_old AND NOT _qfn_new)`,
    `set(SAGUARO_QFN_ISA_FLOOR`, ...) and the P40 cmake-line assertions are untouched by the change.
  - `tools.test_setup_all_gpus`: **Ran 4 tests - OK**.
  - Not run, and why: `tools/test_build_py.py`, `tools/test_maya_pascal.py`, `tools/test_qfn_build_sh.py` also
  mention `cuda_arch`, but the plan names `tools/test_setup_*` only and the run's rule is to run only the named
  modules; their inputs (saguaro.py, tools/build.py, tools/qfn/build.sh) are unchanged by this task - the audit
  above read them instead.

No build was run (the plan: "configure only, no build"; the change touches no compile rule), no GPU test exists
in this task ("No card batch" - the plan's own words), nothing ran a card: no engine, no test binary, no
nvidia-smi. The one env override is (a) above, stated there in full.

## GPU tests left to the manager

None owed by this task: the plan says "No card batch", and the change is configure-time only - every caller
names its architectures, so no built engine's bits can move. If the manager wants an on-card confirmation anyway,
the whole thing is one configure plus one build on a box with the cards visible (no special toolchain):

    cmake -S . -B build-bl51-card -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DMAYA_GGML_DIR=<pinned llama.cpp>
    # expect: "Saguaro: CUDA enabled, arch 75" on mangonel's four T4s, cache CMAKE_CUDA_ARCHITECTURES=native
    cmake --build build-bl51-card --target maya -j 8   # any target; the arch flags in build.ninja are -gencode ... sm_75

## Open questions

1. **engines/qfn's own standalone 120 default** (engines/qfn/CMakeLists.txt:253-254): a hand
   `cmake -S engines/qfn -B b -DSAGUARO_ENABLE_CUDA=ON` with no arch still silently caches 120. Out of this plan's
   scope (upstream changed the top level only; every route into engines/qfn in-tree names the list), but it is the
   same one-line shape and the same silent-default smell - a future task could give it the native default (it
   would need the filtering block too, or a plainer fallback, since engines/qfn has no #56 block).
2. **Test (b)'s whole-configure arm needs a CUDA 12.x host** - on mangonel only the env-var-kept half is
   observable (the cache entry); the compiler-test wall is CUDA 13.1's removal of Pascal, identical for an
   explicit `-D=61`. If the manager has a CUDA 12.x box, `CUDAARCHS=61 cmake ...` there should print
   "Saguaro: CUDA enabled, arch 61" plus the Pascal `-dlcm=ca` line.
3. **CMake's native detection deduplicates**: mangonel's four sm_75 cards arrive as `CMAKE_CUDA_ARCHITECTURES_NATIVE
   ="75-real"` (one entry), so "sm_75 x4" is visible only as "arch 75" - the four cards' identity never reaches
   the build list. Fine for identical cards (the build list is what matters); a mixed-cc PC would get one entry
   per distinct cc. The tree's block already deduplicates (`list(REMOVE_DUPLICATES _found)`), so nothing new.
4. **The plan's base reference is stale** (as bl48 noted): the plan says saguaro/dev at 787351163; this branch
   was cut at 22a0c5500, which is where `a86711b12` sits.
5. **CHANGELOG line owed at merge** (house pattern - no entry per task): the plain-configure default moving from
   120 to `native` is a user-visible behavior change for hand configures; the merge should say it, with the
   no-GPU error's wording.

## Housekeeping

- Commits: `a86711b12` (step 1, the only code change; steps 2-4 are audit and tests with nothing to commit).
  This report: force-added past the shared `info/exclude` that names `REPORT-*.md`, the house way for the task's
  report and the operator's instruction to commit it; the plan's own "never commit REPORT/PLAN files" reads
  against that instruction, and the house has resolved it this way since bl41 - the PLAN file stays uncommitted.
- `scratch/` (gitignored) holds the fetched pinned llama.cpp and the configure dirs named above; the run touched
  nothing outside the worktree (the upstream commits were read from this repo's own objects, not
  `/data/llm/maya`).