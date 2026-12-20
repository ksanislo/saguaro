# REPORT-hip-full-build-check: the HIP syntax check now compiles what CMake gives each target - beta.11's missing-link class fails the check, both ways proven

Branch `saguaro/q1-hip-full-build-check`, two commits, unpushed (the manager pushes). The plan
(`PLAN-hip-full-build-check.md`) is carried out in full; nothing was deferred, no BLOCKED.md was needed.

- `c29eadb7a` - `tests/ds4_index_score_tc.cu`: the `Case` struct gains the `edge` member its row generator reads
  (the file never compiled; found by the new check's sweep - details below).
- `c99501fd8` - `tools/hip_syntax_check.py` + `tools/test_hip_syntax_check.py`: the rewrite (details below).

Base: the branch sits on `e395a2760` (AMD build: strata_exec links the GPU runtime target - the beta.11 fix,
pulled from test/b13-hip as the plan asks; verified an ancestor of HEAD). Disclosure: `saguaro/q1-int-14n`'s
current tip `0bc232cfc` is exactly one commit ahead of `e395a2760` - "1.4.0-beta.13: VERSION and CHANGELOG",
no code - so the branch carries no VERSION/CHANGELOG bump; the manager's merge or a rebase at push time picks
that up (no file overlap with this branch's changes; the merge is clean either way).

## The defect and why the old check missed it

beta.11's stock update on mortar died at `engines/qfn/src/exec/stage_serve.cpp` (P4 unit 17's library
`strata_exec`): a plain `.cpp` that reaches `<cuda_runtime.h>` -> `include/maya/hip_compat/cuda_runtime.h:19`
-> `<hip/hip_runtime.h>`, while `strata_exec` did not link the GPU runtime target. On HIP that library's
compile carries no ROCm include path, so `hip/hip_runtime.h` is not found. Fixed in `e395a2760` (the library
links `${_strata_gpu_runtime_target}`, as `strata_conv` already did).

The merge checks passed because the old `tools/hip_syntax_check.py` mirrored CMake's flags by hand and added
the ROCm include path to every file itself - hiding exactly that defect - and its file list was a hand-kept
set (src/ + models/ + engines/qfn globs) that never touched `tests/` or most `.cpp` files. The plan's ask:
generate the per-file flags from a real CMake configure for gfx1201 and run `-fsyntax-only` per entry with
exactly those flags.

## What the check does now (`tools/hip_syntax_check.py`)

Three gates, in order:

1. **Static scan - the beta.11 class, before any compiler runs.** The check reads
   `engines/qfn/CMakeLists.txt` itself: every `add_library` target the HIP build configures whose sources
   transitively include `<cuda_runtime.h>` (include-closure over the tree's own headers, relative to the
   engine's include roots) must link `${_strata_gpu_runtime_target}`, `strata_hip_runtime` or `hip::host`
   (`strata_mmq`'s HIP branch links `hip::host` itself) - directly or through a PUBLIC/INTERFACE chain that
   reaches it. A three-valued guard-chain reader decides `if`/`elseif`/`else` blocks (AND/OR/NOT and variable
   conditions decided; every other form undecided, and undecided counts as in scope) so the CUDA-only targets
   (`saguaro_kq`, `saguaro_kq_tab`, `strata_mmq`'s CUDA branch, the parity blocks) stay out of the HIP build's
   scope without a hand-kept skip list - the old `QFN_CUDA_ONLY` list is gone; CMake's own guards decide now.
   Executables are not scanned (the plan's ask is the libraries; the sweep compiles the executables anyway).
   A miss fails the check naming the target and the source - the fast, compiler-free catch.

2. **A real configure - the setup's own HIP line.** The check configures the tree's own `CMakeLists.txt`
   (Ninja, `CMAKE_BUILD_TYPE=Release`, `CMAKE_EXPORT_COMPILE_COMMANDS=ON`) with the flags
   `saguaro.py`'s `compile_engine_hip` uses for the QFN target (`saguaro.py:3555`): `MAYA_ENABLE_HIP=ON`,
   `MAYA_ENABLE_CUDA=OFF`, `MAYA_PREFILL_MMQ=ON`, `MAYA_NATIVE_EXPERTS=ON`, `MAYA_BUILD_TESTS=OFF`, plus
   `SAGUARO_QFN=ON` + `SAGUARO_QFN_GGML_DIR` (so `engines/qfn` joins the one tree - the plan's "the setup's
   own HIP configure line" option), `CMAKE_HIP_ARCHITECTURES=gfx1201` (or `--arch`), `CMAKE_HIP_COMPILER`
   the `--rocm` toolchain's clang++, `CMAKE_PREFIX_PATH` the `--rocm` root, `MAYA_GGML_DIR` the `--ggml` pin
   (`/data/llm/toolchains/llama.cpp-3cf03257`, setup.py's LLAMA_CPP_COMMIT). One database covers `src/`,
   `models/`, `tests/`, `tools/`, `runtime/`, `engines/qfn/` and the pinned ggml - 609 entries at this tree.
   The configure dir is wiped each run (a stale cache is the #575 hazard) and lives under `--build-dir`
   (default `scratch/hip-syntax`).

3. **The sweep - the recorded compile, exactly.** Per `compile_commands.json` entry, the recorded command
   with its `-o OBJECT -c SOURCE` pair swapped for `-fsyntax-only`, run in the entry's directory, nothing
   added, nothing mirrored. A target that forgets the GPU runtime target loses that library's interface -
   the ROCm include path among it - in its recorded compile and fails here as it failed on the card host.
   Failures are reported per file with the compiler's own output; the run exits 1 on any failure.

**Toolchain adaptations - configure entries the database records and the sweep runs exactly.** The
`--rocm` syntax toolchain (149 MB: clang 20, `include/hip/*`, no device libs, no `lld`, no bundler, no
clang builtins runtime) needs three configure-side accommodations, each a `-D` entry in
`scratch/hip-syntax/configure.log`'s command line, each recorded in the database:

- `CMAKE_HIP_FLAGS="-nogpulib -x hip -std=c++20"` - no device libraries to link (syntax-only); CMake 3.31's
  HIP rule hands clang a `.cu` without a language marker when the HIP compiler's identification comes out
  unknown and clang then reads `.cu` as CUDA; and CMake 3.31's HIP language does not carry the tree's
  `CMAKE_CXX_STANDARD 20` into HIP compiles while the kernels are C++20 (`std::popcount`, `std::bit_cast`,
  `atomic::wait`).
- `CMAKE_CXX_FLAGS="-D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1"` - a GPU-gated library's plain `.cpp`
  compiles reach `hip_runtime.h` in C++ mode, where ROCm's `hip_common.h` auto-enables `__HIP_PLATFORM_AMD__`
  only for clang in HIP mode ("Other compiler (GCC,ICC,etc) need to set one of these macros explicitly").
- `CMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY` - the compiler test's link step wants clang's builtins
  runtime library, which the syntax toolchain does not carry.

**Where the ROCm install is full vs syntax-only.** With a full ROCm (`--rocm`), its own
`hip`/`hipblas`/`hipblaslt`/`rocblas`/`hip-lang` package configs and its real `lld` /
`clang-offload-bundler` are found and used as is; nothing is synthesized. With the syntax toolchain the
check synthesizes stand-ins under `--build-dir`: package configs whose `hip::host` carries the `--rocm`
root's `include` directory as an INTERFACE include (the beta.11 path - the path comes from the user's
`--rocm`, never from the check's own knowledge) with the root baked in absolute (try_compile test projects
do not see `-D` entries), and `lld` / `clang-offload-bundler` stand-ins placed last on PATH so a real one
always wins. The plan's fail-loud clause is honored: without `--rocm`'s clang and HIP headers the check
fails naming the paths; it never adds include paths of its own.

**CLI.** `--rocm` (env `SAGUARO_HIP_SYNTAX_ROCM`, then `ROCM_PATH`, then `/opt/rocm`), `--ggml`, `--arch`
(default `gfx1201`), `-j` unchanged; `--build-dir` new. The old positional FILE list is gone - the database
is the file list. The old hand-mirrored API (`sources`/`variants`/`command`, the `QFN_CUDA_ONLY` skip list)
is gone with the mirrors it kept. The tool stays HIP-only, as the plan is about the AMD build; the CUDA
side of the tree is unchanged by this work.

## The proof, both ways (the plan's "revert e395a2760 -> fails on stage_serve.cpp; restore -> passes")

Reverted in the working tree (`git revert --no-commit e395a2760`; no commit made, tree restored after):

1. The check, run as the manager runs it (`python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`),
   exits 1 at the scan gate, naming the plan's file:

   ```
   FAIL engines/qfn: strata_exec - src/exec/stage_serve.cpp reaches <cuda_runtime.h>, the target does not
   link ${_strata_gpu_runtime_target} (or a target whose interface carries it)
   1 engine library of the HIP build reach <cuda_runtime.h> without the GPU runtime target's interface -
   the beta.11 strata_exec class
   ```

   (log: `scratch/proof-reverted.log`)

2. The compile-level failure, run apart from the scan gate through the check's own configure machinery on
   the reverted tree (`scratch/hip-syntax-rev`): the reverted configure's `stage_serve.cpp` entry loses
   `-isystem <rocm>/include` and the force-includes (verified `False`/`False` against the database), and
   `-fsyntax-only` on exactly that entry fails with beta.11's error verbatim:

   ```
   /data/llm/saguaro-q1-hip-full-build-check/include/maya/hip_compat/cuda_runtime.h:19:10: fatal error:
   hip/hip_runtime.h: No such file or directory
   ```

Restored (`git checkout HEAD -- engines/qfn/CMakeLists.txt`; `git status` clean afterwards), the full run on
the committed tree is green, rc 0, 609 of 609 (log: `scratch/proof-final.log`):

```
engines/qfn 261 of 261, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of 6, src/ 186 of 186,
tests/ 75 of 75, tools/ 2 of 2 HIP compiles clean for gfx1201
```

(`scratch 6 of 6` are the trellis TQ overlay's generated sources - `quantize.cu` + the five
`mmq-instance-*.cu` template instances the configure writes into the build tree; they compile as part of
the ggml overlay build.)

## Tests

`python3 -m unittest tools.test_hip_syntax_check -v` - 21 tests, no compiler needed, all OK at this tree
(one module at a time, per house discipline). What they pin:

- the scan on a fixture engine tree: the missing link flagged; the runtime target / `hip::host` / a PUBLIC
  chain each passing; a CUDA-only target (`SAGUARO_ENABLE_CUDA` guard) out of scope; a source that reaches
  no `cuda_runtime.h` passing without a link; transitive header reach (source -> header -> `cuda_runtime.h`);
  executables not scanned; the real tree clean (0.4 s).
- the guard-chain reader: single/multi-branch chains, multiline conditions, and the condition evaluator's
  decisions (decided forms decided, everything else undecided-and-in-scope).
- the entry-command swap: `-o OBJECT -c SOURCE` -> `-fsyntax-only` for both the `command` and `arguments`
  database forms, the entry's flags kept verbatim (force-includes and all), nothing added.
- the configure's adaptation entries (the three `-D` accommodations, the setup's own HIP line, the ggml pins).
- `prepare()`: loud failure without clang/HIP headers; synthesis only when `--rocm` lacks the package
  configs; a full ROCm synthesizes nothing; stand-ins last on PATH.

`python3 -m py_compile tools/hip_syntax_check.py tools/test_hip_syntax_check.py` clean.

## The finding the new check made: `tests/ds4_index_score_tc.cu` never compiled

The sweep's first run failed on `tests/ds4_index_score_tc.cu` (DS4 index-score test case, imported with
upstream #801's host logic in `e964f1ab9`): its `struct Case` carries `n`, `T`, `cand` while line 50 gates
the edge-scale branch on `cs.edge` - a member the struct never had, so every compiler refuses the file. It
rode in unnoticed because the target is `EXCLUDE_FROM_ALL` (built by name only - the CMakeLists comment's
"the manager's T4 / P40 check"), no check ever globbed `tests/`, and nothing else compiles it.

Fixed in `c29eadb7a` by adding `bool edge;` last: the case list names three values per case, so aggregate
init sets `n`, `T`, `cand` as written and value-initialises `edge` false - the eight cases run exactly as
their initialisers express, the edge branch dormant as they demand. Which cases were meant to be edge cases
is upstream's answer, not derivable here; the manager's call if the coverage is wanted (the fix is
compile-only; the binary was never run - no GPU). With the member in place the file's recorded entry
(`clang++ -x hip -std=c++20`, the recorded flags, `-fsyntax-only`) passes.

## What is left to the manager

- Push/merge the branch (unpushed by rule). The base gap is the one VERSION/CHANGELOG commit named above.
- The GPU/card work stays the manager's: this check is `-fsyntax-only` - it links nothing and runs nothing,
  no engine, no `nvidia-smi`. The card-host build and the runtime tests (the DS4 index-score binary, the
  engine's own tests) are outside a syntax check's reach by design.
- If the CUDA side ever wants the same missing-link class caught, the scan's logic is reusable (it reads
  `engines/qfn/CMakeLists.txt` and the include closure generically); today the check is HIP-only, as the
  plan scopes it, and CUDA-only targets are excluded by CMake's own guards rather than a skip list.

## Reproduction and discipline notes

- The manager's command, verbatim:
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
  (configure ~50 s, sweep ~9-10 min at `-j 16`; rc 0 green at this tree).
- Tests: `TMPDIR=$PWD/scratch/tmp python3 -m unittest tools.test_hip_syntax_check -v` (the tool sets
  `TMPDIR` under its build dir for every subprocess it spawns; no `/tmp` use).
- All of the check's work stays under `scratch/hip-syntax` (configure, stand-ins, logs, temp files) -
  gitignored. The proof logs are `scratch/proof-reverted.log` and `scratch/proof-final.log`; the reverted-tree
  configure is `scratch/hip-syntax-rev`.
- Relative paths only inside the worktree except the two plan-named toolchain paths; no `git add -A`, no
  stash, no sub-agents, no GPU work, no push; commits after each step with named-path adds.