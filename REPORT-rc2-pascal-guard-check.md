# REPORT - RC2: a CI check that the Pascal-tier engines guard their sm_70+ device intrinsics

Base `dev` at 429bbf1f3; the ik2 mailbox fix 1a4b5a427 **is** on this base (the check passing on the tree proves the
read agrees with it). No GPU was used and no CUDA build was run: everything here reads sources and runs Python.

## What changed

1. **`tools/check_pre75.py` (new) - 72efa6757** (its `check()` API finished in e88334142, see Commits).
   Reads the CUDA sources of the targets the Pascal builds compile: `saguaro-ik2` (with `ik2_kernels` through its
   link line) from the root `CMakeLists.txt`, and `strata` / `strata_kq` / `strata_kq_tab` (what the `qfn_engine`
   ExternalProject builds) from `engines/qfn/CMakeLists.txt` - plus every `.cu` / `.cuh` those sources pull in
   through `#include "..."`. Today that is 86 files.
   Each file is evaluated as its sm_61 device pass sees it: `#if` / `#ifdef` / `#elif` / `#else` chains kept in
   nesting order and evaluated with `__CUDA_ARCH__ = 610` plus the build's own defines - `SAGUARO_PRE75_BUILD` for
   the engines/qfn world, `SAGUARO_IK2_PASCAL` for the src/ik2 world - the file's own object-like `#define` /
   `#undef` tracked, HIP-only and host-only blocks not compiled. An offender is a *compiled* line that calls
   `__nanosleep`, a wmma tensor-core function (`wmma::`, `mma_sync` / `load_matrix_sync` / `store_matrix_sync` /
   `fill_fragment`), `__reduce_*_sync` (sm_80) or `__match_*_sync` (sm_70), uses cooperative-groups grid sync, or
   holds an `asm` whose statement text (multi-line included) contains `mma.sync` / `wgmma` / `ldmatrix` /
   `cp.async`. Comments and strings are blanked before reading, as `tools/check_hip_compat.py` reads. A guard that
   stops the pre-700 compile - the house form `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700`, a `>= 750` /
   `>= 800` branch, the `#else` of a `SAGUARO_PRE75_BUILD` block, a HIP-only / host-only block - clears it.
   Offenders print `file:line:` and exit 1; `EXCEPTIONS` is the (file, name) -> reason list, **empty today**.
2. **`tools/test_check_pre75.py` (new) - 38aad5c92** - 5 tests, all CPU: the tree itself clean; the 1a4b5a427
   mailbox guard load-bearing (take the `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700` away from
   `src/ik2/ik2_kernels.cu` and the check names its `__nanosleep` line - what 1.2.5 was); a fixture repo (mini
   CMakeLists for both targets) where the guarded / unguarded / nested / HIP-`#else` / host-only / HIP-only /
   `SAGUARO_PRE75_BUILD` / included-`.cuh` / multi-line-asm / string-PTX cases land exactly where the worlds put
   them and a file no target names is not scanned; the `EXCEPTIONS` quieting one named pair and only it.
3. **`.github/workflows/tests.yml`, `docs/RELEASE-CHECKS.md` - ab26e12c0** - a python-job step
   `The Pascal-tier engines guard every sm_70+ device intrinsic (CPU only)` right after the hip_compat check
   (the test module also rides the tools discover step); a RELEASE-CHECKS.md tool-table row: run it (CI, every
   push), and build QFN and ik2 for sm_61 on the P40 box before cutting a release - GitHub's runners cannot build
   CUDA for sm_61.

## Tests run (CPU only, one module at a time, as the plan names)

| Command | Result |
|---|---|
| `python tools/check_pre75.py` | `check_pre75: 86 CUDA source(s) ... every sm_70+ intrinsic sits in a guard the sm_61 pass does not compile` - exit 0 |
| `python tools/test_check_pre75.py` (and `-m unittest tools.test_check_pre75`) | Ran 5 tests - OK |

Nothing was built, no CUDA/HIP binary or engine was run, no nvidia-smi.

## Notes and choices

- The checker carries its own CMake command reader instead of importing `tools/maya_changed.py`'s: that reader
  counts brackets inside quoted strings, so on `engines/qfn/CMakeLists.txt` a `message(WARNING "... (RTX 50) ...")`
  makes it lose every target after line ~279 - it reads `strata` as having no sources at all. check_pre75's
  reader blanks quoted text (state carried across lines, for the `check_cxx_source_compiles` strings) and joins
  commands across lines. **maya_changed.py still has that hole** - out of this plan's scope, worth a card.
- `__has_include(...)` in an `#if` counts as satisfied (the probe line stays compiled): it is a host-side header
  probe and hiding its block would hide intrinsics.
- One evaluation pass at `__CUDA_ARCH__ = 610` per file, per the plan's rule (a guard must exclude the pre-700
  compile). An sm_80 intrinsic (`cp.async`, `__reduce_*_sync`) guarded only `>= 700` therefore passes - correct
  for sm_61, and the sm_70/75 builds are guarded per intrinsic in the sources today (e.g. kernels.cu's cp.async
  kernel behind `>= 800`); nothing here checks *that* axis.
- Unknown macros count as undefined: a macro-hidden block is treated as not compiled. `SAGUARO_IK2_PASCAL`-style
  blocks in ik2 stay visible (defined in its world); a future engine-specific macro needs adding to its world.

## Left to the manager (needs the cards)

- **Build `saguaro-ik2` and `saguaro-qfn` (the `qfn_engine` project's `strata`) for sm_61 on the P40 box** - the
  release line now in RELEASE-CHECKS.md; the build is the end-to-end proof this read stands in for.
- If anything fails there while the check is green, the likely gaps: sources the CMake lists under variables not
  in the tree (`strata_kq`'s llama.cpp `mmq-instance-*.cu` come from `third_party/llama.cpp`, absent from this
  checkout and upstream code), and macros the sm_61 build defines that the worlds do not carry (see Notes).
- Running the sm_61-tied test binaries on the P40: `ik2_kernels_test`, `strata_fmt_gpu_test`, `ik2_off_test`,
  `ik2_pascal_bench` (all from the ik2 CMake block).

## Commits

| Commit | Part |
|---|---|
| 72efa6757 | 1. tools/check_pre75.py |
| 38aad5c92 | 2. tools/test_check_pre75.py |
| ab26e12c0 | 3. tests.yml step, RELEASE-CHECKS.md line |
| e88334142 | 1+2: check() returns the offender name beside its text - the step-2 tests read it |
| (next) | REPORT-rc2-pascal-guard-check.md |
