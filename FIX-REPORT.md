# FIX-REPORT - addressing REVIEW-RESULT.md (S11 1.2.5, QFN CMake names)

FIX-FIRST finding (the two that break builds outright) are fixed; the cheap nits are fixed; the
two observations are left as follow-ups (nothing actionable in this tree). Each fix is its own
commit, on top of the review's baseline `1565d83d3`.

Commits (newest first):

| commit | finding | file(s) |
|--------|---------|---------|
| `f7f654685` | nit 5 | `engines/qfn/metal/setup_mac.py` |
| `8ce02c940` | nit 4 | `engines/qfn/cmake/saguaro_old_names.cmake` |
| `d2ac2bcae` | nit 3 | `mmq_tab_instance.cu.in`, `iq_avx2_rows.inl`, `resource_path.h` |
| `7aee4a31d` | FIX 2  | `engines/qfn/metal/src/mtl_rt.mm` |
| `a595014cb` | FIX 1  | `engines/qfn/src/dsv41/ds4_iq_hip.inc` |

## Finding 1 (FIX) - `ds4_iq_hip.inc` guarded the old `STRATA_USE_HIP` - FIXED

`engines/qfn/src/dsv41/ds4_iq_hip.inc:10` is now `#if defined(SAGUARO_USE_HIP)`, the name the build
system defines (`engines/qfn/cmake/hip_backend.cmake:106`) and that `ds4_iq.cu` already used. So the
`hipk` namespace `ds4_iq.cu:1186` includes and calls (`ds4_iq.cu:1189-1190`) compiles again in an
`SAGUARO_ENABLE_HIP=ON` DSV41 build. Verified: `grep -rn STRATA_USE_HIP engines/qfn` is now empty -
this was the only stale site, as the review said (`ds4_iq_hip_r.inc` has no guard). The runtime
`SAGUARO_DS4_HIPK` env name in the file's header comment was already correct and left alone.

## Finding 2 (FIX) - `mtl_rt.mm` passed the old `*_DEFAULT` names - FIXED

`engines/qfn/metal/src/mtl_rt.mm:59-60` now pass `SAGUARO_GGML_COMMON_DEFAULT` /
`SAGUARO_METAL_KERNELS_DEFAULT`, the names `engines/qfn/metal/CMakeLists.txt:39-40` define on the
`mtl_rt` target, so the Metal compile is no longer an undeclared-identifier error. Verified:
`grep -rn "STRATA_[A-Z0-9_]*_DEFAULT" engines/qfn/metal/src` is empty (`window.cpp` was already in
lockstep; only these two uses, plus nit 3's comment, lagged). The `resource_path.h:4` comment the
review tied to this fix is handled with nit 3 below. Not runnable here (no Apple toolchain), so this
is a source-level fix checked against the CMake define names.

## Finding 3 (NIT) - stale comments naming renamed options - FIXED

- `engines/qfn/src/prefill/mmq_tab_instance.cu.in:1`: `(STRATA_MMQ_TAB)` -> `(SAGUARO_MMQ_TAB)`
  (the option and the `target_compile_definitions(... SAGUARO_MMQ_TAB=1)` are both `SAGUARO_*`).
- `engines/qfn/src/kernels/cpu/iq_avx2_rows.inl:4`: "built with STRATA_AVXVNNI" -> "built with
  SAGUARO_AVXVNNI" (the macro is `SAGUARO_AVXVNNI`; `iq_avx2.cpp` / `q2_avx2.cpp` say so).
- `engines/qfn/metal/src/resource_path.h:4`: `(STRATA_*_DEFAULT)` -> `(SAGUARO_*_DEFAULT)`.

The internal `STRATA_ROWS_VNNI` / `STRATA_ROWS_FN` / `STRATA_AVXVNNI_FN` macros on the same lines are
deliberately kept with their `STRATA_` spelling (they are `#define`d locally in the `.cpp`, never a
build-system name), so they were left untouched. Generated `mmq-tab-*.cu` copies live only in
git-ignored `scratch/` build dirs, regenerated at configure time - the tracked `.cu.in` template is
the only source of the comment.

## Finding 4 (NIT) - the guard refused kept internal macros with a name that does not exist - FIXED

`engines/qfn/cmake/saguaro_old_names.cmake` now keeps a `_saguaro_kept` list next to `STRATA_VERSION`
and leaves those cache entries alone instead of refusing them with "use SAGUARO_X instead". The list
is the deliberately-kept `STRATA_*` macros that are documented as raw `-D` compiler flags and are
never build options: `STRATA_XOR_BPERMUTE`, `STRATA_IQ_PARITY_DISPATCH_ONLY`, plus the three
`moe_fused_iq.cu` tuning flags the review's "e.g." stands for (`STRATA_W_NO_T16`, `STRATA_W_LB`,
`STRATA_W_NO_OCC`). Confirmed for all six: no `option()`/`set(... CACHE)`/`compile_definitions`
reference exists in any engine `CMakeLists.txt`/`.cmake`, so excluding them cannot mask a real rename.
Passing them still means `-D...` on the compiler (via CXXFLAGS / CUDA_CXX_FLAGS), as always.

I did not use `IN_LIST` for this (as first written): the guard is included **before `project()`**, so
policy CMP0057 is not yet NEW and `IN_LIST` is not yet an operator there - a `cmake -P` probe caught
it failing with "Unknown arguments specified". It uses policy-independent `list(FIND) ... EQUAL -1`
instead, like the original `STREQUAL` test. Verified by script-mode probes and a real configure:

- `cmake -S engines/qfn -DSTRATA_ENABLE_CUDA=ON` -> still fails with the guard's one line naming
  `SAGUARO_ENABLE_CUDA`, before any "Detecting CXX compiler ABI" line (0 such lines), and it does not
  mention any kept macro.
- a probe setting only the kept macros + `STRATA_VERSION` -> the guard passes.

## Finding 5 (NIT) - Mac installer folders re-configure fresh - FIXED

Added `fresh_build()` to `engines/qfn/metal/setup_mac.py` (with `import re`), mirroring saguaro.py's
`fresh_qfn_build`/`QFN_OLD_CACHE`: if `build-metal`'s (`build_engine`) or `build-vision`'s
(`build_vision`) `CMakeCache.txt` still holds a `^STRATA_[A-Z0-9_]+:` entry, the folder is dropped so
setup configures it with the new names rather than dying on the guard's fatal refusal. Called before
each `cmake` configure. Safe because no legit `STRATA_*` cache entry is created by the engine/metal/
vision CMake (so a fresh `SAGUARO_*` cache is never dropped) - the same regex saguaro.py already
trusts on the PC side, where it is applied to the qfn and vision build dirs. `py_compile` passes;
the Mac paths are not exercisable here (no Apple toolchain), and no named test imports `setup_mac`.

The review framed this as "outside the plan's letter / worth a follow-up." I took it on because it is
a few lines, low-risk, mirrors an accepted pattern, and removes the fatal re-configure the review
flagged for an existing Mac install; `serve/qfn_engine.py` was not touched (no `extract_qfn_engine.py`
re-run is owed - none of these files feed it).

## Finding 6 (OBSERVATION) - `SAGUARO_CUDA_TESTS` / `SAGUARO_GFX1012_PORTABLE_DOT` consumers - NOT ACTIONED

`tests/CMakeLists.txt` is not in this (published) tree, and `SAGUARO_GFX1012_PORTABLE_DOT` already had
no in-tree consumer before this branch (so not a regression here). There is nothing to change in this
worktree; the review's own advice is "one grep on the internal side," which cannot be done from here.

## Tests run (the plan's modules, one at a time)

- `python -m unittest tools.test_setup_qfn` -> 157 tests OK (1 skipped), matching the review baseline.
- `python -m unittest tools.test_bench` -> 50 tests OK (the `/proc/cpuinfo` ResourceWarning is a
  pre-existing setup.py warning, not a failure).

Neither covers the guard/fresh-build paths (unchanged from the review); those were checked with the
CMake probes described above and `py_compile`. All commands stayed inside the worktree; probe files
and logs are under `scratch/`.
