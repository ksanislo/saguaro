# REPORT-int-136-buildfix - the 1.3.6 integration's two build breaks are fixed: the HIP ld4u / ld2u redefinition (step 1) and Paul's GCC's std::logf (step 2)

Base: `saguaro/q1-int-136b`'s tip (`c1e1319a40`), per the plan. The worktree's branch had been placed at
`39e2655b4f` (dev's 1.3.6-dev stamp), an ancestor of that tip; it was fast-forwarded to `c1e1319a40` before the
first fix - no history rewritten, so the merge back sees q1-int-136b's tip as the branch's own base. Two fix
commits on top (`3393a37df1` step 1, `28a12e606e` step 2), each naming its one file; this report commit last.
No GPU was run and nothing outside the worktree was touched (the CUDA toolkit's own nvcc and g++ were used as
compilers only; temp files and logs are under `scratch/`, gitignored).

## 1. Step 1 - the HIP build's "redefinition of 'ld4u' / 'ld2u'" (commit 3393a37df1)

**The break.** The mortar gfx1201 build (build-hipt) stops at `src/ik2/ik2_rdna_iq.inc:73 / :78`: both helpers
are defined twice in one translation unit. `ik2_kernels.cu:7947` includes the `.inc` under
`#ifdef MAYA_USE_HIP` (`:7945`), inside `ik2::k` - the same namespace as `ik2_kernels.cu`'s own definitions at
`:3200` (`ld4u`) and `:3211` (`ld2u`), both in `ik2::k`'s one anonymous namespace, so the second definition is
a redefinition, not an overload.

**How the merge made it.** bl46's `ik2_rdna_iq.inc` (`526c46c1b2`, ported for bl47 as `810660de0b`'s stand-in
lineage) carried its own `ld4u` / `ld2u` - written when `ik2_kernels.cu` had neither, its comment saying so (the
row dots read their blocks through `__ldg` on aligned words only). bl47's tree gave `ik2_kernels.cu` its own
`ld4u` / `ld2u` (`7aff491fb8`, for `ik2_rdna.inc`'s IQ rows; the restored generic IQ1_S / IQ2_XXS decoding of
the review's H1, `7948a44fa`, calls them - `iq1_sub` / `sub32_dot`), and bl47's own hand-port of the `.inc` had
no copies of the two and took them from `ik2_kernels.cu`. Merge `1f1d19d008` kept bl46's `.inc` (the reviewed
superset - NVFP4 and the probe included) against bl47's `ik2_kernels.cu`: both definitions landed in one
namespace. Neither branch alone broke - bl46's had no `ik2_kernels.cu` definitions, bl47's `.inc` had no copies -
and neither branch built HIP (no ROCm on their hosts), so the collision surfaced only in the integration.

**The fix.** One definition each - `ik2_kernels.cu`'s - and the `.inc`'s copies go. Under `MAYA_USE_HIP`
`ik2_kernels.cu`'s two are byte-identical to the `.inc`'s (the `__builtin_memcpy` load; the `__ldg` / byte-walk
path is the CUDA side, and the CUDA build never includes the `.inc`), so bl46's rows keep their semantics to the
byte. `ik2_rdna.inc` and `ik2_rdna_pf.inc` already took the helpers from `ik2_kernels.cu` without defining them
(their uses at `ik2_rdna.inc:69-86`, `ik2_rdna_pf.inc:39` are what proved the visibility: the reported errors
name only the `.inc`'s definitions, so the include at `:7946` resolved them fine). The `.inc`'s comment stays,
now saying where the helpers live and why a second definition is a redefinition.

**Every other helper checked, as the plan asks.** All top-level names `ik2_rdna_iq.inc` defines (the `rq_*` /
`Rq*` / `kRq*` set, `RqRaw`, the four kernels `rq_gu_kernel` / `rq_down_kernel` / `rq_probe_old_kernel` /
`rq_probe_new_kernel`) against `ik2_kernels.cu` and the other four `.inc` files of the same HIP TU: none defined
twice. `rq_type` / `rq_wsum` are used by `ik2_rdna_rg.inc` (included at the `.inc`'s end) where the `.inc`
defines them; `rq_gu` / `rq_down` are only called from `ik2_kernels.cu`'s dispatch hooks (`:8873`-`:10049`);
`RQ_PROBE`'s two probe kernels are `#if`'d out by default and exist nowhere else; the `RQ_*` macros are
`#ifndef`-guarded and named nowhere else but the test's own `#ifdef RQ_PROBE`. A file-level scan over all six
files' definitions flags only `B`, `BM`, `F8`, `NT`, `WARPS`, `float4`, `uint32_t`, `__launch_bounds__` and the
`for` / `if` / `switch` keywords - template parameters, function-local `constexpr`s, members of different struct
templates (`IqFast<TY>::B` vs `Rq<TY>::B`), checked by hand: no collisions.

## 2. Step 2 - "'logf' is not a member of 'std'" on Paul's GCC (commit 28a12e606e)

**The break.** `engines/qfn/src/spec/draft_policy.cpp:58` called `std::logf` (twice) and `:59` `std::expf` -
the C names placed in `std` by `<cmath>` (included at `:5`). Paul's Debian GCC (the CUDA 12 box) does not have
them as members of `std`, and the qfn engine's `strata_spec` build stops there.

**The fix, as the plan names it.** `std::log` / `std::exp`: a `float` argument takes the float overload - the
C++ standard's own overloads in `<cmath>`, present in every toolchain, where the C names are not on all of
them. The values are unchanged: checked bit for bit over the log-odds' domain (0, 1) and the sigmoid's argument
range, 99,999 samples each at `-O2` - zero differences against `std::logf` / `std::expf`
(`scratch/logid5.cpp`; an earlier scratch run's "24 exp mismatches" was my own printf UB - a `double` passed to
`%llu` - not the library; the corrected run is 0 / 0).

**The tree grepped, as the plan asks.** All five names (`std::logf` / `std::expf` / `std::sqrtf` / `std::powf` /
`std::fabsf`), every file, `ref/` and `third_party/` included, no include filter: `draft_policy.cpp:58-59` were
the only sites; none remain (the grep's next hits are the fix's own comment and the plan's text). One caution
for anyone re-running the sweep: a regex like `std::(log|exp)\b?f?\(` silently misses the f-suffixed forms in
GNU grep - the fixed-string grep above is the reliable form, and it is what was run.

**The wider sweep, for the record (not the plan's five, left as they are).** Any `std::<name>f(` call in the
compiled tree: `std::fmaf` x16 (`engines/qfn/include/strata/kernels/splitk.hpp` x10 and the parity / bench /
`.cu` test files - its correctly-rounded form is relied on there: "fmaf is correctly rounded like the kernels'
`__fmaf_rn`"), `std::log1pf` x2, `std::lrintf` x2, `std::nanf` x6, `std::roundf` x1, beside the universal C
names (`std::printf` / `std::snprintf` / `std::fprintf` / `std::atof` / `std::strtof` / ... thousands of sites,
`std::snprintf` in `draft_policy.cpp` itself at `:188`). None is in the plan's list, none is in the plan's error,
and they compile on the toolchains that matter: the 1.3.6 integration's sm_75 build is green with `splitk.hpp`
in it, and a stdlib missing every C99 name in `std` would have failed `std::snprintf` beside `std::logf` in the
same TU first. If a build ever misses one of those too, the same treatment applies name for name
(`std::fmaf`'s parity reliance means its replacement would need the bit-compare re-run, not a blind swap).

## 3. Checks run and their results (no GPU, no ROCm on this host)

This host is mangonel: CUDA 13.1 (`/usr/local/cuda`), g++ 14.2, no ROCm, no hipcc, no CUDA 12.x toolkit
(`saguaro.nvcc_candidates()`: the cuda-13* toolkits only). The plan names no test modules, so none were run -
only the plan's own checks and the tree's source-reading gates:

**Step 1.**
- The HIP world preprocessed and counted (the stand-in for the HIP syntax check - see section 4): `g++ -E -x c++`
  of `src/ik2/ik2_kernels.cu` under the build's own macros (`-DMAYA_USE_HIP=1 -DMAYA_HAS_WMMA=1
  -DMAYA_HIP_ARCHS="gfx1201" -D__HIPCC__ -D__GFX12__`, the forced `include/maya/hip_compat/cuda_runtime.h` as
  `cmake/hip_backend.cmake:131-135` forces it, the ROCm headers stubbed under `scratch/hipstub`, includes
  hip_compat / include / src/ik2 / src/strata_fmt / third_party/ggml) - **rc 0, 59,613 lines**
  (`scratch/ik2_kernels_hip.i`), and a definition count over the result: **`ld4u` exactly once, `ld2u` exactly
  once**, every shared helper exactly once (the two flags the counter raises are legitimate: `Rq` is one template
  declaration plus its three specializations, `rq_xload` is two overloads on different parameter types).
- **CUDA sm_75, the touched TU**: `/usr/local/cuda/bin/nvcc -std=c++20 -O2 -arch sm_75 -DMAYA_VERSION='"1.3.6-dev"'
  -DSAGUARO_IK2_PASCAL=1` with the build's includes, `-c src/ik2/ik2_kernels.cu` - **rc 0**, the four
  pre-existing unused-code warnings only (`kFaRawQ4` :10314, `iq2xs_grid_at` :2933, `q2_dot4` :2961, `fp4_dot4`
  :2966 - the set bl47's note and the 1.3.6 integration report record), nothing new
  (`scratch/sm75/compile.log`).
- **sm_61**: CUDA 13 dropped Pascal - nvcc answers `fatal : Unsupported gpu architecture 'sm_61'`, as
  `saguaro.cuda_arch_refusal` says up front, and this host has no 12.x toolkit - so the tree's own Pascal gate
  ran: `tools/check_pre75.py` - **rc 0**, 184 sources of the Pascal-tier engines, every sm_70+ intrinsic in a
  guard the sm_61 pass does not compile, no raw `__dp4a` in the sm_60 pass. (A real sm_61 compile of
  `ik2_kernels.cu` belongs to a CUDA 12.x host - Paul's box - section 4.)
- `tools/check_hip_compat.py` - **passes**: every CUDA name the HIP build compiles has a mapping, no inline PTX,
  no void* arithmetic.
- The real HIP syntax check (`tools/hip_syntax_check.py`, or hipcc -fsyntax-only via the HIP shim): **not run -
  this host has no ROCm** (no hipcc on the PATH, no `SAGUARO_HIP_SYNTAX_ROCM` / `ROCM_PATH`, no ROCm copy in the
  tree). The plan says "if present"; it is not. Section 4.

**Step 2.**
- The plan's check: `g++ -std=c++20 -fsyntax-only -I engines/qfn/include engines/qfn/src/spec/draft_policy.cpp`
  - **rc 0** (re-run after the final comment edit).
- The value-identity check above (0 bit differences over 99,999 samples each).
- The tree greps above.

## 4. What the no-GPU / no-ROCm rule leaves the manager

- **The HIP build itself** - the break this plan exists for - is proven fixed only at the preprocessor level
  here: the gfx1201 `build-hipt` (or `tools/hip_syntax_check.py --rocm <ROCm> src/ik2/ik2_kernels.cu`, or the
  `qfn-hip-compile` CI job - manual, gfx1201, ROCm 7.1, the natural place per the 1.3.6 integration report) on a
  ROCm host is the real gate. The fix removes a redefinition, so the expected outcome is the build getting past
  `ik2_rdna_iq.inc:73 / :78` for the first time; any error after that line is new ground.
- **The on-card HIP tests of the TU** (CMake targets under `if(_ik2_hip)`, `CMakeLists.txt:1626` and neighbours):
  `ik2_rdna_iq_test` (the IQ1_S / IQ2_XXS / NVFP4 rows against the generic kernels' bits - the test bl46's
  `.inc` was written for and whose reference bl47's H1 fix restored), `ik2_rdna_pf_test`, `ik2_rdna_at_test`.
  None has run on this tree; the fix changes no semantics under HIP (the kept definitions are byte-identical),
  but the cards have never seen the merged `.inc` compile at all.
- **Paul's box (CUDA 12, Tesla P40)**: the qfn engine rebuild with his GCC confirms step 2 (the `strata_spec`
  target, and `draft_policy_test` - `engines/qfn/CMakeLists.txt:1830`, a CPU test safe anywhere); an sm_61 compile
  of `ik2_kernels.cu` (the Pascal path, `SAGUARO_IK2_PASCAL=1`) is only possible there or on another 12.x host -
  this fix touches no Pascal code, but the integration's sm_61 side has never been compiled anywhere.
- **The CUDA card runs** the integration owes regardless (the 1.3.6 integration report's section 8 list stands:
  no card run of the merged engine has happened; `ik2_kernels_test` on a card among them - the restored generic
  IQ1_S / IQ2_XXS decoding of bl47's H1 is in that TU's CUDA path, compiled clean here at sm_75).

## 5. Open questions

- **Why `std::logf` / `std::expf` specifically are not members of `std` on Paul's Debian GCC is unexplained from
  here** - his toolchain's configuration was not examined, and the same TU's `std::snprintf` (`:188`) and the
  tree's thousands of `std::printf`-class calls are not flagged, which no "C names missing from std" story
  covers wholesale. The fix does not depend on the answer: the overloads are the C++ standard's own in `<cmath>`.
  If his build log carries more than the one error the plan quotes, the wider sweep in section 2 is the list to
  work from.
- **The branch's starting point**: the worktree placed the branch at `39e2655b4f`, not at the plan's base; the
  fast-forward to `c1e1319a40` is recorded here so the merge back is not a surprise. Everything the plan names
  (`.inc:73 / :78`, `ik2_kernels.cu:3200`, `draft_policy.cpp:58`) exists at exactly those lines at
  `c1e1319a40`, which is what confirms the fast-forward was to the tree the plan was written against.
- **Pre-existing, unchanged by this branch** (the 1.3.6 integration review's one MEDIUM, its words): the report
  commit of `c1e1319a40`'s lineage tracks `REPORT-int-136b.md` and `REVIEW-RESULT.md`, tripping
  `tools/test_repo_tidy` at the base - drop them from the index at the merge, per the gate's own message. This
  report follows the same house rule: committed per the task's instruction, dropped from the index at the merge,
  still readable in the branch's history. One wrinkle for the merge: this filename sits in the repo's local
  `.git/info/exclude` (a setup artifact outside the worktree), so the commit
  had to force-add the one file - `git add REPORT-int-136-buildfix.md` alone refuses it as ignored (the entry
  names this one file, not a REPORT-* pattern; who added it and why is not knowable from inside the worktree).
  The exclude entry was left as it is (outside the worktree, not this run's to edit); if it is meant to keep
  report files out of every future commit, the merge's index-drop and that entry agree, and nothing here depends
  on either.
