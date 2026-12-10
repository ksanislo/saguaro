VERDICT: MERGE

# REVIEW-RESULT - int-136-buildfix (the two 1.3.6 build breaks: the HIP ld4u / ld2u redefinition, Paul's GCC's std::logf)

Reviewed read-only per REVIEW-BRIEF.md; this file is the only artifact written. Scope note first: the brief's
range `39e2655b4f..HEAD` spans 698 commits / 403 files - the whole q1-int-136b integration, already reviewed at
`c1e1319a40` (MERGE-WITH-NITS, recorded in that commit). The work of this task is `c1e1319a40..HEAD` - three
files: `engines/qfn/src/spec/draft_policy.cpp` (one hunk), `src/ik2/ik2_rdna_iq.inc` (one hunk), and the report.
The worktree branch had been placed at `39e2655b4f` (dev's 1.3.6-dev stamp); the coder fast-forwarded it to
`c1e1319a40` - verified: `39e2655b4f` is an ancestor of `c1e1319a40`, and `c1e1319a40` is the tip of
`saguaro/q1-int-136b`, the plan's named base. No history rewritten; the merge back sees the base's tip as the
branch's own base. Everything below was re-run or re-derived by the reviewer on this host (mangonel: g++ 14.2,
nvcc 13.1, no ROCm, no GPU used); the plan names no test modules, so none were run.

## The two fixes, verified

**Step 1 - `src/ik2/ik2_rdna_iq.inc` (commit 3393a37df1, the .inc only).** The .inc's two copies of `ld4u` /
`ld2u` are gone; `ik2_kernels.cu:3200 / :3211`'s definitions stand, and the include site
(`src/ik2/ik2_kernels.cu:7947`, under `#ifdef MAYA_USE_HIP` at `:7945`) is the .inc's only one in the tree.
- The break's mechanism reproduces: a C++ test mimicking the pre-fix structure (two `namespace {` blocks under
  `ik2::k`, the name defined in both - `scratch/review/t5_prefix.cpp`) gives g++ exactly the reported
  `redefinition of 'ld4u' / 'ld2u'` (both diagnosed as `ik2::k::{anonymous}::...`): the compiler treats every
  anonymous-namespace block nested under `ik2::k` in one TU as the same namespace. The post-fix structure
  (`scratch/review/t4_postfix.cpp`) compiles clean and the .inc's `rq_load` calls resolve to
  `ik2_kernels.cu`'s definitions.
- Semantics under HIP are unchanged to the byte: `ik2_kernels.cu`'s two are `__builtin_memcpy` loads under
  `MAYA_USE_HIP` (`:3201-3205`, `:3212-3216`) - the same code the .inc carried; the `__ldg` / byte-walk paths
  are CUDA-only, and the CUDA build never includes the .inc. Pre-fix the TU did not compile at all, so no
  working behaviour could regress.
- The preprocessor check re-run by the reviewer under the build's own macros (`-DMAYA_USE_HIP=1
  -DMAYA_HAS_WMMA=1 -DMAYA_HIP_ARCHS="gfx1201" -D__HIPCC__ -D__GFX12__`, the forced
  `include/maya/hip_compat/cuda_runtime.h`, the ROCm stubs): rc 0, 59,613 lines, byte-identical to the
  coder's `scratch/ik2_kernels_hip.i`; `ld4u` / `ld2u` exactly once each.
- Every other helper the plan asks to check - re-scanned independently over all six files of the HIP TU
  (functions, constexprs, structs/templates, variables): the only cross-file name collisions are `ld4u` /
  `ld2u` (fixed), overloads with distinct signatures (`ld_f` x3, `store_v_warp` / `store_k_warp` x2 each,
  `rg_x` x2, `rq_xload` x2 - each verified single-definition or distinct-parameter in the preprocessed
  output), `#ifdef`-exclusive names (one definition each in the preprocessed world: `mma16816`, `ldsm_x4*`,
  `cp_async*`, `wg_fence_operand`, `h2_sub`, `h2_mul`, `e4m3x8_h8`, `sf_decode_value`,
  `q2f4_decode_value`, `attn_flash_available`), and template declaration + specializations (`IqFast`, `Rq`).
  No second collision. The report's own scan reached the same set.
- CUDA side (the feature OFF for this change): `ik2_kernels.cu` is untouched by the branch and the .inc is
  HIP-only, so the CUDA path is byte-identical; re-verified by compiling the TU: `nvcc -std=c++20 -O2
  -arch sm_75 -c src/ik2/ik2_kernels.cu` (the build's includes) - rc 0, the four pre-existing unused-code
  warnings only (`kFaRawQ4` :10314, `iq2xs_grid_at` :2933, `q2_dot4` :2961, `fp4_dot4` :2966), nothing new.
- sm_61: nvcc 13.1 refuses it (`Unsupported gpu architecture 'sm_61'` - no 12.x toolkit on this host), as the
  report says; the tree's own gates pass: `tools/check_pre75.py` rc 0 (184 Pascal-tier sources),
  `tools/check_hip_compat.py` rc 0.
- The real HIP syntax check (`tools/hip_syntax_check.py` / hipcc) is not runnable here - confirmed: no hipcc
  or clang on PATH, `SAGUARO_HIP_SYNTAX_ROCM` / `ROCM_PATH` unset, no ROCm copy in the tree; the plan says
  "if present". The report is upfront that the gfx1201 build itself is the real gate and leaves it to the
  manager (listed below).
- Lineage claims check out: `1f1d19d008` is the bl47-into-int-136 merge named; `7948a44fac` restored the
  generic IQ1_S / IQ2_XXS decoding; `7aff491fb8` added `ik2_kernels.cu`'s `ld4u` / `ld2u`; `526c46c1b2`
  created the .inc with its own copies; `ik2_rdna.inc:69-86` and `ik2_rdna_pf.inc:39` indeed call the helpers
  without defining them (they resolved against `ik2_kernels.cu` even pre-fix - the reported errors name only
  the .inc's definitions, so that resolution was already proven by the build reaching .inc:73).

**Step 2 - `engines/qfn/src/spec/draft_policy.cpp` (commit 28a12e606e, that file only).** `rule_chance`'s
`std::logf` x2 / `std::expf` (:58-59 at the base - verified at `c1e1319a40`) are now `std::log` / `std::exp`,
the plan's first-named fix; `<cmath>` is included (:5).
- The plan's check re-run: `g++ -std=c++20 -fsyntax-only -I engines/qfn/include
  engines/qfn/src/spec/draft_policy.cpp` - rc 0.
- Value identity re-verified independently: 500,000 samples over the log-odds' domain and the sigmoid's
  argument range at -O2, bit-compared - zero differences (`scratch/review/logexp_check.cpp`); the coder's
  corrected `scratch/logid5.cpp` re-run: 99,999 samples, 0 / 0. A float argument takes the C++ standard's own
  float overload - present on every conforming toolchain, where the C names are not on all of them.
- The tree grepped as the plan asks (fixed-string, every file, `ref/` and `third_party/` included): the five
  names (`std::logf` / `std::expf` / `std::sqrtf` / `std::powf` / `std::fabsf`) occur nowhere in code - the
  only 8 hits in the tree are PLAN / REPORT prose. The wider sweep's counts match the report exactly
  (`std::fmaf` x16, `std::log1pf` x2, `std::lrintf` x2, `std::nanf` x6, `std::roundf` x1); leaving them is
  the plan's scope (its five names only) and the report documents them with the right caution (a `std::fmaf`
  replacement would need the bit-compare re-run, not a blind swap).
- Open question carried honestly (report section 5): why `std::logf` alone is missing from `std` on Paul's
  Debian GCC is unexplained from here - the fix does not depend on the answer, and his build log's next error,
  if any, is on the report's list.

## Brief's checklist

- Correctness bugs: none found. Both diffs are one hunk each, minimal, and the semantics are preserved as
  above.
- Feature OFF unchanged: the CUDA path is byte-identical (untouched TU, .inc never included; sm_75 compile
  green with only the recorded warnings); `rule_chance` is value-identical on every toolchain that compiled
  before (and on Paul's box it never compiled - the fix is what makes it compile).
- Locks / threads / stdout interleaving: not applicable - the diff contains no threading or I/O code.
- Generated file: `serve/qfn_engine.py` unchanged (the branch's diff is exactly the three files named); both
  code files are hand-written sources, no generated content.
- Tests that exercise the change: the plan names no test modules and none were run - correct under the
  no-GPU rule. `draft_policy_test` exists (`engines/qfn/CMakeLists.txt:1830` - verified) and is CPU-safe, but
  the changed expressions are already covered bit-for-bit by the value check above; the HIP tests are on-card
  only and are listed for the manager below.
- No paths outside the repo, no secrets: the diff adds no paths and no credentials; the report's host paths
  are the standard toolkit locations.
- Commit hygiene: one commit per fix, each naming its one file (verified by `git show --stat`); the report
  commit adds only `REPORT-int-136-buildfix.md`; no Co-Authored-By / Claude-Session / Assisted-by trailers;
  the author is the repo's identity.

## Findings (by severity)

No HIGH, MEDIUM or LOW findings against the code. INFO only:

- INFO (report wording, `REPORT-int-136-buildfix.md:15`): "both in `ik2::k`'s one anonymous namespace" - in
  the source there are several `namespace {` blocks (`ik2_kernels.cu:50` and `:8312`,
  `ik2_rdna_iq.inc:53` and `:569`, `ik2_rdna.inc:16` / `:557` / `:656`, ...); the compiler treats every block
  nested under `ik2::k` in the TU as the one anonymous namespace (verified: g++ diagnoses the pre-fix pair as
  a redefinition, `ik2::k::{anonymous}::ld4u`). The claim is right as the compiler sees it - which is what
  decides the build - but a reader looking for "the" anonymous namespace in the source will find several.
- INFO (report wording, `REPORT-int-136-buildfix.md:41-42`): "the `RQ_*` macros ... named nowhere else but the
  test's own `#ifdef RQ_PROBE`" - `CMakeLists.txt` also names `RQ_PROBE` (the `IK2_RDNA_IQ_PROBE` option and
  its `target_compile_definitions`, `CMakeLists.txt:1625`, `:1629-1630`); that is the intended build wiring,
  not a collision, and the substance (no redefinition risk; the probe kernels are `#if RQ_PROBE`'d out by
  default, verified at `ik2_rdna_iq.inc:566` and `CMakeLists.txt`'s OFF-by-default option) holds.
- INFO (merge hygiene, carried from the base's one MEDIUM): this branch tracks `REPORT-int-136-buildfix.md`
  and rewrites `REVIEW-RESULT.md` (this file); both names sit in the repo-local `.git/info/exclude` (verified
  via `git check-ignore --no-index`: lines 989 and 42 - the entries name single files, not patterns, so the
  commits needed force-adds, as the report records). Per the house rule and the base review's own message,
  drop these from the index at the merge; `tools/test_repo_tidy` flags tracked report files - expected and
  documented, not of this branch's making.

## Left to the manager (the no-GPU / no-ROCm rule)

GPU tests - none run here, listed per the task's rule:
1. The gfx1201 `build-hipt` itself - the real gate for step 1 (a ROCm host; or
   `tools/hip_syntax_check.py --rocm <ROCm> src/ik2/ik2_kernels.cu`, or the `qfn-hip-compile` CI job). The
   preprocessor check proves the redefinition gone and the name resolution sound, not the build green; any
   error past `ik2_rdna_iq.inc:73 / :78` is new ground.
2. The on-card HIP tests of the TU: `ik2_rdna_iq_test`, `ik2_rdna_pf_test`, `ik2_rdna_at_test` (the
   `if(_ik2_hip)` targets, `CMakeLists.txt:1626` and neighbours - the bit-compare tests the .inc's kernels
   were written for). The fix changes no HIP semantics (the kept definitions are the memcpy loads), but the
   cards have never seen the merged .inc compile.
3. `ik2_kernels_test` on a CUDA card - part of the integration's owed card runs regardless (the restored
   generic IQ1_S / IQ2_XXS decoding is in that TU's CUDA path, compiled clean here at sm_75); the 1.3.6
   integration report's section 8 list stands.
4. Paul's box (CUDA 12): the qfn engine rebuild with his GCC (`strata_spec`), `draft_policy_test` (CPU - safe
   anywhere, though no test module was in the plan), and the only possible sm_61 compile of
   `ik2_kernels.cu` (`SAGUARO_IK2_PASCAL=1`; this fix touches no Pascal code, but the integration's sm_61
   side has never been compiled anywhere).

Non-GPU follow-ups: if Paul's build log carries more than the one error the plan quotes, the report's section
2 wider sweep (`std::fmaf` and kin) is the list to work from, name for name - `std::fmaf`'s parity reliance
means its replacement would need the bit-compare re-run.

## Verdict

MERGE. Both fixes do exactly what the plan asks, with the semantics preserved to the byte where it matters and
to the bit where it can be checked; every claim in the report the reviewer could re-verify on this host
re-verified - line numbers at the base, commit contents, check results, counts, lineage, the exclude entries;
the three INFO items are report wording and merge hygiene, none blocking. The residual risk is exactly the
risk the report states: the gfx1201 build itself has never been run anywhere, and it is the first thing the
manager's ROCm host should do.