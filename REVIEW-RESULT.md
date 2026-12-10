# REVIEW-RESULT - port-qwen4-dflash2-hip (phase 2: the HIP port + the Metal plan)

Verdict: **FIX-FIRST**

Reviewed `git diff 39e2655b4f3203054c50a5efaefec470f6b6af8c..HEAD` (tip `12bb32d666`) against
`PLAN-port-qwen4-dflash2-hip.md` and `REPORT-port-qwen4-dflash2-hip.md`. The range carries phase 1
(`50dd397127`, merged in as a fast-forward, passed review) plus the phase-2 work: one code change
(`engines/qfn/include/strata/kernels/df2_head_q4.hpp`, `8d5d2dda6a`), the Metal plan doc
(`DESIGN-qwen4-dflash2-metal.md`), the CHANGELOG line (`76e8f2707d`) and the report. Everything
re-checked below was re-run or re-derived on this host (mangonel, no ROCm, no GPU); the two CPU test
modules and the three source gates were re-run from scratch and pass.

## HIGH - the step-1 fix does not close the HIP contraction gap it claims to (the phase's only code change)

`engines/qfn/include/strata/kernels/df2_head_q4.hpp:46-52,55-61` widens the guard to
`#if defined(__CUDA_ARCH__) || defined(__HIPCC__)` so a HIP build takes `__fmul_rn` / `__fadd_rn`.
On the wave32 HIP backend this phase targets (`SAGUARO_ENABLE_HIP`, gfx1201 / gfx1100) those names
are **not** defined by the force-included shim (`include/maya/hip_compat/cuda_runtime.h` and
`intrinsics.hpp` carry no such mapping - the engine-local `strata_hip.h` that does map them belongs
to the mutually-exclusive gfx906 backend, `engines/qfn/CMakeLists.txt:87-88`), so they can only
resolve from ROCm's own headers - and the tree's own card-verified testimony is that HIP's
`__fmul_rn` is a plain product clang may fuse:

- `engines/qfn/src/kernels/cuda/iq_kernels.cu:2938-2940`: "CUDA: __fmul_rn; **HIP's __fmul_rn is a
  plain product**, so there the product is written here under contract(off)" - and the code under it
  (`:2945-2947`, `:2952-2956`) is the pattern: `#if defined(__HIPCC__)` + `#pragma clang fp
  contract(off)` + plain multiply, the CUDA branch keeping `__fmul_rn`.
- `engines/qfn/include/strata/platform/hip_compat/strata_hip.h:280-297`: "HIP spells them as plain
  operators, which clang's default -ffp-contract=fast-honor-pragmas may fuse. The pragma keeps each
  one a separate rounding" - the gfx906 shim wraps `__fmul_rn`/`__fadd_rn` in contract-off functions
  for exactly this reason.
- `docs/AMD_RDNA4.md:88`: on gfx1201 itself a 1-ULP discrepancy was resolved only by explicit
  `#pragma clang fp contract(off)` helpers (the `fmul_no_fma` pattern, `src/ds4/ds4_iq.cu:437` ff.).
- `engines/qfn/CMakeLists.txt:791-795`: the HIP build needs per-file `-ffp-contract=off` on
  `elementwise.cu` / `quantize_act.cu` because "contraction to an FMA changes tie results" - and
  `dflash2.cu` is not on that list, and the report deliberately refuses to add it (REPORT §1).
  `tools/qfn/build_hip.sh:15-17` and `engines/qfn/cmake/hip_backend.cmake` add no global flag.

Clang's FMA contraction is decided by the `-ffp-contract` flag / `#pragma clang fp contract(off)`
region over the emitted mul+add pair - not by the source spelling of the pair; there is no
source-level non-contracting fmul in clang/ROCm. So after inlining, `head_q4_kernel`'s
`df2_add_rn(df2_mul_rn(x[j], id), 8.5f)` (`engines/qfn/src/kernels/cuda/dflash2.cu:943-955`, header
`:81-82`) is the same contractible `(x*id) + 8.5f` expression the report identifies as the bug, in
the HIP device pass: the fix is a no-op against the very contraction it exists to stop. The
report/CHANGELOG claim that the gap is "closed" on HIP is therefore not supported - it rests on
`__fmul_rn` preventing contraction under HIP, which contradicts the four in-tree citations above.
(The fix is also self-inconsistent: the report's own premise is that clang contracts the plain pair
on HIP; the tree's testimony is that under HIP `__fmul_rn` *is* the plain pair.)

Same lines, second problem: the widened guard also makes the HIP **host** pass call `__fmul_rn`
(the functions are `STRATA_HD`; re-verified with `g++ -E -D__HIPCC__`: the body compiles as
`__host__ __device__ inline float df2_mul_rn(...) { return __fmul_rn(a, b); }`). The claim that
"ROCm carries the CUDA-compat names in both passes of a HIP TU" (REPORT §1; header comment
`df2_head_q4.hpp:42-43`) has no in-tree support: every unguarded `__fmul_rn` use the report cites as
precedent (`native_ple_postops.cu:55`, `verify_kernels.cu:629`, `s2_expert_grouped.cu:416`,
`native_gdn_preprocess.cu:81`, `prefill/kernels.cu:396`) sits inside `__device__`/`__global__`
functions, and the tree's HIP gate does not look at the name at all
(`tools/check_hip_compat.py:21` - its `NAME` regex matches only `cuda*`/`cublas*`). If ROCm does not
carry the name in the host pass, the HIP build of `dflash2.cu` fails to compile there - an undeclared
identifier in a non-template function body is a hard error whether or not the function is called.
Either way (no-op or host-pass build break) the fix is unsound as written; the manager's first
hipcc build (REPORT §6.1) is the first test of which.

Suggested fix (small, the tree's own established pattern): leave the `__CUDA_ARCH__` branch as is;
under `__HIPCC__` take the `iq_kernels.cu:2945-2947` form - `#pragma clang fp contract(off)` + plain
`a * b` / `a + b` (a pragma inside an `STRATA_HD` function governs both HIP passes; clang honours it
in the host pass too) - or a contract-off wrapper as `strata_hip.h:283-294` does. This form is
correct under every reading of clang's HIP `-ffp-contract` default, while the current form is correct
under none consistent with the tree's documented HIP behaviour. Also correct with it: the comment at
`df2_head_q4.hpp:41-45`, the precedent claim in REPORT §1, and the claim the Metal doc inherits from
it (`DESIGN-qwen4-dflash2-metal.md:162-166`: "Metal's clang contracts an inlined multiply-add pair
like HIP's clang did - phase 2's step-1 fix ... is the precedent"; MSL has no `__fmul_rn` at all, so
the MSL port needs the pragma/barrier mechanism either way).

Contained, which is why this is a one-finding FIX-FIRST and not worse: `SAGUARO_DF2_HEAD_Q4` and
`SAGUARO_DF2_QWEN4` are both default OFF, so nothing changes in any shipped path today; the CUDA
device branch and the host / Metal / SYCL shapes are byte-identical (verified); the report is
candid that the real device compile is the manager's.

## Checklist (the brief's items) - everything else passes

- **Behaviour with the feature OFF unchanged.** The `__CUDA_ARCH__` branch is untouched, so the CUDA
  device shape is byte-identical; the host shape still emits `a * b` (re-verified with `g++ -E`);
  Metal/SYCL builds define neither macro and keep the plain multiply; `SAGUARO_DF2_QWEN4` /
  `SAGUARO_DF2_HEAD_Q4` stay default OFF and MTP the default drafter. The phase-1 Qwen4 refusal with
  the switch off keeps its control flow (`engines/qfn/src/program/generate.cpp:3651-3668`: still
  refuses and clears `o.draft`; only the stderr text names the new switch, and the
  `SAGUARO_HAVE_DFLASH2`-undefined `#else` branch keeps the original message verbatim). The
  `df2_vram_note` refactor (`generate.cpp:247-261`) keeps the Flash-Next figures; its `%%` -> `%`
  change is right because the helper prints under `"%s"`.
- **Locks / threads / stdout interleaving.** No lock, thread or stdout/stderr writer is added or
  moved by the phase-2 diff (the only code change is two `#if` guards in a header); phase 1's
  stream/fork defaults were reviewed in phase 1.
- **Generated files.** `serve/qfn_engine.py` is untouched - no `serve/` path appears anywhere in the
  range - and no other generated file changed.
- **Tests that really exercise the change.** Partial, and disclosed as such (REPORT §4):
  `df2_head_q4_test` pins the requant's arithmetic but compiles the host shape (no `__HIPCC__`), so
  it does not exercise the new branch - the HIP shape is verified only by `g++ -E` branch selection
  (re-verified: host `a * b`, `-D__CUDA_ARCH__=755` `__fmul_rn`, `-D__HIPCC__` `__fmul_rn` +
  `__host__ __device__`). No test can exercise a HIP device pass on this host; that is the manager's
  build (REPORT §6). `df2_pack_gate_test` and `df2_head_q4_test` re-run from fresh builds:
  `df2_pack_gate_test OK` and `13712 blocks, quantize stage + Q8_0 + Q6_K end to end vs ggml:
  identical`, both rc 0 - matching the report.
- **No paths outside the repo, no secrets.** The only absolute path in the diff is the descriptive
  `/opt/rocm` in REPORT §0; no credentials, keys or tokens; `scratch/` (the coder's artefacts) is
  gitignored and absent from the diff.
- **Report accuracy.** Every checkable claim re-verified: the line refs (`CMakeLists.txt:558-563`,
  `:650`, `:811`, `:791-795`, `:2051-2059`; `dflash2.cpp:290-298`, `:601-606`; the shim's
  `__dp4a` -> `sudot4` for gfx1100/gfx1201, `intrinsics.hpp:17-29`); the device audit (26
  `__shfl_xor_sync` sites, all full `0xffffffffu` masks; no inline asm/PTX in `dflash2.cu`; the only
  PTX in the include path is `dp4a.hpp:27-36`'s `vmad`, guarded `__CUDA_ARCH__ < 610` so HIP never
  sees it; `__launch_bounds__` 128 / `WARPS*32` <= 256 / 1024; the attention kernel's static LDS
  43008 B = 42.0 KiB, inside RDNA's 64 KiB); the gates (`check_hip_compat.py` rc 0,
  `check_pre75.py` rc 0 over 181 sources, `scratch/hipport/check_df2_names.py` rc 0 - "scanned 2476
  HIP-compiled lines of 9 DFlash2 files; 156 names mapped", matching the report exactly); the
  20-entry-point count (`kernels/dflash2.hpp`'s 22 `void df2_` declarations minus the two bench-only
  setters, `:58,:60` - the nit `ce4236706b` is right); the CHANGELOG placement (beside phase 1's
  1.3.6 dflash2 line, the duplicate empty 1.3.6 header untouched); the Metal doc's tree refs
  (`metal/CMakeLists.txt:84`, `:93-112`, `:125`, `:131-134`); and the §5 source-gate-gap finding,
  which is real (`check_hip_compat.py` scans `repo/src|include|tests` keyed on `MAYA_USE_HIP`,
  `hip_syntax_check.py` scans `(REPO/src).rglob("*.cu")`; neither reaches `engines/qfn`, whose HIP
  build keys on `SAGUARO_USE_HIP`, `hip_backend.cmake:106`). The branch note checks out:
  `50dd397127` is an ancestor of the tip, no merge commit.
- **Process.** Committed after each step with named-path adds; no attribution lines; the host
  disclosure (mangonel, not the plan's mortar; no ROCm) is honest; the plan's "compile for gfx1201
  on mortar" could not be done and the deviation plus the reason is disclosed (REPORT §0), with the
  real build left to the manager per house precedent.

## GPU work left to the manager (nothing GPU-side was run here)

The report's §6 list stands, with one addition from the HIGH finding: when the manager runs the
first real `tools/qfn/build_hip.sh` build (gfx1201 / `gfx1100;gfx1201`), check whether
`dflash2.cu`'s HIP host pass resolves `__fmul_rn` at all, and - whichever way the HIGH finding is
resolved before the build - run the `SAGUARO_DF2_HEAD_Q4` device tie check (REPORT §6.4) as the
end-to-end proof the two roundings survive on the card. The rest of §6 (the HIP parity ctest, the
Qwen4 DFlash2 card run + greedy-identity vs the MTP-only arm, the acceptance/tok-s A/B with and
without `SAGUARO_DF2_QWEN4`, the `SAGUARO_DF2_ATTN_MODE` A/B, the Flash-Next OFF-arm bit-identity
regression, the VRAM figures, Strata's +26-30% re-measured not inherited) is unchanged.