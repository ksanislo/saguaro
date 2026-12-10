# FIX-REPORT - port-qwen4-dflash2-hip: the REVIEW-RESULT.md fixes

Fix run against `REVIEW-RESULT.md` (verdict FIX-FIRST; one HIGH finding, its checklist otherwise
passes). Commits: `4e97e304a1` (the code fix), `e29521d1e4` (the claims that rested on the old
form), this report. All checks CPU-only on mangonel (no ROCm, no GPU); the worktree only, relative
paths only, temp files under `scratch/`.

## HIGH - the step-1 fix does not close the HIP contraction gap it claims to

**Finding (review lines 13-78).** Two problems on `engines/qfn/include/strata/kernels/
df2_head_q4.hpp`'s `df2_mul_rn` / `df2_add_rn`:

1. Widening the guard to `__CUDA_ARCH__ || __HIPCC__` so a HIP build takes `__fmul_rn` /
   `__fadd_rn` is a no-op on the wave32 backend: HIP's `__fmul_rn` is itself a plain product clang
   may fuse - the tree's card-verified testimony (`iq_kernels.cu:2938-2956`, `strata_hip.h:280-297`,
   `docs/AMD_RDNA4.md:88`, `CMakeLists.txt:791-795`) - and clang decides contraction by the
   `-ffp-contract` flag / pragma over the emitted pair, not by the source spelling, so
   `head_q4_kernel`'s inlined `df2_add_rn(df2_mul_rn(x[j], id), 8.5f)` stays contractible.
2. The widened guard also makes the HIP **host** pass call `__fmul_rn` (the functions are
   `STRATA_HD`), and the "ROCm carries the names in both passes" claim has no in-tree support -
   every cited precedent use is device-only. If ROCm lacks the name in the host pass, the HIP build
   of `dflash2.cu` breaks there.

**Fixed - `4e97e304a1`** (the review's suggested fix, the tree's own established pattern):

- `df2_head_q4.hpp:40-68`: the `__CUDA_ARCH__` branch is untouched (`__fmul_rn` / `__fadd_rn`,
  byte-identical); under `__HIPCC__` the pair now takes the `iq_kernels.cu:2945-2947` form -
  `#pragma clang fp contract(off)` + plain `a * b` / `a + b`. The pragma inside the `STRATA_HD`
  function governs both HIP passes (clang honours it in the host pass too), so the inlined
  `x*id + 8.5` stays two roundings under every reading of clang's HIP `-ffp-contract` default, and
  no pass depends on the intrinsic's name resolving - problem 2's build-break risk goes away with
  the name itself. Host / Metal / SYCL shapes keep the plain multiply, byte-identical. The comment
  is rewritten with the mechanism and the citations; the "ROCm carries the names in both passes"
  precedent claim is withdrawn.
- The claims that rested on the old form are corrected with it - `e29521d1e4`:
  `REPORT-port-qwen4-dflash2-hip.md` §1 (the fix paragraph now records the review's finding and the
  corrected form; the shape paragraph, §3's diff-stat `+15 / -3` and commit list, §4's re-run
  bullets and §6.1's watch item updated with it), the CHANGELOG's 1.3.6 line (no longer "takes the
  rounding intrinsics on HIP"; it keeps the two roundings under a contract-off region over the plain
  product), and `DESIGN-qwen4-dflash2-metal.md` §5 (MSL has no `__fmul_rn` at all, so the MSL port
  needs the contract barrier either way; the precedent is the corrected fix).

**Verified here (CPU-only, after the edit):**

- `g++ -E` branch selection (`scratch/hipport/head_q4_shape.cpp`): host emits `a * b` / `a + b`
  (unchanged); `-D__CUDA_ARCH__=755` emits `__fmul_rn` / `__fadd_rn` (unchanged); `-D__HIPCC__`
  emits `__host__ __device__` functions whose bodies are `#pragma clang fp contract(off)` + plain
  `a * b` / `a + b` - the corrected fix, in both passes.
- Host `-fsyntax-only -Wall -Wextra` of the shape TU: rc 0, no warnings.
- `df2_head_q4_test` rebuilt against the edited header (`-O2 -ffp-contract=off`, linked against the
  existing `scratch/build-ggml/src/libggml-base.a`): `13712 blocks, quantize stage + Q8_0 + Q6_K
  end to end vs ggml: identical`, rc 0 - matching the review's baseline. This is the one CPU test
  module whose include closure contains the changed header; run one at a time. `df2_pack_gate_test`
  was **not** re-run: its closure (`df2_pack_gate.hpp` -> `dflash2.hpp` -> `<cstdint>`) shares
  nothing with the changed header, and the review's fresh build passed it at this branch's tip.
- `scratch/hipport/check_df2_names.py` (the DFlash2 HIP name gate; covers the header): rc 0,
  `scanned 2482 HIP-compiled lines of 9 DFlash2 files; 156 names mapped` - the corrected HIP branch
  adds no CUDA name.
- Not re-run: `tools/check_hip_compat.py` / `tools/check_pre75.py` - the maya gates; neither scans
  `engines/qfn` (review §5) and the edit is confined to one `engines/qfn` header.

## Nits

None outstanding, none declined. The review's checklist passes everything else; the only nit it
mentions (the 20-entry-point count) was already right in `ce4236706b`. Every FIX-FIRST finding is
fixed above; there are no "why not" items.

## GPU work left to the manager (nothing GPU-side was run here)

REPORT §6's batch, as amended by this fix:

1. **The real HIP build.** `tools/qfn/build_hip.sh <newdir>` with `HIP_ARCHS=gfx1201` (or
   `gfx1100;gfx1201`), `SAGUARO_USE_HIP=1` - the first real compile of `dflash2.cu` / `dflash2.cpp`
   for a HIP target. It now also confirms the corrected head re-quant: the
   `#pragma clang fp contract(off)` + plain pair in both HIP passes. The review's added check -
   whether `dflash2.cu`'s HIP host pass resolves `__fmul_rn` at all - is moot: the fix removed the
   name from both passes.
2. **HIP parity.** `ctest --test-dir <newdir> --output-on-failure`, including `df2_head_q4_test`
   and `df2_pack_gate_test` on the build host.
3. **The Qwen4 DFlash2 card run + A/B.** `--draft dflash2` with `SAGUARO_DF2_QWEN4=1`, the
   greedy-output identity vs the MTP-only arm, the acceptance + tok/s A/B with and without the
   switch, the `SAGUARO_DF2_ATTN_MODE` A/B, the Flash-Next OFF-arm bit-identity regression, the VRAM
   figures (Strata's +26-30% re-measured, not inherited).
4. **The `SAGUARO_DF2_HEAD_Q4` device tie check** (REPORT §6.4) - the end-to-end proof the two
   roundings survive on the card, the review's device-side confirmation of this finding.

## Run-rule compliance

Worked inside the worktree; relative paths only; no `cd` / `cd ..` / `git stash` / `pkill -f` /
`pgrep -f`; no sub-agents; no GPU, no engine, no `nvidia-smi`, no CUDA/HIP test binaries; committed
after each fix with named-path `git add` (never `-A`; this report force-added past the shared
exclude that names it, the house way); no attribution lines; `serve/qfn_engine.py` untouched.