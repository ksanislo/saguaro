# REPORT-port-t4-int8-prompt — the Turing int8 prompt port for Qwen4: the IQ packs' codebook gate/up on the int8 tensor cores at 2 warps a row (PolyStrata `097a4628a` / #340's idea, our own kernels)

Ken 12-10: plan `PLAN-port-t4-int8-prompt.md` — port REPORT-up-poly-1209.md §3 #2 (PolyStrata `097a4628a`, PR #340,
"Turing int8 prompt products for Qwen4") onto our tree. DONE, behind the existing default-OFF `SAGUARO_PF_FUSED_SM75`
switch, compile-checked on this host (no GPU here, no ROCm here); the card A/B is the manager's (§6). **This is an
idea port, not a code port** — the source commit is not reachable from this tree and the reference checkout is
off-limits, so no upstream code was read or copied; the kernels are this project's own (§0). No GPU was run; nothing
outside the worktree was read, listed or written.

## 0. Source, license, base

- **Upstream**: PolyStrata (MIT) commit `097a4628a` (PR #340). **The commit is not in this repository** and
  `/data/llm/ref/polystrata` is off-limits for this run; the seeded `ref/polystrata/` tree (history `451e5f39a7`)
  predates it and lacks `src/kernels/cuda/i8_mma.cuh`. A faithful kernel port was therefore impossible; what this run
  delivers is the **idea** — the codebook formats' gate/up on the int8 tensor cores on Turing — re-implemented on our
  own fused path. The plan's "credit the source in NOTICE.md + commit body; MIT/Apache only" holds: PolyStrata is MIT
  (`REPORT-up-poly-1209.md` §1: `license.spdx_id: MIT`, "Copyright (c) 2026 Niko1221 and the Strata contributors /
  VecSzn and the PolyStrata contributors"), credited in `NOTICE.md` and in the commit body.
- **Base**: `saguaro/release/1.3.5` (merge-base `4e48ba2871` "Saguaro 1.3.5"); the worktree branch
  `saguaro/q1-port-t4-int8-prompt` sits on the 1.3.6-dev line (HEAD `39e2655b4f`).
- **What `097a4628a` gives** (REPORT-up-poly-1209.md §3 #2): `--prompt-int8` (the int8 tensor-core prompt GEMM,
  `gemm_iq_i8_turing`, the kernel Ampere+ takes by default) unlocked for Qwen4 and Gemma 4 on Turing, with the Turing
  expert-tiles launch grouping alongside. **Numerics-changing**: their own data — same most-likely token as the FP16
  halves at **560 of 576 steps (97.2%)**, under the 97.8% a default change needs, so it stays opt-in; on AMD RDNA3/4
  it is the default; GTX 16 / MX450 / MX550 (sm_75 without TCs) get a warning that emulated m8n8k16 may be slower.
  Their numbers are theirs, on their engine — none measured here; §6 is how our T4 gets ours.

## 1. What changed (the port)

The plan's port question: "whether their i8_mma Turing tiling fits the codebook formats in our 64 KB budget". Answer:
**at 4 warps a row it does not; at 2 warps a row it does.** Our fused int8 prompt path (`moe_fused_iq.cu`,
`SAGUARO_PF_FUSED_SM75`) already runs the Q2_0 pack's Q2_0 / Q2_0 on the int8 tensor cores on sm_75; the codebook
formats (the IQ2 / IQ3 / IQ4_XS packs) did not, because their gate/up does not fit the 64 KB shared-memory budget at
4 warps a row (the file's own comment, `moe_fused_iq.cu:1312`). So the port is: **set the codebook formats' gate/up up
at 2 warps a row on Turing**, on the m8n8k16 int8 MMAs, behind the same `SAGUARO_PF_FUSED_SM75` switch.

Four edits to `engines/qfn/src/prefill/moe_fused_iq.cu` (+23/-2):

1. **`DevInfo`** (:1199): new `bool t75_iq` — the codebook formats' gate/up set up at 2 warps a row.
2. **`dev_info()`'s Turing branch** (:1315-1324): after the Q2_0 setup, set up the six codebook formats' gate/up at
   `ww=2` (`setup_ww<T, true, 2>`) and the IQ4_NL down (`setup_one<T_IQ4_NL, false>`), gated on `d.ok` (the Q2_0 path
   itself up, so a device that cannot run the fused path runs none of it). Sets `d.t75_iq`.
3. **`native_supported()`** (:1447-1451): the Turing gate now admits the codebook formats' gate/up (with IQ4_NL / Q2_0
   down) when `d.t75_iq`, instead of only Q2_0 / Q2_0.
4. **`experts_native()`** (:1550-1553): the codebook formats always run at `ww=2` on Turing (they are set up at 2 warps
   a row only); Q2_0 keeps `pick_ww` (both widths up).

**The smem budget (why `ww=2` fits).** `smem_bytes(t, ww, astages) = 2·weight_rows(ww)·(WLD+16) + astages·tile_rows(ww)·AB
+ tile_rows(ww)·4 + grid_bytes(t)` (:118-121), with `WLD=80`, `AB=80`, `weight_rows(ww)=64·ww`, `tile_rows(ww)=256/ww`,
and `astages=2` below sm_800 (`ASTAGES_DEV`, :76). At `ww=2` the base is 45,568 B; the largest codebook grid is IQ2_S's
8,192 B → **53,760 B, inside the 64 KB budget**. At `ww=4` the base is 59,648 B and IQ2_S reaches **67,840 B, over the
budget** — which is why the codebook formats run at 2 warps a row on Turing. (IQ2_S is the one that overflows at
`ww=4`; the point is that `ww=2` fits all of them.)

**Switch-OFF is byte-identical.** `d.t75` / `d.t75_iq` are only set when `SAGUARO_PF_FUSED_SM75=1` (`dev_info`'s Turing
branch is gated on it, :1310), and `d.ok` stays false otherwise, so `native_supported` returns false and every code
path is today's. No new switch is read, so the switch inventory is unchanged (§3).

## 2. What the source commit does here, and what was not ported

- **Ported (the idea)**: the codebook formats' gate/up on the int8 tensor cores on Turing — the new thing vs our tree,
  which already runs the Q2_0 pack on the fused int8 path on sm_75.
- **NOT ported, and why**:
  - **The expert-tiles launch grouping**: PolyStrata-specific to their `Mmq::mul_at()` launch; it does not map to our
    `experts_native`'s launch shape. Recorded, not done.
  - **The sm_75 no-tensor-core warning** (GTX 16 / MX450 / MX550): our T4 fleet is all T4 (sm_75 **with** TCs); the
    warning is for cards without TCs, which we do not serve. Recorded, not done.
  - **The Q4_K / Q5_K (UD-Q4_K_XL) coverage**: the plan's open question Q3 — the default T4 quant is UD-Q4_K_XL and
    Q4_K is not an IQ codebook format, so it is out of scope for this port (our fused path's codebook formats are the
    IQ2 / IQ3 / IQ4_XS packs). Recorded as an open question (§7).
- **Comparison with the existing sm_75 int8 MMA paths** (the plan's "port only what is new"): `engines/qfn` already has
  the MMQ family (`MMQ_KQ` / `DIRECT` / `KTAIL` / `SWIGLU_Q8`) and the fused int8 prompt path (`moe_fused_iq.cu`). The
  fused path already covers Q2_0 on sm_75; the new thing is the codebook formats at `ww=2`. The MMQ family is untouched.

## 3. Files

- `engines/qfn/src/prefill/moe_fused_iq.cu` (+23/-2) — the port.
- `CHANGELOG.md` (+1/-2) — one line under 1.3.6 (and the duplicate empty 1.3.6 header that HEAD `39e2655b4f` added
  removed, so the section has one header).
- `NOTICE.md` (+6) — the PolyStrata credit.
- This report (force-added past the shared `info/exclude` that names `REPORT-*.md`, the house way); the PLAN stays
  uncommitted per the plan's rule.
- `serve/qfn_engine.py` untouched (generated-file rule not engaged). **No new switch**, so
  `tools/test_repeatable_switches.py` is unchanged — `SAGUARO_PF_FUSED_SM75` is already in its NEUTRAL baseline
  (`:424`, "--repeatable does not touch it", which this change does not alter), and no new `getenv` read is added.

## 4. Switches and defaults (the plan's rule, applied)

| switch | what it selects | default | why |
| --- | --- | --- | --- |
| `SAGUARO_PF_FUSED_SM75` | the Turing fused int8 prompt path: Q2_0 / Q2_0 (existing) **+ the codebook formats' gate/up at `ww=2` (new)** | **0** (off) | numerics-changing → default OFF until the manager card A/B |
| `SAGUARO_PF_FUSED` | the fused path's master opt-in (must be `1` on Turing) | unset | unchanged |

Both must be set for the new path: `SAGUARO_PF_FUSED=1 SAGUARO_PF_FUSED_SM75=1`. With them off, every code path is
today's. The plan's rule ("default OFF until the manager card A/B") is applied: the switch stays off, and §6 is the
A/B that decides whether it ever ships on.

## 5. Tests run, and their results

The plan names no test module, and the change is entirely in a `.cu` file (compiled only by nvcc / hipcc, never by the
CPU compiler), so there is no CPU test that exercises it and **no CPU parity harness exists for the fused IQ path** —
the only references to `native_supported` / `experts_native` / `moe_fused` are the GPU tests
`engines/qfn/tests/cuda/prefill_fused_iq_test.cpp` and `prefill_fused_moe_test.cpp` (the manager's, §6). What ran:

- **sm_75 compile check** → **rc 0, zero warnings**, 925,528 B object:
  `nvcc -c -arch=sm_75 -std=c++20 --extended-lambda -use_fast_math -DSTRATA_VERSION=... -I... moe_fused_iq_qwen4.cu`
  (`moe_fused_iq_qwen4.cu` is the only TU that `#include`s `moe_fused_iq.cu`, :3). The ggml headers came from a sparse
  shallow clone of llama.cpp into the gitignored `scratch/` (third_party/ggml is not vendored); the clone's HEAD is
  `758aae5`, **not** the pin `3cf03257` — the block sizes the kernels `static_assert` (:97-101) are compatible, and the
  compile is clean, but the pin difference is disclosed.
- **sm_61 (Pascal) compile check**: **not possible here** — CUDA 13.1 dropped `compute_61` (`--list-gpu-arch` has no
  61). The change is inside the CUDA branch's Turing (sm_75) path; the sm_61 path is not touched by it. Disclosed as a
  deviation.
- **HIP syntax check**: **not possible here** — no `hipcc`, no ROCm (`/opt/rocm` absent). The change is inside the
  CUDA `#else` branch and after the HIP early-return, so the HIP path is untouched. Disclosed as a deviation.
- **No GPU runs** (no CUDA/HIP test binaries, no engine, no `nvidia-smi`).

## 6. The manager's card batch

On the T4 (sm_75), inside this worktree:

1. **build** — the full engine build with the change (the sm_75 TU compile is proven here, §5; the whole-engine build
   is the manager's).
2. **exactness A/B** — `prefill_fused_iq` / `prefill_fused_moe` with `SAGUARO_PF_FUSED=1 SAGUARO_PF_FUSED_SM75=1` vs
   off, over the IQ packs (UD-IQ2_XXS / UD-IQ2_XS / UD-IQ2_S / UD-IQ3_XXS / UD-IQ3_S / UD-IQ4_XS). **The output bits DO
   change** (the int8 tensor-core products round differently than the FP16 path), so this is a KL / top-1 gate, **not**
   a bits-hash gate.
3. **the KL gate** (the plan's "KL bar for Q4"): teacher-forced KL against the FP16 prompt path, and first-token top-1
   agreement vs the FP16 path, on our packs. PolyStrata's figure to re-measure (not inherit): 97.2% top-1 (560/576),
   under the 97.8% a default change needs — so it stays opt-in regardless; the manager's A/B decides whether to keep it
   opt-in or (if our packs measure better) discuss a default.
4. **speed A/B** — engine prompt read tok/s, `SAGUARO_PF_FUSED=1 SAGUARO_PF_FUSED_SM75=1` vs off, on the T4.
5. **regression** — the Q2_0 pack's path must be unchanged (it keeps `pick_ww` and its own setup).

## 7. Open questions

1. **The default T4 quant is UD-Q4_K_XL (Q4_K)**, which is not an IQ codebook format — out of scope for this port (the
   plan's Q3). If the T4 fleet is to benefit, a Q4_K arm would be a separate port.
2. **Whether the `ww=2` codebook path is faster than the FP16 / MMQ fallback** on the T4 at our prompt depths — the
   manager's speed A/B (§6.4).
3. **The expert-tiles launch grouping and the no-TC warning**: recorded, not ported (§2); revisit only if a card
   without TCs or the PolyStrata launch shape ever matters.
4. **The sm_61 and HIP compile checks could not run here** (§5); the first real sm_61 / HIP build is the manager's
   (though the change does not touch those paths).
5. **The ggml pin difference** in the compile check (`758aae5` vs `3cf03257`, §5): a full engine build on the pinned
   ggml would close it.

## 8. Run-rule compliance

No GPU runs (no CUDA/HIP test binaries, no engine, no `nvidia-smi` load — there is also no GPU and no ROCm on this
host). Nothing outside the worktree read, listed or written (relative paths only; the ggml headers came from a sparse
clone into the gitignored `scratch/`). Temp files and the compile object under `scratch/` (gitignored). Named-path
commits, no Co-Authored-By / Claude-Session / Assisted-by lines. This report force-added past the shared `info/exclude`
that names `REPORT-*.md` (the house way); the PLAN left uncommitted. No sub-agents; one request at a time.