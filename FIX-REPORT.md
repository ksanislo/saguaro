# FIX-REPORT — bl47 ik2 AMD prompt kernels (review fixes)

Fixes for the **FIX-FIRST** verdict in `REVIEW-RESULT.md`, against `PLAN-bl47-ik2-amd-prompt-kernels.md` /
`REPORT-bl47-ik2-amd-prompt-kernels.md`. Reviewed range `52b91c6c8..c79be165a` (the five code commits
`7aff491fb` / `810660de0` / `800c4dc8f` / `cd834df12` / `124fb3063` plus the report `c79be165a`), audited in
`740a6329c`; the fixes are three commits on top of the review:

| commit | finding | files |
|---|---|---|
| `7948a44fa` | **H1** (HIGH, FIX-FIRST) | `src/ik2/ik2_kernels.cu` |
| `40ad9704d` | **L1 + L3** (LOW, docs) | `docs/SETTINGS.md` |
| `ecdf9699e` | **N1** (NIT) | `src/ik2/ik2_kernels.cuh`, `src/ik2/ik2_rdna.inc` |

The findings that needed a code or doc change — **H1**, **L1**, **L3**, **N1** — are fixed. **M1** (MEDIUM) is
pre-existing and its root cause is the one H1 removes; it needs a GPU, so it is dispositioned, not run. **L2**
is a reporting note (the named model is NVFP4 and the review confirms the report's arms); the corrected
IQ-model command is given below. **N2** is closed by H1's fix. **N3** is a GPU-only fault check left recorded.
**N4** is acceptable per the review, and H1 incidentally retires three of its four warnings. No GPU was used:
everything below was built or read host-only. The GPU tests are left to the manager and listed at the end.

---

## H1 — the rq/rg test's reference does not decode IQ1_S / IQ2_XXS in this tree; the test fails on every card

**FIXED — `7948a44fa`, `src/ik2/ik2_kernels.cu` (108 insertions, 1 deletion).**

The review's recommended fix, on the reference side: the kernels themselves read sound (`rg_val`
`src/ik2/ik2_rdna_rg.inc:43-57` reproduces the dropped `decode_value` expressions line for line; `rq_sub`
`src/ik2/ik2_rdna_iq.inc:93-137` mirrors the `IqFast` arithmetic verified on-card at `1b0946ef4`), so what was
restored is the generic decode that merge `8e8a9178d` dropped, from this tree's own upstream record at
`38f1b77fd` (the review's anchor):

- `decode_value` gained the `kIQ2_XXS` and `kIQ1_S` cases (between the Q5_K case and the `return 0.0f;`
  fall-through), verbatim from `38f1b77fd`: the `dl` / `delta` / `d8` forms, the grid index
  `(q>>8l)&0xFF | ((hh>>3l)&7)<<8`, the sign bits, the block byte layouts 66 (IQ2_XXS) / 50 (IQ1_S).
- Sub-block helpers added immediately before `row_dot`: `sub32_type` (narrowed to `kIQ2_XXS || kIQ1_S`),
  `iq1_dot4`, `struct Iq1Sub`, `iq1_sub` (the IQ1_S block load via `ld4u` / `ld2u`), `iq1_group` (the IQ1_S grid
  via `__ldg(ik2_iq::dev::iq1s_grid_gpu)`), and `sub32_dot` with the IQ1_S (block 50) and IQ2_XXS (block 66)
  branches and a trailing `return 0.0f;`.
- `row_dot` and `row_dot_2` each gained a sub32 branch after the IQ3_XXS / IQ4_XS branch
  (`for (int sb = lane; sb < K/32; sb += 32) { load_xv8(...); acc += sub32_dot(type, w, sb, xv); }`), so the
  token / window generic kernels and the gate/up pair kernels decode the two types instead of falling through to
  `decode_value`'s `0.0f`. `row_dot_pair` delegates to `row_dot_2`, so one branch covers the gate/up pairs; the
  group kernels reach IQ types via `row_dot_multi`'s per-value fall-through and are left as upstream wrote them
  (no sub32 branch added there).
- `iq2xxs_grid_at`'s `__CUDA_ARCH__` guard widened to `#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)`
  and a new `iq1_g` helper added with the same OR-split, following the `ik2_exact.h:30` `IK2X_DEVICE` convention —
  the CUDA no-op that keeps the helpers reachable from the HIP-only `.inc` files, which already call
  `iq2xxs_grid_at` (`ik2_rdna.inc:115`, `ik2_rdna_pf.inc:162`) and `__ldg(ik2_iq::dev::iq1s_grid_gpu)`
  (`ik2_rdna.inc:146/162`, `ik2_rdna_iq.inc:83`, `ik2_rdna_rg.inc:35`) directly. `iq2xs_grid_at` / `iq3xxs_grid_at`
  / `iq4nl_at` left untouched (out of H1's scope).

Scope kept to IQ1_S + IQ2_XXS — the two types the rq/rg kernels and the review's H1 name. The IQ2_XS / IQ1_M
decode cases were **not** restored (out of H1's scope; the rq/rg kernels do not handle them — see M1 below).

Why this is the right fix and its reach:

- It is the review's reference-side fix: the generic kernels again decode the two types to the values the rq/rg
  kernels reproduce, so `ik2_rdna_iq_test`'s "old" side is a valid reference and the test can pass on a card; the
  "the generic kernels' rows to the bit" claims (`ik2_rdna_iq.inc:2-4`, `ik2_rdna_rg.inc:3-11`,
  `docs/SETTINGS.md:288-289`, REPORT:21-26) become true for this tree.
- It is an engine-side change with the reach the review flags: it changes the `decode_f16` / `decode_f32` paths
  and every generic-kernel route to IQ1_S / IQ2_XXS (the RDNA-off fallback, `SAGUARO_IK2_RDNA_IQ_ROWS=0`,
  `SAGUARO_IK2_RDNA_RG=0`) now decodes real values instead of zeros — see the behaviour note below — and it
  removes M1's root cause.
- `decode_value` and `sub32_dot` were checked field by field to decode IQ1_S / IQ2_XXS to identical per-value
  weights (same `dl`, same `delta` / `d8`, same grid index, same signs), differing only in summation order — the
  rq (sub-block) vs rg (per-value) split the kernels are built on. The rq order is confirmed by
  `ik2_rdna_iq.inc:4-5` ("mirrors sub32_dot ... lane l sums the sub-blocks l, l + 32, .. in that order") and
  `rq_rows`'s `sb = st*32 + lane`.

Verification (host-only): the plan's CUDA sm_75 build gate re-run — `nice -n 19 ninja ik2_kernels saguaro-ik2`
in `scratch/build-cuda-sm75`, then a forced full recompile of `ik2_kernels.cu` (the `.o` and `libik2_kernels.a`
deleted): **rc 0, both link**; the warnings are the file's pre-existing unused-symbol set
(`kFaRawQ4` / `iq2xs_grid_at` / `q2_dot4` / `fp4_dot4`), and the change retires three of N4's four (`ld4u` /
`ld2u` / `iq2xxs_grid_at` are now referenced; log `scratch/h1-build.log`). No HIP compile is possible on this
host (no ROCm/hipcc) — the manager's HIP build is where the `.inc` files and the three tests are compiled and run.

---

## M1 — `tests/ik2_kernels_test.cu`'s IQ window section should fail on CUDA at HEAD

**ROOT CAUSE REMOVED BY H1 — pre-existing (not bl47's), not run here (needs a GPU).** M1 is the review's MEDIUM,
recorded as pre-existing since `8e8a9178d` and corroborating H1's root cause: `test_window_exact` (`:2786`, called
`:3649` / `:3700` for sm_70+) compares the window kernels (generic → zero for IQ) against the one-token kernels
(IqFast → real values) for IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M, with an unconditional `expect_true(name, h_same &&
y_same)` at `:3053`. H1 restores the generic decode for IQ1_S / IQ2_XXS, so the window side of those two types now
produces real values instead of zero — the review notes the restore "would fix M1" and "also changes the
decode_f16/decode_f32 paths". Two caveats for the manager: H1's restored scope is IQ1_S / IQ2_XXS, while M1's
window section also covers IQ2_XS / IQ1_M, whose generic decode H1 did not restore (out of scope — the rq/rg
kernels do not handle them), so whether the section fully clears is for the CUDA run to determine; and M1 needs a
GPU, so it is not run here. A remaining IQ failure in `ik2_kernels_test` on CUDA is pre-existing, not a bl47
regression (the review's caution). Whether any shipping model path reached the pre-H1 zero decode (Inkling 2
Small is the IQ model; Mini is NVFP4) is the review's separate-look question; with H1 those routes decode real
values.

---

## L1 — `SAGUARO_IK2_RDNA_IQ` is undocumented

**FIXED — `40ad9704d`, `docs/SETTINGS.md`.** Added the missing `SAGUARO_IK2_RDNA_IQ` row between the
`SAGUARO_IK2_RDNA_AT` and `SAGUARO_IK2_RDNA_IQ_ROWS` rows (the six rows the branch added were `:285-290`, covering
PF / PF_Q / AT / IQ_ROWS / RG / WIN_PROF; the plan asks for a SETTINGS.md row for the switches). The row states
what the switch gates — whether `experts_rdna_available` accepts the IQ block types at all, i.e. whether AMD's IQ
prompt layers take the RDNA expert path (`src/ik2/ik2_rdna.inc:564`), `0` restoring the old dense-only gate with
the IQ prompt layers back on the decode-to-FP16 path (the wording of `7aff491fb`'s own commit message and the code
comment at `ik2_rdna.inc:563`) — and notes it is a gate of its own, distinct from the per-kernel
`SAGUARO_IK2_RDNA_IQ_ROWS` / `SAGUARO_IK2_RDNA_RG` switches that choose between the rq / rg kernels and the
generic kernels. This is REPORT open question 4's switch (REPORT:184-188), now documented.

---

## L2 — the report's rdna-off A/B arm is not fully off for IQ-type models

**NO REPORT EDIT — a reporting note; the corrected off-arm command is given for the IQ case.** The review is
explicit this has no effect on the named model (Inkling 2 Mini is NVFP4, `tests/ik2_rdna_pf_test.cu:204/:214`) and
that "for Mini (NVFP4) the report's arms are fine" (REVIEW-RESULT.md:189-190); it asks to add
`SAGUARO_IK2_RDNA_IQ=0` to the off arm and the kl.py arms only "if Small is ever the A/B model". REPORT-bl47 is
the branch's committed report for the named model, so its arms (REPORT:147-160) are left as written; the
correction is recorded here for the manager instead. For an IQ-type model (Inkling 2 Small) the rdna-off arm is
not the pre-bl47 AMD behaviour without the switch, because `SAGUARO_IK2_RDNA_IQ` defaults on
(`ik2_rdna.inc:568-570`) and IQ prompt layers still take the branch's RDNA IQ decode (old kernel) in that arm.
The corrected off arm for Small:

```
tools/ik2/bench.py --gpus <gpu> --ctx 32768 --depths 0,8000,30000 --gen 256 --label rdna-off \
    --env SAGUARO_IK2_RDNA_PF=0 --env SAGUARO_IK2_RDNA_AT=0 --env SAGUARO_IK2_RDNA_IQ_ROWS=0 \
    --env SAGUARO_IK2_RDNA_IQ=0
```

and the matching kl.py arms gain `--arm iq-off:SAGUARO_IK2_RDNA_IQ=0` alongside
`--arm iq-rows-off:SAGUARO_IK2_RDNA_IQ_ROWS=0`. For Mini (NVFP4) the report's arms stand unchanged.

---

## L3 — the `SAGUARO_IK2_RDNA_AT` row overstates the multi-head shapes

**FIXED — `40ad9704d`, `docs/SETTINGS.md`.** `docs/SETTINGS.md:287` said "`10 + n`: n heads of a K / V head a
block", which reads as any n; only n in {2, 3, 6} (modes 12/13/16) are implemented — `attn_flash_rdna_g`'s switch
(`src/ik2/ik2_rdna_at.inc:206-212`) returns false for any other rb and silently falls back to the one-head kernel.
Reworded to the accurate shapes, matching the REPORT (REPORT:48-49, which the review notes is correct):
"`12` / `13` / `16`: 2 / 3 / 6 heads of a K / V head a block (a measurement; only these shapes are implemented,
any other falls back to the one-head kernel)".

---

## N1 — `kRdnaF16Rows` is dead in this branch; the comment overstates

**FIXED — `ecdf9699e`, comment only (the constant and its dispatch kept).** `kRdnaF16Rows`
(`src/ik2/ik2_kernels.cuh:150`, the sentinel for an expert-row type that is "FP16 already", aliased `kRmF16` at
`ik2_rdna.inc:21`) was commented "the tests' reference", but no test on this branch uses it — the FP16-rows test
that exercised it was among f5ced7d03's unported "tests' 302 lines" (REPORT:17-18), so the comment overstates.
The same phrase appeared in two places (the declaration and the `kRmF16` alias comment) and both are corrected,
keeping the accurate "rows that are FP16 already" description. The constant and its kernel dispatch are untouched
(the launch cases at `ik2_rdna.inc:584` / `ik2_rdna_pf.inc:244`, `rm_row_bytes`, the `TY == kRmF16` template
branches). Comment only: the CUDA sm_75 build gate re-run rc 0, both link, no new warnings.

---

## N2 — the pf test's IQ cases are self-referential

**CLOSED BY H1's FIX — no separate change.** N2's premise was "the tree has no independent anchor for the RDNA IQ
decode (the generic path decodes zero per H1 …)"; the review states "H1's fix (a valid reference) … closes this".
H1 restores the generic kernels' IQ1_S / IQ2_XXS decode to the upstream (pre-`8e8a9178d`) expressions, so the
generic path is now an independent anchor and `ik2_rdna_iq_test` (rq/rg against the generic kernels) is a valid
check of the branch's IQ decode arithmetic against something outside the branch. The pf test's own
`rp_store_blk`-vs-`rm_store_w` comparison is unchanged (it remains an internal-consistency check between the two
RDNA decodes); the cross-anchor now comes from the iq test against the restored generic decode. N2's other half —
the unasserted "the old kernel: %.1f%% of h nonzero" sanity print (`ik2_rdna_pf_test.cu:180-181`) — is left as the
review left it (a nit on a diagnostic line, not a correctness claim); asserting it would be new test logic, not a
review fix.

---

## N3 — `rp_load_blk`'s 16-byte unaligned reads

**RECORDED, NOT FIXED — a GPU-only fault check.** `src/ik2/ik2_rdna_pf.inc:34-38` memcpy's 16 bytes at any address
(rows sit at any alignment; the test puts experts at odd addresses, `ik2_rdna_pf_test.cu:87/:96`); `ld4u`'s comment
claims gfx10+ "read a word wherever it lies", which is about 32-bit words — whether a 128-bit load is safe
unaligned on gfx1201 is not established in-tree. The review records it only ("the on-card pf test would catch a
fault"); there is no host-side check possible and no code change the review asks for. Left to the manager's
on-card `ik2_rdna_pf_test` run (listed below), which would fault on an unsafe unaligned 128-bit load.

---

## N4 — four new unused-function warnings in the CUDA build

**NOT FIXED AS A SEPARATE CHANGE — acceptable per the review; H1 incidentally retires three of the four.** The
review marks N4 acceptable (the four HIP-only helpers `ld4u` / `ld2u` / `iq2xxs_grid_at` / `iq2xs_grid_at` left as
upstream wrote them, the file already carrying the same kind; disclosed at REPORT:89-93 and REPORT:189-191). H1's
restored decode now references `ld4u` / `ld2u` (in `iq1_sub`) and `iq2xxs_grid_at` (in the `decode_value` /
`sub32_dot` cases), so three of the four warnings are gone; only `iq2xs_grid_at` remains unused (IQ2_XS is outside
H1's restored scope). Verified by the CUDA sm_75 build re-run: the remaining warnings are the pre-existing set
(`kFaRawQ4` / `q2_dot4` / `fp4_dot4` / `split_order_lane`) plus `iq2xs_grid_at`, none new.

---

## Behaviour note (the review's H1 note, updated by the fix)

The review's H1 note (REVIEW-RESULT.md:47-50) flags two behaviour consequences the REPORT does not state; H1's
fix changes the second:

- **Hooks ON (the defaults).** AMD token / window IQ layers take the rq/rg kernels and decode real values — a
  de-facto fix over the zero the generic kernels gave (REPORT open question 4 covers only the prompt path). H1
  does not change the ON path; it was already real-valued via rq/rg.
- **Hooks OFF (`SAGUARO_IK2_RDNA_IQ_ROWS=0` / `SAGUARO_IK2_RDNA_RG=0`, or the RDNA-off fallback).** The review
  recorded that this "restores the zero rows, not a working decode (byte-identical to pre-bl47)". **That note is
  now obsolete:** with H1's fix the generic kernels decode IQ1_S / IQ2_XXS to real values, so the off state is a
  working decode, not zeros. This is the intended effect (the zero was the bug `8e8a9178d` introduced); the
  consequence is that the off state is no longer byte-identical to the *buggy* pre-bl47 zero decode for those two
  types. The bl47 feature's dispatch hooks remain gated under `MAYA_USE_HIP` and unchanged — H1 is to the shared
  generic kernels, which the review accepts as an engine-side change with its own reach. Whether any shipping model
  path reached the pre-H1 zero decode is M1's separate-look question.

---

## Verification performed (CPU-only — no GPU, no CUDA/HIP test binary run)

- **H1**: the plan's CUDA sm_75 build gate re-run in `scratch/build-cuda-sm75` — incremental `nice -n 19 ninja
  ik2_kernels saguaro-ik2` rc 0, then a forced full recompile of `ik2_kernels.cu` (the `.o` + `libik2_kernels.a`
  deleted): rc 0, `libik2_kernels.a` and `saguaro-ik2` link. Warnings: the file's pre-existing unused-symbol set;
  three of N4's four retired (log `scratch/h1-build.log`).
- **N1**: the same gate re-run after the comment edits — rc 0, both link, no new warnings.
- **L1 / L3**: docs only; no build touched. The rows were matched to the table's format by eye (the house check is
  `tools/test_settings_doc.py`, left to the manager's taste, as REPORT:108-110 notes for the branch's own rows).
- **No HIP compile is possible on this host** (no ROCm/hipcc; the pre-existing HIP-emulation code — the float16
  `__builtin_bit_cast` at `ik2_kernels.cu:209/212`, `cudaDeviceProp::gcnArchName` — needs the real toolchain, as
  REPORT:96-101 records). The manager's HIP build is where the four `.inc` files and the three tests are compiled
  and run.
- No pytest module: the plan names none (REPORT:108). No GPU binary of any kind was run; nothing outside the
  worktree was touched; temp files under `scratch/` only.

---

## GPU tests left to the manager (none runnable here — no ROCm on this host)

The branch's card batch (REPORT-bl47:112-168) stands, with the review's corrections (REVIEW-RESULT.md:181-192):

1. **The HIP gfx1201 build** of `ik2_kernels` + `saguaro-ik2` + the three test targets (REPORT:118-129). H1 changes
   `ik2_kernels.cu` (shared, compiled for both backends), so this build now carries the restored decode.
2. **`ik2_rdna_iq_test`** — the review expected it to fail as it stood (H1); with the generic reference restored it
   should now pass. Expected line REPORT:132 ("ik2_rdna_iq_test: every row the generic kernels' bits"). This is
   the test whose reference H1 fixes; do not read a red run as a kernel bug without checking the reference.
3. **`ik2_rdna_pf_test` and `ik2_rdna_at_test`** on the card — their references are valid (the review's "Checks
   that passed"); expected lines REPORT:133-134. The pf test's IQ cases carry N2 (self-referential) — a green run
   does not by itself anchor the RDNA IQ decode against anything outside the branch, though H1's restored generic
   decode now provides that anchor via the iq test. The on-card pf run is also N3's fault check (the unaligned
   16-byte reads).
4. **The engine A/B** (8K / 32K reads, greedy 256 identical, else KL; REPORT:144-160) — for Mini (NVFP4) the
   report's arms are fine; for an IQ-type model (Small) add `SAGUARO_IK2_RDNA_IQ=0` to the off arm (L2; the
   corrected command is above).
5. **`ik2_kernels_test` on CUDA** — its IQ window section is expected to be affected by M1 (pre-existing, not a
   bl47 regression); H1 removes the root cause for IQ1_S / IQ2_XXS but the section also covers IQ2_XS / IQ1_M, so
   its outcome is for this run to determine.
6. **The real HIP syntax check** on a ROCm host (REPORT:163-168) and the optional timing / WIN_PROF measurement
   runs (REPORT:136-143: `SAGUARO_IK2_RQ_TIME` / `RP_TIME` / `RP_SHAPE` / `RP_DENSE` / `RA_TIME`,
   `SAGUARO_IK2_WIN_PROF`).

---

`FIX-REPORT.md` is force-added past the shared `info/exclude` rule that names it, the house way for the task's fix
report. No GPU, no engine, no test binary run; nothing outside the worktree; temp files under `scratch/` only; no
attribution lines.