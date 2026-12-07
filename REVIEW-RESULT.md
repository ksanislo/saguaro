# REVIEW-RESULT bl47 (second review) - ik2 AMD prompt kernels (diff 52b91c6c8..459d7af9a vs PLAN/REPORT/FIX-REPORT)

**Verdict: MERGE-WITH-NITS** - the first review's single HIGH (H1: the iq test's generic reference decoded
IQ1_S / IQ2_XXS as zero, blocking the plan's card batch) is fixed by 7948a44fa and verified here field by
field; L1/L3/N1 are fixed (40ad9704d, ecdf9699e); M1's root cause is removed for the two in-scope types;
L2 is dispositioned as a reporting note with the corrected command recorded. What remains is LOW/NIT:
pre-existing zero decodes for IQ2_XS / IQ1_M outside H1's scope, the on-card-only unaligned-load check,
one leftover cosmetic warning, and test-hygiene notes - none blocking, and the plan's card batch (the
manager's, below) is the merge gate either way.

Scope: the full diff 52b91c6c8..HEAD - the five code commits 7aff491fb / 810660de0 / 800c4dc8f /
cd834df12 / 124fb3063, the report c79be165a, the first review 740a6329c, the three fix commits 7948a44fa /
40ad9704d / ecdf9699e and FIX-REPORT 459d7af9a (3199 insertions over 16 files). Read-only review; nothing
but this file written. The first review's port-fidelity and kernel-arithmetic traces (its "Checks that
passed") were re-spot-checked rather than redone; the fix commits were audited in full.

## The first review's findings - status

**H1 (HIGH, was FIX-FIRST) - FIXED, verified (7948a44fa, src/ik2/ik2_kernels.cu, 108+/1-).**

- `decode_value`'s `kIQ2_XXS` / `kIQ1_S` cases (`ik2_kernels.cu:3097-3119`, before the `return 0.0f` at
  `:3120`) are verbatim from this tree's own `38f1b77fd` (scratch/ik_kernels_38f1b77fd.cu:3015-3026 /
  :3067-3077: the 66/50-byte block layouts, `aux` from q[4..7], the `(aux >> 28)` scale, `iq_signs8`
  signs, the grid index `(q>>8l)&0xFF | ((hh>>3l)&7)<<8`, the `dl`/`delta` forms). The template wrapper
  (`template <bool PK>`, `:2995-2996`) dispatches Strata/qf types only at the head, so the cases apply
  identically on every call path: row_dot/row_dot_2's fall-through, row_dot_multi (`:4686-4693`) and the
  host decode_f16/f32 (`:6268`/`:6272`/`:9659`).
- The sub32 helpers (`sub32_type` `:3399-3401`, `iq1_dot4` `:3403-3408`, `Iq1Sub`/`iq1_sub` `:3410-3418`,
  `iq1_group` `:3420-3425`, `sub32_dot` `:3427-3457`) match `1b0946ef4`
  (scratch/ik_kernels_1b0946ef4.cu:3239-3300) with the documented narrowing (IQ1_S only; the `s1` bool,
  the IQ1_M path and `iq1m_d` dropped - the commit message says so). The `row_dot` (`:3628-3633`) and
  `row_dot_2` (`:3873-3879`) sub-block branches are the `1b0946ef4` loops verbatim (lane l sums sb = l,
  l+32, ..; `load_xv8(xs + sb * 36, xv)`), placed where upstream placed them.
- Reachability and branch order checked: no earlier branch shadows IQ1_S / IQ2_XXS (row_dot's chain:
  NVFP4, Q8_0, Q6_K, Q5_K, Q5_0, IQ4_NL, Q4_K, IQ3_XXS/IQ4_XS, then sub32 at `:3628`; `sf_chunk_type`
  `:3378-3384` is Strata-only, no overlap); `row_dot_pair` delegates to `row_dot_2` (`:3903`), so one
  branch covers the gate/up pairs; `row_dot_multi` / `row_dot_pair_multi` keep the per-value
  `decode_value` fall-through (`:4686-4693`, `:4842-4845`) - the rg kernels' reference path, as the commit
  claims.
- Per-value weight identity re-derived independently (the FIX-REPORT's "checked field by field"): IQ1_S's
  grid nibble mapping agrees - `iq1_g` (`:2941-2947`) puts values 0-3 in the four bytes' low nibbles and
  4-7 in their high ones, and `iq1_dot4`'s byte strides (`n`, `n >> 8`, `n >> 16`, `n >> 24`, then the
  `n >> 4` family) pair exactly value 8l+j with input 8l+j for j = 0..7 (`xv[2l]` = values 8l+0..3,
  `xv[2l+1]` = 8l+4..7; `xp(i) = (i>>5)*36 + (i&31)` at `:3137` is padding, not a permutation); IQ2_XXS's
  grid word / sign / scale expressions agree across `decode_value`, `sub32_dot` (`sdot4_u8` low/high words,
  `sg >> 4`), `rg_val` (src/ik2/ik2_rdna_rg.inc:43-57, `2 * idx + (j >> 2)` word view) and `rq_sub`
  (src/ik2/ik2_rdna_iq.inc:93-137, `w[j]` low then high nibbles, `sg = s7 | (popcount & 1) << 7` =
  `iq_signs8`). The only differences are the summation factorisations (dl / db outside the sum in
  sub32_dot/rq vs per-value in decode_value/rg) - exactly the rq (sub-block) vs rg (per-value) split the
  kernel headers state, and what the on-card iq test adjudicates.
- `iq1_g` follows the `IK2X_DEVICE` split (src/ik2/ik2_exact.h:30-34); both table sides exist
  (src/ik2/ik2_iq_tables.h's ik2_iq::dev/host; third_party/ggml/ggml-common.h:1135 host uint64
  iq1s_grid / :1650 device uint32 iq1s_grid_gpu). `iq2xxs_grid_at`'s widened guard
  (`ik2_kernels.cu:2926`, `__CUDA_ARCH__ || __HIP_DEVICE_COMPILE__`) is CUDA-neutral and fixes a latent
  HIP-only bug: before it, HIP device compilation fell to the host table - the .inc callers
  (ik2_rdna.inc:115, ik2_rdna_pf.inc:162) would have read a non-device array. `ld4u` / `ld2u` carry CUDA
  and HIP implementations (`:3200-3217`), so `iq1_sub` compiles on both backends.
- The plan's CUDA sm_75 gate re-run here at HEAD (forced full recompile of ik2_kernels.cu - the `.o` and
  `libik2_kernels.a` deleted - then `nice -n 19 ninja ik2_kernels saguaro-ik2`): **rc 0, both link**; the
  only warnings are the file's four pre-existing unused-symbol ones (kFaRawQ4 / q2_dot4 / iq2xs_grid_at /
  fp4_dot4; log scratch/r2-h1-recheck.log) - matching the FIX-REPORT, and confirming three of the first
  review's four N4 warnings retired (ld4u / ld2u / iq2xxs_grid_at now referenced; iq2xs_grid_at stays,
  IQ2_XS out of scope).
- Scope honesty checked: IQ2_XS / IQ1_M / IQ2_S / IQ3_S cases were NOT restored (38f1b77fd had them; the
  commit says they stay out) - see L-a below. The iq test's "old" side (`tests/ik2_rdna_iq_test.cu:186-189`
  `experts_rdna_iq_set(0)` then the generic entry points) now decodes real values for the two types it
  exercises, so the test's comparison and the "the generic kernels' rows to the bit" claims
  (ik2_rdna_iq.inc:2-4, ik2_rdna_rg.inc:3-11, docs/SETTINGS.md:289-290, REPORT:21-26) hold for this tree.

**M1 (MEDIUM, pre-existing) - root cause removed for IQ1_S / IQ2_XXS; the residue is L-a below.** The
review's H1 note that the restore "would fix M1" is borne out for the two in-scope types; not run here
(needs a GPU) - it joins the manager's list (item 5).

**L1 - FIXED (40ad9704d).** The `SAGUARO_IK2_RDNA_IQ` row is in (docs/SETTINGS.md:288, between RDNA_AT
and RDNA_IQ_ROWS), accurate: the gate is `experts_rdna_available`'s `iq_on` at ik2_rdna.inc:564 (verified
the line reference; `=0` restores the dense-only gate at `:568-570`), and the row distinguishes it from
the per-kernel IQ_ROWS / RG switches.

**L2 - dispositioned, accepted.** No REPORT edit; FIX-REPORT:113-132 records that the rdna-off arm
(REPORT:149-151) is not fully off for an IQ-type model and gives the corrected command (add
`SAGUARO_IK2_RDNA_IQ=0` to the off arm and `--arm iq-off:SAGUARO_IK2_RDNA_IQ=0` to the kl.py arms). The
named model is Mini (NVFP4), unaffected; the correction is on record for the manager.

**L3 - FIXED (40ad9704d).** docs/SETTINGS.md:287 now reads "12 / 13 / 16: 2 / 3 / 6 heads of a K / V head
a block (a measurement; only these shapes are implemented, any other falls back to the one-head kernel)" -
matching `attn_flash_rdna_g`'s switch (src/ik2/ik2_rdna_at.inc:206-212: rb 1/2/3/6 launched, `default:
return false`), verified.

**N1 - FIXED (ecdf9699e).** Comment-only: "the tests' reference" dropped from both places
(ik2_kernels.cuh:149, ik2_rdna.inc:20); the constant, its alias and the dispatch cases are untouched
(verified the diff is two comment lines). Covered by my ik2_kernels.cu recompile (it includes both files).

**N2 - closed by H1, residue is N-c below.** The generic decode is now an independent anchor: the iq test
compares rq/rg against it on a card, and the expressions agree across rm_store_w / rp_store_blk / rq_sub /
rg_val (re-verified above), so the RDNA IQ decode is anchored transitively even though the pf test's own
IQ cases remain internal-consistency.

**N3 - recorded, unchanged (N-a below).** **N4 - three of four retired by H1; the residue is N-b below.**

## Remaining findings

### LOW

**L-a (pre-existing, not bl47's) - IQ2_XS / IQ1_M (and IQ2_S / IQ3_S) still decode to zero through the
generic kernels.** `decode_value` has no case for them and falls to `return 0.0f`
(ik2_kernels.cu:3120); `1b0946ef4`'s sub32_dot handled IQ2_XS / IQ2_S / IQ3_S / IQ1_M too, and H1
deliberately restored only the two types the branch's kernels and tests exercise (the commit message says
so; FIX-REPORT:53-54, :89-91 are honest about it). Consequence for the manager: `ik2_kernels_test`'s IQ
window section (tests/ik2_kernels_test.cu:2848-3053, `expect_true` at :3053) should now pass for IQ1_S /
IQ2_XXS but may still fail for IQ2_XS / IQ1_M on CUDA - the one-token side takes IqFast (real values),
the window side the zero-decoding generic kernels. Pre-existing since 8e8a9178d (the first review's M1);
a red there is not a bl47 regression. Restoring the other types is a separate engine change this branch
should not carry (no test anchor in-tree for them).

**L-b (reporting note, dispositioned) - the REPORT's rdna-off A/B arm is not fully off for IQ-type
models.** REPORT:149-151 omits `SAGUARO_IK2_RDNA_IQ=0`; with the gate on by default (ik2_rdna.inc:564-570)
IQ prompt layers still take the branch's RDNA IQ decode (old kernel) in that arm. FIX-REPORT:125-132
records the corrected command; Mini (NVFP4) is unaffected. No action against the branch - carried here so
the manager applies the correction if Small is ever the A/B model.

### NITS

**N-a - `rp_load_blk`'s 16-byte unaligned reads (first review's N3, unchanged).**
src/ik2/ik2_rdna_pf.inc:34-38 memcpy's 16 bytes at any address (rows sit at any alignment; the test puts
experts at odd addresses, tests/ik2_rdna_pf_test.cu:87/:96); whether a 128-bit load is safe unaligned on
gfx1201 is not established in-tree (`ld4u`'s comment, ik2_kernels.cu:3201, is about 32-bit words). No
host-side check exists; the manager's on-card pf run is the fault check. Upstream shipped the same code.

**N-b - one leftover unused-function warning in the CUDA build**: `iq2xs_grid_at`
(ik2_kernels.cu:2932-2939; verified in my rebuild log - the only N4 warning left). Pre-existing class
(the file carries kFaRawQ4 / q2_dot4 / fp4_dot4 beside it), disclosed at REPORT:89-93 / REPORT:189-191.
Cosmetic; wrapping it in a guard would diverge from upstream for nothing.

**N-c - pf-test hygiene residue (first review's N2 tail).** The pf test's IQ cases compare the two RDNA
decodes against each other (tests/ik2_rdna_pf_test.cu:162-197, rp_store_blk vs rm_store_w - both from
7aff491fb); the independent anchor now comes from the iq test against the restored generic decode, but the
"the old kernel: %.1f%% of h nonzero" sanity line (`:180-181`) is still unasserted. A diagnostic print,
not a correctness claim; asserting it would be new test logic.

**N-d (informational - the H1 fix's behaviour reach, accepted).** The restore changes the generic decode
of IQ1_S / IQ2_XXS from zeros to real values on every backend, CUDA included (decode_value
ik2_kernels.cu:3097-3119, row_dot :3628-3633, row_dot_2 :3873-3879, row_dot_multi's fall-through
:4686-4693, the host decode_f16/f32). This is the engine-side change the first review mandated as its
first-listed option ("note that also changes the decode_f16/decode_f32 paths ... an engine-side change
with its own reach", REVIEW-RESULT at 740a6329c's H1), it restores the pre-8e8a9178d upstream expressions
verbatim, and FIX-REPORT:198-213 documents it. It is not a breach of the feature-OFF bar: the bar guards
the branch's RDNA feature (still fully gated - see the checks), while this repairs a pre-existing bug the
merge 8e8a9178d introduced; any shipping path that reached the zero decode was producing garbage weights,
so the change is strictly a fix. The manager's engine A/B and the CUDA ik2_kernels_test run cover it.

## Checks that passed (re-audit of the full diff at HEAD)

- **Feature OFF / byte-identical paths.** The six dispatch hooks stand under `#ifdef MAYA_USE_HIP`
  (ik2_kernels.cu:8818 launch_experts_down, :8904 experts_down_g, :8961 launch_experts_gate_up_swiglu,
  :9005 experts_gate_up_swiglu_g, :9946 experts_gate_up_swiglu_mem, :9961 experts_down_mem - the line
  numbers moved from the first review's only because H1 inserted code above them) -> the CUDA dispatch and
  the Intel/generic builds take the old branches. `SAGUARO_IK2_RDNA_PF=0` -> `rp_run` false
  (ik2_rdna_pf.inc:262) and `experts_rdna_tile_rows` returns 32 (`:281`) -> the pre-bl47 tile
  construction; `PF=1` keeps 32-row tiles on the pf kernel; `PF=3` forces 64 (a measurement).
  `SAGUARO_IK2_RDNA_AT=0` -> the one-head kernel; only rb 1/2/3/6 implemented, anything else falls back
  (ik2_rdna_at.inc:206-212). `IQ_ROWS=0` / `RG=0` -> the generic kernels. `WIN_PROF` inert by default
  (`g_wprof` off at ik2_main.cu:7589, `wp_lap` returns at :7593, the graph condition at :8060 behaves as
  before when off). `SAGUARO_IK2_RDNA_IQ=0` restores the dense-only gate (ik2_rdna.inc:564-570). The CUDA
  build excludes every .inc (the includes sit under MAYA_USE_HIP); the CUDA-compiled additions are the
  helpers, the .cuh declarations and the WIN_PROF/tile-row code (inside the existing MAYA_USE_HIP blocks)
  - plus the H1 decode restore, which is the accepted engine-side change N-d.
- **CUDA sm_75 build (the plan's gate), re-run here at HEAD:** forced full recompile of ik2_kernels.cu +
  `nice -n 19 ninja -j 8 ik2_kernels saguaro-ik2` in scratch/build-cuda-sm75 - rc 0, `libik2_kernels.a`
  and `saguaro-ik2` link, four pre-existing unused-symbol warnings only (scratch/r2-h1-recheck.log). The
  earlier incremental pass in the same dir also relinked clean.
- **Locks / threads / stdout.** The fix commits add no locks, no threads, no globals, no I/O. The branch's
  new globals (g_rp_set/g_rp_tr, g_rq_on, g_ra_set, g_wprof/g_wp*) are touched only from the engine's
  single block/prefill path (the first review's reading, unchanged); the WIN_PROF summary is one stderr
  `fprintf` per line every 25 windows (ik2_main.cu:8081-8086) - no interleaving.
- **Generated files.** serve/qfn_engine.py untouched (serve/ absent from the diff), as the report states.
- **Paths / secrets.** No absolute path or secret in the code diff (grep over src/ tests/ CMakeLists.txt
  docs/ of the whole diff: clean); /opt/rocm and the placeholder llama.cpp dir appear only in the
  REPORT/FIX-REPORT card-batch commands for the manager's host - deliberate documentation, not code.
- **Tests really exercise the change.** The three test files compare each new kernel against a reference
  that predates the branch (pf: the old `experts_rdna_kernel`; at: the one-head
  `attn_flash_rdna_kernel`, plus a non-vacuity gate at tests/ik2_rdna_at_test.cu:192; iq: the generic
  kernels - a valid reference only after H1, which is why H1 was the blocker). The CMake targets sit under
  `if(_ik2_hip)` with `add_test` + `TIMEOUT 900` (CMakeLists.txt:1388-1406) and are not in a CUDA build.
- **Commit hygiene.** The three fix commits carry no attribution trailers (verified with git show); one
  commit per finding, each message naming the finding and its reach; the PLAN file stays uncommitted
  (untracked); REVIEW-RESULT.md / FIX-REPORT.md follow the house force-add convention for the task's own
  report files.

## Tests run here (CPU-only, one at a time)

- The plan's CUDA sm_75 build gate at HEAD: forced full recompile of ik2_kernels.cu + link of
  libik2_kernels.a and saguaro-ik2 - rc 0 (above).
- The plan's HIP build and the three tests compiling cannot run on this host (no ROCm/hipcc - the report
  and FIX-REPORT say the same); the coder's standalone nvcc compiles of the three test files stand as
  their claim, and H1's changed file is covered by the recompile above.
- No pytest module: the plan names none. No GPU binary of any kind was run; nothing outside the worktree
  touched; temp files under scratch/ only (r2-h1.diff, r2-h1-recheck.log).

## GPU tests left to the manager (the plan's card batch, with this review's corrections)

1. The HIP gfx1201 build of ik2_kernels + saguaro-ik2 + the three test targets (REPORT:120-126) - the
   first real compile of the four .inc files, the three tests and the H1-restored decode in this tree.
2. `ik2_rdna_iq_test` on the card - with the generic reference restored it should now pass (expected line
   REPORT:132); do not read a red run as a kernel bug without checking the reference first
   (FIX-REPORT:241-243).
3. `ik2_rdna_pf_test` and `ik2_rdna_at_test` on the card (expected lines REPORT:133-134); the pf run is
   also N-a's fault check (the unaligned 16-byte reads at odd addresses) - a fault there is a real finding.
4. The engine A/B - 8K / 32K read tok/s on vs =0, greedy 256 identical, else KL (REPORT:144-160); for an
   IQ-type model (Small) add `SAGUARO_IK2_RDNA_IQ=0` to the off arm and the matching kl.py arm (L-b; the
   corrected command is FIX-REPORT:125-132). For Mini (NVFP4) the report's arms stand.
5. `ik2_kernels_test` on CUDA - its IQ window section should now pass for IQ1_S / IQ2_XXS (H1) but may
   still fail for IQ2_XS / IQ1_M, pre-existing (L-a); not a bl47 regression.
6. The real HIP syntax check on a ROCm host (REPORT:163-168) and the optional WIN_PROF / timing runs
   (REPORT:136-143: SAGUARO_IK2_RQ_TIME / RP_TIME / RP_SHAPE / RP_DENSE / RA_TIME, SAGUARO_IK2_WIN_PROF).