# REVIEW-RESULT bl47 - ik2 AMD prompt kernels (diff 52b91c6c8..HEAD vs PLAN/REPORT-bl47-ik2-amd-prompt-kernels.md)

**Verdict: FIX-FIRST** - one blocking finding: the branch's new `ik2_rdna_iq_test` compares the rq/rg kernels
against generic kernels that in **this** tree decode IQ1_S / IQ2_XXS as zero, so the test cannot pass on a card
as written, the plan's card batch (the branch's verification) is blocked at its step 2, and the token/window
IQ kernels' "the generic kernels' rows to the bit" claim is false against this tree. The kernels themselves
read sound (they faithfully reproduce the generic decode this tree had at 1b0946ef4, before merge 8e8a9178d
dropped the IQ cases); the fix belongs on the test's reference side. Everything else below is LOW/NIT.

Scope: the five code commits 7aff491fb, 810660de0, 800c4dc8f, cd834df12, 124fb3063 plus the report commit
c79be165a (2635 insertions over 13 files + the REPORT). Read-only review; nothing but this file written.

## HIGH

**H1 - `tests/ik2_rdna_iq_test.cu`'s reference does not decode IQ1_S / IQ2_XXS in this tree; the test fails on
every card, and the equivalence the prerequisite commits are built on does not hold here.**

- The test's "old" side runs the generic kernels with the rq/rg hooks off
  (`tests/ik2_rdna_iq_test.cu:186-189`, `:209-216`, `:238-247`: `experts_rdna_iq_set(0)` then
  `experts_gate_up_swiglu` / `experts_down` / `experts_gate_up_swiglu_mem` / `experts_down_mem` /
  `experts_gate_up_swiglu_g` / `experts_down_g`), and the "new" side the same entry points with the hooks on.
- In this tree those generic kernels return **zero** rows for IQ1_S (19) / IQ2_XXS (16): `row_dot_2`
  (`src/ik2/ik2_kernels.cu:3546`) has no branch for them (its branches: NVFP4, Q8_0, Q6_K, Q5_K, Q4_K, Q5_0,
  IQ4_NL, IQ3_XXS/IQ4_XS, strata - `:3549-3776`) and falls through to `decode_value` at `:3781` (the same
  happens in `row_dot` `:3537` and `row_dot_multi` `:4580`); `decode_value` (`:2986-3088`) has no case for
  these types and returns `0.0f` (`:3087`). So h_old / y_old are all-zero while the rq/rg kernels decode real
  values from the test's random blocks -> every one of the 8 type combos reports differences and the test
  exits 1 (`:305-306`); the report's expected line ("ik2_rdna_iq_test: every row the generic kernels' bits",
  REPORT:132) is unreachable, and the ctest target the branch registers (CMakeLists.txt:1389-1393) would fail.
- Root cause, pre-existing: the decode cases existed at 38f1b77fd (decode_value's IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M
  at :3015/:3027/:3067/:3078, row_dot's sub-block branches at :3284/:3297/:3311) and merge **8e8a9178d** (u85,
  an ancestor of this branch's base 52b91c6c8 - 0 occurrences of `type == kIQ2_XXS` at the base) dropped them
  from decode_value and row_dot. The port (810660de0) and the test were written against upstream's generic
  kernels, which do decode these types; the claims that ride on it are false for this tree:
  `src/ik2/ik2_rdna_iq.inc:2-4` ("the generic kernels' rows to the bit"), `src/ik2/ik2_rdna_rg.inc:3-11`
  ("The generic group kernels ... every value goes through decode_value on its own" - that decode_value yields
  0.0f here), `docs/SETTINGS.md:288-289`, REPORT:21-26 and the commit messages of 810660de0/800c4dc8f.
- The kernels themselves read sound, so the fix is on the reference side: `rg_val`
  (`src/ik2/ik2_rdna_rg.inc:43-57`) reproduces the dropped decode_value expressions line for line (checked
  against 38f1b77fd:3015-3026/3067-3077: the dl/db/delta forms, the grid index `(q>>8l)&0xFF | ((hh>>3l)&7)<<8`,
  the sign bits `iq_signs8((aux>>7l)&127)`, the block byte layouts 50/66), and `rq_sub`
  (`src/ik2/ik2_rdna_iq.inc:93-137`) mirrors the IqFast arithmetic that was verified on-card against the
  then-generic kernels at 1b0946ef4. Either restore the IQ1_S/IQ2_XXS decode cases (decode_value + row_dot -
  note that also changes the decode_f16/decode_f32 paths and would fix M1 below, so it is an engine-side
  change with its own reach) or re-anchor the test against a valid reference (e.g. the IqFast kernels compiled
  for HIP, or a host-side decode) - and then correct the claims/SETTINGS rows to what is actually compared.
- Behaviour note the report does not state: with the hooks' defaults ON, AMD token/window IQ layers change
  from zero rows (broken) to real values - a de-facto fix, but REPORT's open question 4 covers only the
  prompt path; and with `SAGUARO_IK2_RDNA_IQ_ROWS=0` the "off" state restores the zero rows, not a working
  decode (byte-identical to pre-bl47, which is what the review bar asks, but worth saying).

## MEDIUM (pre-existing; corroborates H1 - not bl47's)

**M1 - `tests/ik2_kernels_test.cu`'s IQ window section should fail on CUDA at HEAD.** `test_window_exact`
(`:2786`, called at `:3649`/`:3700` for sm_70+) compares the window kernels (generic -> zero for IQ, per H1's
dispatch reading) against the one-token kernels (IQ2_XXS/IQ2_XS gate/up through `launch_iq_gu` -> IqFast ->
real values at C=2304, which satisfies `iq_fast_fits`; all four IQ downs through `launch_iq_down`) for
IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M at `:2848-3053`, with the unconditional `expect_true(name, h_same && y_same)` at
`:3053`. Pre-existing since 8e8a9178d; not run here (needs a GPU). Recorded because it corroborates H1's root
cause, because the manager should not mistake an `ik2_kernels_test` IQ failure for a bl47 regression, and
because whether any shipping model path (Inkling 2 Small is the IQ model; Mini is NVFP4) currently reaches a
zero decode on CUDA/AMD is worth a separate look.

## LOW

**L1 - `SAGUARO_IK2_RDNA_IQ` is undocumented.** The new switch at `src/ik2/ik2_rdna.inc:564` (added by
7aff491fb; 0 occurrences at the base) gates whether `experts_rdna_available` accepts IQ types at all - i.e.
whether AMD IQ prompt layers take the RDNA expert path (REPORT's open question 4, an intentional AMD-only
behaviour change). It has no `docs/SETTINGS.md` row among the six added (`:285-290` cover PF / PF_Q / AT /
IQ_ROWS / RG / WIN_PROF) and appears nowhere in docs/; the plan asks for SETTINGS.md rows for the switches.

**L2 - the report's rdna-off A/B arm is not fully off for IQ-type models.** REPORT:149-151 sets
`SAGUARO_IK2_RDNA_PF=0 AT=0 IQ_ROWS=0` but not `SAGUARO_IK2_RDNA_IQ=0`; with the new gate
(`ik2_rdna.inc:568-570`, on by default) IQ prompt layers still take the branch's new RDNA IQ decode (old
kernel) in that arm, so for an IQ model (Small) "rdna-off is the pre-bl47 AMD behaviour ... or none for IQ
types" (REPORT:152-153) does not hold. No effect on the named model (Inkling 2 Mini is NVFP4 -
`tests/ik2_rdna_pf_test.cu:204/:214`); add `SAGUARO_IK2_RDNA_IQ=0` to the off arm (and the kl.py arms,
REPORT:157-160) if Small is ever the A/B model.

**L3 - the `SAGUARO_IK2_RDNA_AT` row overstates the multi-head shapes.** `docs/SETTINGS.md:287` says
"10 + n: n heads of a K / V head a block"; only n in {2, 3, 6} (modes 12/13/16) are implemented -
`attn_flash_rdna_g`'s switch (`src/ik2/ik2_rdna_at.inc:206-212`) returns false for any other rb and silently
falls back to the one-head kernel. The REPORT's wording (REPORT:48-49: "12 / 13 / 16: 2 / 3 / 6 heads a
block") is accurate.

## NITS

**N1 - `kRdnaF16Rows` is dead in this branch.** Declared `src/ik2/ik2_kernels.cuh:150` ("the tests'
reference") with launch cases (`ik2_rdna.inc:584`, `ik2_rdna_pf.inc:244`), but no test uses it - the
FP16-rows test that used it was among f5ced7d03's unported "tests' 302 lines" (REPORT:17-18). Harmless; the
comment overstates.

**N2 - the pf test's IQ cases are self-referential.** `tests/ik2_rdna_pf_test.cu:162-197` compares the pf
kernel (rp_store_blk) against the old `experts_rdna_kernel`'s IQ decode (rm_store_w) - both added by this
branch (7aff491fb); the tree has no independent anchor for the RDNA IQ decode (the generic path decodes zero
per H1; `decode_f16_iq_kernel` covers only IQ3_XXS/IQ4_XS, `ik2_kernels.cu:6007-6046`). The NVFP4/Q8_0 cases
are anchored (the old kernel predates the branch and was verified before). The printed "the old kernel: %.1f%%
of h nonzero" sanity line (`:180-181`) is not asserted. If both new decodes share a common-mode error the test
passes while the engine is wrong - H1's fix (a valid reference) or an upstream cross-check closes this.

**N3 - `rp_load_blk`'s 16-byte unaligned reads.** `src/ik2/ik2_rdna_pf.inc:34-38` memcpy's 16 bytes at any
address (rows sit at any alignment - the test puts experts at odd addresses, `ik2_rdna_pf_test.cu:87/:96`);
`ld4u`'s comment (`ik2_kernels.cu:3167`) claims gfx10+ "read a word wherever it lies", which is about 32-bit
words - whether a 128-bit load is safe unaligned on gfx1201 is not established in-tree. The on-card pf test
would catch a fault; recorded only.

**N4 - four new unused-function warnings in the CUDA build** (`ld4u`/`ld2u`/`iq2xxs_grid_at`/`iq2xs_grid_at`,
`ik2_kernels.cu:2926-2940`/`:3166-3184`; only the HIP-only .inc files use them) - disclosed at REPORT:90-93
and REPORT:189-191, left as upstream wrote them; the file already carries the same kind. Acceptable.

## Checks that passed

- **Feature OFF / byte-identical paths.** All six dispatch hooks stand under `#ifdef MAYA_USE_HIP`
  (`ik2_kernels.cu:8712`, `:8798`, `:8855`, `:8899`, `:9840`, `:9855`) -> the CUDA dispatch is untouched and
  the Intel/generic builds take the old branches. `SAGUARO_IK2_RDNA_PF=0` -> `rp_run` false
  (`ik2_rdna_pf.inc:262`) -> the old kernel, and `experts_rdna_tile_rows` returns 32 (`:281`) -> the tile
  construction is the pre-bl47 one; `SAGUARO_IK2_RDNA_PF=1` keeps 32-row tiles on the pf kernel.
  `SAGUARO_IK2_RDNA_AT=0` -> `attn_flash_rdna_g` false (`ik2_rdna_at.inc:201`) -> the one-head kernel
  (`ik2_rdna.inc:489-495` falls through). `IQ_ROWS=0` / `RG=0` -> `rq_on`/`rg_on` false
  (`ik2_rdna_iq.inc:404-411`, `ik2_rdna_rg.inc:224-227`) -> the generic kernels. The ik2_main.cu WIN_PROF code
  is inert by default (`g_wprof` off -> `wp_lap` returns at `ik2_main.cu:7593`; the graph condition at `:8060`
  behaves as before when off). `SAGUARO_IK2_RDNA_IQ=0` restores the old dense-only `experts_rdna_available`
  gate (`ik2_rdna.inc:564-570`). The CUDA build excludes every .inc (the includes sit under MAYA_USE_HIP,
  `ik2_kernels.cu:7795-7797`); the only CUDA-compiled additions are the four unused helpers (N4), the .cuh
  declarations, and the WIN_PROF/tile-row code - the tile-row hunks are inside the existing MAYA_USE_HIP
  blocks (`ik2_main.cu:3452`, `:3540`).
- **CUDA sm_75 build (the plan's gate), re-run here at HEAD:** incremental
  `nice -n 19 ninja -C scratch/build-cuda-sm75 -j 8 ik2_kernels saguaro-ik2` - rc 0, `saguaro-ik2` linked;
  the warnings shown are the file's pre-existing unused-function set (split_lane_* etc.), none from the new
  code in ik2_main.cu. (ik2_kernels.cu was already up to date from the coder's run; its four new warnings are
  N4, disclosed.)
- **Port fidelity against the worktree's own upstream records (scratch/up-*.diff):** `ik2_rdna_iq.inc` is
  upstream d5f94bc20's file modulo the SAGUARO_* renames plus the trailing `#include "ik2_rdna_rg.inc"` (which
  upstream 8e4b419ed adds at the same place); `ik2_rdna_rg.inc` is 8e4b419ed's modulo renames;
  `ik2_rdna_at.inc` is 03657457a's modulo two renames; pf.inc's 4e8ad1025 hunks (rp_mode clamp 3, the PF_Q
  rule, the tile_rows comment) match the port; run_prefill_moe's tile-row hunks match 1f6789d82 verbatim; the
  WIN_PROF graph-bypass hunk matches 4e8ad1025 (renamed); and the pf test's inherited broken printf really
  carried a literal newline upstream (scratch/up_pf_test_v1.cu:292-293) - the port's single-line fix matches
  the report's description. No un-renamed `IK2_*` getenv names in the new code.
- **Kernel arithmetic (read-through, no GPU).** The pf kernel's G=1/G=2, sm (nrows<=16), ng=0/1/2 cases were
  traced against the old `experts_rdna_kernel` (`ik2_rdna.inc:198-283`): the same Xs/Ws values per element,
  the same wmma accumulation order per output, the same SwiGLU expression (`ik2_rdna_pf.inc:212-214` vs
  `ik2_rdna.inc:264-266`); the 16-row shared-group case only moves which wave computes which columns - each
  output element is still one wave's, in its order. The tiles buffers are sized for 32-row tiles
  (`ik2_main.cu:3181`) and 64-row tiles are never more numerous; `g_rp_tr` is set by `experts_rdna_tile_rows`
  immediately before the tile build and the launches, single-threaded. Static shared memory fits (worst case
  G=2 + IQ1_S grid: 35,840 B; the at kernel at RB=6: 43,520 B). The at kernel is the one-head kernel's line
  for line except the bias add - new `__builtin_fmaf(bv[j][i], kLog2e, v)` (`ik2_rdna_at.inc:143`) vs old
  `v += brow[dist] * kLog2e` (`ik2_rdna.inc:421`) - and this tree compiles ik2_kernels.cu with
  `-ffp-contract=on` under HIP (CMakeLists.txt:1371-1374), so the old line contracts to the same FMA; the at
  test pins it on a card either way. The IQ grid/delta/sign expressions in rm_store_w / rp_store_blk / rq_sub /
  rg_val agree with each other and with ggml's table semantics (iq1s_grid_gpu 2048 entries, NGRID_IQ1S=2048,
  third_party/ggml/ggml-common.h:1131/1650; the 8/25/43 grid bytes of IQ2_XXS match rm_lut3's three products).
- **The at test really exercises the change:** its reference is the pre-existing `attn_flash_rdna_kernel`
  (mode 0 -> the hook returns false), it compares every split's partials and the combined output, and it has a
  non-vacuity gate (`tests/ik2_rdna_at_test.cu:192`: 90% of outputs finite and nonzero) - unlike the iq test,
  its baseline is valid.
- **Locks / threads / stdout.** No new locks, no nested acquires, no new threads. The new globals
  (g_rp_set/g_rp_tr, g_rq_on, g_ra_set, g_wprof/g_wp*) are touched only from the engine's single
  block/prefill path - the same single-threaded assumption the existing g_s/g_graph state rides on. The
  WIN_PROF summary is one `fprintf` to stderr per line (`ik2_main.cu:8083-8088`), every 25 windows - no
  interleaving.
- **Generated files.** `serve/qfn_engine.py` is untouched (absent from the diff), as the report states.
- **Paths / secrets.** No absolute paths or secrets in the code diff; the REPORT's card-batch commands name
  /opt/rocm and a placeholder llama.cpp dir for the manager's mortar host - deliberate, not code.
- **CMake.** The three test targets sit under `if(_ik2_hip)` with `add_test` + `TIMEOUT 900`
  (CMakeLists.txt:1388-1406), in the existing ik2 block beside ik2_kernels_test; they are not in a CUDA
  build, as the report says.
- **Commit hygiene.** Five code commits + one report commit, one per plan step / prerequisite, no attribution
  trailers; the REPORT commit (c79be165a) follows the house force-add convention for REPORT-*.md (checked
  across earlier branches' history), the PLAN file stays uncommitted per the plan's rule.

## Tests run here (CPU-only, one at a time)

- The plan's CUDA sm_75 build gate: incremental ninja at HEAD in scratch/build-cuda-sm75 - rc 0 (above).
- The plan's HIP build + the three tests compiling cannot run on this host (no ROCm/hipcc, as the report
  states); the report's standalone nvcc compiles of the three test files stand as the coder's claim.
- No pytest module: the plan names none (the report says the same; tools/test_settings_doc.py is left to the
  manager's taste). No GPU binary of any kind was run.

## GPU tests left to the manager (the report's card batch, with this review's corrections)

1. The HIP gfx1201 build of ik2_kernels + saguaro-ik2 + the three test targets (REPORT:120-126).
2. `ik2_rdna_pf_test` and `ik2_rdna_at_test` on the card - their references are valid; expected lines
   REPORT:133-134. The pf test's IQ cases carry N2 (self-referential) - a green run does not by itself anchor
   the RDNA IQ decode against anything outside the branch.
3. `ik2_rdna_iq_test` - **expected to fail as it stands (H1)**; resolve the reference question first, then
   re-run. Do not read a red run here as a kernel bug.
4. The engine A/B (8K/32K reads, greedy 256 identical, else KL) - for an IQ-type model add
   `SAGUARO_IK2_RDNA_IQ=0` to the off arm (L2); for Mini (NVFP4) the report's arms are fine.
5. `ik2_kernels_test` on CUDA - its IQ window section is expected to fail pre-existing (M1); not a bl47
   regression.
6. The real HIP syntax check on a ROCm host (REPORT:165) and the optional WIN_PROF measurement run.