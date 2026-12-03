# REPORT-u90b-ik2-port (1.2.9): upstream v1.1.89/90's Inkling 2 Mini engine changes re-ported onto our ik2 (2026-12-02)

Base: the u90-merge branch, where `src/ik2/ik2_main.cu`, `src/ik2/ik2_kernels.cu` and
`tests/ik2_kernels_test.cu` were held at our state ("Held at dev's state", REPORT-u90-merge.md).
This branch re-ports the eight held features, one commit per feature, each built (CUDA, sm_75, CUDA 13.1 -
compile only) and each covered by a CPU test or a ported GPU test where the logic is testable.
**No GPU was run for anything**: GPU targets were built, CPU tests were run with `CUDA_VISIBLE_DEVICES=""`,
and every GPU test is listed below for the manager.

## The commits

| Commit | Upstream | What |
|---|---|---|
| `9004a08a9` | `e1a67ab18` + `a54b4bf61` | IK2_RECENT: kept staging slots on our offload path (`SAGUARO_IK2_RECENT`, `_RECENT_PCT`), read in place by prompts, ring slots, `off_keep_sync` before the KV lending check |
| `ea2daa4d0` | `392dd473b` | the VRAM rework: one allocation a visit's K / V (FP16 copies only where cuBLAS reads them), one allocation a planar matrix, `SAGUARO_IK2_VRAM_TRACE` |
| `680680a5f` | `9f83b529e` | the lane follow-through: `SAGUARO_IK2_LANE_ROWS`, NUMA placement for every lane format, calibration timings on a thread |
| `0744af6a3` | `95f7398b1` (minus the estimate) + `dba65b425` | IK2_WLEND: work-buffer lending, the `SAGUARO_IK2_HEADROOM_MB` block, `SAGUARO_IK2_WLEND_CHECK`, `SAGUARO_IK2_HOT_POOL` / `_HOT_PRIOR` |
| `fbd5fd123` | `95f7398b1` (the estimate part) | IK2_KEEP_EST: the decode mode counts the kept experts' share; tier-header parameter already from the merge; new tier-test checks |
| `51da5c7a0` | `c9f556014` + `fc8b16766` | Windows pin-budget tier planning: `win_pin_budget` / `win_keep_fits` (DXGI, no pin tried), `ExpertCache::cache_min` (#1378), refused staging / lending end the feature, not the start |
| `b790f9723` | `b8182120a` | Intel hfetch: a token's misses copied by the host beside the experts in VRAM, the look-ahead's list in line (all inside `MAYA_USE_SYCL` guards; `k::off_fetch_split` already from the merge) |
| `fe5f32d48` | `ca6337556` (the format work) | Q2_0 / MXFP4 read paths: `e8m0_half` / `fp4_code` / `q2_dot4` / `decode_value_q2_fp4`, the F32 decode kernel of their own, block tables, and the test cases |
| `b3a8754ba` | - | `docs/SETTINGS.md`: this tree's default columns (the three flips opt-in) + the `SAGUARO_IK2_TIER_CACHE_MIN` row |

Order note: the plan lists the features in one order; the commits go in upstream's topological order
(RECENT before WLEND before KEEP_EST, which build on each other in `ik2_main.cu`) so each commit compiles
on its own. Nothing from the plan is left out; the per-type kernel split (714c47067) has no counterpart in
this tree - see the deltas.

## What each step changed

- **RECENT** (`ik2_main.cu`): `OffState` keep/ring fields; `run_prefill_moe` kept-slot in-place reads +
  `issue_keep` / `issue_ring`; kept slots skip KV lending's `lend_grow`; sizing block before the tier
  (`SAGUARO_IK2_RECENT=1` or `N` slots; the auto-on line not taken, see deltas). Opt-in only so far.
- **VRAM rework** (`ik2_main.cu`): `dalloc(n, __builtin_LINE())` + the trace knob; the planar Q8_0 split
  of one buffer; a visit's K and V FP16 copies allocated only when the fused flash path does not read
  them; merged per-visit `kc/vc` allocations. Our elastic K/V VMM path untouched.
- **Lane follow-through** (`ik2_main.cu`): `SAGUARO_IK2_LANE_ROWS=avx2/scalar` through
  `ik2::lane::rows_force`, NUMA for every lane format, timings through one thread.
- **WLEND** (`ik2_main.cu`): the `WorkLend` machinery (regions = each work buffer's rows past the first
  128, slots, the headroom block, `wl_token` / `wl_back` hooks in the token, block, forward and prefill
  paths, the summary line); HOT_POOL in `hot_round` / `hot_init` / `hot_do`.
- **KEEP_EST** (`ik2_main.cu`, `tests/ik2_tier_test.cpp`): `g_keep_f` beside the calibration
  (`.keep` file, key `lane_calib_key`), measured from the bus-fetch run's `OffCount` after 256 tokens'
  picks, written when it moves 5%; `one_gpu_mode`'s mode-A time takes the factor (same arithmetic as
  `ik2::tier::lane_estimate`'s `keep` parameter, which the merge already carried).
- **Windows pin budget** (`ik2_main.cu`): `#if defined(_WIN32) && !defined(MAYA_USE_HIP)` - the pinning
  budget read through DXGI by the adapter's LUID; where the tier's unpinned experts pass what is left,
  `cache_min` plans the pools with the cache path's least from the start; recent staging reallocated
  bigger before the old is let go; the lending stream refused ends lending in one line.
- **hfetch** (`ik2_main.cu`, guarded): the plan's two lists, host copies on a queue of their own, the
  look-ahead's copies in line (`SAGUARO_IK2_HFETCH`, `SAGUARO_IK2_AHEAD_HOST`).
- **Q2_0 / MXFP4** (`ik2_kernels.cu`, `tests/ik2_kernels_test.cu`): ggml's two dequantizations bit for
  bit, out of line behind `decode_value` (this tree's cold-type pattern), block tables, `decode_f32` /
  `decode_host`, and the test cases appended at the lists' ends so the older checks draw the same values.

## Default-OFF flips, for the manager's card A/B (T4 / P40 / 9070 XT)

Upstream switches these on by itself; here they are opt-in until the cards answer. One run per card per
row, same prompts, then the flip:

| Feature | Upstream's default | Here now | Ask the cards |
|---|---|---|---|
| `SAGUARO_IK2_RECENT` | auto-on: Linux + NVIDIA mode A (a looped model, from the second start); Windows where the pin budget fits | `SAGUARO_IK2_RECENT=1` opt-in | the +8 to +13% decode claim on T4 / P40 mode A; the auto-on (and its `mode_pred` rule) lands after |
| `SAGUARO_IK2_WLEND` | auto-on in mode A (Linux + NVIDIA and Windows) | `SAGUARO_IK2_WLEND=1` opt-in | prompts as fast, decode +8 to +10% on T4 / P40; the 9070 XT by `=1` (AMD stays a setting upstream too) |
| `SAGUARO_IK2_KEEP_EST` | on by default (Linux + NVIDIA) | `SAGUARO_IK2_KEEP_EST=1` (needs `RECENT=1` here) | the mode choice after one measured start: a PC that picks lane parity by the old figures should take mode A |
| Windows RECENT / WLEND auto-on with `win_keep_fits` | on | not wired (`win_keep_fits` ready) | only after the Linux flips answer |

## Tests run (no GPU)

- `ik2_tier_test` (now with the keep-factor checks: the arithmetic and a decision that flips by it),
  `ik2_plan_test`, `ik2_cpu_test`: all green after every step and at the end.
- Builds: `saguaro-ik2`, `ik2_kernels` + all test targets green (CUDA 13.1, sm_75, tests ON).
- Gates: `tools/check_pre75.py` exit 0; `tools/check_hip_compat.py` exit 0;
  `tools/config_names.py --check` exit 0; tools suite (`-m unittest discover -s tools`) 1657 tests,
  OK, 84 skipped. (One environmental note: with the session's empty `CUDA_VISIBLE_DEVICES` exported,
  `test_maya_metal.test_server_environment_for_metal` fails on the inherited environment; in a clean
  environment the suite is green. Not a code failure.)

## GPU tests owed to the manager

- `ik2_kernels_test` - the ported Q2_0 / MXFP4 cases (decode vs `decode_host`, the ggml reference, the
  experts matrix through `Q2_0` and mixed `IQ3_XXS / MXFP4`, `Q2_0 / MXFP4 / NVFP4`, the matrix-rows
  cases) on one card of each family.
- `ik2_off_test` (unchanged this branch) - regression for the offload path the RECENT / WLEND hunks sit in.
- Engine smokes: a looped Mini start with the offload path, then the three knobs at `=1` and
  `SAGUARO_IK2_WLEND_CHECK=1` - the check line must read `0 differ`; `SAGUARO_IK2_HEADROOM_MB` and
  `SAGUARO_IK2_HOT_POOL=1` with `SAGUARO_IK2_HOT=1` as the tests upstream called them; the
  `work lending:` / `keep estimate:` summary lines appear.
- Intel/SYCL build + hfetch once the SYCL engine lands (all of it is guarded and dead until then).

## Deltas from upstream and open questions

1. **The three default flips are held** (table above) - the plan's rule, listed for the card A/B.
2. **RECENT auto-on has no landing spot yet**: upstream decides at the pre-init tier guess
   (`mode_pred`), this tree decides the decode mode after `EC.init` in `one_gpu_mode()`. The auto-on
   line was not faked; it should be added where the mode is known once the A/B says on.
3. **WLEND's gate adds `!g_off_dynamic`** (this tree's dynamic GPU cache moves the tier behind `EC.loc`
   and plans its own copies; upstream has no such variant and no `g_off_measure` here to reuse).
4. **KEEP_EST needs the kept slots on** (`g_offs.keep`) where upstream keys off its auto-on; with
   both knobs opt-in the kept slots are the honest condition.
5. **The per-type kernel split (714c47067) has no counterpart**: its `QF` templates guard a
   `sub32_type()` switch this tree does not have (IQ experts go through the compile-time `IqFast`
   tables). The Q2_0 / MXFP4 decode is out of line instead, which is this tree's way of keeping the
   row-dot kernels' registers. Say if the split should wait for the kernels file to grow a shared switch.
6. **The MAYA_LAUNCH conversion of `ik2_kernels.cu` (ca6337556) was deferred**: 1000+ lines of macro
   churn in a file this tree keeps its own launch style for, dead until the SYCL engine. The SYCL-only
   XE kernels and their tests (`test_xe_q8` / `test_xe_attn`) were not ported for the same reason.
7. **Windows code is compiled-not-run here** (no Windows card in reach): pin-budget reads, `cache_min`,
   the refused-not-fatal paths follow upstream text; `win_keep_fits` stands ready unused until the
   Windows flip. `picks_share`'s `least()` probe (c9f556014) has no counterpart in this tree's plan.
8. **hfetch's Windows-on default is kept** (it is `MAYA_USE_SYCL`-only, so nothing NVIDIA / AMD changes);
   on Linux it is `SAGUARO_IK2_HFETCH=1`, exactly upstream's Linux rule.
