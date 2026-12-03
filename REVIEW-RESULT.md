# Review u90b-ik2-port (local agent, no GPU) - MERGE-WITH-NITS

Verdict: **MERGE-WITH-NITS**. The eight ported features are faithful to upstream v1.1.89/90
(`git diff v1.1.88 v1.1.90 -- src/ik2/` compared hunk by hunk); with every new knob off the code paths
are unchanged; no correctness bug found. One gate/doc mismatch (finding 1) should be decided before the
manager's fleet A/B, because the combination it permits is exactly the one the new docs forbid.

Reviewed: `git diff 976543f2f..HEAD` - 10 commits, 6 files (`src/ik2/ik2_main.cu`,
`src/ik2/ik2_kernels.cu`, `tests/ik2_kernels_test.cu`, `tests/ik2_tier_test.cpp`, `docs/SETTINGS.md`,
REPORT added). Nothing under `serve/` or `engines/` is touched, so the generated
`serve/qfn_engine.py` question does not arise (no `engines/qfn/serve/server.py` change to extract).
No paths outside the repo, no secrets (the keep factor rides the existing lane-calibration file,
`~/.maya/ik2-offload-calib.txt.keep`, src/ik2/ik2_main.cu:6857-6884).

## Medium

1. **RECENT's gate does not exclude the dynamic GPU cache, but its docs row says it does.**
   The sizing block's gate is `g_off_want && d == 0 && !g_offs.stage.empty() && !g_two.want && !dual()
   && !g_kv_streaming && !g_off_draft && !M.V.empty()` (src/ik2/ik2_main.cu:13387-13388) - no
   `!g_off_dynamic` - yet docs/SETTINGS.md:265 tells the fleet RECENT is "not with the dynamic GPU
   cache". The branch's own sibling gates do exclude it: `wl_init` (ik2_main.cu:6545) and `hfetch_want`
   (ik2_main.cu:4125), and REPORT delta 3 gives the reason ("this tree's dynamic GPU cache moves the
   tier behind `EC.loc` and plans its own copies"). Upstream's dropped term was `g_off_measure`
   (v1.1.90 ik2_main.cu:2332) - a drafting-measure variant, not this tree's dynamic cache - so nothing
   upstream forces the exclusion; the mismatch is this branch's own. It matters because the dynamic
   cache is ON by default for one-GPU offload (ik2_main.cu:12004): the planned T4/P40 run
   `SAGUARO_IK2_RECENT=1` will exercise keep slots on top of the dynamic cache, contrary to the doc
   row (and no card smoke was listed for that pair). Fix by adding `!g_off_dynamic` to the gate (the
   WLEND way), or state in the report which is meant and smoke-test the pair; do not leave doc and
   code disagreeing for the A/B.

## Low

2. **"Windows code is compiled-not-run here" (REPORT "Deltas" 7) overstates: it is not compiled
   at all in this tree.** Every Windows hunk sits under `#if defined(_WIN32) && !defined(MAYA_USE_HIP)`
   (ik2_main.cu:66-68 dxgi include, 761 `win_pin_budget`, 800 `win_keep_fits`, 6580-6593 wl_init
   refused-stream, 13336-13363 `cache_min` planning, 13410-13427 staging make-before-break, 13846-13850
   keep-off note); this worktree builds Linux CUDA/HIP only and has no MSVC cross-compile, and the
   Python gates read the text but do not compile `_WIN32` passes (`check_hip_compat` evaluates only
   the HIP-device `#if` chain; `check_pre75` covers sm_61). The hunks are text-identical to upstream,
   so the risk is small - but the compile check belongs to the manager's Windows CI, and the REPORT
   line should say "not compiled here". `win_keep_fits` standing unused (`[[maybe_unused]]`, :800)
   is expected per delta 7.

3. **REPORT step-1 line "off_keep_sync before the KV lending check" has the order backwards.**
   Both prompt entries call `lend_check` first and `off_keep_sync` after: forward() ik2_main.cu:9459 vs
   :9473; forward_prefill_sup() :10235 vs :10238. So `lend_grow`'s kept-expert exclusion (:6453)
   consults the previous pass's host snapshot of the keep tags (`keep_dirty` is set by every token at
   :6522). Bounded consequence: an expert the tokens just kept in staging may also be given a lend slot
   (double copy, same bytes, the table keeps one - no wrong answers), and prefill keep-hits then use the
   refreshed `keep_loc`. Upstream orders it the same way (its `forward_prefill_sup` hunk), so the port
   is faithful; the report sentence is wrong, not the code.

4. **The NUMA-placement default flip landed default-ON and is not in the held-flips table.**
   `lane_numa_wanted` now returns `lane_formats(M)` (ik2_main.cu:6889-6892) where the base placed only
   IQ-format models by default. It is upstream 9f83b529e's rule, but the plan says upstream's default
   flips go in default-OFF first and get listed for the manager's A/B; this one is neither. Results
   are byte-identical (placement only), but the lane-calibration key gains a `|numaN` suffix (:6919),
   so two-socket PCs re-time their lane on the first start after the upgrade - worth one line in the
   REPORT's flips table (or an `SAGUARO_IK2_LANE_NUMA=0` default for the A/B).

5. **The ggml references in the new kernel tests are transcriptions of the ported formula, not
   independent sources.** `ggml_q2_0` / `ggml_mxfp4` (tests/ik2_kernels_test.cu:747-763)
   mirror the kernel's own bit arithmetic (the MXFP4 `e < 2` denormal bits are copied verbatim from
   `e8m0_half`, ik2_kernels.cu:2927), so a shared transcription error would pass. Same pattern as
   the tree's existing IQ references; flagging, not blocking. The Q2_0 `(code-1)*d` and MXFP4 e8m0
   times twice-the-value decode match ggml's block layout (18/64 and 17/32, ik2_kernels.cu:2941-2962,
   8601, 8609) by inspection.

6. **Plan items with deliberate deviations - manager sign-off.** The per-type kernel split
   (714c47067) was not ported (REPORT delta 5 argues this tree has no shared `sub32_type()` switch;
   the out-of-line `q2f4_decode_value`, ik2_kernels.cu:2967-2976, 9489, 9498, is this tree's register
   pattern - sound, but it is a plan item answered with a "say if" question). And RECENT/WLEND/HR have
   no CPU test of their host state machines (the plan asks for "a CPU test where the logic is
   testable"; upstream ships none for these either - `ik2_tier_test` covers only the keep-factor
   arithmetic, and the state machines ride the `SAGUARO_IK2_WLEND_CHECK` engine smokes below).
   The MAYA_LAUNCH/XE deferral (delta 6) is consistent with the SYCL guard.

## Info / verified clean

- **OFF-path unchanged.** RECENT off: `ring_n == st.n` makes the ring rewrite identical - same
  `% ring_n` modulus (:3419), same issue count and order as the old `min(n_miss, st.n)` (:3493,
  :3508), same `st.tag` memset spans (:3488, :3511), and the in-place keep read is inert at :3264.
  HOT_POOL inert without the knob (:11167; the non-pool branch keeps the old per-layer order, and
  `touched[cd/E]` at :11128 is a no-op when plans are layer-local). The dropped upstream
  `g_off_measure` terms have no counterpart to drop. `!no_min` (ik2_main.cu:1566) reduces to the old
  `!tier_only` while `cache_min` stays false (only the `_WIN32` block sets it, :13353).
  hfetch/ahead-host live only inside `#ifdef MAYA_USE_SYCL`; VRAM_TRACE costs a static getenv.
- **Merged allocations are layout-only.** `upload_planar` puts `q8d` inside the `q8` allocation at a
  64-byte offset (:853-856); a visit's K/V are one allocation (:12490-12499). No code cudaFrees
  `q8d`/`vc8`/`vc` individually (checked every `cudaFree` in ik2_main.cu); the VMM/elastic K/V branch
  is untouched; reads overrunning a region land inside the same allocation. The on-demand
  `W.kv_k16` fallback (:2921-2923) covers exactly the flash/RELB combinations the load stopped
  allocating for (`kv_tmp_cap` is still set unconditionally at :12993).
- **Locks.** No new mutex. The keep-measure block runs in `next_line` while holding `in_m`
  (:14947-14960) but no lock is nested (the hot block unlocks at :14964 and re-locks at :14969; the
  stdin reader holds `in_m` only to push, :14938). `lane_time_experts` (:6942) spawns and joins
  inline at load, before any token.
- **Threads/stdout.** Every new stdout line is at load time and `fflush`ed (`work lending:`,
  `keep estimate:`, hfetch, recent-experts, NOTE lines); the mid-request `headroom:` lines go to
  stderr (:6690, :6715, :6730) from the decode thread; the exit summary is one line (:16569).
- **Tests exercise the change.** `ik2_tier_test.cpp:216-225` checks the keep factor's arithmetic and
  a lane decision that flips by it; the engine applies the same formula (ik2_main.cu:13979).
  `ik2_kernels_test.cu` adds Q2_0/MXFP4 to decode-vs-`decode_host`, the ggml reference, the experts
  matrix (Q2_0; IQ3_XXS/MXFP4; Q2_0/MXFP4/NVFP4) and `mv_blocks`, appended after the existing cases
  so older draws are unchanged.

## Run here (CPU only)

- `ik2_tier_test` - ok. `ik2_plan_test` - ok. `ik2_cpu_test` (+ `ik2_cpu.cpp`) - all passed.
- `tools/check_pre75.py` exit 0; `tools/check_hip_compat.py` exit 0 (its `<string>:1: SyntaxWarning`
  predates this branch - reproduced on a checkout of 976543f2f); `tools/config_names.py --check` exit 0.
- `python -m unittest discover -s tools`: 1657 tests, 1 failure -
  `test_maya_metal.test_server_environment_for_metal`, because this session exports
  `CUDA_VISIBLE_DEVICES=""`; with the three `*_VISIBLE_DEVICES` vars unset the module is green
  (26 ok). Matches the REPORT's environmental note; not a code failure.
- No CUDA toolkit on PATH in this session (and probing toolchains outside the worktree is out of
  scope here), so the per-commit "built sm_75" claim could not be re-verified; treat as manager-side.

## GPU tests left to the manager (all from the REPORT, endorsed)

- `ik2_kernels_test` - the new Q2_0/MXFP4 cases - one card per family.
- `ik2_off_test` - regression for the offload path the RECENT/WLEND hunks sit in.
- Engine smokes: looped Mini on the offload path; then `SAGUARO_IK2_RECENT=1` (decide finding 1
  first: pair with `SAGUARO_IK2_OFF_DYNAMIC=0` or gate it), `SAGUARO_IK2_WLEND=1` with
  `SAGUARO_IK2_WLEND_CHECK=1` (must read `0 differ`), `SAGUARO_IK2_HEADROOM_MB` with
  `SAGUARO_IK2_HOT=1 SAGUARO_IK2_HOT_POOL=1`, `SAGUARO_IK2_KEEP_EST=1` (needs RECENT) - the
  `work lending:` / `keep estimate:` summary lines must appear; plus the held-flips A/B on
  T4 / P40 / 9070 XT. Windows: `SAGUARO_IK2_TIER_CACHE_MIN` / `win_pin_budget` paths on a real
  Windows card (they are not even compiled in Linux builds). SYCL build + hfetch when the SYCL engine
  lands (all of it guarded and dead until then).
