# HC-FUSE-MAP - every hyper-connection launch on engines/qfn's decode/verify path, and what scoria's rewrites meet here

Step 1 of PLAN-qwen4-hc-fuse.md. Source of the rewrites: thiefyzheng/scoria (MIT, (c) 2026 WeiZheng Huang;
./ref/scoria-LICENSE, design log ./ref/scoria-DESIGN.md "Decode megakernel" + "hc kernels", kernels
./ref/scoria-src_kernels_hc.h, check ./ref/scoria-bench_hc_bench.hip). Idea from scoria. QFN-is-the-reference
rule: every claim below cites the code.

## Geometry (the two shapes one binary runs; core/kernel_geo.hpp:17-25)

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---|---|
| n_embd (N) | 2048 | 2560 |
| hc streams (HC) | 4 | 4 |
| hc*n_embd (D) | 8192 | 10240 |
| hc_lr (LR) | 256 | 320 |
| n_expert (NE) / top-k (K) | 256 / 8 | 512 / 10 |
| layers | 40 | 48 |

The hc weights per half (attention and FFN each have one set): `w_norm` f32 [D] (stored as 1+w, the converter's
doing, kernels/gr.hpp:83), `w_down` bf16 [LR][D], `w_up` bf16 [D][LR], `w_inject` bf16 [HC][D] (null for the
final mixer), and the router's `ffn_gate_inp.weight` bf16 [NE][N] (core/layer.cpp:453). Scoria's model is the
same Qwen4-35B-A3B at the same sizes (scoria-DESIGN.md:111-113: hidden 2048, 4 streams rank 256, 256 experts
top-8), so scoria's per-kernel numbers below transfer directly.

## The default decode/verify path: the fused read is THREE kernels per read

`fused_gr_read_multi` -> `launch_multi` (src/kernels/cuda/fused_gr.cu:1267) per read of up to kFusedGrMaxT = 8
tokens (a wider window's rows run in groups of 8, core/verify.cpp:1673-1707):

1. **norm** - `gr_norm_multi_kernel` (fused_gr.cu:270), grid = T blocks x 256 threads (the split/staged variants
   run `gr_norm_split_kernel` on (T, HC), :1274-1283). With `apply` it folds the PREVIOUS half's `gr_write` in
   on the fly - `R' = R + bo_prev * 2*sigmoid(inj_prev/hc)` (:278-287, the `2*sigmoid` centring per gr.hpp:121-125)
   - then the per-stream RMSNorm (`rs[c] = rsqrtf(s/N + eps)`, :303) and writes `xn` (D floats) and `rs`.
2. **down** - `gr_down_multi_kernel` (:322) or `gr_down_staged_kernel` (:1318-1329), grid = DOWN_BLOCKS+1 blocks
   (LR/8 + 1: 33 for Qwen4, 41 for Flash-Next, :49). One warp per `w_down`/`w_inject` row: `lo[k] =
   silu((w_down[k] . xn)/HC)` with the /HC INSIDE the silu (:371-372), `inject[c]` from the extra block (:369).
3. **up** - `gr_up_multi_kernel` (:383), grid = UPM_BLOCKS = N/16 blocks (128 for Qwen4, :377-378) x 256
   threads: per row (stream c, column d) the gate `w_up[i] . lo` (warp xor tree) and the epilogue
   `mixed[d] = mean_c xn * sigmoid(gate)` in the SAME launch (:439-445), plus the `R_out` update when `apply`
   (:430-433) and, under SAGUARO_QFUSE, the `mixed` q8_1 image (`gr_q8_tail`, :242). The up-kernel family the
   card runs: `gr_up75_kernel` (:458, sm_75/sm120 at T >= 3, `up75_on()` :1218 - bitwise `gr_up_multi_kernel`'s,
   :449-456), `gr_up_q32_kernel` (:558, HIP wave32 with QFUSE, 32 columns a block so it owns a whole q8_1
   group), `gr_up_fast_kernel` (gfx906 / the latency-hidden family, :1346), `gr_up_multi_kernel` otherwise.

Per layer the verify/decode window runs TWO reads (attention half + FFN half, core/verify.cpp:1708 and :2353,
`gr_read_group`): **6 hc kernels per layer**. The writes are folded: the previous half's `gr_write` rides the
next read's norm (`apply`, verify.cpp:1562-1564 `pending`); the writes that are not folded run as
`gr_write` / `gr_write_multi` / `native_gr_post_multi` (verify.cpp:1632-1652, :2759-2775), one launch each,
mostly the final layer's.

**Router** (after the FFN-half read, verify.cpp:2370-2455): one GEMV launch -
`bf16_gemv_fp32_mmvf_cols` / `_multi` / `_aux` / `_splitk` (verify.cpp:2395-2425) over `mixed` (N floats per
token) and `w_router` (NE*N bf16: 1.05 MB for Qwen4) - the kernel `bf16_f32_mmvf_kernel`
(src/kernels/cuda/native_bf16.cu:48: one block per expert row, pair-strided, two ordered FMAs per pair, warp
xor tree, :60-74) - plus one top-k launch (`native_router_geo_multi` for the compiled 256x8 / 512x10 shapes,
else `router_top10`; verify.cpp:2400-2402, :2427), plus `turbo_drop_apply` when turbo is on.

So per layer, default path: **6 hc kernels + 1 router GEMV + 1 top-k** (writes folded). The plan's ~1.6 ms of
"hc norm/down/up steps" on the T4 profile is these 6 kernels plus the router GEMV's share.

## The other paths on the same geometry

- **Unfused `gr_read`** (src/kernels/cuda/gr.cu:393) - what runs when the fused read is off
  (`layer_set_fused_gr`, program/generate.cpp:5128; core/layer.cpp:4206): the FP32-activation contract is 4
  launches - `gr_norm_kernel` (HC blocks, :425), `gr_down_kernel` (LR+1 blocks, :426),
  `gr_gate_mean_kernel` or `gr_gate_kernel` (+ `gr_mean_kernel`, :428-446); the BF16 contract the same with
  `uint16_t` activations; the native MMVF contract (`gr_set_native_mmvf`) is 5-6: `native_gr_rms_norm_weighted`
  + `bf16_gemv_fp32_mmvf` (down) + `native_gr_down_silu` + `bf16_gemv_fp32_mmvf` (up) + `native_gr_pre_gated`
  (+ the inject MMVF, gr.cu:414-450), and its `gr_write` is `native_gr_post` (1 launch, :517-518). The header
  counts the native read at six kernels per `gr_read` plus one per `gr_write` (fused_gr.hpp:4-6).
- **SAGUARO_HC_PERSIST=1** (HIP wave32 only, fused_gr.cu:2734+): the whole read as ONE persistent kernel
  (80 resident blocks, two grid barriers; `fused_gr_read_persist`, tried first at verify.cpp:1700).
- **SAGUARO_GR_V3=1** (fused_gr.cu:631+): TWO kernels - `gr_down_v3_kernel` writes the UNSCALED partial dots
  and per-stream sums of squares using the identity `w . xn = sum_c rs[c] * (w[:, c] . x'[c])` (:634-636),
  `gr_up_v3_kernel` applies `rs` in its prologue. Same algebra scoria's split-K down uses, one launch fewer
  than the default read, but not writer-fused.
- **Metal** (engines/qfn/metal): the HC read is THREE dispatches per read - `gr_norm` (the previous write
  folded in when `apply`, metal/src/engine/window.cpp:945, :1366), down, up (metal/kernels/gr.metal; the
  SAGUARO_HC_Q8 default-on-Metal Q8_0 path is gr2.metal's `gr_down3`/`gr_up3`, window.cpp:813-862). The
  router's BF16 GEMV and `moe_route` are ALREADY one dispatch (`router_route`, window.cpp:424).
- **MTP / DMTP** run the same `fused_gr_read_multi` (core/mtp.cpp:1247, :1377, :1496-1512; core/dmtp.cpp:635-685
  has its own `dm_hc_mix` / `dm_hc_norm_quant` pair for the draft layer).

## Per token, before (default fused path, Qwen4-35B-A3B, 40 layers)

40 layers x (6 hc kernels + 1 router GEMV + 1 top-k) + the final mixer's read and the head's = the hc share of
a decode token's launches. Scoria measured the same four stages at ~38 us/layer on the XTX, ~28 us of it launch
latency (scoria-DESIGN.md:230-232: hc_down 9.5 us vs 2.4 ideal, hc_up 9.9 vs 2.3, router+shexp 9.0 vs 3.5).

## Scoria's three exact rewrites vs. what is here

1. **hc_down into the residual writer** (scoria-DESIGN.md:236-240: `lo = sum_s (1/rms_s) * W_down[:, s] .
   (gamma_s (*) res_s)`, the writer stage accumulates partial products + partial sums of squares, 1/rms applied
   at the end; "Requires W_down stored column-blocked by input rows", :240; scoria stores it transposed,
   scoria-src_kernels_hc.h:5). HALF here: the pending write is folded into the norm kernel (`apply`,
   fused_gr.cu:278-287), so one pass over R serves write + norm + down's input; the down GEMM itself stays its
   own launch. The full fold needs `w_down` column-blocked by input row while QFN takes both hc matrices
   "exactly as the manifest stores them" (gr.hpp:95-96 "NO PERMUTATION") - a load-time layout change and a
   second copy of the weights. NOT done here; open question in the REPORT. (SAGUARO_GR_V3 already carries the
   deferred-rms partial-dot algebra, fused_gr.cu:634-636. Scoria's transposed storage: scoria-bench_hc_bench.hip:4-5.)
2. **Router logits accumulated in the hc_up+mix stage** (scoria-DESIGN.md:241-242: "the hc_up+mix stage that
   produces mixed[k..k'] also accumulates partial router logits (256 outputs). Top-8 + softmax is then
   recomputed redundantly by every workgroup"). MISSING here - the router GEMV is a separate launch reading
   `mixed` (verify.cpp:2395-2425). THIS is what SAGUARO_HC_FUSE=1 implements (step 2): the up kernel's block,
   which owns 16 columns of `mixed`, also accumulates those columns' partial contribution to every expert's
   logit, in deterministic 64-bit fixed point (scoria's `fx_add`, scoria-src_kernels_hc.h:26-31), and the last
   block of the launch (DS4's `hc_mix_split_kernel` pattern, src/ds4/ds4_kernels.cu:529-559) finishes the
   fixed-point accumulator into the float logits and resets it - the router GEMV launch then has nothing left
   to do and is skipped.
3. **hc_up + gated mix in one kernel** (4.2 us vs 9.9 naive, scoria-DESIGN.md:252-253). PRESENT:
   `gr_up_multi_kernel` computes the gate and `mixed` in one launch (fused_gr.cu:383-447); scoria's 4.2 us is
   its persistent-kernel context (the weights staged ahead), not a separate fusion.

## DS4 patterns reused (the plan's "read them first and reuse what fits")

- the block that ends a token's work runs the dependent stage, others return
  (`hc_mix_split_kernel`, ds4_kernels.cu:529-559: store, `__threadfence()`, counter, the last block reads the
  rest's outputs past the L1 and resets the counter) -> the logits finish in the fused up kernel.
- deterministic fixed-point global atomics (scoria-src_kernels_hc.h:29-31: 64-bit accumulator, `__float2ll_rn`
  per partial, integer adds commute so the result is order-independent) -> the logits partials.
- the per-card selftest that compares a fused path against the reference before the card uses it
  (`hc_fuse_check` byte-for-byte, ds4_model.cu:16099+; `fused_gr_selftest` bitwise, fused_gr.cu:2539+) ->
  `hc_router_fuse_check`, run from Verifier::init beside `fused_gr_check` (verify.cpp:850).

## Metal

Not touched (the plan: "Metal only if trivially shared"): its own language and kernel set; its read is already
3 dispatches with the write folded into `gr_norm`, and its router GEMV is already fused with `moe_route`
(window.cpp:424) - the fusion this plan adds has nothing to remove there that is not already removed.

## HIP

"CUDA first, HIP from the same source": the new kernel lives in the same src/kernels/cuda/fused_gr.cu that
SAGUARO_HIP_GFX906 (the gfx906 compat layer, CMakeLists.txt:80-85) and SAGUARO_ENABLE_HIP (wave32 RDNA,
cmake/hip_backend.cmake) compile from unchanged sources; it uses only constructs the file already uses on both
(32-lane `__shfl_xor_sync`, 64-bit `atomicAdd`, `__threadfence`, shared memory), no CUDA-only intrinsic.
No hipcc in this worktree, so the HIP compile is owed to the manager (REPORT lists it).