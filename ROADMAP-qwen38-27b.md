# ROADMAP - Qwen3.8-27B (qwen35 dense) in Saguaro (N2b, second pass, Saguaro 1.3)

N2b, 12-03. A rewrite of the first pass (`ref/ROADMAP-qwen38-27b.md`, N2), which had
to decide before the reference sources were readable. They are in this worktree now
and every claim below cites them or a file in this tree:

- `ref/basalt/` - Basalt's shared **dense** stack (`dense/forward.cpp` `model.cpp`
  `session.cpp` `stage.cpp` `internal.hpp`) and its qwen35 adapter
  (`qwen35/adapter.cpp` `meta.hpp`), plus the model page `basalt/qwen38-27b.md`.
  Its kernels are Blackwell sm_120 + NVFP4 (`meta.hpp:15-28`: the dense kernels read
  Q8_0, NVFP4_PLANES and F8_E4M3 only) - **a reference for model logic, never for
  kernels**, exactly as the plan said, and now readable to say so at the line.
- `ref/polystrata/` - PolyStrata's `Qwen35` class (qwen35moe, `qwen35.cpp`
  1,589 lines) with its opt-in chunked GDN MMA prefill (`gdn_mma.hpp`
  `gdn_mma_control.hpp`): the switch/capability-gate pattern to copy; the MMA kernel
  body itself is *not* in the vendored copy (the wrapper includes
  `strata/kernels/gdn_mma.hpp`, which was not vendored).
- `ref/llama.cpp/` - llama.cpp's dense `qwen35.cpp` graph (the spec our MTP and
  attention must match token for token) **and our two live T4 branches for this
  model as diffs**: `q27-par-launch` and `q27-mmvq-turing` (the latter contains the
  former). The speed bar is that branch's profile on 4x T4, not stock llama.cpp.
- `ref/ROADMAP-qwen36-35b.md` - the 35B roadmap; it chose **path B: finish the q36
  engine**. This plan is what path B grows into when a dense file shows up.

No engine code was written for this roadmap; no GPU was touched; every card-test row
belongs to the manager.

## The decision: (A) the dense variant of the q36 engine - one program with the 35B plan

**Run Qwen3.8-27B as a dense-FFN branch of the q36 driver**
(`engines/qfn/src/qwen35/q36_engine.cu`, "a driver of its own beside Flash-Next's",
`:1-3`): same GDN + gated dense attention + qkvz/norm_gated + MTP machinery, the
router/expert FFN replaced by the single SwiGLU FFN, file keys `qwen35.*` instead of
`qwen35moe.*` (the engine hardcodes the prefix at `:976`; Basalt's `meta.hpp:32-38`
shows how cheap the switch is - the dense adapter is 123 lines of meta plus a shared
stack). Kernels come from this tree's own sm_75 series and the model logic from
Basalt; multi-card is this repo's tensor-parallel precedent (`src/ik2` `--tp`, the
DS4 host-mapped all-reduce, `src/ds4/ds4_kernels.cu:2834`), because the dense 27B
has no CPU expert pool to lean on - every byte of it is resident weights.

That is the 35B plan's path B with its natural next branch: 35B P0 (intake Strata
0.2.24's `engine/src/qwen35`) and 35B P2-P6 (sessions, park, pause, elastic,
sampled MTP) are **parity debt paid once for both families** - the dense branch
rides whichever driver state the q36 work builds. Where the two plans touch the
same file, land 35B's version first (the 35B roadmap's risk 1).

| | **A: dense branch in the q36 driver** | **B: port Basalt's dense core** | **C: keep serving it on the llama.cpp q27 branches** |
| :-- | :-- | :-- | :-- |
| Parity | The q36 driver already speaks the serve protocol (`q36_engine.cu:3161-3164`: GEN/GENI + `--batch` BGEN/BGENI slots), holds per-session GDN state and K/V cells (`:1307`), runs MTP (`:2143-2147`), and the 35B plan prices every remaining feature once. | Now readable: the dense stack *is* a complete parity engine - batch windows over a `kBatch` row budget (`internal.hpp:26,327-341`), GDN commit on a side stream (`:212-216`), disk checkpoints and parked slots, idle sleep that hands back its whole GPU state (`qwen38-27b.md:165`), a second card that reads long prompts or later layers (`:82-149`). But it is Blackwell-only end to end (NVFP4 planes + FP4 activations, `internal.hpp:107-127`), it reads no `SAGUARO_*` env, speaks no Saguaro serve protocol, and would be a third engine beside Flash-Next and q36 - the same "write a third dense core" mistake the first pass rejected, now with its insides read. | Parity is a non-starter: one request at a time, no pause, no park, no GDN-aware save/restore, no elastic. It stays the bar, the fallback, and the ground truth (`tests/q35/q38check.py` lineage). |
| T4 speed | Dense decode is bandwidth-bound: one token streams every resident weight byte. The q27 branch prices the bar exactly: llama.cpp's Q8_0 MMVQ retuned on T4 at **this model's per-device shapes** reaches ~246-269 GB/s (`q27-mmvq-turing.diff:244040-244043`), its par-launch + NCCL `-sm tensor` is the config we must beat (`q27-par-launch.diff:219210-219221`). Our sm_75 series made Flash-Next ~4x llama.cpp at Q4 / ~3.7x at Q8 on this box (`docs/DIVERGENCE.md:485`); the same bitwise kernels ride the dense branch. | Kernels cannot ship: Blackwell sm_120 + NVFP4 only. Porting its kernels to sm_75/sm_61 is the whole engine job with none of the parity credit. | It *is* the bar; the branch is ours, so its CUDA work is intake-able as a lesson, and only as a lesson - wrapping llama.cpp buys none of the parity rows. |
| Drafting | MTP is in the file and the q36 driver runs it (greedy today; 35B P6 lands sampled MTP for both families). DFlash 2: **the 27B pack exists** - `z-lab/Qwen3.8-27B-DFlash2` (`basalt/qwen38-27b.md:9`); Basalt's block-drafter mechanics (`internal.hpp:28-30,376-419`) are the model logic for our P7. | The drafter is Blackwell-bound too. | MTP works (mangonel serves it); DFlash under `-sm tensor` stays the split-blocked story from the first pass. |
| Pictures / video | q36 already has `--vision` + M-RoPE rows for the family (`q36_engine.cu:3762`, `:1202` rotary-offset accounting); the 27B's interleaved M-RoPE pair recipe is stated line-by-line in `basalt/qwen35/meta.hpp:96-102`. Video = the server's CPU frame decode (the shape Basalt chose, `qwen38-27b.md:156-159`). | Same features, wrong tree. | mtmd works today. |

## The model, and the shapes we can already name

The `qwen35` architecture: "Qwen3.5, 3.6 and 3.8 dense": 64 trunk layers, 3 gated
delta-net layers to 1 gated attention layer (so 48 + 16), dense SwiGLU FFN in each,
interleaved M-RoPE, one in-file MTP block (`basalt/qwen38-27b.md:25-27`; the
`attention.recurrent_layers` / `full_attention_interval` key rule is
`basalt/qwen35/meta.hpp:108-118`; llama.cpp maps `block_count 64 -> 27B` at
`ref/llama.cpp/qwen35.cpp:25-30`). The MTP block is a full attention+FFN decoder
block plus `nextn.eh_proj / enorm / hnorm / shared_head_*` (`qwen35.cpp:97-120`) -
exactly the tensor set the q36 engine already loads for qwen35moe
(`q36_engine.cu:1094-1096,2143-2147`).

The q27 branch's own perf list - "q27b per-card shapes (Qwen3.8-27B Q8_0, -sm tensor
over 4 devices): ffn up/gate, ffn down, qkv, ssm_out, lm_head slice"
(`q27-mmvq-turing.diff:517005`, shapes at `:517016`) - plus Basalt's per-slot
cache math pin the geometry well before any download:

| shape | value | where it comes from |
| :-- | :-- | :-- |
| `embedding_length` | **5120** | every per-device matmul ends at K = 5120 (`diff:517016`) |
| `feed_forward_length` | **17408** | ffn slices 4352 x 5120 / 5120 x 4352, four devices |
| attention | **16 q + 4 kv heads, head 256**, 16 such layers | fused q+gate+k+v rows 4x2560 = 10240 = (2*16+2*4)*256; Basalt's fp16 cache "64 KiB per position over the 16 attention layers" = 16 x 2 x 4 x 256 x 2 B exactly (`qwen38-27b.md:33`) |
| GDN | **16 k-heads x 128 + 48 v-heads x 128, conv 4** | ssm_out slices K 1536 x 4 = 6144 = 48*128; conv_dim = 2*2048+6144 = 10240 = 4x2560 qkv rows; "a and b projections (48 rows each)" (`qwen38-27b.md:12`) |
| vocab / lm_head slice | **248320** / 62080 | 4 x 62080 (`diff:517016`); the family tokenizer (35B roadmap) |
| cache per position | fp16 **64 KiB**, int8 33 KiB, k8v5 29 KiB, nvfp4 18 KiB | `qwen38-27b.md:33` - the same model on Basalt, which runs 262,144 in one slot at int8 on a 32 GB card |

P0 replaces this table with GGUF metadata (and the true trunk-vs-`n_layer_all`
convention, which llama.cpp and Basalt spell differently), but nothing in the plan
below moves if the numbers hold. The q36 geometry guard already pins
"head 256, state 128, conv 4" (`q36_engine.cu:973`) - the 27B satisfies all three;
what it must relax is the FFN shape (experts -> dense) and the prefix (`:976`).

## The hot paths, and which source's kernel runs on which card

The plan's revision frame: five hot paths, each named at its current in-tree kernel,
its reference-source kernel, and its status per target. sm_75 = T4 (the box the bar
was measured on), sm_61 = P40, HIP = RDNA3/4 (the qfn engine compiles the same .cu
sources, `engines/qfn/CMakeLists.txt:74-79`; gfx906 rides a wave64 compat layer with
`SAGUARO_HIP_GFX906`, same file). Metal is the Flash-Next core's engine only today:
the q35 family needs its own chain (P8).

### 1. GDN decode (48 of 64 layers: state 128, 16 k-heads, 48 v-heads, conv 4)

The single-token gated delta rule per v-head: one fp32 SIMT recurrence, ~48 launches
a token - the dense model's largest per-token kernel count.

- **sm_75**: q36's own fused kernels today: `k_gdn_seq` (one launch per layer for a
  decode row, `q36_engine.cu:673`, called at `:1907-1924`) - arch-agnostic CUDA, no
  tensor cores, already correct for state 128 / conv 4. Nobody has benched q36 on a
  T4 (35B roadmap risk 4): P2's card row carries a GDN-decode micro-bench beside the
  `--bench` pair, against Basalt's and the bar's per-token kernel counts.
- **sm_61**: same SIMT kernels compile; the P40 GEMV lanes below cover its
  projections (SPEEDS already runs the qfn engine's Flash-Next row there).
- **HIP**: same sources (RDNA3/4); PolyStrata keeps decode on its SIMT
  `gdn_step` on every card too - its MMA work is prefill-only
  (`polystrata/qwen35.cpp:758-761`: try `gdn_mma_step`, fall back to
  `gdn_step`; `gdn_mma.hpp:1` says the same: "the stock gdn_step API and snapshot
  path stay unchanged").
- **Metal**: the Flash-Next engine's lane (`metal/src/engine/stream.cpp`), not the
  q35 driver's - P8.
- Basalt: decode is the shared family kernel ("the GDN and attention kernels are
  shared with Flash-Next", `basalt/qwen38-27b.md:27") - Blackwell; nothing to port.

### 2. GDN prompt (the 48-layer chunked scan)

- **sm_75**: this tree already owns the right kernel: the chunked WY-form scan on
  FP16 tensor cores with hi/lo split operands (`SAGUARO_GDN_CHUNKED_SM75`,
  `prefill/gdn_chunk_sm75.cuh:1-22`: T = 8192, one layer, prep 1.8 ms + scan 8.5 ms
  against the sequential `gdn_rec_kh_kernel`'s 17-18 ms on the T4) - built for
  S = 128 GCH = 32, the 27B's state size exactly; the head grouping
  (16 k x 3 v per block) needs a geometry-table entry for 16 k / 48 v, not new math
  (its parity harness `prefill/gdn_rec_parity.cu` + `kernels/gdn_chunk_parity.cpp`
  already runs this very code). q36 itself today runs prompt GDN as a token loop
  inside one launch (`k_gdn_seq` rows, `:1907`) - switching the dense branch onto
  the chunked scan is that phase's speed row.
- Reference switches to copy: PolyStrata's opt-in GDN MMA prefill - the control
  header (`gdn_mma_control.hpp:1-25`: `STRATA_GDN_MMA=0` off, capability checked
  once per engine, fallback silent) and the one-shot capability log
  (`polystrata/qwen35.cpp:414-422`: "prefill through chunked GDN MMA; decode and
  snapshots unchanged"). Its kernel body (`strata/kernels/gdn_mma.hpp`) is not in
  the vendored copy, so it is a pattern reference, not a source to port. The
  llama.cpp branch's `gated-delta-net-mma.cu` (new file, `q27-par-launch.diff:233525`)
  gates itself at `ampere_mma_available` (`:233999`) or AMD MFMA (`:233982`) -
  **not** usable on sm_75/sm_61, which is exactly why our hi/lo FP16 variant is the
  sm_75 answer.
- **sm_61**: the sequential recurrence lane (no tensor-core chunk scan pre-Turing).
- **HIP**: the FP32 chunked scan (`prefill/gdn_chunk.cu`) plus MFMA later if the bar
  ever runs it (its branch gates it on MFMA); the sm_75 scan is CUDA-only by guard.
- **Metal**: Flash-Next lane only; P8.

### 3. Attention (16 trunk layers + the MTP block: 16 q + 4 kv heads, head 256, dense KV)

- **sm_75 decode**: q36's own `k_attn_part` / `k_attn_merge` (`:302,342`) over fp32
  cells. The cache is the hot decision: fp32 costs 128 KiB per position at this
  geometry, 64 KiB in f16 - Basalt runs this model with `--kv int8` as a supported
  option (33 KiB/pos, `basalt/qwen38-27b.md:33`) and its nvfp4/k8v5 lanes are
  Blackwell math. Our tree holds q8/q4 KV kernels on the Flash-Next lane
  (`kernels/cuda/kv_q8.cu`, `kv_q4.cu`); the 27B plan ports the **int8 K/V cache**
  into the q36 attention decode/prompt path for the 16 GB single-card row (P2),
  with the parity rule the 35B gates use: same bits as f16 KV within the family's
  KL check, refused above it.
- **sm_75 prompt**: q36's chunked softmax path (`k_attn_softmax16` `:440`,
  `k_kv_f16` `:429`). The bar's answer is flash-attention with Turing MMA
  (`fattn-mma-f16.cuh` hunks at `q27-mmvq-turing.diff:231547-231583`).
  PolyStrata takes the middle road this plan copies: reuse the llama.cpp flash
  kernel through a small shim (`polystrata/qwen35.cpp:1046`: `fattn_q8` /
  `fattn_f16`, `STRATA_FATTN=0` turns it off) - MIT, and it prices the gap against
  the bar in one switch (P3's card row: q36 prompt attention vs fattn at 8K/32K,
  switch-gated in our own file per docs/UPSTREAM.md).
- **sm_61**: the SIMT pieces compile; upstream's fattn-tile lane is the fallback to
  measure, same as the 35B P7 sentence.
- **HIP**: same sources; the branch's AMD MFMA attention hunks (same fattn files)
  are the only MFMA attention anywhere in these sources - ours stays SIMT until
  measured.
- **Metal**: engine attention exists for Flash-Next (`window.cpp` `prompt_chain.inc`);
  the q35 dense-attention chain is P8.

### 4. Dense FFN mat-vec (decode): SwiGLU gate/up/down at 17408 x 5120

- **sm_75**: this tree's lane is already tuned on this card: `native_mmvq` plus the
  packed Q8_0 tensor-core GEMV for the large matrices (q36 routes them at
  `q36_engine.cu:1597-1620`: packed for >= 2048 rows, `native_small_mmvq_kernel`
  below, "the same bits"), and the small fused rows for T <= 4 (`k_sh_gu` `:1699`)
  extend to the FFN shapes in P2. It is part of the bitwise sm_75 series that made
  Flash-Next ~4x / ~3.7x llama.cpp on the T4 box (`core/sm75_series.hpp:1-16`,
  `docs/DIVERGENCE.md:485`) - the same margin the 27B plan claims is **re-measured,
  not inherited**, against the branch's own retuned Q8_0 MMVQ (~246-269 GB/s at
  these shapes, `q27-mmvq-turing.diff:244040-244043`, one warp + 4/16 rows per
  block, shifted last block - the tuning lives in the diff's `mmvq.cu` hunk and its
  edge-case `test-backend-ops` rows at `:515341-515347`). The branch's fused
  gate+up+SwiGLU perf case (same shapes, `:517012-517013`) is our fused
  SwiGLU/q8_1 stack's target.
- **sm_61**: the named lane exists: `kernels/cuda/q8_sm60.cuh` (GP100 packed-plane
  Q8_0 GEMV, `SAGUARO_Q8_SM60=1`, ~137 -> 220-270 GB/s measured on PH402,
  `:1-9`) - the P40 row of this table is that kernel at 17408 x 5120 shapes; IQ
  quants ride `iq_kernels.cu`'s SIMT fallback.
- **HIP**: native_mmvq's GCN lane (RDNA3/4 are the q36 engine's measured cards,
  35B P1); gfx906 via the compat layer as configured (CMake `:74-79`), status per
  35B P7's honest-text rule.
- **Metal**: `metal/src/engine/mmvq_host.cpp` + MSL gemv lane serve Flash-Next;
  the dense FFN is the same kernel family at new shapes - P8.

### 5. Prompt GEMM (chunk-wide projections: FFN 17408, qkv 10240, head 248320)

- **sm_75**: q36 already picks int8-tensor-core MMQ for wide prompt products
  (`use_mmq`, "prompt experts on MMQ (int8)", `q36_engine.cu:1375-1397`; the
  pointer-table variant is the `SAGUARO_MMQ_DIRECT` / `SAGUARO_MMQ_TAB` configure
  pair, CMake `:104-115`), falling back to `k_sgemm_nt` (`:546`) for shapes MMQ
  refuses. The dense branch just changes which matrices go through it - the
  FFN/qkv/lm_head shapes above are exactly what the bar's MMQ runs on T4, so P3
  carries the PP row: chunk 512-4096 by the measured auto rule, MMQ vs cuBLAS
  (the engine's own `prefill/gemm.cu` lane) per shape.
- **sm_61**: no int8 MMA on Pascal: the mmvq/SIMT lane plus cuBLAS fp32 - the same
  answer the P40 Flash-Next row already ships with.
- **HIP**: the same MMQ source compiles for GCN (upstream carries its config table
  in the branch diff: `mmq-config-gcn.cuh`); `prefill/hipblaslt_tuning.hpp` is the
  cuBLASLt-side knob.
- **Metal**: `prompt_chain.inc` lane, P8.

### 6. MTP draft (+ DFlash 2 later)

- **All CUDA cards**: MTP is not a kernel family - it is one extra attention+FFN
  block run as a graph step (`q36_engine.cu:2143-2147`, `graph_run` `:2369`, greedy
  `--mtp` / `--batch-mtp` `:3754-3764`). Whatever lanes 1-5 pick, the draft rides
  them; the 27B adds nothing card-specific.
- **Correctness spine**: llama.cpp's `graph_mtp` for this exact arch
  (`ref/llama.cpp/qwen35.cpp:495-663`: enorm/hnorm norms, `2n_embd` concat,
  `eh_proj`, shared head - `:566-569`) is the token-for-token spec; the q36
  reference path (`q36ref.cu`) plus the `q38check` lineage checks it per card.
- **Model logic to grow into**: Basalt's drafting stack is the roadmap for sampled
  drafting beyond 35B P6: MTP chain steps captured per step (`internal.hpp:281
  mtp_wg`, `:390-409 mtp_step/mtp_batch`), block drafter with top-20 candidates and
  speculative sampling that keeps drafts exactly on the model's distribution
  (`:28-30`, `qwen38-27b.md:70-80`), suffix draft, and it all reports identical
  greedy output with drafting on or off (`:77`) - the same identity rule our
  MTP gates hold. DFlash 2 P7: the 27B pack exists (`z-lab/Qwen3.8-27B-DFlash2`,
  `basalt/qwen38-27b.md:9`), the block-drafter mechanics exist in `engines/qfn`
  (`dflash2.cpp` lineage), and our TP owns both sides so the llama.cpp tensor-split
  block does not bind (first pass, unchanged).
