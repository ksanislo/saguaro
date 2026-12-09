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
| Parity | The q36 driver already speaks the serve protocol (`q36_engine.cu:3161-3164`: GEN/GENI + `--batch` BGEN/BGENI slots), holds per-session GDN state and K/V cells (`:1455-1457`), runs MTP (`:2143-2147`), and the 35B plan prices every remaining feature once. | Now readable: the dense stack *is* a complete parity engine - batch windows over a `kBatch` row budget (`internal.hpp:26,327-341`), GDN commit on a side stream (`:212-216`), disk checkpoints and parked slots, idle sleep that hands back its whole GPU state (`qwen38-27b.md:165`), a second card that reads long prompts or later layers (`:82-149`). But it is Blackwell-only end to end (NVFP4 planes + FP4 activations, `internal.hpp:107-127`), it reads no `SAGUARO_*` env, speaks no Saguaro serve protocol, and would be a third engine beside Flash-Next and q36 - the same "write a third dense core" mistake the first pass rejected, now with its insides read. | Parity is a non-starter: one request at a time, no pause, no park, no GDN-aware save/restore, no elastic. It stays the bar, the fallback, and the ground truth (`tests/q35/q38check.py` lineage). |
| T4 speed | Dense decode is bandwidth-bound: one token streams every resident weight byte. The q27 branch prices the bar exactly: llama.cpp's Q8_0 MMVQ retuned on T4 at **this model's per-device shapes** reaches ~246-269 GB/s (`q27-mmvq-turing.diff:244040-244043`), its par-launch + NCCL `-sm tensor` is the config we must beat (`q27-par-launch.diff:219210-219221`). Our sm_75 series made Flash-Next ~4x llama.cpp at Q4 / ~3.7x at Q8 on this box (`docs/DIVERGENCE.md:485`); the same bitwise kernels ride the dense branch. | Kernels cannot ship: Blackwell sm_120 + NVFP4 only. Porting its kernels to sm_75/sm_61 is the whole engine job with none of the parity credit. | It *is* the bar; the branch is ours, so its CUDA work is intake-able as a lesson, and only as a lesson - wrapping llama.cpp buys none of the parity rows. |
| Drafting | MTP is in the file and the q36 driver runs it (greedy today; 35B P6 lands sampled MTP for both families). DFlash 2: **the 27B pack exists** - `z-lab/Qwen3.8-27B-DFlash2` (`basalt/qwen38-27b.md:9`); Basalt's block-drafter mechanics (`internal.hpp:28-30,376-419`) are the model logic for our P8. | The drafter is Blackwell-bound too. | MTP works (mangonel serves it); DFlash under `-sm tensor` stays the split-blocked story from the first pass. |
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

The plan's revision frame: the five hot paths (GDN shown twice - the decode step and
the prompt scan are different kernel decisions), each named at its current in-tree
kernel, its reference-source kernel, and its status per target. sm_75 = T4 (the box the bar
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
- Basalt: decode is the shared family kernel - "the GDN and attention kernels are
  shared with Flash-Next" (`basalt/qwen38-27b.md:27`) - Blackwell; nothing to port.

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
  `k_kv_f16` `:429`). The bar's answer is flash-attention with Turing MMA - both
  branch diffs carry that path's current form (`fattn-mma-f16.cuh` hunks at
  `q27-mmvq-turing.diff:231547-231583`).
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
   `:1-9`) - the P40 dense rows ride that kernel at the 17408 x 5120 shapes; IQ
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
  MTP gates hold. DFlash 2 (P8): the 27B pack exists (`z-lab/Qwen3.8-27B-DFlash2`,
  `basalt/qwen38-27b.md:9`), the block-drafter mechanics exist in `engines/qfn`
  (`dflash2.cpp` lineage), and our TP owns both sides so the llama.cpp tensor-split
  block does not bind (first pass, unchanged).

## Multi-card: tensor parallel, learned twice already in this repo

Dense 27B decode is bandwidth-bound (one token streams every resident weight byte;
no CPU expert pool to borrow like qwen35moe's hybrid mode), so on the 4x T4 box the
only way past the bar is to multiply the bandwidth: **`--tp` inside the driver** by
this repo's own recipe - members own row/column cuts, all-reduce through
host-mapped memory with seq/flags, because these T4s copy peer-to-peer only through
the driver's staging (`src/ik2/ik2_main.cu` `--tp`, the DS4 host-mapped reduce at
`src/ds4/ds4_kernels.cu:2834`, existence proof Inkling `--tp 2` at 72.3 tok/s on
2x T4, `docs/SPEEDS.md:9`). The row cuts follow the bar's own shapes: ffn up/gate
rows 4352 per card, qkv 2560, ssm_out K 1536, lm_head 62080 (`diff:517016`) - the
branch proves this model is served exactly this way today.

What the par-launch branch adds, measured on this machine: it made the bar's
launching better, not its kernels - one host thread per device launching each
device's subgraphs **and its rank of the NCCL AllReduce** (`GGML_META_PAR_LAUNCH`,
`q27-par-launch.diff:219210-219221`), with two hard-earned facts: lazy CUDA module
loading can deadlock a device spinning in AllReduce against a device still loading
(it requires `CUDA_MODULE_LOADING=EAGER`, warn at `:219354`), and worker spinning
was **no faster** on 4x T4 / Qwen3.8-27B at 2000 us (`:219219-219220` - workers
sleep at once by default: spinning buys nothing and costs n-1 busy cores). Its CUDA-graph chunking (512 ggml nodes per graph
by default, `GGML_CUDA_GRAPH_CHUNK_SIZE`, `:235861-235862`) is the same
launch-latency lever our per-member per-turn graphs take further. PDL exists in the
branch but gates at Hopper (`:234760`): nothing to take for T4. Basalt's
`peer`/`split` two-card modes are model-logic references for the parity semantics a
split must keep (per-card session state, page-locked residual hand-off with kernel
flags, `internal.hpp:157-165`; checkpoints that survive a moved cut,
`qwen38-27b.md:136-137`) - a layer split stays the capacity answer and the TP
phases' measurement may fall back to two `--tp 2` halves on four cards, as the
first pass allowed.

## The speed bar: the live llama.cpp profile on 4x T4 is *our fork*

The bar is mangonel's llama.cpp serving this model, built from the q27 branches:
`-sm tensor` over 4x T4 with the **Q8_0** file (`diff:517005` says the per-device
shapes are "Qwen3.8-27B Q8_0, -sm tensor over 4 devices"), `GGML_META_PAR_LAUNCH=1`
+ EAGER loading + graph chunking, the Turing Q8_0 MMVQ table retuned
(`q27-mmvq-turing.diff:244040-244043`), and MTP through `graph_mtp`
(`ref/llama.cpp/qwen35.cpp:495-663`). P0 re-measures that build clock-locked and
drops its writing/reading row into the `docs/SPEEDS.md` draft table, exactly as the
first pass planned - the numbers arrive with the manager's card run, not with this
document. What this pass adds is knowing *what* to beat: a llama.cpp that has been
T4-tuned on this exact model by us, not stock upstream.

Ours on the same sockets: the bitwise sm_75 series made Flash-Next **~4x at Q4 /
~3.7x at Q8** against llama.cpp on this box (`docs/DIVERGENCE.md:485`,
`core/sm75_series.hpp:1-16`) with the same kernel families hot paths 4-5 put in the
dense branch; MTP (bar has it) and batched conversations (the box's 37.3 -> 95.0
tok/s four-chat curve, `docs/SPEEDS.md:31`) ride on top. Single-card rows are
outside the bar entirely: Q4_K's ~16.7 GB does not fit one 16 GB card at all, and
the IQ3_S row is ours by default.

## Phases

Merge-sized; each names its CPU checks (one module at a time, headless) and its
card rows - card work is the manager's via `tools/card_tests/` (`cardrun.py` /
`SAGUARO_TEST_EXE` names the candidate engine). Land the 35B plan's P0 (Strata
0.2.24 q36 intake) before P1 here; the parity phases below (P4's batch/pause, P6's
sessions/park/elastic, and the drafting rows of P3/P8) are the 35B plan's P2-P6
work - one payment, both families.

- **P0 - facts, files, the bar.** Pin the artifacts: the 27B GGUF listing and which
  naming carries the nextn block (the unsloth pattern of 14ba7a627), sizes +
  SHA256, the mmproj file; read geometry from GGUF metadata and settle the
  trunk-vs-`n_layer_all` convention (llama.cpp's `case 64 -> 27B` counts
  differently from Basalt's "64 layers + MTP", `qwen35.cpp:25-30` vs
  `basalt/qwen38-27b.md:25`). Restore the q36 comparison tools from history
  (`6612542e1` tools, `cfc7686c0` gates; `q38check.py` from `origin/pr/775`'s
  `tests/q35/`). The manager rebuilds the q27 branches (note the env: EAGER +
  `GGML_META_PAR_LAUNCH=1`, spin 0) and lands the profile row. CPU: `py_compile`
  on restored tools; links hand-checked. Card: the profile run itself.
- **P1 - family recognized.** `qwen35` in `model_family.hpp` (recognised, refused
  with `model_family_not_supported`, `:51-58`); the dense geometry/layout tables;
  `strata --families` says "recognised, not run yet"; setup/serve refuse in one
  line. The key checklist is Basalt's `meta.hpp:57-60` (`feed_forward_length`
  where moe has the expert keys). CPU: `model_family_test`, layout tests,
  `engines/qfn/serve/test_family_name.py`. Card: none.
- **P2 - dense path, one card, one conversation.** The dense-FFN branch in the q36
  driver: SwiGLU gate/up/down through the hot-path-4 lanes (`native_mmvq` +
  packed Q8_0; prefix switch at `:976` reads `qwen35.`); int8 K/V cache option
  ported for the 16 GB cards (hot path 3); MTP from the file's nextn block;
  `SAGUARO_Q38`-style guard + `--families` flip. CPU: dense `q36ref` parity vs
  llama.cpp ids (the `q38check` lineage), kernel parity harnesses
  (`SAGUARO_Q36_VERIFY` pattern). Card: loads and answers on RX 9070 XT + P40 + T4
  at IQ3_S/Q4_K; `end_marker.py`; `--bench` **vs llama.cpp same card same quant**;
  a GDN-decode micro-bench row (48 recurrence launches per token is this model's
  signature). Speed check: single-card beats the single-card llama.cpp row.
- **P3 - the prompt path at speed.** The hot-path-2/5 phase: chunk-scan GDN gets a
  16k/48v geometry entry beside `gdn_chunk_sm75.cuh`'s existing table (math
  unchanged), prompt attention vs the reused `fattn` shim behind a switch
  (`SAGUARO_Q38_FATTN`, PolyStrata pattern), MMQ shape table for the FFN/qkv/head
  cuts, chunk sized by the measured auto rule. CPU: `gdn_chunk_parity.cpp` /
  `gdn_rec_parity` gates for the new geometry. Card: PP rows 8K/32K **vs the bar's
  reading number**; attention A/B row.
- **P4 - parallel requests.** q36's slot machinery whole for the dense branch
  (`--batch N`, BGEN/BDONE/BSTOP, per-session GDN state + cells, batch MTP
  verify): this is 35B-P3/P6 work landing for two families. CPU: the batch gates
  (solo/batch identity). Card: `pause.py` both modes + throughput A/B (the
  README-curve shape). Speed check: batch tax below the family's.
- **P5 - tensor parallel (the speed phase).** `--tp N` by the ik2/ds4 recipe with
  the par-launch lessons (one launch thread per member acceptable; host-mapped
  reduce; EAGER-style eager loads; per-member graphs chunked per turn). CPU:
  layout-maths tests for the row/column cuts (the ds4 refusal pattern). Card:
  4x T4 `--bench` **vs the bar** - pass = beat the P0 row; `--tp 2` row;
  `health.sh` + `pause.py` under TP; measurement decides tp4 vs two tp2 halves.
- **P6 - save, park, grow.** Disk sessions (KV cells + GDN state + MTP state),
  park/unpark, elastic context: YaRN past the trained length + host-backed K/V
  growth on the engine's `kv_stream` lesson - Basalt's K/V-streaming table is the
  honest cost model (each position kept in RAM costs its cache bytes of bus reads
  **per decoded token**, `qwen38-27b.md:41-59`: 45.4 -> 3.1 tok/s as 200K positions
  move to RAM on a 28.8 GB/s link; a gen3 T4 link is ~2.3x worse, so T4 elastic
  rows keep GDN state in VRAM and quote measured decode costs, Ling-style). CPU:
  session/checkpoint tests. Card: `save_restore.py`, `park.sh` /
  `park_beside.sh`, `elastic_start.py`, long-context rows past the trained length.
- **P7 - pictures, then video.** M-RoPE for this family is stated at the pair
  level (`basalt/qwen35/meta.hpp:96-102`: axis by `i % 3`), q36 already drives
  `GENI` + rotary-offset rows (`:1202,3762`); mmproj f16 rides the CPU-encoder
  start, video the server's CPU frame decode (`VIDEO_FPS`) - the shape Basalt
  chose for this model (`qwen38-27b.md:156-159`). Card: picture read/answer on
  9070 XT + 4x T4, `end_marker.py` with images.
- **P8 - DFlash 2 + platforms + packaging.** DFlash 2 for the 27B: the pack
  exists (`z-lab/Qwen3.8-27B-DFlash2`); restore the pack tool
  (`7f97c35ac:dflash2_pack.py`), wire the block drafter by Basalt's mechanics
  (hot path 6); A/B on/off drafting rows. HIP: RX 9070 XT row flip (q36 already
  builds there; gfx906 status per the compat-layer rule); Pascal: the
  `q8_sm60.cuh` row with a stated figure; Metal: the q35 chain behind
  `engines/qfn/metal` (its own porting phase). Setup family `--model
  qwen3.8-27b`, README/MODELS/SPEEDS rows, RELEASE-CHECKS entry, CHANGELOG. Card:
  the parity tools re-run per new row.

## Memory fit per quant

Weights stay bpw estimates (~27e9 params + ~2% nextn; P0 pins file sizes). The new
part is the cache: **a member of a tensor-parallel pair/quartet holds the whole
context's cells and GDN state for every conversation** (the all-reduce moves
residuals, not caches - Basalt's `split` states the same rule,
`qwen38-27b.md:66`), so per-position bytes are multiplied per card, not divided:
fp32 128 KiB (q36 today), f16 64 KiB, int8 33 KiB per position (hot path 3).
Y = fits with room, ~ = fits tight (context cut), - = does not.

| Quant | Weights (est) | 1x T4 16 GB | 2x T4 (tp2) | 4x T4 (tp4) | RX 9070 XT 16 GB | P40 24 GB | M2 Max 32 GB |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| IQ3_S (the 16 GB card default) | ~12.9 GB | Y ~25-40K (f16 KV) | Y | Y | Y ~30-40K | Y ~150K+ | Y (after P8 Metal) |
| Q4_K_M / UD-Q4_K_XL | ~16.7 GB | - | ~ ~90K f16 / ~150-200K int8 KV | Y 256K int8 KV, elastic above | - | ~ ~90-100K f16 KV (~150K int8) | ~ ~150K (P8) |
| **Q8_0 (the bar's own file)** | ~28.7 GB | - | - | Y: 7.2 GB weights + ~8.8 GB/card = ~270K positions at int8 - the bar's config, capacity checked | - | - | - |
| Q6_K / UD-Q6_K_XL | ~22.1 GB | - | - | Y (~120-140K positions f16 KV) | - | - | - |
| Q5_K_M | ~18.8 GB | - | ~ tight | Y | - | - | - |

Reads unchanged from the first pass where they still hold: the one-card user gets
IQ3_S; Q4_K needs the second card (P5's tp2) - which is where the KV-dtype decision
(P2) decides how deep that context goes; the P40 holds Q4_K alone with f16 KV; Q8_0
is the 4-card file, and the bar proves 4x T4 serves it today. The mmproj f16 rides
the CPU-encoder start, not the card budget.

## Risks

1. **Geometry is derived, not downloaded.** The shapes in the table above are read
   off the q27 branch's own perf list and Basalt's cache math; P0 replaces them with
   GGUF metadata. One real convention gap to settle there: llama.cpp's
   `case 64 -> 27B` counts trunk and `n_layer_all` differently from Basalt's "64
   layers + MTP block" (`qwen35.cpp:25-30` vs `basalt/qwen38-27b.md:25`).
2. **TP on these sockets has no same-model precedent** (first pass, standing). The
   par-launch branch prices one answer (NCCL per-rank with parallel launch works
   here, with the EAGER-loading caveat) but is not our lane; P5 measures the
   host-mapped lane's all-reduce tax per layer x 64 layers and decides tp4 vs two
   tp2 halves by that number.
3. **The dense branch rides q36's upstream drift**: the 35B plan's risk 1 applies
   with both families on the driver now. P0 (0.2.24 intake) lands first; our
   additions stay switch-gated in our own files (docs/UPSTREAM.md); the
   Flash-Next identity gate and q36's bits stay untouched.
4. **Unmeasured silicon**: T4 and P40 have never run q36 (35B risk 4) - and 27B
   puts T4 at the center; RDNA3/4 is q36's measured card upstream, gfx906 has the
   compat-layer story and ships a written status line, Metal is a separate porting
   chain with no date.
5. **Cache identity**: the int8 KV port must clear the q36ref / q38check KL gates
   before any row defaults to it; f16-vs-fp32 stays bit-checked like the sm_75
   series. Elasticity past the trained length scales the rope branch only - the GDN
   state's behaviour past trained length is a needle-check question (first pass #5),
   and KV-streaming on T4's gen3 link is priced by Basalt's curve, not hope.
6. **DFlash 2 on our target is unpriced**: the pack exists, acceptance length on a
   dense 27B under our MTP-vs-DFlash A/B is unknown; P8 stays parkable, MTP carries
   the drafting parity (first pass #6, re-scoped from "pack may not exist" to "pack
   unmeasured").
7. **Reference-source provenance**: `ref/` stays untracked in this worktree (the
   shared exclude; the n4 round committed its polystrata snapshot with `-f` and took
   the provenance nit for it - this pass reads the manager's copies instead, which
   is honest but not repo-verifiable). PolyStrata's copy lacks the GDN-MMA kernel
   body (`gdn_mma.hpp` includes `strata/kernels/gdn_mma.hpp`, not vendored): a later
   intake needs a pinned upstream commit + license check, 1.3 reads the pattern only.
   Basalt's kernels stay Blackwell-only by its own text (`meta.hpp:15-28`).
8. **Scope drift toward a third family rush** (first pass #8 verbatim): q36 stays as
   it is; the dense branch rides its driver files, not a fork;
   `model_family_runs` and the CMake guards keep a family that does not build on a
   platform saying so in one line.

## Open questions

1. Which published 27B file carries the nextn block (the 14ba7a627 unsloth MTP-GGUF
   naming pattern vs a plain file), and the mmproj name - P0's listing answers.
2. Is mangonel's bar exactly the Q8_0 tp4 config the branch's perf list implies, or
   does it also serve a UD quant? P0 pins one number per served config; a second bar
   row is cheap insurance.
3. Does the T4 chunk-scan keep its 64-resident-block occupancy at the 16 k-head /
   48 v-head grouping (the `GCH/S/GDV` constants stay; the block's head-group
   count changes)? P3's micro-bench answers; if occupancy falls, the sequential
   lane keeps the row until it is fixed.
4. Trained reach and the rope/YaRN keys from the file (Basalt's page says 262,144,
   `qwen38-27b.md:31` - confirm in metadata before P6's elastic row claims it).
5. tp4 vs two tp2 halves - P5's card number, not this document's.
6. Are the branch's own T4 wins (parallel per-device launch, the Q8_0 MMVQ retune)
   worth an MIT intake into the llama.cpp builds Saguaro ships? Out of 1.3 by house
   precedent (same open question the 35B roadmap left for strata-poly kernels).
7. Does sampled MTP under `--batch-mtp` match llama.cpp's `graph_mtp` acceptance on
   this model within the KL gate (35B P6's run answers for both families - run it on
   the 27B too).
