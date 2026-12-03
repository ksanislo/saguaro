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
