# DFlash2 block drafting for Qwen4-35B-A3B in the q36 runtime engine

Branch `saguaro/opus-qwen4-dflash` (base `saguaro/qwen4-next`, the 1.2.10 release). Switch: `--dflash DIR`
(`--dflash-drafts N`, default 7), off by default; the setup writes it only with `--draft dflash2` and a drafter
folder beside the model (`<model folder>/DFlash2/{config.json,model.safetensors}`).

## The drafter (RadixArk/Qwen4-35B-A3B-Dflash2)

`DFlash2DraftModel` (SGLang `python/sglang/srt/models/dflash.py`, SpecForge's DFlash2; the same architecture as
incoai's Qwen3.8-Flash-Next-DFlash2 that QFN's `src/core/dflash2.cpp` runs, other sizes and causal):

| | |
|---|---|
| hidden N | 2048, 5 layers, 16 query / 2 key-value heads of 128 (GQA 8), MLP 6144 (SwiGLU) |
| attention | sliding window 2048, **causal** (`is_causal: true`: a block row sees block keys 0..i), RoPE neox theta 1e7 over the whole head, q/k RMS norm per head |
| conv | per sublayer a grouped dynamic 2-tap convolution over the block's rows (`attention_conv`, `mlp_conv`): `kernel_projection` [2 x 2 x 128 groups, N] of the normed input gives per row and side the tap weights per group of 16 channels, added to `base_kernel` [side][tap][N]; side 0 convolves the sublayer's input, side 1 its output |
| selector | `candidate_selector`: `hidden_projection` [256, N], `predecessor_codebook` / `successor_codebook` [248320, 256] |
| context | `fc` [N, 5 N] over the 5 taps concatenated (target layer order), `hidden_norm` |
| tensors | 81, BF16, 790 MB; no embedding, no head: the target's |
| block | 8 rows: the anchor (the last committed token) + 7 mask tokens (`mask_token_id` 248077) |

Per committed target position p (context row): `h = hidden_norm(fc(concat taps))`; per layer `K = rope_p(k_norm(k_proj h))`,
`V = v_proj h` into the conversation's ring (slot p mod 2064). The block at anchor position s:
rows `embed(anchor), embed(mask) x 7` at positions s .. s+7; per layer
`x = rms(h); x, d = conv_prepare(x)`; `q, k, v` (+ norm + rope); attention over context keys
`(s+i-2048, s-1]` and the block's keys `0..i`; `o_proj`; `h += conv_finish(o, d)`;
`x = rms(h); x, d = conv_prepare(x)`; `h += conv_finish(down(silu(gate x) * up x), d)`; final `norm`.
Rows 1..7 through the target head: top-16 per row = the candidates, their raw logits the unary scores
(`output_multiplier` 1, no softcap). Selector walk, greedy: `pred = anchor`; for row i,
`score_j = unary_ij + <succ[cand_ij], pred_cb[pred] * (hidden_projection row_i)>`, `pred = cand_i argmax`.
The picks are the 7 drafts; `softmax(score)` at the pick is its probability (the window cut, below).

### The taps (checked off-card)

Public SGLang does not capture Qwen4's taps (the README needs `radixark/sglang-day0-qwen4`, not public).
llama.cpp's DFlash path (`src/models/qwen4exp.cpp` `hc_stream_mean`, `conversion/qwen.py`: `extract_layer_ids =
target_layer_ids + 1`) defines them: the input of layer L+1 = the residual after layer L, **the mean of the 4
hyper-connection streams**. In the engine: `x` ([T][hc][N]) right after `layer(L)` in `q4_layers`.
Checked on the CPU: `tools/qwen4_dflash/dump_taps.cpp` (llama.cpp CPU, the UD-Q4_K_XL GGUF) dumps them for a prompt
and its greedy answer; `dflash2_ref.py accept` drafts at every answer position with the numpy reference: see
"Verified off-card" in the report / commit log for the measured tokens per step.

## The engine (engines/qfn/src/qwen35)

New files, narrow hooks (the split + MTP work in `saguaro/opus-qwen4-split-mtp` touches the same file):

- `q36_dflash_load.{hpp,cpp}` host: config.json + safetensors (a small JSON reader), checks, BF16 -> GGUF Q8_0 blocks.
- `q36_dflash.{cuh,cu}` the GPU drafter `strata::qwen35::dflash::Drafter`: matrices Q8_0 tiled for QFN's `df2_gemm`
  (dp4a: sm_61+, HIP), QFN's small DFlash2 kernels (conv, rms + quant, norm + rope, K/V ring write, top-16, selector
  walk), a new attention kernel (any 4k query heads per key head, causal block, explicit context range), `tap_mean`.
- `q36_dflash_engine.cuh` (inside `struct Engine`): tap capture, gather across a split, ring pushes, `df_step`.
- `q36_dflash_serve.cuh` (inside `struct Serve`): `window_df4`, the batch window.
- Hooks in `q36_engine.cu`: the includes, `q4_layers` (capture), `process()` (push a prompt chunk's / decode step's
  rows), `run_rows` (a plain batch window's rows), `reset` / `copy_session` / `load_snap` (forget a session's ring),
  `commit` / `commit_rows` split-aware (the same hunks as 985c30523 on the split branch), `request()` (solo step),
  `window()` (batch), `warmup()`, `run()` (flags, load, INFO), the CLI `--tokens` loop.

### Memory (GPU of the head: card 0 alone, the last card on a split)

| | MiB |
|---|---|
| matrices, Q8_0 tiled (268 M values) | ~285 |
| selector codebooks BF16 | 243 |
| tap staging `[min(chunk, 2048)][5 N]` fp32 | 20 (512 chunk) .. 80 (2048) |
| draft logits 7 x 248320 fp32 + buffers | ~10 |
| ring per conversation (5 layers x K,V x 2064 x 2 x 128 fp32), allocated on first use | 10.6 |
| split: each other card holding a tap layer, its own `[cap][ntap_local N]` | 8..64 |

Loaded before the chunk rule and the expert placement, so both see it. The model card's 5120 B/token draft KV is
the full-context cache SGLang keeps; here only the 2048-window ring.

### Exactness

Drafts only propose. A step: the drafter's block for anchor x at position p -> the window `[x, d1..dD]` through
the target (`forward(.., verify)`) -> greedy: accept while the pick equals the draft; sampled: one draw per row
from its own logits with the request's RNG, the drafts before it in the history, accept while the draw equals the
draft (the MTP path's rule: the same draws in the same order as without drafting, so the output distribution is
the target's) -> `commit(a+1)` (GDN conv + recurrence over the kept rows' saved inputs), PLE history put back to the
kept rows, K/V / indexer cells past them overwritten later -> the kept rows' taps into the ring.
Greedy text = the text without drafting (the verify window's picks are the decode steps' picks, as with MTP).
SGLang's block verification (a joint rule over the window for sampled requests, needs q) is not used: the
per-row draw rule above is exact and needs no draft distribution; block verification could raise sampled
acceptance later.

The ring holds committed rows only (pushed after the decision), so a rejected draft needs no rollback in the
drafter. Each session's ring keeps `[lo, hi)`: a push at hi extends it, a rewind (restore point) keeps what later
rows did not overwrite, a gap / another conversation (reset, copy, load) starts it over; the block attends
`[max(s-2047, lo, hi-2064), min(s, hi))`. A missing context only costs acceptance, never correctness.

### Solo (`df_step`, the request alone; the CLI `--tokens` loop)

One drafter block (eager launches, ~70) -> window of D+1 <= 8 rows (`kVerify`) -> commit -> push.  D per step by the
measured cost (expected tokens: 1 + sum of the products of the per-position acceptance rates, over the verify window's
EMA time at D+1 rows + the drafter's block; a neighbour re-measured every 16 steps; `SAGUARO_Q36_DFLASH_SOLO_D=d` fixes
it) - a MoE verify row costs its experts, so the widest window is not always the fastest. `--dflash-drafts N`
caps D; `SAGUARO_Q36_DFLASH_CONF=P` cuts the window where the product of the selector's probabilities falls
below P (fewer rows when the drafter is unsure: a MoE verify row costs experts).

### 2-4 conversations (`window_df4`)

Like `window_spec4` (MTP): drafts per slot d (the same for every drafting slot) by expected tokens per ms - tokens
`sum 1 + p + .. + p^d` (p: the slot's decayed acceptance), time = the measured window time at its row count + one
drafter block per drafting slot (EMA) - within `kVerify` = 8 rows a window: 2 slots up to 3 drafts each, 3 slots
1-2, 4 slots 1. One drafter block per slot (sequential on the head's stream), ONE verify window over every slot's
rows (`run_rows`, groups), each slot keeps its accepted rows (`commit_rows`), PLE put back, taps pushed per slot.
`SAGUARO_Q36_DFLASH_BATCH_MAX` (default 4, 0 = alone only), `SAGUARO_Q36_DFLASH_BATCH_DRAFTS=d` fixes d.
The 8-row window is the cap on batch gains: DFlash2's long proposals pay solo and at 2; widening `kVerify` (row
tables, verify buffers, the rows-mode kernels above 8 rows) is the follow-up for 4.

### --split-gpus

The drafter on the last card (the head's). Each card's tap layers write its own buffer; after a forward the tail
copies the other cards' columns into its staging (`cudaMemcpy2DAsync`, card to card or through the host), the
other cards wait for those copies. The anchor's embedding: the first card embeds, handed to the last
(`handoff`). Verify windows run through every part; `commit` / `commit_rows` run each card's own GDN layers.

### HIP / sm_61 / pre-75

No tensor cores: dp4a GEMMs (QFN's, emulated where the arch has none), FP32 SIMT attention; the CUDA calls used
are in the HIP compat map (`tools/check_hip_compat.py`), no sm_70+ intrinsics (`tools/check_pre75.py`).
T4 FP16 tensor-core GEMMs (WMMA) are a later speed step if the drafter's ~1.2 ms of Q8 weights + the head show up.

### Counters

Start: `saguaro q36: Qwen4: DFlash2 drafting on (...)`, `saguaro dflash: <dir>: ... MiB of VRAM`; served:
`INFO drafter=dflash2 dflash_drafts=N` (the server's `/health` capabilities `drafter`); per request the DONE
line's accepted / offered and `drafts accepted A of O` on stderr; a batch slot's `DFlash2 drafts accepted` at its
end, `SAGUARO_Q36_DFLASH_LOG=1` every 64 windows; the CLI line `DFlash2 D drafts: A of O accepted (P%), S steps, T
tokens a step, drafter X ms a block`.  The MTP card tools take it as they are (`tools/qwen4/mtp_check.py`,
`mtp_speed.py` with `--extra "--dflash DIR"`: the engine then loads the drafter instead of the block, `--spec d` caps
its drafts, `--spec 0` keeps it loaded without drafts, and the `SAGUARO_Q36_MTP_BATCH_*` names stand in for
`SAGUARO_Q36_DFLASH_BATCH_*`).

## Verified off-card (2026-12-04)

- Taps: llama.cpp on the CPU (`tools/qwen4_dflash/dump_taps.cpp`, the UD-Q4_K_XL GGUF, greedy, thinking on) + the numpy
  reference drafting at every answer position: code prompt (159 anchors) 3.00 tokens per verify step at 7 drafts
  (a greedy walk 3.08; by drafts verified: 1 1.74, 2 2.26, 3 2.57, 4 2.76, 5 2.89, 6 2.96, 7 3.00); prose (the first 51
  anchors) 4.47 at 7 drafts (1 1.94, 3 3.24, 5 4.04). The MTP block keeps ~2 on this model. (The model card's 4.35-4.66
  are SGLang on the NVFP4 target over GSM8K / MATH / code sets.)
- `q36_dflash_test`: the C++ loader + a CPU forward in the GPU path's order against the reference's block at anchor 60
  of the code dump: BF16 weights 5e-7 relative, the same 7 picks; the GPU's Q8_0 weights cosine >= 0.99987 per row, the
  same 7 picks.
- Builds: sm_75 (CUDA 13.1) strata-q36 + q36_dflash_gpu_test; HIP: ROCm clang -fsyntax-only of q36_dflash.cu clean,
  q36_engine.cu the same 4 errors as the base commit (cuBLAS names this syntax run does not map); check_hip_compat /
  check_pre75 clean. sm_61 not compiled here (CUDA 13.1 has no compute_61): the kernels are dp4a / FP32 only.
