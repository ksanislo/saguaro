# Gemma 4 (26B-A4B MoE and 31B dense) in Saguaro - roadmap

PLAN-n3-gemma4.md, Saguaro 1.3, dev base (HEAD 63c8b66cc). Planning only: no engine code, no GPU,
no model downloads. The Gemma 4 model graph cited throughout is the frozen llama.cpp ground truth in
`ref/gemma4/` (provenance + companion facts in `ref/gemma4/README.md`); the parity bar every phase is
held to is `ref/REPORT-a2-parity-127.md` (with `ref/REPORT-a1-engine-parity.md` behind it).

## 0. What is evidence and what is not

The plan points at `/data/llm/ref/basalt`, `/data/llm/ref/strata-main`, `/data/llm/llama.cpp-latest`
and `/data/llm/ref/polystrata`. Those paths are off-limits from this worktree, so nothing in this
roadmap quotes them directly. What this worktree DOES hold:

- `ref/gemma4/` - llama.cpp's `gemma4.cpp`, `gemma4-assistant.cpp` and the mtmd `gemma4v/a/ua/uv`
  graphs, re-extracted from our own history (branch `saguaro/hy4`, `engines/hy4/third_party/strata-llama`,
  llama.cpp pin `3cf03257f...`, byte-identical to upstream). `engines/qfn/third_party/ggml/VERSION.txt`
  pins the SAME commit: our QFN engine's ggml and that model code come from one tree.
- `ref/upstream-llama.cpp/` (llama.cpp `272aad8b9`, HEAD): the newer vocab side (`tokenizer_model
  "gemma4"`, `LLAMA_VOCAB_PRE_TYPE_GEMMA4`, the EOG trio) and `models.h`.
- Basalt: unreadable from here; the plan says MIT, Blackwell sm_120 + NVFP4 only - reference for
  model logic, never kernels. PolyStrata: unreadable from here too; per the plan its `engine/src/poly`
  (~64K lines, CUDA incl. sm_60/70/75 + HIP, one/two cards) already runs `gemma4.cpp` (26B-A4B). Its
  kernels target exactly our card generations. A **pending task** (needs a worktree that may read it):
  audit poly's gemma4 implementation and speed rows against this roadmap and against ours, and port
  where it beats writing new kernels. Everything below is written so that a port slots into the same
  phases.

Everything numeric about Gemma 4 itself that is not quoted from `ref/gemma4/` or `ref/upstream-llama.cpp/`
is marked *estimate*; per-model hparams (window size, pattern, dims, vocab, expert counts, trained
context) are only confirmable from a real GGUF's metadata keys - a phase-0 step.

## 1. The architecture, as it matters to an engine

### 1.1 Two arches, four sizes

`gemma4` and `gemma4-assistant` are separate GGUF arch strings (`LLM_ARCH_GEMMA4`,
`LLM_ARCH_GEMMA4_ASSISTANT`, ref/gemma4/README). The trunk size rides the layer count
(ref/gemma4/gemma4.cpp:27-33): **30 layers = 26B-A4B** (MoE, ~4 B active), **60 = 31B dense**,
35 = E2B, 42 = E4B (the "edge" variants, always causal, :22-26). One engine covers all four: the
loader keys everything off `n_layer` and the metadata; E2B/E4B are free rows for the fit tool once
the two named sizes run.

### 1.2 Attention pattern: hybrid SWA + a shared-KV tail

- Per-layer, not periodic-by-rule: the GGUF carries an explicit array
  `gemma4.attention.sliding_window_pattern` (bool per layer, `is_swa(il)`), with the window size in
  `attention.sliding_window` (gemma4.cpp:4-6,15). SWA layers window; the others are global.
- **Shared-KV tail layers**: `attention.shared_kv_layers` = N; the LAST N layers carry no K/V tensors
  and attend over earlier layers' caches. In llama.cpp those layers build attention with K/V = null
  (gemma4.cpp:269-274) and the memory layer maps them to a preceding cache: a tail layer on a global
  row reuses cache `n_layer_kv_from_start - 1`, one flagged SWA reuses `- 2` (the reuse lambda,
  strata-llama `src/llama-model.cpp:2658-2668`). Engine consequence: KV is paid for only by
  KV-owning layers, and the attention kernel must be able to bind a layer to **another layer's**
  cache - the same plumbing the assistant drafter needs (1.7).
- `swa_type` is STANDARD (plain window, not chunked/symmetric); token embeddings enter scaled by
  `sqrt(n_embd)` and image-embedding rows are NOT (gemma4.cpp:163-164 - keep that branch for the
  picture phase).

### 1.3 Shape and RoPE differ by layer type

- Head dims differ per class: `attention.key_length_swa` / `value_length_swa` vs the global
  `key_length`/`value_length`; hparams keep `n_embd_head_k_full/_swa`, `n_rot_full/_swa` and the
  accessors switch on `is_swa(il)` (strata-llama `llama-hparams.h:78-86`, `llama-hparams.cpp:110-152`).
  `k != v` per class is rejected - k == v always (:42-47). **Every attention/MV kernel must be
  templated on the head dim and RoPE length, not built once for the model.**
- RoPE differs per class too: global layers use the global base AND per-layer `rope_freqs` factors
  (proportional RoPE, gemma4.cpp:93-97,201-205); SWA layers use `rope.freq_base_swa`
  (`rope_freq_base_train_swa`, strata-llama `llama-model.cpp:2252`) and no factors. Elastic YaRN past
  the trained length (house rule) must therefore scale **two bases**, and any re-rotation of stored
  rows (the Ling pattern, src/ling/ling_model.cu:638-647) must rotate both cache classes.
- `f_attention_scale = 1.0` - no pre-attention scaling (gemma4.cpp:11).

### 1.4 Norms - the exactness list

Unusually norm-heavy; each is a parity test against the llama.cpp CPU reference (the
`canonical_xcheck` / `ref_*.py` habit):

- per-head RMS Q-norm and K-norm (`attn_q_norm`, `attn_k_norm`, sized `{n_embd_head}`);
- **V is RMS-normed weight-less** (`ggml_rms_norm(Vcur, eps)`, gemma4.cpp:256) - no other of our
  engines does this;
- pre-attn norm, **post-attn norm before the residual add** (`attn_post_norm`, :282-288), pre-FFN
  norm, post-FFN norm (`ffn_post_norm` = GGUF `blk.%d.post_ffw_norm`), MoE-side extra norms
  (`pre_ffw_norm_2`, `post_ffw_norm_1/2`), PLE post-norms, final `output_norm`;
- optional scalar **`blk.%d.layer_output_scale`** multiply at the very end of each layer (:391-395);
- final-logit softcap when `final_logit_softcapping` is set: scale → tanh → scale (:426-430);
  (no attention softcap in the text model - `attn_logit_softcapping` is not read for gemma4);
- FFN activation is **GeGLU** (`LLM_FFN_GELU` + `LLM_FFN_PAR` - gelu(gate·x) ⊙ up·x, :299-304,351-356);
- `wqkv` fused is optional; **`wv` optional - when absent, V = K** (weight-tied K/V, :77-83,245-247);
- bidirectional attention is possible on SWA layers only (`LLAMA_NON_CAUSAL_TYPE_SWA_ONLY`,
  :22-26 - HF `use_bidirectional_attention: "vision"`): SWA layers go bidirectional over picture
  spans, global layers stay causal; E2B/E4B never do. This is a mask-builder feature for the picture
  phase - all our FA kernels assume causal.

### 1.5 MoE shape of 26B-A4B (30 layers)

Per MoE layer (presence of `blk.%d.ffn_gate_inp` decides, :110-111):

- **Router on its own input**: not the normed residual - it RMS-norms `attn_out` weight-less, scales
  by `1/sqrt(n_embd)`, multiplies by a per-token-gate weight `ffn_gate_inp.scale`, then the router
  mm (:316-321). Different from every engine today (ds4/ling/qfn all route on the ffn_normed input).
- **Softmax gating, no bias, top-k** (`build_moe_ffn(..., n_expert, n_expert_used, LLM_FFN_GELU,
  true, 1.0f, SOFTMAX, ..., exp_probs_b = nullptr)`, :323-337); per-layer `n_expert_used_arr` and
  per-layer `expert_feed_forward_length` array (`n_ff_exp_arr`) - expert width may vary by layer.
- **A dense shared expert on every MoE layer** (the ordinary FFN, own norm path, :293-308), summed
  after each is post-normed (:338-344).
- Experts are GeGLU too, with per-expert scales (`ffn_gate_up_exps` fused or gate/up/down +
  `ffn_down_exps_s`) - the MUL_MAT_ID shape our expert kernels already read.
- 31B dense: same trunk with no router/expert tensors at all (:345-358) - one code path, the dense
  branch.

### 1.6 Per-Layer Embeddings (PLE) - the genuinely new piece

A second embedding system (present iff `embedding_length_per_layer_input` > 0, :57-61,134-139,
:440-498):

- a big table `per_layer_token_embd` `[n_epl*n_layer, n_vocab]` (READ_LAZY in llama.cpp) plus a model
  projection `per_layer_model_proj` `[n_embd, n_epl*n_layer]` + norm;
- at input: `model_proj(tok_embd)` scaled 1/sqrt(n_embd), RMS-normed, **added** to the token's table
  row (scaled sqrt(n_epl)), all scaled 1/sqrt(2) (:478-493);
- per layer i: a slice of that per-token vector is gated by `gelu(blk.%d.inp_gate · x)`, multiplied,
  projected by `blk.%d.proj`, post-normed, and added as an extra residual (:367-389).
- Memory: the table is a second embedding matrix, `n_vocab × n_epl × n_layer` - for vocab ~262k,
  n_epl 256-512 *estimate*, 30 layers ≈ 2-4 B params. It needs quantization and a quantized
  `get_rows`/gather path (new for us). Per-token cost: one big gather + gelu + small mms per layer -
  bandwidth, not flops; T4 decode needs it kept near the card (ik2-style VRAM tier for it, phase 2).

### 1.7 The assistant drafter, and how it differs from MTP

`gemma4-assistant` is a **separate GGUF** (`nextn_predict_layers` = its layer count, usually 1):

- it has **no K/V tensors and no K/V projections** - only `wq` + q-norm (gemma4-assistant.cpp:59-63);
  its attention binds **the target model's own last two caches**: a SWA layer maps to the target's
  `n_layer-2` cache, a global layer to `n_layer-1` (share lambda, strata-llama `llama-model.cpp:
  2687-2705`, through `cparams.ctx_other`, `llama-context.cpp:146-149`).
- input per step: `concat(target tok_embd(token) × sqrt(n_embd), h_prev)` → `nextn.pre_projection`
  (:111-119); output: tied-vocab logits plus `h_next = nextn.post_projection · cur`, which is fed
  back as the next step's `h` (:190-198). The target exposes exactly that `h`: the post-`output_norm`
  hidden state as `t_h_nextn` (gemma4.cpp:409-414), and the "MTP target" plumbing
  (`embeddings_nextn_masked`) keeps every row when a drafter needs them (:276-281, 416-418).
- `masked_embd_centroids/ordering` exist as optional tensors but the graph does not read them -
  ignore, or note for a future masked-embedding variant (:39-40).

Versus our MTP (qfn/ling) and DSpark/DFlash (ds4/glm): MTP nextn layers live in the TARGET file with
their own draft K/V and enorm/hnorm; the assistant is a separate file, keeps **no draft cache at
all** (it re-attends over the target's final caches each draft step - draft cost is Q + one layer,
cache reads only), and its recurrence is one projected hidden vector, not a second attention state.
Consequences for us: (a) no draft-KV memory or elastic growth for the drafter - good; (b) the draft
step's attention reads caches that the trunk's defrag/elastic/YaRN machinery moves - the drafter's
binding must follow, like the shared-KV tail's; (c) the verify/accept loop is the same one
`ling_drafting.hpp` / ik2 draft already implement, and the `--drafting auto|on|off` choice + first-run
measurement already has a home pattern (src/ling/ling_drafting.hpp:1-12).

### 1.8 Tokenizer and end markers

`tokenizer_model == "gemma4"`: SPM-style BPE - spaces become `▁`, raw UTF-8 byte tokens (`<0xXX>`,
`byte_encode = false`), a newline-splitting pre-tokenizer exception, `escape_whitespaces = true`
(ref/upstream-llama.cpp/llama-vocab.cpp:528-536, 637-643, 2232-2235). **BOS is forced on** even if
the GGUF says otherwise (:2651-2657) - our pack/setup must not offer an add-bos=0 config that
silently lies. EOG set: `<eos>`, `<turn|>`, `<|tool_response|>` (:2907-2911) - three stop tokens;
the `end_marker.py` card check and the sampler's EOG list must carry all three. The chat template
rides the GGUF `<turn|>`-style markers like every engine today.

### 1.9 The towers (vision; audio for completeness)

- **Vision (gemma4v)**: input normalized to [0,1] via `scale_bias 2,-1`, patch conv (no bias), x/y
  additive position tables, ViT with RMS norms and **half-split NeoX 2D RoPE** (first dim-half gets
  pos_x, second pos_y, ref/gemma4/mtmd-gemma4v.cpp:45-73), an **avg-pool pooler** (kernel = n_merge),
  `std_bias/std_scale`, then RMS + `mm_input_proj` (Gemma4MultimodalEmbedder). `Gemma4ClippableLinear`
  clamps input and output around some mms (`clamp_info_map`, :120-132) - activation-range quant noise
  control; the tower's quants must respect those clamps.
- **Unified variants** (gemma4uv/ua) are embedder-only (no ViT / no audio net) - for models that feed
  pre-embedded features. Out of scope for our packs.
- **Audio (gemma4a)**: a Conformer (chunked local attention with Transformer-XL-style RPE, softcap
  50, depthwise causal conv). The plan's scope is text + pictures; note it, don't schedule it.

## 2. Recommended home

**A new native engine `src/gemma4` (`saguaro-gemma4`), built the way ling/ik2 were** - on the shared
pieces (`maya_engine` / `maya_kernels` / `maya_kernels_cpu` / `maya_prefill` / `maya_spec`, the
serve line protocol of serve/server.py, `fatal_trace.hpp`, the VMM elastic pattern of
src/ling/ling_elastic.hpp + hy4's HIP granules, the ik2 expert-tier/offload machinery), with the
graph spec transcribed from `ref/gemma4/gemma4.cpp` the way `ref/glm.py` was for ik2/GLM, and CMake
targets mirroring `saguaro-ik2` (CMakeLists.txt:1318).

Why the ik2 skeleton and not a reused engine core:

- Gemma 4 is an **ik2-class model**: 26 B (and 31 B) for one or two 16 GB cards, standard
  dense attention (no MLA / KDA / linear-attention core to inherit), GQA MoE, a drafter, a vision
  tower, trained context likely in the 128K-1M class. ik2 already carries every machine feature the
  parity audits rank: elastic K/V start-step + grow (ik2_main.cu:553-565 region per a2 row),
  keepread/pause words, slots, Pascal second-class kernels (`arch_class()` ik2_kernels.cu:7704,
  ik2_pascal.cuh), T4 measured, HIP measured, Windows, vision by GENI rows from the pinned-llama.cpp
  `maya-vision` reader.
- **Reusing the QFN (Strata) core is the cheap bridge, not the home**: its ggml is pinned at
  `3cf03257f...` (engines/qfn/third_party/ggml/VERSION.txt), and at that very commit llama.cpp already
  carries `llama_model_gemma4` + `gemma4-assistant` + mtmd `gemma4v` - so a QFN-style driver over
  that pinned model code would run Gemma 4 text (and its pictures through the existing
  build-vision-qfn reader) with almost no new kernels. That is exactly why the phase order below
  front-loads a metadata/spec step and keeps phase 1 honest: the pinned llama.cpp graph is the
  reference we can diff against on CPU, and it is where a PolyStrata port would land too. What QFN's
  core does NOT give us is the house engine: iq pack paths, elastic VMM under our env switches, the
  card-test rows, the MODELS/SPEEDS/README shape. Home stays src/gemma4.
- **Basalt: reference for model logic only** (Blackwell/NVFP4, per the plan) - never its kernels.

Phase 0 should also decide the pack family: Strata SQ-xx packs (ik2-style) as Maya quants +
community GGUF quants read in place (unsloth-style), same dual offering as ik2.

## 3. Which kernels carry over, and what is new

Carry over, with the anchor in our tree:

- **MoE / expert path**: ik2 expert kernels + tiers (`ik2_kernels.cu` arch classes, `ik2_off.cu`,
  `ik2_lane.cpp`), ds4/hy4 MMQ prefill (`src/prefill/moe_mmq.cu`, `moe_fused_rdna4.cu`), the shared
  CPU IQ rows (AVX1/AVX2/AVX512: src/kernels/cpu). MUL_MAT_ID shapes already fused (gate_up fused or
  gate/up/down + scales); add the softmax-top-k router variant (router_sigmoid/top10 parity kernels
  exist in src/kernels - a softmax variant + the router's own norm/scale chain is host-testable).
- **T4 sm_75**: ik2's class-75 kernels are the measured T4 baseline; DS4's lesson applies - int8
  m16n8k32 MMQ split as four m8n8k16, FP16-only TC prefill, attention sized to 64 KB smem
  (a2 row, ds4_kernels.cu cites); FP16 wmma prefill attention from glm_batch.cu; EXL3 wmma sm_70/75
  (kernels/cuda/exl3.cu) if an EXL3 row is ever offered. No BF16 TC - keep the vision tower FP16
  (the HY4_VISION_F16 lesson).
- **P40 sm_61**: ik2's Pascal token-path kernels (ik2_pascal.cuh; `MIN_CC = 60` tools/ik2_fit.py:39)
  and the DP4A/vmad rows (kernels/cuda/glm_fast.cu per the a2 row); the 4-KB kernel-param guard for
  EXL3-style wide kernels. Second class, same wording as ik2's.
- **AMD RDNA3/4 (RX 9070 XT, gfx1201)**: ik2/hy4's HIP paths wholesale - hip VMM granules (the G20
  shapes), `ik2_rdna.inc`, hipblaslt, the RDNA4 fused expert prefill; ik2's AMD measured row is the
  fit-tool starting point.
- **Metal (M2 Max)**: two doors. (a) The ggml door: at the pinned commit the whole gemma4 graph is
  plain ggml ops (rms_norm, rope, gelu, get_rows, pool_2d, mul_mat_id), so a Maya-Metal/GGUF build
  like `src/metal/glm_metal*` gets text almost free - the pragmatic M2 row. (b) The qfn/metal native
  engine is a much later port; schedule (a).
- **Vision**: the picture reader is already ours to reuse - the pinned llama.cpp mtmd at
  `3cf03257f` includes `gemma4v` (ref/gemma4/README), and engines/qfn/tools/vision builds
  strata-vision from exactly that pin. ik2's GENI protocol (ik2_main.cu:2108 - encoder rows as F32
  records) is the merge path.
- **Attention plumbing to modify**: SWA ring cache + "KV-less layer reads another layer's cache"
  (shared-KV tail + drafter) - the drafter-cache-sharing design has no analogue in our engines today
  and is the single most custom piece; V weight-less RMS norm; two rope bases + per-layer freqs in
  one decode kernel; per-layer variable d_head (kernels templated, not hardcoded); final-logit
  softcap in the sampler path (sampler_parity test).
- **New kernels (small)**: PLE gather+gelu+mul+proj chain, incl. quantized gather from
  `per_layer_token_embd`; layer_output_scale fold (likely free in existing epilogues).

## 4. Phases - merge-sized, each with its card test

Every phase ships the house extras for what it touches (README/MODELS rows, SETTINGS.md keys, fit
tool, tests) - a2's table is the standing checklist; nothing below gets a GPU run from a worker run:
those are manager card tests, named per phase (tools/card_tests: `pause.py`, `save_restore.py`,
`end_marker.py`, `elastic_start.py`, plus `slot_api_image_test`-style picture checks and bench rows).

- **P0 - spec and skeleton (no GPU code).** A `ref/gemma4.py` transcription of the graph (the ref/glm.py
  habit, citing ref/gemma4/*.cpp by line); GGUF metadata reading + a synthetic tiny-gemma4 GGUF writer
  (the glm_synth_gguf/glm_big_fixture pattern) so CPU parity tests exist before any card; dump the
  real hparams from a public GGUF's metadata keys ONLY (gguf_reader, no weight download) to fill:
  pattern array, window, shared_kv_layers, head dims per class, both rope bases, vocab, expert counts
  + widths, n_epl, trained context, softcap value. Also: the PolyStrata audit (outside this worktree).
  Tests: host tests + the parity harness against llama.cpp CPU (the pinned tree builds CPU); no card
  test owed. Deliver the memory tables of section 5 with real numbers.
- **P1 - text, one conversation.** Loader (pack + GGUF-quant read-in-place), full trunk incl. MoE,
  hybrid KV (SWA ring + shared-KV tail), PLE, softcap, gemma4 tokenizer (BOS always, EOG trio), serve
  line protocol (READY `stop`, ERR-per-request, fatal trace, `new_read=`/`read_ms=` on PP lines -
  the a2 "misses", none of them optional for a new engine), `tools/gemma4_fit.py`, setup family +
  README/MODELS/SPEEDS rows (SPEEDS empty until measured). Card tests: smoke bench on 1x T4 and the
  RX 9070 XT; `end_marker.py`.
- **P2 - several conversations + saves + pause + elastic context.** `--parallel` multi (the ik2/ling
  multi shape), READY `stop pause keepread multi=n` from day one, slots/keep on disk + RAM,
  elastic K/V (VMM start-step + grow, CUDA and HIP), host-elastic K/V, YaRN past the trained length
  with BOTH rope bases (the ling re-rotate pattern), menu to 1M in the fit tool. Card tests:
  `pause.py` both modes, `save_restore.py`, `elastic_start.py`, the greedy parity of a paused/cut
  conversation vs control, mem-vs-ctx at the 1M menu point.
- **P3 - pictures.** strata-vision reader for the gemma4 tower at the engine pin (gemma4v graph
  already exists there; the clippable-linear clamps ride the tower build), GENI merge like ik2, the
  image-row embedding branch (no sqrt(n_embd) scaling), padding-token PLE rows (gemma4.cpp:456-469),
  and the bidirectional-over-images SWA mask if the checkpoint config sets
  `use_bidirectional_attention: "vision"`. Card test: image smoke + the image slot tests on one T4,
  one 9070 XT, P40.
- **P4 - the drafter.** gemma4-assistant GGUF load; draft loop sharing the target's last two caches
  (attention bind + defrag/elastic/YaRN following), h-recurrence, verify/accept on the existing
  spec controller (src/spec), `--drafting auto|on|off` with the first-run measurement (ling's
  pattern). Card test: drafting-on vs off answer identity (greedy) + measured speedup rows, pause
  with drafter on (keepread must still stand).
- **P5 (optional) - E2B/E4B rows and the Metal GGUF door.** Same arch, different layer counts; the
  Maya-Metal build from P0's synthetic fixture if the audit says it is cheap.

## 5. Memory fit per model and quant (ESTIMATES - recompute in P0 from real GGUF metadata)

No model download was allowed, so these use the architecture's parameter classes and our shipped
pack anchors: for 26B-class models our family already produces SQ-10/SQ-15/SQ-20 ≈ 10.5 / 14.4 /
19.4 GB and a UD-Q4_K_XL ≈ 18.3 GB incl. vision (docs/MODELS.md, Inkling 2 Mini row). Weight bytes
scale as bpw × params / 8; KV bytes = (KV-owning global layers × n_head_kv × d_head × 2 (K+V) ×
bytes × ctx) + (KV-owning SWA layers × same × min(window, ctx)) - the shared-KV tail and the SWA
windows are the savings; PLE table adds vocab × n_epl × n_layers × bytes on top (a second embedding
matrix - do not forget it in the packs' totals).

Assumed example KV shape (TO CONFIRM): 26B-A4B, 6 of 30 layers global owning KV, 8 kv heads × 128,
fp16, window small: ≈ 25 KB/position → ~3 GB at 131K, ~24 GB at 1M (halve with int8 KV, halve
again with q4); 31B dense with all 60 layers global: ≈ 250 KB/position → ~32 GB fp16 at 131K -
the dense model NEEDS windowed/int8 KV or shorter contexts (confirm the 60-layer pattern first; if
it is also hybrid SWA, the numbers fold toward the 26B row).

| Machine | 26B-A4B | 31B dense |
| --- | --- | --- |
| **1x T4 16 GB** | IQ2/IQ3_S class (~7-13 GB) + PLE + ~2-4 GB KV at 32-131K: runs; SQ-20/Q4 class: only ik2-style with most experts kept in the RAM tier (decode pays PCIe); 1M needs the elastic menu + int8/q4 KV and even then T4's 16 GB says a few hundred K at most | not a one-T4 model at Q4+ (weights alone ~19 GB); IQ2 (~9 GB) text-only at ≤32K with windowed KV: maybe, second class |
| **2x T4 (split, the ik2 plan_two layout)** | SQ-20/Q4 class fits with the split + KV; measured anchor: Inkling 26B 72 tok/s at Q4 (SPEEDS) | IQ3_S (~15 GB) at 32-131K with q8 KV; Q4 class with the split |
| **4x T4** | everything up to Q5/Q8 except 1M KV | Q4/Q5 at ≥131K; Q8 text-class contexts; 1M wants q4 KV |
| **RX 9070 XT 16 GB** | same bytes as the T4 rows, ik2 measured class (~71 tok/s Q4 26B) | IQ2/IQ3_S as the one-card rows |
| **P40 24 GB** | IQ3_S comfortable at 131K-262K + experts in VRAM; SQ-20 with a thin expert tier (ik2 P40 second-class wording) | IQ2/IQ3_S at 32-131K, q4/q8 KV, Pascal second class |
| **M2 Max** | 32 GB: IQ3_S/Q4 through the Metal GGUF door (weights ~12-16 GB + PLE + KV to ~128K); 64-128 GB: Q8 and the 1M menu | 64 GB: Q4/Q5 comfortable, Q8 ~33 GB weights tight with KV; 128 GB: everything but 1M fp16 KV |

E2B/E4B (35/42 layers, dense attention, smaller) fit one 8-12 GB card - free rows.

## 6. License note for the README (per the plan)

Saguaro is MIT, "each model keeps its own licence" (README.md:80). Gemma models ship under the
**Gemma Terms of Use** - commercial use allowed under an Acceptable-Use / restrictions clause,
unlike our MIT/Apache models and unlike the Qwen/MiniMax/Hy community licenses. The house pattern
applies: add `LICENSE.gemma4` (the exact ToU text from the model card - verify at pack time, cite its
version), link it in README.md's licenses summary and in the MODELS.md row's `Model · [Gemma Terms of
Use](../LICENSE.gemma4)` cell, and keep NOTICE.md updated. Redistribution constraints of the ToU
(onward license, acceptable use) must be checked before we host any pack.

## 7. Risks

1. **PLE**: a second, huge, quantized embedding gather per layer; untried in our kernels; a decode
   bandwidth cliff on T4. P0 measures it on the synthetic fixture before P1 commits to layout.
2. **Per-layer shape variance** (two d_head, two rope bases, per-layer expert widths) against
   kernels that assume one shape; ik2's arch-class dispatch helps, but attention/MV instantiation
   count grows - binary size and compile time on T4/P40 builds.
3. **Exactness**: V-norm, post-norms before residuals, router-on-attn_out, softcap, the `sqrt(n_embd)`
   token-vs-image scaling - each is a silent-answer-drift if skipped; the P0 CPU parity harness
   against pinned-llama.cpp CPU is the safety net; greedy end-marker trio too.
4. **Shared caches**: the drafter and the KV-less tail layers read caches that the elastic/VMM/defrag
   machinery moves (ik2/ling/hy4 all grow K/V under VMM); a stale binding is a wrong answer, not a
   crash - a targeted card test belongs in P2/P4 (same class as the a2 RF1 reused-position bug).
5. **YaRN across two rope bases + re-rotation** of both cache classes past trained length; Ling's
   crossing re-rotate is the pattern but with twice the state.
6. **Bidirectional SWA for pictures** (if the checkpoint sets it): our FA kernels are causal-only;
   the mask builder is the long pole of P3.
7. **Unknowns until P0**: trained context length (sets whether "1M" is native or YaRN extrapolation -
   the same open question a2 left for DS4/MM3), window size, pattern, vocab, PLE dims, and whether
   the 31B is fully global-attention (memory blow-up) or hybrid.
8. **PolyStrata port risk**: its kernels may be better than what we write, but its license/tree must
   be checked (MIT per the plan) and its engine's assumptions may not match the house protocol; the
   audit is a prerequisite of P1's kernel plan, not a fallback discovered mid-P1.
9. **Basalt temptation**: it "already runs" Gemma 4 - on Blackwell/NVFP4 only; nothing from it enters
   our kernels (plan's own rule).

## 8. Open questions (feed P0)

1. The real hparams (the list in P0) - everything in section 5 stands on them.
2. Does the shipped 26B-A4B config set `use_bidirectional_attention: "vision"`? P3 shape depends.
3. Is `gemma4-assistant` the only drafter Google ships (no MTP block in the target GGUF)? The graph
   says the target carries no nextn tensors of its own - confirm on a real GGUF.
4. Pack strategy: Strata SQ packs (ik2-style) plus which community quants to read in place; does PLE
   table get its own quant treatment (READ_LAZY + IQ gather) in the pack format?
5. PolyStrata audit verdict - port its gemma4 kernels or write ours on the ik2 classes?
6. Is the 31B's 60-layer stack hybrid SWA too, or all-global? Decides whether 31B is a 2-card or
   4-card story on 16 GB cards.
