# Gemma 4 (26B-A4B MoE, 31B and 12B dense) in Saguaro - roadmap

PLAN-n3b-gemma4-refs.md, Saguaro 1.3, dev base (HEAD c13dfb561). This is the n3 roadmap
(`ref/ROADMAP-gemma4.md`, kept in git for the diff) revised against the two reference trees the
manager seeded: `ref/polystrata/` (PolyStrata's strata-poly engine - the family our ik2 came from -
and its already-running Gemma 4 port) and `ref/basalt/` (Basalt's Blackwell-only Gemma 4 adapter:
model logic, measured memory and speed tables). Provenance of every seeded file is in its README;
the parity bar stays `ref/REPORT-a2-parity-127.md` (with `ref/REPORT-a1-engine-parity.md` behind it),
and the frozen llama.cpp graph `ref/gemma4/` is still the ground truth for the model itself.

## 0. What is evidence and what is not

- `ref/gemma4/` - llama.cpp's `gemma4.cpp`, `gemma4-assistant.cpp` and the mtmd `gemma4v/a/ua/uv`
  graphs, re-extracted byte-exact from our own history (97b9526ae), the llama.cpp pin `3cf03257f...`
  that `engines/qfn/third_party/ggml/VERSION.txt` also pins.
- `ref/upstream-llama.cpp/` (llama.cpp `272aad8b9`, HEAD): the vocab side (`tokenizer_model
  "gemma4"`, `LLAMA_VOCAB_PRE_TYPE_GEMMA4`, the EOG trio at llama-vocab.cpp:2909-2911) and `models.h`.
- `ref/polystrata/` - PolyStrata's `engine/src/poly/gemma4.{hpp,cpp}` (the architecture class),
  `engine.hpp`/`runtime.hpp` (the shared engine base) and its `gemma4.md` user page with measured
  rows. Its bytes came in from the manager's reference clone and cannot be cmp-checked from this
  worktree (README); nothing here was edited. Where this roadmap cites it, the cite is the seed.
- `ref/basalt/` - Basalt's `gemma4.md` model page and its `src/models/gemma4/` (pack geometry,
  prompt/decode paths, vision plan, drafter, parity tests). Blackwell-only (FP8/NVFP4/MXFP8 tensor
  cores, its own pack format): per the plan its value is model logic and measured facts, never
  kernels.

Everything numeric below that is not quoted from one of those four trees is marked *estimate*;
what remains unconfirmed after this pass is listed in section 8, and a phase-0 step reads it from a
real GGUF's metadata keys.

## 1. The architecture, as it matters to an engine

### 1.1 Two arches, five sizes

`gemma4` and `gemma4-assistant` are separate GGUF arch strings (`LLM_ARCH_GEMMA4`,
`LLM_ARCH_GEMMA4_ASSISTANT`, ref/gemma4/README). The trunk size rides the layer count
(ref/gemma4/gemma4.cpp:27-33), and the two reference engines agree on the shipped sizes
(ref/basalt/gemma4.md:13-17):

| Size | Layers (SWA, full) | Width, dense MLP | Experts |
| --- | --- | --- | --- |
| **26B-A4B** | 30 (25, 5) | 2,816, 2,112 | 128 of width 704, top 8 |
| **31B** | 60 (50, 10) | 5,376, 21,504 | none (dense) |
| **12B** | 48 (40, 8) | 3,840, 15,360 | none (dense) |
| E2B / E4B | 35 / 42 | smaller, always causal (gemma4.cpp:22-26) | - |

The 12B is "Gemma 4 Unified": no vision tower, a patch embedder straight into the text model and an
audio projection, neither of which Basalt converts - its pack reads text only
(ref/basalt/gemma4.md:28-30). One engine covers all sizes: the loader keys everything off
`n_layer` and the metadata; E2B/E4B and the 12B text-only row are free rows for the fit tool once
the named sizes run.

### 1.2 Attention pattern: hybrid SWA + full layers (no shared-KV tail in practice)

- Per-layer, not periodic-by-rule: the GGUF carries an explicit bool array
  `gemma4.attention.sliding_window_pattern` (`is_swa(il)`, gemma4.cpp:4-6; read as bools by
  ref/basalt/gemma4/pack.cpp:56), with the window size in `attention.sliding_window` - **1,024**
  (ref/basalt/gemma4.md:36; required non-zero by both loaders, pack.cpp:85, poly gemma4.cpp via
  `must`). The shipped pattern is 5:1 - every fifth layer full (the layer counts in 1.1).
- **Shared-KV tail layers** (`attention.shared_kv_layers`, the last N layers carrying no K/V and
  attending over earlier caches) exist in the llama.cpp graph (gemma4.cpp:269-274, the reuse lambda
  at strata-llama `src/llama-model.cpp:2658-2668`) - but **no shipped size carries them**:
  PolyStrata's loader refuses the key outright ("layers that read another layer's keys and values",
  ref/polystrata/engine/src/poly/gemma4.cpp:89-90). The loader should transcribe the graph and
  refuse the key the way PolyStrata does; the plumbing note survives only for the drafter (1.7),
  which does read another layer's caches.
- `swa_type` is STANDARD (plain window, not chunked/symmetric); token embeddings enter scaled by
  `sqrt(n_embd)` and image-embedding rows are NOT (gemma4.cpp:163-164 - keep that branch; Basalt
  states the same for picture rows, ref/basalt/gemma4/vision.hpp:6).

### 1.3 Shape and RoPE differ by layer type

- Head dims differ per class: global `attention.key_length` vs SWA `attention.key_length_swa`
  (poly gemma4.cpp:49-50). **The two reference readers disagree on the full layer's key name**:
  Basalt reads `attention.key_length_full` and `attention.head_count_kv_full` for the full class,
  and plain `key_length`/`head_count_kv` for the SWA class (pack.cpp:50-53), while PolyStrata reads
  plain `key_length` for the full class and `key_length_swa` for SWA (gemma4.cpp:49-50). P0 must
  read a real GGUF and settle which names the checkpoint conversion writes - a loader built on the
  wrong half silently mis-shapes every full layer.
- `k == v` per class is rejected - k == v always (poly gemma4.cpp:75). On full layers
  `attention.k_eq_v` goes further: **V is the cache and K is rotated from it** (pack.cpp:55;
  ref/basalt/gemma4.md:41-43) - one cache per full layer, the normed projection stored, the
  rotation applied as attention reads.
- RoPE differs per class: global layers use `rope.freq_base` AND a model-level `rope_freqs.weight`
  (proportional RoPE, gemma4.cpp:93-97,201-205; uploaded once, poly gemma4.cpp:184,215-217); SWA
  layers use `rope.freq_base_swa` and no factors. Basalt's defaults for the two bases are **1e6
  full / 1e4 SWA** (pack.hpp:26) - confirm on a real GGUF. Full layers rotate only a **partial,
  proportional** share of the pairs (`rope.partial_rotary_factor`, pack.cpp:60; "the first quarter
  of the pairs turn", ref/basalt/gemma4.md:36; the shape math at pack.hpp:43); SWA layers rotate
  every pair. Elastic YaRN past the trained length (house rule) must therefore scale **two bases**
  and re-rotate **both cache classes** (the Ling pattern, src/ling/ling_model.cu:639-656) - with
  the full class's partial rotary and k_eq_v, the re-rotate must happen at read time, not in place.
- `f_attention_scale = 1.0` - no pre-attention scaling (gemma4.cpp:11; "attention is unscaled",
  ref/basalt/gemma4.md:38).
- Kernel-shape guards worth copying: PolyStrata caps `attention.head_count` at 256 (gemma4.cpp:73)
  and its int8-KV readers need a head of 64 values or of 128 and up (dp4a lanes, gemma4.cpp:80-88);
  Basalt's parity fixtures exercise exactly a 256-wide SWA head (8 kv) and a 512-wide full head
  (2 kv, rot 64, one cache) (ref/basalt/gemma4/kernels/kernels_parity.cpp:394-397). **Every
  attention/MV kernel must be templated on the head dim and RoPE length, not built once per model.**

### 1.4 Norms - the exactness list

Unusually norm-heavy; each is a parity test against the llama.cpp CPU reference (the
`canonical_xcheck` / `ref_*.py` habit):

- per-head RMS Q-norm and K-norm (`attn_q_norm`, `attn_k_norm`, sized `{n_embd_head}`);
- **V is RMS-normed weight-less** (`ggml_rms_norm(Vcur, eps)`, gemma4.cpp:256) - no other of our
  engines does this;
- pre-attn norm, **post-attn norm before the residual add** (`attn_post_norm`, :282-288), pre-FFN
  norm, post-FFN norm (`ffn_post_norm` = GGUF `blk.%d.post_ffw_norm`), MoE-side extra norms
  (`pre_ffw_norm_2`, `post_ffw_norm_1/2`), PLE post-norms (only if a future size carries PLE - 1.6),
  final `output_norm`;
- optional scalar **`blk.%d.layer_output_scale`** multiply at the very end of each layer (:391-395;
  read and folded by poly gemma4.cpp:185-189,224-227; "scaled by the layer's scalar",
  ref/basalt/gemma4.md:45);
- final-logit softcap: scale → tanh → scale (gemma4.cpp:426-430; applied when set,
  poly gemma4.cpp:58-59,876). **Basalt's loader requires it non-zero** (pack.cpp:86) - the shipped
  checkpoints set it; the value is still to read in P0. (No attention softcap in the text model -
  `attn_logit_softcapping` is not read for gemma4);
- FFN activation is **GeGLU** (`LLM_FFN_GELU` + `LLM_FFN_PAR` - gelu(gate·x) ⊙ up·x, :299-304,351-356);
- `wqkv` fused is optional; **`wv` optional - when absent, V = K** (weight-tied K/V, :77-83,245-247
  - the tensor side of k_eq_v, 1.3);
- bidirectional attention is possible on SWA layers only (`LLAMA_NON_CAUSAL_TYPE_SWA_ONLY`,
  :22-26 - HF `use_bidirectional_attention: "vision"`): Basalt states it as the shipped behavior -
  picture rows attend to each other both ways on window layers, full layers keep them causal
  (ref/basalt/gemma4.md:54). This is a mask-builder feature for the picture phase - all our FA
  kernels assume causal.

### 1.5 MoE shape of 26B-A4B (30 layers)

Per MoE layer (presence of `blk.%d.ffn_gate_inp` decides, :110-111; poly gemma4.cpp:229):

- **Router on its own input**: not the normed residual - it RMS-norms `attn_out` weight-less, scales
  by `1/sqrt(n_embd)`, multiplies by a per-token-gate weight `ffn_gate_inp.scale`, then the router
  mm (:316-321). Different from every engine today (ds4/ling/qfn all route on the ffn_normed
  input). The three reference trees handle `ffn_gate_inp.scale` differently (llama.cpp applies it
  per token; PolyStrata uploads it as `rscale`, poly gemma4.cpp:231; Basalt folds it into the F32
  router, ref/basalt/gemma4.md:26) - one parity test must pin the exact order.
- **Softmax gating, no bias, top-k renormalised** (`build_moe_ffn(..., SOFTMAX, ...,
  exp_probs_b = nullptr)`, :323-337; "softmax router, top-k renormalised",
  ref/basalt/gemma4.md:44), with ggml's floor under the gate sum, `6.103515625e-5f`
  (poly gemma4.cpp:16) - copy the constant, do not re-derive it. Per-layer
  `n_expert_used_arr` and per-layer `expert_feed_forward_length` array (`n_ff_exp_arr`) - expert
  width may vary by layer.
- **A dense GELU MLP on every layer**; on a layer with experts it runs **beside** the routed
  experts, each part post-normed, then the sum normed into the residual and scaled by the layer's
  scalar (:293-308,338-344; ref/basalt/gemma4.md:44-45).
- Experts are GeGLU too, with per-expert scales on the **down** projection
  (`ffn_down_exps.scale`, poly gemma4.cpp:237-243; "the router's per-expert scale folded into each
  expert's down scale", ref/basalt/gemma4.md:19-21). PolyStrata rejects gate/up expert scales it
  does not apply (gemma4.cpp:245-246) - our loader should say the same rather than ignore them.
  The MUL_MAT_ID shapes our expert kernels already read.
- 31B/12B dense: same trunk with no router/expert tensors at all (:345-358) - one code path, the
  dense branch.

### 1.6 Per-Layer Embeddings (PLE) - in the graph, not in the shipped models

The llama.cpp graph carries a second embedding system (present iff
`embedding_length_per_layer_input` > 0, :57-61,134-139,:440-498: the `per_layer_token_embd` table,
`per_layer_model_proj`, the per-layer gated slice added as an extra residual). **Both reference
engines refuse it**: PolyStrata's loader rejects the key outright ("token embeddings of a layer's
own", poly gemma4.cpp:91-92), and Basalt's pack carries no such tensors. The shipped sizes carry
neither PLE nor shared-KV (1.2) - so what the n3 pass called "the genuinely new piece" is
**demoted**: P0 transcribes the graph and the synthetic fixture may carry a tiny PLE (the CPU
parity harness should still cover the code path), but P1 does not schedule it, the packs do not
quantize it, and section 5's totals do not carry it. If a future size sets the key, it re-enters as
its own phase with the quantized gather (READ_LAZY + IQ rows) the n3 pass sketched.

### 1.7 The assistant drafter, and how it differs from MTP

`gemma4-assistant` is a **separate GGUF** (`nextn_predict_layers` = its layer count, usually 1):

- it has **no K/V tensors and no K/V projections** - only `wq` + q-norm (gemma4-assistant.cpp:59-63);
  its attention binds **the target model's own caches**: PolyStrata maps a window drafter layer to
  the model's layer before the last and a full layer to the last (gemma4.cpp:112-113, the `of`
  geometry at :137-157); Basalt binds to "the model's last layer of each kind, all at the anchor's
  position" (session.cpp:543-544) - **the more general rule; adopt it** (it survives a target whose
  last two layers are the same kind). Through `cparams.ctx_other` in llama.cpp
  (llama-context.cpp:146-149).
- input per step: `concat(target tok_embd(token) × sqrt(n_embd), h_prev)` → `nextn.pre_projection`
  (:111-119); output: tied-vocab logits plus `h_next = nextn.post_projection · cur`, fed back as
  the next step's `h` (:190-198; "its head picks the draft and its state goes to the next step",
  ref/basalt/gemma4.md:47-50). The target exposes exactly that `h`: the post-`output_norm` hidden
  state as `t_h_nextn` (gemma4.cpp:409-414), and the "MTP target" plumbing (`embeddings_nextn_masked`)
  keeps every row when a drafter needs them (:276-281, 416-418).
- the drafter's own geometry rides `gemma4.assistant.*` metadata, including its `draft_tokens`
  count and its own SWA pattern (ref/basalt/gemma4/pack.hpp:15-20,78); the draft window is capped
  at the drafter's draft count plus the anchor (ref/basalt/gemma4.md:50; PolyStrata's
  `draft_block_cap = opt_.window`, engine.hpp:405). The draft head may be restricted to the
  vocabulary's first N tokens (`draft_vocab` / `guess_vocab()`, engine.hpp:127,277-278) - a speed
  trick worth keeping behind a setting.
- `masked_embd_centroids/ordering` exist as optional tensors but the graph does not read them -
  ignore, or note for a future masked-embedding variant (:39-40).

Versus our MTP (qfn/ling) and DSpark/DFlash (ds4/glm): MTP nextn layers live in the TARGET file with
their own draft K/V and enorm/hnorm; the assistant is a separate file, keeps **no draft cache at
all** (it re-attends over the target's final caches each draft step - draft cost is Q + one layer,
cache reads only), and its recurrence is one projected hidden vector, not a second attention state.
Consequences for us: (a) no draft-KV memory or elastic growth for the drafter - good; (b) the draft
step's attention reads caches that the trunk's defrag/elastic/YaRN machinery moves - the drafter's
binding must follow, like the elastic caches' (risk 4); (c) the verify/accept loop is the same one
`ling_drafting.hpp` / ik2 draft already implement, and the `--drafting auto|on|off` choice + first-run
measurement already has a home pattern (src/ling/ling_drafting.hpp:1-12). PolyStrata's engine base
already carries the whole loop - `draft(token, i, &p)`, `batch_mtp`, `draft_model` as a separate
file, fused accept+draft (engine.hpp:126-129,162,389-406) - and it is the same family our ik2
drafter came from.

### 1.8 Tokenizer and end markers

`tokenizer_model == "gemma4"`: SPM-style BPE - spaces become `▁`, raw UTF-8 byte tokens (`<0xXX>`,
`byte_encode = false`), a newline-splitting pre-tokenizer exception, `escape_whitespaces = true`
(ref/upstream-llama.cpp/llama-vocab.cpp:528-536, 637-643, 2232-2235). **BOS is forced on** even if
the GGUF says otherwise (:2651-2657) - our pack/setup must not offer an add-bos=0 config that
silently lies. EOG set: **`<turn|>`, `<eos>`, `<|tool_response>`** (ref/upstream-llama.cpp/
llama-vocab.cpp:2909-2911 - three stop tokens; the n3 pass wrote `<|tool_response|>` with a trailing
pipe, which is wrong: the tool-response closer has no trailing pipe). The `end_marker.py` card
check and the sampler's EOG list must carry all three. **Open discrepancy**: Basalt says the
checkpoint's tokenizer has **no pre-tokenizer** - the split on spaces runs after the normalizer has
replaced them (ref/basalt/gemma4/adapter.cpp:19-21) - while llama.cpp registers a `gemma4`
pre-tokenizer (llama-vocab.cpp:2149,2232). P0's tokenize parity against a real GGUF decides which
is right; the answer changes our pack's tokenizer block, not the engine. The chat dialect rides the
GGUF `<turn|>`-style markers; the checkpoint's template adds thinking (`<|think|>` in the system
turn, the reply's `<|channel>thought ... <channel|>`) and tool calls
`<|tool_call>call:NAME{key:value,...}<tool_call|>` with string values between `<|"|>` marks
(ref/basalt/gemma4.md:104-109) - the serve layer's grammar/parser work, like every engine today.

### 1.9 The towers (vision; audio for completeness)

- **Vision (gemma4v)**: a **27-layer ViT on 16×16 patches** with column and row additive position
  tables, RMS norms around attention, a gated MLP, per-head Q/K RMS-norms and **half-split NeoX 2D
  RoPE** (first dim-half gets pos_x, second pos_y, ref/gemma4/mtmd-gemma4v.cpp:45-73;
  ref/basalt/gemma4.md:51-54). Input normalized to [0,1] via `scale_bias 2,-1`
  (mtmd-gemma4v.cpp). Each cell of **3×3 patches is pooled to one row** (avg-pool, kernel = n_merge),
  standardised (`std_bias/std_scale`) and projected to the text width (`mm_input_proj`,
  Gemma4MultimodalEmbedder). The processor resizes a picture (aspect kept, bicubic) to the largest
  size of whole 48×48 cells within **280 cells** (`default_output_length`, read into
  `image_cells`, ref/basalt/gemma4/pack.cpp:112; ref/basalt/gemma4.md:113-115), transparent pixels
  over white; the prompt holds `<|image>` (boi), one `<|image|>` per cell row, `<image|>` (eoi), and
  the rows replace the `<|image|>` embeddings **unscaled** (ref/basalt/gemma4/vision.hpp:3-6).
  `Gemma4ClippableLinear` clamps input and output around some mms (`clamp_info_map`, :120-132) -
  activation-range quant noise control; the tower's quants must respect those clamps. Basalt's
  `vision_test.cpp` is a CPU test of exactly this picture-plan math (12 cases) - the same test
  belongs in our P0 host tests.
- **Unified variants** (gemma4uv/ua) are embedder-only (no ViT / no audio net) - the 12B's patch
  embedder path (1.1). Out of scope for our packs until a 12B row is scheduled.
- **Audio (gemma4a)**: a Conformer (chunked local attention with Transformer-XL-style RPE, softcap
  50, depthwise causal conv). The 12B carries an audio projection (ref/basalt/gemma4.md:28-30).
  The plan's scope is text + pictures; note it, don't schedule it.

## 2. Recommended home

**A new native engine `src/gemma4` (`saguaro-gemma4`), built the way ik2 was** - on the shared
pieces (`maya_engine` / `maya_kernels` / `maya_kernels_cpu` / `maya_prefill` / `maya_spec`, the
serve line protocol of serve/server.py, `fatal_trace.hpp`, the VMM elastic pattern of
src/ling/ling_elastic.hpp + hy4's HIP granules, the ik2 expert-tier/offload machinery), with the
graph spec transcribed from `ref/gemma4/gemma4.cpp` the way `ref/glm.py` was for ik2/GLM, and CMake
targets mirroring `saguaro-ik2` (CMakeLists.txt:1271).

Why the ik2 skeleton and not a reused engine core:

- Gemma 4 is an **ik2-class model**: 26 B (and 31 B / 12 B) for one or two 16 GB cards, standard
  dense attention (no MLA / KDA / linear-attention core to inherit), GQA MoE, a drafter, a vision
  tower, trained context **262,144** (ref/basalt/gemma4.md:83 - the full layers' cells grow to it;
  the 1M menu is therefore YaRN extrapolation, the ERNIE-style "past the trained reach" note, not a
  native 1M). ik2 already carries every machine feature the parity audits rank: elastic K/V
  start-step + grow (ik2_main.cu:564-573, `SAGUARO_IK2_KV_START`), keepread/pause words, slots,
  Pascal second-class kernels (`arch_class()` ik2_kernels.cu:7704, ik2_pascal.cuh), T4 measured,
  HIP measured, Windows, vision by GENI rows from the pinned-llama.cpp `maya-vision` reader.
- **And ik2 is already the house-ified descendant of exactly PolyStrata's engine family** (the
  strata-poly `Engine` + per-architecture class design, GGUF read in place, expert VRAM cache + CPU
  experts): the audit in 2A says port PolyStrata's `gemma4` class and engine-base features into
  this skeleton rather than write them again. That is the difference from the n3 pass, which had to
  leave the audit pending.
- **Reusing the QFN (Strata) core stays the cheap bridge, not the home**: its ggml is pinned at
  `3cf03257f...` (engines/qfn/third_party/ggml/VERSION.txt), and at that very commit llama.cpp
  already carries `llama_model_gemma4` + `gemma4-assistant` + mtmd `gemma4v` - a QFN-style driver
  over that pinned model code would run Gemma 4 text (and its pictures through the existing
  build-vision-qfn reader) with almost no new kernels. It is still why P0 front-loads the
  metadata/spec step and keeps P1 honest: the pinned llama.cpp graph is the CPU reference we diff
  against. What QFN's core does NOT give us is the house engine: iq pack paths, elastic VMM under
  our env switches, the card-test rows, the MODELS/SPEEDS/README shape. Home stays src/gemma4.
- **Basalt: reference for model logic and measured tables only** (Blackwell/NVFP4, per the plan) -
  never its kernels.

Phase 0 also decides the pack family: Strata SQ-xx packs (ik2-style) as Maya quants + community
GGUF quants read in place (unsloth-style), same dual offering as ik2 - PolyStrata's four shipped
files are all community GGUF quants read in place (11-17 GB, 2B/3B/4-bit experts + a QAT file,
ref/polystrata/gemma4.md:55-62), which is the same offering and validates the GGUF-in-place half.

## 2A. The PolyStrata audit (the n3 pass's pending task, done here)

PolyStrata's `strata-poly` engine **already runs Gemma 4 26B-A4B** end to end: text, pictures
(`sees()`/`images()`, engine.hpp:358-362), the assistant drafter, one card from an 8 GB RTX 20 up,
two cards on Linux, AMD beta. Measured rows (ref/polystrata/gemma4.md:11-35): RTX 4070 Laptop 8 GB -
UD-Q3_K_M **92-93 tok/s** write / 2,240 read, UD-Q2_K_XL 101-104 / 2,150, UD-Q4_K_M 85 / 2,150;
RTX 5090 32 GB - UD-Q3_K_M 353-356 / 8,420-8,480, QAT-UD-Q4_K_XL 356-371 / 8,460-8,680. Against our
ik2 rows (docs/SPEEDS.md: Inkling 26B-class 72.3 / 1,456 on 2x T4, ~71 / ~1,670 on the RX 9070 XT)
it is the same engine family at the same class of card - its T4-class numbers are not in its page,
but its kernels target exactly our generations (RTX 20+ = sm_75+, gemma4.md:41).

**What the seed gives us to port** (all in the same family as ik2, so the port is a class drop-in
plus base-option plumbing, not a new engine):

- the `gemma4` architecture class itself: `ref/polystrata/engine/src/poly/gemma4.{hpp,cpp}` -
  metadata validation incl. the refusals (shared-KV :89-90, PLE :91-92, gate/up expert scales
  :245-246), per-class geometry, the drafter `of`-binding (:112-157), the stage dump/checksum mode
  vs llama.cpp (engine.hpp:76 `dump`);
- KV cache formats: fp16 default, **int8 and int8k (keys-only) are Gemma 4's own readers** with the
  dp4a head-shape rule (engine.hpp:53-58; gemma4.cpp:80-88), q4_0, fp8, q8_0 - a wider KV menu than
  ik2 ships today, and the int8k idea (V stays fp16 where it matters) is worth taking;
- `kv_grow` VMM elastic caches (engine.hpp:115 - the same house rule ik2 grew in 1.2.5), CUDA graphs
  per layer (:114), prompt batch staging + stage ring (:77-88), expert tier with T-MAC cold-LUT
  repack (:111), `layer_split` multi-card (:157), `batch` sequences + `batch_mtp` (:160-162),
  `save_state`/`load_state` + marks and the refused-read semantics (:326-335), the drafter loop
  (:389-406) with `draft_model` as a separate file (:129) and `draft_vocab` head restriction (:127).

**What it lacks against our parity list** (ref/REPORT-a2-parity-127.md's table - every one of these
is house work we keep doing ourselves):

| a2 row | strata-poly seed | house way |
| --- | --- | --- |
| serve line protocol (READY words, ERR per request, `new_read=`/`read_ms=`) | not seeded - it is a library; the serve layer is not in the seed | serve/server.py + ik2's loop |
| request priority: `pause`, `keepread` | no words; `read()` failure spoils from `pos()` on and the caller goes back to a saved state (engine.hpp:335) | ik2's READY words + server parser |
| conversations saved/restored | `save_state`/`load_state` + `save_rows`/`load_rows` at library level; no slot files on disk | ik2's `SAGUARO_IK2_SLOT_DIR` keeps |
| K/V VRAM elastic | **yes** (`kv_grow`, VMM) - matches | keep, add the ik2 start-step env |
| host/pinned RAM elastic (per-context KV) | no - the RAM tier is for experts, not per-context KV | ik2/ling/hy4 host-KV pinning is ours |
| 1M / past-trained context | no YaRN in the seed; trained 262,144 | our elastic YaRN, two bases (1.3) |
| sm_75 tensor cores | yes (RTX 20+; Turing int8 TC prompt products, expert tiles) | port + ik2's measured T4 rows |
| sm_61 / Pascal | **no** - RTX 20 series and newer only (gemma4.md:41) | ik2's Pascal token-path kernels, ours |
| HIP | beta (Linux + Windows, user runs on an RX 6700 XT, gemma4.md:41,49-51) | ik2's measured RDNA3/4 paths stay the reference |
| Metal | balanced (engine.hpp geometry notes) | our P5 ggml door first |
| AVX1-only CPU rows | not evidenced - the prebuilt assumes AVX2 and compiles the engine otherwise (gemma4.md:48) | ik2's AVX1 tier + shared IQ rows, ours |
| fatal-signal stack print | not in the seed | `fatal_trace.hpp` |
| PLE / shared-KV | refused (by design - shipped sizes lack them) | refuse too (1.2, 1.6) |

**Per-phase decision - port from PolyStrata vs write new:**

- **P0** new (spec, synthetic fixture, metadata reader) - the audit itself is done.
- **P1** **port**: the `gemma4` class + engine-base options (KV formats incl. int8k, graphs,
  prompt staging, expert tier, dump) into the ik2 skeleton; **new**: the serve line protocol, the
  tokenizer block (1.8), `tools/gemma4_fit.py`, docs rows.
- **P2** **port** `kv_grow`/`save_state`/`batch` as the base; **new**: the start-step env, the
  READY words, slot files, host-KV elastic, elastic YaRN over two bases (nothing in the seed).
- **P3** **port** the `sees()`/`images()` request plumbing and the bidirectional-over-image-rows
  mask rule; **new**: the mtmd `gemma4v` tower reader at the engine pin + GENI merge (ik2's), the
  tower quants respecting the clippable-linear clamps.
- **P4** **port** the drafter loop + `draft_model`/`draft_vocab`; **new**: Basalt's
  last-of-each-kind binding (1.7) replacing PolyStrata's fixed n_layer-2/n_layer-1, and the
  `--drafting auto` measurement (ling's pattern).
- **P5** new (E2B/E4B/12B rows, Metal ggml door).

License: PolyStrata is MIT per the n3 plan's wording; no license text came with the seed (its
README). Check the upstream tree before lifting code (risk 8).

## 3. Which kernels carry over, and what is new

Carry over, with the anchor in our tree:

- **MoE / expert path**: ik2 expert kernels + tiers (`ik2_kernels.cu` arch classes, `ik2_off.cu`,
  `ik2_lane.cpp`), ds4/hy4 MMQ prefill (`src/prefill/moe_mmq.cu`, `moe_fused_rdna4.cu`), the shared
  CPU IQ rows (AVX1/AVX2/AVX512: src/kernels/cpu). MUL_MAT_ID shapes already fused (gate_up fused or
  gate/up/down + scales); add the softmax-top-k router variant with ggml's gate-sum floor
  (poly gemma4.cpp:16) and the router's own norm/scale chain (host-testable). PolyStrata's expert
  tier (T-MAC LUT for cold RAM experts, engine.hpp:111) is the same family as ik2's - port its
  improvements rather than re-derive.
- **T4 sm_75**: ik2's class-75 kernels are the measured T4 baseline; DS4's lesson applies - int8
  m16n8k32 MMQ split as four m8n8k16, FP16-only TC prefill, attention sized to 64 KB smem
  (a2 row, ds4_kernels.cu cites); FP16 wmma prefill attention from glm_batch.cu; EXL3 wmma sm_70/75
  (kernels/cuda/exl3.cu) if an EXL3 row is ever offered. No BF16 TC - keep the vision tower FP16
  (the HY4_VISION_F16 lesson). PolyStrata's Turing int8 TC prompt products
  (`gemm_iq_i8_turing`-class, its kernels - not in the seed's five files) confirm the int8-prompt
  path is proven on T4-class cards in this family.
- **P40 sm_61**: ik2's Pascal token-path kernels (ik2_pascal.cuh; `MIN_CC = 60` tools/ik2_fit.py:39)
  and the DP4A/vmad rows (kernels/cuda/glm_fast.cu per the a2 row); the 4-KB kernel-param guard for
  EXL3-style wide kernels. Second class, same wording as ik2's. PolyStrata offers nothing here
  (2A) - this row is entirely ours.
- **AMD RDNA3/4 (RX 9070 XT, gfx1201)**: ik2/hy4's HIP paths wholesale - hip VMM granules (the G20
  shapes), `ik2_rdna.inc`, hipblaslt, the RDNA4 fused expert prefill; ik2's AMD measured row is the
  fit-tool starting point. PolyStrata's HIP is beta (2A) - reference, not the anchor.
- **Metal (M2 Max)**: two doors. (a) The ggml door: at the pinned commit the whole gemma4 graph is
  plain ggml ops (rms_norm, rope, gelu, get_rows, pool_2d, mul_mat_id), so a Maya-Metal/GGUF build
  like `src/metal/glm_metal*` gets text almost free - the pragmatic M2 row. (b) PolyStrata's Metal
  balanced path is the same family as ik2's Metal work - a later port. Schedule (a).
- **Vision**: the picture reader is already ours to reuse - the pinned llama.cpp mtmd at
  `3cf03257f` includes `gemma4v` (ref/gemma4/README), and engines/qfn/tools/vision builds
  strata-vision from exactly that pin. ik2's GENI protocol (ik2_main.cu:2108 - encoder rows as F32
  records) is the merge path. Basalt's `vision_test.cpp` (CPU picture-plan math, 12 cases) is the
  P0 host test for the resize/pool/token rules (1.9).
- **Attention plumbing to modify**: SWA ring cache (window 1,024) + "KV-less layer reads another
  layer's cache" (the drafter - the shared-KV tail is refused, 1.2); k_eq_v full layers keep ONE
  cache and rotate K at read time (1.3); V weight-less RMS norm; two rope bases + model-level
  `rope_freqs` on full layers + partial rotary in one decode kernel; per-layer variable d_head
  (kernels templated - the 256/512 fixture pair, kernels_parity.cpp:394-397); final-logit softcap
  in the sampler path (sampler_parity test); bidirectional-over-image-rows mask on SWA layers (P3).
- **New kernels (small)**: the layer_output_scale fold (likely free in existing epilogues); the
  int8k keys-only KV reader if we take PolyStrata's format. PLE gather chain: parked (1.6).

## 4. Phases - merge-sized, each with its card test

Every phase ships the house extras for what it touches (README/MODELS rows, SETTINGS.md keys, fit
tool, tests) - a2's table is the standing checklist; nothing below gets a GPU run from a worker run:
those are manager card tests, named per phase (tools/card_tests: `pause.py`, `save_restore.py`,
`end_marker.py`, `elastic_start.py`, plus `slot_api_image_test`-style picture checks and bench rows).

- **P0 - spec and skeleton (no GPU code).** A `ref/gemma4.py` transcription of the graph (the ref/glm.py
  habit, citing ref/gemma4/*.cpp by line); GGUF metadata reading + a synthetic tiny-gemma4 GGUF writer
  (the glm_synth_gguf/glm_big_fixture pattern) so CPU parity tests exist before any card; dump the
  real hparams from a public GGUF's metadata keys ONLY (gguf_reader, no weight download) to fill
  what is left open (section 8): the softcap value, the two rope bases, the head counts and kv-head
  counts per class **and which key names the conversion writes** (1.3's discrepancy), vocab, the
  pre-tokenizer question (1.8), `use_bidirectional_attention` confirm, and the confirmations that
  the shipped files carry no `shared_kv_layers` and no `embedding_length_per_layer_input`. The
  window (1,024), the 5:1 pattern, the widths/expert counts (1.1), trained context 262,144 and the
  drafter's `gemma4.assistant.*` keys are already evidenced (ref/basalt) - P0 checks them, not
  finds them. Also: Basalt's vision plan test ported as a host test (1.9), and the PolyStrata audit
  is done (2A) - P0's kernel plan follows 2A's port list. Tests: host tests + the parity harness
  against llama.cpp CPU (the pinned tree builds CPU); no card test owed. Deliver the memory tables
  of section 5 with the real head counts.
- **P1 - text, one conversation.** Port the poly `gemma4` class + engine-base options into the
  ik2 skeleton (2A): loader (pack + GGUF-quant read-in-place), full trunk incl. MoE (softmax top-k
  with the gate-sum floor, dense MLP beside experts, down-only expert scales), hybrid KV (SWA ring
  1,024 + full-layer k_eq_v single cache), softcap, the refusals (shared-KV, PLE, gate/up scales),
  gemma4 tokenizer (BOS always, EOG trio `<turn|>`/`<eos>`/`<|tool_response>`), serve line protocol
  (READY `stop`, ERR-per-request, fatal trace, `new_read=`/`read_ms=` on PP lines - the a2
  "misses", none of them optional for a new engine), `tools/gemma4_fit.py`, setup family +
  README/MODELS/SPEEDS rows (SPEEDS empty until measured). No PLE, no shared-KV tail (1.2, 1.6).
  Card tests: smoke bench on 1x T4 and the RX 9070 XT; `end_marker.py`.
- **P2 - several conversations + saves + pause + elastic context.** `--parallel` multi (the ik2/ling
  multi shape; PolyStrata's `batch`/`batch_mtp` is the base), READY `stop pause keepread multi=n`
  from day one, slots/keep on disk + RAM (on top of `save_state`/`load_state`), elastic K/V (the
  ik2 start-step env over `kv_grow`, CUDA and HIP), host-elastic K/V (ours - not in the seed),
  YaRN past the trained 262,144 with BOTH rope bases and the full class's partial rotary + k_eq_v
  read-time rotation (the ling re-rotate pattern, src/ling/ling_model.cu:639-656, with the 1.3
  caveats), menu to 1M in the fit tool with the ERNIE-style extrapolation note. Card tests:
  `pause.py` both modes, `save_restore.py`, `elastic_start.py`, the greedy parity of a paused/cut
  conversation vs control, mem-vs-ctx at the 1M menu point.
- **P3 - pictures.** strata-vision reader for the gemma4 tower at the engine pin (gemma4v graph
  already exists there; the clippable-linear clamps ride the tower build), GENI merge like ik2, the
  image-row embedding branch (no sqrt(n_embd) scaling), the picture-plan rules as host tests
  (280 cells, 48×48 whole cells, `<|image>`/`<|image|>`/`<image|>`, rows unscaled - 1.9), and the
  bidirectional-over-images SWA mask (Basalt states it as shipped behavior, 1.4). Card test: image
  smoke + the image slot tests on one T4, one 9070 XT, P40.
- **P4 - the drafter.** gemma4-assistant GGUF load (`gemma4.assistant.*` geometry incl.
  `draft_tokens`); draft loop ported from poly's engine base (window, `draft_model`, `draft_vocab`
  head restriction) with **Basalt's last-of-each-kind cache binding** (1.7), h-recurrence,
  verify/accept on the existing spec controller (src/spec), `--drafting auto|on|off` with the
  first-run measurement (ling's pattern). Card test: drafting-on vs off answer identity (greedy) +
  measured speedup rows, pause with drafter on (keepread must still stand).
- **P5 (optional) - E2B/E4B and 12B rows and the Metal GGUF door.** Same arch, different layer
  counts (1.1); the 12B text-only row (no tower); the Maya-Metal build from P0's synthetic fixture
  if the audit says it is cheap.

## 5. Memory fit per model and quant

The n3 pass's estimates are replaced by the two reference engines' measured tables, plus our own
pack anchors. Weight bytes scale as bpw × params / 8; KV bytes = (full layers × n_kv_full × d_full
× bytes × ctx, halved again where k_eq_v keeps one cache) + (SWA layers × n_kv_swa × d_swa × bytes ×
min(1024, ctx)) - with the shipped pattern that is 5/10/8 full layers for 26B/31B/12B and a fixed
ring of 1,024 per SWA layer; the per-class kv-head counts come from P0. No PLE table (1.6).

Basalt's measured pack bytes and one-card fits (one slot, drafter loaded, vision on where it
applies, as the engine plans it at start - ref/basalt/gemma4.md:13-17,83-99):

| Model | Pack | 32 GB card | 16 GB card |
| --- | --- | --- | --- |
| 26B-A4B | 17.2 GiB with vision (16.0 without) | weights 14.6 GiB, every expert; fp16 caches to 262,144 (11.9 GiB free); fp8 KV to 262,144 (12.9 free) | weights 2.6 GiB + the experts that fit: fp16 262,144 with 71 of 128 experts on card (104 at 8,192); fp8 83 of 128 (108 at 8,192) |
| 31B | 24.3 GiB (`--mlp-nvfp4`, vision incl.) | weights 20.6 GiB; fp16 caches ~123,600; fp8 ~238,200 | weights do not fit |
| 12B | 13.4 GiB, text only | weights 11.5 GiB; fp16 262,144 (15.2 free); fp8 262,144 (16.4 free) | fp16 ~73,700; fp8 ~192,500 |

PolyStrata's shipped 26B-A4B files (community GGUF quants read in place, each with Google's draft
model - ref/polystrata/gemma4.md:55-62): UD-Q2_K_XL 11 GB / UD-Q3_K_M 13 GB / QAT-UD-Q4_K_XL 15 GB
/ UD-Q4_K_M 17 GB; about 15/18/19/21 GB RAM beside an 8 GB card; ~6 GB of the 8 GB taken before any
expert; a 16 GB card holds the two smaller sizes and the QAT file whole.

Our pack anchors for the same class (docs/MODELS.md:40): SQ-10 / SQ-15 / SQ-20 ≈ 10.5 / 14.4 /
19.4 GB and UD-Q4_K_XL ≈ 18.3 GB incl. vision (the Inkling 2 Mini row) - the same envelope as
PolyStrata's 11-17 GB files, so the ik2 machine table transfers with the pattern/window fixed above.

| Machine | 26B-A4B | 31B | 12B |
| --- | --- | --- | --- |
| **1x T4 16 GB** | IQ2/IQ3_S class (~7-13 GB) + ~2-4 GB KV at 32-131K: runs; SQ-20/Q4 class: only ik2-style with most experts in the RAM tier (decode pays PCIe - Basalt's 16 GB row says 71-83 of 128 experts on card at 262K); 1M needs the elastic menu + int8/int8k/q4 KV and even then T4's 16 GB says a few hundred K at most | not a one-T4 model at Q4+ (weights alone ~19-24 GB); IQ2 (~9-11 GB) text-only at ≤32K with the 50-layer windowed KV: maybe, second class | IQ3_S/Q4 comfortable at 131K; 262K with int8 KV |
| **2x T4 (split, the ik2 plan_two layout)** | SQ-20/Q4 class fits with the split + KV; measured anchor: Inkling 26B-class 72.3 / 1,456 at UD-Q4_K_XL (docs/SPEEDS.md:8) | IQ3_S (~15 GB) at 32-131K with q8 KV; Q4 class with the split | everything up to Q5 |
| **4x T4** | everything up to Q5/Q8 except 1M KV | Q4/Q5 at ≥131K; Q8 text-class contexts; 1M wants q4 KV | - |
| **RX 9070 XT 16 GB** | same bytes as the T4 rows, ik2 measured class (~71 / ~1,670, docs/SPEEDS.md) | IQ2/IQ3_S as the one-card rows | Q4 at 262K |
| **P40 24 GB** | IQ3_S comfortable at 131K-262K + experts in VRAM; SQ-20 with a thin expert tier (ik2 P40 second-class wording) | IQ2/IQ3_S at 32-131K, q4/q8 KV, Pascal second class | Q4/Q5 at 262K |
| **M2 Max** | 32 GB: IQ3_S/Q4 through the Metal GGUF door (weights ~12-16 GB + KV to ~262K); 64-128 GB: Q8 and the 1M YaRN menu | 64 GB: Q4/Q5 comfortable, Q8 ~33 GB weights tight with KV; 128 GB: everything but 1M fp16 KV | Q8 comfortable |

E2B/E4B (35/42 layers, dense attention, smaller) fit one 8-12 GB card - free rows. Basalt's Blackwell
rows (5090: 26B 438-705 tok/s, 31B 165-263, 12B 259-485, ref/basalt/gemma4.md:127-131) are
reference only - no Blackwell card in the fleet.

## 6. License note for the README (per the plan)

Saguaro is MIT, "each model keeps its own licence" (README.md:80). The n3 pass assumed the **Gemma
Terms of Use**; Basalt's page calls the models **Apache-2.0** (ref/basalt/gemma4.md:3). The two
claims differ and P0 must settle it from the actual model card before any pack is hosted - the
house pattern is the same either way: add `LICENSE.gemma4` (the exact license text from the model
card, cite its version), link it in README.md's licenses summary and in the MODELS.md row's
`Model · [license](../LICENSE.gemma4)` cell, and keep NOTICE.md updated. If it is the ToU, its
redistribution constraints (onward license, acceptable use) must be checked before we host any pack.

## 7. Risks

1. **Metadata key-name discrepancy** (1.3): the two reference readers read different key names for
   the full class (`key_length` vs `key_length_full`, `head_count_kv` vs `head_count_kv_full`). A
   loader built on the wrong half mis-shapes every full layer with no error. P0 reads a real GGUF
   first; the synthetic fixture must carry the names the real conversion writes.
2. **Per-layer shape variance** (two d_head, two rope bases, partial rotary, per-layer expert
   widths) against kernels that assume one shape; ik2's arch-class dispatch helps, but
   attention/MV instantiation count grows - binary size and compile time on T4/P40 builds.
3. **Exactness**: V-norm, post-norms before residuals, router-on-attn_out with its scale chain
   handled three different ways across the reference trees (1.5), softcap, the `sqrt(n_embd)`
   token-vs-image scaling, ggml's gate-sum floor - each is a silent-answer-drift if skipped; the P0
   CPU parity harness against pinned-llama.cpp CPU is the safety net; greedy end-marker trio too.
4. **Shared caches**: the drafter reads caches that the elastic/VMM/defrag machinery moves (ik2/
   ling/hy4 all grow K/V under VMM); a stale binding is a wrong answer, not a crash - a targeted
   card test belongs in P2/P4 (same class as the a2 RF1 reused-position bug). k_eq_v full layers
   add the read-time rotation variant to the same machinery.
5. **YaRN across two rope bases + partial rotary + k_eq_v** past trained length: Ling's crossing
   re-rotate is the pattern but with twice the state and a cache that stores unrotated values on
   full layers (1.3).
6. **Bidirectional SWA for pictures**: Basalt states it as shipped behavior (1.4); our FA kernels
   are causal-only; the mask builder is the long pole of P3.
7. **Pre-tokenizer discrepancy** (1.8): llama.cpp registers a gemma4 pre-tokenizer, Basalt says the
   checkpoint has none - wrong tokenization is a silent answer-quality bug from the first token.
   P0's tokenize parity against a real GGUF decides; the pack's tokenizer block follows.
8. **PolyStrata port risk**: its kernels are the same family as ik2's and already run the model,
   but its license/tree must be checked (MIT per the n3 plan; no license text in the seed) and its
   engine's assumptions may not match the house protocol (2A's "lacks" table is the work list); the
   audit is done (2A) - the risk is now execution, not discovery. The seed's bytes are also not
   cmp-verifiable from this worktree (its README).
9. **Basalt temptation**: it "already runs" Gemma 4 - on Blackwell/NVFP4 only; nothing from it
   enters our kernels (plan's own rule). Its measured tables are evidence; its kernels are not.
10. **Trained context 262,144** (1.2's note): the "1M" menu is YaRN extrapolation on every size -
    the docs must say so the ERNIE way, and the 1M card runs are quality checks, not just memory.

## 8. Open questions (feed P0)

1. The remaining hparams: softcap value, the two rope bases on the real file, head counts and
   kv-head counts per class, vocab, and **which key names the conversion writes** (1.3).
2. Pre-tokenizer: llama.cpp's `gemma4` pre vs Basalt's "none" (1.8) - tokenize parity decides.
3. Does the shipped 26B-A4B GGUF set `use_bidirectional_attention: "vision"`? Basalt's page says
   the behavior; confirm the key (P3 shape depends).
4. Is `gemma4-assistant` the only drafter Google ships (no MTP block in the target GGUF)? The graph
   says the target carries no nextn tensors of its own - confirm on a real GGUF.
5. Pack strategy: Strata SQ packs (ik2-style) plus which community quants to read in place
   (PolyStrata ships UD-Q2_K_XL/Q3_K_M/Q4_K_M + QAT-UD-Q4_K_XL - the natural first set); do the
   int8/int8k KV formats (2A) ship in P1 or P2?
6. License: Gemma ToU or Apache-2.0 (section 6) - from the model card, before hosting packs.
7. PolyStrata's attn kernels are not in the seed (only the class + engine base): before P1's kernel
   plan is frozen, pull its `strata/poly/kernels.hpp` / Turing int8 TC rows from the n4 branch's
   larger snapshot (`ref/polystrata/` on `saguaro/q1-n4-polystrata-models`) or the reference clone,
   and check the upstream license text.
8. Do the 31B/12B get pack rows at all in the first release, or 26B-A4B first with the dense sizes
   as free fit-tool rows (1.1)? Basalt's 31B needs NVFP4 MLP planes to fit 32 GB (gemma4.md:24) -
   no Maya equivalent; at Q4+ it is a 2-4 card story (section 5).
