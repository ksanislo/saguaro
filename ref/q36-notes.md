# Qwen3.6-35B-A3B (qwen35moe) in Saguaro - evidence notes (N1, 12-02)

Working notes for `ROADMAP-q36.md`. Everything quoted here is inside this worktree (code,
git history) or re-fetched into `ref/upstream-llama.cpp/` at the pinned SHA from this
directory's README. The plan's outside references (`/data/llm/ref/basalt`,
`/data/llm/ref/strata-main`, `/data/llm/llama.cpp-latest`) are outside this worktree and
were NOT read; where an outside fact is used it is quoted from `PLAN-n1-qwen36-35b.md`
itself, and the newest q36 copy found in git history (`engines/hy4` @ 7bc1bbb3e = upstream
Strata `6e38f588a`, version 0.1.64) stands in for strata-main (its version 0.2.24 is newer
than both copies here - open question).

## The two families, one table

Both arches exist in llama.cpp at the pinned SHA (`ref/upstream-llama.cpp/llama-arch.cpp:42-43`
- qwen35moe :42, qwen4exp :43; :41 is plain qwen35),
and both are already known to this engine tree
(`engines/qfn/include/strata/artifact/model_family.hpp:21-25`).

The shapes, from the engine's own real-model fixtures
(`engines/qfn/tests/core/model_family_test.cpp:53-54`) cross-checked against
`ref/upstream-llama.cpp/qwen35moe.cpp` / `qwen4exp.cpp` and the geometry reader
(`engines/qfn/include/strata/core/family_layout.hpp:31-99`):

| field | qwen4exp (Flash-Next, the compiled shape) | qwen35moe (Qwen3.6-35B-A3B) |
| --- | --- | --- |
| embedding_length | 2560 | **2048** |
| trunk layers | 48 | **40** (+1 in-file NextN MTP block, blk.40; block_count 41) |
| attention heads / kv | 24 / 2 | **16 / 2** (q36_engine.cu header: "dense, 16 query heads over 2 KV heads") |
| head_dim | 256 | 256 (same; n_rot from `rope.dimension_count`) |
| layer pattern | GDN + gated attention, `full_attention_interval` 4 | same 3:1 pattern (same key) |
| gated attention | `attn_q` = [q|gate] interleaved per head, `out * sigmoid(gate)`, q/k RMSNorm | same (`qwen35moe.cpp:287-356`) |
| GDN state / k-heads | 128 / 16 | 128 / 16 (same) |
| GDN v-heads / inner | **48 / 6144** (conv channels 10240) | **32 / 4096** (conv channels 8192) |
| experts / top-k | 512 / 10 | **256 / 8** (run-time values; kernel limit: `q36_engine.cu:972` "<= 512 experts, top-k <= 15") |
| expert FF / shared FF | 640 / 640 | **512 / 512**, shared expert with its own sigmoid gate (same form) |
| residual | hyper-connections, hc 4 / low_rank 320; `hc_attn_*`+`hc_ffn_*` per layer, `output_hc_*` out, NO `output_norm` | plain pre-norm: `attn_norm` + `post_attention_norm`, `output_norm` (`family_layout.hpp:184-188, 231-237`) |
| attention kind | QSA sparse: DSA indexer (4 heads x 128, top-k 2048, one pooled key per 4 cells, `compress_ratios`) | **dense**, plain KV (`family_layout.hpp:65-66` zeroes the indexer) |
| PLE n-gram tables | optional (one PLE layer, n-gram hash embeddings) | none |
| MTP | the drafter comes from its own folder (`--mtp`); an in-file NextN block (CYBER-FROST blk.48) only leaves the layer count (`family_layout.hpp:72-76`) | the draft head IS the in-file NextN block: `nextn.eh_proj [2N,N]`, `enorm`, `hnorm`, `shared_head_norm` (`.cpp:133-138`, graph_mtp `.cpp:551-741`) |
| RoPE | IMRoPE, `rope.dimension_sections` (4), YaRN-capable | same 4-section IMRoPE (`qwen35moe.cpp:9,322-333` ggml_rope_multi); M-RoPE (t,h,w) with pictures |
| tokenizer / vocab | 248320 | same ("same tokenizer", `model_family.hpp:3-5`) |
| pictures | mtmd mmproj (vision-qfn), tower output 2560-wide | mmproj of its own, merger/tower output 2048-wide - the mtmd reader is model-agnostic (`engines/qfn/tools/vision/strata_vision.cpp:11-16`: prints `READY <n_embd>`) |

`compiled_geometry_mismatch` (`family_layout.hpp:104-142`) refuses every bolded field
above as "this engine's kernels are built for ..." - that is the whole path-A problem in
one function, and it is by design (`geometry.hpp:1-11`).

## What the QFN core already does for qwen35moe (shared with path A and B)

- The GGUF reader recognizes both arches and refuses others by name
  (`model_family.hpp:21-25`, `gguf_reader.hpp:626-644` `check_architecture_qwen35moe`,
  every key required; `:834-840` the engine guard).
- `geometry_from_gguf` fills a `ModelGeometry` for both families and zeroes
  `hc` / `idx_*` for qwen35moe (`family_layout.hpp:63-66`).
- Full tensor-layout tables for qwen35moe, incl. the MTP block, and it is the only
  family whose table is complete enough to reject unnamed tensors
  (`family_layout.hpp:159-242`).
- The shared kernel library already carries qwen35moe variants: the SiLU-gated GDN step
  (`include/strata/kernels/fused_gdn.hpp:35-36`) and the 256/8 router
  (`include/strata/kernels/native_router.hpp:49`), CUDA + HIP.
- CPU-only unit tests exist: `engines/qfn/tests/core/model_family_test.cpp` (guards,
  geometry, layout, tiny synthetic GGUFs - no GPU, compiles clean with plain g++).

## Path A evidence (qwen35moe on the Flash-Next core)

- The compiled shape is a build contract: 12 of the 54 CUDA kernel files
  (`src/kernels/cuda/`) `static_assert` their constants against `kCompiledGeometry`
  (13 assert lines; e.g. `fused_gr.cu:39` pins N=2560 and hc 4/320,
  `native_qsa_indexer.cu:37` pins the indexer, `qsa_decode_attn.cu:25` pins heads). The
  name appears 19 times in the tree besides its own definition (`geometry.hpp:6,71`):
  those 13, plus `include/strata/kernels/cpu/expert.hpp:39` (assert),
  `src/core/native_dense.cpp:159` and `gguf_reader.hpp:659,793` (run-time compares) and
  2 in `tests/core/gguf_geometry_test.cpp`. The 23 Metal kernels
  (`engines/qfn/metal/kernels/`) never include `geometry.hpp` (0 references; the tree's
  single `static_assert`, `moe_mm.metal:135`, is about quant format units), and there is
  no separate HIP kernel tree - HIP compiles the same CUDA sources
  (`engines/qfn/CMakeLists.txt:74-79`). What keeps a foreign shape out before any kernel
  runs is `compiled_geometry_mismatch()` (above) and `geometry.hpp:5-9`: "a model file of
  another shape is refused at load ... instead of mis-running".
- The Flash-Next driver is the same shape end to end: `src/program/generate.cpp` (26,913
  lines) with session/mtp/verify/layer/native_head/native_dense, QSA pooled KV, HC streams,
  conversation snapshots - all qwen4exp-specific (CONTRIBUTING.md "Upstream intake" names
  those very files as the Qwen path).
- llama.cpp's own qwen4exp graph is not a reference either:
  `ref/upstream-llama.cpp/qwen4exp.cpp:9-10` "[TAG_QWEN4_REIMPLEMENT] TODO: this graph
  implementation is pending complete reimplementation - do not use it as a reference".
- Upstream itself chose "beside", not "inside": q36's header ("NEW-MODELS-PLAN.md T1. A
  driver of its own beside Flash-Next's (generate/verify/prefill stay untouched, so the
  Flash-Next identity gate cannot move)", `src/qwen35/q36_engine.cu:1-3`).
- The Basalt precedent (plan line 5-8: `src/models/qwen35/adapter.cpp` registers
  qwen35moe on the qwen4exp core) is a different starting point: Basalt is Blackwell
  sm_120 + NVFP4 only (plan line 16) - one GPU, one quant type, presumably runtime shapes;
  our core pins its shape per arch across three kernel trees. Not transferable as
  evidence of cheapness here.

## Path B evidence (the q36 engine already in the tree)

- `engines/qfn/src/qwen35/` = 5,314 lines: `q36_engine.cu` (3,966), `q36ref.cu` (832, the
  reference path checked against llama.cpp), `q36_kernels.cuh`, `q36_main.cpp`,
  `sampling_test.cpp`. Built by `engines/qfn/CMakeLists.txt:892-913` (every GPU build
  except gfx906: "calls cuBLAS entry points the wave64 compat layer does not map";
  `SAGUARO_HAVE_QWEN35` guard; `strata --families` prints `qwen4exp qwen35moe`,
  `generate.cpp:2909`).
- **The shipped binary already routes qwen35moe files to it**: "THE FAMILY SWITCH" at the
  top of main (`generate.cpp:2962-2978`, `#if`/`#endif`). Nothing in Saguaro's own layer knows:
  `saguaro.py`, `setup.py`, `serve/*.py`, `tools/card_tests` contain zero mentions of
  q36/qwen35moe. Strata's own `engines/qfn/serve/server.py` does know the family
  (`:9241` FAMILY_MODEL_NAMES `"qwen35moe": "qwen3.6-35b-a3b"`, `:9253-9254` its sampling
  defaults, `:9557` tokenizer `pre: qwen35`).
- q36 today (older copy, from the 81cdd6a1 import, project version 0.1.49.2):
  serve protocol READY/GEN/GENI/BGEN/BGENI/BSTOP/BYIELD/STOP/PP; `--batch N` parallel
  slots; `--vision` pictures (M-RoPE, the mtmd rows placed at image_pad cells) +
  `--batch-mtp`; MTP speculative decode from the in-file NextN block (greedy requests
  only: `q36_engine.cu:1193`); hybrid experts (VRAM slots + a CPU expert pool, streamed
  prompt layers); runtime geometry from the GGUF (only head 256 / state 128 / conv 4 /
  <=512 experts / top-k <=15 pinned, `:972`);   auto prompt-chunk sizing; CUDA + HIP
  (RDNA3/4 measured upstream on an R9700 per commits b0f675be7/93f0f48f1); the serve
  side of Strata already builds q36 engine args (`engines/qfn/serve/test_q36_config.py`,
  CPU unittest: `vision` -> `--vision`, `parallel: N` -> `--batch N`). Upstream's own
  comparison tools (`tools/qwen35/`: q36_lgcmp.py KL/top-1 vs llama.cpp, q36_vision_cmp,
  q36_llama_dump) exist in the import's history (commits 6612542e1, 8bfef49c5, 78c5cbbc2)
  but not in the pruned tree - restore them at intake.
- Missing vs the Saguaro parity list (grep-verified against `generate.cpp` /
  `serve/qfn_engine.py` / `tools/card_tests`):
  1. saved conversations + restore: no `SAVE`/`RESTORE` (`generate.cpp:20576` has them;
     q36 handles none), no disk sessions;
  2. mid-answer pause / priority: the server needs `pause` said on the engine's READY
     (`tools/card_tests/pause.py:19`); q36 prints `READY <ctx> stop` (`q36_engine.cu:3667`);
  3. elastic context to 1M: q36's rope is plain sincos with the GGUF freq_base
     (`q36_engine.cu:253-286, 978`); no `--rope-scaling/--yarn-*`, no `--kv-grow`, no
     elastic slots (`generate.cpp:227-271, 619`);
  4. park/unpark + the elastic picture encoder: no `--vram-elastic`, no VLEND/VRECLAIM,
     no VRAM line;
  5. drafting beyond MTP-greedy: no DFlash2/ngram draft sources;
  6. more than one GPU (qfn takes up to four equal NVIDIA cards; q36 has no
     device code path at all - grep found no `cudaSetDevice`);
  7. Metal and SYCL (none; gfx906 explicitly refused); Windows refused like qfn;
  8. everything Saguaro-side: setup family, quants catalog + download.json, fit/sizing,
     serve driver branch, README/MODELS/SPEEDS rows, card tests.

## The newer q36 copy in git history

- `engines/hy4` @ 7bc1bbb3e (branch `saguaro/hy4`, "the upstream Strata engine
  6e38f588a ... no edits") carries a newer q36: 4,188-line engine (+222), extra headers
  (`q36_prompt_route.hpp`, `moe_fused_q36.hpp`, `context_fit.hpp`, `expert_info.hpp`,
  `hybrid_fit.hpp`) + their CPU tests, and Q3_K..Q6_K/IQ4_XS widening for the 1-D tensors
  ("mixed GGUFs store ssm_alpha / ssm_beta so", its :962-968). Still no SAVE/pause/YaRN.
- Strata main 0.2.24 (plan line 16) is newer than this 0.1.64 snapshot: the intake must
  land 0.2.24's `engine/src/qwen35` before Saguaro-side work (open question 1).

## PolyStrata's strata-poly engine (plan "ALSO", line 25) - the third port-from source

`/data/llm/ref/polystrata` is outside this worktree and was not read; a copy of it sits
inside the worktree at `ref/polystrata/` (untracked - `ref/` is ignore-only), so its own
files are quotable evidence here. Its second engine `engine/src/poly` ("strata-poly",
113 files / 63,931 code lines, CUDA incl. sm_60/61/70/75 + HIP) runs the same
`qwen35moe` arch through `qwen35.cpp` (1,589 lines) beside gemma4, lfm2moe, flint,
kolibri1, laguna (`engine/src/poly/laguna.cpp`), inkling2, deepseek4 and glm5next
(`docs/BACKENDS.md:16-28`); an
architecture there is a class derived from its own `Engine` (`docs/BACKENDS.md:228,266`).
Checked against the roadmap phases (all cites relative to `ref/polystrata/`):

- **Card generations (P7/P8)**: its ready-made CUDA engine carries RTX 20 / sm_75
  ("supported", `docs/OLDER_GPUS.md:27`), Tesla P40 / sm_61 measured with its own
  switches (`docs/OLDER_GPUS.md:25,259`), Pascal sm_60 experimental (`:24`), and AMD
  from RDNA1 hand builds to opt-in gfx906 (`docs/OLDER_GPUS.md:43,338`). No Saguaro
  engine has run q36 on T4 or P40; these are the measured tuning notes for P7/P8. The
  kernels are poly's own tree - porting any of them is a separate (MIT-permitted)
  intake decision, not 1.3 work.
- **Two cards**: the strata-poly models layer-split across cards
  (`docs/MULTI_GPU.md:361`); our q36 has no device-selection path at all. The open P8
  question ("is 2x T4 worth a layer split") has a working reference there.
- **Conversations (P2)**: `engine/src/poly/conversations.hpp:1-14` - recurrent-state
  checkpoints + attention rows as blobs, a conversation that makes room parked to host
  memory (`park_mib` :40, `save()` :258 / `restore()` :293), spilled to the file cache
  between requests (`spill.hpp` / `spill.cpp`), returning bit for bit. Port P2 from
  Flash-Next's disk sessions as planned (same tree, same protocol); read this design
  for the park/evict policy.
- **Pause (P3)**: no help - its READY line is `READY %d stop` with no pause word
  (`engine/src/poly/main.cpp:1341`); mid-request STOP on a stdin thread (:363,446-457)
  and BYIELD between prompt pieces (:85) is the mechanism q36 already has.
- **YaRN / elastic (P4)**: no help for this arch - `qwen35.cpp` contains no yarn; the
  `rope.scaling.*` reader is deepseek4's (`engine/src/poly/deepseek4.cpp:120-127`).
  P4 stays Flash-Next's `rope_scaling.hpp`.
- **Pictures (P5) / drafting (P6)**: same features, different tree - images + M-RoPE
  axes (`engine/src/poly/qwen35.cpp:785,805-817`), the in-file draft block
  (`qwen35.cpp:66`); q36 already has both, P6's sampling-MTP gap is q36-internal.
- **Quants**: its docs record strata-q36 refusing files with Q3_K experts while
  strata-poly runs them (`docs/BACKENDS.md:17,2323-2324`; native mmvq at
  `qwen35.cpp:11`) - a P0 check for what 0.2.24's q36 still refuses, and the fallback
  if a published UD-Q3 size must be served.
- **Ornith**: published as mudler APEX-MTP quants of 14.4-23.7 GB plus an Ornith 1.5
  **122B** sibling on the same arch (48 trunk layers, ~14B active)
  (`docs/ORNITH.md:4,11-13`, `docs/BACKENDS.md:18-19`) - P1's catalog work takes sizes
  and quants from the published file list, not from our guess.
- **And it mirrors the decision's shape**: PolyStrata keeps both engines beside each
  other (`--family qwen36-strata` vs `--family qwen36`) and its own RTX 5090 table
  gives strata-q36 the prompt reads (8,958 vs 5,666 tok/s) and strata-poly the writes
  (`docs/BACKENDS.md:2318-2340`). Nothing in it runs qwen35moe inside a
  Flash-Next-shaped core.

## Memory estimates (35.5B params, weights-only; GGUF bpw from llama.cpp's published
## ratios for MoE files with untied lm_head: Q4_K_S 4.51, Q4_K_M 4.79, Q4_K_XL ~5.0,
## Q5_K_M 5.68, Q6_K 6.56, Q8_0 8.50 bpw; calibrated on a same-shape 30B-A3B file)

Params: embeddings 2x508.6M (untied) + attn 10x27.3M + GDN 30x33.6M + MoE 41x809M + MTP
extras ~4.2M = ~35.47B (experts 93.5%).

| quant | file | 1x T4 16 | 2x T4 16 | RX 9070 XT 16 | P40 24 | M2 Max 32 |
| --- | --- | --- | --- | --- | --- | --- |
| UD/IQ3 class (~15.5-16.5) | ~16 GB | hybrid only (KV@32K 0.7 + buffers ~1.5 do not fit alongside) | 1 GPU runs it, hybrid; no 2-GPU path | hybrid only | fits, plain | needs Metal (none yet) |
| Q4_K_S/M, UD-Q4_K_XL | 20.5-22 GB | hybrid (CPU pool; RAM >= ~48 GB) | same, single GPU | hybrid (upstream's measured config) | tight at 32K, fits at 16K; hybrid safe | needs Metal |
| Q5_K_M | ~25.5 GB | hybrid | hybrid | hybrid | hybrid (CPU pool) | fits alone |
| Q6_K | ~29 GB | hybrid | hybrid | hybrid | hybrid | fits (no Metal anyway) |
| Q8_0 | ~38 GB | hybrid | hybrid | hybrid | hybrid | no |

Runtime, per conversation: KV (10 attn + 1 MTP layer x 2 kv x 256, f16) ~22.5 KB/cell
(0.74 GB at 32K); GDN state 30 layers x 32x128x128 f32 ~63 MB + conv rows ~4 MB; engine
buffers ~1.1 GiB at 8K (an estimate - commit c2947a923 is upstream's hybrid-start VRAM
*refusal* fix ("a hybrid start that cannot fit its buffers says so with the numbers") and
states no such figure in message or diff). mmproj ~1-1.5 GB beside
it. q36's hybrid mode and the CPU pool are exactly the 16-GB-card story the MODELS.md qfn
row already tells ("one 16 GB card with ~96 GB of RAM").

## Ornith-1.5-35B-A3B (plan line 3: fine-tune, plain Q4_K_M..Q8_0, same arch)

Same arch string, same geometry - q36 needs no new code for it (the layout table and the
guard are per-arch, not per-checkpoint). Adds: download catalog + shown names + MODELS /
SPEEDS rows + a license check; its files are plain-quanted so the 1-D-tensor widening
(the newer copy's Q3_K..Q6_K/IQ4_XS case) matters; no UD mix, so no iq-kernel questions;
no MTP guarantee and no mmproj claim - both are optional in the engine
(`n_mtp_layers` 0 is legal, `check_architecture_qwen35moe` compares it against
block_count; pictures "where the model has them"). Open: its license and its GGUF's
actual `nextn_predict_layers` / template (verify from file metadata at download time,
not from the repo).
