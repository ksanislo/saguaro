# ref/gemma4: the Gemma 4 ground truth, re-extracted from this repo's git history

PLAN-n3-gemma4.md points at references outside this worktree (`/data/llm/ref/basalt`,
`/data/llm/ref/strata-main`, `/data/llm/llama.cpp-latest`, `/data/llm/ref/polystrata`);
those paths are off-limits from this worktree.  The same llama.cpp Gemma 4 sources are
already in OUR history: branch `saguaro/hy4` carries `engines/hy4/third_party/strata-llama`,
a llama.cpp tree frozen at pin `3cf03257f219afbe7334045ff7c6a06ac68c627d` (byte-identical
to upstream, no Strata edits - see its UPSTREAM.md), and that tree knows Gemma 4.  The
files here are `git show saguaro/hy4:<path>` output:

| File | Upstream path (at the pin) | Why it is here |
| --- | --- | --- |
| `gemma4.cpp` | `src/models/gemma4.cpp` | THE spec: `load_arch_hparams` (the GGUF metadata keys, the hybrid SWA pattern, shared-KV layers, the two RoPE bases, the per-type head dims), `load_arch_tensors` (tensor names and shapes, the PLE tables, the MoE router + shared expert), and the layer graph (QK- and V-norm, post-attn/post-FFN norms, the router's own norm+scale, per-layer embedding residual, per-layer out_scale, the final logit softcap, `h_nextn` for the drafter) |
| `gemma4-assistant.cpp` | `src/models/gemma4-assistant.cpp` | the assistant drafter: one trunk-less nextn stack with NO K/V tensors of its own - its attention reads the target's last two caches through `ctx_other` (the share map at `src/llama-model.cpp:2687` in the same tree); input `concat(target tok_embd, h)` via `nextn.pre_projection`, recurrent `h` out via `nextn.post_projection` |
| `mtmd-gemma4v.cpp` | `tools/mtmd/models/gemma4v.cpp` | the picture tower: patch conv, x/y position tables, half-split NeoX 2D RoPE, ViT, avg-pool pooler, Gemma4ClippableLinear (clamped mm), Gemma4MultimodalEmbedder |
| `mtmd-gemma4a.cpp` | `tools/mtmd/models/gemma4a.cpp` | the audio Conformer encoder (chunked local attention with RPE, softcap 50) - noted for completeness; the plan's scope is text + pictures |
| `mtmd-gemma4uv.cpp` / `mtmd-gemma4ua.cpp` | `tools/mtmd/models/gemma4uv.cpp`, `.../gemma4ua.cpp` | the unified-variant embedders (patch embedder without the ViT; audio pass-through) |

Companion facts read the same way from that branch (`src/llama-arch.cpp/h`,
`src/llama-hparams.h/cpp`, `src/llama-model.cpp`) and from the already-vendored
`ref/upstream-llama.cpp/` (llama.cpp `272aad8b9`, newer pin): the GGUF key strings
(`gemma4.attention.sliding_window_pattern`, `.shared_kv_layers`, `.key_length_swa`,
`rope.freq_base_swa`, `embedding_length_per_layer_input`, `final_logit_softcapping`,
`nextn_predict_layers`), the tensor-name strings (`per_layer_token_embd`,
`blk.%d.inp_gate`, `blk.%d.layer_output_scale`, `nextn.pre_projection`, ...), the
type map (30 layers = 26B-A4B, 60 = 31B, 35 = E2B, 42 = E4B), the per-layer accessors
(`is_swa(il)`, `n_rot(il)`, `n_embd_head_k(il)` switch full vs swa), and the tokenizer
(`tokenizer_model == "gemma4"`, `pre_type gemma4`: SPM-style BPE, raw-UTF-8 byte tokens,
BOS always, EOG set `<eos>` / `<turn|>` / `<|tool_response>`).

Nothing here is wired into any build; keep this directory out of CMake, like
`ref/upstream-llama.cpp`.
