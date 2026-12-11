# Upstream llama.cpp reference sources

Files from **ggml-org/llama.cpp @ `272aad8b984a4470d26f14bea8d958be68ac7c0c`** (master, 2026-09-30;
MIT) that `ref/glm.py` and the GLM kernels cite by line. They are no longer kept in this repository:
fetch them at that commit (command below) and the line references hold.

The one file that matters most is `glm5-next.cpp` - the llama.cpp implementation of exactly
this architecture (GLM-5.3-Flash: hybrid KDA + nope-MLA with a k-pool DSA indexer, mHC
residual streams, DeepSeek-style MoE). `ref/glm.py`'s docstrings cite it by line.

| File | Why it is here |
| --- | --- |
| `glm5-next.cpp` | THE spec: load_arch_hparams (metadata keys), load_arch_tensors (tensor names + shapes), the graph (mHC pre/sinkhorn/post, KDA layer, k-pool indexer, nope-MLA layer, MoE) |
| `kimi-linear.cpp` | the KDA-family reference for the linear layers |
| `llama-arch.cpp` | the LLM_KV key strings and LLM_TENSOR GGUF names the conversion will write |
| `llama-graph.cpp` / `llama-graph.h` | build_moe_ffn (sigmoid + selection-bias semantics), build_ffn (swiglu clamp selection), the delta-net base declarations |
| `models.h` / `models.cpp` | build_gdn_l2_norm, the delta-net base class |
| `ggml.h` | the fused-op contracts: ggml_gated_delta_net (state layout, KDA gate axis), ggml_lightning_indexer, ggml_dsv4_hc_comb |
| `ggml.c` / `cpu-ops.cpp` | the reference kernels: gated_delta_net recurrence (ops.cpp L10898-11050), swiglu_clamp (ops.cpp L3408+) |
| `qwen35moe.cpp` | Qwen3.6-35B-A3B's spec (N1, ROADMAP-q36.md): load_arch_hparams / load_arch_tensors / the graph + the graph_mtp NextN draft head (same SHA as everything here) |
| `qwen4exp.cpp` | Qwen3.8-Flash-Next's spec (HC + DSA indexer + PLE), for the qwen35moe diff - note its `[TAG_QWEN4_REIMPLEMENT]` header: upstream marks this graph "pending reimplementation, do not use as a reference" |
| `qwen35.cpp` / `qwen3next.cpp` | the dense cousin and the GDN-family predecessor, for the same diff |

Fetch any of them with:
`curl -sL -o <name> https://raw.githubusercontent.com/ggml-org/llama.cpp/<sha>/<path>`
(paths: src/models/, src/, ggml/include/, ggml/src/, ggml/src/ggml-cpu/).
