# ref/basalt - the Basalt Gemma 4 adapter, as seeded for the n3b roadmap pass

Manager-seeded into this worktree 12-03 from the plan's reference clone (`/data/llm/ref/basalt`,
off-limits from here). Provenance cannot be verified inside the worktree (no `.git` came with it);
nothing kept here was edited.

Kept (exactly what PLAN-n3b-gemma4-refs.md names):

- `gemma4.md` - Basalt's Gemma 4 model page: the three sizes with layer/window counts, widths and
  expert counts, pack bytes, memory tables, chat dialect and measured speeds.
- `gemma4/` - its `src/models/gemma4/`: `meta.hpp` (GGUF-key validation), `pack.hpp/.cpp` (geometry:
  window, pattern, per-class head dims and kv heads, two rope bases, partial rotary, softcap, k_eq_v,
  drafter keys), `model.hpp/.cpp` (pack load, cache sizing, expert tier, drafter load), `prompt.hpp/.cpp`
  (chunked prompt path), `session.cpp` (decode windows, drafter chain, KV pool, checkpoints),
  `experts.hpp/.cpp` (tier hand-off), `adapter.cpp` (tokenizer, tool/thinking grammar, EOG trio),
  `vision.hpp/.cpp` + `vision_encoder.hpp/.cpp` (picture plan, 27-layer ViT staging), the parity tests
  `kernels/kernels_parity.cpp` (GPU) and `vision_test.cpp` (CPU), and `kernels/attn.cu`,
  `kernels/attn_mma.cu`, `kernels/attn_split.cuh`, `kernels/glue.cu`.

Basalt runs Blackwell only (FP8/NVFP4/MXFP8 tensor cores, its own pack format converted from the BF16
checkpoint). Per the n3 plan its value to us is model logic and measured facts, never kernels.
License: MIT per the plan's wording; no license text came with the seed.
