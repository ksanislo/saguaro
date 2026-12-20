# REPORT-gl0-1-fixtures.md — job GL0.1 (Muse Glimmer 1.5 30B fixtures)

Base ba4dc3f9b (saguaro/q1-rel-140b9), branch saguaro/q1-gl0-1-fixtures. Commits: 3bcad4756 (tools + fixtures),
637fb7113 (models/glimmer + ctest), f51dc266c (DESIGN-glimmer-shared.md), this REPORT. CPU only: no GPU runs, no
engine runs, no paths outside the worktree (the one exception the job allows, /opt/llm/saguaro/.venv/bin/python,
was the only interpreter used; it has no pytest, so the tests are unittest).

## What was built

**tools/glimmer/** (modelled on tools/nemochonk, per the plan):
- geometry.py — the tiny configs (trunk: 4 layers = 3 local RoPE+SWA + 1 global NoPE, E 128, FFN 256, 2 Q : 1 KV
  heads of 64, vocab 256, softcap 20, logit_scale 0.1961161345243454, freq_base 500000; drafter: DFlash2, 2 blocks,
  target_layers [1, 2], block 16, conv kernel 2 group 16, rank 64, top_k 10) and the real GGUF metadata keys for
  both (from ref/scratch-headers and llama.cpp's loaders).
- gguf.py — GGUF v3 reader/writer + encodings (copy of tools/nemochonk/gguf.py; see deviations).
- gld.py — GLD1: the golden file format (NCG1's record layout under its own magic).
- tiny.py — the deterministic tiny GGUFs (seed 20261219, numpy-order weights, GGUF shape = the reversal).
- ref.py — the forward pass in numpy, a transcription of llama.cpp 3cf03257's muse-glimmer graph (weightless embd
  norm; QKV + gate from the pre-attn input; QK-norm eps 1e-5; RoPE on the local layers only with the incremental
  f32 theta of ggml_rope_cache_init and consecutive-pair rotation; GQA causal attention with the SWA window
  (is_masked_swa: masked when p1 - p0 >= n_swa); sigmoid gate between attn_out and o_proj; sandwich post-norms
  eps 1e-8; SwiGLU; head x logit_scale -> cap*tanh(x/cap)). f64 accumulation, f32 outputs.
- llama_ref.cpp — the CPU driver: decodes explicit token ids, dumps every named graph seam plus the head chain
  (logits_head, logits_scaled, result_output) and the API's logits to one GLD1; --check-dflash builds the
  drafter's context against the trunk's. Two llama.cpp specifics it works around: this build emits logits for
  every token only with an explicit all-1 batch.logits vector, and the scheduler gives a dead linear chain one
  shared buffer, so the head intermediates are captured by marking the two anonymous nodes "need" in the ask
  phase and picking them out by pointer in the answer phase.
- goldens.py — build / make / check / slice / run; the slice copies tensor bytes as they are (shards allowed,
  per-layer arrays subsetted, block_count rewritten).
- test_fixtures.py — 12 unittest checks.

**tests/fixtures/glimmer/** — manifest.json + tiny-glimmer.llama.gld (tokens + the 68 llama.cpp seams). The tiny
trunk: 59 tensors, 2,903,648 B, sha256 24737f1c9697c42a…; the drafter: 36 tensors, 1,560,416 B, sha256
d127b8f1b99ff8a2…. The goldens cover every seam the plan names: after QK-norm (Qcur/Kcur_normed, + Qcur/Kcur_rope
on the local layers), attention (attn_out), gate (attn_gate_proj/sig/gated), post-norms (attn_post_norm,
ffn_post_norm), FFN (ffn_inp/norm/out), the residuals (l_out), the embedding norm, and the head before/after
softcap (logits_head, logits_scaled, result_output, logits).

**models/glimmer/** — CMakeLists (glimmer_ref INTERFACE + GLIMMER_FIXTURE_DIR; ctest glimmer_fixtures runs
goldens.py check into the build dir, glimmer_ref_test reads it), ref/fixture.hpp (the GLD1 reader + the
tiny/sliced GGUF views over maya_artifact + the rel diff), tests/ref_fixture_test.cpp. The root CMakeLists adds
the family beside nemochonk.

**DESIGN-glimmer-shared.md** — the Q15 note: per GL0 kernel row, shared (src/kernels + a registry entry) or
models/glimmer only, against Qwen3.8-27B's shape, with the parameters each shared entry takes.

## Tests run, with results

- llama.cpp built CPU-only from 3cf03257f219afbe7334045ff7c6a06ac68c627d (scratch/llama-build, via
  scratch/build_llama_cpu.sh; the repo's own FetchContent pin and the plan's HIP toolchain name both say
  3cf03257 — the plan's Inputs line "6e57182938" is stale against the tree).
- `goldens.py make`: llama.cpp run twice on the tiny trunk, bit-equal; 68 seams vs ref.py, worst rel 9.26e-07
  (bar 1e-5); the drafter's context builds against the trunk.
- `tools/glimmer/test_fixtures.py` (unittest): 12/12 OK — deterministic bytes, loader-expected shapes, hparams
  read back, dflash GGUF, slice sha256-per-tensor + first-two-layers equality, round-trip through llama.cpp's
  loader, bit-equal reproducibility against the committed golden, goldens within bars, head-chain consistency.
- ctest (scratch/build-gl01, CPU-only, MAYA_GGML_DIR = the local checkout): glimmer_fixtures passed (1.75 s);
  glimmer_ref_test passed — 246 checks, 0 failed (68 seams at 1e-5; head from the GGUF rel 1.18e-07; embd_norm
  rel 7.05e-08; block 0's attn_q + QK-norm rel 1.34e-07; the slice's tensor table byte-identical; the drafter
  GGUF reads back).

## Deviations from the plan (all deliberate)

1. The tiny GGUFs are written with tools/glimmer/gguf.py (a copy of tools/nemochonk/gguf.py), not
   tools/gguf_writer.py: its add_f32 writes the numpy shape as-is, while llama.cpp's loaders expect dim 0 to vary
   fastest ((in, out) for (out, in) weights). Proven end-to-end: llama.cpp loads the tiny files and all 68 seams
   agree with the reference at <= 9.3e-07.
2. unittest, not pytest — the job's venv has no pytest.
3. The real-weight slice fetch is the manager's task: Meta's GGUF and the destination /opt/llm/models/… are
   outside this worktree, which the job may not touch. Delivered instead: the slice tool (goldens.py slice,
   bytes copied untouched), exercised on the tiny model (2-block slice; sha256 per tensor in test_fixtures.py,
   memcmp in ctest — the tree has no sha256 helper), and the rule that the real slice's goldens sit beside it on
   NVMe, never in git. Note: `goldens.py run --ref` on a real Q4_K slice needs a Q4_K dequantizer in gguf.py
   (not implemented); until then a real slice is llama-only.
4. The CUDA sm_75 build and the gfx1201 HIP syntax check were not run: GL0.1 contains no GPU sources, and both
   toolchain paths (/usr/local/cuda-13.1/bin/nvcc, /data/llm/toolchains/…) are outside the worktree. They belong
   to the kernel jobs (GL0.3 onward) and the manager, as the plan's own rule says (card checks are the manager's).
5. The drafter gets a loader + context round-trip, not golden math: its forward reference comes with GL0.7.
6. The 27B's GGUF header was not read directly (/opt/llm is outside the worktree); DESIGN-glimmer-shared.md uses
   the header read r2 recorded in ref/PLAN-glimmer.md §7 plus qwen35.cpp.

## What the card checks must prove later

- GL0 kernel parity on the card against these goldens (the CPU + fake-backend side is done here; the card batch
  is the manager's — GL0.9 ~1 h on mortar, the GL1 gates 15-24 h total per PLAN-glimmer §7).
- The CUDA sm_75 build (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) and the HIP syntax check
  (tools/hip_syntax_check.py --rocm …/rocm-7.1-syntax --ggml …/llama.cpp-3cf03257 --arch gfx1201) once the
  family's GPU sources exist (GL0.3+).
- The real-weight slice: HTTP-Range fetch of Meta's Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (repo
  meta-models/Muse-Glimmer-1.5-30B-GGUF rev 916bf4e6737f) and the drafter into
  /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/ (~3 GB; NVMe has ~34 GB free: never the whole file,
  never ZFS; stop and report if short of space), goldens beside them, then G2's KL check against the CPU
  reference (both K/V formats, both activation paths) — which also needs the Q4_K dequantizer above.
- The llama.cpp reference logits on mangonel's CPU for the real slice (PLAN-glimmer §7: ~10-20 tok/s, run idle).