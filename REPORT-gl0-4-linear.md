# REPORT-gl0-4-linear.md — job GL0.4 (Muse Glimmer 1.5 30B, dense linear layers and norms)

Base 232accb06 (saguaro/q1-gl0-4-linear, after gl0-1-fixtures). Commits: 77e01528d (API + CPU backend),
1f535d154 (synthetic test), 9d3b242e8 (golden-parity test), 3d0f0316d (CUDA / HIP single source + CMake
wiring), this REPORT. CPU only for every numeric result: no GPU runs, no card time, no engine runs — the
two toolchain checks the plan binds (the CUDA sm_75 build, the HIP syntax check) are compile-only, and the
on-card parity is listed below as the manager's.

## What was built

**models/glimmer/kernels/** — the dense linear layers and norms, one API over two backends:

- `linear.hpp` — the GL0.4 API. The stable ggml type ids the registry kernel also takes (F32, F16, Q4_0,
  Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, Q2_0 — no ggml runtime dependency enters the
  library); the q8_1 activation format at 36 B / 32 (llama.cpp's `quantize_q8_1`: an fp16 scale, an fp16
  warp sum of the ORIGINAL floats, int8 codes — Q4 step 1, the bring-up parity's format); `gemv` /
  `gemv_q` over rows 1..16; the fused `[q, gate, k, v]` projection `qkv_gate` (quantise the activation
  once, all four read that one buffer); SwiGLU; the post-norm + residual + pre-norm + quantise
  `sandwich`; and the embedding read `embd_norm` with its weightless RMS-norm fused in. Weights are row-major
  GGUF blocks in the caller's buffer, unmodified — the same blocks `maya::kernels::native_mmvq` reads.
- `linear_body.inc` — the one body both backends run, so a block's decode and an element's op order are the
  same on every backend. The q8_1 quantise reproduces llama.cpp's warp butterfly (the `__shfl_xor_sync`
  add order at 16, 8, 4, 2, 1) bit for bit; the GGUF block decodes are transcribed from the same
  ggml-quants.c at llama.cpp 3cf03257 that `maya/artifact/dequant.hpp` transcribes; the norms follow
  ggml-cpu's order (a double sum of f32 squares, an f32 mean and scale, then f32 `(x * scale) * w`). The
  fp16 conversions come from `maya/kernels/f16_bits.hpp` (bits checked against numpy's float16), not
  `cuda_fp16.h`, so one source serves nvcc and hipcc alike.
- `linear_cpu.cpp` — the host backend, the one every test in this job runs and the one a build without
  CUDA / HIP gets. A GEMV row accumulates f32 products in double and rounds once to f32 (ref.py's `mm`);
  it is the numerical reference the goldens are held to.
- `linear.cu` — the CUDA / HIP single source (nvcc sm_75+, hipcc wave32), running the same body. What is
  per backend is the launch shape and the reductions: a norm's sum of squares reduces by a warp shuffle
  tree (nemochonk's gdp pattern, 32-thread blocks, wave32 on every target); a GEMV output is one thread
  accumulating its dot in double in element order like the CPU reference, dequantising its weight row block
  by block into a 256-element stack scratch (the correctness-first shape, N0's precedent); the sandwich is
  one warp per row with the post-norm in dynamic shared (n floats, 26 KB at 30B's 6656); rows 1..16 launch
  at once and the reads chunk into ≤8-row launches. `embd_norm` is the CPU backend's verbatim — the row
  dequantised on the HOST by design (the plan's "Q4_K row dequant on the host"), no kernel, host pointers
  on every backend. `linear_body.inc`'s `GL_DEVICE` is `__host__ __device__` under nvcc / hipcc so that
  host half calls the same body (the g++ branch is untouched).

**models/glimmer/tests/** — two test modules, both registered in ctest:

- `linear_test.cpp` (no fixtures) — the synthetic checks, 1247 of them.
- `linear_fixture_test.cpp` — the golden parity, 94 checks. Takes optional `[model.gguf] [golden.gld]`
  arguments, so it runs unchanged on a quantised slice once its goldens exist.

**models/glimmer/CMakeLists.txt** — the `glimmer_linear` target picks `linear_cpu.cpp` or `linear.cu` per
build (nemochonk's pattern: `LANGUAGE HIP` + `maya_hip_runtime` for the AMD build); `glimmer_linear_test`
and `glimmer_linear_fixture_test` are registered in ctest, the latter behind `glimmer_fixtures`.

## Tests run, with results

All on the CPU backend (the numeric ground truth), CPU-only:

- `glimmer_linear_test` — **1247 checks, 0 failed**. What it holds: the type table (`supported` /
  `min_n_in` / `weight_bytes` over all 64 ids); this body's GGUF decodes against `maya/artifact/dequant.hpp`
  block for block on random bytes, for all ten quantised types — the two agree on every value, NaN scales
  included, which is the check that the transcribed decodes are the transcribed decodes; the q8_1 format
  against an independent recomputation of the scale, the codes and the block sum, plus the round trip; every
  accepted type through a synthetic tensor in both activation forms (`gemv_q` and `gemv`) against maya's
  decode dotted in double; the rows dimension — a 16-row call against one row at a time, row for row on both
  paths (so rows 1 / 2 / 16 are equal row by row), and a q8_1 block never spanning rows so one row
  quantises the same alone as in a batch; the fused entries **bitwise** (memcmp) against the compositions
  they fuse — `qkv_gate` against quantise-once plus four `gemv_q`, `swiglu` against `silu_mul` plus
  quantise, `sandwich` against `rms_norm` plus residual plus `rms_norm` plus quantise; and `embd_norm` over
  every type against an independent dequant plus weightless norm. Four test bugs were found and fixed on the
  way, none of them the library's.
- `glimmer_linear_fixture_test` — **94 checks, 0 failed**. Every seam this job owns, on the tiny model
  (4 layers) and on the committed 2-block slice, at the goldens' own 1e-5 bar: `embd_norm`, and per layer
  `attn_norm`, `attn_gate_proj`, `attn_o_proj`, `attn_post_norm`, `ffn_inp`, `ffn_norm`, `ffn_out`,
  `ffn_post_norm`, `l_out`. **Worst rel 4.55e-07 on the trunk and 3.29e-07 on the slice** — three orders of
  magnitude under the bar. The attention core between `attn_norm` and `attn_o_proj` is GL0.3a's, so
  `attn_o_proj` is fed the golden's own `attn_gated` and this library runs everything from there; the
  sandwich supplies `ffn_inp` and the FFN's pre-norm in one call, the fused form ref.py spells out in four
  lines. The q8_1 activation path runs the same seams at a 0.1 bar and lands at **2.96e-02 worst** — the
  format's own error (about seven bits per value), not a correctness bar; what that pass proves is the
  quantised path lands near the golden at all.
- `glimmer_fixtures` (goldens.py check) and `glimmer_ref_test` (GL0.1's, 246 checks) — both green; the
  family's existing tests are unaffected by this job's changes.

Toolchain checks the plan binds (compile-only, no GPU run):

- **CUDA sm_75 build** — `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75` compiles `linear.cu` and links `glimmer_linear` + both tests clean (PTX for
  sm_75 embedded).
- **HIP syntax check** — `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201` passes **91 of 91** as the plan names it,
  and **1 of 1** with `models/glimmer/kernels/linear.cu` named.

## Deviations

- **Licence (D-043).** `linear_body.inc` transcribes the GGUF block decodes and the q8_1 quantise's warp
  butterfly from `ggml/src/ggml-quants.c` at the pinned llama.cpp 3cf03257 (MIT); its header carries the
  explicit notice — "MIT License, Copyright (c) 2023-2026 The ggml authors" — in the form the tree's own
  ggml transcription uses (`src/kernels/cuda/dequant_bf16.cu:1-3`). The fp16 conversions are this tree's
  (`maya/kernels/f16_bits.hpp`), and the norms / op order mirror this job's `tools/glimmer/ref.py`; no other
  third-party code is ported. Note for the reviewer: `LICENSES/THIRD-PARTY` lists only Strata and Project
  Maya and carries **no** ggml / llama.cpp entry, so every existing ggml transcription in the tree
  (`dequant_bf16.cu`, `dequant.hpp`, the QFN natives) relies on its in-file notice alone; I followed that
  convention rather than add a one-off `THIRD-PARTY` line inconsistent with the rest. If the rule wants a
  `THIRD-PARTY` line for lifted kernels, that is a root-file edit outside this job's paths — flagged, not
  made.
- **"MMQ for reads" is not in this job's `linear.cu`.** The plan lists it under the job; it is a shared /
  registry kernel per DESIGN-glimmer-shared.md (the registry mechanics "GL0.3-GL0.10 follow"), not a
  models/glimmer-only piece, and it is a GPU kernel the CPU-only tests here cannot exercise. This job's
  `linear.cu` implements the API's documented read shape instead — reads (rows > 16) chunk into ≤8-row
  launches with a per-thread dequant, the correctness-first shape — and the CPU backend runs the same GEMV
  loop for every row count, as ref.py's `mm` does. The MMQ / registry read pass is a later job; the card
  check below should benchmark it.
- The plan's "CPU tests and the fake backend only" is read as "no real hardware": every numeric result here
  is the CPU backend, and the two toolchain checks are compile-only. No GPU was run, no card time used, no
  engine started.

## What the card checks must prove later

The manager's, per the plan ("card checks are the manager's"). None of these ran in this job:

1. **GPU kernel parity against the goldens.** Run `linear.cu`'s backend on the card against the committed
   goldens (tiny + slice) at the 1e-5 bar on the f32 path. The CPU backend is the numerical reference and
   the GPU runs the same per-element body, but the GPU's reductions differ in add order (a warp shuffle tree
   for the norms, a per-thread double dot for the GEMV) — linear.hpp's numerics note holds them to within
   an ulp or two of the CPU, and the card is where that is actually measured, not assumed.
2. **q8_1 bit-exactness on the card.** The q8_1 butterfly sum and block quantise reproduce llama.cpp's warp
   butterfly bit for bit on the CPU; the card check should confirm `quantize_q8_1`'s blocks on the card are
   the same bits (the add order is reproduced, but real warp behaviour is what proves it).
3. **The real Q4_K slice's run.** `glimmer_linear_fixture_test` takes `[model.gguf] [golden.gld]` and runs
   unchanged on a quantised slice — but the real slice's goldens do not exist yet (GL0.1's F1: the real-weight
   slice fetch under `/opt/llm/models`, and the G2 KL check that follows needs a Q4_K dequantizer in
   gguf.py — both the manager's, both recorded in GL0.1's BLOCKED). Once they exist, run the fixture test
   against them; this library accepts the slice's Q4_K / Q6_K / Q8_0 and UD types as-is.
4. **The read path and the eventual MMQ.** Benchmark / verify rows > 16 (the ≤8-row chunked launches here,
   and the MMQ / registry pass when it lands), and the fused `[q, gate, k, v]` projection at the 30B's real
   row counts (4096 + 4096 + 256 + 256).
5. **`embd_norm` on the host path.** On the card it runs on the host (no kernel) — confirm the embedding
   gather + weightless RMS-norm matches on that path, and that the Q4_K row dequant on the host is the
   intended cost/benefit at the 30B's vocab.