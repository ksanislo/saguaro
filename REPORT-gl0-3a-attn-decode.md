# REPORT-gl0-3a-attn-decode.md — job GL0.3a (Muse Glimmer 1.5 30B, attention decode)

Base 687dbb86b (the merge of saguaro/q1-gl0-1-fixtures, the plan's after=), branch saguaro/q1-gl0-3a-attn-decode.
Commits: d73208946 (the shared kernels), 702fc3478 (the family kernels + the five tests), f5837633b (the
device-build fixes the CUDA / HIP checks turned up), this REPORT. CPU only: no GPU runs, no engine runs, no card
time - the CUDA and HIP sides are compile-only, per the plan's rule that card checks are the manager's. The only
out-of-worktree paths are the two toolchains the plan names (/usr/local/cuda-13.1/bin/nvcc,
/data/llm/toolchains/rocm-7.1-syntax + llama.cpp-3cf03257) and the venv interpreter that generated the fixtures.

## What was built

**Shared - src/kernels + registry entries, DESIGN-glimmer-shared.md's three GL0.3a rows:**
- include/maya/kernels/glimmer_splitk.hpp - the split-K policy one header both backends compile: the tiling
  (kGlmSplitChunk 1024, kGlmMaxSplits 64), the per-split chunk range, the partials layout (gqa rows of
  (m, l, o)) and the sequential merge.
- include/maya/kernels/glimmer_attn.hpp - the QK RMS-norm, the sigmoid output gate and the split-K decode over a
  two-span K/V store view in F32 / FP16 / INT8-g32, the rows dimension throughout; the view / record layout the
  family's INT4 decode reuses. head_dim a multiple of 32 in [32, 256].
- include/maya/kernels/glimmer_decode_body.cuh - the loader-templated kernel bodies: the FP32 warp-shuffle decode
  (every class) and the FP16-wmma tensor-core decode (sm_70+ / gfx11 / gfx12), both over the split-K partials.
- src/kernels/cuda/glimmer_attn.cu - the one CUDA/HIP source: the FP32 warp path everywhere, the FP16 TC path
  routed at runtime (tc_device_ok, the glmd_batch rdna_wmma_device pattern), the merge kernel.
- src/kernels/cpu/glimmer_attn.cpp - the CPU twin in ref.py's order (the side the goldens hold).
- src/kernels/glimmer_attn_parity.cpp - the CPU twin against a naive reference written from the layout documents.
- The registry carries attn_qk_norm and attn_out_gate (portable) and attn_decode_splitk (cuda mma_f16 + hip
  wmma_gfx11 / wmma_gfx12 + portable FP32); the header is regenerated and tools/test_kernel_registry is 24/24.

**Family - models/glimmer/kernels, Glimmer-only per the same design note:**
- glm_kv_fmt.hpp - Meta's INT4-g32 KV format (fractional_q4, per the QAT spec): group 32 along head_dim, per
  (token, kv head, side), span / fp16 scale / fp16 fractional offset / rtne code clamped to [0,15], dequant
  (q+offset)*scale. The record is hd/2 code bytes + hd/8 metadata - 80 B per (token, kv head, side) at head 128
  (40 B at 64). The INT8 amax scale bits live here too; INT8-g32 is the plan's alternative setting.
- glm_rope.hpp - ref.py's RoPE: ts = powf(base, -2/head_dim) host-side, theta = fp32(pos) then i sequential f32
  multiplies of ts (never pos*ts^i), consecutive-pair rotation over the full head_dim; f64 cos/sin on the CPU
  twin, cosf/sinf on the device.
- glm_store.hpp - the FP16 ring store (capacity window+16 = 2064, slot pos % capacity, wraps, no growth) and the
  global host/VRAM two-tier store (host region [0,split) then the VRAM window [split,n)), with the backend-
  agnostic view resolution (one- or two-span GlmKvView, the append plan) both backends share.
- glm_attn.hpp / glm_attn_cpu.cpp / glm_attn.cu - the fused decode step (QK-norm -> RoPE on the local layers
  only -> append -> resolve views -> split count -> split-K decode -> sigmoid output gate, advancing the global
  store's depth): the CPU twin in ref.py's order and the one CUDA/HIP source (the rope / append / INT4-merge
  kernels, the host staging of the views + plan over the stream, the runtime INT4 routing). The decode reads the
  INT4-g32 default or the INT8 setting over either store.

**Tests - models/glimmer/tests, CPU only, each TU-compiling the CPU twin (the qfn_source_test pattern) so it runs
unchanged in a GPU build:** glm_kv_fmt_test, glm_ring_test, glm_rows_test, glm_fake_host_test, glm_attn_ref_test.
CMake adds the glimmer_kernels library (the device source under a GPU build, the CPU twin otherwise) and the five
ctest entries.

## Tests run, with results

All six green CPU-only, re-run after the final device-fix commit:
- glimmer_attn_parity - 19716 checks, 0 failed (the shared CPU twin vs a naive reference: F32 / FP16 / INT8-g32,
  splits 1/2/3/5/8 with empty tails, two-span views, per-row lengths, in-place norm, the refusals).
- glm_kv_fmt_test - 7717 checks, 0 failed (INT4-g32 and INT8 against Meta's formula and the record layout).
- glm_ring_test - 1049114 checks, 0 failed (the ring's slot / wrap / span resolution across the 2064 wrap).
- glm_rows_test - 2137 checks, 0 failed (rows 1 / 4 / 16 with per-row views; the two-span equivalence).
- glm_fake_host_test - 226 checks, 0 failed (the CUDA path's host logic over the fake device: the ring slot, the
  global host/VRAM tier, the two-span view equivalence, bit for bit).
- glm_attn_ref_test - 23 checks, 0 failed against gl0-1's tiny goldens; worst rel - norm 2.01e-07, rope 2.01e-07,
  decode 4.08e-07, sig 6.19e-08, gated 6.79e-08, fused 4.41e-07 (bar 1e-05). The tiny trunk's 3 local RoPE+SWA
  layers and its 1 global NoPE layer, the fused step end to end.
- tools/test_kernel_registry - 24/24 OK.

The plan's two required build checks, both passing:
- CUDA sm_75 - cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 builds maya_kernels (src/kernels/cuda/glimmer_attn.cu) and glimmer_kernels
  (models/glimmer/kernels/glm_attn.cu) clean for compute_75; also verified as standalone nvcc -arch=sm_75 object
  compiles. The only warnings are pre-existing (weights.cpp, glm_fast.cu, exl3.cu); none name these two kernels.
- HIP syntax - tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --ggml .../llama.cpp-3cf03257 --arch gfx1201
  is 92/92 over the default src glob (which carries the shared glimmer_attn.cu), and the family glm_attn.cu is
  clean when passed explicitly (the tool gained -I models for that; see deviations).

## Deviations from the plan (all deliberate)

1. The real 5-layer Q4_K slice parity is the manager's: the slice and its goldens live outside this worktree and
   need a Q4_K dequantizer (gl0-1's F1/F2, manager-answered). Delivered here is the tiny-model parity -
   glm_attn_ref_test holds the fused step to gl0-1's goldens on the tiny trunk's 3 local + 1 global layer.
2. The RoPE's device path uses cosf / sinf while the CPU twin keeps ref.py's f64 cos / sin - the per-backend
   reduction rule; the goldens hold the CPU side. ts is computed once on the host (powf) and passed in, so the
   device's theta walk multiplies the same bits the CPU's does; only the final cos / sin differ, inside the bar.
3. Meta's INT4 formula's fp16 scale caps a group's span at 15 * 65504 (above it the scale overflows to inf); the
   format test's magnitudes stay inside that domain and the header notes it.
4. The fake-host test's expected K is transcribed in ref.py's exact f32 norm path (the shared kernel's add /
   sqrt / divide are all f32) and with NoPE - not rope - on the global layer. gl0-1's golden-test transcription
   is an f64-sqrt approximation, fine under its 1e-5 bar but not under a bit compare; both points were settled
   while the test was developed.
5. The plan's HIP command globs src/ only; the family glm_attn.cu lives under models/. Rather than change the
   default glob (which would pull in nemochonk's gdp.cu), the tool gained an additive -I models so a models/
   kernel passed to it resolves its includes; the default command and nemochonk are untouched.
6. The TC paths (sm_75 FP16-wmma, gfx11/12 wmma) compile but are not exercised on a CPU-only host; the FP32
   warp-shuffle path is the CPU-verified fallback and what the goldens pin. On-card TC parity is the manager's.

## What the card checks must prove later

- Kernel parity on the card against these goldens and the real slice (the CPU + fake-backend side is done here;
  the card batch is the manager's, per the plan's rule).
- The TC path on the card: the runtime routing (tc_device_ok / the RDNA wmma probe) actually selecting the FP16
  TC kernels on sm_75 / gfx11 / gfx12, and their bits against the CPU twin - the FP32 path is what is proven here.
- The real geometry's decode (2 K/V heads x 16 Q rows, head 128) and both K/V formats (INT4-g32 default, INT8).
- The real slice's G2 KL check against the CPU reference, which needs the Q4_K dequantizer (gl0-1's open item).
- The long-position RoPE: the real model's positions reach ~1M, where theta's ulp is ~0.06 and cos moves by that;
  ts is host-side and the device walk multiplies the same bits, but the on-card cosf / sinf against the f64
  reference at large theta needs confirming on the card.