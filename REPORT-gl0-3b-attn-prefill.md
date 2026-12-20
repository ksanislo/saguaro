# REPORT-gl0-3b-attn-prefill.md — job GL0.3b (Muse Glimmer 1.5 30B, attention prefill)

Base c3383767d (the merged tip of saguaro/q1-gl0-3a-attn-decode, fast-forwarded in first per the plan's inputs),
branch saguaro/q1-gl0-3b-attn-prefill. Commits: 197cbad80 (the shared prefill CPU side), 73955274c (the shared
prefill device side + registry), 0031f8f2d (the family prefill + the two tests), bf3cd9ea0 (the real 2,048-window
parity case), this REPORT. CPU only: no GPU runs, no engine runs, no card time, no nvidia-smi — the CUDA and HIP
sides are compile-only, per the plan's rule that card checks are the manager's. The only out-of-worktree paths are
the two toolchains the plan names (/usr/local/cuda-13.1/bin/nvcc, /data/llm/toolchains/rocm-7.1-syntax +
llama.cpp-3cf03257). No SAGUARO_* env knob (CFG-2). No llama.cpp source lifted — the kernel is original, following
our tree's own fattn / native_flash_attn prefill patterns and ref.py's documented mask, so no MIT notice is owed.

## What was built

**Shared — src/kernels + registry, DESIGN-glimmer-shared.md's prefill row (tile geometry is shared, Meta's
INT4-g32 format / RoPE / stores stay family):**
- include/maya/kernels/glimmer_prefill.hpp — the prefill contract: GlmPrefillShapes {rows, n_heads, n_kv,
  head_dim, chunk, gqa()}, glimmer_attn_prefill(views, q, out, shapes, fmt, base, window, stream). q/out layout
  [rows][chunk][n_heads][head_dim]; the same one- or two-span GlmKvView and element formats as the decode; the
  views must cover [0, base+chunk). glm_prefill_klo(p, window) — the valid key range lower bound
  max(0, p-window+1) — is MAYA_HD here so the CPU twin, the family's INT4 twin and both device bodies compute the
  same range.
- src/kernels/cpu/glimmer_prefill.cpp — the CPU twin in ref.py's order: f64 score, f64 online-softmax statistics
  refined per query row, the causal + is_masked_swa mask taken as the valid range [klo, p] so a query is never
  empty (window 0 = global causal-only).
- include/maya/kernels/glimmer_prefill_body.cuh — the loader-templated device bodies: glm_prefill_warp_kernel
  (the FP32 warp-shuffle prefill, every class — sm_61 FP32 and the FMA fallback, grid.x = units*chunk*gqa, block
  32) and glm_prefill_tc_kernel (the FP16-wmma tensor-core prefill, sm_70+ / gfx11 / gfx12 — the GQA group as the
  M = 16 tile, two passes over [klo, p] with the mask as the range and only the last tile's tail masked at the
  read, direct output, grid = dim3(units, chunk), block 32), reusing gl0-3a's GLM_TC_BODY / stage_tile / kTileStride.
- src/kernels/cuda/glimmer_prefill.cu — the one CUDA/HIP source: the host entry, the dimension / view refusals,
  and the runtime routing (the TC path only where the device has the FP16 matrix cores — tc_device_ok, the
  glmd_batch rdna_wmma_device pattern — the format stages and gqa <= 16). The TC key loop is the simple per-tile
  stream (p0 += 16) for the #35129 gfx1201 chunk > 64 hazard class.
- src/kernels/glimmer_prefill_parity.cpp — the CPU twin against a naive exact-softmax reference written from the
  mask documents: all three shared formats (F32 / FP16 / INT8-g32), the plan's chunks (64 / 512 / 2,048 / 4,096
  and smaller), prompt lengths across the window edge (W-1 / W / W+1 / 2W / 2W+5), two-span views, rows 1-2, the
  refusals — plus the real 2,048 window at a prompt crossing its edge (bf3cd9ea0).
- The registry carries attn_prefill (cuda mma_f16 + hip wmma_gfx11 / wmma_gfx12 + portable FP32); the header is
  regenerated (25 classes, 21 variants, 9 ops) and tools/test_kernel_registry is 24/24, gen --check exit 0.
- CMake: the twin joins maya_kernels_cpu, the .cu joins maya_kernel_sources (the HIP GLOB picks it up), ctest
  glimmer_prefill_parity (TIMEOUT 600) beside glimmer_attn_parity.

**Family — models/glimmer/kernels, Glimmer-only per the same design note:**
- glm_attn.hpp / glm_attn_cpu.cpp / glm_attn.cu — glm_int4_prefill (Meta's INT4-g32 loader into the shared bodies,
  the routing decode's shape — the warp path everywhere, the FP16-TC path where the device has the matrix cores and
  gqa <= 16) and the glm_kv_prefill routing entry (INT4 -> the family's, F32 / FP16 / INT8-g32 -> the shared
  kernel). The CPU twin is the f64 online-softmax over the INT4 loader. The K/V is read exactly as decode writes
  it (the same quantise), so the global layers read INT4-g32 (default) and INT8 (setting) per the plan.
- models/glimmer/tests/glm_prefill_ref_test.cpp — the tiny model's whole prompt prefilled in chunks, and chunked
  with a partial last chunk, through the ring (the local layers) and the host-tier + VRAM-window global store (the
  global layer), held to the golden llama.attn_out, chunks {T, 8, 7} over T=40.
- models/glimmer/tests/glm_prefill_decode_test.cpp — prefill-then-decode == decode-only in both K/V formats the
  plan names (the trained INT4-g32 and the INT8 setting), the K/V appended through the global store's append.
- models/glimmer/CMakeLists.txt — glm_prefill_ref_test (FIXTURES_REQUIRED glimmer_fixtures) and
  glm_prefill_decode_test (no fixtures), both LABELS glimmer.

## Tests run, with results (all green, CPU only)

- ctest -L glimmer: 9/9 passed — glm_kv_fmt, glm_ring, glm_rows, glm_fake_host, glm_prefill_decode,
  glimmer_fixtures, glimmer_ref_test, glm_attn_ref_test, glm_prefill_ref_test.
- glimmer_prefill_ref_test: 15 checks, 0 failed, worst rel 2.23e-07 vs the 1e-5 bar.
- glm_prefill_decode_test: 20992 checks, 0 failed.
- ctest glimmer_prefill_parity: 86 checks, 0 failed, ~26 s (the 2,048-window crossing case included).
- tools/test_kernel_registry: 24/24 OK; tools/gen_kernel_registry.py --check: exit 0.

## The plan's two required build checks (run first-hand, both pass)

- CUDA sm_75: cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 — maya_kernels (glimmer_prefill.cu) and glimmer_kernels (glm_attn.cu) compile
  clean for compute_75; no warning names glimmer_prefill or glimmer_attn (only the pre-existing exl3 / weights
  ones). A standalone nvcc -arch=sm_75 -std=c++20 -I include -c of glimmer_prefill.cu is clean too.
- HIP syntax check: python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16 — 93/93 over the default src glob (which
  includes glimmer_prefill.cu) and 1/1 for the family glm_attn.cu passed explicitly, all clean for gfx1201.

## Deliberate deviations / scope notes, for the manager

1. The sm_75 TC path uses nvcuda::wmma on sm_70+ (covering both the sm_70 WMMA and the sm_75 FP16 TC rows), as
   gl0-3a's decode does; the sm_75 mma.sync optimisation is GL0.9's tuning pass, not GL0.3b's.
2. The plan's "prompt scratch + the ring gets the tail" production layout is the engine's (GL1) / the tier
   machinery's (GL1.3) concern: the kernel reads the resolved views (the same two-span contract as decode). The
   tests drive it through the ring (the golden test) and flat two-span views (the parity).
3. No fused prefill step (the decode's glm_attn_decode_step analogue) was added: the plan's job is the prefill
   tiles, and the tests orchestrate norm -> rope -> append -> prefill -> gate seam by seam. A fused step belongs to
   GL1's engine wiring.
4. The large-L parity cases (L=2,100 > W=2,048) use a small head geometry (head_dim 32, n_kv 1, gqa 2) to bound
   the O(L*W) cost; the window logic is W-parameterised, so the real 2,048 path is pinned there and at small W.
5. The real 5-layer Q4_K slice parity stays the manager's item (MANAGER-NOTE.md's "still owed": the llama.cpp CPU
   reference logits on the real slice, G2 needing a Q4_K dequantizer in gguf.py first; gl0-3a's BLOCKED.md that
   carried it was ruled by the manager and dropped in b9598ce3a); the golden test is the tiny-model half. The TC
   paths are compile-only here — the FP32 warp path is the CPU-verified fallback.

## What the card checks must prove later (the manager's)

1. On-card prefill parity on sm_75 and gfx1201 — the warp and the TC paths against the CPU twin / the goldens.
2. The gfx1201 chunk / ubatch > 64 confirmation (llama.cpp #35129's hazard class) — the TC path's simple per-tile
   key loop is the mitigation; the card must confirm it holds at the real chunk sizes.
3. The real geometry (32 Q : 2 KV heads, head 128, chunk 2,048) and the real 2,048 window at production sizes.
4. The real slice's G2 KL (needs the Q4_K dequantizer + the slice goldens) and the long-position RoPE (the
   cosf/sinf per-backend reduction gl0-3a deferred).

## Findings for the manager (not fixed here — out of gl0-3b's scope)

1. gl0-3a's decode TC launch dimensions look wrong: src/kernels/cuda/glimmer_attn.cu:188 launches the TC kernel as
   <<<units, splits>>> (grid=units, block=splits), but the kernel reads blockIdx.y as the split and threadIdx.x as a
   32-lane warp lane, so it should be <<<dim3(units, splits), 32>>> (the warp path at line 195 does this
   correctly). The TC path is compile-only, so it was never exercised and the CPU tests could not catch it; the
   on-card TC parity will expose it. gl0-3b's prefill TC launches are correct (<<<dim3(units, chunk), 32>>>).
2. gl0-3a's INT4/INT8 quantise scale floor (1.6219910336711967e-07, 2.72x Meta's spec 2^-24 —
   glm_kv_fmt.hpp:64,105; glimmer_attn.hpp:97, flagged coder-fixable in gl0-3a's review) is inherited by prefill,
   which reads the K/V decode writes with the same quantise — so prefill==decode parity holds either way; it is a
   spec deviation, not an internal inconsistency.