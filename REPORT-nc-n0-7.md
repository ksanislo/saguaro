# REPORT nc-n0-7 - NemoChonk N0.7: the MoE library (router, latent MoE, grouped experts, shared expert), N0

Commits 2e63010e2 (step 1: the CPU core + the parity test) and 4f57dad55 (step 2: the device path + the
fake-backend test), on step 0's merge ed209c7a4, base int-p3d. Sources: llama.cpp MIT as the tree carries it
(third_party/ggml's block layouts + kvalues_fp4 / iq3s_grid, 3ea58b12's conventions), our own DS4 code
(ds4_iq.cu's IQ3_S decode + sgn4, ds4_gguf.cu's MXFP4 staging patterns), tools/nemochonk/ref.py's numerics and
the committed tiny goldens. D-043: no Maya nemochonk / qwen4moe path read or copied. No GPU, no nvidia-smi,
no engine, no card time; everything run CPU-only with CUDA_VISIBLE_DEVICES=, logs under scratch/n0-7/.

## Built

One library CMake target (nemochonk_moe, STATIC) + two test executables, all under models/nemochonk:

- moe/moe_types.hpp - the POD seat shared by the CPU core, the kernels and the buffers: ggml type ids
  (F32 0, F16 1, Q8_0 8, IQ3_S 21, BF16 30, MXFP4 39), block constants (32-value: Q8_0 34 B, MXFP4 17 B;
  256-value: IQ3_S 110 B), type_supported, row_bytes, LayerParams (dim / latent / ffn / experts / top_k,
  routed_scale, renorm, clamp, eps, bias_in_score_space), Layer (per-tensor type + raw row pointers + the two
  1-D vectors), MoeResult (every seam).
- moe/moe.hpp - the header-only CPU core: the encodings (bf16 / f16 / e8m0 bit patterns, round-to-nearest-
  even), the golden's ggml-cpu q8_0_act activation quantisation (id = 127/amax, ties to even, f16 scale -
  NOT DS4's MMVQ q8_1 rounding), topk (ties to the lower index, ids ascending), route weights (f64 sum,
  2^-14 clamp, x routed_scale), rms_norm, the relu^2 tanh clamp, the IQ3_S sub-block decode (a line-for-line
  transcription of DS4's ds4_iq.cu kIQ3_S branch + sgn4's sign semantics, re-checked by hand against
  sgn4's bit-set-means-negative), and dense_mm / expert_up / expert_down / moe_forward. Numerics policy,
  documented in the header: quantised types take the exact-int path (per-32 int32 dot of codes,
  acc += dot * (act_scale * weight_scale) accumulated in f32 - bit-identical to the device path up to FMA
  contraction); F32 / F16 / BF16 take ref.py's method (activation rounding per weight type, f64 accumulate).
- moe/moe_buffers.hpp / .cpp - the Plan (every buffer's bytes for one layer at T rows) and
  alloc / upload / download over the runtime's names only: the same source compiles against the real CUDA
  runtime, the HIP shim and gpu::fake's compat shim, and is empty without a backend.
- moe/moe_gpu.cuh / .cu - one source for CUDA and HIP, no arch-gated instructions: device mirrors of the
  encodings; q8_block_d (the golden's rule, warp-shuffle amax); wdot32 (the exact-int 32-block dot);
  dense_kernel (the gate / latent / shared matmuls, epilogues none / relu^2 clamp / add); router_kernel (f64
  sigmoid, k passes of block argmax with ties to the lower index, insertion sort ascending, normalised
  weights); group_kernel (the per-expert work list); expert_kernel (one block per expert, 3 up-types x
  3 down-types, MXFP4 staged with DS4's byte-load pattern for the unaligned 17-byte blocks, IQ3_S decoded on
  the fly); acc_norm_kernel (f32 j-order accumulate then the f64 rms); moe_gpu_run orchestrates the eight
  launches - every one on the caller's stream (a first draft launched on the default stream; fixed before
  commit, caught by -Wunused-parameter) - with geometry guards (contractions % 32, IQ3_S % 256, k <= 16,
  k <= ne, F32 / BF16 experts refused: those are the CPU core's, no published file carries them).
- tests/moe_parity_test.cpp, tests/moe_fake_test.cpp - below.
- CMake: nemochonk_moe; under MAYA_ENABLE_CUDA / MAYA_ENABLE_HIP it adds moe_gpu.cu, NEMOCHONK_MOE_GPU=1
  and the tree's _maya_gpu_include_directories / _maya_gpu_runtime_target (the root's CUDA / HIP convention);
  the fake test compiles moe_buffers.cpp itself with src/gpu/fake/compat first on the include path (the ds4
  lane-test pattern) so it runs on any host. ctest: nemochonk_moe_parity_test + nemochonk_moe_fake_test,
  FIXTURES_REQUIRED nemochonk_fixtures, LABELS nemochonk.

Metadata consumed (geometry.py's gguf_metadata keys): {a}.expert_count, expert_used_count,
expert_shared_count, expert_feed_forward_length, expert_weights_scale, expert_weights_norm,
expert_gating_func (= 2), moe_latent_size, router_bias_space. The clamp scale
(squared_relu_tanh_clamp_scale = 16.0) is a params.json key, NOT a GGUF key: the caller passes it in
LayerParams.clamp (ref.py uses 16.0); the card check below verifies llama.cpp applies the same.

## Tests run, with results (CPU only, CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp)

- nemochonk_moe_parity_test: 11476 checks, 0 failed. Both layouts (tiny-f32, tiny-mx). Trunk blocks 2/3/5
  fed the golden's ref.ffn_inp-N / ref.shortcut-N; MTP block 7 rebuilt from ref.mtp.mtp_x +
  ref.mtp.mixer_out-7 (resid = x + mixer_out, then the per-row rms_norms against ffn_norm /
  ffn_pre_exp_norm). Every seam vs ref.* and llama.ffn_moe_* / llama.mtp.ffn_moe_*; picks exact vs
  ref.moe_ids_own-N and llama.ffn_moe_topk-N (the tiny model's margins are wide; the near-tie rule is for
  real weights). Encodings cross-checked against nemochonk/ref; row_bytes vs sizeof(block_*); topk ties;
  the route-weight clamp; and a synthetic F32 layer wired end to end in both bias spaces against a naive f64
  matmul (logits / latent / shared / y).
- nemochonk_moe_fake_test: 73 checks, 0 failed (gpu::fake): the plan's sizes recomputed independently from
  the layer geometry, alloc, every uploaded weight / 1-D / input buffer read back byte for byte, download
  of seeded patterns into the MoeResult seams, free. No kernel runs off card (the fake has no launcher):
  what this proves is the plan, the copies and the ownership.
- nemochonk_fixtures, nemochonk_ref_test: pass (unchanged from step 0).
- Full ctest: 110/110 (scratch/n0-7/ctest-final.log), including the 11 EXCLUDE_FROM_ALL targets (ds4_cpu_*,
  ds4_engram_reader, ds4_multi_attn_plan, ds4_prompt_mem, env_*, glm_live_pf, granule_arena,
  hipblaslt_table_list, idle_gate), built explicitly first and passing (build-excl.log) - they are not in
  the default `all` and were "Not Run" in an earlier partial pass for exactly that reason.
- nvcc 13.1.115: `nvcc -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra -I models -I third_party/ggml
  -I include -c models/nemochonk/moe/moe_gpu.cu` -> 0 warnings, 0 errors (scratch/n0-7/nvcc-sm75-w.log,
  the .o is 658 KB). Two real defects were caught by this arm and fixed before commit: row_bytes_d needed
  __host__ __device__ (constexpr host called from device), and the stream fix above.
- CPU build: 0 warnings under maya_warnings (build-s1.log, build-step2c.log).
- tools/check_env_ban.py: OK - 3116 reads, all in the allowlist; this job adds no SAGUARO_* read (CFG-2).

## HIP

Not compilable on this machine: no ROCm, no hipcc, no clang. What was done instead: (a) the source is
written HIP-clean - no arch-gated instructions, the warp sum goes through __shfl_xor_sync which
include/maya/hip_compat/intrinsics.hpp maps; (b) symbol coverage verified by grep - every cuda* runtime name
used (cudaMalloc / cudaFree / cudaMemcpyAsync / cudaStreamSynchronize / cudaGetLastError /
cudaGetErrorString, cudaMemcpyKind / HostToDevice / DeviceToHost, cudaStream_t, cudaSuccess / cudaError*)
exists in include/maya/hip_compat/cuda_runtime.h; (c) the half / bit intrinsics used (__float2half_rn,
__half2float, __ushort_as_half, __uint_as_float, __float_as_uint, __float2int_rn) are the same ones
src/hy4/ds4/ds4_iq.cu and src/mm3/* already compile under the same shim on ROCm hosts. The real
`hipcc -fsyntax-only` (gfx1201) is owed to a ROCm machine - the plan's "where you can" is not "can" here.

## IQ2_M - deferred, with the evidence

The plan (line 10) lists IQ2_M among the published GGUFs; the MANAGER NOTE (lines 19-22) does not - all
three files it names are MXFP4 experts + Q8_0 / BF16 dense. IQ2_M is unreachable from this machine anyway:

- No GGML_TYPE_IQ2_M and no iq2m grid exist anywhere in the tree: third_party/ggml/ggml-common.h's grids
  stop at iq2xxs / iq2xs / iq2s / iq3xxs / iq3s / iq4nl, and include/maya/artifact/gguf_reader.hpp's type
  list stops with them.
- DS4 supports no IQ2_M (src/ds4 carries no such type).
- Git history: bad7d784f (NOT an ancestor of HEAD - the poly9-rc lineage) vendored strata-llama, which has
  LLAMA_FTYPE_MOSTLY_IQ2_M = 29 - a llama ftype recipe, not a ggml storage type; that tree's ggml.h enum
  has no IQ2_M.
- The only trace in the tree is the comment "IQ2_M ~ 2.75 bits" at include/maya/kernels/glmd_batch.hpp:95.

The design keeps the hook open: adding IQ2_M is one grid + one decode + one case each in row_bytes / wdot32
(CPU) and row_bytes_d / wdot32 (device); type_supported refuses it today with a clear error. Owed from the
manager: the format facts - a header read of whichever published file actually carries IQ2_M (if any does),
or a pinned llama.cpp source that defines GGML_TYPE_IQ2_M.

## What the card checks later must prove

1. Real-weight parity of the CPU core (moe_forward) against the nano goldens at the NC BAR: rel <= ~1.5e-2
   per seam vs llama.cpp 3ea58b12's seams on llama's own expert / indexer picks
   (/opt/llm/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4/goldens/nano-b0-6-t{512,3072}-v2*.ncg), pick
   seams under the near-tie rule (unexplained flips 0). Primary path: the ggml-org MXFP4 + Q8_0 dense
   file; BF16 dense from unsloth UD-Q8_K_XL.
2. Device vs CPU on card: moe_gpu_run's seams == moe_forward's, bit-identical up to FMA contraction and the
   device libm's last bits (the bars absorb both) - specifically expert_kernel's exact-int dots (MXFP4 and
   Q8_0), router_kernel's picks and weights, dense_kernel's Q8_0 path (q8_block_d == the golden's
   q8_0_act), acc_norm_kernel's f32-then-f64 order.
3. The relu^2 clamp: the 16.0 scale is not a GGUF key - verify on card that llama.cpp applies the same
   clamp ref.py does and that the kernel's tanh-clamp epilogue matches it.
4. The IQ3_S expert variant: no golden exists on this machine (ref.py does not decode IQ3_S; no published
   file listed uses IQ3_S experts). The decode is DS4's card-proven code transcribed line for line (sign
   semantics re-checked against sgn4 by hand). If a community file carries IQ3_S: validate decode_row and
   expert_kernel against llama.cpp's ggml dequantisation on card.
5. HIP: `hipcc -fsyntax-only` gfx1201 on a ROCm host (the one compile arm not done here), then the same
   parity seams on gfx1201.
6. Router bias space: both published configs say router_bias_space = "score"; the CPU core handles both
   spaces (the synthetic F32 check covers both). The card should confirm the real files' space and that
   bias-in-score vs bias-in-logit moves no pick under the near-tie rule.

## Reproduce (CPU, <= 16 threads)

    cmake -S . -B scratch/build-n0-7 -G Ninja -DMAYA_BUILD_TESTS=ON
    cmake --build scratch/build-n0-7 -j 16
    CUDA_VISIBLE_DEVICES= TMPDIR=$PWD/scratch/tmp ctest --test-dir scratch/build-n0-7 -j 16   # 110/110
    /usr/local/cuda-13.1/bin/nvcc -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra \
        -I models -I third_party/ggml -I include -c models/nemochonk/moe/moe_gpu.cu -o scratch/n0-7/moe_gpu.o
    python3 tools/check_env_ban.py

Logs: scratch/n0-7/{configure*,build-*,ctest-*,nvcc-*}. The step-1 tree was separately verified in
scratch/build-n0-7-s1 (its own configure + build + the parity test at 11476/0) so the two commits stand on
their own.

## Open / follow-ups (not this job's)

- IQ2_M format facts from the manager (above).
- The community release-named GGUF header read before N0.2 relies on the orig map (N0.1's open item).
- N0.2+ consumes this library: link nemochonk_moe, #include "nemochonk/moe/moe.hpp" (CPU) or
  "nemochonk/moe/moe_buffers.hpp" + moe_gpu.cuh's moe_gpu_run (device); nemochonk_ref's API is unchanged.