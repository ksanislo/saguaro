# Inkling 2 Mini on Apple Metal - survey and port plan (M1, target 1.2.9)

Back to the task file [../PLAN-m1-ik2-metal.md](../PLAN-m1-ik2-metal.md).  Written against `saguaro/q1-m1-ik2-metal`
(dev 5b832cbf2).  Everything below is read from this worktree: the engine (`src/ik2`), the two Mac engines
(`engines/qfn/metal`, `src/metal`), their CI (`.github/workflows/macos.yml`), and the docs
(`docs/INKLING2.md`, `docs/INKLING2-MINI.md`, `docs/METAL.md`).

## 1. What saguaro-ik2 runs on the GPU

The model (docs/INKLING2.md section 8): Inkling-2-Mini, width C 2304, 24 weight layers of which 6..17 run three
passes - 48 layer visits a token; 24 query heads on 8 K/V heads of D 128; MoE 128 experts a layer, 8 a token, expert
width F 1152; a sliding window of 1024 keys in every layer but 5, 11, 17, 23; head logits softcapped at 30.

One resident token (`fast_token_launches`, src/ik2/ik2_main.cu:5026) is this op sequence a visit, and every kernel
it calls has a declaration in src/ik2/ik2_kernels.cuh and a CUDA body in src/ik2/ik2_kernels.cu:

| # | Op | Kernel | What it is |
| --- | --- | --- | --- |
| 1 | embed + rms | `rms` | token row = `token_embd` row (Q8_0 in UD-Q4_K_XL), RMS-normed |
| 2 | loop messages (passes 2, 3 of the core) | `attn_res_jobs` + `loop_gates` | each core layer's four messages (q, k, v, MoE) are an attention residual over the pass-start bank of block states + stream (`lp_query_all`, [n_core][4][C] rows, ik2_main.cu:12380); the gate `(1 - tanh(F g)) x + tanh(G g) m`, `g = D [rms(x); rms(m)]`, rank 64 |
| 3 | attention inputs | `attn_res` / `attn_res_rms_f16` / `rms` | block of 6 layers: a learned query softmaxes over the block states and the stream (RMS-normed states, weightless); the MoE and head inputs the same |
| 4 | projections | `mv_blocks` (Q8_0) / `mv_q8p` / `mv_f16` | dense q / k / v / r / gate / o and the router, straight over the GGUF blocks; small FP16 mats (router 128x2304, sinks, dyn taps) by `mv_f16` |
| 5 | short convs | `conv4` / `conv4_res` (fused into the products as `MvConv`) | 4-tap causal conv on k, v (full layers: static + per-token dynamic taps from `shortconv_*_dyn @ x`), after attention and after the MoE; state: 3 history rows a conv a visit |
| 6 | clips + cache write | `prep_qkv_r_f16_at` (+ sink `mv_f16`) | q / r scaled-L2 clip (full layers: x tau = 1 + alpha ln max(1, (pos+1)/n_floor)), k's clip and v's RMS written to the cache as FP16 at the token's slot, the per-token sink logit `sink_w @ x` |
| 7 | attention | `attn_decode_f16_at` (scalar) / `attn_decode_mma_f16` (tensor cores) | **no RoPE**; GQA 24/8, logits `q . k / sqrt(128) + r[h] . proj[dist]` (relative bias out to the layer's extent, masked past the window), softmax **with a sink logit** whose value is 0; output times `sigmoid(gate)` |
| 8 | router | `route_token` (= `route` + `route_gather`) | `sigmoid(logit) + bias` picks (ties: lower expert), K 8 ascending, weights `sigmoid / (sum + 1e-20) x scale` (scale 8); on the same launch the K slots' expert tables |
| 9 | experts | `experts_gate_up_swiglu` + `experts_down` (scalar row dots) or `experts_gate_up_swiglu_mma` / `experts_down_mma` (NVFP4 on tensor cores) | per slot: `g = (gate . x) sg`, `u = (up . x) su`, `h = 4 tanh(g/4) sigmoid(g) 25 tanh(u/25)` (softcaps), `y = down . h`; the expert's blocks are read as the GGUF holds them |
| 10 | MoE out | `moe_combine_conv` | `out = conv(sum_k w_k y_k) + residual` |
| 11 | head | `rms` + `mv_blocks` + `softcap` + `argmax` / `cand_topk` | logits softcapped at 30, 200,058 real rows |

The prompt path (`forward()`, ik2_main.cu:~2400) does the same ops over chunks with `attn_multi` / flash variants;
the offload path (expert tier + CPU lane), the two-GPU split, KV streaming and the drafter (DSpark, `src/ik2/
ik2_draft.cu`) ride beside them.  The CPU lane (src/ik2/ik2_cpu.cpp) computes NVFP4 experts in F32 with exact value
decodes - it is the arithmetic reference the Metal port tests against, as ref/inkling2.py is for CUDA.

### The quants and their GPU formats

The engine reads GGUF blocks and Strata pack codecs directly (no repack).  `decode_value`
(src/ik2/ik2_kernels.cu:2971, host+device) is the single value decoder for the GGUF types:
NVFP4 (k40: e2m1 codes x UE4M3 sub-block scale, 64 values / 36 B), Q8_0, Q4_K, Q5_K, Q6_K, Q2_0, MXFP4, IQ3_XXS,
IQ4_XS, IQ4_NL, Q5_0.  The four files the setup offers (docs/INKLING2-MINI.md section "The files"):

| File | Experts | Dense | Notes |
| --- | --- | --- | --- |
| unsloth **UD-Q4_K_XL** (17.6 GB) | layers 0-19 NVFP4 (the original bits, per-expert scale tensor), 20-23 Q8_0 | Q8_0 | llama.cpp-master layout (`inkling2_loop`); experts 14.7 GiB, dense 1.1 GiB - resident on a 32 GB Mac |
| Strata SQ-20 (19.3 GB) | NVFP4 0-19, MXFP8 (=MXFP4-style MX8B) 20-23 as pack codecs | BF16-as-Q8F | `.strata` pack: `src/strata_fmt` codecs (kQ8F, kBF16, kMX8B, kMXFP4, kQ2_0, kSH2..5, kMIX) |
| Strata SQ-15 (14.3 GB) | NVFP4 + per-expert 3-5-bit SH codecs, some kMIX (role parts, up's MACaQ activation scales) | 8-bit (Q8F) | needs the SH/MIX decoders |
| Strata SQ-10 (10.5 GB) | 2-3-bit SH2/SH3 | 8-bit | the smallest |
| one-T4 quant (`Inkling-2-Mini-T4-NVFP4-IQ3_XXS`) | NVFP4 + IQ3_XXS gate/up on 8 layers, re-quantised 20-23 | - | not downloaded by the setup (`--model-dir` only) |

The GGUF's expert tensor in the master layout is one `blk.L.ffn_gate_up_exps.weight` [E x 2F x C] (gate's rows first)
+ `ffn_down_exps.weight` [E x C x F] with `.scale` [E] beside the NVFP4 ones (docs/INKLING2.md section 2) - i.e. a
layer's whole expert set is contiguous bytes: exactly the "one MTLBuffer + byte offsets" addressing Metal needs.

## 2. What the two Metal engines already have

**maya-metal (src/metal)** runs GLM as **ggml graphs on ggml's Metal backend** (docs/METAL.md "How it runs"): it has
no kernels of its own to reuse - every matmul is ggml's, its novelty is the expert-pool memory plan.  Its useful
contribution here is process: the synthetic-fixture parity tests (`metal_model_test` against ref/glm.py, ctest in a
Metal build) and the refusal-with-a-message for GPUs without Apple7.

**saguaro-qfn (engines/qfn/metal)** is the house pattern for an *own-kernel* engine on Metal
(engines/qfn/metal/CMakeLists.txt:1-12):

- `src/mtl_rt.{h,mm}`: a thin C++-only face over Metal (MTL compiled at runtime from MSL sources; ggml-common.h
  prepended).  Plain-C++ programs and tests against it - and it compiles its CUDA engine's *host* sources unchanged
  through `include/metal_compat/cuda_runtime.h` (the HIP-compat trick).
- `kernels/*.metal` (5992 lines): their value to ik2 is structure, not code - the MoeArgs "experts as byte offsets in
  one buffer" addressing (moe.metal:30-47), plan/gu/down/combine expert kernels, the gemv row-dot + unit-decoder
  shape (gemv.metal, quant.metal), `moe_plan`'s deterministic group-by-expert plan, and dispatch-time threadgroup
  size checks (mtl_rt.h:65-73).  Their *decoders* are Strata's codecs (s/s2/iq/Gyro), not the GGUF ones - no
  NVFP4 / Q8_0 / Q4_K decoder exists there; ik2's `decode_value` is the source of truth to port.
- `src/gguf_lite.{h,cpp}`: a minimal mmapped GGUF reader (metadata: strings + numbers only - no arrays; ik2's
  `sliding_window_pattern` is one, so ik2 needs its own small reader, not an edit of the vendored engine's).
- tests/*.cpp parity programs + `tests/arena_budget_test.cpp` as the no-GPU CI test, and the macos.yml `qfn-metal`
  job (build, link, `--help`, CPU test - no GPU relied on).

## 3. Kernel fit: reuse / adapt / new

| ik2 op | fits today | plan |
| --- | --- | --- |
| GGUF row dots (Q8_0 dense, Q4_K/Q5_K/Q6_K later) | shape (gemv.metal), not decoders | **new** MSL `mv_blocks` over a ported `decode_value` |
| NVFP4 / Q8_0 expert row dots | moe.metal structure, MoeArgs offsets | **new** bodies, same structure |
| MoE route (sigmoid + bias, top-k asc, x8) | router.metal has a top-k, different tie/scale rules | **new** `route_token` (E 128 fits one threadgroup) |
| rms / add / softcap / to_f16 / gate_mul / argmax | none exposed as MSL (they live inside QFN's fused kernels) | **new**, trivial |
| l2clip (+tau), conv4 (+res, +dyn), sink mv | none | **new** |
| attn_res / attn_res_jobs | none | **new** (n <= 12 states, C 2304: two-pass) |
| attention decode (window, rel bias, sink, no RoPE) | QSA kernels are a different attention | **new** split/combine online softmax + bias-dot |
| prep_qkv_r (cache write FP16, ring) | none | **new** |
| loop gates (rank 64) | none | **new** dots + blend |
| rope | - | **not needed** (ik2 has no RoPE) |
| GGUF read / residency / offsets | gguf_lite (no arrays), MoeArgs | **new small reader**, offsets-as-int64 tables |

## 4. First target (smallest, this milestone)

**One quant: unsloth UD-Q4_K_XL (llama.cpp-master `inkling2_loop` layout); text only; one conversation at a time;
no drafter, no lookup, no verify windows; every expert resident (unified memory: 14.7 GiB experts + 1.1 GiB dense +
FP16 K/V); scalar row-dot experts (no tensor-core mma); FP16 K/V; greedy decode + logits.**

- File: `saguaro-ik2-metal`, its own CMake project `src/ik2/metal/` (macOS-only, like engines/qfn/metal is), linking
  engines/qfn/metal's `mtl_rt` object - not a fork of QFN's shared host sources (ik2's host is its own 16k-line
  engine; porting op by op behind a named-stub face, as QFN did, would re-host all of it for no benefit at this
  step).
- CLI as maya-metal's: `--gguf F --ids 1,2,3 [--n N] [--max-context N]` and `--serve` **later** (phase-3 note:
  serve/server.py's ik2 protocol `--serve-ik2` is out of the first target's gate; the setup must therefore not
  offer Inkling-on-Mac to end users until the serve loop lands - phase 3 wires the build and config behind that).
- Prompt = the resident token path applied one token at a time (state-wise identical: conv histories, block bank,
  loop passes, rings all roll per token; the CUDA engine's short prompts use the same per-token expert reads).
  Chunked/GEMM prompt, FP8 / Q4 KV, the mma expert and attention paths, drafting and Strata packs are phase 4.
- Sampling at temperature 0 = `argmax`; the candidate top-k (`cand_topk`) for sampled requests: first target prints
  logits on request and samples on the host - documented deviation, parity is measured on greedy tokens / logits.

### Validation

1. **Here (Linux, CPU-only)**: `src/ik2/metal/ik2_metal_ref.hpp` - a plain-C++ reference of every op above, the
   CUDA kernels' arithmetic (the same functions MSL mirrors); `tests/ik2_metal_ref_test.cpp` checks it against
   `ik2::cpu::nvfp4_rows_plain` (NVFP4 row dots, exact), hand-worked small cases of every other op, and a
   hand-assembled 2-layer model forward whose seams are checked by hand-computed values.  Plus the existing
   CPU modules: `ik2_cpu_test`, `ik2_plan_test`, `ik2_tier_test`.  No GPU, no Metal touched.
2. **On a Mac (the manager)**: `src/ik2/metal/tests/*_parity.cpp` (mtl_rt programs, house style) - each kernel
   against `ik2_metal_ref.hpp` on random blocks; `ik2-metal --gguf ... --ids` greedy 64 tokens vs the CUDA engine's
   same run and vs `ik2_cpu`'s lane arithmetic; gates: KL p99 < 1e-4 vs the CPU reference is the CUDA engine's own
   bar (docs/INKLING2.md section 8 quotes F16-cache tensor-core attention at 2.2e-5); engine-vs-CUDA-quant table
   same-top-1 >= 45/47 as upstream's Mini gate.
3. **CI**: macos.yml gets an `ik2-metal` job modelled on `qfn-metal` (configure, build all, `--help`, CPU tests;
   GPU only where Apple7).

### Memory / risk notes

- Metal has no device pointers: the CUDA `blob[s]` pointer table becomes an int64 **byte-offset** table into the
  wrapped GGUF mapping (QFN's MoeArgs precedent); one dispatch's buffers: the two expert tensors' mappings + tables.
- Expert bytes must stay reachable: wrap the mmap'ed GGUF read-only (mtl_rt `wrap`); chunked wrap already handles
  buffers past maxBufferLength.  14.7 GiB + KV + dense fits an M2 Max 32 GB (~22 GB recommended working set) -
  the loader must say so clearly where it does not, and refuse (no SSD tier in the first target).
- F16 rounding must match the CUDA engine where parity demands it: the CUDA kernels round to F16 at the same seams
  (cache stores, h16); the ref mirrors `f2h` (round-nearest-even) - the CUDA `f2h` is `__float2half_rn`
  (ik2_kernels.cu:64), which C++ `std::` half-conversion must match; MSL `half` is RN by default.
- `tanhf` / `expf` at libdevice parity: ik2 already tolerates this across archs (it compares KL, not bits, against
  the CPU lane); the ref uses `std::tanh/expf`, MSL the builtins - gates are KL-based, same as upstream's.
- CUDA/HIP builds untouched: everything lands in new files + a macOS-only CMake project + CPU tests; no shared
  header changes (the `decode_value` port is a copy in the ref, kept in sync by test #1's NVFP4 check).
