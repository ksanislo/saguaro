# REPORT-bl24 - the prompt chunk's GEMM products on Pascal, and what each one should run

Plan: `PLAN-bl24-ik2-pascal-prompt.md` step 1. Every matrix product the prompt path runs on a Pascal card
(sm_6x, the Tesla P40 class), its shape at a 4096-token chunk, the path it takes today, and the pick among
(a) `cublasSgemm` on F32 copies/upcasts of the FP16 tiles, (b) dp4a int8 over the quant blocks, (c) keep
cuBLAS FP16 (`gemm16`, `cublasGemmEx` FP16 in, F32 sums). Model facts: Inkling-2-Mini, C=2304, H=24, KV=8,
D=128 (HD=3072, KD=1024), E=128, K=8, F=1152, 24 layers x 3 core visits = 48 expert visits, UD-Q4_K_XL
(experts of layers 0-19 NVFP4, layers 20-23 and the dense Q8_0). Prompt chunk on Pascal: 4096 (8192 where
every expert stays in VRAM; the figures below scale with it).

## The products

| product | shape at chunk 4096 | today | pick | why |
| --- | --- | --- | --- | --- |
| dense attention projections: fused `wqkvrg` (q\|k\|v\|r\|gate[\|sink]), `wqrg`, `wk_dyn`/`wv_dyn`/`wk`/`wv`, `wo`; sliced `matmul_rows` calls included | N 8576 (8600 without `g_dense_q8`) / K 2304; `wo` N 2304 / K 3072; ~26.8M params per layer, ~5.3 TFLOP per chunk | `matmul()` -> FP16 decode into `g_w16` (Q8_0) or the resident FP16 tile -> `gemm16` | **(a)** `cublasSgemm` on an F32 upcast of the tile and of X, for T >= 512 | the one product where a measured faster path exists: on the P40, cuBLAS 12.4's FP16-input kernels run 4.3-4.6 TFLOPS across T 256-8192 while `cublasSgemm` on F32 runs 8.4-9.8 TFLOPS from T >= 512 (`engines/qfn/src/prefill/gemm.cu`, P40, bitwise-identical sums at the sizes taken - `gemm_f32_parity`); the chunk's T (4096) is far past that crossover |
| MoE router | N=128 / K=2304 / T=chunk | direct `gemm16` | **(c)** keep | 1.1 % of the chunk's dense GEMM FLOPs, 0.6 MB of weights per layer; an upcast pass would cost about what the faster kernel saves |
| expert gate_up + down (48 visits x 128 experts, mean 256 tokens/expert at chunk 4096) | gate_up N=2304 / K=2304, down N=2304 / K=1152 per expert; ~25 TFLOP per chunk - the largest FLOP share (~77 % of the chunk's GEMM time) | `decode_f16` per expert -> `gemm16` | **(c)** keep | at the per-expert shape (2304 x ~128-256 tokens) the measured order flips: cuBLAS 12.0's FP16 kernels run 6.3 TFLOPS against Sgemm's 3.7, and the whole-prompt A/B with the experts on Sgemm went 375 -> 294 tok/s at 8K read (bl23, `765410d14`); dp4a was tried and dropped there too - three int8 limbs, no faster - and NVFP4 (20 of 24 layers) does not fit dp4a's int8 blocks anyway; the grouped expert kernel re-reads each expert's weights once per 8-token group and only fits short prompts (T4 8K read 255 vs 706 tok/s, `d2477a697`) |
| head | N = n_rows (~201024) / K 2304, T=1 at the chunk end (per-token `mv1` when T>1) | per-token matvec, never a GEMM (N*K > `g_w16_n`) | **(c)** keep | bandwidth-bound matvec; no GEMM to move |
| looped-layer gates (`loop_gates_chunk`) | R x C products, T=chunk | already `cublasSgemm` on the F32 D/F/G tensors | - | nothing to change: no FP16 tile is involved |

Mechanism behind the crossover, for the record: at small T the product is weight-traffic-bound and FP16 moves
half the bytes of F32, so cuBLAS's FP16 kernels win; from T >= 512 (QFN's P40 measurement) the product is
compute-bound and Sgemm's kernels run ~2x the FP16-input kernels' rate, which dominates the extra 2 bytes per
weight. The dense projections at chunk 4096 sit far past the crossover; the experts sit below it at their
per-expert token counts.

## What step 3 implements (and step 2's outcome)

Step 2 as planned - "implement the picked expert path" - resolves to pick (c): the experts stay on
`decode_f16` + `gemm16`, on two independent measurements (above). There is no engine change for it; the pick
is recorded here and in a comment at the expert path. The switch the plan names, `SAGUARO_IK2_PASCAL_PROMPT`,
therefore lands with step 3's dense route in one commit: `k::pascal::prompt_on()` in `src/ik2/ik2_pascal.cu`
(default on for the Pascal arch class, `=0` back to today's cuBLAS, exactly the shape of the existing
`_PASCAL_EXPERTS`/`_PASCAL_Q8`/`_PASCAL_ATTN` switches), read where `matmul()` runs its GEMMs.

The route, in `matmul()`'s two `gemm16` call sites (both the resident-FP16-tile branch and the decode branch,
so the sliced `matmul_rows` calls are covered): upcast the weight tile (FP16 -> F32, `k::to_f32`, exact) and
X into grow-only device scratch, then `cublasSgemm` with the same OP_T/OP_N layout `gemm16` uses. The FP16
intermediate stays in the decode branch's path (Q8_0 -> FP16 -> F32), so the operands are the same values
today's cuBLAS call sees - the change is the kernel's sum order, not the inputs. Threshold T >= 512 (QFN's
measured crossover; the chunk is 4096/8192, decode's T=1 GEMV path is untouched). Scratch: the largest tile
is 19,814,400 values (8600 x 2304) -> 76 MiB F32; X at chunk 8192 is 8192 x 3072 = 25.2M values -> 96 MiB;
grow-only, ~172 MiB worst case, no persistent F32 copy of the model (the VRAM the Q8_0 dense path saves stays
saved). Expected gain: the dense share (~23 % of the chunk's GEMM time) at ~2x -> roughly +10 % on prompt
reads; the card batch measures it.

No new device kernel is involved - `k::to_f32` (`src/ik2/ik2_kernels.cu:8791`) and cuBLAS's own Sgemm - so
the sm_6x compilation question is only about the existing translation units.

## Deviations from the plan, recorded here

- **sm_61 cannot compile on this host.** Only CUDA 13.1 is installed (`/usr/local/cuda` -> V13.1.115) and it
  rejects the arch: `nvcc -arch=compute_61 -code=sm_61` -> "nvcc fatal : Value 'sm_61' is not defined for
  option 'gpu-code'". The build here is `-DCMAKE_CUDA_ARCHITECTURES=75` (the P40's own sm_61 compile is owed
  to the card batch, on a CUDA 12.x box as `docs/INKLING2-MINI.md` already says). The route adds no
  architecture-specific code, so this blocks measurement, not correctness review.
- **Step 2's deliverable is the pick, not code** (above); steps 2 and 3 land as one commit.
- The plan's "parity case" becomes two host-side additions: an exactness case for `k::to_f32` in
  `tests/ik2_kernels_test.cu` (the upcast is the route's only device code; FP16 -> F32 must be bit-exact,
  subnormals included), and the dense-shape timing + parity block in `tests/ik2_pascal_bench.cu`'s
  `BENCH_GEMM=1` section (the bench already links cuBLAS and runs both kernels' inputs).

## What the card batch must measure (the P40 box)

1. Compile for sm_61 with CUDA 12.x: `saguaro-ik2`, `ik2_kernels_test`, `ik2_pascal_bench`
   (`-DCMAKE_CUDA_ARCHITECTURES=61;75`).
2. `ik2_kernels_test` on the P40: the full suite, with the new `to_f32` exactness case.
3. `ik2_pascal_bench` with `BENCH_GEMM=1`: the dense shapes (M 8576 and 8600, K 2304; `wo` M 2304, K 3072)
   at T 512 / 2048 / 4096 / 8192 - FP16 `gemm16` vs Sgemm-on-upcast vs the swapped-input control - and the
   parity line: Sgemm-on-upcast vs `gemm16` on the same values, max relative difference and whether bitwise.
   Also the expert shapes already in the bench (M 2304, K 2304/1152, T 64-2048) to confirm pick (c) holds at
   chunk 4096's mean 256 tokens/expert on the card's cuBLAS.
4. End to end, `SAGUARO_IK2_PASCAL_PROMPT=0` vs `=1`: 8K and 32K prompt reads (tok/s), and the 512-token KL
   of the two (`tools/ik2/kl.py`) - within the floor, not bitwise, as the plan says (cuBLAS is not exact
   across kernel choices either).
5. VRAM: the route's grow-only scratch (~172 MiB worst case at chunk 8192) against the P40's 24 GB with every
   expert resident - confirm no layout regression at 30K.

## Carried into step 4 (the docs)

The "second-class" wording to replace: the load-time NOTE (`src/ik2/ik2_main.cu:10719-10723`),
`docs/INKLING2-MINI.md:136-139`, `docs/INKLING2.md:130` and the Pascal row of its kernel table (:141 - its
"Prompt attention: cuBLAS" cell becomes stale with this change), `docs/INKLING2.md:459`, the comment at
`tools/ik2_fit.py:39`, and the picker's needs text at `serve/model_pull.py:172`. The README's "Tested on"
line stays as it is (it does not claim otherwise). No `docs/SETTINGS.md` row: the existing `SAGUARO_IK2_PASCAL_*`
switches are recorded in `docs/DIVERGENCE.md:441-442` and the kernel table, not SETTINGS.md - the new switch
follows them there.