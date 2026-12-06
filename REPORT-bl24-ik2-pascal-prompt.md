# REPORT-bl24-ik2-pascal-prompt - the prompt's dense GEMMs off cuBLAS FP16 on Pascal

Plan: `PLAN-bl24-ik2-pascal-prompt.md`. Branch `saguaro/q1-bl24-ik2-pascal-prompt`, three commits on `770f26a73`:
`092ed79ed` (step 1, `REPORT-bl24.md` - force-added past the ambient `REPORT-*.md` exclude), `7fb519ab4` (steps 2+3,
the code), `facc4da77` (step 4, the docs). No GPU run; no CHANGELOG (the plan does not ask).

## What changed

**The picks (step 1, `REPORT-bl24.md`).** Every prompt-chunk GEMM product on Pascal, picked per product: the dense
attention projections (fused `wqkvrg` N 8576/8600 x K 2304, `wo` N 2304 x K 3072, ~5.3 TFLOP per 4096 chunk, ~23 %
of the chunk's GEMM time) go to (a) `cublasSgemm` on F32 upcasts of the FP16 tiles - QFN's P40 measurement has
Sgemm at 8.4-9.8 TFLOPS from T 512 against cuBLAS FP16's 4.3-4.6 across T 256-8192, bitwise-identical sums at the
sizes taken. The experts (~25 TFLOP per chunk, the largest share) stay on (c) cuBLAS FP16: at their per-expert shape
(2304 x ~128-256 tokens) cuBLAS 12.0's FP16 kernels run 6.3 TFLOPS against Sgemm's 3.7, and bl23's whole-prompt A/B
with the experts on Sgemm went 375 -> 294 tok/s at 8K read (`765410d14`); dp4a was tried and dropped there (three
int8 limbs, no faster) and NVFP4 - 20 of 24 layers - does not fit dp4a's int8 blocks; the grouped expert kernel
re-reads each expert's weights once per 8-token group (T4 8K read 255 vs 706 tok/s, `d2477a697`). The router (1.1 %
of the dense FLOPs), the sink and the head (per-token matvec, never a GEMM) stay as they are. `loop_gates_chunk` was
already Sgemm on F32. Step 2 as planned ("implement the picked expert path") therefore resolves to no engine change;
the switch lands with step 3's dense route in one commit (`7fb519ab4`), the deviation recorded in `REPORT-bl24.md`.

**The route (steps 2+3).** `k::pascal::prompt_on()` (`src/ik2/ik2_pascal.cu`: `env_on("SAGUARO_IK2_PASCAL_PROMPT")
&& pascal_gpu()` - the existing switches' shape; default on for the Pascal arch class, `=0` today's cuBLAS). In
`matmul()`'s two `gemm16` call sites - the resident-FP16-tile branch and the decode branch, so the sliced
`matmul_rows` calls are covered - `pascal_route()` takes T >= 512 (`kPascalSgemmMinT`, QFN's crossover) and tiles up
to 20M values (`kPascalW32Max`, the fused 8600 x 2304 = 19,814,400) to `gemm16_f32()`: `k::to_f32` (exact) upcasts
the tile and X into grow-only `g_w32`/`g_x32` (the `g_stage` pattern; freed on device switch in `use_dev`), then
`cublasSgemm` with `gemm16`'s OP_T/OP_N layout. The decode branch keeps its FP16 intermediate (Q8_0 -> FP16 -> F32),
so the operands are the same values today's cuBLAS call sees - the difference is the kernel's sum order alone, within
the KL floor as the plan says (cuBLAS is not exact across kernel choices either). The mv1/GEMV paths, the head (N*K
over the cap), the router, the sink and the experts are untouched; a comment at `run_prefill_moe`'s gate_up records
the expert pick. The whole block is under `#ifdef SAGUARO_IK2_PASCAL` - the HIP build compiles none of it. Scratch:
~172 MiB worst case (tile 76 + X 96 at chunk 8192), grow-only, no persistent F32 copy of the model. Expected gain:
the dense share at ~2x, roughly +10 % on prompt reads - the card batch measures it.

**The docs (step 4).** The load-time NOTE is now a plain line saying what Pascal runs (FP32 kernels of their own for
a token's attention and experts, cuBLAS Sgemm over F32 upcasts for a prompt's dense projections, cuBLAS FP16 for its
experts, drafting off). `docs/INKLING2-MINI.md`'s tuning passage drops the label, describes the route and marks the
458/315 tok/s reads as predating it; `docs/INKLING2.md`'s intro, kernel-table Pascal row and setup passage follow;
`docs/DIVERGENCE.md` item 2 gains `_PASCAL_PROMPT` in the switch list and a bl24 paragraph; the CMake ik2 arch-filter
comment, `tools/ik2_fit.py`'s MIN_CC comment, the picker's needs text (`serve/model_pull.py` - the test-pinned
substrings untouched) and the picker test's P40 comment follow. `CMakeLists.txt:873`'s "second-class tier" stays: it
is saguaro-ds4's and saguaro-glm's build-tier statement, not ik2's. The README's "Tested on" line is untouched (it
claims nothing about Pascal). No `docs/SETTINGS.md` row: the existing `SAGUARO_IK2_PASCAL_*` switches are recorded in
`docs/DIVERGENCE.md` and the kernel table, not SETTINGS.md - the new switch follows them there.

## Files

`src/ik2/ik2_pascal.cuh` / `.cu` (prompt_on), `src/ik2/ik2_main.cu` (the route, the matmul hooks, the expert comment,
the NOTE), `tests/ik2_kernels_test.cu` (`test_to_f32_exact`), `tests/ik2_pascal_bench.cu` (the dense shapes + the
parity block), `CMakeLists.txt`, `docs/INKLING2-MINI.md`, `docs/INKLING2.md`, `docs/DIVERGENCE.md`,
`tools/ik2_fit.py`, `serve/model_pull.py`, `serve/test_new_engines_ui.py`, `REPORT-bl24.md`.

## Tests run, and their results

- **Build (no GPU run):** CUDA 13.1 (`/usr/local/cuda`, V13.1.115), `-DCMAKE_CUDA_ARCHITECTURES=75`,
  `-DMAYA_GGML_DIR=scratch/bl24/llamacpp` (the pinned llama.cpp commit `3cf03257`, depth-1-fetched into scratch -
  CMake's own FetchContent would full-clone it; `third_party/ggml/VERSION.txt` confirms the pin). `saguaro-ik2`,
  `ik2_kernels_test`, `ik2_pascal_bench` and the four no-GPU ctest targets all build; `saguaro-ik2` rebuilt clean
  after the step-4 NOTE change. One toolchain bug hit and worked around: nvcc 13.1's frontend **segfaults on a
  generic lambda with a defaulted parameter** (`tests/ik2_pascal_bench.cu`'s `timed`); the bench now has
  `timedN(fn, it)` + `timed(fn)`, and the workaround is commented at the site.
- **`ctest -R ik2_ -E kernels` (the plan's host command): 4/4 passed** - `ik2_tier_test`, `ik2_metal_ref_test`,
  `ik2_gguf_ik2_test`, `ik2_metal_engine_test` (all "no GPU" targets; they had to be built first - the plan's build
  line does not name them). Run at the code commit; the step-4 commit touches none of their sources.
- **`tools/check_pre75.py`: rc 0** (176 Pascal-tier sources - every sm_70+ intrinsic in a guard the sm_61 pass does
  not compile; the route adds no device code of its own).
- **`python3 -m py_compile`** on the three touched Python files: OK.
- **Not run, per the run rule:** every GPU test (below), and the modules the plan does not name.

## GPU tests left to the manager (the card batch, a P40 box)

Listed in `REPORT-bl24.md` §"What the card batch must measure"; in short:

1. **sm_61 compile** of `saguaro-ik2`, `ik2_kernels_test`, `ik2_pascal_bench` with CUDA 12.x and
   `-DCMAKE_CUDA_ARCHITECTURES=61;75` - CUDA 13.1 refuses sm_61 ("Value 'sm_61' is not defined for option
   'gpu-code'", verified here), so the builds above are sm_75 and the route's sm_61 compile is owed.
2. **`ik2_kernels_test` on the P40**: the full suite, with the new `test_to_f32_exact` (1M random finite FP16 + the
   zero/subnormal/extreme patterns, device vs `h2f_host` bitwise - the route's only device code).
3. **`ik2_pascal_bench` with `BENCH_GEMM=1`**: the dense shapes (8576 and 8600 x 2304, `wo` 2304 x 3072, T 256-8192)
   - the fp16-vs-sgemm ratio line is the number the route rests on - and the parity line (the same random FP16
   operands through `gemm16` and through upcast+Sgemm at 8576 x 2304 T 512: maxrel + bitwise count). The expert
   shapes (M 2304, K 2304/1152, T 64-2048) confirm pick (c) at the card's cuBLAS, including T 256 (a chunk 4096's
   mean tokens/expert).
4. **End to end, `SAGUARO_IK2_PASCAL_PROMPT=0` vs `=1`**: 8K and 32K prompt reads (tok/s) and the 512-token KL
   (`tools/ik2/kl.py`) - within the floor, not bitwise.
5. **VRAM**: the route's grow-only scratch (~172 MiB worst case) against the P40's 24 GB with every expert resident -
   confirm no layout regression at 30K.

## Open questions

1. **The T >= 512 threshold at ik2's shapes.** QFN's crossover (Sgemm from T 512) was measured at QFN's shapes on
   cuBLAS 12.4.5.8; bl23 ran CUDA 12.0. The bench's T=256 dense rows say whether the threshold should move on the
   card's cuBLAS.
2. **Pick (c) for the experts at 256 tokens/expert.** bl23 measured "~128"; a 4096 chunk averages 256. The bench's
   expert rows at T 256 settle it - if Sgemm ever wins there, the route's threshold machinery extends to the expert
   call sites (they bypass `matmul()` today).
3. **The upcast passes' cost end to end.** ~0.16 ms per X upcast at T=4096, ~5 per layer, plus the tiles' - the
   estimate says ~31 ms per chunk against ~550 ms saved, but the bench does not measure the upcasts; the end-to-end
   A/B is the check.
4. **`CMakeLists.txt:873`** keeps ds4/glm's "second-class tier" wording - out of bl24's scope (a separate bl for
   those engines would be the manager's call).
5. **The CHANGELOG** gets no bl24 line (the plan does not ask; a 1.3.4 changelog pass would carry it, as the u2c
   rebase report noted for its own).