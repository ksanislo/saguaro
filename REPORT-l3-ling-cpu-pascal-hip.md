# L3 - Ling-3.2-air: AVX1 CPU rows, Pascal (sm_61), and a HIP path for its tensor-core MLA kernel

Branch `saguaro/q1-l3-ling-cpu-pascal-hip`, cut from the L0 round-2 HEAD (`79c236a23`, REVIEW-RESULT
MERGE). The audit it answers: `ref/REPORT-a1-engine-parity.md` (the Ling rows: CPU AVX1, the sm_61
column, the CUDA-only wmma kernel). Plan: `PLAN-l3-ling-cpu-pascal-hip.md`.

Four commits, in the order they landed: `6400cdcac` (step 1, AVX1), `9744f1253` (step 2, Pascal),
`c0f0d0860` (step 3, HIP), `1d20b8910` (step 2's log line, bytes not truncated KB). Net diff:
15 files, +455/-115. T4 (sm_75) tuning stayed the separate card task the plan says.

## Step 1 - the AVX1-only CPU (the audit's "CPU lane is AVX2-only")

The engine already ran AVX1: its CPU lane is `src/hy4/ds4/ds4_iq_cpu.cpp` (the copy CMake's
saguaro-ling line compiles), which includes `iq_avx1_kern.inc` and routes `own_rows` and the `own()`
gate through `avx1::rows` - bit-identical to ggml-cpu's dot, ggml fallback otherwise - for every
Maya-quant type (S IQ2_XXS, M IQ2_S, L IQ3_S, all in `avx1::supported`). What refused a Xeon E5 v2
was the setup: `tools/ling_fit.py`'s `unsupported()` had two AVX2 refusals (gone - the docstring
says why: the lane runs AVX1 rows, so the CPU is not asked), `saguaro.py`'s `ling_avx2_available`
(its only reader) went with it, and `check_pc`'s existing `cpu_avx1_rows` line says what such a CPU
gets. `LING.md`'s CPU row, `MODELS` and `README` say the same. Tests: `test_ling_fit`'s four no-AVX2
expectations flip to supported, `test_setup_ling` loses the Windows-only AVX2 test and its mocks.

## Step 2 - Pascal sm_61, second class

`tools/ling_fit.py:61`'s `MIN_CC` 70 to 61 and CMake's saguaro-ling arch filter (`_num LESS 70` to
`61`, CMakeLists.txt :1138) to match. The refusal for an older card now names what Pascal gets.
The per-device gates that make the audit's "FP32/DP4A fallbacks" claim true were re-checked, not
assumed: `ds4_iq.cu`'s `tc_ok()` (major >= 7, per device) puts Pascal on the wg F32 kernels and the
DP4A rows and `set_tc_kernel` traps < 700; `ling_kernels.cu` compiles its wmma bodies only under
`__CUDA_ARCH__ >= 700` and `mla_dec_wmma_tile_ok` (needs cc 7/8 opt-in sizes) returns 0 there, so
the decode falls to `glmd::mla_dec`; `glmd_batch.cu`'s `mla_prompt_wmma` refuses and the prefill
takes `mla_prompt_f32` (36,864 B of smem - fits). One kernel could not fit at all, which the audit
did not catch: `glmd::mla_dec` staged a 32-cell tile - 32 x 580 x 2 + 8 x 576 x 4 + 128 = 55,680 B -
and sm_61 caps opt-in shared memory at 49,152 B, so decode threw `mla: mla_dec refused shape`.
`mla_dec_kernel` now templates on the tile (`TILE`, default `kTile` 32): TILE 16 keeps the
lane-per-cell work for lanes 0-15 (the other lanes score -INFINITY exactly like a padding cell),
halves the staged tile to 37,056 B, and keeps the same split-K and combine (both gained a tile
argument; the combine's split count stays the split kernel's). `dev_cfg` tries hpw 2 / TILE 32,
hpw 1 / TILE 32 and hpw 1 / TILE 16 in that order and prints one line when the 16-cell form is
taken - a device that fits what it fit before behaves identically; the log reads
`glmd_dec mla_dec: device %d takes 16-cell tiles (37056 B ... past this card family's 48 KB
opt-in): the Pascal path, L3`. Docs: `LING.md`'s NVIDIA row says Pascal second class with its FP32 /
DP4A kernels and the portable decode attention, `MODELS`'s Ling row and its capability sentence,
`README`'s Ling cell and its Pascal line (which now names Ling beside the models that ran there),
`saguaro.py`'s five Ling wordings; `check_pc` already warns for 6.x cards as it does for the other
engines. sm_60 (P100) stays refused on purpose: DP4A is a 6.1 instruction.

## Step 3 - the CUDA-only tensor-core kernel on HIP (the audit's OQ4)

Read the upstream PRs the plan names, and landed both. `#1342` (upstream merge `d0969995a`):
`mla_dec_ok` / `mla_dec` take `any_device` (default false - CUDA and GLM-5.3 unchanged) and
`saguaro-ling` passes true at both of its `glmd::mla_dec` calls (`src/ling/ling_model.cu:2136` and
the AMD per-row window at :4121). That alone fixes the RX 7000 / 9000 failure the PR describes:
load, then stop at the first answer token with `mla: mla_dec refused shape` - AMD's only decode
attention is this kernel, and on HIP its default said gfx1151 only. `#1346` (upstream `2537610b6`):
`mla_dec_rdna_kernel`, the same split-K partials from the gfx11 wave32 WMMAs (16 heads and a split
a block, Q as FP16 in registers with the B15.1 range guard through `glmd_f16_guard.hpp`, cells 16
at a time, F32 sums and softmax), opt-in per this tree's naming: `SAGUARO_GLMD_MLA_DEC_RDNA=1`
(the upstream `MAYA_` names do not exist here), `_SPLITS` 1-64 default 64, `_MIN_TILES` 1-64
default 2, gfx1100/1101/1102/1150/1151, off by default, one log line per GPU either way. All of it
is under `MAYA_USE_HIP`; `n_splits` grew `min_tiles` next to step 2's `tile`, both defaulting to
the old shape. `docs/SETTINGS.md` has the section with upstream's measurements (Maya-L, 3x RX 7900
XTX: 16.08 to 12.88 ms a decode step, 91.5 tok/s with drafting at 32K). `ling_kernels.cu`'s two
comments (the `mma.h` include at :6 and `mla_dec_wmma_tile_ok`'s AMD branch) name the AMD kernel
instead of stopping at "CUDA only", as the plan's evidence lines asked.

## Step 4 - what was built and run here

Build (new dir as the plan says): `cmake -S . -B scratch/l3-cfg -G Ninja -DCMAKE_BUILD_TYPE=Release
-DMAYA_ENABLE_CUDA=ON -DMAYA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON
-DCMAKE_CUDA_COMPILER=<nvcc 13.1>`, then `ninja saguaro-ling` and the six ling test targets: 74 of
74, clean. The TILE 16 instantiation compiles in that build (dev_cfg instantiates it), so the new
kernel shapes are syntax- and type-checked for sm_75; the RDNA kernel's device pass cannot compile
under CUDA (it is `MAYA_USE_HIP`-gated by design) and this PC has no ROCm, so its clang pass is a
card-box item below. Ran (one at a time, CPU): `ling_unit_test` ALL PASSED, `ling_mv_heads_test`
ALL PASSED, `ling_gu_clamp_test` 480 cases / 0 differ (the lane's AVX1 rows line printed),
`ds4_iq1_rows_test` 36 / 0, `ds4_mx_rows_test` 74,392 values / 0 differ - all matching L0's
baseline numbers; `serve.test_server` 197 OK; `tools.test_ling_fit` 12, `tools.test_setup_ling` 32,
`tools.test_docs_new_engines` 7, `tools.test_hip_archs` 5, `tools.test_hip_compat` 5,
`tools.test_maya_hip` 64 OK; `check_hip_compat.py` passes with the ported kernel; py_compile clean.
`tools/hip_syntax_check.py` needs a ROCm install (`<rocm>/llvm/bin/clang++`) - this box has none,
so the HIP syntax sweep is listed below like L0's and L2's runs were. No GPU code was run and no
server was started, as the plan requires.

## What a card test must check

1. P40 (sm_61), a box with CUDA 12.x (13 dropped Pascal; this box only has 13.1, so the sm_61
   compile is unverified here): configure `-DCMAKE_CUDA_ARCHITECTURES=61`, build `saguaro-ling`,
   set the model up, answer one prompt. Expect exactly one `glmd_dec mla_dec: device 0 takes
   16-cell tiles (37056 B ... the Pascal path, L3)` line and no `refused shape` throw; answers
   sane (against the T4's WMMA path a different arithmetic is expected, not bit-equality -
   TILE 16 and TILE 32 also sum per 16 instead of 32 cells, f32 rounding apart).
2. Same P40 run, a longer greedy answer and one prefill: the prefill is `mla_prompt_f32` (it
   refused the wmma before L3 too) - it should just work; note tok/s for the deferred P40 tuning.
3. RX 7900 XTX without any env: before this round it stopped at the first answer token
   (`mla: mla_dec refused shape`) - it must now decode on the portable kernel (hpw 1, the 32-cell
   tile fits the 64 KB LDS). This is the #1342 regression test.
4. Same card with `SAGUARO_GLMD_MLA_DEC_RDNA=1`: the `mla_dec on the matrix cores (gfx1100 ...)`
   line, answers right where the portable kernel answered right, drafting acceptance, and the
   speed against it (upstream's numbers are in SETTINGS.md); on gfx1201 the
   `ignored (not gfx11)` line. A full HIP build of `saguaro-ling` on that box doubles as the
   RDNA kernel's device compile.
5. A ROCm box: `tools/hip_syntax_check.py` - at minimum `src/kernels/cuda/glmd_dec.cu` at
   `--arch gfx1100` (where `__gfx1100__` enables `GLMD_DEC_RDNA`) and at the default gfx1201.
   Note for whoever runs it: this branch's tool still lacks L2's `src/ling` flags arm (the fix is
   the sibling branch's `03bb04ada`), so the `src/ling` files may need it.
6. Optional, cheap, only meaningful on a card: a `glmd::mla_dec` TILE 32 versus TILE 16
   comparison (same inputs, both launches, report max |difference|) - nothing exercises TILE 16
   numerically until then, and `tests/ling_kernels_test.cu` covers only the wmma kernel.

## Open questions

1. P100 (sm_60): refused here because DP4A needs 6.1. The other engines accept 6.0 cards; giving
   Ling one needs an extra non-DP4A row path in the expert kernels. Manager's call.
2. The RDNA WMMA decode stays off by default exactly as upstream shipped it; making it the gfx11
   default needs the card measurements of item 4 plus a manager decision.
3. `#1342` / `#1346` landed upstream under the `MAYA_GLMD_MLA_DEC_RDNA*` names; this tree renamed
   them to `SAGUARO_*` as it did the existing `MAYA_GLMD_MLA_DEC`. A future upstream sync of
   `glmd_dec.cu` will conflict in these five strings.
4. Whether the Models page may now list Ling on AMD cards (#1342's fix is exactly what makes RX
   7000 decode) - L0's OQ2 stays the manager's, unchanged by this round; the docs still say the
   HIP build is owed.
