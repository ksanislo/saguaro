# REPORT nc-n0-5 - NemoChonk N0.5 the DSA library: the indexer's scores, top-2048 to 1M, the int8 K/V + key store

Commits on saguaro/q1-nc-n0-5 off int-p3d 16db01c3a: 526864621 (step 0, the merge below), ec31c9c5e (step 1, the
library + its CPU test), 201b9fed6 (step 2, the device kernels + their CPU run), 6d8bffe60 (this report), and
f6b575cd0 (the review's F1 fix: topk_kernel's margin becomes the CPU core's (k+1)-th-largest definition - dsa.cu
+7/-6, tests/device/dsa_device_test.cpp +13/-0), and 43cc6772e (the device-compile fix below: dsa.hpp's inline
core marked NEMOCHONK_HD, the HIP CMake wiring, hip_syntax_check.py's models/ include). Math
source: tools/nemochonk/ref.py's dsa() - our transcription of llama.cpp 3ea58b12's graph - held to at every seam by
the tiny fixtures; the pick kernel's structure is DS4's topk_block (ordered keys,
four 8-bit radix passes); the activation quantization is ggml-cpu's Q8_0 (id = 127/amax, ties to even). No Project
Maya path read (src/nemochonk, tests/nemochonk and src/qwen4moe are absent from this worktree; tools/nemochonk is
this repo's own, from N0.1).
CPU only: no GPU, no engine, no nvidia-smi; the only path outside the worktree is the run brief's own venv python
(/opt/llm/saguaro/.venv/bin/python). Temp files under scratch/ only.

## Step 0, disclosed first: the branch was merged, not rebased

ref/PLAN-nemochonk.md:316 gives N0.5's "Build from" as N0.1, and N0.1's work lives on saguaro/q1-nc-n0-1, so step 0
is `git merge --no-ff saguaro/q1-nc-n0-1` (526864621, parents 16db01c3a + 02cc38626): the tiny fixtures and
llama.cpp's own indexer seams (tests/fixtures/nemochonk/tiny-{f32,mx}.llama.ncg, records llama.indexer_score-{2,5}
and llama.indexer_top_k-{2,5}), models/nemochonk/ref/fixture.hpp and tools/nemochonk/. No conflict, no edit to a
merged file, nothing of N0.1's re-done here. Sibling jobs nc-n0-2 and nc-n0-3 merged the same branch the same way.
Everything below reads those fixtures; without the merge there is no parity check to run.

## What was built

- kernels/dsa.hpp - the library, every function inline and host-and-device alike, no allocation, no env knobs:
  Config / kNano {heads 4, dim 128, topk 2048, eps 1e-6}, kAttnDimNano 256, kAttnLayersNano 9, kActBlock 32,
  kKvBlock 128; layer_norm in ggml_norm's order; the Q8_0 activation block (scale held at f16 precision, codes by
  std::nearbyint); the int8 key row (one scale a row, amax/127); the int8 K/V store in blocks of 128 with its byte
  arithmetic; score_f32 (the reference) and score_i8 (the card's arithmetic, exact int32 block sums); select_picks
  (dense at or below topk, above it the topk largest with ties by the lower index, written in position order, the
  k-th minus the (k+1)-th largest as the margin).
- kernels/dsa.cpp - the host orchestrators (index_scores_f32, index_scores_i8, index_picks) and pick_flips, which
  is goldens.py's near-tie rule: a pick that differs from llama.cpp's is explained when the score margin under it
  is inside the rule's threshold, and unexplained ones are counted.
- kernels/dsa.cu - the kernels, each calling the same inline core the CPU test checks: layer_norm_kernel (one
  thread a row), index_score_f32_kernel, index_score_i8_kernel (the row's queries quantized to Q8_0 into shared
  memory once, then __dp4a over the store's int8 rows), topk_kernel (the radix cut, then the picks placed by a
  shared scan of the counts before each thread's chunk).
- kernels/dsa_launch.cu - the one file in the family that spells <<<...>>>, so dsa.cu stays ordinary C++;
  kernels/dsa_device.hpp declares both halves, so a signature that drifts is a compile error.
- CMake: one target, nemochonk_kernels (the .cu sources join it only under MAYA_ENABLE_CUDA or MAYA_ENABLE_HIP, so
  a tree with no toolkit builds the family unchanged); ctest nemochonk_dsa_test and nemochonk_dsa_device_test.

## Results - step 1, nemochonk_dsa_test: 1289 checks, 0 failed

On the tiny fixtures (geometry ih 4, idim 32, topk 8, T 40, E 128; DSA blocks 2 and 5; both layouts), against
llama.cpp 3ea58b12's own seams:

- the indexer's inputs and scores: idx_q, idx_k, idx_w, idx_score and idx_margin all inside the layout's bar;
  score rel 0.00e+00 against ref.py's dsa() and 2.89e-07 / 3.19e-07 (f32 layout, bar 1e-5), 2.57e-07 / 8.82e-07
  (mx layout, bar 1e-2) against llama.cpp.
- the picks: equal to ref.py's element for element, and 0 unexplained flips against llama.cpp's indexer_top_k on
  both the f32 and the int8 path (the int8 path flips 2-4 picks per seam; every one is a near tie the rule
  explains).
- the int8 score path: 4.29e-03 / 3.80e-03 / 4.75e-03 / 4.25e-03 off the f32 one (bar 1.5e-2); over 64 synthetic
  rows the worst score it moves is 0.0116 of the largest score among them (bar 1.5e-2).
- top-2048 past the tiny model, at n = 2047, 2048, 2049, 4095, 4096, 4097, 65536, 262144 and 1048576: the pick
  count, the set and the ascending order all match a stable full sort.
- the stores: key row 132 B and K/V 528 B at head_dim 256; 9 layers = 4752 + 1188 B per token = 6.23 GB at
  1,048,576 tokens; the quantize/dequantize round trips inside the family's bars.

## Results - step 2, nemochonk_dsa_device_test: 31 checks, 0 failed

The kernels are compiled as C++ against tests/device/cuda_runtime.h (a stub, not an emulation) and run one thread
at a time - blockDim 1, which is exactly when a block's __shared__ array is a local one - against the same CPU
core: the norms bit-exact; both score paths bit-exact with the causal end at -inf; the pick's threshold, ascending
order, margin and dense path against select_picks at n = 2047..262144, plus the ties at the cut, an all-tied row
and a row whose ties reach past the cut ({5,5,5,3} at topk 2). Two margin defects the checks found, both fixed:
with every position tied the kernel's "largest value below the cut" had nothing to report and produced a NaN
margin where the CPU core gives 0, so it falls back to the cut itself; and when the ties at the cut reach past
the k-th position the kernel subtracted the largest value strictly below the cut, over-reporting the margin where
the CPU core's (k+1)-th-largest definition gives 0 (the review's F1) - the kernel now returns the (k+1)-th
largest: the cut itself when the ties reach past it, else the largest below it.

The LANGUAGE property that makes that one target compile dsa.cu as C++ is scoped to tests/device - checked at
configure time, CXX in that scope and NOTFOUND in the parent - so the family's GPU build still hands dsa.cu to
nvcc / hipcc.

## Tests run

cmake -B scratch/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF, then
ninja; a forced rebuild of the three nemochonk targets gave 0 warnings and 0 errors. ctest 103/103 (step 1's 102
plus nemochonk_dsa_device_test), run one module at a time with CUDA_VISIBLE_DEVICES= and TMPDIR=$PWD/scratch.
Two checks of this box's own, kept in scratch/ and not committed: hipcheck.py runs tools/check_hip_compat.py's
checks over models/nemochonk - 0 findings in 10 files; synchk/check.py strips each launch expression and hands
dsa.cu and dsa_launch.cu to g++ -fsyntax-only - rc 0 on both, so the argument lists are type-checked against the
kernel declarations. The <<<...>>> syntax itself no check here has seen.

## What the card checks later must prove

1. DONE on mangonel (2026-12-19, the plan's "CUDA/HIP sources must compile" row; no GPU program run,
   CUDA_VISIBLE_DEVICES= throughout). First run FAILED: nvcc refused dsa.cu with 6 errors (layer_norm, score_f32,
   f16_round are __host__ functions called from __global__ ones; dsa.hpp claimed host+device but marked nothing),
   ROCm's clang the same three calls. Fix 43cc6772e: NEMOCHONK_HD (__host__ __device__ under __CUDACC__ /
   __HIPCC__, empty otherwise) on every inline function of dsa.hpp except select_picks, which stays host-only
   (std::nth_element / std::sort; the device pick is topk_kernel); quant_kv / dequant_kv's std::min written out as
   the same comparison. The HIP CMake build also never marked the two .cu files LANGUAGE HIP (hip_backend.cmake's
   glob covers src/ bench/ tests/ only) nor linked the GPU runtime target - both added in models/nemochonk/
   CMakeLists.txt (not configure-tested: no full ROCm here, only the syntax toolchain).
   - nvcc: `/usr/local/cuda-13.1/bin/nvcc -std=c++17 -arch=sm_75 -Imodels -Iengines/qfn/include -c
     models/nemochonk/kernels/{dsa,dsa_launch}.cu` - rc 0 / rc 0, no output. With -Xcompiler -Wall,-Wextra
     -Xptxas -warn-spills,-v: rc 0, 0 warnings, 0 spills (topk_kernel 42 regs + 21504 B smem, i8 score 63, f32
     score 64, layer_norm 48). -Xptxas -warn-double-usage flags the f64 sums in layer_norm / score_f32 - by
     design (the CPU core's order), a speed item for N0.11, not a correctness one.
   - CMake: `cmake -S . -B scratch/build-cuda -G Ninja -DMAYA_ENABLE_CUDA=ON
     -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` then `ninja -j16
     nemochonk_kernels` - rc 0, both .cu through nvcc -std=c++20 sm_75 -O3; again with -DMAYA_BUILD_TESTS=ON
     building nemochonk_dsa_test / nemochonk_dsa_device_test / nemochonk_ref_test - rc 0, 0 warnings (built, not
     run). Only note: the tree's stamp_cc prints "no closure pass" for every nvcc .cu (nvcc rejects -E with -MMD;
     pre-existing, tree-wide).
   - HIP: `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
     /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 models/nemochonk/kernels/dsa.cu
     models/nemochonk/kernels/dsa_launch.cu` - "2 of 2 HIP compiles clean", rc 0 (the tool needed -I models for
     models/*.cu, added in 43cc6772e, and now sweeps models/ by default: full sweep 93 of 93 clean). The same
     compile with -w dropped and -Wall -Wextra: 0 warnings; with the old dsa.hpp it fails on the three calls
     above, so the check sees the bug. tools/test_hip_compat.py 10 OK, test_win_syntax_check.py 26 OK.
   - CPU, before and after (scratch/build, CPU config): ctest -L nemochonk 4/4 passed both times;
     nemochonk_dsa_test 1289 checks 0 failed, nemochonk_dsa_device_test 31 checks 0 failed, and both binaries'
     full output byte-identical before vs after (cmp).
   The launch syntax is now compiled by nvcc and ROCm's clang; it is not yet executed (item 2).
2. Real device execution. The test runs each kernel with one thread, so nothing here proves the warp-level parts:
   the radix histogram's atomicAdd across threads, the shared scan over kTopkBlock = 1024 threads, the
   __syncthreads placement, the dynamic shared-memory size index_scores_i8_device asks for, or the launch
   configurations themselves.
3. The NC BAR on real weights. The bar (rel <= ~1.5e-2 per seam against llama.cpp 3ea58b12's own expert and
   indexer picks, pick seams by goldens.pick_flips with 0 unexplained flips) is met here only on the tiny
   fixtures, whose goldens are in git. The real-weight goldens
   (nano-b0-6-t{512,3072}-v2*.ncg) sit outside the worktree and cannot be read from it, so the same check on real
   weights is the manager's.
4. top-2048 over 1,048,576 keys on the device: the CPU core does it (above), the kernel's radix is exercised here
   only to 262144.
5. The int8 tensor-core and WMMA score paths, if N0.11 wants them (below).

## Decisions, and what is open

- Pick order. The library writes the picks globally ascending by position - ref.py's order, and the order N0.6's
  gather wants. DS4's topk_block writes the above-cut run and then the ties run: the same set, a different order.
  Deliberate deviation, and the reason the device test checks is_sorted rather than DS4's layout.
- DS4's int8 TC / WMMA score paths are not in N0.5. There is no toolkit here to compile them and no card to check
  them on, and the tree's rule is that a kernel checked against another copy of itself proves nothing - the dp4a
  path is the one whose arithmetic the CPU test pins bit for bit. The tile shapes and the wave32 tuning are N0.11's;
  dsa.cu's header says so at the point of the decision.
- N0.6 (MQA-256 over the picked rows) reads topk_device's output; the margin it gets is the near-tie signal the
  NC BAR's rule is written against.
- Unchanged from N0.1 and still open there: the community release-named GGUF header has not been read, and ref.py
  decodes F32/F16/BF16/MXFP4/Q8_0 only.