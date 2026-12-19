# REPORT-nc-n0-6 - MQA-256 over the picked rows (NemoChonk N0.6)

Branch saguaro/q1-nc-n0-6, base int-p3d 16db01c3a. Four commits: the N0.5 dependency merge 7285440db
(saguaro/q1-nc-n0-5's reviewed tip fc02c4ed8, the nc-n0-4-merges-N0.3 pattern - the indexer picks, the int8 K/V
store arithmetic and the tiny fixtures/ref seat the MQA kernel reads), the library 92c3f785f (9 files +1071/-4
against the merge: kernels/mqa.hpp, mqa.cpp, mqa.cu, mqa_launch.cu, mqa_device.hpp, the two test files, the two
CMakeLists), the test fix df2cc1546 (the split-tile contract check passed split_range a null hi; it writes both
ends - test only) and the trailing-newline fold ad38790e1 (the seven new files each lost their last byte; the
same nit N0.4's review raised, 9db9e3c9b's shape). No push.

## What was built

**The dependency merge.** N0.6 depends on N0.5 (the picks), so the branch merges saguaro/q1-nc-n0-5 at its
reviewed MERGE-WITH-NITS tip, exactly as nc-n0-4 merged the reviewed N0.3 tip. The merge brought the family seat
(models/nemochonk/CMakeLists.txt, kernels/dsa.{hpp,cpp,cu}, the fixtures, tools/nemochonk) in whole; nothing in
it was re-litigated.

**The library** (PLAN-nemochonk section 7 row N0.6: "MQA-256 over picked rows (new kernel): decode split-K +
merge, prefill tiles; from VRAM or a host-tier gather; ubatch > 64 cases in the parity set (#35129)"; section 4's
row: gather-by-index from int8 K/V, one K/V head = a 16-row Q tile per K row, prefill tiles; built from
llama.cpp's sparse-attention math and Basalt's batched shape, both reached through the family's own ref.py and
N0.5's store - no new outside code):

- `models/nemochonk/kernels/mqa.hpp` - the portable core, NEMOCHONK_HD like dsa.hpp's: `Config` / `kMqaNano`
  (16 query heads x 256 over 1 K/V head, scale 1/16, top-2048); `quant_kv_token` / `dequant_kv_token` (the
  int8 K/V token row - K's dim codes, V's, then the two scale runs - dsa.hpp's quant_kv per vector, kv_bytes'
  528 B at dim 256, section 3's arithmetic); `head_partial` (one head's scores, max, exps, sum l and the
  unnormalised weighted V sum over a row range, every step f64 in ref.py's dsa() order); `head_merge` (the
  log-sum-exp combine in split order); `split_range` (the contiguous split formula, shared with the device);
  `ws_layout` (the device entries' workspace: gathered rows, partials, score scratch).
- `models/nemochonk/kernels/mqa.cpp` - the host entries: `mqa_decode` (gather each row's picked store rows by
  index, then the (head, split) partials and the merge - the split-K + merge decode) and `mqa_prefill` (the same
  core over row tiles, the workspace-bound shape a long prefill walks). Both carry the rows dimension (SCHED-1's
  shared step: any number of conversations, per-row picks); a row's arithmetic reads nothing but its own inputs;
  np <= 0 writes the row zero. Host code: it allocates its scratch, never compiled for the device.
- `models/nemochonk/kernels/mqa.cu` + `mqa_launch.cu` + `mqa_device.hpp` - the device half, CUDA and HIP from one
  source (ARCH 0): `mqa_gather_kernel` (block a row, its threads over the picks - the one place the store is
  read, so a VRAM window and the host tier's mapped pointer (N1.4) arrive as the same pointer),
  `mqa_attn_kernel` (block a (row, head, split): head_partial's phases over the block's threads, the two block
  sums reduced through one shared array in a fixed thread order, so a launch configuration is deterministic run
  after run), `mqa_merge_kernel` (block a (row, head): head_merge's combine). With one thread a block the
  kernels are the host entries' own arithmetic in the same order - which is what tests/device pins bitwise.
  The TC/WMMA tiles ("a 16-row Q tile per K row") are N0.11's tuning step, as in N0.5's dsa.cu.
- CMake: the family's one `nemochonk_kernels` target carries mqa.cpp, and the two .cu files join it only with a
  backend on (LANGUAGE HIP wired as N0.5's were). Tests in ctest under the nemochonk label.

**The tests.**

- `models/nemochonk/tests/mqa_test.cpp` (nemochonk_mqa_test, fixtures required): the tiny fixtures' DSA blocks
  2 and 5 - the f32 core on the gathered golden rows against ref.py's kqv and llama.cpp 3ea58b12's kqv_out
  (the layout's bar), the int8 store through mqa_decode against both (the NC BAR's 1.5e-2), the splits' parity
  (1e-5), and the store plumbing's bitwise identity with the core; the synthetic half - the split ranges' tiling
  and the empty partial's contract, the workspace layout's arithmetic, the nano geometry's f64 reference over
  the f64 transcription of ref.py's attention (1e-5), the splits {2,3,5,8,17,64} against the sequential path
  (1e-6), run-twice determinism, the store's fidelity against the unquantized reference (1.5e-2), the scale and
  max-subtraction pins (a wrong reading must be visible: scale 1 moves the answer 3.35; a top score of 804
  survives the subtraction), dense-vs-sparse visibility, np = 0's zero; and the #35129 class - rows 64 / 65 /
  129 / 512 (and 65 rows at the full np = 2048, splits 8) bitwise alone and batched, and the prefill tiles
  {1, 7, 64, 65, 129, 256} over 130 rows bitwise the sequential path.
- `models/nemochonk/tests/device/mqa_device_test.cpp` (nemochonk_mqa_device_test): the kernels compiled as C++
  against tests/device/cuda_runtime.h and driven one thread at a time - the gather against the host's own
  dequant loop, and the whole decode (gather + partials + merge) against the host entries, bitwise, on the nano
  geometry (2 rows, np 37 / 2048, splits 1 / 3 / 8) and the tiny one (3 rows, np 1 / 5 / 8, splits 8 - the empty
  partials' path).

## Tests run and their results (CPU only; CUDA_VISIBLE_DEVICES= and TMPDIR=scratch; logs under scratch/)

- configure rc 0 (scratch/build: -DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF, the int-p3d flags); build of
  the five nemochonk targets rc 0, zero warnings.
- **nemochonk_mqa_test** (ctest, with its nemochonk_fixtures dependency): 2/2; the binary **905 checks, 0
  failed**. The seams: f32 core vs ref.py's kqv **0.00e+00** (bitwise past f32's rounding) on both layouts and
  both blocks; vs llama.cpp's kqv_out **2.86e-07 / 5.27e-07** (f32) and **1.14e-07 / 1.32e-07** (mx) - the
  manifest's own ref-vs-llama kqv figures to the digit; int8 store path vs both references **5.16e-03 ..
  6.31e-03** (NC BAR 1.5e-2); splits on the fixtures **0.00e+00**. Synthetic: f64 reference **0.00e+00**,
  splits **0.00e+00**, store fidelity worst **1.34e-02** (bar 1.5e-2), scale pin **3.35**, max-subtraction pin
  rel **0.00e+00** at a top score of **804**; ubatch rows 64/65/129/512 and 65x2048x8 **bitwise** alone and
  batched; prefill 6 tiles of 130 rows **bitwise** the sequential path.
- **nemochonk_mqa_device_test** (ctest): 1/1; the binary **7 checks, 0 failed** - both geometries' gather and
  decode bitwise the host entries'.
- After the newline fold ad38790e1: rebuild rc 0 zero warnings, both modules re-run one at a time - **905/0**
  and **7/0**, the figures above unchanged.
- The plan's compile rule (CUDA half): nvcc 13.1 (/usr/local/cuda-13.1/bin/nvcc, off PATH - the N0.5 review's
  finding; a compiler, not a data path) `-std=c++20 -arch=sm_75 -Xcompiler -Wall -Wextra`: mqa.cu and
  mqa_launch.cu **rc 0, zero output**; with `-Xptxas -warn-spills,-v`: mqa_attn_kernel 64 registers + 2048 B
  smem, mqa_merge_kernel 58, mqa_gather_kernel 41, **0 spills** everywhere. The real CMake CUDA build
  (scratch/build-cuda: -DMAYA_ENABLE_CUDA=ON, the nvcc above, arch 75): nemochonk_kernels + the four test
  targets **rc 0, zero warnings**, the three kernels in the archive (nm). Builds only - no card, nothing run.
- The HIP half's "where you can" clause is void on this box: hipcc / clang / clang++ all absent (command -v rc
  1), no ROCm - routed to the manager, the N0.3/N0.4/N0.5 precedent.
- Not run, and not run because the plan names neither (disclosed): nemochonk_dsa_test, nemochonk_ref_test,
  nemochonk_dsa_device_test and the full ctest - all built clean in both build dirs; the merge's own content was
  reviewed MERGE-WITH-NITS at fc02c4ed8 and not re-litigated.

## What the card checks later must prove

1. The HIP half: hipcc gfx1201 syntax check + the real HIP build of mqa.cu / mqa_launch.cu (no ROCm here).
2. Device execution past blockDim 1: the kernels' block sums reduce in a different order than the CPU core's
   (f64, ~1e-15 expected) - the per-tier parity on device memory, behind the device-memory harness first (the
   N0.3/N0.4/N0.5 sequence), with the ubatch > 64 cases (rows 65..512) and the NR4 chunk/ubatch sweep 32..4096
   in the set - #35129 is a gfx1201 ROCm hazard class and this library pins row-independence on the CPU only.
3. The real-weight NC BAR: the kqv seams against llama.cpp 3ea58b12 on the real model (the goldens live outside
   git, /opt/llm/models/NemoChonk-.../goldens/nano-b0-6-*.ncg - not readable under this run's worktree rule),
   rel <= ~1.5e-2 per seam, activations rounded the ggml-cpu SIMD way (gguf.q8_0_act: id=127/amax, ties to
   even); any pick-seam comparison uses the near-tie rule (goldens.pick_flips; unexplained flips 0), not exact
   set equality. The int8 store's worst synthetic figure (1.34e-02, at np = 1 - a concentrated row) is inside
   the bar but not by 10x; the real-weight runs say whether it holds at nano scale.
4. The host-tier gather (N1.4): the store arriving as a mapped host pointer, the gather kernel's read path over
   PCIe at the plan's 8.6 MB-a-token figure.
5. The launch configuration's occupancy and spills on the real card (the sm_75 figures above are compile-time
   ones), and the TC/WMMA tile work - N0.11's, against PolyStrata #872's rows.

## Open questions

1. head_partial accumulates in f64 (ref.py parity first); the plan's section 5 hardware table lists MQA-256 as
   FP32 on the cards. The f32 tier (or the hi/lo split gdn_chunk_sm75.cuh uses) is N0.11's call with measured
   numbers; the CPU f64 path stays the parity reference either way.
2. The gather materialises f32 K/V rows (np_max * 2 * dim floats a row - 4 MB at np = 2048, dim = 256): at real
   size the in-kernel dequant (the dot and V loops reading the int8 rows directly) is the memory-bound shape.
   N0.11 / N1.1 territory; the workspace layout already reserves the gathered section for it.
3. mqa_prefill tiles by re-entering the per-row path with splits = 1 - the workspace-bound shape is right, but
   the causal prefix sharing across a prefill's rows (the n0 cached keys) is N1.1's glue, not this library's.
4. One splits count per launch (split_max = ceil(np_max / splits)): the ragged per-row split shape Basalt's
   batched decode would want is a caller-side composition; revisit if a real shape needs it.
5. The MANAGER NOTE (MXFP4 experts + Q8_0 dense the primary real-weight path) is N/A here - N0.6 touches no
   weights; it binds N0.7 / N1.7.

## Rules checked

- D-043: built from MIT sources only - the math through the family's own ref.py / llama.cpp-seam fixtures
  (N0.1's, MIT), the store arithmetic from N0.5's dsa.hpp (ours), the design from ref/PLAN-nemochonk.md's rows;
  no Maya src/nemochonk, tests/nemochonk, tools/nemochonk or src/qwen4moe read, cloned, copied or ported (the
  forbidden paths are absent from this tree; tools/nemochonk is the repo's own, from N0.1).
- No Saguaro-made quants: the library reads the published int8 K/V store shape section 3's arithmetic defines;
  no requantizing of anything (N/A - no weights in an N0 job).
- N0: no runtime dependency (the whole delta is additive under models/nemochonk; serve/ include/ src/ engines/
  0-line diffs; serve/qfn_engine.py untouched, no generator run owed), no GPU, no card time - the nvcc and CMake
  CUDA activity is compile-only, disclosed; the CUDA/HIP sources compile (CUDA half at HEAD; HIP half routed per
  its where-you-can clause).
- One CMake target (nemochonk_kernels), tests in ctest under the nemochonk label; no SAGUARO_* env knobs (CFG-2
  grep over the new files clean); minimal comments (the family's header-comment style).
- Commit hygiene: named-path adds only (never git add -A), plain messages, no Co-Authored-By / Claude-Session /
  Assisted-by lines, no push. Worktree rule observed: every path relative (the one absolute, /usr/local/cuda-
  13.1/bin/nvcc, is the system compiler - the N0.5 review's disclosed category); scratch/ for the build dirs and
  logs; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked.

## GPU work owed to the manager (listed, none run here)

The five card-check items above (the HIP compile + build, the device execution past blockDim 1 with the ubatch
> 64 and NR4 sweep cases, the real-weight NC BAR kqv seams against the outside-git goldens, the host-tier
  gather, the occupancy / TC work with N0.11), plus the family's inherited ones from N0.5 (the DSA device
  execution past blockDim 1, the 1M-key device radix) unchanged by this job.