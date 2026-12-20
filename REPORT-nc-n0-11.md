# REPORT-nc-n0-11 - NemoChonk (Mistral 5 Nano) job N0.11: the gfx1201 tuning pass, OFF-CARD part

Branch saguaro/q1-nc-n0-11, base nc-n0-7 (81f7ea668). Six commits: the two dependency merges the plan
orders first (saguaro/q1-nc-n0-4 at 60b930c90, saguaro/q1-nc-n0-6 at 1b3d7cbeb), then the three
per-kernel tuning steps (264d4eca8 GDP chunk, b2f2bd6db MQA-256, cec3e4aef grouped MoE) and the HIP
compile fix the first full gfx1201 sweep caught (19787e4c4). No GPU program was run; everything below
is a build, a syntax check or a CPU test.

## 1. What the job asked and what landed

PLAN-nc-n0-11.md: the gfx1201 (RDNA4, 9070 XT) HIP variants of the three kernels N0.4 / N0.6 / N0.7
built - tile shapes, wave32, LDS sizes, WMMA where the DS4 HIP path uses it - picked off-card from the
kernels' own resource counts and PolyStrata #872's published rows, as a per-kernel candidate table
(2-4 shapes each) behind one load-time choice per kernel so the card batch on mortar picks the winners
in one load; CPU parity tests keep passing; HIP -fsyntax-only for gfx1201 passes; the CUDA sm_75 build
still compiles.

Landed, per kernel - one compile-time candidate table (three shapes each) + one load-time choice
(a process-wide slot, an inline setter/getter, default 0 = the library's own launches; CFG-2: no
SAGUARO_* env knobs - the choice is a library function the card batch drives):

- **GDP chunk prefill** (`models/nemochonk/kernels/gdp_chunk.hpp` + `gdp_chunk.cu`): `GdpChunkShape`
  (scan_block, kkt_block, seg) and `kGdpChunkShapes` - the Fma tier's three launch knobs; the launches
  read the shape (the kkt block, the scan block and its grid's v cover, the segment's chunks in the
  workspace size and the loop). The tier stays the caller's parameter / `gdp_chunk_path()`'s device
  pick - on gfx1201 that is HipWmma, whose 128-thread v/32-split tile is the WMMA fragment's and keeps
  its one shape. The dispatch rules and the tile constants are untouched (the gate test's static_asserts).
- **MQA-256** (`models/nemochonk/kernels/mqa.hpp` + `mqa_device.hpp` + `mqa_launch.cu`): `MqaShape`
  (block) and `kMqaShapes` - the gather / partial / merge's block; the three launchers read it.
  `kMqaBlock` moved from mqa_device.hpp to mqa.hpp so the shared header, the launchers and the tests
  read the one definition. The kernels stride over blockDim.x and their shared reductions are sized
  kMqaBlock, so any block up to it is the same arithmetic (the device test's one-thread run is the
  limit case). The splits (decode) and the tile (prefill) stay the entries' own arguments.
- **Grouped MoE** (`models/nemochonk/moe/moe_tune.hpp` (new) + `moe_gpu.cu`): `MoeShape` (threads,
  isplit) and `kMoeShapes`. The kernels stride over blockDim.x now (dense / router / expert /
  acc_norm's loops, act_quant_d's warp stride); the launch bounds and the router's reduction arrays
  stay sized by kThreads (every table block is <= it). expert_kernel slices one expert's work list by
  gridDim.y - contiguous slices, disjoint items, disjoint slot writes; gridDim.y 1 is N0.7's
  whole-list block, bit the same. One latent defect closed on the way: the router's final warp
  reduction scanned kWarps entries whatever the block size, so a 128-thread launch would have read
  red_v[4..7] unwritten; it reads nw = blockDim.x >> 5 now (identical at 256).

The merge's CMake conflict resolution (1b3d7cbeb) unified the two `nemochonk_kernels` definitions into
one target (n0-4's gdp/gdp_chunk switch + n0-6's dsa/mqa host-always / device-when-backend-on sources,
one LANGUAGE HIP block for all six .cu files, the backend macros PUBLIC, the runtime link via
`_maya_gpu_runtime_target`); `tools/hip_syntax_check.py` keeps both arms (models/nemochonk/moe/ with
NEMOCHONK_MOE_GPU=1 as n0-7 set, the rest of models/ with n0-5's -I models plus NEMOCHONK_BACKEND_HIP=1,
the define the family's HIP build sets) and the default sweep covers src/ + models/ again. FIX-REPORT.md
and REVIEW-RESULT.md kept this branch's n0-7 copies in both merges (the incoming jobs' reports stay in
their branches' history).

The HIP sweep caught one real defect (19787e4c4): `gdp_chunk.cu`'s workspace struct named `__half` -
CUDA's - for the Sm75 tier's tile pointer and its alloc size. The HIP build had never compiled this
file (no toolkit on this box until this job; N0.5/N0.6 routed the half, N0.7 syntax-checked only
moe_gpu.cu + moe_buffers.cpp), and the HIP path - including the HipWmma tier's amdgcn WMMA builtins -
had never been through a compiler anywhere. The fix takes the file's own per-backend half split
(`gdp_half`: `__half` under CUDA, `_Float16` under HIP); the CUDA side is byte-identical in behaviour.

## 2. The candidate tables, and why each

Resource counts first - the kernels' own, from nvcc 13.1 -arch=sm_75 -Xptxas -v on the family's sources
(scratch/n0-11-ptxas/, logs alongside) and the workspace formulas; the gfx1201 VGPR counts are a
card-batch read (this box's ROCm is a syntax toolchain: -fsyntax-only emits no resource counts).

| kernel | registers (sm_75) | LDS / smem | notes |
|---|---|---|---|
| gdp cumsum | 26 | - | thread 0 serial |
| gdp kkt (Fma) | 59 | 45376 B dyn at d=128 | 48 of the block's threads stage; the rest idle until the copy-out |
| gdp fma_scan (Fma) | 168 + 704 B stack | 0 | col[128] + dlt[48] live per thread - the register-heavy one |
| gdp wmma (CUDA) | 168 + 8 B stack | 49280 B dyn | the 48 KB-default-exceeding tile (the opt-in gate reads the device's ceiling) |
| gdp HipWmma (HIP) | not emitted here | 49280 B dyn | 128 threads = 4 waves; 49280 B is 1 block per 64 KB LDS CU |
| gdp sm75 prep / scan | 64 / 255 + 208 B stack | - | CUDA-only tiers |
| mqa gather / attn / merge | 41 / 64 / 58 | attn: 2048 B static (red[256] f64) | the attn's block sums combine serially in thread 0 |
| moe dense (F32/F16/BF16/Q8_0) | 64 / 36 / 38 / 54-55 | Q8_0: in + in/32*4 | |
| moe router | 42 | 128 B static | the warp reduction arrays |
| moe group | 18 | ne*4 B dyn | one block |
| moe expert | 62-79 (Q8_0 up 62; Q2_K up 79; IQ3_S up 73; MXFP4 up 62-64; 12-44 B spills on some pairings) | 21856 B dyn at lat=768 fexp=4096 | 2 blocks per 64 KB LDS CU; one block an expert, its items in turn |
| moe acc_norm | 62 | lat*4 B dyn | |

PolyStrata #872's published rows (ref/PLAN-nemochonk.md:266, the same card as mortar): 53.5 tok/s
decode, 830 tok/s read at 116K, 2,273 experts in VRAM, never pin experts; the plan's own mortar
estimate is ~45-55 plain tok/s (§6). Those are the family's targets (NR5's gate stays G3 vs llama.cpp
at N1); the candidates below are the off-card prep for the batch that times them.

### GDP chunk prefill - `kGdpChunkShapes` (the Fma tier's knobs; HipWmma keeps its one shape)

| # | scan_block | kkt_block | seg | why |
|---|---|---|---|---|
| 0 | 64 | 128 | 32 | N0.4's launches - the default. The scan is 2 waves a block, the grid covers v=64 in one block; the kkt stages 48 of 128 threads; 32-chunk segments (the workspace: 32 * rh_total slots of 12288 B + 64 B - 9.4 MB at rows=1, h=24) |
| 1 | 32 | 128 | 32 | the narrow scan: one wave a block - wave32's native width - and the grid's v split (2) matching the WMMA tier's. The scan is the chunk-serial tail (the state carries across chunks) and at rows=1, h=24 it is 24 blocks against the card's CUs; doubling the block count fills more of them. The 168-register threads are the same per thread either way |
| 2 | 64 | 64 | 16 | the small segment: half the workspace (4.7 MB), twice the launches - the workspace-bound shape a long prefill walks; and the kkt's 64 threads idle less between the staging (48) and the copy-out |

Why not a 128-thread scan candidate: the scan kernel carries `__launch_bounds__(64)` and v=64 is the
family's - a 128-thread block would idle half its threads (j >= v returns) for no gain, and raising
the bound would re-price the 168-register allocation for nothing. The WMMA tiers keep their shape
because the 16x16x16 fragment and the v/32 split are the tile's.

### MQA-256 - `kMqaShapes` (the block; splits / tile are the entries' arguments)

| # | block | why |
|---|---|---|
| 0 | 256 | kMqaBlock - the default. 8 waves; the attn kernel's red[] combine is thread 0 over 256 doubles; the strided loops cover a split's rows (2048/splits) with 256 threads |
| 1 | 128 | 4 waves: the combine's serial tail halves (128), the per-block wave count halves - on a wave32 card the scheduler packs 4-wave blocks tighter; the strided loops take twice the iterations per thread |
| 2 | 64 | 2 waves: the combine's tail is 64; the gather's dequant loop strides 64. The extreme of the same trade - the card times where the curve turns |

The arithmetic is block-size independent by construction (the kernels stride over blockDim.x; max /
exp / sum / V columns are per element or per stride, the two block sums in f64 - mqa.hpp's comment and
the device test's one-thread pin). #35129's ubatch > 64 class is pinned on the CPU (a row's answer
depends on nothing but its own inputs); the card batch sweeps it on HIP (section 5).

### Grouped MoE - `kMoeShapes` (the block and the experts' item split)

| # | threads | isplit | why |
|---|---|---|---|
| 0 | 256 | 1 | N0.7's launches - the default. 8 waves; the expert's 21856 B tile is 2 blocks per 64 KB LDS CU; one block an expert, its items in turn |
| 1 | 128 | 1 | 4 waves a block: half the strided iterations' width, half the resident waves at the same 2 blocks per CU (LDS-bound either way) - the router's warp reduction reads 4 entries (the nw fix above); the register-heavy expert pairings (79 at Q2_K up) get more headroom per wave |
| 2 | 256 | 4 | the item split: prefill's hot experts - T*10 items over 512 experts, a hot expert holding tens - spread over 4 blocks each (contiguous slices, disjoint slot writes); the chunk-serial decode case is a no-op (cnt=1 -> three idle blocks an expert, no correctness change) |

WMMA where the DS4 HIP path uses it - the honest reading, and why no WMMA MoE candidate ships here:
DS4's HIP path uses wave32 WMMA (ds4_gguf.cu:1105-1131, BM=64 BN=64, 8 waves, F16 tiles, F32
accumulation) for its MXFP4 expert GEMM, and the family's GDP chunk already carries the same pattern
as its HipWmma tier (N0.4, this branch). For the MoE the geometry says no: DS4's kernel tiles 64
rows of one expert's token rows; NemoChonk Nano routes top-10 of 512, so an expert holds ~T/51 items
(T=512 prefill: ~10 a expert on average) - a 16-row WMMA fragment rarely fills, and the expert kernel
is GEMV-bound at decode whatever the block size. The exact-int arithmetic would allow one (E2M1x2 and
the Q8_0 / Q8_K codes are exact in f16, an 11x11-bit product is exact in f32 accumulation - a
DS4-pattern f16 WMMA expert kernel could be bit-compatible with the scalar path's block dots), so it
is recorded as a possible follow-up job if the batch shows the expert kernel prefill-bound (section 6,
Q4); shipping an unverifiable new kernel as a "tuning candidate" would burn card time on code no
off-card check can vouch for. The plan's section 5 WMMA choice for MoE prefill (iu8 / FP16 / FP8,
DS4 :1105 / :1355) stays the manager's call with those numbers in hand.

## 3. Tests run, and their results

CPU only, CUDA_VISIBLE_DEVICES= and TMPDIR=scratch/tmp on every run, one module at a time; logs under
scratch/. Fresh configure (scratch/configure-n0-11.log, 139 s) + build (scratch/build-n0-11-merge.log,
then the per-step builds, then the final full build scratch/build-final-n0-11.log: 0 warnings, 0 errors).

- **ctest -L nemochonk at the final HEAD: 14/14** (scratch/ctest-nemochonk-final.log): gdp_test,
  gdp_chunk_test 21/0 worst 9.48e-07, gdp_chunk_gate_test ok, fixtures, ref_test, gdp_fixture_test,
  gdp_chunk_fixture_test 74/0 worst 7.58e-07, dsa_test, mqa_test 913/0, moe_parity_test 11524/0,
  moe_fake_test 73/0, moe_ggml_test, dsa_device_test, mqa_device_test 7/0. The GDP / MQA / MoE figures
  are the N0.4 / N0.6 / N0.7 reports' to the digit plus this job's table pins (gate test +9 checks,
  mqa_test +8, moe_parity_test +10); the CPU core's arithmetic is untouched - the shapes are launch
  configurations, and the device test's one-thread run pins the kernels' limit case.
- **HIP -fsyntax-only gfx1201** (the manager's command, the sanctioned toolchains):
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` - first sweep 97 of 98 (the one FAIL:
  gdp_chunk.cu:1272/:1299, `__half`, section 1), after the fix **98 of 98 clean**
  (scratch/hip-syntax-n0-11.log, scratch/hip-syntax-n0-11-2.log). 93 files (the multi-variant files
  count per variant), all seven family files with their targets' defines - kernels/*.cu under
  NEMOCHONK_BACKEND_HIP=1, moe/moe_gpu.cu under NEMOCHONK_MOE_GPU=1 - the HipWmma tier's amdgcn WMMA
  builtins included (the tool passes MAYA_USE_HIP=1 MAYA_HAS_WMMA=1).
- **CUDA sm_75 build** (the manager's compiler): configure
  `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75` (scratch/configure-cuda-n0-11.log) + the fifteen nemochonk targets:
  **rc 0, 0 warnings, 0 errors** (scratch/build-cuda-n0-11.log); all seven .cu through nvcc (the log's
  "Building CUDA object" lines), the Wmma / Sm75 tiers' nvcuda::wmma code included. Build only - no
  card, no run.
- The resource counts (section 2's table): nvcc 13.1 -Xptxas -v, build only (scratch/n0-11-ptxas/).

## 4. The card-batch recipe (mortar, the manager's; ~1 h per the plan)

**Build.** The family's HIP build on mortar: MAYA_ENABLE_HIP=ON with the ROCm toolchain, the arch list
carrying gfx1201 (the repo's HIP wiring: maya_hip_runtime, SAGUARO_HIP_ARCHS / CMAKE_HIP_ARCHITECTURES
as the tree's HIP targets take it), the two library targets nemochonk_kernels + nemochonk_moe. N0 ships
no main(); the batch drives the library entries from its own timing harness.

**What to time** (the family's geometry: GDP d=128 v=64 r=3 h=24; MQA heads=16 dim=256 scale=1/16
topk=2048; MoE dim=3072 lat=768 fexp=4096 ne=512 k=10, MXFP4 up+down):

- GDP chunk: `gdp_chunk_prefill` at T in {2048, 8192, 32768}, rows in {1, 4}, tier = the device's pick
  (`gdp_chunk_path()` -> HipWmma on gfx1201) AND `GdpChunkTier::Fma` passed explicitly (the shape
  sweep lives in the Fma tier's launches). Per tier x shape: the whole prefill's wall time, and the
  three kernels' own times if the harness can split them (cumsum / kkt / scan).
- MQA: the three device entries over `ws_layout`'s workspace - decode rows in {1, 8, 64} with splits in
  {1, 2, 4, 8, 16}, prefill with tiles in {64, 256}; per shape: gather + attn + merge. The parity
  anchor: `mqa_decode` (the CPU entry) on the same inputs.
- MoE: `moe_gpu_run` over the buffer plan (`moe_plan` / `moe_buffers_alloc` / `moe_buffers_upload`) at
  T in {1, 8, 64, 512}; per shape: the whole layer, and the expert kernel's share if the harness can
  split it. The parity anchor: moe.hpp's CPU core on the same weights.

**The toggle** (one load per kernel; CFG-2 - library functions, no env knobs):
`nemochonk::kernels::gdp_chunk_set_shape(i)`, `nemochonk::mqa::mqa_set_shape(i)`,
`nemochonk::moe::moe_set_shape(i)`, i in {0, 1, 2}; walk the table in one process load, time each,
record, leave the winner selected. MQA's splits / tile are the entries' arguments - vary them beside
the shape. GDP's tier is the call's parameter. The getters (`gdp_chunk_shape()` etc.) report what a
run used, for the record.

**The bar.**
- Correctness first, per candidate: the NC BAR - rel <= ~1.5e-2 per seam against llama.cpp 3ea58b12's
  own seams on the real weights (the goldens are outside git:
  /opt/llm/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4/goldens/nano-b0-6-t{512,3072}-v2*.ncg), pick
  seams by the near-tie rule (goldens.pick_flips; unexplained flips 0). The in-library anchors: MQA
  device entries vs `mqa_decode` - the per-row work is identical, only the two block sums' order
  differs (f64) - expect rel ~ 1e-9 or better (the device test's one-thread pin is bitwise); MoE
  device vs the CPU core - "the CPU path's bits up to FMA contraction and the device tanhf / exp's
  last-bit differences" (moe_gpu.cuh's comment) - expect rel <= ~1e-5. A candidate that breaks any bar
  is out regardless of speed.
- Speed: the winner must be >= candidate 0 beyond noise on every timed shape of its kernel; decode and
  prefill timed separately (MoE candidate 2 is a decode no-op - skip it at T=1 or time it and expect
  parity with 0). The family target stays PolyStrata #872's rows on the same card (53.5 tok/s decode,
  830 tok/s read at 116K) and the plan's ~45-55 plain tok/s for mortar; NR5's gate is G3 vs llama.cpp
  at N1, not this batch.
- Record per candidate: the VGPR / LDS counts from the code object (rocm's kernel info - this box's
  ROCm is a syntax toolchain and emits none), the occupancy, the times. The sm_75 ptxas table (section
  2) is the proxy; the gfx1201 numbers are the batch's first row.

## 5. What the card checks later must prove (the GPU work owed to the manager)

1. The real HIP build links and the three kernels run on gfx1201 (this box: -fsyntax-only, no codegen,
   no run).
2. Per-candidate VGPR counts + occupancy on gfx1201 (the sm_75 table is the proxy; the HipWmma tier's
   49280 B = 1 block per 64 KB LDS CU and the expert's 21856 B = 2 are the LDS-side predictions to
   confirm).
3. The candidate timing sweep (section 4), winners picked in one load per kernel.
4. The NC BAR's real-weight seams for the three kernels (goldens outside git).
5. #35129's ubatch > 64 sweep on HIP for the MQA kernels (NR4's hazard class - the row-independence
   the CPU test pins must hold on the card too; issue #35129 is ROCm FA corrupting after ubatch 64 on
   gfx1201).
6. gdp_chunk's tail-chunk parity case (T % 16 != 0): N0.4's F1 fix is device-only shared memory,
   compile-verified here, never run anywhere.
7. The MoE device-vs-CPU bit parity on the card (the op-for-op mirror claim: FMA contraction +
   tanhf / exp last-bit deltas are the expected differences, everything else bitwise).
8. The inherited N0.5 / N0.6 / N0.7 card obligations stand (REPORT-nc-n0-5 / -6 / -7): the device
   execution past blockDim 1, the DSA real-weight BAR, the MQA real-weight kqv seams, the MoE's
   Q2_K / IQ3_S activation-rule parity from regenerated goldens.

## 6. Open questions

1. **Does HipWmma beat Fma on RDNA4 at CH=16?** The WMMA tile is 49280 B = 1 block per 64 KB LDS CU
   (4 waves resident); the Fma scan is 168 registers + 704 B of stack but zero LDS, and the kkt is
   45376 B. No off-card answer exists; the batch times tier x shape and the answer is the batch's.
2. **MoE candidate 2's break-even.** The item split pays when an expert's item count exceeds ~4; at
   top-10 of 512 that needs T ~ 200+ or a hot expert. If the batch shows decode parity and no prefill
   gain, candidate 0 stays and the split comes out of the table (it is additive - removing it touches
   moe_tune.hpp and one grid dimension).
3. **MQA's block curve.** Fewer waves vs the serial combine tail (thread 0 over blockDim doubles) vs
   CU fill - wave-count dependent on gfx1201's VGPR file; the batch times where it turns.
4. **The WMMA MoE follow-up.** If the batch shows the expert kernel prefill-bound with hot experts, a
   DS4-pattern f16 WMMA expert kernel (bit-compatible by the exact-int argument in section 2) is a new
   kernel, not a tuning candidate - a job of its own, the manager's call.
5. **The gfx1201 VGPR counts** (section 5 item 2) - everything above that depends on them is provisional
   until the batch reads them.

## 7. Process declaration

No GPU program run (no CUDA/HIP test binary, no engine, no nvidia-smi): the nvcc and ROCm-clang work
is build and -fsyntax-only, the tests CPU-only. CUDA_VISIBLE_DEVICES= and TMPDIR=scratch/tmp on every
test run; logs and builds under scratch/ only. Every path relative except the two the job brief names
for the HIP check (/data/llm/toolchains/rocm-7.1-syntax, /data/llm/toolchains/llama.cpp-3cf03257) and
the CUDA compiler (/usr/local/cuda-13.1/bin/nvcc) - the manager sanctioned both in the brief ("Never
defer it"); nothing else outside the worktree was read, listed or written. No cd, no git stash, no
pkill -f / pgrep -f; no sub-agents; no questions asked. Named-path adds only, plain messages, no
attribution trailers, no push. D-043 clean (no Project Maya path read, copied or ported; the kernels
built from are the family's own + llama.cpp's MIT tables the family already carries). CFG-2 clean (no
SAGUARO_* env knob added - the three shape choices are library functions). serve/qfn_engine.py
untouched (no generator run owed). The plan's test rule observed: the nemochonk suite (the plan's
"CPU parity tests") one label at a time, the two compile checks the plan names, nothing else.