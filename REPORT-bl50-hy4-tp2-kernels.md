# REPORT-bl50-hy4-tp2-kernels

bl50: upstream #1310 #1312 #1316 ported into src/hy4/hy4_kernels.cu - hc_fin and rmsnorm in two passes over more of
the GPU (HY4_HC_SPLIT / HY4_RMS_SPLIT) and attn_combine's chunk maxima and sums staged once a block. Upstream: --tp 2
decode +3-4 %, same bits (V100, Hy4-Flash Maya-S, DFly2). Three commits, one per PR, on saguaro/q1-bl50-hy4-tp2-kernels
(base 22a0c5500; the plan's dev tip 787351163 is an ancestor of it). No GPU run, no engine run, nothing outside the
worktree, no attribution lines.

## What changed

One file: **src/hy4/hy4_kernels.cu** (+208 / -8 over the three commits).

### Step 1 - 944e5379a, upstream #1310 (merge 9d00f2658 = 820a7c681 + 07bcfca48): hc_fin in two passes

- `hc_fin_a_kernel` (hy4_kernels.cu:744, after hc_fin_kernel): grid (4, T) of 4 warps (`kFinSplitW` = 4, :743), 128
  threads. Warp w of the 16 does hc_fin's warp w - its thread's values (d = 32 w + lane + 512 q), their squares summed
  in hc_fin's order and warp_sum'd; the mixes (s_mix / s_pre) made again in each block (the same products); the
  un-normed row written to cur; each warp's sum to wsum[t * 16 + w]. mix_out / post written once (blockIdx.x == 0).
- `hc_fin_b_kernel` (:802): the 16 sums warp_sum'd as block_sum's second step (lane l the l-th warp's, 0 past them),
  the row normed (r = 1/sqrt(sum/E + neps)) and int8-rounded as hc_fin's end - the same products in the same order,
  the same bits.
- `hc_wsum_buf(T)` (:873): the 16 floats a token, a buffer a device, grown as needed - the pr-take-2 (#1371,
  d3b0d484e) locking: cudaGetDevice + a mutex over a per-device map, the same shape as hc_part_buf / hc_cnt_buf
  already in the tree. `hc_reserve` makes it at the load (:3344), so a forward never grows it under the tp threads.
- `hc_pre`'s two-launch path (:3365): after hc_part_kernel, when `HY4_HC_SPLIT` is not 0 and norm_w != nullptr and
  E <= 512 * 8 and E % 32 == 0 and T <= 4096, the two passes replace hc_fin_kernel; a failed buffer falls through to
  the old launch. HY4_HC_SPLIT=0: one block a token, exactly as before.
- The one-launch form (HY4_HC_ONE) and hc_head are untouched - the split is hc_pre's (the 2*hc form); upstream's
  hc_fin_a_kernel is likewise the hc_pre-only shape.

### Step 2 - d6a1358ea, upstream #1312 (merge 10ce815e9 = 166e90045 + bc9c99740): rmsnorm in two passes

- `rms_a_kernel` (hy4_kernels.cu:529, after rms_kernel): grid (4, rows) of 2 warps, 64 threads. Warp w of the 8 does
  rms_kernel's ahead-path warp w - its threads' squares (i = 32 w + lane + 256 j, up to kRmsPer = 16 a thread) summed
  in rms_kernel's order and warp_sum'd, each warp's sum to wsum[row * 8 + w].
- `rms_b_kernel` (:546): the 8 sums warp_sum'd as block_sum's second step, then the row scaled and rounded as before,
  each element by one thread (grid (n / 256, rows): the same element a thread as rms_kernel's, so in place works).
- `rms_wsum_buf()` (:3302): 8 floats a row, up to 32 rows, a buffer a device, made once under the same per-device
  locking; a failed cudaMalloc records nullptr for that device and rms_kernel runs there (the error cleared, as
  upstream has it).
- `rmsnorm` (:3322): when `HY4_RMS_SPLIT` is not 0, the ahead path is on, rows <= 32 and 1024 <= n <= kRmsPer * 256,
  the two passes replace rms_kernel. HY4_RMS_SPLIT=0 (or HY4_RMS_AHEAD=0): one block a row, as before.

### Step 3 - bb68c5b36, upstream #1316 (merge 9585c635c = 683b8d9a1): attn_combine staging

- `attn_combine_kernel` (:1862): with up to kCombS = 128 chunks and a block of >= 128 threads (its launch is 512),
  a thread a chunk stages the chunk's maximum and sum in shared memory (s_m / s_l), M is taken over them in the same
  order, each chunk's factor expf(m - M) is made once a block (-inf chunks keep -inf, skipped as before), then the
  sums run as before, unrolled by 4. More chunks than kCombS, or a smaller block: the old loops, unchanged. No switch
  - upstream ships this one unconditional (the plan's "each split switchable" is the two splits, #1310 / #1312).

## Fidelity record

- **Byte-identity**: each commit's added and removed lines were diffed against the corresponding upstream merge's
  diff (`git diff <merge>^1 <merge>`): step 1 vs 9d00f2658 (109 lines), step 2 vs 10ce815e9 (65), step 3 vs 9585c635c
  (34 + 8) - all IDENTICAL, no rewording, no reflow. The three merges touch src/hy4/hy4_kernels.cu only.
- **Env names**: bare HY4_HC_SPLIT / HY4_RMS_SPLIT, per the plan's rule - there is no hy4_env helper in the tree
  (grep), so the surrounding style rules: the file's other kernel switches are bare HY4_ names (HY4_GEMV_OLD :419,
  HY4_RMS_AHEAD :3321 and the rest). The rename layer does not touch HY4_ internal names (rename_upstream --check
  rc 0 below). Upstream's spellings kept, so an upstream env var works as-is.
- **#1371 / pr-take-2 locking**: hc_wsum_buf and rms_wsum_buf follow the tree's existing per-device buffer pattern
  (hc_part_buf :855, hc_cnt_buf :866 - mutex over a per-device map, cudaFree under the lock). hc_reserve grew
  hc_wsum_buf so the load makes it before any tp thread can.
- **Skipped**: upstream's Intel line-move commit 5d6f1bbbb, per the plan.
- **Kept as upstream has it**: hc_fin_a_kernel's dead `__shared__ float sh[kFinSplitW][kMaxM + 1]; (void) sh;`
  (a leftover in 820a7c681, still in the merge) - kept for byte fidelity; it is the one new compiler warning below
  (nvcc #550-D), harmless (272 B of unused shared memory, no effect on the bits). One-line removal if the manager
  prefers a warning-free tree.
- Our hc_fin_kernel is templated `<bool HEAD>` (hc_head shares it); the port adds the split kernels beside it
  without touching the template - hc_head's path is byte-for-byte what it was.

## Tests run here, and their results (CPU-only, one at a time)

This host (mangonel) has nvcc 13.1 but **no ROCm / hipcc**, and Hy4 card tests on mangonel are HELD (PCIe storm
resets) - the plan's "HIP build" and the card batch are the manager's below. What ran:

- **House static gates**: `python3 tools/check_hip_compat.py` rc 0 (every CUDA name the HIP build compiles mapped,
  no void* arithmetic; its SyntaxWarning pre-exists at HEAD); `python3 tools/check_pre75.py` rc 0 (176 sources -
  saguaro-ling, which compiles hy4_kernels.cu, is in the scan set: no sm_70+ intrinsic in a line the sm_61 pass
  compiles); `python3 tools/saguaro/rename_upstream.py --check` rc 0 (2101 files read, nothing to rename; the two
  collisions MAYA_LINK_PICK / STRATA_LOGPOS and the 59 exception-list hits pre-exist).
- **CUDA sm_75 build (the plan's gate), fresh build dir, nice -n 19**:
  `cmake -B scratch/build-hy4-sm75 -S . -GNinja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` then
  `nice -n 19 ninja -C scratch/build-hy4-sm75 -j 8 maya-hy4` - **rc 0**, `saguaro-hy4` (24.8 MB) linked
  (scratch/build-hy4-sm75/saguaro-hy4). Warnings in the touched file (full log scratch/build_obj.log): the four
  pre-existing #177-D (kWR / kWDS :1326, kIxTile / kIxLD :2942 - untouched regions) plus **one new #550-D** for the
  dead `sh` array above; the build's other warnings are hy4_model.cu's, pre-existing, that file untouched.
- **hy4_kernels_test compiled** (reconfigure `-DMAYA_BUILD_TESTS=ON`, `ninja hy4_kernels_test`) - **rc 0**, the
  binary built (scratch/build-hy4-sm75/hy4_kernels_test), **not run** (GPU - the manager's). It covers hc_pre
  (test_hc, which now takes the hc_fin split by default: E = 3072, T = 3, norm_w set) and attention (through the
  staged attn_combine); it has no direct rmsnorm case (the decode runs below cover that path).
- **sm_61**: `nvcc -arch=sm_61` is **fatal on CUDA 13.1** ("Unsupported gpu architecture 'sm_61'" - CUDA 13 dropped
  the sub-sm_75 targets), so the plan's sm_61 compile is check_pre75.py's source scan above - the house substitute
  (the same limit GitHub's runners have). The new kernels carry no sm_70+ intrinsic (check_pre75 confirms).
- **HIP smoke** (the house substitute for the HIP syntax check on a ROCm-less host, per bl47):
  `nvcc -std=c++20 -arch=sm_75 -DMAYA_USE_HIP -c src/hy4/hy4_kernels.cu` at the final tree and at the base
  (22a0c5500): **the same 6 errors at both, none new** - 4x fresh_load.hpp:34 (the ROCm-clang-only float4 conversion)
  and 2x `cudaDeviceProp::gcnArchName` (hy4_kernels.cu:3581-3582 final, :3381-3382 base). The smoke pass parses
  past them, so the new kernels' HIP-side syntax is covered as far as nvcc can see it.
- **No pytest module was run**: the plan names none ("Tests: build saguaro-hy4 sm_75 + HIP syntax; port any hy4
  kernel test upstream touched (tests/hy4_*)"), and the rule is to run only the plan's named modules.
- **No hy4 kernel test was ported**: upstream's three PRs touch src/hy4/hy4_kernels.cu only (verified per merge);
  tests/hy4_* is untouched upstream, and the tree's hy4_kernels_test compiles against the port as-is (above).

Logs: scratch/gates.log (the gates), scratch/build_obj.log (the touched file's full warning set),
scratch/build_test.log (the test build), scratch/step{1,2,3}.diff + scratch/up-added.txt (the byte-identity diffs).

## The manager's card batch

Nothing here touches a GPU from this worktree. Hy4 card tests on mangonel are HELD (PCIe storm resets, memory
pcie-storm-reset) - run on **mortar 1 GPU** and on a **2-GPU host** when one is cleared. `<pack>` = the Hy4 pack
dir (its `saguaro-hy4` subdir); engine args beyond those shown are the host's usual config.

1. **The HIP build + the GPU kernel test compiling** (mortar; the setup's own recipe is saguaro.py's
   `compile_engine_hip`, listed here with MAYA_BUILD_TESTS=ON so the test target builds):
   ```
   cmake -B scratch/build-hip-hy4 -S . -GNinja -DCMAKE_BUILD_TYPE=Release \
       -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
       -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/bin/hipcc \
       -DCMAKE_PREFIX_PATH=/opt/rocm -DMAYA_GGML_DIR=<the setup's llama.cpp dir> -DMAYA_BUILD_TESTS=ON
   nice -n 19 ninja -C scratch/build-hip-hy4 -j 4 maya-hy4 hy4_kernels_test
   ```
   (arch flags adjusted to the card actually there - gfx11/gfx12 per the plan.)
2. **The real HIP syntax check** (ROCm host; this host has no ROCm):
   ```
   python3 tools/hip_syntax_check.py --rocm /opt/rocm --arch gfx1201 src/hy4/hy4_kernels.cu
   ```
3. **The GPU kernel test on the card** (either build; exits non-zero on any differing bit):
   ```
   ./scratch/build-hy4-sm75/hy4_kernels_test      # or ./scratch/build-hip-hy4/hy4_kernels_test
   ```
   (test_hc's hc_pre now runs the hc_fin split by default; the attention cases run the staged attn_combine.)
4. **Decode tok/s on vs =0 + greedy identity** (the plan's card step; the two switches' A/B - #1316 rides in both
   arms, its proof is step 5):
   ```
   python3 bench/hy4/make_prompts.py build-hy4/bench <pack>
   python3 bench/hy4/run.py split-on  --seq short:160,10k:160 --exe scratch/build-hy4-sm75/saguaro-hy4 \
       --pack <pack> --ids-dir build-hy4/bench --log /tmp/hy4-split-on.log -- <engine args; --tp 2 on the 2-GPU host>
   python3 bench/hy4/run.py split-off --seq short:160,10k:160 --exe scratch/build-hy4-sm75/saguaro-hy4 \
       --pack <pack> --ids-dir build-hy4/bench --log /tmp/hy4-split-off.log \
       --env HY4_HC_SPLIT=0 --env HY4_RMS_SPLIT=0 -- <the same engine args>
   ```
   Expect: each request's first tokens identical between the arms; the on arm +3-4 % decode on the 2-GPU host
   (upstream V100: 60.0 -> 60.6 tok/s with #1310, -> 61.1 with #1312, -> 63.0 with #1316; verify 39.5 -> 39.0 ->
   37.6 ms a round). The off arm is the pre-bl50 kernels. (run.py claims the cards in /tmp/gpu-status and locks
   clocks per its --clock; HY4_NO_CLAIM=1 where a queue holds the claim.)
5. **Logits bitwise compare** (the plan's "on 64 tokens"; the seed's window is a superset - 8 chunks of 512-token
   prompts, every row's log-probabilities saved by both arms and compared byte for byte):
   ```
   python3 bench/hy4/kld_seed.py scratch/seed.kld <pack>
   scratch/build-hy4-sm75/saguaro-hy4 --pack <pack> --kld scratch/seed.kld --kld-save scratch/on.kld
   HY4_HC_SPLIT=0 HY4_RMS_SPLIT=0 scratch/build-hy4-sm75/saguaro-hy4 --pack <pack> --kld scratch/seed.kld \
       --kld-save scratch/off.kld
   cmp scratch/on.kld scratch/off.kld && echo BITWISE-IDENTICAL
   ```
   A smaller window if wanted: `python3 bench/hy4/kld_seed.py scratch/seed64.kld <pack> 64 2` (~62 positions).
   cmp must pass - upstream says the same bits; this is the first real check in this tree.

## Open questions

1. **The bit-exactness is unverified here** - no GPU run on mangonel (Hy4 held) and no ROCm (no HIP build). The
   same-bits claims are upstream's V100 measurements; the card batch (steps 3-5) is the first compile-and-run in
   this tree, on CUDA and on HIP.
2. **The one new warning** (#550-D, hc_fin_a_kernel's dead `sh` array): kept for byte fidelity with upstream. If
   the manager prefers it gone, deleting the two lines changes nothing observable - but then step 1 is no longer
   byte-identical to 9d00f2658.
3. **sm_61 has no real compile on this toolkit** (CUDA 13.1 drops the target); check_pre75.py's scan is the
   coverage. A Pascal box with CUDA <= 12.x could do the real sm_61 build if one is wanted.
4. **The rms split rides the ahead path** (upstream's condition: `split && ahead && ...`) - with HY4_RMS_AHEAD=0
   rms_kernel's old path runs even with the split on, as upstream ships it.
5. **Bounds**: the hc split needs E <= 4096 and T <= 4096 (upstream's); prefill windows past them keep the old
   hc_fin_kernel. The rms split needs rows <= 32 and 1024 <= n <= 4096.
6. **CHANGELOG owed at merge** (house convention for upstream ports; the plan does not ask for it here).

## House notes

- REPORT-bl50-hy4-tp2-kernels.md is force-added past the shared info/exclude that names it (line 567), the house
  way for the task's report and the operator's instruction (precedent bd875b0ee, c79be165a); the PLAN file stays
  uncommitted per the plan's rule (the operator's instruction to commit the report is read as overriding the plan's
  rule for the REPORT only).
- Commits carry no attribution lines; git add named the changed file only; the build dirs, logs and diffs are under
  scratch/ (untracked).