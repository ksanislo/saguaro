# REVIEW-RESULT-bs1p1-q5_0-offset

MERGE-WITH-NITS

Reviewed `git diff 0c4602e872a2b4e86fc0faba7f5ae5af103576f6..HEAD` (commits 0780f3a57 + 57ea63d1f, 5 files:
NOTICE.md, engines/qfn/CMakeLists.txt, engines/qfn/src/kernels/cuda/iq_kernels.cu,
engines/qfn/src/kernels/native_expert_parity.cpp, REPORT-bs1p1-q5_0-offset.md) against PLAN-bs1p1-q5_0-offset.md
and REPORT-bs1p1-q5_0-offset.md. Read-only review; the only file written is this one (plus scratch/ logs). No GPU
was touched: the plan's one named test is a GPU test and is listed for the manager at the bottom.

## Findings

### Blockers

None. The port is correct, faithful to basalt f8cefca6, and the new test really exercises the change (details
under "Verified" below).

### Nits (non-blocking)

1. NOTICE.md:17-18 - attribution says "Copyright (c) 2026 Jesus Gulfo"; basalt's LICENSE (scratch/basalt, MIT) says
   "Jesús Gulfo" (accent). Everything else in the paragraph checks out (MIT, repo URL, commit f8cefca6 exists in
   the clone with that title). Worth a one-character fix if NOTICE.md is touched again; not worth a commit of its
   own.
2. REPORT-bs1p1-q5_0-offset.md:60-61 - "All 59 strata_kernels CUDA objects compiled": scratch/build.log has 56 CUDA
   objects under CMakeFiles/strata_kernels.dir and 59 CUDA objects in total across all targets (3 more in
   strata_core/strata_engine). The substance holds - iq_kernels.cu.o is among them ([138/142]), the link completed
   ([142/142]), and zero warnings came from either changed file (native_expert_parity.cpp: none; iq_kernels.cu's
   are #128-D/#20199-D at :3812-:5584, outside the diff's :461-:494; the #177-D ones are s2_gemv_quads.cu,
   gdn.cu, shared_expert.cu).
3. native_expert_parity.cpp:613-686 - the new check_q5_0_offset does not check CUDA API results (cudaMalloc /
   cudaMemcpy / the launch); a failure would surface as a garbage-output threshold failure rather than a clear
   error. This is the house style of the file (check_q5_1_min at :564-577 does the same), so it is consistent,
   not a regression.

### Observations (verified, no action owed)

- The change is unconditional: there is no runtime off-switch, and SAGUARO_OLD_IQ_MMVQ cannot restore the old Q5_0
  numerics because kSplit<6> is false, so launch_mmvq (iq_kernels.cu:3617) always takes mmvq_kernel for TY=6 and
  the dot itself was edited in place (no old/new pair). That matches the plan, which gates shipping on the
  manager's KL run rather than on a flag.
- Everything outside the Q5_0 expert dot is byte-identical: the diff touches only vec_dot_q5_0_q8_1 and its
  comment, the new --q5_0-offset test mode (reachable only via the new flag / new ctest name), the ctest
  registration, and NOTICE.md. serve/qfn_engine.py and engines/qfn/serve/server.py have empty diffs, so the
  generated file is untouched and nothing is owed to tools/saguaro/extract_qfn_engine.py.
- The dense small_q8_dot (native_mmvq.cu:731-754) keeps the old ds.y form deliberately. Faithful to basalt: their
  f8cefca6 changed one file (iq_kernels.cu only), and their native_mmvq.cu still carries `8 * ds.y` at that
  commit. The plan scopes the port to expert dots. Consequence worth remembering (the report's open question 3):
  Q5_0 on the native path - e.g. shared-expert gate/up via shared_expert.cu:242-244 -> native_mmvq:3319 case 6 ->
  small_mmvq<Q50Block, 4> (:2953) - keeps the old offset, so a fleet model whose Q5_0 lives only there would not
  see the improvement.
- tq_pascal_bench's old-vs-new bitwise check (tq_pascal_bench.cpp:95-107) is unaffected: it runs only types
  144/145/146 (:289), not Q5_0.
- No locks, atomics or shared state are involved; the kernel change is pure per-thread arithmetic. The test is
  single-threaded, stdout is unbuffered (native_expert_parity.cpp:894) and both new printfs are line-terminated,
  so no interleaving concern.
- No secrets and no absolute paths in any changed code; the only external path in the diff is inside the REPORT
  text, describing a file that was (correctly) not read.
- Commit hygiene: both commits are authored by the worktree owner with no Co-Authored-By / Claude-Session /
  Assisted-by lines; the required basalt attribution is in the 0780f3a57 body and in NOTICE.md, as the plan's
  header line demands.

## Verified (with file:line)

- Kernel math (iq_kernels.cu:467-494): the new return d5 * d8 * (sumi - 16 * sumu) equals the exact
  dequantized-weight x quantized-activation dot, sum over the block of (code - 16) * d5 * d8 * qs. The vi0/vi1
  unpacking (unchanged, :476-487) pairs weights 4m..4m+3 with activations 4m..4m+3 (u0) and 16+4m..16+4m+3 with
  u1, matching the pinned quantizer's layout (third_party/llama.cpp/ggml/src/ggml-quants.c:187-224: qs byte j =
  weights j / j+16 nibbles, qh bit j / j+16 = 5th bits), so every weight's -16 offset meets its own activation
  exactly once across the two calls per block (Fmt<6>: ipb = QI5_0/VDR_Q5_0 = 2, :784). sumu sums the same 32
  codes once (:488-489), the same 0x01010101 pattern Q4_1 (:531) and Q5_1 (:558) already use. Bounds: |sumi| <=
  31*127*32 = 126016, |16*sumu| <= 65024, the int32 difference <= 191040 and exact in fp32 (< 2^24) - the report's claim holds.
- The old form was llama.cpp's: third_party/llama.cpp/ggml/src/ggml-cuda/vecdotq.cuh:175-203 returns
  d5 * (sumi * ds8f.x - (16*vdr/QI5_0) * ds8f.y) with vdr = 2, QI5_0 = 4 (ggml-common.h:115-116), i.e. 8 * ds.y
  per call, 16 * ds.y per block - the pre-change iq_kernels.cu line matched it, and ds.y is fp16(d * sum(qs))
  (ggml-quants.c:333, ggml-common.h:258-270 comment "d * sum(qs[i])"), which is where the rounding the port removes
  comes from.
- Byte-identical port: the post-change function diffs clean against basalt f8cefca6's
  (scratch/basalt, `git show f8cefca6:src/kernels/cuda/iq_kernels.cu`).
- Basalt's second hunk (Split<6>) has no counterpart here: no kSplit<6>/Split<6> exists (specializations only at
  iq_kernels.cu:884-1496), so every Q5_0 expert path - mmvq_kernel's row_dot (:841) and the per-entry multi
  kernels' F::dot sites (:4392, :5197, :5215-5216, :5234, :5646-5647) - calls the single changed Fmt<6>::dot
  (:785). The test reaches it too: iq_mmvq (:5025-5037, STRATA_MMVQ_FMTS includes 6 at :817/:819) ->
  launch_mmvq<6> (:3617) -> mmvq_kernel -> row_dot -> Fmt<6>::dot.
- The new test (native_expert_parity.cpp:613-686) discriminates old from new: its float64 ref_q is the exact new
  dot (decode at :666-669 matches the quantizer layout), ref_ds subtracts 16 * sum(d5 * shift) with shift the
  stored-sum gap (:653-658), and the crafted blocks put a same-sign +0.25 gap in every block (:627-634), so the
  per-block offsets add. Bars: e_q < 1e-5 (kernel vs double reference), e_s > 10 * e_q (old form far away),
  shift_max > 0 (gap present). A revert to the ds.y form would put the GPU output on ref_ds and fail e_q. The
  Q81/Q50 structs (:625-626, :648-649) match ggml's block_q8_1/block_q5_0 layouts
  (third_party/ggml/ggml-common.h:229-270, static_asserts 36/22 bytes). ggml-cpu indeed cannot be the reference:
  the pin maps GGML_TYPE_Q5_0's vec_dot to ggml_vec_dot_q5_0_q8_0 (third_party/llama.cpp/ggml/src/ggml-cpu/
  ggml-cpu.c:261-262), Q5_0 x Q8_0 with no activation sum - the report's rationale checks out.
- CMake (engines/qfn/CMakeLists.txt:2427-2428): inside the SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA block
  (:2403), beside native_expert_parity_q5_1_min (:2426); no TIMEOUT, matching its neighbours q5_1_min (:2426)
  and bf16_embd (:2440); no name collision with the pair loop (:2421-2425).
- sm_61/HIP neutrality: STRATA_DP4A (engines/qfn/include/strata/kernels/dp4a.hpp:27-43) is __dp4a at
  __CUDA_ARCH__ >= 610 and on HIP (undefined __CUDA_ARCH__ -> the #else), vmad fallback below; the two new
  ggml_cuda_dp4a calls (iq_kernels.cu:488-489) add no intrinsic the file does not already use.
- What I ran here (CPU-only, nice -n 19, logs in scratch/rev_*.log):
  - tools/check_hip_compat.py: rc 0 (its <string>:1 SyntaxWarning is pre-existing, rc unaffected) - as reported.
  - tools/check_pre75.py: rc 0 over 176 Pascal-tier sources - as reported.
  - scratch/sim_q5_0.py (the report's numpy model of the test's math, read first and judged faithful: it
    reproduces the kernel's byte chain, per-lane fp32 sums and shfl_xor butterfly, the pinned quantizer, the
    crafted blocks and the float64 reference): seeds 6-10 all ok - e_q 4.1e-8..6.7e-8 (bar 1e-5), e_s
    0.059..0.088 (> 10 * e_q), shift_max ~0.25 - matching the report's numbers.
  - ninja -C scratch/build-q5_0-offset -n native_expert_parity: "no work to do" - the built binary is current
    with the committed sources, and its strings carry --q5_0-offset and both printf lines. CMakeCache confirms
    -DCMAKE_CUDA_ARCHITECTURES=75, SAGUARO_ENABLE_CUDA=ON, SAGUARO_BUILD_TESTS=ON, SAGUARO_ISA_FLOOR=avx.
  - scratch/build.log: [142/142] link of native_expert_parity; zero warnings from native_expert_parity.cpp;
    iq_kernels.cu warnings only at :3812-:5584 (diff touches :461-:494).
  The plan's named test itself (native_expert_parity --q5_0-offset) is a GPU test and was NOT run - no GPU here.

## GPU tests left to the manager

- ctest -R native_expert_parity_q5_0_offset - the new test; expect "ok" with e_q ~1e-7 and e_s ~0.06-0.09.
- ctest -R "native_expert_parity_(q4_K_q5_0|q5_0_q8_0)" - the existing Q5_0 synthetic pairs whose 3e-2 bars now
  sit on the new offset (the change can only lower their GPU error).
- The sm_61 compile on CUDA 12.x (CUDA 13.1 refuses Pascal; the change adds no new intrinsic, so the risk is the
  toolchain's, not the code's).
- The HIP build (no ROCm on this box; arch-neutral by construction).
- The plan's shipping gate: the KL of the new kernel against the old one on a Q5_0-down model - the error must
  drop ~2x for Q5_0 downs, and it ships only after that KL. Arms: this branch (new) vs 0c4602e87 (old);
  scratch/build-q5_0-offset carries the new one.