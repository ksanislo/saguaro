# REPORT-bs1p1-fix

Plan: ./PLAN-bs1p1-fix.md - the Q5_0 offset port's own parity test failed on a real card (the manager's T4 run
12-08 21:09 PST, tests-on sm_75 build of int-135f, ctest -R native_expert_parity_q5_0_offset: q5_0 offset row 0
GPU 0.762306, double reference -14.6483, old kernel (ds.y offset) -12.0308; GPU vs the double reference rel
9.93e-01, vs the old offset rel 9.92e-01, largest per-block sum gap 0.252 - FAIL, while native_expert_parity_q4_K_q5_0
and _q5_0_q8_0 PASSED on the same build; the port was reverted out of 1.3.5, dc618c77c). The plan's ask: find
whether the kernel (iq_kernels.cu's vec_dot_q5_0_q8_1 activation-sum term) or the test harness (native_expert_parity.cpp's
check_q5_0_offset, how the activations/q8_1 sums are fed) is wrong, comparing line by line with basalt f8cefca6 and
with the Q5_1 min term the port says it mirrors; fix it. Base: this branch at ec20e9978 (saguaro/dev, 1.3.4 merged
back - the tree the port never landed on: the port went into int-135f and was reverted there, so this branch re-lands
it). No GPU was used and none is reachable here (no card, no nvidia-smi, and no CUDA toolkit - `which nvcc` empty,
nothing vendored in the worktree): everything below is CPU-only, at nice -n 19, with scratch/ for all temp files and
logs. The plan's "build into a NEW dir under nice -n 19" is NOT executable in this environment for want of nvcc -
disclosed under Tests; the manager's card build is the real compile gate.

## The answer: the harness, not the kernel

**The kernel's activation-sum term is correct; the test harness fed iq_mmvq 20 bytes of activation buffer where 720
are needed.** In the ported check_q5_0_offset (0780f3a57, as merged in 6dfc99500 and reverted in dc618c77c):

    std::vector<Q81> xq(nb);                                  // nb = 20 crafted 36-byte q8_1 blocks
    ...
    cudaMalloc(&dxq, xq.size());                              // size() = 20 ELEMENTS = 20 bytes, not 720
    cudaMemcpy(dxq, xq.data(), xq.size(), cudaMemcpyHostToDevice);   // 20 bytes copied
    strata::kernels::iq_mmvq(GGML_TYPE_Q5_0, dw, dxq, dy, n, rows, 1, s);

`std::vector<Q81>::size()` is the element count (20), so the test allocated and filled 20 bytes of the
`nb * sizeof(Q81)` = 720 the kernel reads: block 0 only half-present (its first 20 of 36 bytes - d, s and qs[0..15]),
blocks 1..19 entirely absent. iq_mmvq then dotted the Q5_0 weights against uninitialized device memory for 19.44 of
the 20 blocks. The float64 references, computed from the complete host-side vector, were right - so the GPU value is
uncorrelated with both of them, exactly the card's signature (rel 9.93e-01 vs the double reference AND 9.92e-01 vs
the old one - a kernel bug of the rounding-scale kind would miss one reference and land near the other; the old
kernel's own value -12.0308 sits 2.6 from the double reference by the test's own crafted gap, and the GPU's 0.762306
is neither). The small row-0 magnitude also fits: with the tail of the buffer reading as (commonly) zeros, only
block 0's first half contributes - one block's worth of a twenty-block sum.

Why everything else was consistent with the port being right:

- The two pairs that PASS on the same build size their activation buffers in explicit bytes - check_blob's
  `cudaMalloc(&dxq, (size_t) NT * H / 32 * 36)` (native_expert_parity.cpp:391) and the q5_1-min test's
  `cudaMalloc(&dxq, (size_t) n / 32 * 36)` (:566) - and both reach the very kernel the port changed: kSplit has no
  Q5_0 (6) specialization (the kSplit list at iq_kernels.cu:883-1495 has none for 6; `launch_mmvq`'s
  `if constexpr (!kSplit<TY>)` takes mmvq_kernel, and the gu/down row_dot family is bitwise the same sums - the file's
  own :866 comment), so q4_K/q5_0 and q5_0/q8_0 exercise Fmt<6>::dot = vec_dot_q5_0_q8_1 with correctly-sized buffers
  and a float64 SwiGLU reference at a 3e-2 bar. They passed on the card - the kernel's sumu term is validated on the
  hardware itself.
- The porter's numpy model (the port's verification, quoted in 0780f3a57's message) passed because it modelled the
  kernel's dp4a chain and the test's float64 reference host-side over the complete data and never modelled the copy -
  the one step between them was the bug. The review (fcbc6cbe5) checked the same things and likewise never touched the
  device transfer.
- The kernel's activation-sum term, compared line by line as the plan asks: the ported sumu lines
  (`sumu = ggml_cuda_dp4a(0x01010101, u0, sumu); sumu = ggml_cuda_dp4a(0x01010101, u1, sumu);`) mirror Q5_1's min
  term (`sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));`, iq_kernels.cu:557) - the same
  0x01010101 pattern, the same u0-then-u1 order, the same two dp4a's per VDR step, on the same u0/u1 the codes
  multiply. The math is exact: the dot is sum_i (code_i - 16) * d5 * d8 * u_i = d5 * d8 * (sumi - 16 * sumu), one
  fp32 product of an exact integer chain (|sumi| <= 31*127*16 per call, |16*sumu| <= 16*2032 - int32 and fp32 with
  room); dp4a reads SIGNED bytes on both paths (dp4a.hpp: __dp4a at __CUDA_ARCH__ >= 610, the bit-exact vmad.s8.s8
  fallback below - quoted in the file's header), which is what the Q5_1/Q4_1 min terms already rely on. The decode
  the vi0/vi1 masks implement equals the tree's own dequantize_q5_0 layout (engines/qfn/include/strata/artifact/dequant.hpp:99:
  qs[j]'s low nibble is element j, high nibble element j+16, qh's bit i is element i's fifth bit) and equals the test's
  float64 reference decode (weight i from qs[i&15]'s nibble (i>>4) plus qh's bit i, paired with activation qs[i]) -
  re-derived by hand here and re-confirmed numerically by the simulation below. Basalt f8cefca6 itself is not
  readable from this worktree (an external repo; the run brief keeps this run inside it) - the port commit's
  description and the review's byte-identity verification ("byte-identical to basalt f8cefca6's post-change
  vec_dot_q5_0_q8_1", fcbc6cbe5) stand in, and this branch's kernel file is byte-identical to the reviewed port's
  (diff empty, below).

## What changed

Three commits on saguaro/q1-bs1p1-fix (off ec20e9978), four files - the port re-landed with the harness fix:

- abefc1fb8 "bs1p1-fix step 1" - engines/qfn/src/kernels/cuda/iq_kernels.cu: vec_dot_q5_0_q8_1 (:467): the constant
  -16 per-weight offset now multiplies `sumu`, the dp4a chain's own sum of the QUANTIZED activations (two more
  0x01010101 dp4a's per VDR step, as Q5_1's min term does), not the q8_1 block's float sum (`ds.y`, which misses the
  activations' rounding); the return is `d5 * d8 * (sumi - 16 * sumu)`. Byte-identical to the reviewed port 0780f3a57
  (`git diff 0780f3a57 HEAD -- engines/qfn/src/kernels/cuda/iq_kernels.cu` is empty) - the kernel needed no change
  beyond re-landing, which is the diagnosis. One edit covers sm_75, sm_61 and HIP; the dense path's small_q8_dot
  (native_mmvq.cu) keeps the ds.y form deliberately (bit-identical to the pinned llama.cpp dot by design, not an
  expert dot); basalt's split-Q5_0 hunk has no counterpart (kSplit has no Q5_0 specialization).
- 9729929b9 "bs1p1-fix step 2" - engines/qfn/src/kernels/native_expert_parity.cpp: `check_q5_0_offset`, the
  `--q5_0-offset` mode, re-landed verbatim from the port EXCEPT the fix: `cudaMalloc(&dxq, xq.size() * sizeof(Q81))`
  and the matching `cudaMemcpy(dxq, xq.data(), xq.size() * sizeof(Q81), ...)` - 720 bytes, the way the q5_1-min test
  and check_blob always sized theirs - with an inline comment saying why (so the shape is not "simplified" back).
  Everything else in the function is the port's (diff against 0780f3a57's function: only the two size expressions and
  the comment): Q5_0 weights ggml-quantized from N(0,1) seed 6 (64 rows x 640), crafted q8_1 blocks whose stored sum
  carries a same-sign 0.25 gap over `d8 * sum(qs)` in every block (so the per-block offsets add instead of cancelling
  and the two references separate), iq_mmvq on the GPU, and a float64 reference for both the new dot (bar 1e-5) and
  the old one (the two must stay 10x apart); ggml-cpu cannot be the reference - the pin maps GGML_TYPE_Q5_0 to
  ggml_vec_dot_q5_0_q8_0 (Q5_0 x Q8_0, no activation sum). Plus the file header's usage line and main()'s
  `--q5_0-offset` dispatch and usage text, as ported.
- 9db3ce60b "bs1p1-fix step 3" - engines/qfn/CMakeLists.txt: `add_test(NAME native_expert_parity_q5_0_offset COMMAND
  native_expert_parity --q5_0-offset)` next to the q5_1_min registration (:2502-2503, the port's two lines verbatim);
  NOTICE.md: the basalt attribution paragraph (https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026
  Jesus Gulfo, commit f8cefca6) verbatim from the port, placed after the Strata paragraph - dev added the
  Qwen4-35B-A3B encoder paragraph between the two since the port's base, so it lands before that one rather than
  before "Names kept for compatibility" as in 0780f3a57; the paragraph text itself is byte-identical (diffed).

The tree's state against the port, per file: iq_kernels.cu identical (empty diff vs 0780f3a57);
native_expert_parity.cpp = the port's function + the two-line fix (the only other delta in the file is dev's own
Q6_K kq256 hunk, pre-existing on this branch); CMakeLists.txt and NOTICE.md = the port's hunks verbatim plus dev's
own changes around them.

## Tests run and results (CPU-only, nice -n 19, CUDA_VISIBLE_DEVICES empty; logs under scratch/bs1p1-fix/)

The plan names the parity test; it is a GPU test and was NOT run here - no GPU (and no engine, no nvidia-smi). What
ran:

- tools/check_hip_compat.py - rc 0 ("every CUDA name and header the HIP build compiles has a mapping, no inline PTX,
  and no void* arithmetic"; its `<string>:1` SyntaxWarning is the tool's own, pre-existing, rc unaffected) -
  scratch/bs1p1-fix/hip_compat.log.
- tools/check_pre75.py - rc 0 over 181 Pascal-tier sources, read as the sm_61 pass sees them: the changed lines add
  no sm_70+ intrinsic (the dp4a goes through the already-guarded ggml_cuda_dp4a) - scratch/bs1p1-fix/pre75.log.
- scratch/bs1p1-fix/sim_q5_0_fix.py (new, host-side, numpy): an exact model of the card path - the kernel's dp4a
  chain (little-endian get_int_b2/b4, the vi0/vi1 masks, signed-byte dp4a, per-lane fp32 accumulation over the
  row_dot<6> call grid - lane L: k = L, L+32 < 40, iqs = 2*(k%2) - the shfl_xor butterfly o = 16,8,4,2,1, and the
  final fp32 product's two roundings), the old ds.y kernel, and the test's float64 references and thresholds - over
  five seeds, four scenarios each (scratch/bs1p1-fix/sim_q5_0_fix.log, rc 0, "0 unexpected verdict(s)"):

  | scenario                              | result (seeds 1-5)                                              | expected |
  |-------------------------------------|-----------------------------------------------------------------|----------|
  | fixed (720 B to the kernel)          | e_q 6.0-6.9e-08, e_s 0.31-0.41, shift_max ~0.25 - all ok        | ok, e_q ~1e-7 (the plan's expectation) |
  | broken0 (the reverted harness, 20 B, rest reads zeros) | e_q 0.98-1.02 - all FAIL, row-0 GPU values small (-2.3..2.4) | FAIL with the card's signature (rel ~1, small GPU value; the card: 9.93e-01, 0.762306) |
  | brokenR (the reverted harness, garbage reads random bytes) | e_q 4.4e+05 .. nan - all FAIL | FAIL regardless of the garbage (the verdict is garbage-proof) |
  | oldkern (the old ds.y kernel, full data) | e vs ref_ds 6.5-1.6e-07 - matches | the test's old reference models the old kernel |

  Disclosed differences from the real test: the RNG stream (numpy default_rng, not mt19937 + libstdc++'s
  distributions) and the Q5_0 quantizer (a stand-in - d = fp16(amax/16), q = clamp(round(x/d)+16, 0, 31), packed per
  dequant.hpp's dequantize_q5_0; the pinned ggml clone is not in this worktree, third_party/ggml is headers-only).
  Neither affects the parity relation or the margins: both sides of every comparison read the same stored blocks, and
  the old/new reference separation comes from the crafted 0.25 gap, not the weights. The fixed scenario's e_q
  6.0-6.9e-08 matches the porter's model (4-7e-8) and the plan's expectation (~1e-7); the broken0 scenario's row-0
  magnitudes and rel ~1 match the card's failure shape.
- Byte-identity diffs vs the reviewed port 0780f3a57 (per file, above) - the kernel hunk applies with no adaptation,
  and the test's only delta is the fix.

Not run, and why: the ctest itself and every other native_expert_parity mode - GPU tests, the manager's (list below);
any build - no CUDA toolkit in this environment (`which nvcc` empty; the worktree vendors no nvcc, only the HIP/
compat cuda_runtime.h shims, and the pinned llama.cpp clone for ggml.h is not present), so the plan's "build into a
NEW dir under nice -n 19" could not be carried out here - the manager's card build (tests-on, sm_75) is the compile
gate, and the two source gates above are the compile-adjacent checks that do run without a toolkit. The test binary
was likewise not run (the porter's was not either - no GPU there).

## GPU tests for the manager (none run here)

1. The plan's re-run, on a card, tests-on build of this branch: `ctest -R native_expert_parity_q5_0_offset` - expect
   `ok` with e_q ~1e-7 (the simulation's fixed scenario: 6.0-6.9e-08; bar 1e-5), e_s > 10 * e_q, shift_max ~0.25.
2. The two pairs that passed on the reverted build, re-run after the merge (their 3e-2 bars now sit on the new
   offset - they passed WITH the new kernel on the card, so they should pass again; this confirms the merge did not
   disturb them): `ctest -R native_expert_parity_q4_K_q5_0` and `native_expert_parity_q5_0_q8_0`.
3. `native_expert_parity_q5_1_min` - unchanged code, same build (regression: the Q5_1 min term shares the file and
   the dp4a pattern with the change).
4. The sm_61 compile on CUDA 12.x (CUDA 13.1 refuses Pascal, as bl24/bl25/bl37 found) and the HIP build - carried
   from the port's list; the changed lines add no arch-specific intrinsic (the two source gates confirm the reading).
5. The plan's shipping gate: the KL of the new kernel against the old one on a Q5_0-down model (Qwen-on-Q5_0-down) -
   the error must drop ~2x for Q5_0 downs (basalt's measurement, unmeasured here); it ships only after that KL.
   "Old" = the pre-port kernel (this branch's base ec20e9978 or int-135f post-revert); "new" = this branch.
6. Optionally the full native_expert_parity suite under the tests-on build (the real-GGUF rows) as a regression -
   the change touches only the Q5_0 expert dot and the one new test mode.

## Open questions

1. The card's exact garbage is unknown (what uninitialized device memory held past the 20-byte allocation) - the
   card's precise 0.762306 is not reproducible host-side, and need not be: broken0 and brokenR show the reverted
   harness FAILS for any garbage (zeros: rel ~1 with a small row-0 value, the card's shape; random bytes: rel 1e4..
   nan). The fix removes the dependency entirely.
2. basalt's LICENSE spells the author "Jesús" where the NOTICE (verbatim from the port) says "Jesus" - the review
   fcbc6cbe5 logged it as a non-blocking nit; left as the reviewed port has it, since this branch is scoped to the
   parity fix. Rides any future attribution pass.
3. The port's REPORT-bs1.md row lives outside the worktree and was not read (the harness refuses it) - same
   disclosure as 0780f3a57; any non-Q5_0-offset items of that row are not ported.
4. The ~2x error drop for Q5_0 downs is basalt's measurement, unmeasured here until the manager's KL run (GPU list
   item 5) - the plan's shipping condition.
5. Merge path: the revert dc618c77c is on int-135f; this branch is based on dev (ec20e9978) and re-lands the port
   with the fix, so int-135f gets it either by merging this branch or by a revert-of-the-revert plus this branch's
   step 2 - the manager's call. No CHANGELOG line added (the house's: at the merge; the plan's 1.3.6 target noted).
6. The review's other nits (fcbc6cbe5: the report's 59-CUDA-object count, the test's unchecked-CUDA-call style) are
   the port's and this branch inherits them unchanged; the new test keeps the file's existing style (no cudaError_t
   checks around the test's own calls, as every mode in the file does).

## Hygiene

No GPU run, no engine run, no nvidia-smi, no network; every path touched is inside the worktree (scratch/ for all
temp files and logs - gitignored; the sim, the logs and the port-comparison artifacts live under
scratch/bs1p1-fix/). Three code commits + this report, each `git add` of exactly the files it changed (never -A),
named paths, no Co-Authored-By / Claude-Session / Assisted-by lines. PLAN-bs1p1-fix.md stays uncommitted (the shared
info/exclude names it); this report is force-added past the shared exclude that names REPORT-*.md - the house way.
The generated-file rule is moot: no serve/ file changed, so nothing is owed to the extractor.