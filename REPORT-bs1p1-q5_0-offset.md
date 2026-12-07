# REPORT-bs1p1-q5_0-offset

Plan: ./PLAN-bs1p1-q5_0-offset.md - the bs1 intake's Q5_0 offset item: basalt
(github.com/jesdga95/basalt, MIT) commit f8cefca6 "kernels: the Q5_0 expert dot takes its -16 offset against the
quantized activations", ported into engines/qfn's expert dot, with a CPU/GPU parity test against a double
reference. Base: this branch at 0c4602e87 (saguaro/dev). No GPU was used: everything here is a build, the two
CPU-only source gates, and a numpy model of the test's math, all at nice -n 19 into new scratch dirs; the parity
test itself is a GPU test and is listed for the manager below.

## What changed

One commit, 0780f3a57, four files:

- engines/qfn/src/kernels/cuda/iq_kernels.cu - vec_dot_q5_0_q8_1 (:467): the constant -16 per-weight offset used
  to multiply the q8_1 block's `ds.y` - the sum of the ORIGINAL activations, which misses their rounding to q8 -
  and now multiplies `sumu`, the dp4a chain's own sum of the QUANTIZED activations (two more `0x01010101` dp4a's
  per VDR step, exactly as Q5_1's min term does in the same file), so the offset and the codes see the same
  activation; the return is `d5 * d8 * (sumi - 16 * sumu)`, one fp32 product of an exact integer chain
  (|sumi| <= 31*127*32, |16*sumu| <= 16*4064 - the difference fits int32 and fp32 with room). The function is
  byte-identical to basalt's post-change one. Why it matters (basalt's measurement, in their commit message):
  SwiGLU outputs are not zero-mean, so a Q5_0 expert down came out with about twice the error of every other
  down type. One edit covers sm_75, sm_61 and HIP: `ggml_cuda_dp4a` is `__dp4a` at `__CUDA_ARCH__ >= 610` and on
  HIP, its vmad fallback below, and the `0x01010101` pattern is the one Q4_1 and Q5_1 already use - no new
  intrinsic, no inline PTX (the two source gates below confirm). Basalt's second hunk (the split Q5_0
  decode-once path) has no counterpart here: this tree's `kSplit` has no specialization for Q5_0 (6), so
  `iq_mmvq` always takes `mmvq_kernel`'s `row_dot -> Fmt<6>::dot` path (`launch_mmvq`'s
  `if constexpr (!kSplit<TY>)`, :3617). The dense path's `small_q8_dot` (native_mmvq.cu:731) keeps the `ds.y`
  form deliberately: it is bit-identical to the pinned llama.cpp dot by design (its own comment says so) and it
  is not an expert dot - left alone, as the plan scopes the change to the expert dots.
- engines/qfn/src/kernels/native_expert_parity.cpp - `check_q5_0_offset`, the new `--q5_0-offset` mode (beside
  `--q5_1-min`): Q5_0 weights ggml-quantized from N(0,1) (64 rows x 640), crafted q8_1 blocks whose stored sum
  carries a same-sign 0.25 gap over `d8 * sum(qs)` in every block (so the per-block offsets add instead of
  cancelling and the two references separate), `iq_mmvq` on the GPU, and a float64 reference that gives both the
  new dot - the dequantized weights dotted with `d * qs` exactly, the kernel's value up to its own fp32 rounding
  (bar 1e-5) - and the old one, minus `16 * sum of blocks of d5 * (ds.y - d8 * sum(qs))`; the test requires
  `e_q < 1e-5`, `e_s > 10 * e_q` and `shift_max > 0`. ggml-cpu cannot be the reference here: the pin maps
  `GGML_TYPE_Q5_0` to `ggml_vec_dot_q5_0_q8_0` (Q5_0 x Q8_0, which never reads an activation sum) - which is why
  the Q5_1 test can use its `vec_dot` and this one carries its own.
- engines/qfn/CMakeLists.txt - `add_test(NAME native_expert_parity_q5_0_offset ...)` next to the `q5_1_min` one
  (inside the `SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA` block).
- NOTICE.md - the basalt attribution paragraph (MIT License, Copyright (c) 2026 Jesus Gulfo, commit f8cefca6),
  as the plan's header line requires; the commit body carries the same attribution.

Untracked, not committed (scratch/ and the ignored third_party/): the read-only basalt clone (scratch/basalt,
which carries f8cefca6), the fetched llama.cpp at the pin (third_party/llama.cpp, 3cf03257f - the build's ggml),
the numpy model (scratch/sim_q5_0.py), the build dir (scratch/build-q5_0-offset/) and the logs.

## Tests run and results

The plan names the parity test; it is a GPU test (`native_expert_parity --q5_0-offset`, ctest
`native_expert_parity_q5_0_offset`) and was NOT run here - no GPU. What ran, CPU-only, at nice -n 19:

- tools/check_hip_compat.py - rc 0 ("every CUDA name and header the HIP build compiles has a mapping, no inline
  PTX, and no void* arithmetic"; its `<string>:1` SyntaxWarning is its own, pre-existing, rc unaffected).
- tools/check_pre75.py - rc 0 over 176 Pascal-tier sources, read as the sm_61 pass sees them: the changed lines
  add no sm_70+ intrinsic (the `__dp4a` goes through the already-guarded `ggml_cuda_dp4a`).
- The sm_75 build: engines/qfn configured directly with the top-level's own flags (cmake -G Ninja, CUDA 13.1
  V13.1.115 nvcc, g++ 14.2, -DCMAKE_CUDA_ARCHITECTURES=75, -DSAGUARO_ENABLE_CUDA=ON, -DSAGUARO_ISA_FLOOR=avx,
  -DSAGUARO_BUILD_TESTS=ON, ggml from third_party/llama.cpp at the pin) into the new dir
  scratch/build-q5_0-offset, then `ninja native_expert_parity -j 10`: 142/142 targets, links clean. All 59
  strata_kernels CUDA objects compiled - iq_kernels.cu.o included - with zero warnings from either changed file
  (iq_kernels.cu's pre-existing #128-D / #20199-D warnings are at lines the diff does not touch; the #177-D ones
  are other files'). The binary carries the new mode (strings confirm `--q5_0-offset` and both printf lines).
- The test's math, modelled (scratch/sim_q5_0.py): a numpy model of the kernel's dp4a byte chain (get_int_b2/b4,
  the vi0/vi1 masks and vh shifts, the per-lane fp32 sums, the shfl_xor butterfly), of the pinned
  `quantize_row_q5_0_ref`, of the crafted q8_1 blocks, and of the test's float64 reference - over five seeds.
  Result: e_q 4-7e-8 (bar 1e-5, ~150x margin), e_s 0.06-0.09 (> 10*e_q by five orders of magnitude),
  shift_max ~0.25 > 0 - all five ok. The model's first run disagreed with the reference (e_q 0.66); the
  disagreement was the model's own sign-extension bug in the byte assembly (sign-extended int8s set every upper
  bit), not the test's - after fixing the model, the test's decode equals the chain's to the kernel's own fp32
  rounding on every seed, which is the equality the 1e-5 bar tests on a real card.

## The manager's GPU list

- ctest -R native_expert_parity_q5_0_offset - the new test; on a real card expect "ok" with e_q ~1e-7 and
  e_s ~0.1 (the model's numbers, fp32 on hardware).
- The existing Q5_0 synthetic pairs whose 3e-2 bars now sit on the new offset:
  ctest -R "native_expert_parity_(q4_K_q5_0|q5_0_q8_0)".
- The sm_61 compile on CUDA 12.x (CUDA 13.1 refuses Pascal and no 12.x toolkit is on this box, as bl24/bl25/bl37
  found; the change adds no new intrinsic, so the risk is the toolchain's, not the code's).
- The HIP build (no ROCm on this box; the change is arch-neutral by construction - one `ggml_cuda_dp4a` call
  shape Q4_1/Q5_1 already use).
- The plan's shipping gate: the KL of the new kernel against the old one on a Q5_0-down model - the error must
  drop ~2x for Q5_0 downs, and it ships only after that KL. The A/B arms: this branch (new offset) vs 0c4602e87
  (old); scratch/build-q5_0-offset carries the new one, a pre-port build dir would be the other arm.

## Open questions

- The plan's REPORT-bs1.md row (/data/llm/logs/opencode-dev/plans/q1/bs1-basintake/REPORT-bs1.md) is outside
  this worktree and was not read - the harness refuses the read (external_directory deny); the port works from
  basalt's commit itself (scratch/basalt), and any non-Q5_0-offset items of that row are not ported (out of this
  plan's scope).
- The ~2x error drop on real Q5_0 downs is basalt's measurement on their model; ours is unmeasured until the
  manager's KL run above.
- Whether the fleet's Q5_0-down models (the plain "_M" tier GGUFs the synthetic pairs' comment names) would also
  want the dense `small_q8_dot` (native_mmvq.cu:731) ported: deliberately not here - it is bit-identical to the
  pinned llama.cpp dot by design, and the plan scopes this change to the expert dots.