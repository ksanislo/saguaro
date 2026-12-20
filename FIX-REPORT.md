# FIX-REPORT nc-n0-7 - tenth run (12-19): the Q2_K expert variant finished against llama.cpp's own rows

Replaces 3d8c96ca9's copy (its content is preserved there; the house pattern). Code: 9f86a67fb.

## What this run found in d57060b5b's Q2_K variant, and fixed

1. **Wrong activation rule for Q2_K (and IQ3_S).** ggml-cpu's `vec_dot_type` for Q2_K and IQ3_S is Q8_K
   (pinned ggml-cpu.c `[GGML_TYPE_Q2_K]` / `[GGML_TYPE_IQ3_S]`): llama.cpp quantises the activations per 256
   values with `quantize_row_q8_K_ref` (iscale = -127/max, f32 scale; x86's `quantize_row_q8_K` calls it), and
   the dot is `vec_dot_q2_K_q8_K`'s integer sums, `dall*isum - dmin*summs` per block. d57060b5b used the Q8_0
   rule (per 32 values, f16 scale) and an own decomposition, and tested it only against itself (a naive f64
   view of the same Q8_0-rounded activations), so it was not llama.cpp's arithmetic. ref.py's `round_act` had
   the same mistake (Q8_0 for every `Q*` / `IQ*` type), so a real-weight Q2_K golden from it would have agreed
   with the wrong library.
   Fixed: `act_q8_K()`, `q8_K_quant` (with ggml's `nearest_int`), `wblock256` (the generic vec_dot rows step for
   step, Q2_K and IQ3_S), `qrow_dot`, `act_quant`; the matmuls quantise each row with its weight type's rule.
   The device mirrors it (`q8k_block_d` - one warp per 256 values with ggml's first-max rule - `wblock256_d`,
   `qrow_dot_d`, `act_quant_d`); in the expert kernel, the up and down tensors each take their own rule, so
   mixed layers (Q2_K up / MXFP4 down and the other way round) work. The 4x4 dispatch already paired every up
   type with every down type. The Q8_0 / MXFP4 paths are bit-identical to before (`q8_0_quant` is idempotent).
   I checked this directly: the tiny goldens' layer seams, dumped with the old and the new header, are
   byte-identical (`scratch/n0-7-fixrun10/seams-{old,new}.bin`, cmp clean). gguf.py gains `q8_K_act` and
   `q2_k_decode`. Both are bit-exact against ggml's own on 64 blocks, including signed zeros
   (`scratch/n0-7-fixrun10/py-vs-ggml.log`). `ref.round_act` sends the K and IQ types to Q8_K, keeps IQ4_NL on
   Q8_0 and refuses Q4_1 / Q5_1 (they need Q8_1, which is not implemented).
2. **The library's CUDA/HIP build had never compiled through CMake.** `nemochonk_moe`'s PUBLIC include was
   `models/nemochonk`, but its sources include `nemochonk/moe/...`, and with NEMOCHONK_MOE_GPU off the CPU build
   compiles `moe_buffers.cpp` empty. The earlier nvcc checks passed `-I models` by hand, so they never saw this.
   Fixed: the PUBLIC include is `models/`. `tools/hip_syntax_check.py` had the same gap; it now gives
   `models/nemochonk/` sources `-I models` and `-DNEMOCHONK_MOE_GPU=1`. Without that, moe_buffers.cpp was
   checked as an empty file.
3. **Per-tensor types from the GGUF.** The test fixture's `row_bytes` refused type 10. It now takes Q2_K. The
   parity test writes a GGUF v3 with mixed expert types per layer, reads it back through the fixture `Model`,
   takes each tensor's type from the file, and checks `acc` against the picks' up -> down.

## Tests (CPU only, CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; logs scratch/n0-7-fixrun10/)

- **nemochonk_moe_ggml_test (new): 325/0.** It links the pinned ggml-base / ggml-cpu, and the weights are
  quantised by ggml itself (`ggml_quantize_chunk`). For Q2_K (in 768 and 4096), IQ3_S, MXFP4 and Q8_0:
  - decode == `to_float`, bit-exact;
  - activation codes and scales == `quantize_row_q8_K_ref` / `quantize_row_q8_0` (including a negative max);
  - row dots == the generic `ggml_vec_dot_*_generic` rows, bit-exact (x86 only; 272/272 rows), and the runtime
    SIMD `vec_dot` within a bar of rel <= 1e-5 (measured 0.9-3.0e-8).
  - Expert up -> down for Q2_K/MXFP4, MXFP4/Q2_K and Q2_K/Q2_K == ggml's rows composed with the relu^2 clamp,
    bit-exact. Log: `ggml-test.log`.
- **nemochonk_moe_parity_test: 11514/0** (was 11504). The tiny goldens are unchanged. q2k() now covers the
  Q8_K rule, the matmuls against naive f64 and the mixed-type GGUF layers.
- nemochonk_moe_fake_test 73/0; nemochonk_fixtures and nemochonk_ref_test pass; `python3 -m unittest
  nemochonk.test_fixtures` 19 OK (2 skipped: they need a llama.cpp build in scratch), including two new tests
  (the Q2_K decode known answer and the Q8_K rule with round_act's routing).
- **Whole tree ctest (scratch/build-n0-7, CPU build, full `ninja` first): 111/111** (`ctest-all.log`).
- **qfn ctest:** engines/qfn configured standalone as a CPU build in a new dir, scratch/build-qfn-cpu-n0-7;
  132/134 pass; pool_tasks_test times out at its own 180 s limit (twice, once alone, with host load average 27-48 from other agents) and pool_cores_test fails its "workers on the topology's cores in order" check on this host. Both are CPU-pool tests in engines/qfn, which this branch does not touch (0-line diff under engines/, include/, src/ over the whole range), so the binaries are the base tree's. Not caused by this job; flagged for the manager (qfn-ctest.log, qfn-ctest-rerun.log).
- **CUDA sm_75:** a new CMake build, scratch/build-n0-7-cuda75 (`-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`). It builds nemochonk_moe
  (moe_gpu.cu + moe_buffers.cpp with the GPU half on) and the three nemochonk test binaries: rc 0, 0 warnings.
  Before fix 2 above, this build failed. Direct `nvcc -arch=sm_75 -Xcompiler -Wall,-Wextra`: 0 warnings,
  0 errors (`nvcc-sm75.log`). Build only; nothing ran on a card.
- **HIP gfx1201:** `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` on moe_gpu.cu and moe_buffers.cpp: "2 of 2
  HIP compiles clean" (`hip-syntax.log`). This closes the earlier "hipcc owed to a ROCm host" item for syntax.
  Running on gfx1201 is still owed.

## Earlier findings

N1 / N2 / N3 stay FIXED (their code paths are unchanged in substance; N2's CPU/device mirroring is kept in
lockstep by this run). INFO I1-I5 need no action. QFN has no Q2_K kernel to reuse (iq_kernels.cu:896-899). DS4's
Q2_K device decode is MMVQ with q8_1 activations, a different rounding, so it was used only to cross-check the
block layout. The provenance is llama.cpp MIT (ggml-common.h, ggml-quants.c, ggml-cpu/quants.c) plus our own code.

## Owed to the manager (GPU / card / files)

1. Real-weight parity on the ggml-org Q2_K file (44.22 GB). Generate its goldens with the fixed ref.py, which
   now decodes Q2_K and rounds its activations to Q8_K, then run the NC BAR as for the MXFP4 file. The other
   real-weight checks are unchanged (REPORT-nc-n0-7.md:111-132).
2. Device vs CPU on card. This now includes q8k_block_d == q8_K_quant (bit-exact expected: the division is
   correctly rounded and the rounding is rn) and the Q2_K / IQ3_S wblock256_d. Then the same checks on gfx1201.
3. The follow-up job: unsloth UD-IQ2_XXS / UD-IQ3_XXS (both Q8_K types, so they slot into wblock256 and
   act_q8_K). UD-Q2_K_XL's types are unknown; its header has not been read.
4. The community GGUF header read before N0.2 (n0-1's open item).
