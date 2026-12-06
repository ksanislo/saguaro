# REPORT bl35 - DFlash2 draft head re-quantized to Q4_0 at bind (opt-in; P100-kernels survey idea 6)

Branch `saguaro/q1-bl35-df2-head-q4`, base `saguaro/dev` @ `99f5031b1`. Two commits:

- `2b548e845` - step 1, `SAGUARO_DF2_HEAD_Q4=1` (off by default): the kernel, the declaration, the bind() wiring.
- `ff54b96f1` - step 3, `df2_head_q4_test`, a ctest target beside `dequant_q5_1_test`.

Step 2 (DMTP) is note only, as the plan allows - `src/core/dmtp.cpp` does not exist on dev, so there is nothing
here to change and nothing to commit; the findings are below.

No GPU was run (no CUDA/HIP test binary, no engine, no nvidia-smi); the GPU code was built (sm_75) and the
arithmetic verified on the CPU against ggml's own functions, byte for byte.

## Step 1 - what changed

The drafter's gathered head (`dflash2.cpp`'s `bind()` gathers the target head's rows to the draft vocabulary into
`dhead_`, usually Q8_0 / Q6_K) is re-quantized to Q4_0 on the device when `SAGUARO_DF2_HEAD_Q4=1`, the Q8_0 copy
is freed, and `native_mmvq` reads the head as type 2 (Q4_0). 18 bytes per 32 values instead of 34 (Q8_0) - about
half the VRAM; the survey's 84.1 -> 44.5 MiB is that ratio (18/34), worth about 16-20 more expert slots on a 16 GB
card. The drafter only proposes, so the output stays exact; acceptance may drop - that is the card measurement.

Files:

- `engines/qfn/include/strata/kernels/df2_head_q4.hpp` (new) - the arithmetic, host and device from one source as
  `f16_bits.hpp` does: `df2_q4_block` (18 bytes, `static_assert`), `df2_quant_q4_0_block` (ggml's
  `quantize_row_q4_0_ref` for one block: the scan keeps the FIRST value of the largest magnitude, `d` = that value
  over -8 stored as fp16 via `f16_from_f32`, the code = the truncated `x*id + 8.5` clamped to 0..15, the first half
  of the block in the low nibbles), `df2_dq_q8_0_block`, `df2_dq_q6_k_group` (the 210-byte superblock, group
  0..7, `d * sc[is + 2*qu] * (q - 32)` in ggml's order). `df2_mul_rn` / `df2_add_rn` are `__fmul_rn` / `__fadd_rn`
  under `__CUDA_ARCH__` so the device never contracts `x*id + 8.5` into an FMA - a contraction would move a code at
  a tie.
- `engines/qfn/src/kernels/cuda/dflash2.cu` - `head_q4_kernel` (:798, one thread per 32-value group: Q8_0 from
  `src + b*34`, Q6_K from `src + (b/8)*210` group `b%8`, writing `out[b]`) and the launcher
  `df2_head_requant_q4` (:812, 128-thread blocks, `check("head_q4")`); the launcher throws
  `std::invalid_argument` unless the type is Q8_0/Q6_K and the row length is a multiple of 256.
- `engines/qfn/include/strata/kernels/dflash2.hpp:102` - the declaration.
- `engines/qfn/src/core/dflash2.cpp:335-386` - `bind()` wiring. The env is read once (:342). Only the gathered head
  is re-quantized (a draft vocabulary file given) - the target's own head is not the drafter's to touch. Every
  refusal prints a line and leaves the head exactly as it is: no vocab file (:344), already Q4_0 (:348), a type
  that is not Q8_0/Q6_K (:350), a shape the launcher refuses or no room for the new buffer (:356, :373 - the
  launcher's throw and a cudaMalloc failure are caught, the half-built Q4_0 buffer freed, the original head kept).
  On success: `vram_` adjusted by both sizes (:364-367), the old buffer freed, `head_type_` = 2, `bind_raw` again,
  and the log line names both sizes (:380-382):
  `saguaro dflash2: %lld-token draft head re-quantized to Q4_0: %.1f -> %.1f MiB, drafter %.0f MiB of VRAM`.
  With the switch off the original log line is untouched (:385).

The plan's stop condition - the multi-column launch must cover `ncols` up to `kDrafts` - is met: `native_mmvq.cu`
carries `case 7` in both `launch_multi` (:1537) and `wave_launch` (:1897) for `SmallTraits<Q40Block, 4>`, and
`g_wave_off` defaults to off, so the wave path (the one used) covers 7 columns. `dflash2.cu` is not in CMake's
`--use_fast_math` list, so the launcher's `1.0f / d` division stays IEEE.

## Step 2 - DMTP (note only)

`engines/qfn/src/core/dmtp.cpp` exists only on the unmerged `saguaro/dm1-dmtp`; on that branch DMTP binds with
MTP's gathered head (`mtp.draft_head_weights()/draft_head_type()/draft_head_rows()/draft_head_vocab()`,
`generate.cpp:10953` there), and dev's MTP already has the opt-in `--mtp-q4 head|all` -> `MtpDrafter::make_q4_head()`
(`mtp.cpp:251`, called at :878): a host-side re-quant through the ggml type traits (`to_float` +
`ggml_quantize_chunk(GGML_TYPE_Q4_0)` - bit-identical to `quantize_row_q4_0_ref`, the same functions the test
below checks against) with the head type set to Q4_0. So when DMTP merges, its head is Q4_0-capable through MTP's
existing path with no new code; the two re-quants differ only in where they run (MTP's on the host - a transient
host spike, any source format; this one on the device - no host spike, Q8_0/Q6_K only, refusal lines otherwise).
Worth deciding at merge time which one DMTP uses; nothing to do on dev today.

## Step 3 - the test

`engines/qfn/tests/core/df2_head_q4_test.cpp` (new), registered at `engines/qfn/CMakeLists.txt:1902-1911` beside
`dequant_q5_1_test`: links `ggml-base` (the pinned llama.cpp's own quants, the reference), the TU compiled
`-ffp-contract=off`, ctest name `df2_head_q4_test`. It checks the header's transcription against ggml's functions
bit for bit:

- the quantize stage: 16 row cases x 4 sizes {32, 256, 2560, 8192} - normals, both scalings, uniform, all-zero,
  zero blocks between random ones, one value per block, both magnitude-tie orders, the 3e38 extremes that overflow
  `d` to +-inf in fp16 on both sides, denormals, constant rows, the code grid - every 32-value block compared
  against `quantize_row_q4_0_ref` (NaN/inf inputs excluded: the reference's `(int8_t)` code cast is undefined on
  them, as `q8k_quant_parity` excludes them for the same reason).
- Q8_0 end to end: 4096 random-byte blocks de-quantized by ggml's `dequantize_row_q8_0`, the de-quantized rows
  compared bitwise against `df2_dq_q8_0_block` (so a de-quant slip cannot hide behind a quantization that rounds it
  away), then re-quantized and compared against ggml; structured scales (zero, -zero, both subnormal ends, both
  normal ends, +-largest finite) and the extreme codes -128/127.
- Q6_K end to end: 512 superblocks (4096 groups), the same treatment through `dequantize_row_q6_K` /
  `df2_dq_q6_k_group`, plus the extreme codes 0 and 63.

On a mismatch `same_block` prints the first values of the block and names an FMA-contracted ggml reference (one
whose TU was built with FMA enabled) as the likely cause instead of leaving a bare byte offset.

## Checks run, and results

All on mangonel (40 cores, AVX1-only - no FMA), `nice -n 19`, no GPU:

1. `f16_from_f32` (`include/strata/kernels/f16_bits.hpp`) vs ggml's `ggml_compute_fp32_to_fp16` over ALL
   4,278,190,080 finite f32 bit patterns (`scratch/f16check.cpp`): 0 mismatches - the scale storage is ggml's to
   the bit, not just at the test's values.
2. FMA contraction (`scratch/contract.c`): GCC 14.2 contracts `x*id + 8.5f` into one `vfmadd` with
   `-mavx2 -mfma` (2 hits), 0 hits at baseline - hence the `-ffp-contract=off` on the test TU and the
   `__fmul_rn`/`__fadd_rn` on the device. On this host ggml's compiled reference is strict (no FMA to contract
   with), so the comparison is against the two roundings ggml's source has.
3. Touched objects: `dflash2.cu.o` (nvcc CUDA 13.1, sm_75) and `dflash2.cpp.o` (`-Wall -Wextra`) build clean;
   `dflash2.cpp` has zero warnings, `dflash2.cu` only the two pre-existing ones (#550-D unused `win` in
   `topk_part_kernel`, #128-D unreachable in `gemm8_kernel`), confirmed identical at HEAD.
4. Full touched targets: `strata_kernels` + `strata_engine` (128 steps, load ~54): exit 0; the 260 warnings are
   all pre-existing in untouched files, none in the touched ones. `nm`: `libstrata_kernels.a` defines
   `strata::kernels::df2_head_requant_q4` and the `head_q4_kernel` device stubs; `libstrata_engine.a` carries the
   reference `bind()` resolves at the final link.
5. `df2_head_q4_test`: `13712 blocks, quantize stage + Q8_0 + Q6_K end to end vs ggml: identical`, exit 0;
   `ctest -R ^df2_head_q4_test$` -> 1/1 passed (test #152).

Build tree `scratch/build-qfn` (gitignored): cmake Ninja Release, `SAGUARO_ENABLE_CUDA=ON`,
`CMAKE_CUDA_ARCHITECTURES=75`, nvcc `/usr/local/cuda/bin/nvcc` (CUDA 13.1), `SAGUARO_BUILD_TESTS=ON`,
`SAGUARO_GGML_DIR=third_party/llama.cpp`. `third_party/llama.cpp` is a shallow fetch (gitignored) pinned to
`third_party/ggml/VERSION.txt`'s `3cf03257f219afbe7334045ff7c6a06ac68c627d` - the reference the arithmetic is
transcribed from and the test compares against.

## Notes

- `SURVEY.md` was NOT copied in: the plan's source (`/data/llm/logs/opencode-dev/plans/q1/p100k-survey/REPORT-p100k.md`)
  is outside this worktree and the task forbids reading outside it. The plan carries the facts needed (idea 6;
  84.1 -> 44.5 MiB; ~16-20 more expert slots on 16 GB; the repo has NO LICENSE - everything here is re-implemented
  from the pinned ggml, nothing copied from the survey's repo).
- The top-level `strata` engine binary was not built (the plan: build only touched targets); the manager builds the
  full binary for the card step.
- The serve side needs no change: `serve/qfn_engine.py` passes a run config's `env` dict through generically
  (`env[str(k)] = str(v)`), so `SAGUARO_DF2_HEAD_Q4=1` in a config reaches the engine as-is.
- The refusal paths' log lines are exercised for the first time on the card (they are compile-verified and the code
  paths read, but only a run reaches them).

## GPU tests left to the manager (the plan's card step)

1. Build the full engine (CUDA sm_75, the Flash-Next geometry with DFlash2).
2. On one 16 GB card, Flash-Next DFlash2, one load each with the switch 0 and 1: check the log line
   `saguaro dflash2: N-token draft head re-quantized to Q4_0: X -> Y MiB, drafter Z MiB of VRAM` (expect the
   survey's ratio, X -> Y ~ 34:18 bytes per 32 values), then measure acceptance and expert slots for 0/1 - the
   acceptance drop, if any, is the measurement this feature trades VRAM for.
3. HIP/gfx906: compile `dflash2.cu` with the new header. The header's no-contraction intrinsics are guarded by
   `__CUDA_ARCH__`; if the HIP toolchain does not define it (or lacks `__fmul_rn`/`__fadd_rn`), the fallback is
   plain multiply/add, and the repo's HIP branch (`CMakeLists.txt:707-711`) compiles only `elementwise.cu` and
   `quantize_act.cu` `-ffp-contract=off` - either verify the gfx906 build does not contract `x*id + 8.5`, or add
   `src/kernels/cuda/dflash2.cu` to that list.

## Open questions

- The acceptance drop is unknown until the card measurement (expected: a Q4_0 head is noisier than Q8_0; output
  exactness is unaffected - the drafter only proposes).
- An FMA build host (ggml rebuilt with `-march=native` on one) could contract ggml's reference's `x*id + 8.5f`
  while our kernel never contracts: the test would then report mismatches and name that cause. The fix would be
  `-ffp-contract=off` on ggml's quants TU there, not a kernel change.
- At the DMTP merge: which re-quant DMTP uses - MTP's existing host-side `--mtp-q4` path (bit-identical, any
  format) or this device-side kernel (no host spike, Q8_0/Q6_K only).