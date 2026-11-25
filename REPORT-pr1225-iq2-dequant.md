# Report: PR1225 — IQ2_XXS / IQ2_S experts to FP16 twice as fast, bit-identical (port)

Worktree `saguaro/q1-pr1225-iq2-dequant`, plan `PLAN-pr1225-iq2-dequant.md`. Upstream: project-maya open PR
#1225 (`ref/pr1225.diff`, `ref/pr1225.txt`, commit `fef375943c89d95df73534673e36e68910a6d0b6`).

## What changed

### Step 1 — the port (commit `bac966638`)

- `src/prefill/moe_mmq.cu`: two new kernels in a CUDA-only `#if !defined(GGML_USE_HIP)` anonymous namespace
  between `to_f16_supported` and `to_f16` — `iq2_xxs_f16_kernel` and `iq2_s_f16_kernel` — plus the
  `iq2_to_f16` launcher, and `to_f16` trying it before ggml's `ggml_get_to_fp16_cuda`. Kept verbatim from
  upstream except:
  - the setting reads `SAGUARO_PREFILL_FAST_DEQUANT` (was `MAYA_PREFILL_FAST_DEQUANT`), and the two
    setting names in the header comment are `SAGUARO_GLM_PREFILL_BLAS` / `SAGUARO_PREFILL_FAST_DEQUANT`
    (our `MAYA_`/`STRATA_` -> `SAGUARO_` rename layer; `tools/saguaro/rename_upstream.py --check` passes);
  - `#include <algorithm>` added (`std::min`; the file did not include it before and common.cuh's chain
    is not an include we rely on).
  - The local `const unsigned blocks` in `iq2_to_f16` shadows the file's earlier `blocks(int64_t)`
    helper - as upstream, and harmless (the helper is not called there).
  - The grid tables `iq2xxs_grid` / `iq2s_grid` come from the pinned ggml's `ggml-common.h` via
    `common.cuh` (verified present at the pinned commit `3cf03257f`); the arithmetic was read against
    `ggml/src/ggml-cuda/dequantize.cuh` (`dequantize_iq2_xxs` / `dequantize_iq2_s`) - same values in the
    same order, the thread map `gi -> (ib = gi/4, il = gi%4)` writes exactly ggml's `32*ib + 8*il` runs,
    and `s7 | (popc(s7)&1)<<7` is `ksigns_iq2xs[s7]`. HIP keeps ggml's `to_fp16` (the guard).
- `docs/SETTINGS.md`: the `SAGUARO_PREFILL_FAST_DEQUANT | 1` row, same slot as upstream's diff (between
  `SAGUARO_PREFILL_LEND_PCT` and `SAGUARO_GLM_LEND_PARK_LRU`), "Maya's own kernel" written "Saguaro's own
  kernel" per our docs' brand style.

Commit message credits the PR as upstream states it: the PR text carries no author name - its only
attribution line is "Generated with Claude Code" (see Open questions).

### Step 2 - parity test check

**There is no parity test of `to_f16` in `tests/` or `src/`**, so the plan's conditional ("if so, extend
it") did not apply and nothing was extended or built here. Evidence:

- the only `ggml_get_to_fp16_cuda` user in the repo is `src/prefill/moe_mmq.cu` itself;
- no file in `tests/`, `src/` or `include/` calls `maya::prefill::mmq::to_f16` except its use in
  `src/core/glm_prefill.cu` (the FP16 expert path); git history (`git log -S "to_f16" -- tests/`) shows
  a test never touched it (`tests/ik2_kernels_test.cu`'s `to_f16` is ik2's own f32->f16 conversion);
- the `*_parity` programs nearby check other things: `tests/iq_mmvq_parity_test.cu` (multi- vs
  single-column MMVQ, bits), `src/kernels/iq1_s_parity.cpp` (IQ1_S MMVQ vs ggml's *to_float*),
  `src/kernels/iq_parity.cpp` (i-quant dequant vs gguf-py fixtures, fp32 tolerance),
  `tests/glm_mmq_glu_test.cu` (fused GLU product, rel-L2 tolerance), `tests/hip/*parity*` (HIP MMQ,
  tolerance, not bits and not this kernel).

### Step 3 - architectures and HIP

- sm_75: the one file compiles clean as a single TU - `nvcc 13.1 -std=c++17 -O3 --extended-lambda
  -use_fast_math -arch=sm_75` against the pinned ggml includes, zero diagnostics.
- sm_61 / sm_70: **the box has no toolchain that takes them** - `/usr/local/cuda-*` holds only CUDA
  13.x, and `nvcc --list-gpu-code` starts at `sm_75` (Maxwell/Pascal/Volta were removed in CUDA 13);
  `-arch=sm_61` and `-arch=sm_70` both fail with "Unsupported gpu architecture" before the TU is read.
  As a substitute, an audit of the added device code: `__launch_bounds__`, `__shared__`, `__syncthreads`,
  a grid-stride loop, `__popc` (sm_20+), `__float2half` (scalar F32->F16 convert, all archs - not an
  F16-arithmetic intrinsic), and one `uint4` (16-byte) store. No `mma`/`wmma`/`ldmatrix`/`__half2`/
  `__hmul`/`__hfma`/`cp.async` - nothing a Pascal card lacks. (`turing_mma_available` at :180 is
  pre-existing, in the untouched `glu_supported`.)
- HIP: `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --arch gfx1201 --ggml
  /data/llm/strata-main/third_party/llama.cpp` -> **80 of 80 HIP compiles clean** (it compiles this file
  with `GGML_USE_HIP`, which the new code is `#if`-ed out of - HIP keeps ggml's, as upstream says).

## Build check

`cmake -G Ninja -S . -B build-1225` mirroring `build-smoke`'s cache (Release, CUDA 13.1 nvcc,
`CMAKE_CUDA_ARCHITECTURES=75`, `MAYA_ENABLE_CUDA=ON`, HIP/Metal off, `MAYA_GGML_DIR=/data/llm/strata-main/
third_party/llama.cpp`, `MAYA_NATIVE_EXPERTS=ON`, `MAYA_PREFILL_MMQ=OFF`, `MAYA_BUILD_TESTS=OFF`,
`SAGUARO_QFN=OFF`) configured clean (pinned ggml `3cf03257f`, no FetchContent, no network), and
`nice ninja -j 12 saguaro-glm` finished 129/129: `src/prefill/moe_mmq.cu.o` built (in `maya_mmq`, against
the `mmq-fused-swiglu.patch` copy - the `MAYA_MMQ_GLU` branch compiles too) and `saguaro-glm` linked. No
warning names `moe_mmq.cu`; the ~48 log warnings are all pre-existing files. The `nvcc` single-file sm_61
check: see step 3 - the only toolchain refuses that arch.

## Tests run (the two the plan names, one at a time)

| module | result |
|---|---|
| `tools.test_docs_new_engines` | Ran 7 tests - **OK** |
| `tools.test_rename_upstream` | Ran 25 tests (38.8s) - **OK** |

Also `tools/saguaro/rename_upstream.py --check`: **CHECK OK** (934 files; the 15 kept exception-list hits
are pre-existing). No GPU was run on, no network used, no engine started; the `saguaro-glm` binary was
built but never executed.

## Files

Changed: `src/prefill/moe_mmq.cu`, `docs/SETTINGS.md` (commit `bac966638`); this report.
Untracked build artifacts (git-ignored): `build-1225/`, `scratch/` (compile objects, cmake/ninja logs).

## Open questions

1. **PR author for the credit line**: `ref/pr1225.txt` gives only the open-state commit
   `fef375943c89d95df73534673e36e68910a6d0b6`, no author name; the PR text's sole attribution is
   "Generated with Claude Code". The commit says "Port of project-maya PR #1225 by Claude Code (upstream
   PR text credits it to Claude Code)" - amend once the real PR author is known.
2. **sm_61/sm_70 codegen is unverified here** (no CUDA 12 on the box, per step 3); the Pascal/Volta claim
   rests on the intrinsic audit plus the fact that ggml's own kernels in the same tree use the same
   `__float2half`/table reads on those archs. A box with CUDA 12 should compile this file for sm_61.
3. **No bit-parity test exists for `to_f16`** to extend; upstream's own bitwise check (random blocks,
   0 of 7.2B values differ) is not reproduced here (no GPU). A small new `to_f16` GPU parity program
   against `ggml_get_to_fp16_cuda` would close the gap but the plan's "Don't" ruled new files.
4. Upstream's speedups (dequant 38.9 -> 17.8 ms, 8K prompt 1026 -> 1074 tok/s) are unmeasured here by
   design (no GPU); the default-on behavior therefore ships unverified on our hardware mix.
