# REPORT - qsa-tc-sm86

**Task:** `PLAN-qsa-tc-sm86.md` - the `qsa_block_scores_tc` "unspecified launch failure" on an RTX 3070 (sm_86, Windows build), where every chat with a prompt longer than a few tokens killed the engine before the first token and `SAGUARO_QSA_WARP=1` was the workaround.
**Base:** `saguaro/release/1.3.5` (v1.3.5-rc5, `d4762a34c`), branch `saguaro/q1-qsa-tc-sm86`.
**Outcome:** cause found with evidence; fixed at the root (the build's arch list) and hardened (host-side image guards on every sm_80-gated tensor-core kernel the host picks by device CC). CPU unit test and nvcc compile checks pass. No GPU was used; the card runs are the manager's.

---

## 1. Cause - an arch mismatch, not the math

The chain, each link read from the code and checked:

1. **The setup passes the right arch.** For an RTX 3070, `setup.py`'s `gpus()` reports `arch = "86"` (compute capability `8.6` -> `"86"`); `saguaro.py`'s `choose_gpus` / `arch_setting` join it into the build's arch list and `compile_engine` hands `-DCMAKE_CUDA_ARCHITECTURES=86` to the top-level project. No Windows-specific branch drops the 86.

2. **The top-level build then discards it for engines/qfn.** The `qfn_engine` ExternalProject (`CMakeLists.txt`, the `_qfn_archs` block) seeded `_qfn_archs` at **75** and overrode it *only* when the whole list was pre-Turing (`if(_qfn_old AND NOT _qfn_new)` - the Pascal / Volta tier). A list naming a 75-or-newer card (like `86`) leaves `_qfn_new=ON` with `_qfn_old` empty, so that override never fires and engines/qfn was configured with `-DCMAKE_CUDA_ARCHITECTURES=75`. **engines/qfn was built for sm_75 alone on an sm_86 card.** (engines/qfn's own default of 120 - `engines/qfn/CMakeLists.txt:294` - only applies when the variable is undefined, which the stock path never leaves it.)

3. **sm_75 code on sm_86 means JIT-compiled PTX with a baked-in trap.** CMake's bare `75` emits `--generate-code=arch=compute_75,code=[compute_75,sm_75]` (verified - `scratch/archprobe/`). The sm_75 **cubin** is incompatible with sm_86 (a different major compute capability), so the driver JIT-compiles the **compute_75 PTX**. That PTX was preprocessed with `__CUDA_ARCH__ = 750`, so every `#if __CUDA_ARCH__ >= 800` was resolved at *compile* time: the tensor-core bodies were compiled out and the `__trap()` / empty `#else` bodies were **baked into the PTX**. The JIT does not re-run the C preprocessor, so the JIT-compiled kernel executes the trap.

4. **The host picks the tc kernel from the DEVICE's compute capability.** `qsa_block_scores_tc` (`engines/qfn/src/kernels/cuda/qsa_select.cu:2143`) selects the TF32 tensor-core scorer from the device's CC (`cc_major_of(major) >= 8`), which is 8 on a 3070 no matter which image is loaded. It launches `block_scores_tc_kernel`, whose `STRATA_SEL_SM80` body (`qsa_select.cu:222`) is `__trap()` when `__CUDA_ARCH__ < 800` -> **"unspecified launch failure" before the first token**. The caller (`prefill.cpp:4538-4542`) runs `qsa_block_scores` (the warp kernel) only when `qsa_block_scores_tc` returns `false` - which the old code never did on an sm_86 device. `SAGUARO_QSA_WARP=1` forces `cc_major=7`, so the tester's workaround took the warp kernel and ran.

### Evidence

- `scratch/trap_probe.cu` compiled `-arch=compute_75` yields PTX containing `trap;` (`scratch/trap_probe_sm75.ptx`, line 23); compiled `-arch=sm_86 -cubin` it does not (`scratch/trap_probe_sm86.cubin`). The trap is in the compute_75 PTX and absent from the sm_86 cubin - exactly the image the 3070 was running.
- `scratch/archprobe/` reproduces the top-level CMake gencode for a bare `75`: `compute_75,code=[compute_75,sm_75]`.
- `scratch/qfn_arch_check.cmake` reproduces the qfn_engine arch-list logic over nine cases: before the fix `[86]` -> `_qfn_archs=75`; after, `[86]` -> `86`, with the pre-Turing and T4 cases unchanged.
- The kernel itself is sound on sm_86, so the plan's fix (3) ("the kernel is wrong on sm_86") is ruled out: its dynamic shared memory is `(TC_QT*TC_QS + TC_NB*TC_KS)*4 = 49920` bytes, over the 48 KB default but with the `cudaFuncSetAttribute` opt-in already done (`qsa_select.cu:2237`), and sm_86's opt-in maximum is 99 KB; the grid dims and the `cp.async` alignment are within the card's limits.

---

## 2. Fixes

### 2a. The build's arch list (root cause) - `CMakeLists.txt`

The `qfn_engine` ExternalProject now collects the 75+ archs of the build's own list (`_qfn_new_archs`) and passes them through (`elseif(_qfn_new)` -> `list(JOIN _qfn_new_archs "$<SEMICOLON>" _qfn_archs)`). An sm_86 build now compiles engines/qfn for sm_86 - the card's own arch, real tensor-core code, no JIT. Unchanged behaviour:

- **all-pre-Turing lists** (`61`, `61;70`): still the Pascal / Volta tier (`_qfn_old`).
- **the T4 box** (`75`): still `75`.
- **a mixed list** (`61;86`): now builds the engine for `86` (it built `75` before - wrong for *both* cards: the 61 card got no image and the 86 card got the JIT trap). The pre-Turing cards stay out of the engine, as `saguaro.py` already warns when it picks such a list. (Open question 1.)

### 2b. Host-side image guards (defence in depth) - `engines/qfn`

The card's compute capability says nothing about the image the driver loaded. A new pure, dependency-free header - **`engines/qfn/include/strata/core/image_arch.hpp`** - states the rule once: an `__CUDA_ARCH__ >= 800`-gated kernel runs only if the loaded image's `cudaFuncAttributes` `ptxVersion` **and** `binaryVersion` both reach sm_80 (`image_sm80_or_newer`, and `sm80_kernel_selected` for the card+image combination). The three host sites that pick an sm_80-gated tensor-core kernel now consult it once per device and keep the pre-sm_80 kernel with one line saying why:

| Kernel (gate, below-gate body) | Host selector | Fallback when the image is below sm_80 |
|---|---|---|
| `block_scores_tc_kernel` (`STRATA_SEL_SM80`, `__trap()`) | `qsa_block_scores_tc` (`qsa_select.cu`) | the caller's warp scorer (`return false` -> `qsa_block_scores`, `prefill.cpp:4538`) |
| `prompt_attn_i8v3_kernel` (`imma16832`, `__trap()`; opt-in `SAGUARO_PROMPT_ATTN_IMMA=1`) | `qsa_prompt_attn_batch` (`qsa_prompt_attn.cu`) | `launch_i8`, whose code below sm_80 stages through registers instead of `cp.async` |
| `gr_upmix_cuda_kernel` (bf16 mma; **empty** below sm_80) | `gr_upmix` (`kernels.cu`) | the caller's non-upmix path (`return false` -> `bf16_proj`, `prefill.cpp:4280`) |

This follows the guards already in the tree for the same hazard at higher thresholds - `block_topk_cluster_kernel` (>= 900, `qsa_select.cu:2295-2312`), the PDL path (`pdl_launch_ok`, `verify_kernels.cu`), `moe_fused` (`moe_fused.cu`), `moe_fused_iq` and `sampler` (all call `cudaFuncGetAttributes`). The assumption that `ptxVersion` reports the loaded - possibly JIT-compiled - PTX's target, so a stale image is detectable, is the one those shipped guards already rely on; checking **both** versions is safe whatever `binaryVersion` reports for a JIT image, because `ptxVersion` reflects the PTX target.

---

## 3. Inventory (the plan's "list them")

### 3a. engines/qfn - every `__CUDA_ARCH__ >= 800`-gated kernel the host selects by device CC

- **Guarded by this fix:** `block_scores_tc_kernel`, `prompt_attn_i8v3_kernel`, `gr_upmix_cuda_kernel` (table above).
- **Already image-guarded (existing `cudaFuncGetAttributes` checks):** `block_topk_cluster_kernel` (>= 900, `qsa_select.cu:2295`), the PDL kernels (`pdl_launch_ok` / `gpu_stamp`, `verify_kernels.cu`, >= 900), `moe_fused` (`moe_fused.cu`), `moe_fused_iq` (`moe_fused_iq.cu`, >= 75), `sampler` (`sampler.cu`).
- **Safe - a real fallback below the gate, no guard needed:** `native_qsa_score` (FP32 FMAs below 800, `native_qsa_score.cu:67`), `fused_gr` (a plain `float4` copy below 800, `fused_gr.cu:928`), `gdn_chunk_prep_kernel` / `gdn_chunk_scan_kernel` (plain copies via `STRATA_GDN_CP_ASYNC=0`, `kernels.cu:727`), and `launch_i8` / `prompt_attn_i8_kernel` (register staging; `mma16816` is real at 750+, `qsa_prompt_attn.cu:66`) - the last is the very fallback the i8v3 guard drops to.
- **Out of scope (gates below 800, for pre-sm_80 cards):** `block_scores_sm75_kernel` (`s75_mma` >= 750, opt-in `SAGUARO_SELECT_SM75=1`, host `cc_major < 8`) and `launch70` (>= 700). They target Turing / Volta and are real on a same-arch build; a 70-image JIT on a T4 would be the same class of hazard at the 750/700 gate, outside this plan's >= 800 scope.

### 3b. The other engines (`src/`) - listed, not guarded

**The decisive caveat:** the non-qfn engines (the GLM / ds4 main engine, `maya-mm3`, `saguaro-ik2`, `saguaro-ling` / `hy4`) are built **inside the top-level project with the build's own `_maya_archs`** (`CMakeLists.txt:1179`, `:1443`, `:1627`) - the card's arch. Only the `qfn_engine` ExternalProject hardcoded an arch (now fixed). So **in a stock build the src/ engines have no image/device mismatch**, and the reported bug was qfn-specific. The inventory below is a defence-in-depth record for a cross-build or emulation scenario, not a live bug.

src/ files carrying the pattern (an `>= 800 / 860 / 890` gate or a `__trap()` below it, with a host site selecting on the device CC):

- **Already image-guarded (partly):** `ds4/ds4_kernels.cu`, `ik2/ik2_main.cu`, `kernels/cuda/glmd_batch.cu` (call `cudaFuncGetAttributes`).
- **Real fallback below the gate (safe):** `kernels/cuda/exl3.cu`, `mm3/mm3_exl3.cu` (F32 on the CUDA cores below sm_80 / `WMMA_V70`).
- **Trap or empty below the gate (only dangerous on a mismatch):** `kernels/cuda/glm_batch.cu` (`mla_attn` tc path, `mt_*` zero below 800), `glm_prompt_dsa.cuh` / `glm_prompt_dsa_engine.cuh`, `glm_dense_mv.cuh`, `glm_dsa_indexer.cuh`, `glm_fast.cu`, `glmd_batch.cu` (`fits()` checks shared memory only), `hy4/hy4_kernels.cu` (WMMA), `ik2/ik2_kernels.cu` (>= 890 and < 800 traps), `ik2/ik2_pascal.cu` (`IK2P_STUB`), `ds4/ds4_kernels.cu` / `ds4_gguf.cu` / `ds4_iq.cu`.

A full per-site guard audit of `src/` is optional follow-up: a stock build does not mismatch (the card's own arch), and the plan's focus is the crashed engine. If src/ engines are ever distributed cross-arch, the same `image_arch.hpp` rule applies.

---

## 4. Tests run (CPU / compile-only - no GPU touched)

- **`image_arch_test`** (new, `engines/qfn/src/core/image_arch_test.cpp`): pins the selection rule over a fake device-CC x fake-image-version matrix - sm_80/86/89/90/120 images on sm_80+/90+/120 cards run; sm_75/70/0 images, one-leg-old images and below-sm_80 cards do not. Built `g++ -std=c++17` -> **`image_arch_test: ok`**. Registered in `engines/qfn/CMakeLists.txt` beside `nv_defaults_test` / `sm75_series_test` / `q8_one_copy_rule_test`.
- **Compile checks** (`/usr/local/cuda-13.1/bin/nvcc`, compile-only): every touched engines/qfn translation unit compiles clean for `-arch=sm_86` **and** `-arch=sm_75`, both shapes (the Flash-Next base and the Qwen4 `_qwen4.cu` copy) - `qsa_select.cu`, `qsa_prompt_attn.cu`, `kernels.cu` -> **all OK** (the only warnings are two pre-existing ones in qsa_select.cu's topk code, far from the guards).
- **CMake logic check:** `scratch/qfn_arch_check.cmake` over nine arch-list cases (3070/86, T4/75, P40/61, `61;70`, mixed `61;86`, `86-real`, `86;89`, empty, 5090/120) -> the fix yields the card's own arch for 75+ lists and leaves the pre-Turing and T4 behaviour unchanged.

---

## 5. GPU tests left to the manager (no sm_80+ card here)

1. **Rebuild the Windows engine on the RTX 3070** and confirm: the build log shows `Saguaro: saguaro-qfn for sm_86 (this build's arch list)`; a chat with a long prompt reaches the first token with no "unspecified launch failure"; and **no** "qsa select: keeping the warp kernel" line appears (the image is now sm_86, so the guard must not fire).
2. **Exercise the guards:** build engines/qfn with `CMAKE_CUDA_ARCHITECTURES=75` on any sm_80+ card and run a long chat -> the engine must survive on the warp path with the one line "qsa select: keeping the warp kernel - the loaded tensor-core scorer code is built below sm_80" (the defence-in-depth path the 3070 hit before the CMake fix).
3. **Parity on sm_80+:** the tc scorer and the warp scorer (`SAGUARO_QSA_WARP=1`) select the same blocks on an sm_80+ card - the guards change which kernel runs on a mismatched image, never the arithmetic.
4. **No regression on the existing hosts:** the T4 (sm_75) and P40 (sm_61) builds keep their arch selection byte-identical (T4 -> `75`; P40 -> the pre-Turing tier); run their standard smokes.
5. **`image_arch_test` through ctest** in the engines/qfn build (CPU).

---

## 6. Open questions / notes

1. **Mixed arch list (`61;86`).** The fix passes only the 75+ archs (`86`) to engines/qfn, keeping pre-Turing cards out of the engine (as before - `saguaro.py` warns about such a list). It built `75` before, which was wrong for both cards. If engines/qfn should instead also carry the pre-Turing archs on a mixed list, that is a separate decision (the all-pre-Turing tier already covers the `61`-only case).
2. **src/ guards.** Decision: listed, not guarded - a stock build uses the card's own arch, so there is no mismatch to guard against. Revisit only if src/ engines are ever shipped cross-arch.
3. **JIT-image version semantics.** The guards read `cudaFuncAttributes.ptxVersion` / `binaryVersion` as the loaded image's target, the same reading the shipped `block_topk_cluster` (>= 90) and `pdl_launch_ok` (>= 90) guards use. Checking both is safe whatever `binaryVersion` reports for a JIT image, since `ptxVersion` is the PTX target.

---

## 7. Files changed / commits

- `8f266928b` - `CMakeLists.txt`: build engines/qfn for the build's own 75+ arch list, not a hardcoded sm_75 (the root cause).
- `a297c7200` - engines/qfn: `image_arch.hpp` (the shared rule), `image_arch_test.cpp` + its registration, and the guards in `qsa_select.cu` / `qsa_prompt_attn.cu` / `kernels.cu`.
- `7c1dffb73` - `CHANGELOG.md`: one line under 1.3.5.
- this REPORT, force-added past the shared exclude that names it (the house way); the PLAN stays uncommitted.

Files: `CMakeLists.txt`, `engines/qfn/include/strata/core/image_arch.hpp` (new), `engines/qfn/src/core/image_arch_test.cpp` (new), `engines/qfn/CMakeLists.txt`, `engines/qfn/src/kernels/cuda/qsa_select.cu`, `engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu`, `engines/qfn/src/prefill/kernels.cu`, `CHANGELOG.md`.