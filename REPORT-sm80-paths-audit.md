# SM_80+ path audit — REPORT

Base: `release/1.3.5` (`d4762a34c`), branch `saguaro/q1-sm80-paths-audit` (fast-forwarded from `ec20e9978`; no code changes committed — rationale in §7).
Plan: `./PLAN-sm80-paths-audit.md`. Toolchain: nvcc 13.1 (`/usr/local/cuda-13.1/bin/nvcc`), CMake 3.31.6, gcc 14.2. No GPU work of any kind was done (per plan).

## 0. Verdict in one paragraph

In the shipped build flow — `saguaro.py` builds every engine for the compute capability of the card it runs on
(`arch_setting()`, saguaro.py:3099; CMake `--generate-code=arch=compute_XX,code=[compute_XX,sm_XX]`, so every image
carries build-arch PTX + SASS) — **no CUDA path selected on an sm_80+ card can execute a trap stub or silently return
garbage because of a stale image**, with one exception that is already fixed on another branch: the top-level
`CMakeLists.txt:2586` hardcodes `set(_qfn_archs 75)` for the qfn sub-build on this base (the qfn_engine
ExternalProject block seeds 75 and overrides it only when every entry of `_maya_archs` is pre-Turing —
`if(_qfn_old AND NOT _qfn_new)` at :2622 — passing `-DCMAKE_CUDA_ARCHITECTURES=${_qfn_archs}` at :2647;
engines/qfn's own CMakeLists.txt contains no `_qfn_archs` — its undefined-arch default is 120 at :293-294), so a
qfn built on a pre-Ampere machine and run on an sm_80+ card would take device-CC-gated TC paths whose kernel bodies
are compiled as traps. That fix lives on
`saguaro/q1-qsa-tc-sm86` (commit `8f266928b` + `a297c7200` image guard + `7c1dffb73`), whose review
(`973a40937`) was FIX-FIRST on **H-1** (the new guard is not HIP-guarded; `include/maya/hip_compat/cuda_runtime.h`
lacks `cudaFuncAttributes`/`cudaFuncGetAttributes`, breaking the engines/qfn wave32 HIP build) — status since
amended: that branch's FIX-REPORT (`128974084`, 2026-12-09 14:12 -0800, 66 minutes before this report) closed H-1
(the i8v3 image guard HIP-guarded with `#if !defined(__HIPCC__)`, the house shape), M-1 (all/all-major expand to the
compiler's list before the qfn arch filter) and M-2 (the `tools/test_qfn_cmake.py` `QfnArchList` regression test),
and `release/1.3.5` contains them. This audit's base (`d4762a34c`) predates those fixes, so the H-1 premise above —
this tree's `cuda_runtime.h` lacking `cudaFuncAttributes`/`cudaFuncGetAttributes` — remains true here. Every other
finding below is **cross-build-only** exposure (build on machine A, run the image on a different-arch machine B) and
is listed as a recommended fix, not committed, because (i) it is not the shipped flow, (ii) the qsa-tc-sm86 review
explicitly deferred the "src/ engine guard" decision to the manager, and (iii) host-gate changes cannot be
GPU-verified on this machine (T4 sm_75 / P40 sm_61 / AMD / Metal only).

All 107 top-level engine `.cu` files compile for sm_86 and sm_89 with 0 errors, and all 95 qfn engine `.cu` files
likewise: 0 errors everywhere; 76 (sm_86) / 77 (sm_89) top-level and 240 qfn pre-existing nvcc/host diagnostic lines,
every one a benign class and none on an sm_80+ path-selection decision — inventoried with triage in §6.1 (the
original "compile clean / 1 warning" wording was a harness counting bug, amended per the review). Criterion (b):
every dynamic-smem site that can exceed 48 KB sets `cudaFuncSetAttribute` or is explicitly capped/gated (§5).
Criterion (d): every `cp.async`/
`ldmatrix` site is 16-B aligned; no misalignment found (§5).

## 1. Method

- Marker sweep (`__CUDA_ARCH__`, `cp.async`, `mma.sync`, `ldmatrix`, `wgmma`, `nvcuda::wmma`, `__trap`,
  `cudaFuncSetAttribute`, `cudaFuncGetAttributes`, `cudaDevAttr*`, `prop.major`, `ptxVersion`) across
  `engines/qfn/src`, `src/kernels`, `src/core`, `src/prefill`, `src/program`, `src/ds4`, `src/ik2`, `src/ling`,
  `src/hy4`, `src/mm3`, then every hit read in context: kernel body gate, host selection gate, smem, alignment.
- Compile-only build of every engine target's CUDA sources for sm_86 and sm_89 (§6). Test/bench/parity targets skipped
  per plan. qfn built against the pinned llama.cpp (`scratch/llamacpp` @ `3cf03257f219afbe7334045ff7c6a06ac68c627d`,
  matching `third_party/ggml/VERSION.txt`) for the fetched MMQ sources.
- Four criteria per path, from the plan: **(a)** is the host's choice guarded by what the loaded image was built for
  (or can it run a trap stub); **(b)** dynamic smem > 48 KB without `cudaFuncSetAttribute`; **(c)** smem/regs per CTA
  vs sm_86's 100 KB (99 KB usable dynamic) / sm_89 limits; **(d)** `cp.async`/`ldmatrix` alignment.

## 2. Guard classes used in the tables

- **A — same-body fallback.** The kernel body has a real non-TC path for older `__CUDA_ARCH__` (or the host only
  selects the TC path when the image can't be stale in practice). Any image ≥ the minimum is correct.
- **B — device-CC gate only.** The host selects on `cudaDevAttrComputeCapability*` of the *running device*; the
  below-gate body is a trap / no-op / empty. A stale (older-arch) image on a newer card runs the trap or silently
  produces nothing/garbage. **This is the class the plan is about.**
- **C — image-aware.** The host *also* checks the loaded image (`cudaFuncGetAttributes().ptxVersion`/
  `binaryVersion`, or a runtime probe kernel) and refuses/falls back. Safe in every combination.

## 3. Per-engine path table

Verdict column: **B** = class-B exposure (cross-build only unless noted), **A/C/OK** = safe. "fixed-on-branch" =
already addressed on `saguaro/q1-qsa-tc-sm86` (that branch's review was FIX-FIRST on H-1 — since closed on the
branch by FIX-REPORT `128974084`; this audit's base predates the fixes, so the rows below describe the base state).

### 3.1 engines/qfn (strata) — the engine with the hardcoded-arch bug on this base

| Path (file:line) | Device passes | Host selection | (a) image guard | (b) smem | Verdict |
|---|---|---|---|---|---|
| `block_scores_tc_kernel` qsa_select.cu:247 (mma_tf32 helper :236, trap :238, <800) | ≥800 TC; <800 trap | `qsa_block_scores_tc` :2143, device CC ≥8 (:2195 falls back to sm75 kernel) | **B on base**: device gate only; stale compute_75 image → trap. **fixed-on-branch** (`image_arch.hpp` `sm80_kernel` guard) | 48.75 KB dyn + `cudaFuncSetAttribute` :2237 ✓ | B (base) / fixed |
| `block_scores_sm75_kernel` qsa_select.cu:386 (s75_mma :365, trap :371, <750) | 750 m8n8k4; <750 trap | opt-in `SAGUARO_SELECT_SM75=1`, device (major>7 ∥ (7,≥5)) | A for ≥75 images (real 750 body); stale <75 image → trap (cross-build only) | small | A/B |
| `qsa_block_topk_cluster` qsa_select.cu:2286 (cluster kernel, traps <900 :1763) | ≥900 | device ≥9 **and** `fa.ptxVersion ≥ 90` **and** `fa.binaryVersion ≥ 90` (:2307) + occupancy | **C** ✓ | opt-in + attr ✓ | C |
| `prompt_attn` `launch_i8` qsa_prompt_attn.cu (kernel :584; `cp_async16` :564 traps <800 but the <800 device pass uses `Smem2T` register staging, never calls it; `mma16816` :64 traps <750) | 800 cp.async pipeline; 750 register staging; <750 trap | device CC gate, cc < 70 rejected (:2483) | **A for ≥75 images** (750 image on sm_80+ = register staging, correct); stale <75 image → trap (cross-build only; arch fix prevents <75 images on 75+ cards) | attr ✓ | A |
| `prompt_attn_i8v3_kernel` qsa_prompt_attn.cu:1222 (imma16832 :1164 traps <800) | ≥800 INT8 v3; <800 trap | opt-in `SAGUARO_PROMPT_ATTN_IMMA=1`, device cc ≥8 && !turing (:2542) | **B on base**; **fixed-on-branch** (guard at :2553-2555 — **H-1** at that branch's review: not HIP-guarded; since HIP-guarded there by `128974084`) | attr ✓ | B (base) / fixed |
| `gr_upmix` prefill/kernels.cu:2544 (body ≥800, **empty below** → silent garbage) | ≥800; <800 empty | `gr_upmix` :2565 device major ≥8 | **B on base**; **fixed-on-branch** | static ~40 KB | B (base) / fixed |
| `expert_kernel` (MoE) prefill/moe_fused.cu:229 (800/750 tiers) | 800/750 | host checks `fa.ptxVersion ≥ (cc≥80 ? 80 : 75)` (:655) + 56.25 KB GU opt-in + occupancy | **C** ✓ | attr ✓ | C |
| `native_kernel` (MoE IQ) prefill/moe_fused_iq.cu:159 (800/750 tiers, `ASTAGES_DEV`) | 800/750 | host checks `fa.ptxVersion ≥ 75` (:1220) + device major ≥8 (or Turing opt-in) | **C-ish** ✓ (stale 75 image runs the real 750 tier; host passes 4-stage smem but the 750 path uses 2 — wasteful, correct) | attr ✓ | C |
| `gdn_rec_kh_kernel` prefill/kernels.cu:758 (`STRATA_GDN_CP_ASYNC` ≥800, plain copy below — real fallback) | 800/750 | `gdn_keyhead_ok` :861 device ≥8 or sm75 opt-in + occupancy | **A** ✓ | attr ✓ | A |
| `gr_down_multi`/`gr_down_staged` fused_gr.cu:313/979 (`cp_async16` :931 ≥800, float4 copy below) | 800/750 | per-device | **A** ✓ | multi 80 KB dyn, opt-in-capped + attr :1086-1118 ✓; staged ~10 KB/token + attr past 48 KB :1120-1134 | A |
| `qsa_attend_kernel` qsa.cu:676 | opt-in per device, runtime limit checked | ✓ | attr ✓ | C |
| `sampler_greedy_cluster_kernel` sampler.cu:219 (traps <900) | ≥900 | device ≥9 + `ptxVersion ≥ 90` + `binaryVersion ≥ 90` (:1221) + occupancy | **C** ✓ | — | C |
| verify PDL `gpu_stamp_kernel` verify_kernels.cu:1661 (host gate :1731) | ≥900 | device ≥9 + ptx/binary ≥90 (:1733, :1761) + env | **C** ✓ | — | C |
| `score_kernel` (native_qsa_score) :57 (800 ldmatrix/mma, <800 F32) | both real | test-only path | **A** ✓ | — | A |
| `gemm_iq_f16_grouped`/`w2` iq_kernels.cu:6176/6392 (wmma ≥700, empty on Pascal pass) | ≥700; <700 empty | device major ≥7 + opt-in 83 KB/device | B for <70 images (cross-build only); sm_86: 83 < 99 ✓ | attr ✓ | B (edge) |
| W4A4 probe prefill/mmq_nvfp4_w4a4.cu:39 | probe kernel at runtime | probe + fallback to W4A8 | **C** ✓ | — | C |
| MMQ int8 (fetched `ggml-cuda/mmq.cuh` @ pin) | upstream | gated by qfn `dev_info`/ptxVersion where applicable | compiled as `strata_mmq` (§6); upstream sources, not re-audited line-by-line | — | note |
| `block_scores_wmma_kernel` (HIP gfx12) | AMD only | not an NVIDIA path | — | — | n/a |

### 3.2 maya / saguaro-glm (src/kernels/cuda + src/core + src/program)

The plan says "src/glm"; no such directory exists — treated as the top-level engine (see §9 open question 1).

| Path (file:line) | Device passes | Host selection | (a) | (b)/(c) | Verdict |
|---|---|---|---|---|---|
| `mla_attn_mma_kernel` glm_batch.cu:1499 (mma.sync m16n8k16 ≥800 :1489, **no-op below**) | ≥800; <800 no-op | `tc_ok==3`, device major ≥8 + `fits()` opt-in | B (silent) | 71.5 KB dyn + attr ✓; sm_86: 71.5 < 99 ✓ | B |
| `mla_attn_tc`/`tc2`/`tc_reg`/`v70` glm_batch.cu (wmma ≥700 / m8n8k4 ≥700, no-op on Pascal pass) | 700-799 / ≥800 | `tc_ok` 1/2, `v70_ok` major==7 | A within tier | tc 91 KB fits sm_86 (99) ✓; tc_reg 58 KB < 64 (T4) ✓ | OK |
| `dsa_score_tc_kernel` glm_batch.cu:2461 (wmma ≥700, empty on Pascal pass) | ≥700 | device major ≥7 + opt-in | B for <70 images | 51 KB + attr ✓ | B (edge) |
| `index_score_wmma_kernel` glmd_batch.cu:341 (wmma ≥700, trap on Pascal pass :347) | ≥700; <700 trap | `sw_attr_ok` :1658: opt-in ≥ 80.5 KB + attr + `cudaFuncGetAttributes` + static+dyn ≤ optin | B for <70 images (trap); sm_86: 80.5 < 99 ✓ | attr ✓ | B (edge) |
| `mvc_mma_q8_0`/`q4_K` glm_fast.cu:1674/1760 (body ≥800, **empty below** → approx GEMV, stale output) | ≥800; <800 empty | `mma_arch` :1926 / `mma_ok` :1945, device major ≥8 | B (silent) | 43 KB class | B |
| `mla_split_mma_kernel` glm_fast.cu:3534 (body ≥800, **empty below**) | ≥800; <800 empty | `mla_mma_on` :6563, device major ≥8 + opt-in `MLA_MMA_SMEM` 43 KB | B (silent) | attr ✓ | B |
| DSA indexer single-call (glm_dsa_indexer.cuh, `mma16816` :620 traps <800 :622) | ≥800; <800 trap | cap device major ≥8; opt-in `SAGUARO_GLM_DSA_INDEXER` | B (trap) | — | B |
| pdsa score/select (glm_prompt_dsa.cuh: `cp_async16` :91, mma/ldmatrix trap <800 :118-127) | ≥800; <800 trap | `device_ok()` glm_prompt_dsa_engine.cuh:21: device major ≥8 + opt-in ≥ 149 KB → **auto-disabled with message on sm_86/89/120** (149 > 99); enabled on sm_80/90 | B (trap) on sm_80/90 with stale image; guarded off on sm_86/89 | 149 KB | B (guarded off) |
| `q4k_mv_kernel` glm_dense_mv.cuh:142 (cp.async, trap :144 <800) | ≥800; <800 trap | cap device major ≥8 (:391) + opt-in gate + message `launch_t` :333-352 (144-160 KB) → **auto-disabled on sm_86/89/120**; enabled sm_80/90 | B (trap) on sm_80/90 with stale image; guarded off on sm_86/89 | 144-160 KB | B (guarded off) |
| exl3 `tc::mma16816` exl3.cu:1663 (**no-op below 800**) | ≥800; <800 no-op | `mma_supported()` :3587, device major ≥8 | B (silent) | — | B |
| exl3 decode `mv_kernel`/`moe_gate_up`/`moe_down`/`win_gu`/`win_down` exl3.cu:803/995/1032/1116/1160 (`EXL3_TC` ≥800 vs `dot4_acc` F32 **same body**) | ≥800 TC; <800 CUDA cores | `use_legacy()` :2989 major < 8 → v1.1.8 legacy kernels | **A** ✓ | — | A |
| exl3 `EXL3_WM70` wmma tier (700-799) | 70/75 | `wmma_now` major == 7 | ✓ | — | OK |
| `gemm_iq_f16_grouped` src/kernels/cuda/iq_kernels.cu:1060 (wmma ≥700, empty Pascal pass) | ≥700 | cap device major ≥7 + opt-in 83 KB | B for <70 images; sm_86 ✓ | attr ✓ | B (edge) |
| doorbell/wait/elementwise <700 fallbacks | Pascal tier | ✓ | — | — | OK |

### 3.3 src/ds4

| Path (file:line) | Device passes | Host selection | (a) | (b)/(c) | Verdict |
|---|---|---|---|---|---|
| `index_score_tc_kernel` ds4_kernels.cu:1101 (mma m16n8k32 ≥800 / 4× m8n8k16 ≥750 / trap <750 :1375) | ≥800 / 750 / trap | device ≥8 (or is75 opt-in) + per-QT attr + occupancy; opt-in `SAGUARO_DS4_INDEX_TC` | B (trap) for <750 images; real 800 tier on sm_86 with correct image | 25-50 KB (QT6 opt-in 50 KB) + attr ✓ | B (edge) |
| `sparse_attn_mma_kernel` :2416 (BF16 mma+ldmatrix ≥800, **no-op below**) | ≥800; <800 no-op | `attn_mma_now` :5090, device major ≥8 | B (silent) | ~25.5 KB static ✓ | B |
| `sparse_attn_v7_kernel` :4549 (wmma ≥700, trap <700) | 700-749 | `attn_v7_now` :5020, major==7 + opt-in | ✓ (Volta-only) | 93 KB opt-in; sm_70 has 96 KB ✓ | OK |
| `sparse_attn_v7t4_kernel` :4783 (wmma ≥700, trap) | 750 | `:5044` major==7 + opt-in | ✓ (T4-only) | 58 KB; `static_assert ≤ 64 KB` ✓ | OK |
| `set_tc_kernel` ds4_iq.cu:1234 / `mx_set_tc_kernel` ds4_gguf.cu:1009 (wmma ≥700, trap <700 :1013/:1240) | ≥700; <700 trap | `tc_ok()` ds4_iq.cu:1573, ds4_gguf.cu:1384 (device major ≥7 :1401) | B for <70 images (trap) | static tiles ~15 KB ✓ | B (edge) |
| PDL `pdl_on()` ds4_kernels.cu:3937 (device-side `pdl_wait`/`pdl_trigger` ds4_pdl.cuh:19/:24, ≥900, no-op below) | ≥900 | device major ≥9 | cross-image safe: no trigger → dependent launch waits for completion ✓ | — | OK |
| markov/wait_seq/helper_take/pcie nanosleep guards | ≥700 | ✓ | — | — | OK |

### 3.4 src/ik2

| Path (file:line) | Device passes | Host selection | (a) | (b)/(c) | Verdict |
|---|---|---|---|---|---|
| `attn_flash_f16_kernel` ik2_kernels.cu:1366 (mma16816 800/750 tiers, traps <750 :1107/:1110/:1114; cp_async traps <750 :1116/:1117) | ≥800 / 750 / trap | `need_class(75)` :7947 + per-device attr | B (trap) for <750 images | kFaSmem 86 KB (sm_80+ opt-in attr :7957) / kFaSmem75 52 KB / Tv,Tu 64 KB; sm_86: 86 < 99 ✓, 1 CTA/SM (kFaNW comment aware) | B (edge) |
| WG variant (`wgmma` :1274-1320, traps without `__CUDA_ARCH_FEAT_SM90_ALL`) | 90a | `fa_wgmma()` :7918, device `major == 9` **only** | **B, not fixable by a version check** — host API cannot distinguish sm_90 from sm_90a; a Hopper build without 90a run on Hopper traps. Needs a probe kernel (pattern: `w4a4_probe_kernel`) | — | B |
| expert tiers `arch_class()` :7748 (scalar 60 / mma884 70 / TC 75+; mma884 traps <700 :1135) | 60/70/75/80 | device CC → class gate :7798 | B for <700 images (trap) | — | B (edge) |
| fp8 KV (`f32_to_e4m3fn` ≥890 intrinsic, bit-manipulation fallback below) | 890 / software | opt-in `SAGUARO_IK2_KV=fp8` | **A** ✓ (works sm_80-88 via software conversion) | — | A |
| Pascal kernels ik2_pascal.cu (`IK2P_STUB` traps on sm_70+ passes) | 60 | `pascal_gpu` device major==6 && class==60 | reverse guard ✓ (never launched on 70+) | — | OK |
| draft head `q8_tile` (ik2_draft.cu `set_head_q8` :1166: `head_tiles = major ≥ 8` :1174, Turing 7.5 opt-in; q8_tile mma16816 traps <750) | ≥800 / 750 / trap | device CC | B (trap) for <750 images | — | B (edge) |
| attn_probs etc. | plain | ✓ | — | — | OK |

### 3.5 src/ling

| Path (file:line) | Device passes | Host selection | (a) | (b)/(c) | Verdict |
|---|---|---|---|---|---|
| `mla_dec_wmma_kernel` ling_kernels.cu:1376 (wmma ≥700, **empty below** :1628) | ≥700; <700 empty | `mla_dec_wmma_tile_ok` :1986: cc ≥8 (tile 32) / cc ≥7 (tile 16) + opt-in + attr; falls back to `glmd::mla_dec` F32 | B (silent) for <700 images | 82.5 KB opt-in; sm_86: 82.5 < 99 ✓ | B |
| `mla_dec_wmma_hg_kernel` :1649 (same pattern) | ≥700 | `mla_dec_hg_ok` :2030 + 60 KB opt-in | B (silent) | 60 KB ✓ | B |
| `glmd_batch`/`glmd_dec` (compiled into ling) | — | same as §3.2 rows 4 | — | — | see 3.2 |
| tp_wait nanosleep :2891 | ≥700 | ✓ | — | — | OK |

### 3.6 src/hy4

| Path (file:line) | Device passes | Host selection | (a) | (b)/(c) | Verdict |
|---|---|---|---|---|---|
| `attn_tc_kernel` hy4_kernels.cu:1525 (wmma ≥700, trap <700 :1530) | ≥700; <700 trap | `attn_tc_on` :3475, device major ≥7 + opt-in `SAGUARO_HY4_ATTN_TC` | B for <70 images (trap); sm_86 fine with correct image | 57 KB opt-in ✓ | B (edge) |
| `attn_flash_kernel` :1683 (wmma ≥700, trap) | ≥700 | device major ≥7 + opt-in `SAGUARO_HY4_ATTN_FLASH` | B for <70 images | 85 KB opt-in; sm_86: 85 < 99 ✓ | B (edge) |
| ds4_iq copy (set_tc wmma ≥700, trap <700) | ≥700 | `tc_ok` major ≥7 | B for <70 images | ✓ | B (edge) |
| nanosleep :4178 | ≥700 | ✓ | — | — | OK |

### 3.7 src/mm3

| Path (file:line) | Device passes | Host selection | (a) | (b)/(c) | Verdict |
|---|---|---|---|---|---|
| `block_gemv` EXL3_TC/EXL3_WM70 mm3_exl3.cu:304/314 (TC ≥800, WMMA 700-799, F32 same body; `MM3_EXL3_V100_FMA` forces FMA) | 800/700/F32 | tier gates | **A** ✓ | — | A |
| `tc::gemm`/`gate_up` :1258+ (`tc::mma16816` **no-op below 800**) | ≥800; <800 no-op | `mma_supported()` :2653 (+ cache :2433), device major ≥8 | B (silent) | — | B |
| wait_flag/nanosleep guards | ≥700 | ✓ | — | — | OK |
| build arch | — | `_mm3_archs` ≥ 70 (CMakeLists.txt:1177-1193) | ✓ | — | OK |

### 3.8 src/prefill (top-level) + src/core + src/program

- `moe_fused_rdna4.cu` — HIP-only (gfx12); its `__CUDA_ARCH__ ≥ 800` gate is hipcc syntax. Not an NVIDIA path.
- `kernels.cu` / `gemm.cu` (maya_prefill) — no arch markers; plain kernels. ✓
- `src/core`, `src/program` — no device-arch-gated kernels found in the sweep (host + launch logic only). ✓

## 4. Criterion (c) — smem/regs vs sm_86 (99 KB usable dynamic) / sm_89

Every >48 KB dynamic-smem site was checked against the running arch's limit:

| Kernel | Dynamic smem | sm_86/89 (99 KB) | Guard |
|---|---|---|---|
| qfn `block_scores_tc_kernel` | 48.75 KB | ✓ | `cudaFuncSetAttribute` qsa_select.cu:2237 |
| qfn `expert_kernel` (GU) | 56.25 KB | ✓ | opt-in + attr (moe_fused.cu:655 area) |
| qfn `gr_down_multi_kernel` | 80 KB | ✓ | opt-in-capped + attr (fused_gr.cu:1075-1160) |
| qfn `qsa_attend_kernel` | f(max_ids) | ✓ | opt-in per device, runtime limit checked (qsa.cu:676) |
| qfn `gemm_iq_f16_grouped` | 83 KB | ✓ | opt-in per shape (iq_kernels.cu:6516 area) |
| maya `mla_attn_mma_kernel` | 71.5 KB | ✓ | `fits()` + attr |
| maya `index_score_wmma_kernel` | 80.5 KB | ✓ | `sw_attr_ok` + attr |
| maya pdsa score/select | 149 KB | ✗ → **auto-disabled** on sm_86/89/120 with a message | opt-in ≥ 149 KB gate |
| maya `q4k_mv_kernel` | 144-160 KB | ✗ → **auto-disabled** on sm_86/89/120 with a message | opt-in gate + message `launch_t` (glm_dense_mv.cuh:333-352; :391 is the major≥8 gate) |
| ds4 `index_score_tc_kernel` | 25-50 KB | ✓ | per-QT attr + occupancy |
| ds4 `sparse_attn_v7` / `v7t4` | 93 / 58 KB | Volta/T4-only (sm_70: 96 KB, T4: 64 KB + `static_assert`) | opt-in + attr |
| ik2 `attn_flash_f16` | 86 KB (kFaSmem) / 52 KB (kFaSmem75) / 64 KB (Tv,Tu) | ✓ | per-device attr (ik2_kernels.cu:7957) |
| ling `mla_dec_wmma` / `_hg` | 82.5 / 60 KB | ✓ | opt-in + attr |
| hy4 `attn_tc` / `attn_flash` | 57 / 85 KB | ✓ | opt-in + attr |
| qfn `q8g_kernel` (native_mmvq.cu) | capped 48 KB (`Q8G_MAX_SMEM` :2968, checked :3041) | ✓ | no attr needed |
| qfn `s2_gemv_fast` | 8 KB (`MAX_SHARED_HALVES`=4096 halves :41) | ✓ | n/a |
| qfn `router_top10` | n_expert×12 B + pad (few KB) | ✓ | n/a |
| qfn `s_gemv_split` | threads×4 B | ✓ | n/a |

No kernel on an sm_86/89-selected path exceeds the 99 KB dynamic limit except pdsa (149 KB) and q4k_mv (144-160 KB),
both of which are auto-disabled on sm_86/89/120 by their opt-in gates before launch. Registers: no launch-configuration
errors from ptxas in any of the 202 compiled files (§6); the per-arch register-pressure notes in the source (e.g.
exl3 `kMinBlocksMv` comment) are consistent with the `__launch_bounds__` used. A `-Xptxas -v` resource report for the
top-pressure kernels is available on request (not part of the plan's compile step).

## 5. Criterion (d) — cp.async / ldmatrix alignment

All `cp.async` (4/8/16 B) and `ldmatrix` sites checked:

- Shared-memory destinations are 16-B aligned by construction: `__align__(16/32/1024)` declarations, or row pads that
  are multiples of 16 B — ik2 `kFaLd` 136 halves = 272 B; maya `MT_LD` 520 halves = 1040 B; glm_dsa_indexer `kKRow`
  272 B; `kMlaKs` 584 halves = 1168 B; maya/mm3 `AP` 136 halves (exl3.cu:1661 / mm3_exl3.cu:1258 — no AP constant
  in qfn's qsa_prompt_attn.cu); maya `MLA_ROW` 520 halves.
- Global sources are 16-B-multiple strides off 256-B-aligned bases (cudaMalloc / GGUF-aligned).
- `cp_async16` wrappers trap on <800 device passes where the instruction is unavailable, and every such wrapper's
  caller is either itself ≥800-gated or uses a non-cp.async pipeline on older passes (qfn `launch_i8`'s `Smem2T`).

**No misalignment found.**

## 6. Compile results (compile-only; no GPU used)

Flags per CMake: `-O3 -DNDEBUG -std=c++20 --generate-code=arch=compute_XX,code=[compute_XX,sm_XX]`
(`CUDA_ARCHITECTURES=86` / `89`; verified the emitted `--generate-code` in a scratch configure). Object rules driven
via `make -f CMakeFiles/<t>.dir/build.make --output-sync=line -j 20` (`scratch/compile_engines.py`); full logs in
`scratch/compile-<tag>[-target].out`. Test/bench/parity targets excluded per plan.

### Top-level engine (scratch/b-sm86, scratch/b-sm89)

| Target | .cu files | sm_86 | sm_89 |
|---|---|---|---|
| maya_kernels | 37 | rc=0, 24 warn, 0 err | rc=0, 24/0 |
| maya_engine | 9 | rc=0, 3/0 | rc=0, 3/0 |
| maya_core | 2 | rc=0, 0/0 | rc=0, 0/0 |
| maya_prefill | 2 | rc=0, 0/0 | rc=0, 0/0 |
| maya_mmq | 20 | rc=0, 0/0 | rc=0, 0/0 |
| ik2_kernels | 3 | rc=0, 3/0 | rc=0, 4/0 |
| saguaro-ik2 | 2 | rc=0, 6/0 | rc=0, 6/0 |
| maya-ds4 | 7 | rc=0, 2/0 | rc=0, 2/0 |
| maya-hy4 | 5 | rc=0, **14 warn**, 0 err | rc=0, **14 warn**, 0 err |
| saguaro-ling | 10 | rc=0, 5/0 | rc=0, 5/0 |
| maya-mm3 | 10 | rc=0, 19/0 | rc=0, 19/0 |
| **total** | **107** | **0 errors, 76 warn** | **0 errors, 77 warn** |

(maya_core's sm_86 log records 1 of its 2 builds — `device.cu.o` was up-to-date from an earlier run and the harness
truncates each `.out` per run; both objects exist under `scratch/b-sm86`/`scratch/b-sm89` with the recorded flags,
so the "2 files" count is artifact-backed. INFO-1 of the review, noted for completeness only.)

0 errors everywhere (rc=0 on every target/arch, re-verified with `\berror\b` over every log). The one gcc-format
line (`src/hy4/hy4_model.cu:8773: warning: control reaches end of non-void function [-Wreturn-type]`) is one of
maya-hy4's 14 diagnostics — its device-side twin (#940-D, same site, ×2) sits in the same logs. Full inventory,
cause and triage: §6.1.

### engines/qfn (scratch/qfn-sm86, scratch/qfn-sm89; `-DSAGUARO_GGML_DIR=scratch/llamacpp` @ pin 3cf03257)

| Target | .cu files | sm_86 | sm_89 |
|---|---|---|---|
| strata_kernels | 59 | rc=0, 232 warn, 0 err | rc=0, 232/0 |
| strata_core | 2 | rc=0, 0/0 | rc=0, 0/0 |
| strata_engine | 1 | rc=0, 4/0 | rc=0, 4/0 |
| strata_kq | 6 | rc=0, 0/0 | rc=0, 0/0 |
| strata_mmq | 21 | rc=0, 4/0 | rc=0, 4/0 |
| strata_mmq_w4a4 | 1 | rc=0, 0/0 | rc=0, 0/0 |
| strata_prefill | 5 | rc=0, 0/0 | rc=0, 0/0 |
| **total** | **95** | **0 errors, 240 warn** | **0 errors, 240 warn** |

### 6.1 Warning inventory (amended per REVIEW-RESULT HIGH-1)

The original §6 read "0 warn" nearly everywhere (only maya-hy4 showed "1 warn"), yet 11 of the 18 targets carry
diagnostics in both arches. Cause: a harness bug — `scratch/compile_engines.py:41` counted only `warning:` (the gcc
format) and was blind to nvcc's `warning #NNN-D:` diagnostics, so every per-target summary line read
`warning_lines=0` and the table above inherited that. The counts
here are recounted directly from the logs (Remark lines excluded); the harness regex is fixed in `scratch/`
(gitignored, so the fix itself is not a commit) and verified against these logs: 76/77 top-level + 240/240 qfn.
The error side was always right: rc=0 and 0 errors on every target/arch.

Per-arch totals: **316 (sm_86) / 317 (sm_89)** diagnostic lines across the 202 files. Classes (identical per arch
unless noted):

| Class | Count | Sites |
|---|---|---|
| #128-D loop is not reachable | 215 | qfn strata_kernels 207: native_mmvq.cu:1259 ×147, native_bf16.cu:206 ×32, iq_kernels.cu:5583 ×10 / :4140 ×4 / :4059 ×4 / :3922 ×2 / :3811 ×2, qsa_decode_attn.cu:561 ×2 / :127 ×2, dflash2.cu:313 ×2; maya-mm3 8: mm3_kernels.cu:1061 ×4 / :1210 ×4 |
| #177-D declared but never referenced | 65 (sm_86) / 66 (sm_89) | maya_kernels 22 (exl3.cu:2175 ×11 + 10 singles); maya_engine 1 (glm_fast_path.cu:10737); ik2_kernels 3/4 — the sm_89 extra is ik2_kernels.cu:79 `float_to_bits`, arch-dependent: the fp8 software fallback is unused on the ≥890 pass where the intrinsic is used, consistent with §3.4's fp8 row; saguaro-ik2 6 (ik2_main.cu); maya-ds4 2 (ds4_kernels.cu:4559/:4793); maya-hy4 5 (hy4_kernels.cu:1326 ×2 / :2942 ×2, hy4_model.cu:8845); saguaro-ling 4 (hy4_kernels.cu — ling compiles that shared source); maya-mm3 1 (mm3_exl3.cu:2448); strata_kernels 17; strata_mmq 4 (moe_fused_iq.cu:109/1328/1336/1339) |
| #549-D used before its value is set | 4 | glm_fast_path.cu:5845 ×2 (maya_engine), glm_fast.cu:6809 ×2 (maya_kernels) — triage below |
| #3012-D deprecated volatile destination | 12 | mm3_os.hpp:168 (maya-mm3 ×8, maya-hy4 ×4) |
| #550-D set but never used | 5 | hy4_vision.cu:454, hy4_kernels.cu:754 (maya-hy4 ×2; the latter also in saguaro-ling ×1); qsa_select.cu:2370, dflash2.cu:522 (qfn ×2) |
| #940-D missing return statement | 2 | hy4_model.cu:8773 — the device-side twin of the one gcc line |
| #611-D partial virtual override | 4 | expert_source.hpp:759/:1393 ×2 each (`prefetch` only partially overridden in FileExpertSource / ArenaExpertSource) |
| #225-D format string ends before argument | 2 | mm3_tp.cu:1312 — triage below |
| #63-D shift count is too large | 1 | qsa_select.cu:2413 — triage below |
| #20199-D unrecognized #pragma in device code | 3 | iq_kernels.cu:3939 ×2, verify_kernels.cu:330 |
| #20058-D #pragma unroll must precede a loop | 2 | iq_kernels.cu:5198 |
| gcc -Wreturn-type | 1 | hy4_model.cu:8773 |

Every class is benign: unused code, dead loops / dead branches at some template instantiations, a deprecated
volatile, pragma placement, partial virtual overrides, conservative lambda dataflow, and a debug format string.
None is on an sm_80+ path-selection decision; none changes an A/B/C verdict or the fix list. (The review's
approximate totals ~317/~318 differ by one from the exact recount: its maya-hy4 breakdown counted 6×#177-D where
the logs carry 5.)

Triage (per the review's HIGH-1 item 4):

- **qsa_select.cu:2413 (#63-D)** — confirmed in-bounds on every live path. `topk_split_hist_kernel` is instantiated
  only for P ∈ {0,1,2,3} (:2597-2600); the shift `24 - 8*(P-1)` is 16/8/0 for P ≥ 1, and the `if (P > 0)` guard
  excludes P=0 at runtime. The diagnostic fires only on the dead P=0 instantiation, where the constant folds to 32.
  No code change owed.
- **#128-D clusters** — confirmed dead-instantiation shapes, not path issues: native_mmvq.cu:1259 is the
  `for (l = 0; l < NW - 1; ...)` partials loop, dead at NW=1 (×147 across instantiations); native_bf16.cu:206
  likewise; qsa_decode_attn.cu:127 is the `reduce12_gfx906` body after `if constexpr (G == 8) return` (dead at
  G==8); mm3_kernels.cu:1061/1210 are `for (h = wp; h < kG; h += 4)` unreachable where wp ≥ kG is provable.
- **glm_fast_path.cu:5845 (#549-D, `w_rq`)** — confirmed conservative: `w_rq` is a stack array read inside the
  `win_flush` lambda under `w_n > 0`; the only write (:6227) precedes every call at runtime (`w_n` is incremented
  only after the write), so the compiler cannot prove the element is set across the lambda capture. Host-side
  request plumbing, no device-path impact. Same class: glm_fast.cu:6809 (`prof_h`, a static whose initializing
  lambda registers the atexit callback that reads it — the callback runs after initialization).
- **mm3_tp.cu:1312 (#225-D)** — confirmed: the VRAM debug dump's `snprintf` has 20 format specifiers and 21
  arguments; the trailing `(size_t) 0` is extra and ignored (defined behavior for a variadic function). Cosmetic:
  the fields from `tp=` on print shifted (a dropped `prompt=` specifier left its argument behind). Debug line
  only; no safety or path impact.

## 7. Fix list (recommended; nothing committed, and why)

**Why nothing is committed:** (1) the shipped flow builds every engine for the card's own arch, so the whole B class
is cross-build-only exposure, not a live defect; (2) qfn's one live crash site (`_qfn_archs 75` + the three
device-CC-gated kernels) is already fixed on `saguaro/q1-qsa-tc-sm86`, whose review was FIX-FIRST on H-1 — since
closed on that branch by FIX-REPORT `128974084` — merging it is the manager's call, not a drive-by from this
worktree; (3) the same review explicitly deferred the "src/ engine guard" decision ("their >= 800-gated kernels are
listed for the cross-build scenario, but not guarded"); (4) host-gate changes cannot be GPU-verified here (no sm_80+
card on this machine).

In priority order:

1. **[qfn, on branch `saguaro/q1-qsa-tc-sm86`] Resolve H-1**: guard `engines/qfn/include/strata/core/image_arch.hpp`
   and the `qsa_prompt_attn.cu:2553-2555` guard with `#ifndef __HIP__`, or add `cudaFuncAttributes`/
   `cudaFuncGetAttributes` to `include/maya/hip_compat/cuda_runtime.h`. (Blocker for that branch's merge — **closed
   on the branch** by FIX-REPORT `128974084`: the guard is HIP-guarded with `#if !defined(__HIPCC__)`, the house
   shape. Listed for the record; no manager action.)
2. **[qfn, M-1]** Clamp or reject `CUDA_ARCHITECTURES=all`/`all-major` for qfn — on the post-fix
   `saguaro/q1-qsa-tc-sm86` branch they reach `set(_qfn_archs ...)` verbatim (on this base they are non-numeric →
   `_qfn_new` ON → no override → qfn builds for 75 — the same bug class, a different trigger). (**Closed on the
   branch** by `128974084`: all/all-major expand to the compiler's list before the qfn arch filter, as the ik2/ling
   filters do.)
3. **[qfn, M-2]** Add a committed regression test for the `_qfn_archs` fix (the review notes none exists).
   (**Closed on the branch** by `128974084`: `tools/test_qfn_cmake.py`'s `QfnArchList` runs the real block under
   `cmake -P` over the review's matrix.)
4. **[ik2]** `fa_wgmma()` (ik2_kernels.cu:7918): a host version check cannot distinguish sm_90 from sm_90a. Either
   add a probe kernel (pattern: `w4a4_probe_kernel`, mmq_nvfp4_w4a4.cu:39) or restrict the wgmma build to a 90a-only
   arch list so the image itself proves the feature.
5. **[maya/ds4/ling/hy4/mm3, only if the manager wants cross-build safety]** Image belt for the B-class sites:
   alongside each existing device-CC gate, check `cudaFuncGetAttributes(kernel).ptxVersion` against the kernel's
   minimum (`>= 80` for the mma/cp.async/ldmatrix sites, `>= 70` for the wmma sites) and fall through to the existing
   fallback otherwise. Sites, in descending silence-risk: `mla_attn_mma_kernel`, `mvc_mma_q8_0`/`q4_K`,
   `mla_split_mma_kernel`, exl3 `tc::`, mm3 `tc::`, `sparse_attn_mma_kernel`, `mla_dec_wmma(+hg)`, `dsa_score_tc`,
   `index_score_wmma`, `gemm_iq_f16_grouped`, `set_tc`/`mx_set_tc` (silent/no-op/empty); and the trap sites
   `index_score_tc_kernel`, `attn_flash_f16`, draft `q8_tile`, expert tiers, pdsa, `q4k_mv`, DSA indexer (trap —
    note pdsa/q4k_mv are already auto-disabled on sm_86/89/120 by their 149/144-160 KB opt-in caps). The C-class
    pattern to copy: `qsa_block_topk_cluster` (qsa_select.cu:2307) and `expert_kernel` (moe_fused.cu:655).
    Note (review INFO-3): land §6.1's warning triage with or before this pass — the sites' files carry the
    inventoried diagnostics (mm3_exl3.cu's #177-D; mm3_kernels.cu's #128-D ×8; qfn's iq_kernels.cu — home of
    `gemm_iq_f16_grouped` in both trees — carries the #128-D/#177-D/#20199-D/#20058-D clusters, and native_mmvq.cu's
    #128-D ×147 if the belt extends to qfn's native paths).
6. **[docs]** CHANGELOG note: engines build for the card's own arch (qfn included, post-fix); moving a build image
   across arch generations is unsupported until item 5 lands.

## 8. GPU tests left to the manager (none run here — no GPU work permitted)

1. On an sm_86 card (3060/3070/3080/3090/A6000): with qfn built for 86, run the qsa/glm/ds4/ik2/ling/hy4/mm3 parity
   suites; confirm `block_scores_tc`, prompt-attn i8/i8v3 and `gr_upmix` take the TC paths (not fallbacks) and match
   CPU references.
2. Same on an sm_89 card (4090/L40/4090D).
3. Optional cross-build exposure test (unsupported flow, documents the B class): build on an sm_75 machine, run the
   image on an sm_86 card → pre-fix, B-class sites trap or return garbage; post-item-5, they fall back cleanly.
4. engines/qfn wave32 HIP build — H-1 is closed on `saguaro/q1-qsa-tc-sm86` (`128974084`); carry this from that
   branch's own post-fix list, not from this report.

## 9. Open questions

1. The plan says "src/glm"; no such directory exists. Treated as the top-level maya/saguaro-glm engine
   (`src/kernels/cuda` + `src/core` + `src/program`) — **confirmed** (review): src/ = artifact core ds4 hy4 ik2
   kernels ling metal mm3 platform prefill program spec strata_fmt; the treatment matches the plan's intent; and
   beyond the swept directories there is no sm_80+ path-selection code the table missed — no cp.async / mma.sync /
   ldmatrix / wgmma anywhere in src/platform, src/spec, src/artifact, src/metal, engines/qfn/metal, bench or tests,
   and the only `__CUDA_ARCH__` hits outside the sweep are the device-compile checks at
   src/strata_fmt/sf_codecs.h:80/87 (no arch tier).
2. Status of `saguaro/q1-qsa-tc-sm86`'s H-1/M-1/M-2 — **closed**: that branch's FIX-REPORT (`128974084`) closed all
   three (H-1: the i8v3 image guard HIP-guarded with `#if !defined(__HIPCC__)`; M-1: all/all-major expand to the
   compiler's list before the qfn arch filter; M-2: the `tools/test_qfn_cmake.py` `QfnArchList` regression test), and
   `release/1.3.5` contains them. This audit neither merges nor modifies that branch; its base predates the fixes
   (the H-1 premise in §0 is true on this tree).
3. `fa.ptxVersion`/`binaryVersion` encodings were not observed on a real sm_80+ card here (this machine has T4 sm_75 /
   P40 sm_61 / AMD / Metal only). The C-class gates assume the CUDA-documented encoding (image arch = version number);
   worth one print on real hardware.
4. The fetched llama.cpp MMQ sources (pin `3cf03257`) are audited as compiled units only; upstream int8 WMMA/mma paths
   are gated by qfn's `dev_info`/ptxVersion where qfn controls the launch.
5. `moe_fused_iq` passes 4-stage smem on sm_80+ devices while a stale 75-image device path uses 2 stages — wasteful
   but correct; fold into item 5 if the manager wants the belt-and-braces pass.

## 10. Tests run

Compile-only per the plan: 107 top-level + 95 qfn `.cu` files for sm_86 and sm_89 via nvcc 13.1 (§6). No GPU binaries
built or run; no parity/test modules executed (the plan names none).