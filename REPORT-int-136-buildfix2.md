# REPORT-int-136-buildfix2 - two more 1.3.6 build breaks: the CUDA 12.0 kernel-name lookup (DS4) and the gfx1201 dp4a expert tiles (qfn HIP)

Tree: `/data/llm/saguaro-q1-int-136-buildfix2`, branch `saguaro/q1-int-136-buildfix2`. Plan: `./PLAN-int-136-buildfix2.md`
(uncommitted, per the house exclude). Base: `9e2e3db6eb` "Merge saguaro/q1-int-136-buildfix: one ld4u/ld2u for ik2 on
HIP; std::log/std::exp for Paul's GCC" (int-136b + int-136-buildfix). State at this report's commit: HEAD
`127bba4a36` (step 2) on top of `582e6bfdc6` (step 1), with the report commit following. Both plan fixes are in, both
engines build green off CUDA 13.1 sm_75 on this cardless box, and the 12.1+ API audit is run (section 5). No GPU work
of any kind was done, and neither break's own toolkit is on this host (no CUDA 12.x, no ROCm), so the two real
compiles - Paul's CUDA 12.0.140 sm_61 and mortar's gfx1201 HIP - stay the manager's gate (section 6).

## 0. Verdict in one paragraph

Two 1.3.6 build breaks are fixed at the source and verified as far as this box allows. Step 1 (`582e6bfdc6`):
`src/ds4/ds4_model.cu`'s graphs kernel-name lookup called `cudaGetKernel` / `cudaKernel_t` - CUDA 12.3+ names - which
is what killed Paul's CUDA 12.0.140 sm_61 DS4 build; both call sites now sit behind `#if CUDART_VERSION >= 12030` with
a pre-12.3 fallback that reproduces the pre-feature behaviour (anonymous `"?"` kernel names), verified by a standalone
nvcc 13.1 sm_75 compile (rc 0, no diagnostics), a standalone compile of the fallback branch under a faked
`CUDART_VERSION 12000` (`-Wall -Wextra`, rc 0), and the full `maya-ds4` build below. Step 2 (`127bba4a36`):
`engines/qfn/src/kernels/cuda/dp4a_mmq.cu` - new in 1.3.6, the `SAGUARO_MMQ_DP4A` int8 path for the P40's prompt read -
was compiled into the wave32-RDNA HIP build, where its headers' `__forceinline__` / `__nanosleep` / `__dp4a` have no
mapping (strata_mmq links neither `strata_hip_runtime` nor the compat include dir), which is what killed mortar's
gfx1201 build; the file is now excluded from the HIP branch's sources and its only caller's dp4a sites are behind
`#if !defined(GGML_USE_HIP)` - the same guard the file's NVFP4 paths already use - so the path stays out of every HIP
build (it is inert there anyway: the stubs' `active()` is false) and the CUDA build is byte-for-byte the one before,
verified by the full qfn CUDA sm_75 build below. Step 3: both engines build green off CUDA 13.1 sm_75 (section 4a);
sm_61 is a source-level audit, not an nvcc target, because CUDA 13 dropped sm_60/61 (section 4b); the HIP syntax check
cannot run here at all (section 4c); and the tree-wide 12.1+ API grep audit (section 5) finds the DS4 engine clean on
12.0 after step 1, the qfn engine's 12.3/12.5/13.0/13.4 names all guarded, and one unverified name-use to flag in the
GLM engine.

## 1. Base and scope

- The two breaks the plan names, and the two machines that hit them:
  - **Paul** - a Tesla P40 (sm_61) on **CUDA 12.0.140**: the `saguaro-ds4` (DS4 engine) build died on
    `cudaGetKernel` / `cudaKernel_t` in `src/ds4/ds4_model.cu`. CUDA 13.1 (the only toolkit on this host) cannot
    compile sm_61 at all, so the fix is verified by source audit + a standalone sm_75 compile + the fallback branch,
    and the real 12.0.140 sm_61 compile is left to Paul's box (section 6).
  - **mortar** - an AMD gfx1201 (RDNA4) on ROCm: the `saguaro-qfn` (qfn engine) HIP build died in
    `engines/qfn/src/kernels/cuda/dp4a_mmq.cu`. No ROCm is on this host, so the fix is verified by conditional
    tracking + the unchanged CUDA build, and the real gfx1201 HIP compile is left to a ROCm host (section 6).
- Scope is exactly the plan's three steps. Nothing outside `src/ds4/ds4_model.cu`, `engines/qfn/CMakeLists.txt` and
  `engines/qfn/src/prefill/moe_mmq.cu` was changed; `engines/qfn/src/kernels/cuda/dp4a_mmq.cu` itself is untouched
  (its `__HIPCC__` stub branch simply becomes unreachable in HIP now that the file is excluded - a cleanup note,
  section 6).

## 2. Step 1 - CUDA 12.0: `cudaGetKernel` / `cudaKernel_t` in ds4_model.cu

- **The break.** `src/ds4/ds4_model.cu`'s graphs path resolves a kernel's name for debug/orphan-node reporting via
  `cudaGetKernel` + `cudaKernel_t` + `cudaGetErrorName`-style lookups. Those names arrived in CUDA 12.3; on Paul's
  CUDA 12.0.140 they are undeclared, so the DS4 engine did not compile.
- **The fix.** Both sites - the `kernel_name` helper (~line 25434) and the orphan-node block (~line 25632) - are now
  wrapped in `#if CUDART_VERSION >= 12030`, with a `#else` that keeps the surrounding code compiling: the helper
  yields an anonymous `"?"` name, the orphan block skips the name capture (`(void) stub;` / empty). The `>= 12030`
  branch is the one CUDA 13.1 compiles; the `#else` is the one CUDA 12.0-12.2 compiles.
- **Why 12030.** The tree's own precedent for this exact API family is `engines/qfn/src/core/verify.cpp:3108`, which
  guards `cudaFuncGetName` with the comment "cudaFuncGetName arrived in CUDA 12.3" - `cudaGetKernel`/`cudaKernel_t`
  are the same kernel-handle/name family, and the plan itself says "12.3+/12.4+". There is no CUDA 12.x toolkit on this
  host to confirm the precise minor, so 12030 is a documented assumption (section 6): if `cudaGetKernel` in fact
  landed a touch later, the guard only ever excludes the name lookup a little more aggressively, never mis-compiles.
- **The fallback is the pre-feature behaviour, not a stub.** `git log -S cudaGetKernel` shows the whole naming path
  arrived with the graphs port (`d2e72e25aa` and neighbours); there was no pre-`cudaGetKernel` name lookup before it.
  So the `#else` branch reproducing anonymous `"?"` names is exactly what the code did before the graphs port added
  naming - the fix degrades to the old behaviour, it does not remove a feature.
- **Files.** `src/ds4/ds4_model.cu` (two guard sites). Commit `582e6bfdc6`.
- **Verified.** (a) Standalone `nvcc 13.1 -arch sm_75 -std=c++20 -DMAYA_VERSION='"1.3.6-dev"' -c src/ds4/ds4_model.cu`
  rc 0, no errors or warnings (the `>= 12030` branch, the one 13.1 takes). (b) The `#else` fallback compiled
  standalone with a faked `CUDART_VERSION 12000` under `-Wall -Wextra`, rc 0 (`scratch/fallback/`). (c) Both guard
  directions checked by preprocessing the verbatim blocks: 0 `cudaGetKernel` refs at `CUDART_VERSION 12000`, 2 at
  `13010`. (d) `tools/check_pre75.py .` passes. (e) The full `maya-ds4` build (section 4a) compiles
  `ds4_model.cu.o` and links `saguaro-ds4` with no error and no warning from this file.

## 3. Step 2 - HIP gfx1201: the dp4a expert tiles stay out of the wave32-RDNA build

- **The break.** `engines/qfn/src/kernels/cuda/dp4a_mmq.cu` (new in 1.3.6, the `SAGUARO_MMQ_DP4A` int8 expert-tile
  path for the P40's prompt read) is compiled into the wave32-RDNA HIP build's `strata_mmq`. Its headers are not
  HIP-clean there: `dp4a_mmq.hpp` -> `dp4a.hpp`'s `strata_spin_pause` uses `__forceinline__` and `__nanosleep`, and
  `dot4` uses `__dp4a` - all of which the `hip_compat` shim maps, but the shim reaches a source only via
  `strata_hip_runtime`'s force-include or the per-source compat include dir, and `strata_mmq` links neither (only its
  `moe_fused*.cu` siblings get the compat dir). `dp4a_mmq.cu` includes `dp4a_mmq.hpp` before any `<cuda_runtime.h>`,
  so on gfx1201 the intrinsics are still missing when `strata_spin_pause` is parsed: "unknown type name
  `__forceinline__`", `__nanosleep` / `__dp4a` undeclared.
- **The fix - exclusion, the plan's stated preference.** The path is the P40's (sm_61) and Pascal-only; on every HIP
  build it is already inert (the file's own `__HIPCC__` stub branch makes `active()` false). So: `dp4a_mmq.cu` comes
  out of the HIP branch's `_strata_mmq_sources` (`engines/qfn/CMakeLists.txt`, the `elseif(SAGUARO_PREFILL_MMQ)`
  wave32-RDNA block - that branch requires `SAGUARO_ENABLE_HIP=ON`, and `SAGUARO_ENABLE_CUDA AND SAGUARO_ENABLE_HIP`
  is a `FATAL_ERROR`, so it is wave32-RDNA-only), and `engines/qfn/src/prefill/moe_mmq.cu`'s dp4a include and its five
  call sites (`supported`, `fits`, `quantize`, `quantize_scatter`, `Context::run`) go behind
  `#if !defined(GGML_USE_HIP)` - the guard the file's NVFP4 paths already use, and defined in exactly the HIP branches
  (wave32 sets it on the `strata_mmq` target; gfx906 on its glob block).
- **Why this is safe on every backend.** CUDA (`if(SAGUARO_ENABLE_CUDA)` branch, `CMakeLists.txt:2272`) still compiles
  `dp4a_mmq.cu` whole, and with `GGML_USE_HIP` undefined every guard in `moe_mmq.cu` is open there - so the CUDA build
  is the one before, unchanged. gfx906 is a functional no-op too: its dp4a calls were already gated on `active() ==
  false`, and `dp4a.hpp` has its own `SAGUARO_HIP_GFX906` gate for the compat shim, so gfx906 was never broken. The
  dp4a header chain pulls in nothing `moe_mmq.cu` needs elsewhere (`pad512` is local to the file; the half helpers come
  from `cuda_fp16.h` via the ggml headers, not from `dp4a_mmq.hpp`).
- **The plan's "every other new-in-1.3.6 .cu the HIP build compiles".** Of the 23 new `engines/qfn/src` `.cu` files,
  `dp4a_mmq.cu` was the only one including the dp4a headers or using their intrinsics. The only other user of a dp4a
  intrinsic in the tree is `gemm_grow_beside_spin_test.cu` (`__nanosleep` in a spin kernel), and it sits inside
  `if(SAGUARO_ENABLE_CUDA AND NOT SAGUARO_HIP_GFX906)` - false in every HIP build, so it is CUDA-only. None of the 23
  holds inline asm or `wmma`.
- **Files.** `engines/qfn/CMakeLists.txt` (HIP-branch source exclusion + comment), `engines/qfn/src/prefill/moe_mmq.cu`
  (six balanced `#if !defined(GGML_USE_HIP)` regions). `dp4a_mmq.cu` itself untouched. Commit `127bba4a36`.
- **Verified.** (a) A conditional-tracking pass over `moe_mmq.cu` (`scratch/verify_dp4a_guards.py`): 0 active dp4a
  lines with `GGML_USE_HIP` defined, 15 with it undefined (the pre-existing set); the file's `#if`-family/`#endif`
  balance is 42/42 with nesting depth 0 at EOF. (b) `tools/check_pre75.py .` (184 sources) and
  `tools/check_hip_compat.py` both pass. (c) The full qfn CUDA sm_75 build (section 4a) compiles `dp4a_mmq.cu.o` and
  `moe_mmq.cu.o` with no error and no warning from either. The real gfx1201 HIP compile is a ROCm-host gate
  (section 6).

## 4. Step 3 - the compile checks

### 4a. CUDA 13.1 sm_75 builds - both engines green

`/opt/llm/saguaro/.venv/bin/python tools/build.py scratch/build-t4` (default backend cuda, default arch 75; nvcc
13.1.115 at `/usr/local/cuda/bin/nvcc`; the tool fetched the llama.cpp source at the pin into
`third_party/llama.cpp` itself). Two targets built:

- **qfn engine** (`--target saguaro-qfn`): ninja 201 steps, `scratch/build-t4/qfn/saguaro-qfn` = 110,931,720 bytes.
  The compilers' output is `build-engine.log` (252 KB) at the tree root, gitignored. **No errors.** 23 `#177-D`
  "declared but never referenced" warnings, every one pre-existing and in files this run did not touch
  (`s2_gemv_quads.cu`, `gdn.cu`, `gr.cu`, ...); none from `moe_mmq.cu` or `dp4a_mmq.cu`. Both step-2 objects built
  clean: `[133/201] strata_mmq.dir/src/kernels/cuda/dp4a_mmq.cu.o`, `[157/201] strata_mmq.dir/src/prefill/moe_mmq.cu.o`.
- **DS4 engine** (`cmake --build scratch/build-t4 --target maya-ds4`): ninja 105 steps, `scratch/build-t4/saguaro-ds4`
  = 58,306,824 bytes. **No errors.** 48 warnings, all pre-existing benign kinds (format-string `%llu`/`%lld`, one
  `glmf_launch_hook` extern-init in `ds4_kernels.cu`); none from `ds4_model.cu`. `[101/105]
  maya-ds4.dir/src/ds4/ds4_model.cu.o` built, `[105/105] Linking CXX executable saguaro-ds4`.

Both logs are under `scratch/` (gitignored): `scratch/build-t4.log`, `scratch/maya-ds4.log`.

### 4b. sm_61 - a source audit, not an nvcc target

CUDA 13 dropped sm_60/sm_61, so there is no sm_61 nvcc build to run here (and no CUDA 12.x toolkit on this host to run
one with). The tree's own sm_61 gate is `tools/check_pre75.py`, which audits that every sm_70+ intrinsic sits in a
guard the sm_61 pass does not compile: `check_pre75.py .` passes over 184 Pascal-tier sources. Paul's real CUDA
12.0.140 sm_61 compile is left to his box (section 6); step 1's fallback branch (section 2) is the part of the fix that
only a pre-12.3 toolkit exercises, and it was compiled standalone under a faked `CUDART_VERSION 12000`.

### 4c. HIP syntax check - cannot run on this host

`tools/hip_syntax_check.py` needs ROCm (not installed here) and only globs the root `src/`, not `engines/qfn/` - where
the step-2 break was. So the gfx1201 HIP compile of the qfn engine cannot be reproduced on this box at all; it is the
manager's / mortar's gate (section 6). `tools/check_hip_compat.py` (which does run here, and passes) checks that every
CUDA name the HIP build compiles has a mapping, with no inline PTX and no `void*` arithmetic - a weaker, root-`src/`-only
guarantee than a real hipcc compile.

## 5. The 12.1+ API audit (grep, since no CUDA 12.0 headers are on this host)

A fresh census of every `cuda*` identifier the tree compiles (203 distinct, `scratch/cuda_api_census2.txt`), crossed
against every version-guard threshold in the tree. The tree guards exactly four: `CUDART_VERSION >= 12030` (12.3),
`>= 12050` (12.5), `>= 13000` (13.0), `>= 13040` (13.4) - there are no guards at 12.1/12.2/12.4/12.6/12.8, so any
12.1+ name outside those guards would be a risk on a 12.0 build. Findings:

**Guarded 12.1+ names (safe below their threshold):**

| API | Min CUDA | Guard | Where |
|-----|----------|-------|-------|
| `cudaGetKernel` / `cudaKernel_t` | 12.3 | `>= 12030` (step 1) | `src/ds4/ds4_model.cu` (2 sites) |
| `cudaFuncGetName` | 12.3 | `>= 12030` | `engines/qfn/src/core/verify.cpp:3108` |
| `cudaStreamGetCaptureInfo_v3` | 12.3 | `>= 12030` | `engines/qfn/src/kernels/cuda/verify_kernels.cu` |
| `cudaGraphGetEdges_v2` | 12.3 | `>= 12030` | qfn verify path |
| `cudaGetDriverEntryPointByVersion` | 12.5 | `>= 12050` (11 sites); `#else` -> `cudaGetDriverEntryPoint` | `src/core/glm_multi.cu:70`, `src/core/expert_cache.cpp:186`, `src/ling/ling_vmm.hpp:50`, `src/ik2/ik2_vmm.hpp:61` |
| `cudaMemcpyBatchAsync` | 13.0 | `>= 13000` | `engines/qfn/include/strata/core/dma_batch.hpp:85` |
| `cudaMemcpyAttributes` / `cudaMemcpySrcAccessOrderStream` | 13.0 (per guard) | `>= 13000` | `dma_batch.hpp:76-77` |
| `cudaMemcpyFlagPreferOverlapWithCompute` | 13.4 | `>= 13040` | `dma_batch.hpp:79` |

**CUDA 12.0-floor names (cluster / PDL / launch-config / read-only pin - safe on the floor, and empirically confirmed
by Paul's 12.0 DS4 build, which compiled these and errored only on `cudaGetKernel`):**

| API | Version | Where |
|-----|---------|-------|
| `cudaLaunchKernelEx` / `cudaLaunchConfig_t` / `cudaLaunchAttribute` | 12.0 (launch-config / PDL) | `src/ds4/ds4_pdl.cuh:173-183`, `engines/qfn/include/strata/kernels/pdl.hpp:87-91` |
| `cudaLaunchAttributeClusterDimension` | 12.0 (Hopper cluster) | `qsa_select.cu:2614,2633`, `sampler.cu:1205` |
| `cudaLaunchAttributeProgrammaticStreamSerialization` | 12.0 (PDL) | `ds4_pdl.cuh:179`, `pdl.hpp:87` |
| `cudaOccupancyMaxActiveClusters` | 12.0 (cluster) | `qsa_select.cu:2625`, `sampler.cu:1222` |
| `cudaHostRegisterReadOnly` / `cudaDevAttrHostRegisterReadOnlySupported` | 12.0 | `src/ds4/ds4_model.cu:10486,10490`, `engines/qfn/src/program/generate.cpp:468` |

The empirical anchor: `ds4_pdl.cuh`'s `cudaLaunchKernelEx` block (line ~173) and `ds4_model.cu`'s
`cudaHostRegisterReadOnly` block (line ~10486, *before* the `cudaGetKernel` error at ~25434 in the same translation
unit) are both in DS4 TUs that Paul's CUDA 12.0.140 build compiled, so those names exist in 12.0. The cluster
attributes are a 12.0 (Hopper) feature by definition; their host code compiles for all archs and is runtime-gated
(`cc_major >= 9`), but availability is what the 12.0 floor needs, and 12.0 has them.

**Numeric workarounds (version-safe by design - the tree already knows these names are not on the floor):**

| API | Handling | Where |
|-----|----------|-------|
| `cudaDevAttrHostNumaId` | addressed by its value `134` ("CUDA 12.0 and 12.1 do not name it") | `src/core/glm_fast_path.cu:2900` |
| `cudaErrorMisalignedAddress` (716) / `cudaErrorInvalidAddressSpace` (717) / `cudaErrorInvalidPc` (718) | `device_error.hpp` classifies by VALUE ("CUDA's 716-718 have no HIP spelling") | `engines/qfn/include/strata/core/device_error.hpp:38-40` |

**One name-use to flag (not a reported break, GLM engine, sm_80+ path):** `src/kernels/cuda/glm_dense_mv.cuh:364`
returns the enum *name* `cudaErrorMisalignedAddress` with no version guard. Its value (716) is confirmed in CUDA 13.1's
`driver_types.h`, and `device_error.hpp`'s value-based decoding is unaffected - but the minimum CUDA version that *names*
716 could not be verified here (no 12.x headers). The line arrived in `bd2014e1d0` (the GLM dense one-token GEMV port,
sm_80+), whose own commit message records "glm_fast sm_75 build and the HIP syntax check owed (no nvcc/ROCm here)" - so
this name-use has never been through a 12.x compile. If the name is 12.1+, a GLM build on CUDA 12.0/12.1 would need a
guard or the value substituted. Left as a flag, not fixed: it is outside the DS4/qfn breaks this plan set out to fix,
and the fix (value `716`, or a `>= 12010` guard) should be confirmed against a 12.x header first.

**Comment-only (not real uses):** `cudaEventRecordExternal` (`src/ds4/ds4_model.cu:8640` - a comment recording that this
stack's driver refuses the flag) and `cudaStreamSynchronise` (`engines/qfn/src/prefill/prefill.cpp:4537` - a comment).

**Verdict:** after step 1 the DS4 engine carries no unguarded 12.1+ name (its only 12.3 name, `cudaGetKernel`, is now
guarded; everything else 12.0-floor is empirically confirmed). The qfn engine's 12.3/12.5/13.0/13.4 names are all
guarded and its cluster/PDL names are 12.0-floor. The single open name-use is the GLM `cudaErrorMisalignedAddress`
above.

## 6. What the no-GPU / no-toolkit rule leaves the manager

- **mortar's gfx1201 HIP compile of `engines/qfn`** - the break step 2 fixes. No ROCm on this host, and
  `tools/hip_syntax_check.py` neither runs here nor covers `engines/qfn/`. The fix is verified by conditional tracking
  and the unchanged CUDA build, but only a real hipcc/gfx1201 compile confirms it. The `qfn-hip-compile` CI job
  (manual, gfx1201, ROCm image) is the natural place.
- **Paul's CUDA 12.0.140 sm_61 compile of `saguaro-ds4`** - the break step 1 fixes. CUDA 13.1 (this host) cannot build
  sm_61, and there is no CUDA 12.x toolkit here, so the 12.0.140 compile is Paul's to run. Step 1's `#else` fallback
  was compiled standalone under a faked `CUDART_VERSION 12000`; the real 12.0.140 headers are the confirmation.
- **The `12030` assumption** (section 2): `cudaGetKernel`/`cudaKernel_t` are guarded at `>= 12030` on the strength of
  the tree's `cudaFuncGetName`-is-12.3 precedent and the plan's "12.3+/12.4+". Worth a one-line confirm against a
  12.x header when one is to hand; if the name landed later, the guard only excludes the name lookup a little more
  aggressively, so the risk is a missing debug name on 12.x, never a mis-compile.
- **The GLM `cudaErrorMisalignedAddress` name-use** (`glm_dense_mv.cuh:364`, section 5): verify the enum name's minimum
  CUDA version against a 12.x header; if 12.1+, guard it or use the value `716`. Not touched by this plan.
- **`dp4a_mmq.cu`'s now-dead `__HIPCC__` stub branch** (section 3): with the file excluded from the HIP build, its
  `#if defined(__HIPCC__)` stub is unreachable in HIP. Harmless (and still correct if the file is ever re-added to a
  HIP build), but a cleanup candidate if the exclusion is permanent.
- **Runtime, on card, neither engine**: both builds here prove compilation, not runtime. The DS4 graphs kernel-name
  path (step 1) and the qfn dp4a expert-tile path (step 2, CUDA side) have had no GPU verification on this tree; the
  CUDA-side dp4a path in particular is the P40's prompt read and is owed a card run on sm_61/sm_75 hardware.
- **The other engines** (`maya`/GLM, ik2, ling, hy4, mm3) were not rebuilt here - this run's changes touch only DS4 and
  qfn. A full all-engine sm_75 regression build is available (`cmake --build scratch/build-t4` builds every target) if
  the manager wants it, but nothing in it is touched by steps 1-2.

## 7. Ancestry and artifacts

- Commits on `saguaro/q1-int-136-buildfix2`, base `9e2e3db6eb`: `582e6bfdc6` (step 1), `127bba4a36` (step 2), and this
  report (committed with `git add -f` per the house convention - REPORT-*/PLAN-* are gitignored).
- `scratch/` holds this run's artifacts, all gitignored: the two build trees (`scratch/build-t4` with the qfn and DS4
  outputs), the logs (`scratch/build-t4.log`, `scratch/maya-ds4.log`, `scratch/build-t4.pid`), the verification scripts
  (`scratch/verify_dp4a_guards.py`, `scratch/fallback/`), and the censuses (`scratch/cuda_api_census2.txt`,
  `scratch/new_qfn_cu.txt`). `build-engine.log` sits at the tree root (build.py's own location) and is gitignored.
- `third_party/llama.cpp` was fetched at the pin by `tools/build.py` (8.4 MB source zip) and is gitignored.
- The working tree is clean at this report's commit: only the two source files (step 1) and the two step-2 files are
  changed against the base, each in its own named-path commit.