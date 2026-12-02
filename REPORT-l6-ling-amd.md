# L6 (1.2.7) - Ling-3.2-air on AMD: the HIP build made clean, the gate one env away (report)

Worktree off dev (1.2.6 + 1.2.7). Three commits: step 1 `d96aed81f` (the sources + the check's coverage),
step 3 `423fb08c0` (the setup switch). Step 2 changed nothing to commit - it is the byte-for-byte check below.
No ROCm on this PC: nothing was compiled for HIP here (the plan says so); the review is by the repo's own rules,
and the manager's compile gate is the list at the end.

## Step 1 - every source saguaro-ling compiles, reviewed; one site changed

The target (CMakeLists.txt:1201-1312): `src/ling/*.cu` + `ling_parity.cpp`, the shared `src/hy4/hy4_kernels.cu`,
`hy4_lane.cpp`, `hy4_tp.cpp`, `src/kernels/cuda/glmd_dec.cu` / `glmd_batch.cu`, `src/ds4/ds4_iq.cu`,
`ds4_lane_parity.cpp`, `src/hy4/ds4/ds4_iq_cpu.cpp`, `src/hy4/ds4/ds4_gguf_cpu.cpp`, `src/ds4/ds4_lt.cu`,
with `MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU` and the ling include order; the HIP branch links
`roc::hipblaslt`; `ling_unit_test`, `ling_kernels_test`, `ling_mixed_gu_test` and `ling_mv_heads_parity_test`
are built under HIP too. Reviewed file by file against the hip_compat rules (mappings in
`include/maya/hip_compat/`, no inline PTX outside CUDA-only blocks, wave32/wave64, the `__CUDA_ARCH__` guards,
`__nanosleep` / `__match_any_sync`); every file but one follows them:

* **src/ling/ling_vision.cu - changed (a real bug, not only a compile issue).** `VisionTower::encode` set
  `use_bf16 = (cc_maj >= 8)` - true on every AMD card, where HIP reports a compute capability of 8 or more -
  while its HIP branch pinned `gemm_dt` to `CUDA_R_16F`: `cvt_if_f16` therefore skipped the BF16 -> FP16
  conversion and hipBLAS read BF16 bits as FP16. Every picture Ling takes on AMD would have come out as
  garbage embeddings. Now `#1153`'s rule, the same one saguaro-hy4's vision tower ships
  (src/hy4/hy4_vision.cu:446-462): the `gcnArchName` decides - **BF16 with `CUDA_R_16BF`** on gfx1100 /
  gfx1151 / gfx1201 and CDNA (hipBLASLt has it), **BF16 -> FP16 conversion + FP16 GEMMs** only on gfx906 /
  gfx10xx, where hipBLAS has no BF16 `GemmEx`. The block is inside `#ifdef MAYA_USE_HIP`; the names it uses
  (`cudaDeviceProp`, `cudaGetDeviceProperties`, `CUDA_R_16BF`) are all hip_compat mappings, which is what
  `check_hip_compat.py` verifies on the HIP-compiled lines.
* src/ling/ling_kernels.cu - clean. The wmma decode kernels sit under `#if __CUDA_ARCH__ >= 700` with `#else`
  stubs (HIP leaves `__CUDA_ARCH__` undefined), `mla_dec_wmma_tile_ok` / `mla_dec_hg_ok` return 0 on HIP,
  `__nanosleep` is CUDA-only, and the 16-lane butterfly (`lanes16_xor_f`) runs its partial masks through the
  compat layer's full-wave rule. No `__match_any_sync` in this engine (the 1.2.6 Pascal note's case).
* src/kernels/cuda/glmd_dec.cu - clean. The RDNA decode kernel is gfx11-only (`GLMD_DEC_RDNA`), everything else
  traps into the portable F32 path; the `__builtin_amdgcn_wmma_*` calls sit inside the arch guards.
* src/kernels/cuda/glmd_batch.cu - clean, and the same check_hip_compat diff confirms it: the only lines whose
  compiled set differs between gfx1100 and gfx1201 are the two `wmma_f32_16x16x16_f16_w32` builtin spellings
  (the `_gfx12` form under `__gfx1200__` / `__gfx1201__`, `__builtin_trap()` elsewhere). Every WMMA / H64
  opt-in returns false on HIP, so `mla_prompt_f32` runs on gfx1201 and the RDNA kernel on gfx11. (The engine's
  callers in `ling_model.cu` honour those refusals - checked at 1425, 2911, 3537-3621, 5297.)
* src/ling/ling_main.cu, ling_model.cu, ling_ds4_compat.cu, ling_vmm.hpp, the routing headers
  (`src/ling/ds4_iq.cuh`, `ds4_gguf_cpu.hpp`) and the HIP-built tests - clean: every `cuda*` name is a mapped
   name or sits under a CUDA-only guard (`cudaSetDeviceFlags` at ling_model.cu:1023-1024, inside
   `#ifndef MAYA_USE_HIP`; the TP host-alloc block at ling_model.cu:2250), and the `MAYA_LING_SWIGLU` clamp lanes use
   only portable ops.
* tools/check_hip_compat.py: rc=0 before and after (scratch/check_hip_compat-before.txt kept).

**tools/hip_syntax_check.py - coverage, part of step 1.** Its `variants()` compiled the shared files only with
their home targets' flags: `ds4_iq.cu` / `ds4_lt.cu` never with the ling defines (`MIN_FORMS` + `MAYA_LING_SWIGLU`
+ the ling include order, where `ds4_iq.cuh` resolves through `src/ling`'s routing header), and `glmd_dec.cu` /
`glmd_batch.cu` - which *only* saguaro-ling compiles - had no HIP entry with those flags at all. `variants()`
now mirrors CMakeLists for all five plus `hy4_kernels.cu` (its own config and the ling one). Without this the
manager's `hip_syntax_check` run would have silently skipped the exact configs of half the ling build.

## Step 2 - NVIDIA byte-for-byte

The git diff is the proof: what the CUDA branch compiles is the same text as before, apart from the one line the two
branches share losing its `const` (`const bool use_bf16` -> `bool`, same initialisation, same uses - the HIP block
below it writes the variable), and every added line sits inside
`#ifdef MAYA_USE_HIP`. No arithmetic on any compiled NVIDIA path changed, so there is no new arithmetic test to
add - the clamp lane that does have a bit-parity story (`MAYA_LING_SWIGLU`) is untouched and still covered by
`ling_gu_clamp_test` / `ling_mixed_gu_test`.

## Tests run here (CPU only)

* `tools/check_hip_compat.py` - rc=0 before and after.
* `python -m unittest discover -s tools -p "test_*.py"` - 1645 tests, OK (84 skipped: the ROCm-gated ones,
  which are exactly the ones this PC cannot run). `test_settings_doc` covers the new env name through this;
  `test_setup_amd` still pins the default refusal; `test_setup_ling` gained
  `test_the_amd_hold_lifts_only_for_the_test_switch` (lifts with 1, still refuses unset / 0).
* The card round (12-02, the FIX-FIRST path bug): `tools/test_setup_ling.py` 36 OK and `tools/test_setup_amd.py` 37 OK,
  one module at a time.  Four of those are the HIP path the card run needed: `test_the_engine_path_follows_the_backend`
  and `test_the_amd_build_says_the_file_it_built` (a stubbed `cmake_steps` writes the target where it was told to
  build, and the "engine compiled" line names that file), `test_the_amd_config_names_the_hip_engine` (the config's
  `exe`), and `EnginePaths` in `test_setup_amd.py` (every family's engine inside the backend's folder, hip and cuda).
  With the fix taken out again all four fail on `build/saguaro-ling`, which is the card's symptom.
* Not run: anything needing a GPU, ROCm's clang, or CUDA - none on this PC.

## Step 3 - for the manager (in order)

1. `python tools/hip_syntax_check.py --rocm /opt/rocm --arch gfx1100` and `--arch gfx1201` (ROCm 7.1's clang;
   it now compiles every file of the ling build's config - the glmd pair gets its first HIP compile ever; the
   gfx12 wmma builtin needs ROCm 7.1's LLVM, which the runner image has).
 2. The HIP build of `saguaro-ling` on mortar (ROCm 7.1, gfx1201): `SAGUARO_LING_HIP_TEST=1 ./saguaro.sh --setup
    --model ling-3.2-air-maya-s --model-dir /storage/llm/models/Ling-3.2-air-Maya-S` - the switch lifts the
    setup's step-1 refusal only; unset or `0`, the PC keeps refusing (default unchanged, docs/SETTINGS.md row).
    The 12-02 run of this line built the engine (rc=0) and then stopped on "the engine was not built": the setup
    looked in `build/` while the HIP build writes `build-hip/` - `LING_EXE` was the one engine path
    `select_build_backend` never re-read. Fixed there (052d01e80), so a re-run tests the fixed code: the
    "engine compiled" line, step 4's check and the config's `exe` now name `build-hip/saguaro-ling`.
3. The HIP-built ling ctests on the card: `ling_kernels_test`, `ling_mixed_gu_test`, `ling_mv_heads_parity_test`
   (`ling_unit_test` is CPU).
4. The smoke: one answer with that model, **plus one picture** - the vision tower's dtype path this report
   fixes is only exercised by an image, and a wrong one shows as nonsense about the picture, not a crash.
 5. When 1-4 pass: drop the gate for real (delete the `ling` + `hip` branch in `family_unavailable` and
    `LING_HIP_PENDING`), update docs/AMD_SAGUARO.md's table, the MODELS.md row, the two pins in
    `test_setup_amd.py` (line 84's marked-off row) and `test_setup_ling.py` (the AMD-hold tests), the stale lines in
    CMakeLists.txt's ling block (1221-1223: "the HIP path of src/ling has never been compiled" and "saguaro.py still
    refuses a Ling setup on hip until it is done" - left as they are here on purpose, a CMakeLists edit re-hashes the
    engine sources and would make every PC rebuild), and the release notes; then `SAGUARO_LING_HIP_TEST` can go away
    with the branch.

## What the review cannot promise without the compiler

A `-fsyntax-only` pass and a build are still the judge for template-dependent code the guards hide until
instantiation (the `__builtin_amdgcn_wmma_*_gfx12` spelling on ROCm 7.1's clang being the one concrete risk;
`glmd_batch`'s RDNA kernel was written for it but never compiled). Everything else is the same portable
kernels the hy4 / ds4 HIP builds already ship.
