# REVIEW (local agent, read-only) - saguaro-ling's HIP build + the SAGUARO_LING_HIP_TEST gate

FIX-FIRST

One blocker: the test switch works (the refusal lifts), but nothing under it can succeed on AMD - `LING_EXE` never
follows the backend's build folder, so the setup checks `build/saguaro-ling` while the HIP build writes
`build-hip/saguaro-ling`. Mortar's card run hit exactly this (CARD-setup-20261202.log, committed at 4b69f3bf6); this
review finds the bug in the source, which the two code commits (d96aed81f, 423fb08c0) introduced the path for without
opening it. Everything else in the diff holds up; the OFF paths are untouched.

## Blocker

1. **`LING_EXE` is bound to `build/` at import and no backend switch ever rebinds it.**
   saguaro.py:811 `LING_EXE = BUILD / "saguaro-ling"`; select_build_backend (saguaro.py:1169-1176) rebinds the global
   `BUILD, EXE, STAMP, DS4_EXE, MM3_EXE, HY4_EXE, IK2_EXE` - `LING_EXE` is missing from that list, while every other
   family follows the folder: the rebound names, or qfn's `qfn_exe()` which recomputes `BUILD / "qfn" / ...` per call
   (saguaro.py:867-871). On the hip backend this breaks the whole new path:
   * saguaro.py:10713 `if not LING_EXE.exists(): fail("the engine was not built ...")` - always fails on AMD: cmake
     compiles the target in `build-hip/` (card log: `[ok] engine compiled: .../build/saguaro-ling` then `[X]`), the
     file is at `build-hip/saguaro-ling`.
   * saguaro.py:10597 writes that wrong path into the model's config (`"exe": str(LING_EXE)`) - a set-up that somehow
     got through would still start from the wrong exe.
   * the "[ok] engine compiled:" lines print `exe_for_target(target)` (saguaro.py:2565, 2859) -> the nonexistent
     `build/saguaro-ling` (the manager's card note asks for exactly this line to name the real file).
   * saguaro.py:855-857: `exe_for_target`'s docstring says the names are "resolved fresh on every call since
     select_build_backend() reassigns EXE/DS4_EXE" - true for those, false for `LING_EXE`, so even this late lookup
     hands out the stale CUDA path; the same stale name sits in refresh_engine's own-map (saguaro.py:2994), where the
     real `build-hip/saguaro-ling` is not a key.
   * saguaro.py:2967-2972: the HIP "engine already compiled" fast path tests `exe.exists()` on the stale path, so a
     Ling setup would re-run the HIP build every time even once 10713 is passed.
   Fix: rebind `LING_EXE` in select_build_backend (add it to the global list and to the recompute), and pin it in a
   test - tools/test_setup_ling.py / test_setup_amd.py have no test for the HIP exe path today (the card note asks for
   one). Keep the gate as it is.

## Clean - verified claims of the report

2. **ling_vision.cu (src/ling/ling_vision.cu:520-543) - the fix is right.** The pre-fix HIP branch was a real bug, as
   reported: `use_bf16 = (cc_maj >= 8)` (line 520) is true on every AMD card while `gemm_dt` was pinned to
   `CUDA_R_16F` and `cvt_if_f16` (line 553-554) skips the BF16 -> FP16 conversion exactly when `use_bf16` is set -
   BF16 bits into FP16 GEMMs. The new `#ifdef MAYA_USE_HIP` block is the same arch-string rule the shipping
   saguaro-hy4 vision tower uses (src/hy4/hy4_vision.cu:446-462): FP16 only on gfx906 / gfx10xx, BF16 elsewhere;
   `"gfx10"` does not false-match gfx1151 / gfx1201 (substring check at ling_vision.cu:529-530). Every 16-bit GEMM
   takes `gemm_dt` (gemm_16 at 562-563) and the attention GEMMs are F32-in/F32-out on both branches (642-651), so no
   other dtype site needs the switch. All names are hip_compat mappings (`cudaDeviceProp` ->
   include/maya/hip_compat/cuda_runtime.h:42, `cudaGetDeviceProperties` :84, `cudaSuccess` :137, `CUDA_R_16BF` ->
   include/maya/hip_compat/cublas_v2.h:68), and `<cstring>` is already included (ling_vision.cu:7).
3. **Step 2 holds: the NVIDIA build is unchanged.** The `#ifdef` block compiles out, the `#ifndef MAYA_USE_HIP`
   branch (ling_vision.cu:533-540) is untouched text, and the only shared line is `const bool use_bf16` -> `bool`
   (line 520, same initialiser, no new writes on NVIDIA) - same generated code; "byte-for-byte" is true of the build,
   one source character less (see nit 7).
4. **The gate's OFF behaviour is unchanged.** family_unavailable (saguaro.py:9408-9413): unset or `!= "1"` returns
   the same `LING_HIP_PENDING` at the same place; the only added work is one `os.environ.get`. Both the setup's step 1
   (check_pc, saguaro.py:1872-1878) and `--check` share this call, matching the new docs/SETTINGS.md row
   (docs/SETTINGS.md, the SAGUARO_LING_HIP_TEST table). No locks, no threads, no new stdout lines anywhere in the
   diff; nothing interleaves.
5. **tools/hip_syntax_check.py variants() mirrors CMakeLists.** `LING` (hip_syntax_check.py:43) =
   `DS4_IQ_MIN_FORMS MAYA_DS4_IQ_ONLY` + `MAYA_LING_SWIGLU` + include order `src/ling src/hy4 src/ds4 src/mm3
   src/kernels/cuda` - the saguaro-ling target's defines (CMakeLists.txt:1272) and its private includes
   (CMakeLists.txt:1264-1265) with `include` / `third_party/ggml` / `MAYA_HIPBLASLT_AVAILABLE=1` from the check's base
   (hip_syntax_check.py:79-88). The new entries cover exactly what the ling target compiles and nothing gained a
   variant its real builds lack; hy4's own hy4_kernels.cu config is kept as a second variant (hip_syntax_check.py:49-50).
   Running the check itself stays with the manager (needs ROCm's clang - step 1 of the report's list).
6. **The new test really exercises the switch.** tools/test_setup_ling.py:235-247 calls the real
   `family_unavailable("ling", "hip")` under `SAGUARO_LING_HIP_TEST=1` (expects None), through the picker rows (Ling
   marked "new", no refusal text), and under `=0` (refusal), pinning 1 / 0 / unset (the unset case stays pinned by the
   older test at :229-232). Run here: `python -m unittest tools.test_setup_ling` 33 tests OK,
   `tools.test_setup_amd` 35 OK (its default-refusal pin intact), `tools.test_settings_doc` 5 OK, and
   `tools/check_hip_compat.py` rc=0 (outputs under scratch/review-*). The vision fix has no host test - unavoidable
   without ROCm, and the report hands the manager a picture smoke for it (an image is the only exercise of that
   dtype path - keep that step).
7. Spot checks of the report's file-by-file pass agree: `mla_dec_wmma_tile_ok` / `mla_dec_hg_ok` return 0/false on HIP
   (src/ling/ling_kernels.cu:1986-1991, 2030-2034), `__nanosleep` is CUDA+HIP-excluded (ling_kernels.cu:2891-2892), no
   `__match_any_sync` in the engine; glmd_dec's RDNA wmma sits behind GLMD_DEC_RDNA with `__builtin_trap()` elsewhere
   (src/kernels/cuda/glmd_dec.cu:243-257), glmd_batch picks the `_gfx12` builtin only under `__gfx1200__/__gfx1201__`
   (src/kernels/cuda/glmd_batch.cu:1185-1198), and the callers fall back to `glmd::mla_dec` on refusals
   (src/ling/ling_model.cu:2907-2915, 5297-5302). serve/qfn_engine.py is not in the diff (generator rule N/A); no
   paths outside the repo and no secrets in the code diff.

## Nits

- CMakeLists.txt:1221-1223 still says "saguaro.py still refuses a Ling setup on hip until it is done" - stale with the
  env switch in; fold it into the manager's step-5 cleanup.
- REPORT-l6-ling-amd.md:42 cites "cudaSetDeviceFlags at ling_main.cu:1023" - it is ling_model.cu:1023-1024 (inside
  `#ifndef MAYA_USE_HIP`, so the claim itself holds).
- REPORT-l6-ling-amd.md:55-56 says the CUDA branch "is untouched text" while the shared line at ling_vision.cu:520
  lost its `const` - disclosed a line later; accurate enough, but the section's headline overstates it.

## For the manager

Unchanged from REPORT-l6-ling-amd.md's list (hip_syntax_check gfx1100/gfx1201, the mortar build + ctests + one answer
plus one picture), but the blocker above has to be fixed and committed first - the card run cannot get past step 2 of
that list until the setup looks in `build-hip/`.
