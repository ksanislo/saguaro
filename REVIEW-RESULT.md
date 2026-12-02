# REVIEW (local agent, read-only) - saguaro-ling's HIP build + the SAGUARO_LING_HIP_TEST gate

MERGE-WITH-NITS

First pass over d96aed81f + 423fb08c0 (commit b16c2c99d) came back FIX-FIRST on the card run's bug - `LING_EXE` never
followed the backend's build folder. The fix landed in the reviewed range as 052d01e80 and this re-review verifies it:
`saguaro.py:1176` now rebinds `LING_EXE` in select_build_backend and saguaro.py:1182 recomputes it from `BUILD`,
exactly the pattern the five older engines use, so an AMD setup looks at `build-hip/saguaro-ling` - where
`cmake --build build-hip` wrote the file on mortar - in the build's "[ok] engine compiled" line
(saguaro.py:855-861 + 2572/2866), the step-4 existence check (saguaro.py:10720-10725) and the config's "exe"
(saguaro.py:10604). NVIDIA is unaffected (backend cuda maps BUILD back to build/, the import-time value, saguaro.py:812).
`tools.test_setup_ling` (33) + `tools.test_setup_amd` (35) pass on the fixed tree; `tools/check_hip_compat.py` rc=0.
What is left are nits - chiefly the card note's requested **test for the HIP path**, which is not in HEAD: the
worktree carries it as an uncommitted edit to tools/test_setup_ling.py at review time (three new tests - the path
follows the backend, the HIP build's "engine compiled" line and the config's "exe" name the file in build-hip; 36
tests OK with them); they close nit 1 once their author commits them. I commit only this review.

## Verified - the report's claims hold

1. **ling_vision.cu (src/ling/ling_vision.cu:520-543) - the fix is right and was a real bug.** Pre-fix,
   `use_bf16 = (cc_maj >= 8)` (line 520) is true on every AMD card (HIP reports a CC that says BF16) while the HIP
   branch pinned `gemm_dt` to `CUDA_R_16F`, and `cvt_if_f16` (553-554) skips the BF16 -> FP16 conversion exactly when
   `use_bf16` is set - BF16 bits into FP16 GEMMs. The new `#ifdef MAYA_USE_HIP` block (522-532) is the same arch-string
   rule the shipping saguaro-hy4 vision tower uses (src/hy4/hy4_vision.cu:446-462): FP16 only on gfx906 / gfx10xx,
   BF16 elsewhere; `"gfx10"` does not false-match gfx1151 / gfx1201. Every 16-bit GEMM takes `gemm_dt` (gemm_16,
   562-563), the attention GEMMs are F32 on both branches (642-651), and all names are hip_compat mappings
   (`cudaDeviceProp` include/maya/hip_compat/cuda_runtime.h:42, `cudaGetDeviceProperties` :84, `cudaSuccess` :137,
   `CUDA_R_16BF` include/maya/hip_compat/cublas_v2.h:68); `<cstring>` is already included (ling_vision.cu:7).
2. **NVIDIA unchanged.** The block compiles out; the `#ifndef MAYA_USE_HIP` branch (533-540) is untouched text; the
   one shared line lost a `const` (520) with the same initialiser and no new write - generated code identical. No
   arithmetic touched, so no new bit-parity test owed (the MAYA_LING_SWIGLU clamp is untouched and still covered).
3. **Gate OFF = unchanged.** family_unavailable (saguaro.py:9415-9421): unset or anything but `1` returns the same
   `LING_HIP_PENDING` from the same branch, plus one `os.environ.get`; setup and `--check` share it (check_pc,
   saguaro.py:1878-1884), matching the new docs/SETTINGS.md row. No new locks, threads or stdout lines anywhere in
   the diff - nothing to interleave, nothing to nest.
4. **tools/hip_syntax_check.py mirrors CMakeLists.** `LING` (hip_syntax_check.py:43) = `DS4_IQ_MIN_FORMS
   MAYA_DS4_IQ_ONLY` + `MAYA_LING_SWIGLU` (CMakeLists.txt:1272) with include order `src/ling src/hy4 src/ds4 src/mm3
   src/kernels/cuda` (CMakeLists.txt:1264-1265); `include` / `third_party/ggml` / `MAYA_HIPBLASLT_AVAILABLE=1` ride
   the check's base (hip_syntax_check.py:79-88). The new entries (hy4_kernels.cu's second config, the ds4 pair's ling
   config, the glmd pair's first-ever HIP compile) cover exactly what the saguaro-ling target compiles; hy4's own
   config is kept. The check itself needs ROCm's clang - manager's step 1.
5. **The new test exercises the switch.** tools/test_setup_ling.py:235-247 drives the real
   `family_unavailable("ling", "hip")` and the picker rows for `=1` (lifted, Ling "new", no refusal text) and `=0`
   (refusal), unset still pinned by the older test at :229-232.
6. **Report's file-by-file pass agrees on spot checks:** `mla_dec_wmma_tile_ok` / `mla_dec_hg_ok` refuse on HIP
   (src/ling/ling_kernels.cu:1986-1991, 2030-2034), `__nanosleep` CUDA-only (:2891-2892), no `__match_any_sync`;
   glmd_dec's RDNA wmma behind GLMD_DEC_RDNA with `__builtin_trap()` off-arch (src/kernels/cuda/glmd_dec.cu:243-257),
   glmd_batch's `_gfx12` builtin only under `__gfx1200__/__gfx1201__` (src/kernels/cuda/glmd_batch.cu:1185-1198);
   the callers fall back to `glmd::mla_dec` on refusals (src/ling/ling_model.cu:2907-2915, 5297-5302).
   serve/qfn_engine.py is not in the diff (generator rule N/A); no secrets and no paths outside the repo in the code.

## Nits (none blocks the manager's card re-run)

1. **No committed test for the fixed HIP path** (the card note asked for one): pin `select_build_backend("hip")` ->
   `LING_EXE == build-hip/saguaro-ling` in tools/test_setup_ling.py or test_setup_amd.py (test_setup_qfn.py uses
   select_build_backend the same way). The worktree already carries exactly this (see the header) - commit it.
2. CMakeLists.txt:1221-1223 still says "saguaro.py still refuses a Ling setup on hip until it is done" and "the HIP
   path of src/ling has never been compiled" - stale since the switch and since mortar's build; fold into the
   step-5 cleanup the report lists.
3. REPORT-l6-ling-amd.md:42 cites "cudaSetDeviceFlags at ling_main.cu:1023" - it is ling_model.cu:1023-1024 (inside
   `#ifndef MAYA_USE_HIP`; the claim holds). REPORT:55 says the CUDA branch "is untouched text" while sharing the
   `const` removal at ling_vision.cu:520 - disclosed a line later, headline overstates.
4. The vision fix has no host-runnable test - unavoidable without ROCm; keep the report's step-4 smoke requirement of
   **one picture**, the only thing that exercises that dtype path (a wrong dtype shows as nonsense, not a crash).

## For the manager (unchanged order)

hip_syntax_check gfx1100 + gfx1201 -> mortar build + ling ctests on the card -> one answer plus one picture under
`SAGUARO_LING_HIP_TEST=1` (the path bug this range fixes is why the first run stopped; a re-run now tests the fixed
code) -> only then drop the gate per the report's step 5.
