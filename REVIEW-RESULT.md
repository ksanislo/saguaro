**FIX-FIRST** (manager, card batch 8): see CARD-RESULT-batch8.md - the HIP load dies with a hipBLASLt OOM in 9 s on mortar.

# G11 code review (local agent) - Hy4-Flash on AMD (HIP)

MERGE-WITH-NITS

Scope: `git diff 2a887fe2d974bd4191dcccce3db01c8f148ea130..HEAD` (4 commits: b3cae4191 vision FP16 for HIP,
7aa5cdd77 the offer, 32bb24f80 the `cuda_fp16.h` include, 24fd5f060 the report) against PLAN-g11-hy4-hip.md /
REPORT-g11-hy4-hip.md. Findings by severity; none blocks the merge.

## Findings

1. LOW - saguaro.py:10344-10347, the AMD `--check` summary. `family_unavailable(f, "hip")` now answers None for
   every family on Linux (hy4 was the last entry in `NO_ENGINE["hip"]`), so the line renders
   `"... ; not yet:  (docs/AMD_SAGUARO.md)."` with a dangling empty clause (and a double space). No test pins this
   line (nothing in the tree greps "not yet: " besides it). Suppress the clause when the list is empty.

2. LOW - saguaro.py:1804-1807, `check_pc`'s refusal hint for hy4 now ends "or AMD GPUs (--backend hip)". For hy4
   that refusal is only reachable where the engine is not there at all: Windows (family_unavailable,
   saguaro.py:8936-8937 - and hy4 is not built for Windows: docs/HY4-FLASH.md:147 "Windows and Mac: not built"),
   and Metal, where pointing at `--backend hip` is fine. On a Windows PC the hint invites `--backend hip`, which
   then refuses with the same "Linux only" line. Scope the hint by platform, or say "AMD GPUs on Linux".

3. INFO (accepted, as reported) - src/hy4/hy4_vision.cu:383-384,395: `HY4_VISION_FP16` is now honoured on CUDA too
   (upstream's alias). With neither env set the CUDA path is byte-identical to before (same BF16 branch, same
   stderr line, same order); only a CUDA box that had previously exported the then-ignored `HY4_VISION_FP16`
   changes behaviour. Documented at docs/HY4-FLASH.md:56-57 and stated in the report; fine.

4. INFO (card-test scope) - src/hy4/hy4_vision.cu:386-392: the FP16 auto fires on gfx906/gfx10xx, and RDNA 2
   (gfx1030) is a supported HIP arch (saguaro.py:1444-1446) - the only real cards where the auto turns the new
   path on. If hipBLAS `GemmEx` with 16F operands / 32F output is not supported there, the vision tower fails at
   the `VB` check with no third fallback; the plan's card test (RX 9070 XT) leaves the auto off, and the report's
   open Q1 covers only the BF16 side on gfx1201. Worth one RDNA 2 vision run (or a note in the card-test list)
   before anyone enables Hy4 pictures on an RDNA 2 PC.

5. NIT - tools/hy4_fit.py:23-24: `is_amd()` ends with no blank line before the constants resume (`T4_GROUP`),
   splitting the block mid-definition.

6. NIT - serve/model_pull.py:156: "Made for four 16 GB NVIDIA cards (Linux), the engine built for AMD (HIP) too"
   - reads as broken English ("but its engine builds for AMD (HIP) too" is what the README row says).

## What I checked and it holds

- Offer (the plan's real deliverable). `NO_ENGINE` no longer has a hip cell (saguaro.py:781-789);
  `family_unavailable("hy4","hip")` is None on Linux and "Linux only" on Windows (saguaro.py:8927-8938) -
  verified by direct call, not only by the pins. `check_pc("hy4")` on hip/Linus runs on to `check_hip_pc`
  (saguaro.py:1800-1814); the four-equal-16 GB recommendation stays NVIDIA-only (saguaro.py:8917, verified
  `family_fit([4x gfx1201], "hip") == "glm"` inline); `hy4_fit.layout` gives gfx cards the plain layout - no
  `--tp`/`--chunk`, no `HY4_HOT`/`HY4_VISION_F16` env, context 32768, `measured` False, speeds "" - and the
  `is_amd` short-circuit at tools/hy4_fit.py:59 is what keeps `int("gfx1201")` from raising; the T4 path is
  untouched (verified inline). The setup writes an AMD config with no T4 env (saguaro.py:9211-9218 takes
  `lay["env"]`, empty), and the HIP build path exists: `select_build_backend` puts `saguaro-hy4` in build-hip
  (saguaro.py:1116) and `compile_engine_hip` (saguaro.py:2707,2727,2739) builds any target with
  `-DMAYA_ENABLE_HIP=ON`.
- CMake claims verified: `maya-hy4` is inside `if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)` (CMakeLists.txt:816),
  hipBLASLt for `src/hy4/ds4/ds4_lt.cu` at :822-825, `DS4_IQ_MIN_FORMS` at :831 - so no CMakeLists change was
  needed, as the report says.
- CUDA behaviour with the feature OFF: byte-identical. The kernel/`to16`/f16 branch/`w16` were already compiled
  on CUDA before this diff (the removed `#if` excluded only HIP), the f16 branch is behind the runtime `f16`
  flag, the stderr line is printed under the same condition, and no default (unset-env) path changed. On HIP the
  same holds for the target cards: gfx1100/gfx1151/gfx1201 and CDNA keep `need=false` -> BF16 GEMMs, no new line.
- HIP compile legality of the new code: `cuda_fp16.h` -> `include/maya/hip_compat/cuda_fp16.h` (hip_fp16.h), so
  `__float2half_rn`/`__half_as_ushort` resolve; `CUDA_R_16F`, `CUBLAS_COMPUTE_32F`,
  `CUBLAS_GEMM_DEFAULT_TENSOR_OP` and `cublasGemmEx` are all mapped in `include/maya/hip_compat/cublas_v2.h`
  (`HIP_R_16F`, `HIPBLAS_COMPUTE_32F`, `HIPBLAS_GEMM_DEFAULT`, `hipblasGemmEx`); `cudaDeviceProp` ->
  `hipDeviceProp_t` (gcnArchName) and `cudaGetDeviceProperties` -> `hipGetDeviceProperties` in
  `hip_compat/cuda_runtime.h`. `strncmp` is covered by the file's existing `<cstring>` (hy4_vision.cu:8).
  No locks, threads or stdout touched anywhere in the diff.
- Generated file: `serve/qfn_engine.py` and all of `engines/qfn/` are outside the diff (git diff --stat), so the
  extractor rule is intact (nothing to regenerate).
- Tests do exercise the change: tools/test_setup_amd.py (nothing marked off on AMD, picking hy4 does not stop,
  four rx9070 -> glm vs four T4s -> hy4, unavailable None/Linux-only, and the refusal test moved to the Windows
  shape where `amd_gpus` is still asserted unreachable); tools/test_setup_hy4.py::test_amd_cards_are_offered_plain
  pins the gfx plain layout incl. `env == {}`; serve/test_new_engines_ui.py asserts the offered-not-run fit line.
  The old-text pins ("NVIDIA GPUs only", the old needs string) are gone repo-wide.
- Docs/README match the code: README.md:67,:72,:334; docs/AMD_SAGUARO.md:13 (stays in step with NO_ENGINE as its
  header requires); docs/HY4-FLASH.md:54-57 and :143-147 (the gfx906/RDNA1-2 FP16 rule matches
  hy4_vision.cu:392; "Windows and Mac: not built" matches the WIN refusal).
- House checks: no paths outside the repo in code (the report's sibling-worktree rocm/ggml paths are prose about
  runs already made); no secrets; 4 commits matching the numbered steps, no Co-Authored-By / Claude-Session /
  Assisted-by lines in any message.

## Runs (one at a time; no servers, no GPUs)

- `scratch/build-g11-hy4/hy4_plan_test` - ok; `hy4_populate_test` - ok; `hy4_ring_test` - ok;
  `hy4_kernels_test` and `hy4_experts_test` under `CUDA_VISIBLE_DEVICES=` - "no GPU, skipped", rc 0.
- `serve.test_server` - Ran 197 tests, OK.
- `ninja -C scratch/build-g11-hy4 saguaro-hy4 -n` - no work to do: the built engine matches HEAD; the binary
  carries `HY4_VISION_F16` and `HY4_VISION_FP16`.
- Not re-run here: the report's other Python modules (tools.test_setup_amd, tools.test_setup_hy4,
  serve.test_new_engines_ui, tools.test_docs_new_engines, tools.test_hip_compat, tools.test_hy4_pack_gguf) are
  outside the plan's named set, so I verified their subjects by reading the pins and by calling
  `family_unavailable` / `family_fit` / `hy4_fit.layout` directly (results above match the pins). The HIP syntax
  check could not be repeated: the ROCm clang copy it used (the G3 worktree's `scratch/rocm`) no longer exists
  and this box has no ROCm - commit 32bb24f80 itself is that check's caught defect and its fix, which supports
  the recorded 8-of-8.

## Card test

The report's RX 9070 XT list is the right one and each item maps to real code (e.g. item 6's `stop keepread` is
this tree's word - src/hy4/hy4_main.cpp:963; item 2's WMMA gating is hy4_kernels.cu:2769-2788). Add to it:
finding 4's RDNA 2 vision run before pictures are believed on gfx1030.
