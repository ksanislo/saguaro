# REPORT-hip-check-qfn

Plan: PLAN-hip-check-qfn.md (base int-14j). Branch saguaro/q1-hip-check-qfn, three commits.

## What changed

1. **tools/hip_syntax_check.py** now covers engines/qfn beside the src/ + models/ trees; the default command line
   is unchanged, so every brief's command covers both trees, and the two counts print separately:
   `src/ 97 of 97, engines/qfn 81 of 81 HIP compiles clean for gfx1201`.
   - **Discovery**: `sources()` globs `engines/qfn` too. The engine's 88 .cu files split into 71 checked and 17
     skipped; every skip is in `QFN_CUDA_ONLY` with the guard that leaves it out of the HIP build (the CUDA-only
     parity block's seven files, the two kq libraries - no kq on HIP -, the dp4a tiles and the two NVFP4 W4A4/W4A8
     files of the CUDA strata_mmq branch, gdn_chunk.cu's Volta dispatch, fusions_parity, hc_q8_load_bench,
     dma_batch_parity, host_graph_launch_test, the SAGUARO_MMQ_TAB test). The src tree's own skip
     (src/kernels/peer_probe.cu) and the models/ scan are unchanged.
   - **Flags** mirror engines/qfn's HIP path (SAGUARO_ENABLE_HIP, cmake/hip_backend.cmake, the standalone shape of
     tools/qfn/build_hip.sh: gfx1201, SAGUARO_PREFILL_MMQ=ON, SAGUARO_BUILD_TESTS=ON), in two shapes:
     - the strata_hip_runtime interface's (strata_core / -kernels / -engine / -prefill and the test/bench targets):
       SAGUARO_USE_HIP=1, SAGUARO_HIP_ARCHS, the WMMA define for the arch family (GFX12 for gfx1201),
       SAGUARO_HAVE_DFLASH2, SAGUARO_Q6K_EXPERTS, STRATA_VERSION parsed from the engine's
       `project(strata VERSION ...)`, hip_compat first on the include path plus the engine's include/, the runtime's
       (runtime/mem, runtime/platform, runtime/sample) and the top's include/, the engine's third_party/ggml,
       `-munsafe-fp-atomics`, and the three force-includes in hip_backend.cmake's order (hip_qfn_pre.h,
       hip_compat/cuda_runtime.h, hip_qfn_post.h).
     - strata_mmq's (SAGUARO_PREFILL_MMQ's HIP branch): GGML_USE_HIP=1, SAGUARO_MMQ_KQUANTS=1, the pinned
       llama.cpp's ggml/include, ggml/src and ggml/src/ggml-cuda, no strata_hip_runtime interface (no force-
       includes, no SAGUARO_USE_HIP), and the hip_compat dir only for the three sources whose source-file
       INCLUDE_DIRECTORIES property names it (moe_fused, moe_fused_iq, moe_f16_kq).
     - per file: elementwise.cu / quantize_act.cu's `-ffp-contract=off` (the HIP branch's COMPILE_OPTIONS);
       strata_prefill's SAGUARO_PREFILL_MMQ / SAGUARO_PREFILL_FUSED and, after a probe, SAGUARO_HIPBLASLT_AVAILABLE
       and SAGUARO_ROCBLAS_AVAILABLE (a full ROCm install finds both; the syntax toolchain carries their headers and
       gemm.cu compiles clean with them); the ten BLD-4 sources of `saguaro_kernel_variants()` (the seven
       strata_kernels ones, strata_prefill's kernels.cu, strata_mmq's moe_fused_iq.cu and moe_f16_kq.cu) compile
       twice - the base and a `-DSAGUARO_KGEO_QWEN4=1` variant, hence 81 compiles for 71 files.
   - SAGUARO_BUILD_STAMP rides the engine's directory-scope defines but no .cu reads it, so it stays out (a comment
   - says so); the trellis overlay's defines and include dirs are build-tree files (see open questions).

2. **tools/test_hip_syntax_check.py** (new, 15 tests, no compiler): the file list covers engines/qfn; every
   engines/qfn .cu on disk is checked or skipped with a reason naming its CUDA-only guard; the skip list has no
   stale or doubled entries; the src/ + models/ trees and peer_probe.cu's skip are unchanged; named FILE arguments
   still bypass the skip list; STRATA_VERSION parses; exactly the ten KGEO files get a second compile; the per-file
   flags come out right; command() builds both engines/qfn shapes (defines, include order, the three force-includes,
   the WMMA define per arch family, strata_mmq's GGML_USE_HIP and its no-force-include shape) with the src tree's
   commands unchanged.

## Tests run and results

- **The check itself** (the sanctioned command): `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` -
  **src/ 97 of 97, engines/qfn 81 of 81 HIP compiles clean for gfx1201** (scratch/hip_check_run1.log,
  run2.log; run2 after the BLASLt/rocBLAS defines, which also got a single-file probe, scratch/hipblaslt_probe.log).
  No engines/qfn file needed a source fix and no flag had to be walked back: every failure class the plan named
  (real HIP error vs tool flags) came up empty - the first full run was already clean.
- **The new unit test**: `python3 -m unittest tools.test_hip_syntax_check` - 15 tests, OK.
- **The tools suite** (`/opt/llm/saguaro/.venv/bin/python tools/run_tests.py`, scratch/tools_suite.log): 3823 tests,
  3769 ok, 51 skipped, **3 failed - all three pre-existing on the int-14j base, none from this task**:
  - tools/test_rename_upstream.py's two RealTree tests: `rename_upstream.py --check` and
    `rename_internal_maya.py --check` flag strata/maya residue in base files this task never touched
    (CMakeLists.txt, docs/SETTINGS-1.4.md, serve/server.py, runtime/*, ~40 files); the diff of the branch is the
    two tool files only. (This task's files add two more entries to the internal tool's list - the engine's targets
    are named strata_* and the tool flags that token under tools/; the tool's exception list predates engines/qfn
    and is the manager's call.)
  - tools/test_repo_tidy.py's test_no_task_files_tracked: the base tracks 26 REPORT-*.md task files ("drop them at
    the merge"); this branch's own REPORT/PLAN files join them by the brief's order.
- No GPU was touched: the check is `-fsyntax-only` (host and device passes), the tests are CPU-only.

## GPU tests left to the manager

- The real HIP build of the engine: `tools/qfn/build_hip.sh <dir>` (gfx1201, full ROCm 7.1) - the build whose
  breakage this check now previews - and its ctest parity suite (the HIP parity tests need the card).
- The top project's HIP build (`-DSAGUARO_QFN=ON` with MAYA_ENABLE_HIP, the saguaro-qfn target) and the strata_mmq
  trellis overlay path it configures (see below).

## Open questions

- **The trellis overlay is not covered.** A configure against an upstream llama.cpp writes the overlay
  (cmake/strata_ggml_tq_overlay.cmake) into the BUILD tree and defines SAGUARO_MMQ_TQ / SAGUARO_MMQ_IQ1M for
  strata_mmq; the overlay's headers and instance sources are generated files with no repo home. The five strata_mmq
  repo files are therefore checked on the overlay's base path (the `#ifdef SAGUARO_MMQ_TQ` blocks in moe_mmq.cu,
  lines 439 and 680, stay uncompiled here). Whether the pinned 3cf03257 tree takes the overlay or the APR-fork path
  was not verifiable without reading the toolchain tree.
- **The ggml tree's own template instances** (mmq-instance-q2_0.cu et al. compiled into strata_mmq from the
  --ggml checkout) are not repo files and stay out of the check, as the src tree's GGML_FILES precedent covers only
  the repo's ggml_cuda_host.cu shape.
- **-std=c++20** mirrors the engine's CMAKE_CXX_STANDARD 20; the engine build's HIP standard (CMake's
  CMAKE_HIP_STANDARD resolution) could not be checked without a full ROCm configure. If a future break shows up in
  mortar's build but not here, the standard is the first flag to compare.
- The dflash2 benches (EXCLUDE_FROM_ALL) and the basinkv / qsa_scores_gfx1100 / route_resident parity .cu files are
  configured and compiled by the HIP build on request, so the check covers them; they are not in the default build.