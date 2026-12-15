VERDICT: MERGE-WITH-NITS

Reviewed `git diff aaf9e5805a..HEAD` (commit `0c16e37db4` the change, `68b2ce8c26` the report) against
`PLAN-hip-fp-atomics-flag.md` and `REPORT-hip-fp-atomics-flag.md`. The change sets
`-munsafe-fp-atomics` on the wave32 RDNA HIP builds only, in two CMake files. No correctness bug found:
the change is minimal, purely additive, correctly gated, and safe. The nits below are report-accuracy and
scope-confirmation items; none block the merge. No GPU, no engine, no `nvidia-smi` was used; no test module
was run (the plan names none - see Notes).

## What the change does (verified against the tree)

- `cmake/hip_backend.cmake:131-140` - adds `-munsafe-fp-atomics` to `maya_hip_runtime` (the maya root
  build: `src/ds4`, `src/kernels` incl. glm/exl3, `src/hy4`, `src/mm3`, `src/ling`, `src/ik2`, ...),
  gated `if(NOT MAYA_HIP_WAVE64)`, genex `$<$<COMPILE_LANGUAGE:HIP>:...>` so the host compiler never
  sees it. Mirrors the existing `-ffp-contract=on` pattern at `:128-130`. Target-scoped, not
  `add_compile_options`, so it cannot leak to other targets.
- `engines/qfn/cmake/hip_backend.cmake:122-138` - the same flag on `strata_hip_runtime` (the QFN engine,
  where `skip_usage` lives), gated by a `gfx9*` scan of `SAGUARO_HIP_ARCH_LIST`.

## Verified correct

1. **The only device float atomic in the tree is `skip_usage`, and it targets device memory.** An
   independent enumeration of every `atomic*` site under `src/ engines/ bench/ tests/ include/` (excluding
   `third_party/`) found device float atomics only at `engines/qfn/src/kernels/cuda/native_router.cu:169`
   (`route`), `:246` (`route_multi`), `:404` (`turbo_drop_k`) - all
   `atomicAdd(&tr.skip_usage[...], 1.0f)`. `TurboRoute::skip_usage` is `float*`
   (`engines/qfn/include/strata/kernels/native_router.hpp:34`); the buffer is `cudaMalloc`+`cudaMemset`
   device memory (`engines/qfn/src/program/generate.cpp:12006-12008`, `:12015-12016`), read back with
   `cudaMemcpy ... DeviceToHost` (`:12031`, `:12037`), declared "device [n_layers * n_expert]"
   (`engines/qfn/include/strata/core/verify.hpp:77`). It is **not** host-mapped (`cudaHostAllocMapped`)
   and **not** fine-grained/managed, so the native (unsafe) atomic is correct here; and the accumulated
   value is an integer count in a float (exact to 2^24), so native-vs-CAS is bit-identical at these
   magnitudes. The `f16` "range" trackers are `atomicMax` on `unsigned` bit patterns
   (`engines/qfn/src/prefill/kernels.cu:65-66`, `gemm.cu:92-93`), not float atomics. The
   `std::atomic<double>` hits (`src/core/glm_fast_path.cu:1001`, `src/ling/ling_model.hpp:625`,
   `src/ik2/ik2_lane.hpp:100`, ...) are host-side and unaffected by a GPU device flag. The report's safety
   argument (sections 2 and 5) holds.
2. **The flag actually reaches `skip_usage`.** `native_router.cu` compiles into `strata_kernels`
   (`engines/qfn/CMakeLists.txt:679`, `:704`), which PUBLIC-links `strata_core` (`:735`), which
   PUBLIC-links the GPU runtime target (`:648`); `_strata_gpu_runtime_target = strata_hip_runtime` under
   `SAGUARO_ENABLE_HIP` (`:389`). `cmake/hip_backend.cmake` is included under `SAGUARO_ENABLE_HIP`
   (`:150-152`), and its HIP-language glob (`engines/qfn/cmake/hip_backend.cmake:158-163`) covers
   `src/kernels/cuda/native_router.cu`. So the report's "this is the effective change" claim (section 4)
   is accurate.
3. **Feature-OFF behaviour is byte-identical.** A wave64/CDNA build takes neither block (root:
   `MAYA_HIP_WAVE64` ON; qfn: the arch check refuses `gfx9*`), so it compiles exactly as before. The root
   wave32 build has no float atomic today, so the flag is a no-op there and its binary is unchanged. Both
   edits are additive `if` blocks; no existing code path is touched.
4. **Arch gating is sound.** Root `_maya_hip_wave64` = gfx906/908/90a/942/950
   (`cmake/hip_backend.cmake:23`, computed at `:53-58`); an empty arch list is FATAL_ERROR before the new
   block (`:59-61`). The qfn arch validation (`engines/qfn/cmake/hip_backend.cmake:20-36`) refuses any
   `gfx9*` (FATAL_ERROR), so its `gfx9*` guard is unreachable today (nit 2). The `SAGUARO_HIP_GFX906`
   compat path (`engines/qfn/CMakeLists.txt:305-323`) routes through `CUDA::cudart`, not
   `strata_hip_runtime`, so it correctly does not receive the flag - consistent with the CDNA exclusion.
5. **Coverage of the plan's "any HIP target".** Only two `hip_backend.cmake` files exist in the tree, and
   both were changed. `tools/build.py` and `tools/hip/build_maya_windows.bat` route through CMake (covered).
   `tools/ds4/build_ernie_rx.sh` is a standalone `hipcc` script (nit 1). The vision reader compiles upstream
   ggml; the Intel SYCL path maps atomics to `sycl_compat` and is not amdgcn. ggml/llama.cpp is added via
   `add_subdirectory` and does not link `maya_hip_runtime`, so the flag does not reach it - consistent with
   the report's out-of-scope note (section 9.4). No HIP target is missed.
6. **No locks / threads / stdout concerns.** The diff is build-configuration only; there is no runtime
   code, no lock, no thread, and no stdout interleaving to review.
7. **Generated-file rule respected.** `serve/qfn_engine.py` is not in the diff, and a build flag requires
   no regeneration. `engines/qfn/serve/server.py` and `tools/saguaro/extract_qfn_engine.py` are untouched.
8. **`tools/test_hip_archs.py` is unaffected.** It reads `cmake/hip_backend.cmake` only up to
   `enable_language(HIP)` (`tools/test_hip_archs.py:16`; that statement is at line 93 of the file), and the
   edit is at `:131-140`, after that point, so the extracted prefix is byte-identical.
9. **No secrets, no out-of-repo paths** in either changed file. Both commit messages credit scoria
   ("idea from scoria") as the plan requires.

## Findings (by severity)

### Low

1. **Report section 4 overstates `build_ernie_rx.sh`: "its three sources ... contain no atomics at all" is
   not literally true.** `src/ds4/ds4_gguf.cu` and `src/ds4/ds4_iq.cu` do contain atomic references - but
   only host-side `std::atomic<int>` / `std::atomic<unsigned long long>` (e.g. `ds4_gguf.cu:31`, `:1365`;
   `ds4_iq.cu:1510`, `:1520`); none of the three files has a device `atomicAdd/atomicMax/...` call. The
   conclusion (the script needs no flag) is still correct, because host-side integer atomics are unaffected
   by `-munsafe-fp-atomics` (a device float-atomic flag). Suggest rewording to "no device atomics (only
   host-side `std::atomic<int>`)". No code impact.
2. **The `gfx9*` guard in `engines/qfn/cmake/hip_backend.cmake:129-138` is dead code today.** The arch
   validation above it (`:20-36`) FATAL_ERRORs any `gfx9*`, and no validated/community/unvalidated list
   contains a `gfx9*` arch, so `_strata_hip_cdna` can never be ON. It is defensive, clearly commented, and
   the report flags it (section 9.3) - a trivial observation, not a defect.
3. **Scope is broader than the plan's parenthetical.** The plan says "gfx11/gfx12"; the flag is applied to
   all wave32 RDNA (gfx10xx-gfx12xx). This is safe (no-op where a generation lacks native float atomics,
   benefit where it has them; the only float atomic is on device memory) and the coder flags it as open
   question section 9.1. The manager may want to confirm the broader scope or tighten to a `gfx1[12]`
   match. No code impact either way.

### Notes (not findings)

- **No test module was run, correctly.** The plan names none, and the run constraint is to run only
  plan-named modules, one at a time. The real test of this change is a HIP compile plus the deferred mortar
  A/B, which need ROCm/GPU; the plan itself says "No GPU; the mortar A/B comes later." The coder's CPU-only
  CMake harness (`scratch/flagtest/`, gitignored) extracts both added blocks verbatim and checks the gate
  logic; I confirmed the harness blocks match the diff and the genex/gating is sound. I did not run it (it
  is not a plan-named module).
- **Flag acceptance is unverified here** (this environment has no ROCm/clang/hipcc). `-munsafe-fp-atomics`
  is the correct flag name (matches scoria, `ref/scoria-CMakeLists.txt:25`, `:68`, and
  `ref/scoria-DESIGN.md:255`), but whether the deployed ROCm/clang accepts it is a GPU-step item (report
  section 8.1). If it were rejected, the build would fail loudly at configure/compile - not a silent
  correctness risk.

## GPU tests left to the manager (none run here)

Per report section 8: (1) HIP compile of the root and QFN builds for a wave32 arch (gfx1100/gfx1201),
confirming the flag is accepted and the two `message(STATUS ...)` lines appear; (2) a gfx942 configure
confirming the flag is NOT passed (root via `MAYA_HIP_WAVE64`; qfn refuses `gfx9*`); (3) the deferred
mortar A/B measuring the `skip_usage` router atomic and confirming decode output is unchanged.