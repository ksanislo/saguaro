# REPORT - hip-fp-atomics-flag

Plan: `PLAN-hip-fp-atomics-flag.md`. Base: `int-1310d` (`aaf9e5805a`). Branch:
`saguaro/q1-hip-fp-atomics-flag`. No GPU was used: no CUDA/HIP test binary, no engine run, no
`nvidia-smi`. This environment has no ROCm/clang/hipcc (`which clang hipcc` empty, no
`/opt/rocm`), so no HIP code could be compiled here either; the change is build-configuration
only and was verified with a CMake harness plus code reading. The GPU compile and the mortar A/B
are owed to the manager (section 8).

## 1. What was asked

Scoria (thiefyzheng/scoria, MIT, (c) 2026 WeiZheng Huang - `ref/scoria-LICENSE`, design log
`ref/scoria-DESIGN.md`, per-file flag `ref/scoria-CMakeLists.txt:25` and `:68`) found that without
`-munsafe-fp-atomics` a HIP float `atomicAdd`/`atomicMax` compiles to a compare-and-swap loop
(20-45 us per kernel on gfx1100; `ref/scoria-DESIGN.md:255`). The plan asked to: check whether our
HIP builds set the flag, find which kernels use float atomics on HIP, add the flag for the HIP
targets if missing (checking safety on every arch we build), list the kernels it affects, and say
whether any atomic target is host-mapped or fine-grained memory (where unsafe atomics are wrong and
must stay safe). Report with the list.

## 2. Findings

**The flag was set nowhere.** `grep -rn "munsafe-fp-atomics"` over the whole tree (excluding
`ref/`) returned zero matches before this change.

**Float atomics in the HIP-compiled sources: one file, three kernels - all the same `skip_usage`
tally.** Every `atomic*` site in the tree
was enumerated and its pointed-to type resolved (section 3): 207 `atomic*` sites across 45 files
under `src/`, `engines/`, `bench/`, `tests/`, `include/` - a superset of the HIP-compiled set - all
integer (`unsigned` / `int` / `unsigned long long` / `atomicCAS` on pointer
tables) **except**:

| kernel | site | op | type | target memory |
|---|---|---|---|---|
| QFN `route` | `engines/qfn/src/kernels/cuda/native_router.cu:169` | `atomicAdd(&tr.skip_usage[...], 1.0f)` | `float` | `cudaMalloc` device buffer |
| QFN `route_multi` | `engines/qfn/src/kernels/cuda/native_router.cu:246` | `atomicAdd(&tr.skip_usage[...], 1.0f)` | `float` | `cudaMalloc` device buffer |
| QFN `turbo_drop_k` | `engines/qfn/src/kernels/cuda/native_router.cu:404` | `atomicAdd(&tr.skip_usage[...], 1.0f)` | `float` | `cudaMalloc` device buffer |

`TurboRoute::skip_usage` is `float*` (`engines/qfn/include/strata/kernels/native_router.hpp:34`).
The buffer is allocated with `cudaMalloc` and zeroed with `cudaMemset`
(`engines/qfn/src/program/generate.cpp:12006-12008` and `:12015-12016`), handed to the router as
`vh.d_skip_usage` / `vs.d_skip_usage` (`generate.cpp:12021`, `:12314`, `:12378`;
`engines/qfn/src/core/verify.cpp:2384`), and read back with `cudaMemcpy ... DeviceToHost`
(`generate.cpp:12031`, `:12037`). It is declared "device [n_layers * n_expert]"
(`engines/qfn/include/strata/core/verify.hpp:77`). **It is device memory - not host-mapped
(`cudaHostAllocMapped`) and not fine-grained/managed** - so the native (unsafe) atomic is correct
here, and the value accumulated is `1.0f` (an integer count in a float), for which the hardware
add's rounding is irrelevant up to 2^24.

No `atomicAdd`/`atomicMax` on `__half`/`half`/`nv_bfloat16` exists anywhere in the tree. The
f16 "range" trackers (`engines/qfn/src/prefill/kernels.cu:70-71`, `gemm.cu:97`, `:989`) use
`atomicMax` on **unsigned bit patterns** (`__float_as_uint`), not float atomics.

## 3. Audit method and coverage

- Enumerated every `atomicAdd|atomicMax|atomicMin|atomicExch|atomicCAS|atomicSub|atomicAnd|
  atomicOr|atomicXor` in `src/`, `engines/`, `bench/`, `tests/`, `include/` over `*.cu *.cuh
  *.hip *.hpp *.h *.cpp` (excluding `third_party/`): 45 files, 207 sites
  (`scratch/atomic_files_all.txt`, `scratch/atomic_classified.txt`).
- Resolved each site's pointed-to type with three cross-checking scratch scripts
  (`scratch/classify_atomics.py`, `scratch/infer_types.py`, `scratch/resolve_types.py`) plus manual
  reading of every non-integer candidate and every struct-member site (`a.cnt`, `a.pub_cnt`,
  `a.counter`, `a.prof`, `a.stats`, `tr.stats`, `tr.skip_usage`, `Ctl::hist/ticket`, `Tables::fill`,
  `g_tc_range_*`, `fs.stats`, ...). Every one resolved to an integer type except the three
  `skip_usage` sites above.
- Coverage of the HIP-compiled set: the root project globs `src/*.cu bench/*.cu tests/*.cu`
  (`cmake/hip_backend.cmake:148-153`) and engines/qfn globs its own `src bench tests`
  (`engines/qfn/cmake/hip_backend.cmake:158-163`); both were scanned in full, including the
  `tests/hip/*.cpp` and `engines/qfn/tests/hip/*.cpp` that are forced to `LANGUAGE HIP`.
- `third_party/` was not changed: `third_party/ggml` holds only headers/patches/`VERSION.txt` (the
  llama.cpp checkout is fetched at build time - upstream, out of scope); `engines/qfn/third_party/
  ggml-tq` has no atomics; the vision reader's HIP build (`engines/qfn/tools/vision/
  CMakeLists.txt:86-94`) compiles upstream ggml, none of our own kernels.
- The Intel SYCL path maps `atomicAdd` to `maya::sycl_compat::atomic_add`
  (`include/maya/sycl_compat/intrinsics.hpp:111`) - a different backend; `-munsafe-fp-atomics` is an
  amdgcn flag and does not apply. Untouched.

## 4. What changed

Two files, one logical change: set `-munsafe-fp-atomics` on the **wave32 RDNA** HIP builds only, on
the HIP-runtime INTERFACE target, guarded by `$<$<COMPILE_LANGUAGE:HIP>:...>` so the host compiler
never receives it (the same pattern as the existing `-ffp-contract=on` at
`cmake/hip_backend.cmake:128-130`).

1. `cmake/hip_backend.cmake` (the maya root build: `src/ds4`, `src/kernels` incl. glm/exl3,
   `src/hy4`, `src/mm3`, `src/ling`, `src/ik2`, ...), added after `maya_hip_runtime` is defined:
   gated on `if(NOT MAYA_HIP_WAVE64)`. `MAYA_HIP_WAVE64` is ON when any target arch is in
   `_maya_hip_wave64` (`cmake/hip_backend.cmake:23`, `:53-58`), so a build that includes any CDNA
   card keeps the safe CAS path. **This project's own kernels have no float atomic today, so on a
   wave32 build this is headroom for a float atomic added later, not a change to current code.**
2. `engines/qfn/cmake/hip_backend.cmake` (the QFN engine - where `skip_usage` lives), added after
   `strata_hip_runtime` is defined: gated on a `gfx9*` scan of `SAGUARO_HIP_ARCH_LIST`. The arch
   validation above it (`:20-36`) already refuses any `gfx9*` (FATAL_ERROR), so this guard never
   trips today; it keeps the flag off if a CDNA arch is ever admitted here. **This is the effective
   change: it is what turns the three `skip_usage` CAS loops into the native instruction.**

Both emit a `message(STATUS ...)` naming the flag and crediting scoria, so a configure log shows it.

### Arch scope

- **Flag on (wave32 RDNA):** gfx1010/1011/1012, gfx1030/1031/1032/1034, gfx1100/1101/1102/1103,
  gfx1150/1151/1152, gfx1200/1201 - i.e. the plan's "gfx11/gfx12" plus the RDNA2 gens the builds
  already support. The flag is safe on all of them: where a gen lacks native float atomics the
  compiler still emits the CAS loop (no-op), and where it has them the atomic is still hardware-
  atomic (only IEEE rounding is relaxed, irrelevant for a `1.0f` count on device memory).
- **Flag off (wave64 CDNA):** gfx906, gfx908, gfx90a, gfx942, gfx950 - the plan's caution that
  "gfx90a/gfx942 semantics differ for fine-grained memory" applies, and these cannot be A/B-tested
  here, so they keep the safe path.

Not touched, with reasons:
- `engines/qfn`'s `SAGUARO_HIP_GFX906` compat path (`engines/qfn/CMakeLists.txt:305-324`): CDNA
  (Vega20), and it routes through the `CUDA::cudart` shim, not `strata_hip_runtime`, so the new
  option does not reach it; `skip_usage` there (it does compile `strata_kernels`) stays on the CAS
  path, consistent with the CDNA exclusion.
- `tools/ds4/build_ernie_rx.sh`: a standalone `hipcc` script; its three sources
  (`ds4_ernie_rx.cu`, `ds4_gguf.cu`, `ds4_iq.cu`) contain no atomics at all.
- The vision reader and the SYCL path: see section 3.

## 5. Safety: host-mapped / fine-grained atomics

**No float atomic targets host-mapped or fine-grained memory, so nothing that "must stay safe" is
affected by the flag.** The only float atomic (`skip_usage`) is a `cudaMalloc` device buffer
(section 2). The `cudaHostAllocMapped` buffers in `generate.cpp` (`:2363` res_pairs, `:12200`
hand-off, `:12210`/`:12360` ready flags) are not atomic targets in any kernel. Integer atomics -
including any that might sit on host-mapped memory - are untouched by `-munsafe-fp-atomics`
regardless of their target's memory type. The CDNA exclusion (section 4) additionally keeps the
flag away from the archs whose fine-grained-memory semantics the plan flags.

## 6. Verification done here (no GPU, no ROCm)

- **CMake harness** (`scratch/flagtest/`): the two added blocks were extracted verbatim from the
  edited files and `include()`d against dummy INTERFACE targets, configured four ways. Result:
  wave32 default -> flag on both targets; `MAYA_HIP_WAVE64=ON` -> root flag dropped; qfn arch list
  `gfx942` and `gfx1100;gfx942` -> qfn flag dropped. The emitted option is exactly
  `$<$<COMPILE_LANGUAGE:HIP>:-munsafe-fp-atomics>`, matching the existing `-ffp-contract=on`
  pattern. (The root block's `MAYA_HIP_WAVE64` is pre-existing code computed from the arch list and
  was not re-derived by the harness; the harness tests the added gate, not that computation.)
- **`tools/test_hip_archs.py` is unaffected:** it reads `cmake/hip_backend.cmake` only up to
  `enable_language(HIP)` (`tools/test_hip_archs.py:16`, split at `:93`); this edit is at
  `:131-140`, after that point, so the extracted prefix is byte-identical.
- No other test or tool reads the contents of either `hip_backend.cmake` in a way this change
  touches (`tools/check_hip_compat.py`, `tools/win_syntax_check.py` reference them for the CUDA-call
  map and the `-include` shim, neither affected).

## 7. Tests run and their results

**None.** The plan names no test module, and the run constraint is to run only the test modules the
plan names, one at a time - so no repo test module was run. (This environment also has no ROCm, so
a HIP build - the only real test of this change - cannot run here.) The verification actually
performed is in section 6 (CMake harness + code reading). The GPU compile and A/B are listed for the
manager below.

## 8. GPU owed to the manager (none run here)

1. **HIP compile** of both engines for a wave32 arch (e.g. `gfx1100` / `gfx1201`) to confirm
   `-munsafe-fp-atomics` is accepted by the ROCm/clang in use and nothing else changes:
   `tools/build.py <dir> --backend hip --arch gfx1100` (root + QFN) and/or
   `tools/qfn/build_hip.sh <dir>` with `HIP_ARCHS=gfx1100`. Confirm the two
   `message(STATUS ...)` lines appear and the build is clean.
2. **Flag acceptance / arch matrix:** repeat the configure for a CDNA arch (e.g. `gfx942`) and
   confirm the flag is NOT passed (root: `MAYA_HIP_WAVE64` path; engines/qfn refuses `gfx9*`).
3. **The mortar A/B** (the plan's deferred item): measure the `skip_usage` router atomic on a real
   RDNA card with and without the flag - expect the CAS-loop cost scoria measured to collapse to the
   native instruction. Also confirm decode output is unchanged (the accumulated value is an integer
   count in a float, so bit-identical results are expected; any delta would indicate the native
   atomic's rounding is visible, which it should not be at these magnitudes).
4. Optionally narrow the scope to gfx11/gfx12 only if the manager prefers (section 9).

## 9. Open questions

1. **Scope breadth:** the flag is applied to all wave32 RDNA (gfx10xx-12xx), not strictly
   "gfx11/gfx12" as the plan's parenthetical reads. It is a no-or-benefit on RDNA2, so this is
   safe; if the manager wants the narrower gfx11/gfx12 scope, the two gates can be tightened to a
   `gfx1[12]` match.
2. **Mixed RDNA+CDNA build:** a root build naming both a wave32 and a wave64 arch gets no flag
   (`MAYA_HIP_WAVE64` is ON), so the wave32 member forgoes the benefit. Mixed-family builds are
   unusual; per-arch flagging would need separate targets and was not done.
3. **engines/qfn CDNA future:** the `gfx9*` guard in `engines/qfn/cmake/hip_backend.cmake` is
   currently unreachable (the arch check refuses CDNA). If CDNA is ever admitted there, the guard
   keeps the flag off - confirm that is still wanted (the fine-grained-memory question would need
   re-examining for that engine).
4. **ggml/llama.cpp (fetched, upstream):** its HIP kernels may use float atomics; they are upstream
   and out of this tree's scope, but if the manager wants the flag across the whole HIP build
   (including ggml), that is a separate change to the ggml add_subdirectory, not here.

## 10. Files and commits

- `cmake/hip_backend.cmake` - added the wave32-gated `-munsafe-fp-atomics` on `maya_hip_runtime`.
- `engines/qfn/cmake/hip_backend.cmake` - added the `gfx9*`-gated `-munsafe-fp-atomics` on
  `strata_hip_runtime`.
- Commit `0c16e37db4` "hip-fp-atomics-flag: -munsafe-fp-atomics on the wave32 RDNA HIP builds (idea
  from scoria)" - the two files above.
- This report, `REPORT-hip-fp-atomics-flag.md`, is committed next (force-added past the shared
  `info/exclude` that names it, the house way; the PLAN file and `ref/` stay untracked).
- `scratch/` (the audit and harness scripts) is gitignored and stays out of the tree.

No GPU, no engine run, no `nvidia-smi` load; no sub-agents; no questions asked; relative paths
only; no `cd`, no `git stash`, no `git add -A`; named-path commits; no attribution lines.