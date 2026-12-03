# REVIEW-RESULT - X6 QFN GDN chunked sm_75 (diff c13dfb561..737a0ce1f)

**Verdict: FIX-FIRST** - one build-breaking finding (F1): the branch's `.cuh` include of the new
header cannot resolve on the CUDA-only `gdn_rec_parity` target, which every CUDA build compiles;
the manager's step-1 build (the gate for all card tests) fails. Everything else reviewed clean,
including the extraction's OFF-identity and the CPU test's real coupling to the changed rule.

Scope reviewed: `git diff c13dfb56108862064c95b5e97d7993a464574da8..HEAD` (7 files:
`docs/DIVERGENCE.md`, `engines/qfn/CMakeLists.txt`, the new
`engines/qfn/include/strata/prefill/gdn_chunk_sm75.hpp`, `engines/qfn/src/prefill/gdn_chunk_sm75.cuh`,
`engines/qfn/src/prefill/kernels.cu`, the new `engines/qfn/tests/prefill/gdn_chunk_sm75_gate_test.cpp`,
the report) against `PLAN-x6-qfn-gdn-chunk-sm75.md` and `REPORT-x6-qfn-gdn-chunk-sm75.md`.

## High (blocking)

**F1. `gdn_rec_parity` cannot resolve the new include - every CUDA build of the engine breaks.**
`engines/qfn/src/prefill/gdn_chunk_sm75.cuh:28` adds `#include "strata/prefill/gdn_chunk_sm75.hpp"`.
The `.cuh` has two includers: `engines/qfn/src/prefill/kernels.cu:1229` (target `strata_prefill`,
PUBLIC include dir at `engines/qfn/CMakeLists.txt:834` - fine) and
`engines/qfn/src/prefill/gdn_rec_parity.cu:594` on target `gdn_rec_parity`
(`engines/qfn/CMakeLists.txt:1282-1284`), which has **no** `target_include_directories` for
`include/` and links only `${_strata_gpu_runtime_target}` = `CUDA::cudart` - the imported toolkit
target from `find_package(CUDAToolkit)` (`engines/qfn/CMakeLists.txt:263`), whose interface dirs are
the toolkit's, never `engines/qfn/include`. Quoted-include search starts at the `.cuh`'s own
directory (`src/prefill/`, no `strata/` subtree there), so the compile fails at `gdn_chunk_sm75.cuh:28`
with "No such file or directory". Reproduced faithfully with `g++ -fsyntax-only`: a probe including
the `.cuh` as `gdn_rec_parity.cu` does, with no extra `-I`, dies at exactly that line
(`scratch/probe2.cpp`), and a header-only probe (`scratch/probe.cpp`) fails without `-I` and passes
with `-I engines/qfn/include`.
Why this reaches every build, not just a test: the `gdn_rec_parity` block is guarded by
`if(SAGUARO_ENABLE_CUDA AND NOT SAGUARO_HIP_GFX906)` (`engines/qfn/CMakeLists.txt:1271`) inside the
GPU region opened at `:444` - **not** inside the `SAGUARO_BUILD_TESTS` region (that one ends at `:430`) -
so `tools/qfn/build.sh` (plain `-DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`,
`tools/qfn/build.sh:14-17`) compiles this target and dies; the PRE75 build likewise. The report's
CPU runs cannot catch it (`kernels.cu`/`.cuh` are not compiled with CUDA off) and it hands the exact
build that fails to the manager as step 1 (`REPORT-x6-qfn-gdn-chunk-sm75.md:127-131`), making every
card test in that list unreachable. House precedents for the one-line fix, all nearby:
`dma_batch_parity` adds `target_include_directories(... PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)`
(`engines/qfn/CMakeLists.txt:1273-1274`); `gdn_chunk_parity`/`gdn_chunk_bench` link `strata_prefill`
whose PUBLIC dir supplies it (`engines/qfn/CMakeLists.txt:1369-1371`, `:1376-1378`). HIP is unaffected (`gdn_rec_parity` is
CUDA-only; the HIP-side includer `kernels.cu` sits in `strata_prefill`, and the HIP runtime interface
carries the dir too, `engines/qfn/cmake/hip_backend.cmake:104-106`); Metal is unaffected (no file
under `engines/qfn/metal/` references `gdn_chunk_sm75`).

## Checks that passed (file:line)

- **Extraction is semantics-preserving.** Dispatch `engines/qfn/src/prefill/kernels.cu:2773-2774`:
  `gdn_chunked_take(on, T)` = `on && T >= kGdnChunkedMin` (`hpp:45`), the identical short-circuit -
  `gdn_rec_chunked*` is still not reached when the switch is off or `T < 128`. Gate
  `gdn_chunk_sm75.cuh:505`: `takes_cc(major*10+minor)` = `cc >= 75` (`hpp:39`), still evaluated only
  after all three `cudaDeviceGetAttribute` calls succeed, so a failed query still yields cc 0 and
  refuses. `kGdnChunkedMin` moved unchanged (name, `int64_t`, 128: `hpp:29`), its only consumers the
  two dispatch sites and the test - no other definition or reader anywhere (`gdn_rec_parity.cu:1040`
  mentions it in a comment only). Namespace resolves: `kernels.cu:23` opens `strata::prefill` for the
  unqualified calls; the `.cuh` call is fully qualified so it is safe from either context.
- **OFF is the unchanged path.** Env unset: both `gdn_chunked_take` calls are false and the `else if`
  falls through to today's `gdn_rec_kh_kernel`/pipe kernels (`kernels.cu:2775-2781`);
  `gdn_recurrence_reserve()` returns at its env test before touching CUDA (`kernels.cu:2787-2790`,
  called at `prefill.cpp:1545`). The new header is constexpr-only - zero code added to the binary's
  default path.
- **Locks/threads/stdout.** Nothing in the touched paths takes a mutex: the ran/refused counters are
  `std::atomic` arrays with `exchange`/`fetch_add` (`kernels.cu:2629-2646`), the gate memo is a
  constant-initialized `static int known[64]` (`gdn_chunk_sm75.cuh:497`), and every INFO line is one
  whole-line `fprintf(stderr, ...)` - no new interleaving surface. (Diff adds no locks; nothing to
  nest.)
- **Generated file rule respected.** `engines/qfn/serve/server.py` and `serve/qfn_engine.py` are not
  in the diff (`git diff --name-only c13dfb561..HEAD`: 7 files, neither), and
  `tools/saguaro/extract_qfn_engine.py` is untouched - the report's "no re-extraction owed" is correct.
- **The CPU test really exercises the change.** `gdn_chunk_sm75_gate_test.cpp` includes the one header
  (`:13`) that the gate and dispatch call, pins the floor and its edges (127 false / 128 true), the cc
  edges (75/80/.../121 take; 0/-1/60/61/62/70/72/74 refuse) and the OFF-never-asks rule, several
  `static_assert`-tight - a move of the real rule in the header breaks the test. Limitation (same as
  the G14 precedent it copies): the test cannot pin that `kernels.cu` keeps *calling* the predicates.
  CMake registration follows the neighbour exactly (`engines/qfn/CMakeLists.txt:411-416`, inside the
  `SAGUARO_BUILD_TESTS` region opened at `:336`).
- **HIP/Metal claims hold.** The new include sits outside the `#if !defined(__HIPCC__)` guard
  (`gdn_chunk_sm75.cuh:28` before the guard at `:30`), but the header names no CUDA in code
  (comments only) and every HIP-path consumer carries the include dir - `check_hip_compat.py` rc 0.
- **Commit hygiene / secrets / paths.** No `Co-Authored-By`, `Claude-Session` or `Assisted-by` lines
  in the four commits; no secrets; no path outside the repo in the diff. `docs/DIVERGENCE.md:537-544`
  item 11 is accurate (counters `gdn_rec_chunked_sm75_logged` at `kernels.cu:2627`, dispatch
  `gdn_recurrence_variant` at `kernels.cu:2650`), recorded numbers untouched.

## Nits (non-blocking)

- `REPORT-x6-qfn-gdn-chunk-sm75.md:44`: "every byte of the .cuh and its wiring sits in
  `#if !defined(__HIPCC__)`" is slightly over-claimed since this branch - the new `hpp` include is
  deliberately outside that guard (fine functionally, see above; worth a reword next touch).
- The stale `bench/gdn-turing/gdn_t_bench.cu` citation at `gdn_chunk_sm75.cuh:20-25` (report open
  question 4) - agreed, drop it when the file is next touched.
- The report's `pool_tasks_test`/`pool_cores_test` failures: not reproducible by inspection from this
  diff (those link `strata_kernels_cpu` only, and `kernels.cu` is not even compiled with CUDA off) -
  accepted as environment, but the card-box ctest must still show them green.

## CPU runs I did (all rc 0, logs under `scratch/`)

- `g++ -std=c++20` and `-std=c++17`, both `-Wall -Wextra -Werror`, on
  `engines/qfn/tests/prefill/gdn_chunk_sm75_gate_test.cpp` - prints ok.
- `g++ -std=c++20 -Wall -Wextra -Werror` on the neighbour
  `engines/qfn/tests/prefill/gdn_chunk_arch_gate_test.cpp` - ok (`scratch/review_arch_gate.log`).
- `tools/check_hip_compat.py` rc 0; `tools/check_pre75.py` rc 0 (167 Pascal-tier sources) - matches
  the report.
- CPU-only configure `scratch/b-review` (`-DSAGUARO_BUILD_TESTS=ON`), build of both gate tests, and
  `ctest -R gdn_chunk` - 2/2 Passed, as the report claims.
- No CUDA/HIP binary, no engine, no GPU touch; everything under the worktree, output under
  `scratch/` (`review-*.log`, `probe*.cpp`, `review-diff.txt`).

## GPU tests for the manager (unchanged from the report's list, endorsed - none run here, none run by me)

1. Builds: `tools/qfn/build.sh` sm_75 CUDA build (and the PRE75/sm_90 TU spot-check) - **currently
   broken by F1 until `gdn_rec_parity` gets the include dir**; HIP build (`build_hip.sh`) - expected
   fine; P40/sm_61 build needs CUDA 12.x.
2. `gdn_rec_parity` on a T4: bit checks T = 1..4099, sm75 chunked at 2048/8192/32768 within 1e-4 of
   `gdn_rec_kh_kernel` (output + state + non-finite poison), `--bench` per-token times.
3. OFF identity: default vs `SAGUARO_GDN_CHUNKED_SM75=0` vs unset - byte-identical logits/tokens.
4. ON card test on the T4: gate "on" line, "GDN sm75 recurrence ran" counters, answer quality vs the
   recorded bar (KL 0.0061, top-1 96.78 %), speed A/B vs the parked 70 W-cap verdict.
5. P40 forced-switch smoke: gate "off" line + one refusal line, tokens identical to default.
6. Optional Volta (sm_70) refusal smoke.
