# REVIEW-RESULT - X6 QFN GDN chunked sm_75 (round 3, diff c13dfb561..HEAD)

**Verdict: MERGE-WITH-NITS** - round 2's blocking F1 (`gdn_chunk_sm75.hpp` had no include
guard, double-included by `kernels.cu`) is fixed with the house one-liner and I re-verified
the fix three ways, including both CUDA-TU include contexts. Everything else re-reviewed
clean at HEAD; one documentation nit left (the rewritten report's file count). The GPU list
below is unchanged and now unblocked.

Scope: `git diff c13dfb56108862064c95b5e97d7993a464574da8..HEAD` (10 files: 7 code/docs -
`docs/DIVERGENCE.md`, `engines/qfn/CMakeLists.txt`, the new
`engines/qfn/include/strata/prefill/gdn_chunk_sm75.hpp`, `engines/qfn/src/prefill/`
`gdn_chunk_sm75.cuh` + `gdn_rec_parity.cu` + `kernels.cu`, the new
`engines/qfn/tests/prefill/gdn_chunk_sm75_gate_test.cpp` - plus the three process docs
`REPORT-*.md`, `FIX-REPORT.md`, `REVIEW-RESULT.md`) against `PLAN-x6-qfn-gdn-chunk-sm75.md`,
`REPORT-x6-qfn-gdn-chunk-sm75.md` and `FIX-REPORT.md`.

## Round-2 F1: fixed and verified (`b9a93bc6e`)

`engines/qfn/include/strata/prefill/gdn_chunk_sm75.hpp:19` now carries `#pragma once`,
placed exactly as the siblings place it (`gdn_chunk.hpp:59`, `kernels.hpp:6`: last comment
line, pragma, blank, includes). A scan says every header under `engines/qfn/include` now has
a guard - zero exceptions. Verification beyond trusting the fix round:

- Double-include probe (the header included twice, `g++ -std=c++17 -Wall -Wextra -Werror
  -fsyntax-only`): **rc 0** at HEAD (`scratch/review3/double_include.log`).
- The probe is discriminating: a guard-stripped copy of the same header (in `scratch/`, repo
  untouched) gives **rc 1 with exactly 3 redefinitions**
  (`scratch/review3/noguard.log`) - the round-2 failure mode.
- Both CUDA-TU include *contexts* compile standalone (the gap that let F1 through two green
  rounds): a `kernels.cu`-shaped TU (header at global scope `kernels.cu:4`, re-include inside
  `namespace strata::prefill { namespace { ... } }` as through
  `gdn_chunk_sm75.cuh:28`-via-`kernels.cu:1229`, the `.cuh`'s qualified
  `strata::prefill::gdn_chunked_sm75_takes_cc` call and the dispatch's unqualified
  `gdn_chunked_take` call) and a `gdn_rec_parity.cu`-shaped TU (header landing inside a
  top-level anonymous namespace, `.cu:33/:594`) - both compile, link and run rc 0
  (`scratch/review3/probe_kernels_ctx.cpp`, `probe_parity_ctx.cpp`). The pragma correctly
  suppresses the second emission in the `kernels.cu` TU; the parity TU's nested
  `strata::prefill` resolves its own qualified calls (no `strata::` references exist in
  `gdn_rec_parity.cu` outside the `.cuh` body, so the nesting is benign).
- HIP stays immune as classed: `kernels.cu:709` compiles out the `.cuh` include at `:1229`,
  so the HIP path includes the header once.

## Round-1/2 fixes still in place

- Round-1 F1: `target_include_directories(gdn_rec_parity PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include)` at `engines/qfn/CMakeLists.txt:1286`, between the
  `add_executable` (`:1282`) and the link (`:1287`), inside the CUDA-only region (guard
  `:1268`), matching the `dma_batch_parity` precedent at `:1274`.
- Round-2 nits 1/2: `REPORT-x6-qfn-gdn-chunk-sm75.md:41` now names `prefill.cpp:1545` as the
  reserve *call* site (verified - that is `Prefill::run`'s call) and `kernels.cu:2789-2790`
  for the env-test return (verified: `getenv` `:2789`, `return` `:2790`, before anything
  CUDA); `gdn_rec_parity.cu:1040` now attributes `kGdnChunkedMin` to
  `strata/prefill/gdn_chunk_sm75.hpp` (the constant is `hpp:30`).
- Round-2 nit 3 (the `check_hip_compat.py` internal `SyntaxWarning`): left, same as I classed
  it - tool untouched by this branch, rc 0 regardless (re-run below).

## Checks that passed at HEAD (file:line)

- **Extraction stays semantics-preserving.** Dispatch `kernels.cu:2773-2774`:
  `gdn_chunked_take(on, T)` = `on && T >= kGdnChunkedMin` (`hpp:46`) - same operands, same
  short-circuit order; `gdn_rec_chunked`/`gdn_rec_chunked_sm75_logged` stay unreached with
  the switch off or `T < 128`. Gate `gdn_chunk_sm75.cuh:505`:
  `gdn_chunked_sm75_takes_cc(major*10+minor)` = `cc >= 75` (`hpp:40`), still the last operand
  after all three `cudaDeviceGetAttribute` calls, so a failed query still gives cc 0 and
  refuses. `kGdnChunkedMin` moved unchanged (`constexpr int64_t` 128, `hpp:30`). Resolution:
  the only `#include` inside `kernels.cu`'s anonymous-namespace span (`:24`-`:2454`) is the
  `.cuh` at `:1229`, and the pragma keeps the real `strata::prefill` (from `:4`) the one in
  scope - probe-verified above.
- **OFF is the unchanged path.** Env unset: both `gdn_chunked_take` calls false, the `else if`
  falls through to today's `gdn_rec_kh_kernel`/pipe kernels (`kernels.cu:2775-2781`);
  `gdn_recurrence_reserve()` returns at its env test before touching CUDA
  (`kernels.cu:2787-2795`, called at `prefill.cpp:1545`). Header is constexpr-only - zero
  added runtime surface, no new `getenv` anywhere in the diff.
- **Locks/threads/stdout.** The diff adds no mutex and no thread. Ran/refused counters stay
  `std::atomic` `exchange`/`fetch_add` with whole-line `fprintf(stderr, ...)`
  (`kernels.cu:2627-2648`), the gate memo a plain `static int known[64]`
  (`gdn_chunk_sm75.cuh:497`) - both untouched base code, no new interleaving or nesting
  surface.
- **Generated-file rule respected.** `engines/qfn/serve/server.py`, `serve/qfn_engine.py` and
  `tools/saguaro/extract_qfn_engine.py` are not in the diff (`git diff --name-only` - 0 hits)
  -> no re-extraction owed, correctly.
- **The CPU test really exercises the change.** `gdn_chunk_sm75_gate_test.cpp` includes the
  one header the gate (`.cuh:505`) and dispatch (`kernels.cu:2773-2774`) call and pins the
  floor edges (127 false / 128 true), the cc edges (75-121 take, 0/-1/60/61/62/70/72/74
  refuse) and OFF-never-asks, much `static_assert`-tight; registered at
  `engines/qfn/CMakeLists.txt:414-416`.
- **HIP / Pascal / Metal.** `check_hip_compat.py` rc 0 (the `.cuh:28` include outside the
  `__HIPCC__` guard at `:30` is pure C++, comments-only about CUDA); `check_pre75.py` rc 0
  (167 Pascal-tier sources); no file outside `engines/qfn/{src,tests,include,CMakeLists.txt}`
  references `gdn_chunk_sm75` - Metal untouched.
- **Docs.** `docs/DIVERGENCE.md:538-547` points at the real pieces (dispatch
  `gdn_recurrence_variant` `kernels.cu:2650`, counters `gdn_rec_chunked_sm75_logged`
  `kernels.cu:2627`, gate `gdn_chunked_sm75_ok` `gdn_chunk_sm75.cuh:496`, header + test, card
  test, pre-Turing refusal); recorded numbers untouched; the stale
  `bench/gdn-turing/gdn_t_bench.cu` path is gone (`gdn_chunk_sm75.cuh:25-26`).
- **Hygiene.** No `Co-Authored-By`/`Claude-Session`/`Assisted-by` in any of the 15 commits in
  range (`git log --format` trailers scan, empty), single house author; no secrets; no absolute
  paths outside the repo in the diff.

## Nits (non-blocking)

- `REPORT-x6-qfn-gdn-chunk-sm75.md:117-123`: "the whole diff is 6 files (below)" and its
  file list - the rewrite (`bf17d0fdf`) landed *after* nit-fix `d1df4d441`, which touched
  `engines/qfn/src/prefill/gdn_rec_parity.cu`, so the code diff is 7 files and the list is
  missing that one. Documentation-only; reword at the next touch.

## CPU runs I did (one at a time, all under `scratch/review3/`, no GPU)

- Double-include probe at HEAD: rc 0; guard-stripped copy: rc 1, 3 redefinitions (gate kept,
  per round 2's recommendation, alongside the fix round's `scratch/fix2/double_include.cpp`).
- Context probes (`kernels.cu`-shaped and `gdn_rec_parity.cu`-shaped include patterns):
  compile + run rc 0, `-std=c++17` and `-std=c++20` where applied.
- `gdn_chunk_sm75_gate_test`: `g++ -std=c++20` and `-std=c++17`, `-Wall -Wextra -Werror` -
  ok; neighbour `gdn_chunk_arch_gate_test` same flags - ok.
- `tools/check_hip_compat.py` rc 0 (known internal `SyntaxWarning`, rc unaffected);
  `tools/check_pre75.py` rc 0 (167 sources).
- CPU-only configure `scratch/review3/b` (`-DSAGUARO_BUILD_TESTS=ON`) rc 0, build rc 0,
  `ctest -R gdn_chunk` 2/2 Passed.
- No CUDA/HIP binary, no engine, no nvidia-smi; nothing outside the worktree.

## GPU tests for the manager (endorsed list, F1/F1 caveat fully cleared)

1. Builds: `tools/qfn/build.sh` (sm_75), `build_hip.sh`, sm_90/PRE75 TU spot-checks of
   `kernels.cu` + `gdn_rec_parity.cu`, P40/sm_61 under CUDA 12.x, plus the full card-box
   ctest with `pool_tasks_test`/`pool_cores_test` green (container-NUMA failures of record).
2. `gdn_rec_parity` on a T4: bit checks T = 1..4099, sm75 chunked at 2048/8192/32768 within
   1e-4 of `gdn_rec_kh_kernel` (output + state + non-finite poison), `--bench` times.
3. OFF identity: default vs `SAGUARO_GDN_CHUNKED_SM75=0` vs unset - byte-identical.
4. ON card test on the T4: gate "on" line, "GDN sm75 recurrence ran" counters, answer quality
   vs the recorded bar (KL 0.0061, top-1 96.78 %), speed A/B vs the parked 70 W-cap verdict.
5. P40 forced-switch smoke: gate "off" line + one refusal line, tokens identical to default.
6. Optional Volta (sm_70) refusal smoke.
