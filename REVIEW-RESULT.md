# REVIEW-RESULT - X6 QFN GDN chunked sm_75 (round 2, diff c13dfb561..fc04cbf86)

**Verdict: FIX-FIRST** - one build-blocking finding (F1): the new host-rules header has no
include guard, and `kernels.cu` includes it twice in one TU (directly at `:4` and through
`gdn_chunk_sm75.cuh:28`), so **every CUDA build of the engine now dies compiling
`strata_prefill` itself** - one step earlier than the (correctly fixed) round-1 F1. One-line
fix: `#pragma once`, the rule of every sibling header. Everything else re-reviewed clean at
HEAD, and round 1's fix + all three nits are properly landed.

Scope: `git diff c13dfb56108862064c95b5e97d7993a464574da8..HEAD` (9 files - the 7 of round 1
plus `REVIEW-RESULT.md` and `FIX-REPORT.md`) against `PLAN-x6-qfn-gdn-chunk-sm75.md`,
`REPORT-x6-qfn-gdn-chunk-sm75.md` and `FIX-REPORT.md`.

## High (blocking)

**F1. `gdn_chunk_sm75.hpp` has no `#pragma once` / include guard - the double include in
`kernels.cu` breaks every CUDA build.** `engines/qfn/include/strata/prefill/gdn_chunk_sm75.hpp`
(lines 1-47: comments, `#include <cstdint>`, then the namespace) carries no guard. It is
included twice into the same translation unit on the CUDA path: `engines/qfn/src/prefill/kernels.cu:4`
includes it directly, and `engines/qfn/src/prefill/kernels.cu:1229` includes
`gdn_chunk_sm75.cuh`, which includes the same header at `engines/qfn/src/prefill/gdn_chunk_sm75.cuh:28`
(outside the `#if !defined(__HIPCC__)` at `:30`, and reachable in CUDA builds at all times -
the whole `kernels.cu:1229` include sits inside the `#if !defined(__HIPCC__)` opened at
`kernels.cu:709`). Reproduced on this box: `g++ -std=c++17 -fsyntax-only` on a probe that
includes the header twice dies with three redefinitions -
`strata::prefill::kGdnChunkedMin` (`hpp:29`), `gdn_chunked_sm75_takes_cc` (`hpp:39`),
`gdn_chunked_take` (`hpp:45`) - `scratch/review/double_include.cpp`, log
`scratch/review/double_include.log` (rc 1). Impact: `kernels.cu` is a source of `strata_prefill`
(`engines/qfn/CMakeLists.txt:830`), the engine's own prefill library, so `tools/qfn/build.sh`
(sm_75), the sm_90/PRE75 TU spot-checks and every CUDA build die before ever reaching
`gdn_rec_parity`; the whole manager GPU list is unreachable until this is fixed.
Blast radius is CUDA-only: a HIP build includes the header exactly once (`kernels.cu:4`; the
`.cuh` include at `:1229` is compiled out), and `gdn_rec_parity.cu` includes it once through the
`.cuh` - which is why every CPU run stays green. Fix: add `#pragma once` - house rule, every
other header in that directory has it (e.g. `gdn_chunk.hpp:59`, `kernels.hpp:6`,
`share_rules.hpp:7`; 13/13 incl. this one's missing copy). Why the branch missed it: no CUDA
toolkit here, and neither round's probes ever compiled the double-include pattern -
`FIX-REPORT.md:19-21` probed the header alone (single include) and the `.cuh` without `-I`;
`check_hip_compat.py`/`check_pre75.py` are static scans, not compilers. Recommend the fix round
keep a CPU probe like `scratch/review/double_include.cpp` (hpp included twice) as its
before/after gate, since the manager's build will otherwise be the first to find it again.

## Round-1 findings: all properly closed

- **F1 (round 1, fixed):** `target_include_directories(gdn_rec_parity PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include)` at `engines/qfn/CMakeLists.txt:1286` - exactly the
  `dma_batch_parity` precedent at `:1274`, correctly placed after the `add_executable` (`:1282`)
  and before the link (`:1287`). Still needed (independent of this round's F1) and still right.
- **Nit 1 (fixed):** `REPORT-x6-qfn-gdn-chunk-sm75.md:44` now states the HIP guarding
  accurately - the one thing outside the `__HIPCC__` guard is the host-header include, "which
  names no CUDA in code (comments only)"; verified true against `.cuh:28`/`:30` and
  `check_hip_compat.py` rc 0.
- **Nit 2 (fixed):** the stale `bench/gdn-turing/gdn_t_bench.cu` path is gone from
  `gdn_chunk_sm75.cuh:25-26`; times kept, provenance attributed to strata's bench, shipped
  harness (`gdn_rec_parity --bench`) named. REPORT open question 4 marked resolved.
- **Nit 3 (fixed):** `REPORT-x6-qfn-gdn-chunk-sm75.md:131-133` now writes the card-box full-ctest
  / `pool_*`-green requirement into the manager build gate.

## Checks that passed (file:line)

- **Extraction stays semantics-preserving.** Dispatch `kernels.cu:2773-2774`:
  `gdn_chunked_take(on, T)` = `on && T >= kGdnChunkedMin` (`hpp:45`) - same operands, same
  short-circuit order as the old inline test; `gdn_rec_chunked`/`gdn_rec_chunked_sm75_logged`
  are still never reached with the switch off or `T < 128`. Gate `gdn_chunk_sm75.cuh:505`:
  `takes_cc(major*10+minor)` = `cc >= 75` (`hpp:39`), still the last operand after all three
  `cudaDeviceGetAttribute` calls, so a failed query still gives cc 0 and refuses.
  `kGdnChunkedMin` moved unchanged (`constexpr int64_t`, 128, `hpp:29`); its only readers are
  the two dispatch sites and the test. Namespace resolves both ways: `kernels.cu:23` opens
  `strata::prefill` for the unqualified calls; the `.cuh` call is fully qualified.
- **OFF is the unchanged path.** Env unset: both `gdn_chunked_take` calls are false, the
  `else if` falls through to today's `gdn_rec_kh_kernel`/pipe kernels (`kernels.cu:2775-2781`);
  `gdn_recurrence_reserve()` returns at its env test before touching CUDA
  (`kernels.cu:2787-2793`, called at `prefill.cpp:1545`). The header is constexpr-only - zero
  added runtime surface on the default path; no new `getenv` anywhere in the diff.
- **Locks/threads/stdout.** The diff adds no mutex and no thread; nothing nests. The
  ran/refused counters are `std::atomic` arrays with `exchange`/`fetch_add`
  (`kernels.cu:2627-2648`, unchanged), the gate memo a plain `static int known[64]`
  (`gdn_chunk_sm75.cuh:497`, unchanged), and every INFO line remains one whole-line
  `fprintf(stderr, ...)` - no new interleaving surface.
- **Generated-file rule respected.** `engines/qfn/serve/server.py` and `serve/qfn_engine.py`
  are not in `git diff --name-only c13dfb561..HEAD` (9 files, neither),
  `tools/saguaro/extract_qfn_engine.py` untouched - no re-extraction owed, correctly.
- **The CPU test really exercises the rule.** `gdn_chunk_sm75_gate_test.cpp:13` includes the
  one header the gate and dispatch call, and pins the floor edges (127 false / 128 true, `:81-82`),
  the cc edges (75..121 take, 0/-1/60/61/62/70/72/74 refuse, `:32-58`) and the OFF-never-asks
  rule (`:66-72`), much `static_assert`-tight - moving the real rule breaks it. Gap (subsumed
  in F1's recommendation): like the G14 precedent it copies, no CPU TU compiles the real
  `kernels.cu` include chain, which is precisely how F1 survived two green CPU rounds.
- **HIP/Metal claims hold.** `check_hip_compat.py` rc 0; `check_pre75.py` rc 0 (167 Pascal-tier
  sources); a repo grep shows no file outside `engines/qfn/{src,tests,include}` references
  `gdn_chunk_sm75`, and there is no Metal consumer - plan's "Metal untouched" satisfied.
- **DIVERGENCE item 11 (`docs/DIVERGENCE.md:538-547`) is accurate** - dispatch
  `gdn_recurrence_variant` at `kernels.cu:2650`, counters `gdn_rec_chunked_sm75_logged` at
  `kernels.cu:2627`, gate `gdn_chunked_sm75_ok` at `gdn_chunk_sm75.cuh:496`; recorded numbers
  untouched.
- **Hygiene.** No `Co-Authored-By`/`Claude-Session`/`Assisted-by` lines in any commit
  (`git log --format=%B` scan, no hits); no secrets and no absolute paths outside the repo in
  the code diff; docs-only references to other repos are prose (as elsewhere in `docs/`).

## Nits (non-blocking)

- `REPORT-x6-qfn-gdn-chunk-sm75.md:41`: "gdn_recurrence_reserve() returns at the env test
  (`prefill.cpp:1545`)" - `:1545` is the *call* site; the env-test return is
  `kernels.cu:2788-2790`. Reword next touch.
- `engines/qfn/src/prefill/gdn_rec_parity.cu:1040`: the comment still says "where
  kernels.cu's kGdnChunkedMin comes from" - since X6 step 1 the constant lives in the header
  (`hpp:29`). Comment-only; fold into the F1 fix round if the file is touched anyway.
- `tools/check_hip_compat.py` prints a `SyntaxWarning` from its internal `exec` (tool not
  touched by this branch; rc 0 regardless). Recorded as box noise, not a branch finding.

## CPU runs I did (one at a time, all under `scratch/review/`, no GPU)

- `g++ -std=c++20` and `-std=c++17`, `-Wall -Wextra -Werror`,
  `engines/qfn/tests/prefill/gdn_chunk_sm75_gate_test.cpp` - both print ok
  (`build_c20.log`, `build_c17.log`).
- neighbour `gdn_chunk_arch_gate_test.cpp` same flags - ok (`build_arch.log`).
- `tools/check_hip_compat.py` rc 0; `tools/check_pre75.py` rc 0 (167 sources) - as reported.
- CPU-only configure `scratch/review/b` (`-DSAGUARO_BUILD_TESTS=ON`) rc 0; both gate targets
  build; `ctest -R gdn_chunk` 2/2 Passed.
- F1 probe: header included twice, `g++ -std=c++17 -fsyntax-only -I engines/qfn/include` -
  rc 1, three redefinition errors at `hpp:29/39/45` (`double_include.log`).
- No CUDA/HIP binary, no engine, no nvidia-smi; everything inside the worktree.

## GPU tests for the manager (report section 5 list, endorsed, with F1 re-added as the caveat)

1. Builds - **blocked by F1 until the header gets `#pragma once`**: `tools/qfn/build.sh`
   (sm_75), `build_hip.sh` (HIP: expected fine - single include), sm_90/PRE75 TU spot-checks of
   `kernels.cu` + `gdn_rec_parity.cu`, P40/sm_61 under CUDA 12.x, plus the full card-box ctest
   with `pool_tasks_test`/`pool_cores_test` green.
2. `gdn_rec_parity` on a T4: bit checks T = 1..4099, sm75 chunked at 2048/8192/32768 within
   1e-4 of `gdn_rec_kh_kernel` (output + state + non-finite poison), `--bench` times.
3. OFF identity: default vs `SAGUARO_GDN_CHUNKED_SM75=0` vs unset - byte-identical.
4. ON card test on the T4: gate "on" line, "GDN sm75 recurrence ran" counters, answer quality
   vs the recorded bar (KL 0.0061, top-1 96.78 %), speed A/B vs the parked 70 W-cap verdict.
5. P40 forced-switch smoke: gate "off" line + one refusal line, tokens identical to default.
6. Optional Volta (sm_70) refusal smoke.
