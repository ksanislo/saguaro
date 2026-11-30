# REVIEW-RESULT — P125z (`saguaro/q1-p125z-qfn-hip-fault`), diff `7feb95cf6..HEAD` (7c96adf64, 6fd598552, f21c9b8f6)

**Verdict: MERGE-WITH-NITS** — Part 1 catches the observed fault (700) and exits exactly as the plan
requires, Part 2 is env-gated and byte-identical when off, the audit's file:line citations check out,
the named test passes. One Medium robustness gap in the classifier (finding 1) and a coverage claim in
the report that is a little too broad (finding 2); nothing blocking.

## Findings

**1. (Medium) The sticky whitelist misses two unrecoverable codes: 709 and 401.**
`engines/qfn/include/strata/core/device_error.hpp:31-42` classifies only 700/702/710/716/717/718/719.
Verified on this toolkit (CUDA 13.1, probe I built at `scratch/review_p125z_probe.cpp`):
`cudaErrorContextIsDestroyed` = **709** — squarely inside the 700 family the header claims to cover
("the 700-719 family", device_error.hpp:24-26) — and `cudaErrorIllegalState` = **401**; both mean the
context is gone and every later call fails again, i.e. the same zombie the card is about (on ROCm a
gfxhub fault that ends in a device reset can surface as context-destroyed rather than 700). The repo
already owns a value-independent detector of exactly this: `device_poisoned()` at
`engines/qfn/src/program/generate.cpp:2819` ("a last error that SURVIVES cudaGetLastError()'s clear is
sticky", P124q rationale at :2811-2817), in use at :17933, :18291, :18755, :19084, :23323. OR-ing that
survives-clear test into `device_fatal_if_sticky` (device_error.hpp:52-56), or just adding 709/401,
closes the gap — and as a side effect neutralizes the report's open question 2 (HIP value collision on
716-718): the survives-clear test needs no per-code values at all. Not blocking: the mortar fault's own
code (700) is caught, and the top-of-pass guard (generate.cpp:20129) fires for it on the next request.
Nit: two sticky notions now coexist (value whitelist vs survives-clear) — one helper should own both.

**2. (Low) Four "no VRAM/RAM is left" sites are still unguarded; the report's "every … site" claim
(REPORT:27-29) overstates.** Beyond the seven guarded sites, the same message family can still print
with a poisoned context at `generate.cpp:20643` (saved-conversation fit refuse), `:20647` (its
`kvg_ensure`), `:21018` (prompt K/V grow), `:21510`/`:21515` (parked-conversation restore), `:24397`
(window K/V grow). Bounded, not open-ended: the top-of-pass guard at `:20129` exits on the NEXT pass,
so at most one bogus memory line per fault — which is why this is Low. Related: at `:14992`/`:15005`
a `device_sync() != cudaSuccess` returns false past the guard at `:15010` (its message,
"elastic slots: device sync failed", is at least truthful).

**3. (Low) Audit wording, REPORT §B:** `layer.cpp:2474-2475` re-rotates rows `[p0, p0+lim)` with
`lim = min(n, cells - p0)` (:2473), not "every host row [0, cells)" as the report says. The
not-clamped-to-`backed` point stands; the extent is off for mid-context crossings.

**4. (Nit) `va_debug_format_ptr` (engines/qfn/include/strata/core/va_debug.hpp:44-58) has no test**,
although the sibling formatter is documented "pure, unit-testable" (va_debug.hpp:26-27) and the
`d=[...]` line format is what the manager's mortar repro will grep. One snprintf CHECK would lock it.

**5. (Nit) The test exercises the classifier only** (engines/qfn/tests/core/device_error_test.cpp — the
plan-named module, fine). The peek-vs-get contract that motivates `cudaPeekAtLastError`
(device_error.hpp:49-53) and `device_fatal_if_sticky`'s false return are untested; both are checkable
without a GPU (on this box a bare peek answers 35 `cudaErrorInsufficientDriver`, non-sticky).

## What checked out (per the brief)

- **Behaviour with the feature OFF unchanged.** Part 2 is gated twice: `va_debug_on()` (va_debug.hpp:19-24)
  and the early return in `va_log_ptr` (va_debug.hpp:61); the four rewritten call sites
  (`layer.cpp:875`, `:910`, `:966`, `:2798`) fall back to the byte-identical line when `dptr == 0 || dptr == base`
  (va_debug.hpp:56-57). Pieces-mode pins stay single-address (`layer.cpp:1119` region untouched) per the
  `d == base` requirement (the mode's own check at `layer.cpp:1091`). Part 1 has no switch — the plan says
  "ship regardless" — and adds only `cudaPeekAtLastError()` (no side effect) inside pre-existing failure
  branches; non-sticky refusals take the old path untouched.
- **Locks / threads / stdout.** No new locks anywhere; no nested acquire at any of the 8 guard sites (the
  only mutexes near them, `in_mu` at generate.cpp:20143/20219/20267, are taken after the `:20129` guard).
  `_Exit(1)` after flushing both streams (device_error.hpp:57-62) is the P124s rule, never an unwind onto a
  dead context. The fatal line is ONE whole-line `std::printf` (stdio-locked — cannot interleave mid-line
  with protocol writers) + explicit fflush before exit.
- **Protocol/restart plumbing (report's "no Python-side change needed") holds.** `FATAL …` on stdout matches
  the pre-existing convention (generate.cpp:20685, comment :20361). `fatal_engine_line` (server.py:973-978)
  does NOT match it (FATAL_PREFIXES, server.py:943-944, are the verify-timeout family), but the exit is
  handled by the EOF path: pump ends (server.py:1513-1524, `ended=True`, `lines.put(None)`), waiting
  requests end, and `ensure_loaded`/`restart` (server.py:5218, :1681) reload — exit code 1 is the same
  self-exit convention P124s established. The `saguaro serve: FATAL …` stderr mirror lands in the engine
  log (server.py:1251).
- **Generated file rule respected.** The diff touches neither `engines/qfn/serve/server.py` (the extractor's
  only source, tools/saguaro/extract_qfn_engine.py:9) nor `serve/qfn_engine.py` — regeneration not required,
  and no hand edit happened.
- **Tests.** `ctest --test-dir scratch/p125z-build -R '^device_error_test$'` → **Passed** (0.00 s, no GPU —
  the test calls no runtime API, as claimed); registered beside `vmm_test` (CMakeLists.txt:702-705). All
  asserted codes verified against this toolkit's headers (700/702/710/716/717/718/719 sticky; 1/2/600/701/
  712/713/999 not) reproducing the coder's probe output. `ninja -n -C scratch/p125z-build strata` → no work:
  HEAD compiles/links at sm_75 as reported.
- **HIP portability (mechanical, as the report frames it — the HIP compile itself could not run here, no
  ROCm, and `tools/hip_syntax_check.py` needs `--rocm`).** Every CUDA name the card introduced is mapped in
  `engines/qfn/include/strata/platform/hip_compat/strata_hip.h` (`cudaError_t` :27, `cudaSuccess` :28,
  `cudaErrorNotReady` :29, `cudaErrorMemoryAllocation` :30, `cudaGetErrorString` :80, `cudaGetErrorName` :81,
  `cudaPeekAtLastError` :83); `#include <cuda_runtime.h>` resolves via the hip_compat shim
  (`hip_compat/cuda_runtime.h`, dir first on the include path, CMakeLists.txt:223-227); `device_error_test`
  sits in the CUDA-OR-HIP block so `build_hip.sh TESTS=1` compiles it.
- **Audit citations spot-checked and accurate:** `kernels/cuda/kv_q8.cu:69-72` (unconditional host store per
  position); `prefill.cpp:3949-3974` (`host_w = &st.host`; `SAGUARO_KV_HOST_DMA` HIP-only opt-in — "CUDA:
  never" at :3938-3945); `verify.cpp:1839-1848` (`_steps` variants pass `&st.host`, all window rows);
  `mtp.cpp:1044-1058` (rows `step + t*4`, run-ahead); `layer.cpp:820-833` (`host_unpin_locked`),
  `:854-860` (the unenforced ownership rule, quoted correctly), `:14929` `elastic_idle`. All report line
  numbers match HEAD (guards at 15010/15060/20129/20937/20953/22215/22223/24215; log lines at
  layer.cpp:875/910/966/2798), and the card's `generate.cpp:20925` is indeed the base revision's "no VRAM is
  left" print. The candidate ranking (1 unmap-vs-writer race across threads/graph-baked pointers, 2 writes
  past `backed`, 3 YaRN bulk rewrite) is consistent with the code as read.
- **Hygiene:** no secrets, no absolute/out-of-repo paths in the diff; work stayed in the worktree (my
  probe: `scratch/review_p125z_probe.cpp`).

## Suggested follow-ups (not required for merge)

1. Fold the survives-clear check (or 709/401) into `device_error_is_sticky`/`device_fatal_if_sticky` and
   retire the duplicate `device_poisoned()` (finding 1); one CHECK each in `device_error_test`.
2. Guard the remaining memory-message sites (`generate.cpp:20643/20647/21018/21510/21515/24397`) or soften
   the report sentence to "every elastic-fit site; the `--kv-grow` sites are covered by the top-of-pass
   guard one pass later".
3. A `va_debug_format_ptr` CHECK once, so the `d=[...]` log format the mortar repro depends on can't drift.
