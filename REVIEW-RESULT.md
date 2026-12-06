# REVIEW-RESULT — bl32 QFN chunk-gap measure (`79b80da94..HEAD`, 4 commits)

**Verdict: MERGE-WITH-NITS** — no correctness bugs; the probe is correctly gated, correctly locked, and the
off path is behaviour-identical. The nits are report-line inaccuracies and one silently-dropped measurement
edge the report half-acknowledges. Nothing here blocks the manager's card batch.

Reviewed: `git diff 79b80da94..HEAD` (SURVEY.md, engines/qfn/include/strata/prefill/read_gap.hpp,
engines/qfn/src/prefill/prefill.cpp, engines/qfn/src/prefill/read_gap_test.cpp, engines/qfn/CMakeLists.txt,
REPORT-bl32-qfn-chunk-gap-measure.md) against PLAN-bl32-qfn-chunk-gap-measure.md and the report.

## Findings by severity

### Medium

None.

### Minor

1. **A later stage that cuts a handed-off chunk into smaller ones collects boundary samples it never prints.**
   The print is gated on `hand_in_ == nullptr` (prefill.cpp:6287), justified in the report as "a later stage is
   handed one chunk at a time — there is no within-call gap". That is not universally true: prefill.cpp:3499-3500
   explicitly contemplates "a later stage that cuts a handed-off chunk into smaller ones of its own", and `C` is
   stage-local (prefill.cpp:3269). On such a stage `tg0` is set (prefill.cpp:5986-5989), samples accumulate
   (prefill.cpp:3534-3542), and then the whole per-call collector is dropped unprinted. The decision rule reads
   the head stage's 32K line, so the measurement that matters is unaffected, and the report's open question 2
   does flag the gate as "the one condition to revisit" — but its parenthetical overstates the case. Suggested
   (later brief, not this one): print such a stage's line with a marker, or drop the collection when
   `hand_in_ != nullptr` so the code says what it measures.

2. **Report line references off by a few lines (documentation only).** REPORT:107 puts the
   `SAGUARO_PREFILL_TIMING` lines at `prefill.cpp:6313-6328`; they are at prefill.cpp:6320-6334 (6313-6318 is
   the f16-range block). REPORT:52 puts the `ple_copied` wait at `:3711`; the `cudaEventSynchronize` is at
   prefill.cpp:3712 (3711 is its comment). Every other checked reference is exact (3144, 3384, 3486, 3533,
   3534-3542, 3546, 3613, 3667-3676, 3687-3696, 3700, 3720-3727, 4033, 5986, 5990-5999, 6003-6009, 6029-6069,
   6084, 6113, 6119, 6174, 6287; generate.cpp:12392, 18538, 19427, 26169 are all real `on_chunk` sites).

### Nits

3. **read_gap.hpp:61 uses unqualified `ptrdiff_t` without including `<cstddef>`.** It compiles cleanly (my
   `-std=c++20 -Wall -Wextra` build and the CMake C++17 target both pass — libstdc++ pulls it in transitively
   via the other includes), but the header would be self-contained with the include.

4. **Off-path cost is not literally zero, as the plan words it.** prefill.cpp:3700 and 5992 default-construct a
   `Clock::time_point` (epoch) when the flag is off, and the gather lambdas carry an extra null check
   (prefill.cpp:3671, 3719). No clock read, no allocation, no I/O — the plan's "off = zero cost, one getenv at
   start" is satisfied in substance (the single `getenv` is the static at prefill.cpp:3144-3147). Behaviour with
   the feature off is unchanged: every new statement is gated on `read_gap_on` or a null `gap_col`, and
   `got = ple_next.get(); if (!got)` is the old `if (!ple_next.get())` verbatim.

## Observations (checked, no action)

- **Plan deviation, documented and precedent-backed:** the plan says "never commit REPORT/PLAN files"; commit
  4c50e36d8 force-adds REPORT-bl32-qfn-chunk-gap-measure.md. The report documents the conflict (run instructions
  win) and cites precedents ac94bf584 and bb2387168 — both exist in history with the same pattern.
  PLAN-bl32-qfn-chunk-gap-measure.md is correctly left untracked.
- **Plan deviation, resolved in the stricter direction:** the plan's step 1 says "where a part ends on a device
  event, record a cudaEvent and read it after the read finishes". The implementation adds no cudaEvent at all
  and host-clock-times the existing event waits where they fall inside the window (report lines 51-53 state
  this). This honours the plan's binding constraints ("host clocks only", "no extra cudaStreamSynchronize") and
  resolves the clause's tension the more honest way for a *host* gap.
- **SURVEY.md is byte-identical** to `68d33f147:REPORT-k5-qengine-survey.md` (verified with `cmp`), so the
  plan's "copy in as ./SURVEY.md" is satisfied without touching a path outside the worktree.
- **Generated files:** nothing under `serve/` is touched (0 files in the diff). The probe is C++-side only, and
  the flag reaches the engine child through env inheritance — verified: both `child_env` implementations start
  from `dict(os.environ)` (serve/server.py:3355, serve/qfn_engine.py:4172), so no re-extraction was needed, as
  the report says. (Note: serve/qfn_engine.py's own docstring calls itself the source, "edit it directly"; the
  extract-tool workflow named in the run instructions does not exist in this tree — moot here, since the diff
  touches no Python.)
- **No paths outside the repo, no secrets:** the only absolute path in the added lines is SURVEY.md's record of
  a *refused* access (`/data/llm/docs/PERF-LEDGER.md`), which is the restored survey's own text.

## Verified clean (the brief's checklist)

- **Correctness.** Window start `tg0` sits right after the chunk's layer loop (prefill.cpp:5986-5989), guarded
  by `c0 + C < n` so the last chunk never arms it; the boundary sample is taken at the next chunk's `tsetup`
  (prefill.cpp:3533-3542), before that chunk's first enqueue (hand-off upload at 3546+, embedding upload at
  3613), and `tg0_set` is cleared so each boundary samples exactly once. `b_row`/`b_ple` accumulate only inside
  the window — the tail's `ple_land(true)` (prefill.cpp:5990, body 3682-3730) and the P125j wait-out
  (prefill.cpp:5991-5999) — so `other = gap − row − ple` is never negative on reachable paths. All `ple_land`
  call sites were updated (false at layer 1, prefill.cpp:4033; true at the tail, prefill.cpp:5990 — grep finds
  no others). No trailing gather is launched (guarded `c0 + C < n`, prefill.cpp:3710). `gap_col` is a
  per-call `shared_ptr` captured by value in both gather lambdas (prefill.cpp:3669, 3717), so the `Collect`
  object outlives any gather thread; on reachable paths every gather is joined before the summary anyway
  (each chunk's gather is waited at its layer 1 or by the P125j path). Early exits (`return false`/`return true`
  at 3489, 3698, 5982, …) skip the print — an unfinished read prints nothing, and the `stop_at_chunk` break
  (prefill.cpp:3492-3494) prints an honest partial count. Single-chunk reads print `0 gaps` with means/p90s at
  0 and no division by a zero wall (read_gap.hpp:110).
- **Locks / threads / stdout.** `Collect::mu` is a non-reentrant `std::mutex` (read_gap.hpp:118) but every entry
  point locks exactly once and never nests: `add_sample`/`add_gather`/`add_ple_l1` each take it alone
  (read_gap.hpp:123-134), and `summary()` copies under one lock and computes outside it (read_gap.hpp:136-146).
  The gather thread's `add_gather` (prefill.cpp:3674, 3722) races nothing else on the object. The probe's output
  is one `fprintf` + `fflush` of a complete line to stderr per read (prefill.cpp:6290-6291) — no interleaving.
  `read_gap_on` is a namespace-scope static initialised before `main` and only read inside functions — no
  static-init-order hazard.
- **Tests really exercise the change (to the plan's bar).** The plan asked for "a CPU-only unit test of the
  summary math (synthetic timings)"; read_gap_test.cpp pins exactly that, and I re-ran it: standalone
  `g++ -std=c++20 -O2 -Wall -Wextra` — no warnings, `all checks passed`, rc 0; rebuilt through the existing
  `scratch/build-t4` configure and `ctest -R "^read_gap_test$"` — 1/1 passed. The p90 rule in read_gap.hpp:58-63
  matches `ple_reader.cpp`'s `ReaderStats::percentile` (ple_reader.cpp:21-27) formula-for-formula, which the
  test pins (1..10 → 9, 1..100 → 90, unsorted, empty, single). The wiring inside prefill.cpp has no automated
  coverage — inherent to a GPU-path probe and outside the plan's test requirement; it is covered by code review
  here, the clean `strata_prefill` build, and the manager's card run. The CMake registration
  (engines/qfn/CMakeLists.txt:2517-2522) sits beside `pipe_auto_test` inside `SAGUARO_BUILD_TESTS`; I rebuilt
  `pipe_auto_test` — still builds, so the edit broke nothing.
- **Commit hygiene.** Four commits, one per plan step, each touching only its step's files; no Co-Authored-By /
  Assisted-by / session lines in any message; worktree clean (my scratch artifacts are the only untracked files,
  under scratch/).

## Tests run by this review (CPU-only, one at a time)

1. `read_gap_test` standalone: `g++ -std=c++20 -O2 -Wall -Wextra -Iengines/qfn/include` — clean, rc 0.
2. `read_gap_test` via CMake: `cmake --build scratch/build-t4 --target read_gap_test` + `ctest -R
   "^read_gap_test$"` — 1/1 passed.
3. `strata_prefill` (carries prefill.cpp) and `pipe_auto_test` rebuilt in the existing configure — both clean.
   No GPU binary was run; no `nvidia-smi`; no engine.

## GPU work left to the manager (unchanged from the report's list — confirmed accurate)

1. The card batch: clock-locked 8K/32K/77K reads on mangonel with `SAGUARO_READ_GAP_LOG=1` (optionally
   `SAGUARO_PREFILL_TIMING=1` beside it), one load, warm/cold noted, the 32K line's gap % against the 2 % rule.
2. The full `saguaro-qfn` binary build (this review built only the touched targets: `strata_prefill`,
   `read_gap_test`, `pipe_auto_test`).
3. Optional sanity: greedy-identity A/B with the probe on vs off — the probe adds no sync and reorders nothing,
   so outputs must be identical.