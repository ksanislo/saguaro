# Code review — B1 (batched-read stall): `c13dfb561..9c2fcfb65` vs PLAN/REPORT-b1-qfn-batched-read-stall

**VERDICT: MERGE-WITH-NITS** — the gate rework is correct, the OFF path is unchanged where it matters, the
generated file is honest, the CPU test runs clean here (5/5); the findings are diagnostics-path nits, none a
blocker. Nothing edited; only this file written (scratch builds under `./scratch/`).

## Findings

**M1 (medium) — watchdog warning can pass NULL to `%s` and a garbage age.** generate.cpp:13745-13755 loads
`p.waiting` in the condition (13745) and again as the `%s` argument (13752); a concurrent `progress_wait_end()`
(progress.hpp:81-86, run by any stage thread leaving a named sync) can store nullptr between the two loads →
NULL to `%s` — UB; glibc prints `(null)` but MSVC's invalid-parameter handler aborts, and this house ships
Windows hosts (cf. 9042fec36's own rationale). 13753's `waiting_since_ms` (and stage_text,
generate.cpp:1825-1827) can pair with the just-ended wait and print an age of `now - 0` (an uptime-scale
number). Fix: snapshot `const char* w = p.waiting.load(); const int64_t t0 = p.waiting_since_ms.load();` once
before the `waiting_said.exchange` and skip when null. Narrow window, warning-only path that ends in `abort()`
within 30 s anyway on Linux — nit-level in practice, hence not FIX-FIRST.

**L1 (low) — the global `waiting` slot can name the wrong thread's wait.** progress():58-61 is one
process-wide `Progress`; the new `waiting`/`waiting_since_ms`/`waiting_said` are written by every stage thread
(prefill.cpp:5642, 5672, 5686, 5703, 5793, 5844, 5991), the hand-off worker (the same lines through the
successor step), the queue worker (generate.cpp:18849) and the pump (generate.cpp:19588, 19621, 19636;
prefill.cpp:6305). Under the incident's `--parallel 8` load a healthy thread ending its wait erases, or a
second parker overwrites, the stopped thread's name before the 1 s watchdog samples — the new clause can say
nothing, or name a wait that is not the one holding the engine. Identical in kind to the existing multi-writer
`where`/`chunk` (progress.hpp:63-69), so a house limitation rather than a regression, and the report admits
part of it (REPORT:153-154, prefill.cpp:6302-6304); a per-stage slot or first-writer-parks-if-null store would
make the instrument say what the plan wants it to say.

**L2 (low) — `br_urgent_queued`'s doc overstates the `plan_batch` alignment.** br_gate.hpp:64-72: the comment
says the skip is "exactly what plan_batch puts in the next chunk's fast list", but plan_batch fast-lists only
`urgent && left <= fast.tokens` with `fast.tokens > 0` (prefill.cpp:6176-6179);
`br_urgent_queued` also returns true for a never-started read of ANY length and with FAST off (br_gate.hpp:70 —
the preserved old rule, pinned by br_gate_test.cpp:89). Behaviour is intended; trim the comment.

**L3 (low) — the 30 s warning names the wait twice.** generate.cpp:13748-13754 prints `waiting on %s (for N
ms)` and then embeds `stage_text()`, which itself appends ` - waiting on ... for N ms` (1825-1827). The 60 s
stop line (13773-13775) and stall_report's first line (1944-1945) carry it once correctly.

**L4 (low) — store order in `progress_wait` leaves a wrong-age window.** progress.hpp:77-78 stores `waiting`
before `waiting_since_ms`, so a reader that sees the new pointer can still read the old/zero timestamp.
Storing since_ms first (and relying on finding M1's snapshot for the pointer) narrows it; relaxed diagnostics
either way.

**C1 (cosmetic) — brace style.** generate.cpp:19586-19589, the first `setup.join()` wrapper closes as
`j->setup.join(); }` at an extra indent, unlike its two siblings (19620-19622, 19635-19637).

**C2 (coverage note) — the test drives the header, not the wiring.** br_gate_test exercises `BrGate` +
`br_urgent_queued` (the right things: lost decrement, missed wake-up, cap, rule table, real parks); the call
sites — hook install (generate.cpp:18844-18851), scan replacement (prefill.cpp:6044-6051), hook body's
shape in the interleave (br_gate_test.cpp:112-118 mirrors it) — are compile-verified only here, first real
exercise being the manager's DECODE_WINDOWS=2 card test (REPORT:127-130). Acceptable without a device.

## Checked and found good

- **The fix itself.** `BrGate::wait_open` rechecks the predicate under `mu` (br_gate.hpp:38-43) and every
  setter stores under `mu` before `notify_all` (51-61) — the predicate-vs-park race (the lost wake-up) is
  closed; `holds` is +1 parked / -1 on exit (36, 45) with the cap kept as backstop; `GateOff` destructs before
  `Drain` (generate.cpp:18827-18830 vs 18928-18935) so live-off + turn-0 *signals* parkers out before
  `drain_jobs` — the "a drain never waits on a gate" promise is now structural, and pinned
  (br_gate_test.cpp:71-83). The old bug is real and correctly described: the removed hook never decremented
  `br_holds` (diff of generate.cpp at 18830-18851).
- **Locks / threads / stdout.** `BrGate::mu` is taken only in `wait_open`/`set_turn`/`set_live`; the hook runs
  lock-free — `between_chunks` fires after `jq.mu` is released (prefill.cpp:6052-6053) and on the hand-off
  worker with nothing held (5719-5720); pump setters hold nothing → no nested or cross-held acquire, no
  non-reentrant recursion. New stderr lines are single `fprintf` + `fflush` (generate.cpp:13748-13755), on
  stderr, so the stdout protocol lines and line interleaving are unaffected.
- **Feature OFF (live env, DECODE_WINDOWS=0) unchanged.** Hook installed only when `br_dec_windows > 0`
  (generate.cpp:18844); the queue scan block is entered only `if (between_chunks && ...)` (prefill.cpp:6038)
  — dead when the hook was never installed; `br_tick` returns before any gate logic (18887). The sync-branch
  rewrites (prefill.cpp:5660-5691, 5697-5705, 5789-5797, 5843-5849) preserve every error string and return
  path of the old code; what remains with everything off is two relaxed stores around existing syncs and the
  new report text — exactly what REPORT:80-82 claims. The urgent-scan change cannot alter behaviour with the
  gate off, and its ON-rule matches `plan_batch`'s fast-list on the sliced case (6176-6179).
- **Generated file.** Neither `engines/qfn/serve/server.py` nor `serve/qfn_engine.py` appears in the diff
  (last touched 2b1a62977, before the base); re-running `tools/saguaro/extract_qfn_engine.py` here reproduces
  `serve/qfn_engine.py` byte-identical (md5 00632b052b5e200b0e17914b9ad8e7fb, "153 definitions") and it
  `py_compile`s — REPORT:5-6 verified.
- **Tests.** `br_gate_test` (the plan's CPU test) built with
  `g++ -std=c++20 -O2 -Wall -Wextra -pthread -I engines/qfn/include` — zero warnings — and run 5× here,
  `br_gate_test: ok` every time; it genuinely pins the old defects (holds 1-while-parked→0, signalled release
  far inside the cap, cap backstop, sliced-FAST skip, interleave requiring ≥1 real park). A
  progress.hpp+br_gate.hpp TU including the scan expression compiles and runs. Registered CPU-only beside
  `batch_gate_test` (CMakeLists.txt:363-366).
- **Report vs diff.** All 9 listed commits present (`32b1c4006`..`c35bf359f`) + report; file list matches the
  diffstat; the caveat that the incident ran DECODE_WINDOWS=0 (gate was not the parked wait that night) is
  stated honestly (REPORT:42-51) and the CHANGELOG line carries it too. No out-of-repo paths in code (the
  `/opt/llm` strings are prose references, as in the plan), no secrets.

## GPU work left to the manager (nothing CUDA/HIP was run or built here; per REPORT:119-136)

1. Build `engines/qfn` (CUDA sm_75) + the HIP syntax pass.
2. The 8-conversation replay of 12-02 23:47 with the live env (BATCH_READS=1, MAX=8, SLOT_ADMIT_MULTI,
   FAST_LANE, PIPED_MTP_MAX=4, DECODE_WINDOWS=0, --parallel 8): no regression; if it stalls, record which
   primitive the `waiting on ...` clause names.
3. The same replay with `SAGUARO_BATCH_READS_DECODE_WINDOWS=2` (gate ON — its first real exercise): turn
   cadence intact, a sliced short read does not wait a turn, no stage parks to its cap.
4. `SAGUARO_TEST_VERIFY_STALL=3` beside a batched read: confirm the 30 s warning and the 60 s stop line carry
   the wait name and sane ages (watch M1's pair here).
5. The standing suites: 4x T4 8-agent load, `--bench --compare` bit/rate parity, and the CUDA-only
   `batch_reads_test` / `prefill_plan_test` under `SAGUARO_BUILD_TESTS` in CI.
