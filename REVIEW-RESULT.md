# REVIEW-RESULT — P4 step 1 (priority-aware prompt reads), `git diff 3191ad330..HEAD`

**FIX-FIRST**

Small, targeted fixes stand between this and MERGE-WITH-NITS: one wrong metric (F1), and the plan's headline
behaviour is shipped un-wired (F2, documented but needing the owner's call). Everything else is solid: the CPU tests
compile and pass here, the R122 regression suite passes, locks and stdout are clean, and the generated-file rule was
respected.

## Findings by severity

### F1 (MEDIUM — correctness, step 4): `wait_ms` does not measure the queue wait
`serve/server.py:7654` books `_p_wait = (stat.engine_t0 - my_started) * 1000.0`, and the report
(`REPORT-p4-priority-reads.md:43-44,64`) calls it "its queue wait (from the request's start to the engine taking
it)". It is neither endpoint:
- `my_started` starts as the queue-entry time (`serve/server.py:7084`) but is **overwritten at engine-take time**
  with `self.status["started"]` (`serve/server.py:7153`, freshly stamped at `serve/server.py:7134`); a counted
  request (the only ones booked, `serve/server.py:7585`) always passes through that overwrite. The true entry time
  survives only as `stat.queued_at` (`serve/server.py:7094`), and the real FIFO wait is already computed and
  discarded as `waited` (`serve/server.py:7120-7123`).
- `stat.engine_t0` is the *read-leg* start — set by `_read_start` (`serve/server.py:5204`) and re-based on every
  resumed leg (`serve/server.py:5405`) — so the delta is take→read-start (≈0..200 ms on QFN, `None` on engines
  without the read-start hook), and on a paused/resumed read it grows with the pauses, not the queue.

Net effect: the per-priority **queue wait** — the very number the owner's 8-agent test needs (the plan, line 12:
"waits - so the test can split the tally by priority") — never lands in `by_priority` and `wait_ms_mean` is
silently wrong. No serving impact; metrics only. Fix ≈2 lines: store the take-time (or `waited`) on `stat` at
`serve/server.py:7120/7153` and book `take − stat.queued_at`.

### F2 (HIGH — plan completeness, steps 2/3; documented): the flag changes no read scheduling
The plan's core build item (2) — "while any high request is decoding or reading, a lower-priority prompt read runs
only in gaps..." (plan lines 9-11) — is the pure decision unit only. `priority_reads::decide()`
(`engines/qfn/include/strata/program/priority_reads.hpp:59`) has **no call site** outside its own test (verified by
grep over `engines/qfn/src` and `engines/qfn/serve`); BGEN carries no level; the engine's read-log lines are
untagged. So `SAGUARO_PRIORITY_READS=1` changes exactly one observable today: the throttled INFO tally line
(`serve/server.py:7676`). The report is upfront about this (open question 1; manager items 2-5), and blind wiring
into the 26 913-line `generate.cpp` with no GPU here would be worse than the honest deferral — but it must be the
**owner's explicit decision**, not a silent merge, because until manager items 2-5 land the priority numbers split
by `prio=` measure scheduling that is not yet priority-aware.

### F3 (LOW-MEDIUM — brief invariant "OFF = unchanged", documented): three always-on behaviours
The plan gates the build with "Behind SAGUARO_PRIORITY_READS=1, default OFF" (plan line 13); the report (line 21)
scopes the gate to steps 2-4, and even there the gate covers only the INFO line. Unset flag, today's base vs HEAD:
- `"<model>:high|:normal|:low"` is parsed and raises the queue level unconditionally
  (`serve/server.py:9462`, `serve/server.py:3911`). Not just newly-accepted ids: `load_by_name` treats an unknown
  id as "answer with the loaded model" (`serve/server.py:8756-8757`), so an id that previously *matched nothing*
  can now match an installed model and **start a model switch**, or run a request at `high` that ran at `normal`.
  Requires a live model id ending in those tags — quant tags (`:Q4_K_M`) are safe, `:latest` is correctly spared
  (`serve/server.py:402-410`).
- every `done:` line gains ` prio=<level>` (`serve/server.py:7675`) — all parsers *in the repo* are unanchored
  searches and keep matching (`ref/tally.py:8`, `tools/saguaro/check_monitor.py:49`, `tools/setup_tui.py:60` —
  confirmed; the R122 suite printed the new format and passed), but any external end-anchored parser breaks
  (report open Q2).
- `GET /metrics` `totals` gains `by_priority` (`serve/server.py:5765`); no dashboard file references it (grep),
  and the snapshot is taken under `status_lock` — sound, but it is an OFF-path change.
Defensible for the A/B (the OFF baseline run needs the level and the tallies), and stated in the report — but the
brief states the OFF invariant categorically, so this needs an explicit owner sign-off (or gate the suffix on
`priority_reads_on()` and keep the metrics always-on, whichever the owner intends).

### F4 (LOW — header edges, for the future call site)
- `decide()` can return `chunk == 0` for a **normal** read: `(int64_t)(full_chunk * scale + 0.5)`
  (`priority_reads.hpp:67`) rounds to 0 whenever `0 < gap_chunk_scale * full_chunk < 0.5` (e.g. scale 0.02, chunk
  10). Only the low read is floored to ≥1 (`priority_reads.hpp:68-71`); with the default scale 0.5 and chunk ≥1 it
  is safe, and a guard belongs at the call site — but the header invites naive use, and its own test only pins the
  ≥1 case at default scale (`priority_reads_test.cpp:84-87`).
- `low_floor` is uncapped above (`priority_reads.hpp:51-56`): `low_min_share > 1` would floor a low read *above*
  the full chunk; same "knob misuse" class.

### F5 (NITS)
- `serve/server.py:466`: `priority_reads_on`'s docstring cites `batch_read.hpp::priority_reads`; the header is
  `include/strata/program/priority_reads.hpp`.
- No test covers the handler-level strip (`serve/server.py:9462`), the `done:` tag, or the `/metrics` `by_priority`
  snapshot — the helpers and `check_request` are tested (`serve/test_priority_reads.py`), the HTTP wiring is not.
- `":high"` as a whole model id strips to `""` (`serve/server.py:402-410`) and still sets the level — same net
  effect as body `priority:"high"`, so acceptable, worth a note only.

## Verified clean
- **Generated file rule**: `serve/qfn_engine.py` untouched by the range; its generator's source is
  `engines/qfn/serve/server.py` (`tools/saguaro/extract_qfn_engine.py:9-10`), also untouched → the report's "no
  re-extraction owed" is correct; no hand edit.
- **Locks/threads**: the writer (`_note_prio`, `serve/server.py:7656`) and the reader (`by_priority`,
  `serve/server.py:7557-7576`) both run under the single `status_lock`, with no nested acquire of it anywhere new;
  the prio helpers take no locks. No `FairLock` re-entry. The 30 s throttle is a plain `__init__` field read/written
  only under `status_lock` (`serve/server.py:3778,7676-7678`) — no double-print race.
- **Stdout**: one `print(..., flush=True)` per logical line; the tally line is single-print; inside the same lock
  scope as the neighbouring `done:` line, so interleaving is exactly as before.
- **Precedence/ceiling**: body > header > model-id > key > config, key `max_priority` caps afterwards
  (`serve/server.py:3912-3927`) — matches the report; `is not None` guards keep level `0` (low) from falsy bugs;
  strip is idempotent; the engine never sees a suffixed model (stripped before `_load_by_name`,
  `serve/server.py:9462-9463`).
- **Engine OFF-path**: `decide()` unreferenced from shipped engine code (grep) → with or without the flag, engine
  behaviour is byte-identical to base; the CMake registration (`engines/qfn/CMakeLists.txt:1787-1791`) copies the
  `fast_lane_test` idiom and builds nothing but a test.
- **Hygiene**: 5 commits (one per step + report); no Co-Authored-By/Claude/Assisted-by trailers; diff touches only
  the 7 files the report lists; no secrets; no repo-external paths in code.

## Tests run here (CPU only, one at a time) — all pass
1. `g++ -std=c++17 -Wall -Iinclude src/program/priority_reads_test.cpp` → `priority_reads_test: ok` (clean build,
   binary in `scratch/`).
2. `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority_reads` → **24 tests, OK** (matches report).
3. `g++ ... src/program/fast_lane_test.cpp` → `all passed` (header-include path intact).
4. `py_compile serve/server.py serve/test_priority_reads.py` + `import serve.server` → clean.
5. `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority` → **101 tests, OK in 127 s** — closes the
   report's open question 5: the R122 suite passes over the `check_request` / routing / `done:` edits, and its
   output shows the new unanchored `done: ... prio=normal` format.

## Left for the manager
- The report's GPU list stands unchanged (HIP + sm_61 build and CMake suite incl. `priority_reads_test`; the
  live-loop call site in `generate.cpp`; BGEN level plumbing; `prio=` on the engine's read/wait lines; reading the
  three `SAGUARO_PRIORITY_*` env names into a `Cfg`).
- `serve/test_dashboard` (report open Q3) — not run here (not among the plan-named CPU modules); the additive
  `by_priority` key looks inert (no JS reference), confirm on the box.
- Owner decisions: F2 (ship gated-but-un-wired vs hold for the wired follow-up), F3 (gate scope for the suffix /
  `done:` tag / `by_priority`), and the F1 fix should land before the night's tally is trusted for waits.
