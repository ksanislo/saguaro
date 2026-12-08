# FIX-REPORT - no-hard-stalls: this round's REVIEW-RESULT fixes

This round's REVIEW-RESULT verdict was FIX-FIRST on one correctness bug (finding 1: the mid-run restart's 503
"the model is loading" wall is not retried, so every agent still running at the restart dies and the default run
FAILs on "workload error"), plus finding 2 (process) and findings 3-4 (nits).  Every finding is addressed below:
fixed, or not fixed with the reason.  Constraints observed: no GPU touched (no CUDA/HIP binary run, no engine, no
server - only CPU-only Python tests; the one new test binds an ephemeral 127.0.0.1 port INSIDE the test process,
no card, no engine), nothing outside the worktree read/listed/written, one test module run at a time, commits
named-path with no attribution lines.  No C++ changed and serve/qfn_engine.py was not touched (at all - the
source+generator rule never came into play), so the review's verified-build claim still stands for these commits.

Commits this round (on `saguaro/q1-no-hard-stalls`, on top of 1b3861a56):

- b1e4732f4 review FIX 1 - the restart's 503 loading wall retries, agents survive the mid-run restart
- 239527577 review FIX 3 - the stall gate is listed in RELEASE-CHECKS.md; the big prompt is refused before the run
- (this report) - FIX-REPORT.md rewritten for this round's findings

---

## Finding 1 (HIGH) - the 503 "model is loading" wall is not retried: FIXED (b1e4732f4)

The server's loading handler binds the port before the engine starts and answers every engine route - including
`/v1/chat/completions` - with `503 {"error": "the model is loading"}` + `Retry-After: 5` for the whole load window
(serve/server.py's `_loading`, until `take_over`).  `CR.ask` turned ANY HTTP status into a plain `RuntimeError`,
and `ask_turn_across_restart` re-raised every `RuntimeError` ("the server answered: a real failure") - so the
first retry inside the wall (which spans the minutes-long model load) killed every agent thread still running at
the restart, `run_verdict` FAILed the run on workload errors, and the re-admission burst the restart exists to
produce never happened.

Changed, per the review's fix shape (a status-carrying error rather than parsing the message text):

- `tools/card_tests/cardrun.py`: new `AnswerError(RuntimeError)` carrying `.status` and the server's body in the
  message (the same `HTTP <code> from the server: <reason>` text as before); `ask` raises it instead of a bare
  `RuntimeError`.  It IS a `RuntimeError`, so every existing caller is unchanged - `p40_repeatability.py` catches
  `RuntimeError`, `pause.py`/`end_marker.py` catch `Exception`, and none of them (or their tests) pins the
  exception's exact type or message beyond the status text, which is preserved.
- `tools/card_tests/stall_gate_run.py`: `ask_turn_across_restart` now catches `CR.AnswerError` BEFORE the generic
  `RuntimeError`: a 4xx is still a real workload failure, said once (the run's verdict fails on it); a 5xx is the
  server's OWN transient answer - the review's classification ("HTTP 5xx ... as retryable like the no-answer
  failures") - so it retries the same turn every `_RESTART_RETRY_S` (5 s, matching the wall's `Retry-After: 5`)
  up to the existing `_RESTART_RETRIES` (240 = 20 min, covering the stop plus a load, `wait_ready` allows 1200 s),
  and stops early when `stop` is set (a failed `srv.restart()`).  No-answer failures retry as before; a
  `TimeoutError` is still not retried (the engine up and silent is the stall the gate is about, not the restart).
  The module docstring, the retry-budget comment and the function docstring all say the wall is part of the window.
- `tools/card_tests/test_stall_gate.py`: +8 checks pinning it, as the review asked - a 503-then-200 sequence
  survives (and a 500 too), a 400 fails once and is not retried, the wall until the budget runs out fails, a 503
  stops at once when `stop` is set, no-answer failures still retry, a timeout is not retried; plus one check that
  `CR.ask` really raises the status-carrying error against a real local HTTP answer (503 then 200, ephemeral port,
  CPU-only).  The existing `run_verdict` checks are untouched alongside them.

Result: `Ran 26 tests ... OK` (the 18 existing + 8 new), CPU-only, run once.  The default run (restart on) now
survives its own restart: agents mid-request or mid-pause at the restart ride out the 503 wall and come back in
the burst; a run can only FAIL on workload errors if the engine genuinely never answers (budget out) or answers
4xx - both real failures the verdict should see.

## Finding 2 (LOW, process) - FIX-REPORT.md committed against the plan's rule: NOT REMOVED (this round's brief)

The review left the decision to the manager: accept it (and say so in the plan's terms) or `git rm --cached` it as
was done for REPORT-no-hard-stalls.md (8e0264788).  This round's brief explicitly says "write ./FIX-REPORT.md ...
and commit it", which is the manager's instruction for this run and overrides the plan's "never commit
REPORT/PLAN files" for this file - the same situation the previous FIX-REPORT recorded for its own run.  So this
file is committed again (rewritten, below), and the plan's rule otherwise governs the task's REPORT-*/PLAN-*
files, which stay untracked.  The shared info/exclude gap the review names (it names PLAN-/REPORT-/REVIEW-RESULT
but not FIX-REPORT.md) is left as-is: adding it while this round's brief says to commit the file would contradict
the brief; if the manager wants the plan's rule enforced here, `git rm --cached FIX-REPORT.md` follows the REPORT
precedent and hides it from `git status` without touching history.

## Finding 3 (NIT) - documentation inaccuracies: all three addressed

- **The `docs/RELEASE-CHECKS.md` citation (stall_gate.py:4) - FIXED by listing the gate (239527577).** The review
  offered "drop the citation or list the stall gate in RELEASE-CHECKS.md"; the stall gate IS a release check now
  (the plan's item 3), so it carries a row in the release-checks tool table (after `release_gate.py`): what it
  answers (the agent-like run, the 2 s bar, the detector's lines in the report) and "yes (the manager runs it)"
  for the GPU column.  `stall_gate.py`'s docstring citation is then true and the docstring is unchanged.  The
  stale test counts the review mentions in the same file (line ~100) are left untouched, per the review's own
  "cosmetic, no code asserts them".
- **The `parse_common` misstatement (old FIX-REPORT.md:122-123) - FIXED by this rewrite.** Stated precisely:
  `cardrun.parse_common` makes `config` and `--port` REQUIRED (cardrun.py:418-419); `stall_gate_run.py` does NOT
  take that shape - its `config` is optional (default: the newest `saguaro-*.json` in the repo root) and `--port`
  defaults to 8094/`PORT`.  The deviation is deliberate and fine (the documented invocation is bare
  `./tools/card_tests/stall_gate.sh`, and the start-up line prints the config and exe used, so a run can never be
  attributed to a model nobody named); the old report's justification misstated the convention it deviated from.
- **The `build_prompt` / `context_guard` polish - FIXED (239527577).** `build_prompt` sized the ~90K conversation
  with `/tokenize` but ignored the `max_model_len` it returns, so an oversized prompt answered a 400 mid-run and
  failed the verdict on a workload error (the old report's own troubleshooting note described that 400).  `main()`
  now runs `cardrun.context_guard` - the house rule the review names: refuse an oversized prompt BEFORE the run
  instead of a 400 mid-run - on the measured count against `/tokenize`'s `max_model_len` (the turn's 64 max_tokens
  and the default slack), and exits 2 with the reason ("lower --big-tokens to what the model's context fits")
  before any agent thread starts.  `context_guard` itself is already pinned by `test_card_checks.py`.

## Finding 4 (NIT) - sub-millisecond rounding blind spot: NOT FIXED (the review says so itself)

The review notes this "so the 'the two thresholds agree' claim is read precisely, not as a fix request", and
agrees the direction that matters is sound.  Why not changed:

- The detector prints the gap `%.0f` (generate.cpp:530), so a gap in (gate, gate+0.5) ms reads back as exactly
  the gate and PASSes - the information is lost at the print, before the gate parses it; no gate-side comparison
  can recover it.
- The window is sub-millisecond and exists ONLY when `--warn-ms` is clamped to the gate (the default bar 1000 <
  the 2000 gate, so the default run cannot hit it); every gate FAIL is still one the detector said (both bars
  exclusive), which is the claim that matters for the gate's correctness.
- The only fix is an engine-side print change (a decimal `%.1f`, which `STALL_RE` already parses) - touching the
  audited C++ and invalidating the review's verified-build state for a sub-ms window.  Not worth it; left as the
  review frames it: read the claim as "every gap the gate fails on is one the detector said", not exact agreement
  within 0.5 ms when the bar is clamped.

---

## Tests run (all CPU-only, one at a time, `CUDA_VISIBLE_DEVICES=` empty)

- `tools/card_tests/test_stall_gate.py`: **Ran 26 tests ... OK** (the 18 existing + 8 new for finding 1), run
  once after the fix.
- `py_compile` on `cardrun.py`, `stall_gate_run.py`, `test_stall_gate.py`: clean, after every edit.
- `stall_gate_run.py --help` and an import smoke of the three modules: OK (the new `CR.AnswerError` carries its
  status; no server started).
- NOT re-run, because nothing they cover changed: `stall_watch_test` (no C++ touched) and
  `tools/test_settings_doc.py` (SETTINGS.md untouched) - the review's green results for both stand.
- `tools/card_tests/test_card_checks.py` NOT run (the one-test-module rule); checked by inspection instead: it
  pins `health_status`, `answer_of`, `context_guard` and the pause verdicts, and its only "RuntimeError: HTTP
  500 ..." string is fixture text in a verdict test - nothing pins `cardrun.ask`'s exception type, and
  `AnswerError` is a `RuntimeError` with the same message, so its green result stands.

## GPU tests left to the manager (none run here - the cards serve other work)

The review's list, with these updates from this round's fixes:

1. **Detector on the cards** (report GPU test 1) - unchanged.
2. **CASE 12-07 reproduction, ~200K rejoin** (report GPU test 2) - unchanged (`--big-tokens 200000`); note the
   new pre-run guard: if the model's context cannot fit 200K + the turn's 64 + slack, the run now exits 2 with a
   reason BEFORE the agents start (that is the guard working - pick a model/context that fits, or lower
   `--big-tokens`).
3. **The release gate** (report GPU test 3) - the review's "run only after finding 1 is fixed" condition is met:
   `SAGUARO_TEST_EXE=scratch/build-no-hard-stalls/qfn/saguaro-qfn ./tools/card_tests/stall_gate.sh` now rides out
   the restart's 503 wall.  Confirm the restart produces the re-admission burst and the run ends on the
   detector's verdict, not on workload errors; a 4xx turn error or a budget-out 503 still FAIL the run, as they
   should (a real failure).
4. **SAGUARO_TURN_SAVE_QUIET A/B** (report GPU test 4) - unchanged; the crash-safety trade still applies (a
   restart with QUIET on loses turns captured only at quiet batches).
5. **Greedy identity, switches on vs off** (report GPU test 5) - unchanged.
6. **Sibling-branch work** (eidle TIMER nonblocking, slot-takeover/incremental grow) - unchanged.

## Note on this file

The plan says "never commit REPORT/PLAN files".  FIX-REPORT.md is committed because this round's brief explicitly
says to write and commit it (finding 2 above); the plan's rule otherwise governs the task's REPORT-*/PLAN-*
files, which stay untracked.