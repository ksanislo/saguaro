# FIX-REPORT - no-hard-stalls: REVIEW-RESULT fixes

REVIEW-RESULT.md's verdict was FIX-FIRST on one correctness bug (finding 1) plus findings 2-3 as the pre-merge
fixes and 4-6 as nits.  Every finding is addressed below: fixed, or not fixed with the reason.  Constraints
observed: no GPU touched (no CUDA/HIP binary run, no engine, no server - only CPU-only Python tests and syntax
checks), nothing outside the worktree read/listed/written, one test module run at a time, commits named-path
with no attribution lines.  No C++ changed, so no engine rebuild was needed; serve/qfn_engine.py was not touched
(at all - the source+generator rule never came into play).

Commits (each fix, on `saguaro/q1-no-hard-stalls` on top of bd2ca4ebf):

- ef753ab90 FIX 1 - the gate runs the candidate engine (SAGUARO_TEST_EXE)
- 3fa3f6d94 FIX 2 - a degenerate run no longer PASSes the gate
- 6cfdafaa7 FIX 3 - the detector's bar is clamped at the gate's bar
- 8e0264788 FIX 4 - REPORT-no-hard-stalls.md leaves git (the plan's rule)
- 616c95733 FIX 6 - the card run's nits: restart retry, --batch guard, config argument
- a970281f3 FIX 2 follow-up - the agent's failure comment matches the new verdict (comment only)

---

## Finding 1 (HIGH) - the card run ignores SAGUARO_TEST_EXE: FIXED (ef753ab90)

`tools/card_tests/stall_gate_run.py` built the test copy with `CR.test_config(cfg, out, a.port)` - no `exe=` -
so `test_config` kept the config's own exe and every gate run silently measured the INSTALLED engine: the gate
could never pass or fail this branch's code, contradicting its own docstring, `stall_gate.sh` and the report's
GPU test 3.

Changed:

- `test = CR.test_config(cfg, out, a.port, exe=CR.test_exe(cfg))` - the shape `p40_repeatability.py` /
  `dflash_vs_mtp.py` use; `CR.test_exe` is now called in the file.
- The start-up line prints the exe the run actually started (`test.get('exe')` - the candidate when
  SAGUARO_TEST_EXE names one, the config's own otherwise), per cardrun's lesson that a PASS must never read as
  the install's engine passing.

## Finding 2 (MEDIUM) - the gate PASSed on a degenerate run: FIXED (3fa3f6d94, a970281f3)

`stall_gate_run.py` ended with `return 0 if ok and not any(e.startswith("restart") for e in errors) else 1`:
agent-turn errors (every request 400 because the ~90K prompt does not fit max_context, the engine dying
mid-run) were printed but never failed the run.  A run where all agents fail instantly produced zero detector
lines and `stall_gate.verdict` PASSed "never stalled" - green on a run that did no work.

Changed:

- New pure function `stall_gate.run_verdict(errors, turns_done, stalls, gate_ms)`: the stall verdict weighed
  with the workload's own health.  FAIL when the stall verdict fails, when the restart itself failed, when ANY
  workload error is recorded (any error that is not the restart's own - agent turns and the big-prompt build
  both count), or when no turn completed.  A degenerate run is now void, not a PASS.
- `stall_gate_run.py`: `agent()` takes a `done` list and appends one entry per COMPLETED turn; the run ends on
  `SG.run_verdict(...)`, printing a final `stall gate: FAIL - <why>` line when the workload is unhealthy (the
  detector-line report still prints whatever the verdict, as before).  A failed mid-run restart also sets
  `stop` so the agents leave their retries quickly (see finding 6).
- `tools/card_tests/test_stall_gate.py`: +7 checks pinning the new verdict - clean run passes; over-gate stall
  fails; under-gate stalls pass when the workload ran; agent errors fail a run that would otherwise PASS; zero
  completed turns fail; a restart error fails; the exact shape finding 2 names (16 agents fail instantly, zero
  detector lines) is void, not a PASS.

## Finding 3 (LOW) - no guard that the detector's bar sits at or below the gate's: FIXED (6cfdafaa7)

`stall_gate` fails a gap only if the DETECTOR said it, and nothing clamped `SAGUARO_STALL_WARN_MS` at/below the
gate: a run with `STALL_WARN_MS=5000` never sees a 2-5 s gap and PASSes by blindness.

Changed: `stall_gate_run.py` clamps `warn_ms = int(min(a.warn_ms, a.gate_ms))` right after parsing, says so on
stdout when it clamps, and arms the engine (and the start-up line) with the clamped value.  With bar == gate
the two thresholds agree (both exclusive: the engine's `stall_due` says `gap > warn_ms`, the gate fails
`gap > gate_ms`), so every gap the gate fails on is one the detector said.

## Finding 4 (LOW, process) - REPORT committed against the plan's rule: FIXED (8e0264788)

The review asked to decide which rule applies and make the state match.  The rule that applies is the PLAN's:
"never commit REPORT/PLAN files".  Three things agree against the previous commit's "the house way": the plan
itself; dev's own precedent 6138a04be ("dev: drop the task's report files", which deleted
REPORT-gguf-reader-clash.md); and the shared info/exclude that names REPORT-*.md (which bd2ca4ebf had to
force-add past).  REPORT-no-hard-stalls.md:143 - "Not committed (per the plan's rule ...)" - was therefore the
true statement and the commit was the anomaly.

Changed: `git rm --cached REPORT-no-hard-stalls.md` - the file is untracked (still in the worktree for the
manager to read; the info/exclude hides it from `git status`), which is what its line 143 always claimed.  The
PLAN stays uncommitted as before.  History was not rewritten (bd2ca4ebf stays); the fix is a new commit, per
the no-amend rule.

## Finding 5 (NIT) - the detector samples "decoding" only at an operation's exit: NOT FIXED (deliberate)

Why not:

- It is an engine change: the proposed per-operation "was anyone decoding during this op" latch lives in
  `BatchStallWatch`/`BatchStallPhase` wiring in `engines/qfn/src/program/generate.cpp`, which the off-card unit
  test does not cover (`stall_watch_test` pins the pure policy in `stall_watch.hpp`, not the generate.cpp
  wiring).  There is no CPU-only way to verify a change to that wiring, and this run may not touch the cards.
- The review's own assessment is "sound in the common case ... adequate for a diagnostic": the serve thread is
  the only thing that runs windows, so slots cannot START decoding during an operation; the suppressed case is
  an operation that ENDS the last decoding slot.  The mirror-image limitation is already conceded in the
  report's open question 5.
- Semantics need care (which gaps a latch would name, and the report should not guess): a wrong latch could
  name operations that did not hold the loop, which is worse than the current diagnostic for a gate whose whole
  point is naming the holder.

Left for the manager's card work: if a card run shows a gap that ended with a slot-retiring operation and no
line, the latch is the refinement - with a card to verify it on.

## Finding 6 (NIT) - card-run heuristics: three cheap parts FIXED (616c95733), one left to tuning

- **The restart ended every agent thread - FIXED.** An agent mid-request (or waking from a pause) when the
  engine stopped recorded an error and its thread EXITED, so the "burst of re-admissions" the plan's item 3 is
  about never happened - and with finding 2 fixed, every default run (restart on) would have FAILed on those
  errors.  `ask_turn_across_restart()` now retries the same turn every 5 s (up to 240 tries = 20 min, covering
  the restart's stop plus a model load; `CardServer.wait_ready` waits up to 1200 s) for any failure WITHOUT an
  HTTP answer - connection refused/reset, a truncated body (verified against Python 3.13's exception classes:
  URLError / ConnectionRefusedError / ConnectionResetError / RemoteDisconnected / IncompleteRead all retry).
  Two failures are deliberately NOT retried: an HTTP answer (`RuntimeError` from `CR.ask` - a 400 is a real
  workload failure, said once and failed by `run_verdict`) and a `TimeoutError` (the engine up and silent -
  that is the stall the gate is about, not the restart).  A failed `srv.restart()` sets `stop` so agents leave
  their retries.
- **`--batch` as the config's last arg IndexErrors - FIXED.** Now guarded the way cardrun.py guards a bare
  `--session-dir`: a bare `--batch` at the end gets its value appended instead of IndexError.
- **The config auto-picked as the newest `saguaro-*.json` - FIXED.** The config is now an optional argument
  (the shape every other card tool takes via `cardrun.parse_common`); the auto-pick stays as the default so the
  documented invocation keeps working, and the start-up line prints the config used, so a run can never be
  attributed to a model nobody named.  `stall_gate.sh` passes its arguments through, and its header documents
  the new form.
- **The restart TIMING (`restart_at * turns * 30 s`, ~45 s in at the defaults) - NOT CHANGED.** With the retry
  in, the burst happens whether agents are mid-request or in a pause when the engine stops, so the timing is a
  workload-shape choice, not a correctness bug - and the module docstring already says the manager tunes the
  workload on the card (RESTART_AT is an environment knob).  Changing the formula unmeasured on a card would
  be a guess.

---

## Tests run (all CPU-only, one at a time, `CUDA_VISIBLE_DEVICES=` empty)

- `tools/card_tests/test_stall_gate.py`: **Ran 18 tests ... OK** (11 existing + 7 new for `run_verdict`), run
  after finding 2 and again after finding 6.
- `py_compile` on `stall_gate_run.py` and `stall_gate.py`: clean, after every edit.
- `stall_gate_run.py --help` and a missing-config invocation: the new optional `config` argument parses, old
  invocations still parse, a bad config path exits 2 with a clear line (no server started - this ran before
  any CardServer).
- Exception-class check for the retry helper on this interpreter (3.13.5): the retried / not-retried split is
  as designed (see finding 6).
- NOT re-run, because nothing they cover changed: `stall_watch_test` (the detector - no C++ touched) and
  `tools/test_settings_doc.py` (docs - SETTINGS.md untouched).  The review's green results for both stand.

## GPU tests left to the manager (none run here - the cards serve other work)

The report's list stands, with these updates from the fixes:

1. **Detector on the cards** (report GPU test 1) - unchanged.
2. **CASE 12-07 reproduction, ~200K rejoin** (report GPU test 2) - unchanged (`--big-tokens 200000`).
3. **The release gate** (report GPU test 3) - **now runnable as documented**: finding 1 fixed, so
   `SAGUARO_TEST_EXE=scratch/build-no-hard-stalls/qfn/saguaro-qfn ./tools/card_tests/stall_gate.sh` measures
   THIS branch's build; the review's "treat a PASS with non-empty run errors as void" caveat is now automatic
   (finding 2: such a run FAILs).  New behaviour to expect: the config can be named as the first argument; the
   start-up line prints the config and the exe; a `--warn-ms` above the gate is clamped with a notice; a failed
   turn or a zero-turn run FAILs with a reason; the mid-run restart now produces the re-admission burst instead
   of killing the agents.
4. **SAGUARO_TURN_SAVE_QUIET A/B** (report GPU test 4) - unchanged; the mid-run restart caveat noted by the
   review still applies (a restart with QUIET on loses turns captured only at quiet batches).
5. **Greedy identity, switches on vs off** (report GPU test 5) - unchanged.
6. **Sibling-branch work** (eidle TIMER nonblocking, slot-takeover/incremental grow) - unchanged.
7. Added by this fix pass: when the manager runs the gate, a FAIL line "the workload did not run clean" or
   "no turn completed" means the RUN was degenerate, not that the engine stalled - check the printed run
   errors first (a 400 points at max_context vs the ~90K prompt; connection errors after the restart point at
   the restart budget, `_RESTART_RETRIES` / `_RESTART_RETRY_S` in stall_gate_run.py).

## Note on this file

The plan says "never commit REPORT/PLAN files" (finding 4's rule, now enforced for REPORT-no-hard-stalls.md).
FIX-REPORT.md is committed because the operator's instruction for this run explicitly says to write and commit
it; the plan's rule otherwise governs the task's REPORT-*/PLAN-* files.