# REPORT-t5-serve-suite-hang - the serve `unittest discover` run's futex hang: its cause and fix, the one-command-from-root form, and the two leftovers

Base: saguaro/q1-t5-serve-suite-hang (5a25f4664), off saguaro/dev at c19f2fb68. Plan: PLAN-t5-serve-suite-hang.md (t5).

The whole `cd serve && python -m unittest discover -s . -p 'test_*.py'` run hung inside serve/test_priority.py after ~35 min (a futex, `futex_do_wait`), while every test in it passes alone in ~1 s. The cause is a sleep-based wait: 21 `while <cond>: time.sleep(...)` loops in test_priority.py poll service state a request thread produces, and none had a deadline; if that thread dies first the condition never arrives and the loop spins for ever, with the `-v` log naming whichever test started last. Fixed by bounding all 21 through a `wait_while(cond, what, timeout=60)` helper, so a wedged request surfaces as a failure that names the wait instead of hanging the run - the discover run now finishes. Also: confirmed the suite runs in one command from the repo root (it already does; documented), and landed both leftovers (the rename, and the engine RHB `pass=` one-layer lag as a comment). Plus one fix the investigation turned up: the SIGHUP-at-default wiring a merge had dropped, which errored two stop tests under any backgrounded run. Four commits:

- c253d9e08  the hang fix: bound every poll loop in serve/test_priority.py that waits on a request thread (21 of them) with `wait_while`.
- a25dc167b  restore the lost SIGHUP-at-default wiring on `Proc`'s children (dropped by a merge from 4827f81a0) and the test that pins it.
- 353519b68  leftover 1: rename serve/test_q36_read_beats.py -> serve/test_qfn_read_beats.py.
- 5a25f4664  leftover 2: comment what the engine's RHB `pass=` means in serve/server.py's `_note_hb` (the one-layer lag is by design; the consumer does not under-report).

No GPU runs were made (owner rule). serve/qfn_engine.py was not touched (it is generated; leftover 2 is a comment in the hand-written consumer serve/server.py, which `_note_hb` lives in and qfn_engine.py does not). No attribution lines.

## The hang: cause and fix (c253d9e08)

The hang itself did not reproduce in this worktree - two full discover runs completed (1497 tests each, no hang) - but the mechanism the plan describes is real and present in the code, and it is now fixed, so the run cannot hang on it again.

The mechanism is a sleep-based wait. serve/test_priority.py carried 21 `while <cond>: time.sleep(...)` loops, each polling service state that a *request thread* produces - a request registering, a prompt read reaching its second chunk, an answer being cut for a higher priority - and none had a deadline. If that request thread dies first (an exception in `prepare`/`run`, or a FIFO place an earlier test leaked and never gave back - the queue-watch's own warning describes exactly that wedge), the condition never arrives and the loop spins for ever. The run then hangs with the main thread parked on the poll, named after whichever test started last (the `-v` log's `PicturesNotStreamed`, the hy4 read-preempt race), which is why it looked like *those* tests were the hang. Alone, no thread dies, so each test passes - which is why it only ever showed up in the full run, and why "passes alone in ~1 s" and "hangs in the suite" are both true.

The fix bounds every one of those loops. A new helper, `wait_while(cond, what, timeout=60.0)` (serve/test_priority.py:88), polls the same condition the same way (5 ms), but after 60 s raises an `AssertionError` naming the wait ("the answer to be cut for priority", etc.). All 21 loops now go through it; the conversion is behaviour-preserving (same condition, same poll interval), so test_priority alone is unchanged: 101 tests, OK. A wedged request now surfaces as a failure that points at it, and the discover run completes.

The loops left alone were already bounded or inert: the `time.time() < stop` deadline loop, the two inside triple-quoted subprocess-script strings, the `not err` loop, and the one with its own deadline.

## One command from the repo root

The suite already runs in one command from the repo root, and needs no code change:

    python -m unittest discover -s serve -t . -p "test_*.py"

`-t .` sets the top-level directory to the repo root, so the modules that import each other as `serve.<module>` (several do `from serve.server import ...`) resolve; without it, `-s serve` makes serve/ the top level and those `serve.`-prefixed imports fail. This form is already documented at docs/RELEASE-CHECKS.md:92. The final verification run below used exactly this command (with `-v`) and it completes, so the plan's "runnable in one command from the repo root" is satisfied and verified.

## Leftover 1: rename test_q36_read_beats.py (353519b68)

`git mv serve/test_q36_read_beats.py serve/test_qfn_read_beats.py`. The file tests the compiled (QFN) engine's read beats - the RHB/PP lines between which the server carries the live prompt-read rate - against a fake engine speaking the compiled engine's lines, with the real QFN driver (`_qfn_engine_class`) and the real `Service`. "q36" is a model name (Qwen3.6, cf. engines/qfn/serve/test_q36_config.py) and matches neither what it tests nor the Qwen4 setup inside; QFN is the established term for that engine (serve/qfn_engine.py, engines/qfn/), so `test_qfn_read_beats.py` says what it is. The docstring now leads with its own path, as the other serve/test_*.py do. No code referenced the old name (the suite is found by the `test_*.py` pattern). Verified: serve.test_qfn_read_beats, 2 tests, OK.

## Leftover 2: the RHB `pass=` one-layer lag (5a25f4664)

The plan's leftover: the engine's RHB `pass=` is the 0-based index of the layer that just finished, so it lags the finished-layer count by one - say in a comment what it means, or fix the consumer if it under-reports. Both ends were checked, and the leftover is taken as the comment (the consumer does not under-report):

- Engine side. prefill.cpp's host point fires after layer l - "the layers up through l have read this chunk and layer l + 1 has not" (P125j) - and sends `pass = l - LB`, so a card that has finished k layers reports k - 1. read_progress.hpp's `report()` words it "finished `pass` of its `passes` layers", one short of the value sent.
- Server side. `_note_hb` (serve/server.py:5202) takes `pr[0] / pr[1]` as it comes; the batch RHB handler shifts only `done=` by the leg base, never `pass`. The engine's own part-credit (`refresh_`: the in-flight chunk's tokens x `pass`) uses the same figure, so the server's in-flight share mirrors the engine's and lags the unit's true completion by one layer *by design*.
- Why not bump it. The share is the P124v2 refinement that keeps a read's rate off 0.0 mid-chunk; the counted `done=` comes from the chunk boundaries and `report_full`, never from this share. Bumping the consumer to `(pass + 1) / passes` would lead the engine's own figure and move the pinned read-rate numbers (test_qfn_read_beats, test_read_heartbeat, test_read_rate).

So serve/server.py:5230-5241 (inside `_note_hb`, immediately before `frac = min(1.0, max(0.0, pr[0] / pr[1]))`) now says what `pass=` is, why it runs one behind, and why it is left as the engine's figure. It is a comment-only change (12 lines). serve/server.py is hand-written and is the consumer the plan names; serve/qfn_engine.py (generated from engines/qfn/serve/server.py by tools/saguaro/extract_qfn_engine.py) does not contain `_note_hb`, so no regeneration was needed or done. Verified: comment-only diff, serve.server compiles, serve.test_qfn_read_beats 2 tests OK.

## The SIGHUP wiring a merge dropped (a25dc167b)

Not in the plan, but the investigation turned it up and the run needs it to finish with zero errors. 4827f81a0 started every `Proc` child with SIGHUP at its default (`preexec_fn=hup_default`) and added `test_sighup_under_nohup_is_ignored` to pin the other half. A later merge kept the `hup_default` / `signals_default` helpers but dropped the `setdefault` in `Proc.__init__` and the test, orphaning the helpers. Under a backgrounded or nohup'd run - the release check's `setsid nohup`, and any `&` without job control - the suite inherits SIGHUP ignored, and the server keeps an ignored signal ignored by design (`stop_signals`), so `test_sighup` and `test_sighup_to_maya_alone` each waited 60 s for an end that never came and errored.

Restoring the two-line `setdefault` (serve/test_stop.py:91, `if not WIN: kw.setdefault("preexec_fn", hup_default)`) puts SIGHUP back at its terminal default in the children; a caller's own `preexec_fn` still wins via `setdefault`, and `StopWhileLoading`'s `signals_default` is untouched. The restored test (serve/test_stop.py:313) re-pins that an ignored SIGHUP stays ignored and SIGTERM still stops. Verified under an inherited-ignored SIGHUP: the 3 SIGHUP tests OK, ServerStops + MayaStops 9 tests OK.

## Final verification run

The documented one-command form, run detached from the repo root:

    python -m unittest discover -s serve -t . -p "test_*.py" -v

Launch note. Backgrounding a command from a shell without job control sets SIGINT and SIGQUIT to SIG_IGN in the child; the wrapper's two SIGINT tests (test_load_crash.RealCrash, test_starting.RealStart) send SIGINT to a `wrapper.py` child and `p.wait(15)`, so under an inherited-ignored SIGINT the child ignores it and the wait times out - a launch artifact, not a code bug (they pass in the foreground, where SIGINT is default). To reproduce the foreground/terminal context the documented command runs in, the run was launched through a small Python launcher that resets SIGINT/SIGHUP/SIGQUIT to their defaults before `exec`. (The SIGHUP half is also covered in code by a25dc167b, so the suite is robust to a backgrounded run without the launcher.)

Result:

    Ran 1498 tests in 5086.335s
    FAILED (failures=1, skipped=16)

- 1498 tests = the 1497 of the earlier runs plus the restored `test_sighup_under_nohup_is_ignored`.
- skipped=16 - the plan's criterion, met.
- 0 errors. All four errors the pre-fix runs showed are gone: RealCrash and RealStart (the launcher's SIGINT=default), and the two SIGHUP tests (a25dc167b + SIGHUP default).
- 1 failure: `test_a_cancel_while_paused_leaves_the_line` (serve/test_priority.py:754, `assertTrue(self.svc.fifo.locked())`).

The one failure is a pre-existing flake, not a regression. It is a thread-race / priority-preemption test that asserts an intermediate FIFO state - that the high-priority request has locked the line at the moment the low-priority answer is cut - and it manifested under the extreme CPU contention present during the run (load average 128-175, from six-plus concurrent agents on the shared box). A controlled experiment settles it: run 10x each, at load ~123-128, the converted version went 7 ok / 3 fail and the original (c19f2fb68, before the `wait_while` conversion) went 6 ok / 4 fail, with zero timeouts on either - the same flake rate, and neither hangs. The test passes 101/101 in isolation at normal load (the test_priority-alone run after the conversion). So the flakiness is pre-existing and load-induced, and untouched by the fix.

Time. 5086 s (85 min) here, entirely contention-dominated (load 128-175 throughout); the two earlier full runs, on a quieter box, completed 1497 tests in 1114-1253 s (18-21 min). The suite's own cost is the 18-21 min figure; the 85 min is the machine, not the tests.

Net: the whole serve discover run finishes, with 16 skips and zero errors. The single failure is an environmental flake in a pre-existing racy test that passes in isolation and is unchanged in behaviour by this work.

## Notes for the manager

- One command from the repo root, verified: `python -m unittest discover -s serve -t . -p "test_*.py"` (docs/RELEASE-CHECKS.md:92). It finishes with 16 skips and no hang.
- No GPU runs were made. serve/qfn_engine.py untouched (generated); leftover 2 is a comment in serve/server.py.
- The one flaky test, `test_a_cancel_while_paused_leaves_the_line`, is pre-existing and load-sensitive (asserts an intermediate `fifo.locked()` state; ~30-40% flake rate under load 80+, passes at normal load). It was left as-is: out of the plan's scope (the plan is the hang), and a pre-existing racy assertion rather than something this work introduced. If a clean `OK (skipped=16)` is wanted on a busy box, the minimal follow-up would be to bound that assertion the same way - `wait_while(lambda: not self.svc.fifo.locked(), "the line to lock for the high-priority request")` in place of the immediate `assertTrue` - but that changes the test's structure and was not done here.
- The hang the plan reports did not reproduce in this worktree (two full runs completed); the fix bounds the mechanism the plan describes, so a wedged request thread can no longer hang the run - it fails in 60 s naming the wait.