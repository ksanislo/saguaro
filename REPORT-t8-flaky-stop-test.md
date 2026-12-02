# T8 (1.2.6) - serve/test_stop.py ScreenStops.test_maya_killed flaky: REPORT

## What the test counts and why it could see one

`ScreenStops.test_maya_killed` starts the server through the setup screen (`Bridge.serve` ->
`run(parent_pipe=True)`), waits with `listening(port)`, samples `descendants(maya.pid)` **once**, and asserts
`len(tree) >= 2` (the server, and the fake engine as its child).

The race is in the **test**, not the stop path: `server.py` deliberately binds the port **before the engine
starts** - `serve_loading()` (serve/server.py:10305, issue #20: "bind the port before the engine starts, and
answer on it from the first second"), and the engine process is only spawned later by `StrataEngine(...)`
(the Popen at serve/server.py:2859), after the tokenizer import and the config/vision planning. So
`listening(port)` can return while the only process under `maya.pid` is the server: a sample in that window
gives `[<pid>]` and the assert fails `1 not greater than or equal to 2`. The stop itself is fine - the failing
assertion runs **before** `maya.kill()`, and it checks a start-up state, not a stop result. The server's stop
order needed no change (no stop-path bug).

`MayaStops.setUp` and `ServerStops.start` have the same expectation but are not flaky: they wait for the
server's `ready:` line, which `main()` prints only after `take_over()`, i.e. after the engine loaded. The
screen test cannot read that line (it pumps the screen, no pipe), which is why it used `listening()`.

## The change

serve/test_stop.py (only file changed, `ScreenStops.test_maya_killed`): after `listening(port)`, poll
`descendants(maya.pid)` every 0.2 s under a 30 s deadline until the expected count is there, then assert as
before. Same shape as `StopWhileLoading.run_case` (serve/test_stop.py:333-338). The check is **not weakened**:
with the fake engine it still requires at least two processes; it just waits for the state instead of
sampling once. Commit 6e950888c.

## Tests run (all CPU-only, this worktree; no GPU touched)

- Pre-fix loop: `python -m unittest serve.test_stop` x 20 -> **19 pass, 1 FAIL** (run 6), reproducing the
  report exactly: `AssertionError: 1 not greater than or equal to 2 : [898383]` at test_stop.py:457
  (logs scratch/pre_run_1..20.log, scratch/pre_loop_summary.txt).
- Post-fix loop: same, x 20 -> **20 pass** (scratch/post_run_1..20.log, scratch/post_loop_summary.txt).
  Each run: 20 tests OK, 1 skipped (the Windows job-object test, POSIX box).
- Environment: /opt/llm/saguaro/.venv (python 3.13.5, psutil 7.2.2, regex present -> FAKE_ENGINE active,
  so the flaky 2-process path is the one exercised).

## GPU tests for the manager

None for this change: serve.test_stop needs no GPU by design (fake engine), and nothing here builds or runs
GPU code. No GPU test was run or needed.

## Open questions

- None blocking. Note (not changed, stays the manager's call): `MayaStops.setUp`'s `assertGreaterEqual`
  (serve/test_stop.py:393) is safe today only because "ready:" implies the engine is up; if `ready:` were ever
  printed before the engine spawn, it would need the same polling. Left as is - the plan names the one flaky
  test, and its precondition is verified (FAKE_ENGINE was true in every run above).
