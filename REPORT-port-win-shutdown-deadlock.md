# REPORT-port-win-shutdown-deadlock - the Windows serve shutdown / pump-thread deadlock class from basalt, ported

Plan: PLAN-port-win-shutdown-deadlock.md. Base: HEAD 39e2655b4f (saguaro/release/1.3.5 lineage, 1.3.6-dev) on branch
saguaro/q1-port-win-shutdown-deadlock. Source read: jesdga95/basalt (MIT, Copyright (c) 2026 Jesús Gulfo), fresh
clone at scratch/basalt (main 651187983-era; the worktree started without it - the plan's three commits and the two
docs PRs were not in any ref, so per the up-basalt-1209 precedent they were fetched into scratch/). No code copied -
the shapes were re-implemented for our drivers; credited in NOTICE.md and the first commit body.

## The three upstream commits and the two docs PRs

- **720f7f35c** `fix(windows): avoid BufferedReader.close() deadlock when pump threads stay blocked on zombie
  pipes` (serve/engine/process.py + tests): on shutdown basalt joins the stdout/stderr pump threads, then closes
  stdin/stdout/stderr/log - but if a pump is STILL alive (join timed out; on Windows a pipe can outlive the engine
  because a helper child inherited the write end), closing the BufferedReader under the blocked reader hangs the
  close. Fix: keep the pump handles, join with timeout, and close each stream only when its reader has ended.
- **c9b7991e5** `fix(windows): bypass DllMain deadlock via TerminateProcess hard_exit and prevent duplicate engine
  spawn on zombie PermissionError`: (a) `TerminateProcess` raises `PermissionError` (WinError 5) when the child is
  stuck in `ExitProcess` (STATUS_PROCESS_IS_TERMINATING) or exited concurrently - terminate/kill must swallow that
  and still wait, and a process still running at the end of the shutdown raises `EngineStuck` rather than reporting
  success; (b) the start-retry path checks `poll()` after its wait and raises `EngineStuck` ("still releasing
  GPU/RAM") instead of spawning a second engine beside a zombie; (c) the handler/service map `EngineStuck` to a 503.
  Its C++ half (`hard_exit` bypassing `DllMain(DLL_PROCESS_DETACH)` on CUDA/WDDM DLLs) is engine-side, see below.
- **bfc632c4e** `platform: a Windows pipe wait polls every millisecond within 2 s of the last bytes` (src/
  platform/process.cpp `pipe_wait_readable`): a latency fix in the ENGINE's C++ pipe wait (high-resolution
  waitable-timer burst polling instead of the 15.6 ms timer tick). No Python-side counterpart - see "Not ported".
- **docs PR 2122** (Windows' CUDA `bin\x64` runtime folder on PATH; the `--python` default on Windows) and **docs
  PR 2125** (the RAM guard's Windows rule: 10 s below the reserve counted as critical, since
  `memory_stalls()` reads nothing there): docs-only, about basalt's own docs/help text. Read as context; neither
  has a shape in our serve/server.py or serve/qfn_engine.py (our docs describe our own install; our RAM guard is a
  different mechanism). Nothing to port.

## The audit - matching shapes in our tree

`serve/qfn_engine.py` (the QFN driver, `StrataEngine`) had all of the Python-side shapes; `serve/server.py`'s line
driver (`StrataEngine`) had one of the five:

| # | shape (upstream) | our site | verdict |
|---|---|---|---|
| 1 | close() under a live pump (720f7f35c) | qfn_engine.py `close()`'s finally: `pump.join(2)` then UNCONDITIONAL `proc.stdout.close()` + `log.close()` | FIXED |
| 2 | untracked stderr reader (720f7f35c) | qfn_engine.py `__init__`'s piped-log `logctx.copy_lines` thread - fire-and-forget, never joined; `close()` closed the log under it | FIXED (kept as `err_pump`, joined, gates the log close) |
| 3 | refused kill slips to success (c9b7991e5) | qfn_engine.py `close()`: `proc.kill()` inside the QUIT-failed handler - a `PermissionError` escaped to the outer `except OSError: pass`, skipping the reap loop: close() returned "done" while the zombie held the GPU | FIXED (kill wrapped, wait runs either way; the wait loop also catches `OSError`) |
| 4 | duplicate spawn on a zombie (c9b7991e5) | qfn_engine.py `__init__`'s failed-start path (kill + `wait(5)`, then transient retry or `EngineDied`) and `restart()`'s retry loop (`wait(60)` then `__init__` again): neither checked whether the failed engine was still RUNNING | FIXED (both raise `EngineStuck` "the engine is still releasing GPU/RAM; retry starting after it exits") |
| 5 | EngineStuck escapes as a dropped connection (c9b7991e5's handler half) | server.py `_llamacpp_model`'s `/models/unload`: `svc.unload()` -> qfn `close()` can raise `EngineStuck`, which is none of do_POST's except clauses - the client got a dropped connection (pre-existing; my #3/#4 fixes make the raise more likely, so it is closed here) | FIXED (503 with the one line) |
| - | line driver's close/stop/restart | server.py `StrataEngine`: `close()`/`stop()` never close a pipe (nothing to close under a pump), `__init__` has no retry loop, and every `kill()` site (`stop` :1962-era, `_end`, `restart`, `close`) already catches `OSError` | NO CHANGE NEEDED |
| - | the 1.3.6 shutdown-inflight fix | parts 1-6b (29755c2b2b .. f4649808e4) are in the base; the port touches none of their sites (the pipe-close rules, the stopping-503s and the clean-stop answers stand) | UNTOUCHED |

## What changed

Commit 1 (0e63b8bd23) - `serve/qfn_engine.py`, `serve/server.py`:
- `qfn_engine.py __init__`: `self.err_pump` added to the per-start reset; the piped-log `copy_lines` thread kept by
  name; the READY reader kept by name (`ready_pump`). The failed-start path now: kill (its `OSError`/WinError 5
  swallowed with a comment), `wait(5)`, `ready_pump.join(2)`, and **`poll() is None` -> `EngineStuck`** before any
  retry or `EngineDied`; stdout/log closed only when `ready_pump` has ended.
- `qfn_engine.py close()`: the kill after a failed QUIT is wrapped (`except OSError: pass`, wait runs either way);
  the reap loop's `except` widened to `(subprocess.TimeoutExpired, OSError)` so a refused kill can no longer skip
  the wait and slip past `finally` as a silent success; `finally` joins `err_pump` too and closes stdout only when
  the stdout pump ended, and the log only when BOTH readers ended (stdin still always closed - no Python thread
  reads it).
- `qfn_engine.py restart()`: after the failed start's `wait(60)`, `poll() is None` -> `EngineStuck` (basalt's exact
  guard, same message) instead of another `__init__` beside the running engine.
- `server.py _llamacpp_model`: `/models/unload` catches `QE.EngineStuck` (lazy import, as elsewhere in the file)
  as a 503 carrying the one-line reason.

Commit 2 (0967852772) - `serve/test_exit_save.py`: 8 new tests (18 total), fakes only - no process is spawned, no
GPU touched.

Commit 3 (ea291c876a) - CHANGELOG.md (one line under 1.3.6) + NOTICE.md (basalt credit: repo, commits, MIT, author;
"idea ported, no code copied").

**Output bits: unchanged.** No engine code, no sampling, no parsing changed; the only behavioural deltas are in
error paths that previously hung, mis-reported success, or double-spawned - all on shapes that need a Windows
zombie child or a still-blocked reader to fire. On Linux every new branch is unreachable in practice: a SIGKILLed
engine is reaped long before the 5 s/60 s waits end, and a pipe its process exited closes (EOF) so the pumps end
and their streams are closed exactly as before.

## Tests run (CPU-only, CUDA_VISIBLE_DEVICES empty, one module at a time)

- `python -m unittest serve.test_exit_save` - **18 tests OK** (7.8 s): the 10 pre-existing (budget/release rules,
  config key, supervisor spans, the four close() shapes) plus the 8 new:
  - `Close.test_a_live_pump_keeps_its_pipe_and_the_log` / `test_a_live_err_pump_keeps_the_log` /
    `test_a_finished_pump_lets_the_streams_go` - `BlockedStdout` (a pipe a reader thread stays blocked on) and
    `TrackedStdout`/`FakeLog` record what close() touched: live readers' streams and the log are left to the
    threads; a finished pump's streams go.
  - `Close.test_a_refused_kill_is_waited_for` / `test_a_refused_kill_that_never_ends_is_engine_stuck` -
    `PermissionError(5)` from kill(): waited out, success when the child ends anyway, `EngineStuck` (engine kept)
    when it never does - the old code returned success in the second case.
  - `StartGuard.test_init_raises_when_the_engine_will_not_end` / `test_restart_raises_instead_of_trying_again` /
    `test_restart_tries_again_when_the_engine_is_gone` - the duplicate-spawn guards, with `popen`/`__init__`
    mocked and a `StubProc` that never ends.
- Compile checks: `python -m py_compile serve/qfn_engine.py serve/server.py` - clean.

## GPU tests left to the manager (none run here)

- A Windows box with a card: start Qwen4/Flash-Next, unload mid-save (`/models/unload` or idle unload), and the
  stuck-engine shapes - the pre-fix hangs were `BufferedReader.close()` under a blocked pump and a duplicate engine
  after a WinError 5; verify the 503 lines appear and no second `saguaro-qfn` process spawns (Task Manager /
  `Get-Process`).
- Linux regression sweep (CPU behaviour of the drivers, no cards): the modules that exercise close()/restart()/
  unload paths - `serve.test_exit_save` (done), plus at the manager's discretion `serve.test_restart_recovery`,
  `serve.test_engine_stopped`, `serve.test_model_api`, `serve.test_load_crash` - none were run here because the
  run brief limits this session to the modules the work covers, and the plan names no others.

## Open questions

1. **basalt bfc632c4e (the engine-side Windows pipe-wait burst polling) has no counterpart here and was NOT
   ported**: our engines have no `pipe_wait_readable`-shaped wait - `engines/qfn/include/strata/core/async_log.hpp`'
   `pipe_available()` is a non-blocking availability check in the drain thread, not a poll-with-sleep wait, and the
   QFN engine's stdin reader blocks in `readline` (the OS wakes it on data). If a Windows latency complaint about
   per-command pipe waits ever lands, the waitable-timer idea applies to whatever wait we add then; porting it
   pre-emptively would mean inventing a wait we do not have.
2. **basalt c9b7991e5's C++ half (`hard_exit` - `TerminateProcess(GetCurrentProcess())` bypassing
   `DllMain(DLL_PROCESS_DETACH)` on loaded CUDA DLLs) is engine-side and out of the plan's two-file scope.** Our
   engines' abrupt-exit paths (`_Exit` after a fatal verify ERR, P124s and friends) still go through the UCRT
   teardown; if a Windows card-test ever shows the engine itself hanging in `ExitProcess` (the child state that
   makes the server-side fixes above fire), that is the follow-up - it belongs in engines/qfn's C++, with its own
   plan.
3. The idle-unload background thread (`server.py`, `threading.Thread(target=svc.unload, ...)`) still lets an
   `EngineStuck` die as a thread traceback (pre-existing, log-only, no client waiting); left as is - the fix would
   be a retry-with-backoff policy decision, not a deadlock fix.
4. `serve/qfn_engine.py __init__`'s guard IS unit-tested directly (`StartGuard.test_init_raises_when_the_engine_
   will_not_end`: mocked `popen`, an engine that never ends, `EngineStuck` after exactly one spawn). What is not
   unit-tested is the transient-retry recursion itself (the second `StrataEngine.__init__` from inside the first,
   after a transient failure whose engine DID exit) - it needs real spawns; the guard now sits before that
   recursion, so the tested shapes are the ones that reach it.

Boundary: everything written is under this worktree (the basalt clone in scratch/, gitignored); network reads were
the `git clone` and two `gh pr view` calls; /data/llm/ref and every other path untouched; no GPU command run.