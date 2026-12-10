# REVIEW-RESULT - port-win-shutdown-deadlock (cycle 2)

VERDICT: MERGE

Reviewed `git diff 39e2655b4f3203054c50a5efaefec470f6b6af8c..HEAD` (f0f6e7a9d2) against
PLAN-port-win-shutdown-deadlock.md, REPORT-port-win-shutdown-deadlock.md and the previous
REVIEW-RESULT's findings, with FIX-REPORT.md's four fix commits (93a57019eb finding 1 + nit 5,
3021b77f34 finding 2, 19528f2d44 nit 3, cd52f73358 nit 4) and f0f6e7a9d2's FIX-REPORT. Read-only
review: no code edited, nothing but this file written. Run here, CPU-only, `CUDA_VISIBLE_DEVICES`
empty, one module at a time: `python -m unittest serve.test_exit_save` - 24 tests OK (10.3 s,
matches FIX-REPORT); `python -m py_compile serve/qfn_engine.py serve/server.py
serve/test_exit_save.py` - clean. No GPU command run.

This cycle's question was whether the five previous-cycle items are closed correctly and whether
the fixes introduced anything new. They are: both FIX-FIRST findings and all three nits are fixed
exactly as the review asked, the new tests genuinely discriminate (verified below against the
pre-fix code), and I found no new correctness bug, no lock/interleaving issue, no Linux-behaviour
change and no scope creep in the fix commits.

## The five previous-cycle items - verified fixed

1. **The dropped-connection twin site - FIXED correctly.** `QE.EngineStuck` is now caught once in
   `_mapi_post` (serve/server.py:9323-9326, lazy import at :9292), answered `503 {"error": str(e)}`
   in the Ollama plain shape, with the neighbouring clauses' `answer_started` re-raise guard
   (:9324-9325 - EngineStuck is a RuntimeError subclass, so it cannot be caught by the
   RecursionError/ValueError clauses above it, :9315-9322). This covers the `keep_alive: 0` unload
   at serve/server.py:9520 (inside `_mapi_chat`, called from `_mapi_post`'s try at :9313-9314) and
   every future unload caller under `do_POST`; `/models/unload`'s own handler
   (serve/server.py:9207-9212) is untouched and still answers. `/api/delete` never reaches the
   engine (`_mapi_delete` -> `svc.delete_installed`, serve/server.py:9328-9338), so the claim in
   FIX-REPORT holds.    Pinned by `UnloadStuck` (serve/test_exit_save.py:463-485) against both sites.

2. **The line driver's duplicate-spawn shape - FIXED correctly.** `restart()` now raises
   `EngineDied("the engine is still releasing GPU/RAM; retry starting after it exits")` when
   `poll() is None` after the kill and the 20 s wait (serve/server.py:2176-2182) - before
   `wait_gpu_release` and before the spawn, failing fast, the same shape and words as the QFN
   driver's guards (serve/qfn_engine.py:1050-1054, :1507-1512). `EngineDied` is the line driver's
   own class (serve/server.py:898, a RuntimeError subclass) and every path answers it:
   `ensure_engine` turns any `RuntimeError` from `restart()` into a clean 503
   (serve/server.py:4481-4487, with the `START_RETRY_S` cooldown at :4470-4473 so a stuck shape is
   not hammered with kill+20 s waits), the request path catches `EngineDied` by name
   (serve/server.py:8167, :8694, :9597, :10229, :10620, :10712), and `_reload`'s
   `except Exception` (serve/server.py:4784-4786) folds it into the reload's own message. The
   refused kill's `OSError` is still caught and passed (serve/server.py:2171-2175) - the wait runs
   either way, exactly as basalt c9b7991e5. `stop()`/`_end()` deliberately unchanged: neither
   spawns, and their refused kills now surface as the clean 503 at the next start through this
   guard - sound. The raise sits before the routes cleanup (serve/server.py:2184-2186), but waiters
   on the old engine have their own `q.get(timeout=...)` (serve/server.py:2804, :2913), so none is
   held for ever. Pinned by `LineRestartGuard` (serve/test_exit_save.py:379-413).

3. **Nit 3 (the failed-start log gate) - FIXED correctly.** `__init__`'s failed-start path now
   joins `err_pump` (2 s, as `close()` does) and gates the log close on that thread
   (serve/qfn_engine.py:1055-1057, :1069-1070); the wrong `not ready_pump.is_alive()` condition is
   gone from the log gate. I re-verified the premise: `ready_pump` only queues lines
   (serve/qfn_engine.py:1464-1479) and `_session_note` never writes the log, so `err_pump` is the
   log's only writer there; stdout still goes on `ready_pump`'s end (:1063-1064), stdin always
   closes (:1059). The retry recursion reopens the log from the path (serve/qfn_engine.py:956,
   :1088), so closing it before the recursion is safe; the disclosed bounded corner (a helper child
   holding stderr keeps the old handle alive across retries, bounded by `START_RETRIES`, released
   when that thread ends) is as FIX-REPORT frames it. Pinned by `FailedStartLog`
   (serve/test_exit_save.py:416-460).

4. **Nit 4 (NOTICE over-credit) - FIXED.** NOTICE.md:26-30 now credits only 720f7f35c and
   c9b7991e5 - the two whose ideas were ported - matching CHANGELOG.md:24 and REPORT's open
   question 1.

5. **Nit 5 (no test for the server.py half) - FIXED.** `UnloadStuck` runs against the real
   server on the mock engine (`TM.Served`, serve/test_models.py:723-757, no GPU, no process
   spawned) with `svc.unload` patched to raise `QE.EngineStuck`: POST `/models/unload` -> 503 with
   the llama.cpp shape, POST `/api/chat` `{"messages": [], "keep_alive": 0}` -> 503 with the
   Ollama plain shape (serve/test_exit_save.py:473-485).

## The cycle-1 verdicts still stand at HEAD

- close()'s refused-kill fix (serve/qfn_engine.py:3227-3233 kill wrapped, :3241 reap loop catches
  `(TimeoutExpired, OSError)`, :3246-3247 `EngineStuck` with `proc` retained, cleanup skipped at
  :3253's `poll()` gate so the handle survives for a later retry); the close-under-a-live-reader
  gating (:3254-3271: pumps joined, stdout gated on the stdout pump, log on both, stdin always
  closed); the `__init__` and `restart()` duplicate-spawn guards (:1050-1054, :1507-1512 - the
  guard's raise passes through `restart()`'s `finally`, serve/qfn_engine.py:1520-1525, so
  `starting` clears and `slot_cv` is notified); the 503 handler at serve/server.py:9207-9212.
- **Locks:** no nested acquire anywhere in the diff - the joins and the new raises hold no lock;
  the line driver's guard raises before `_routes_lock` is taken (serve/server.py:2184); the QFN
  guard's raise unwinds through the `finally` that takes `slot_cv` (serve/qfn_engine.py:1523-1525)
  and its callers (`ensure_engine` serve/server.py:4482, `_reload` :4769, the request path :7558)
  hold no `slot_cv`.
- **stdout line interleaving:** no new stdout writes; the new branches only raise or answer HTTP.
- **Linux / normal-path parity:** every new branch needs a process that survives its
  kill-and-wait or a reader still blocked on a pipe - the Windows zombie shapes. The success paths
  are byte-identical (the gone-engine restart is pinned by `LineRestartGuard`'s second test and
  `test_restart_starts_again_when_the_engine_is_gone`; the finished-pump close by
  `test_a_finished_pump_lets_the_streams_go`; the finished-err_pump failed start by
  `test_a_finished_err_pump_lets_the_log_go`).
- **Generated-file rule:** moot and applied correctly - serve/qfn_engine.py:3 says "This file is
  the source: edit it directly", and 3b064de7d9 deleted `engines/qfn/serve` and
  `tools/saguaro/extract_qfn_engine.py` (both verified absent at HEAD); the run brief's
  generator paths name files that no longer exist.
- **Credit and CHANGELOG:** NOTICE.md:26-30 and the commit bodies credit jesdga95/basalt (MIT,
  720f7f35c/c9b7991e5, "idea ported, no code copied"); CHANGELOG.md:24 is one line under 1.3.6.
- **Commit hygiene:** each of the nine commits touches only its named paths (verified per-commit);
  no Co-Authored-By / Claude-Session / Assisted-by trailers; the worktree is clean; `scratch/` is
  gitignored (.gitignore:22). No secrets, no out-of-repo paths in the diff.

## Tests really exercise the change - verified independently

The 14 new tests across the two cycles assert the new behaviour with fakes only - no process is
spawned by any of them (`popen`/`__init__`/`wait_gpu_release` mocked, `end_leftover_engines`
mocked as the branch's own tests do), no GPU touched. Beyond re-running them green at HEAD (24 OK),
I checked they discriminate: in a throwaway worktree at the pre-fix 88f798b7c9 (removed again
afterwards) with HEAD's test file, the three fix-discriminating tests fail exactly as they must -
`UnloadStuck.test_ollama_keep_alive_zero_answers_503` errors (the exception matched no clause and
the connection dropped), `LineRestartGuard.test_restart_raises_when_the_engine_will_not_end`
errors (the old code spawned a second engine: `FileNotFoundError: 'fake/saguaro-glm'`), and
`FailedStartLog.test_a_live_err_pump_keeps_the_log` fails (the old code closed the log under the
live err_pump) - while the three normal-path pins pass on both. Cycle 1's eight tests were verified
to fail on the base by the previous review; the two cycles together cover every new branch.

## INFO (no action)

- The third `svc.unload()` call site - the streaming `keep_alive: 0` unload
  (serve/server.py:9604, `threading.Thread(target=svc.unload, ...)` in `_mapi_chat`'s `finally`) -
  lets an `EngineStuck` die as a thread traceback. Same class as the previous cycle's INFO 3 (the
  idle-unload thread, serve/server.py:4712-4715): the response has already been streamed, no
  client waits, the engine is stuck either way and the next request's path answers. Log-only, out
  of the diff's scope; noted so the manager's Windows list can watch for the traceback.
- FIX-REPORT's citation "serve/server.py:9285" for finding 1's lazy import is now :9292 - it was
  accurate at 93a57019eb and drifted with the +7 lines finding 2 added earlier in the file.
  Cosmetic.
- The two "### Saguaro 1.3.6 (unreleased)" headings (CHANGELOG.md:22 and the second below) remain
  as the previous review framed them: pre-existing, not this diff's to fix.

## GPU tests left to the manager (none run here)

- A Windows box with a card: start Qwen4/Flash-Next, unload mid-save (`/models/unload` or idle
  unload), and the stuck-engine shapes - the pre-fix hangs were `BufferedReader.close()` under a
  blocked pump and a duplicate engine after a WinError 5; verify the 503 lines appear and no second
  `saguaro-qfn` process spawns (Task Manager / `Get-Process`). (REPORT's list, stands.)
- The same stuck-engine unload through the Ollama path (POST `/api/chat` with `keep_alive: 0`) must
  answer 503, not drop the connection. (Added last cycle, now fixed and pinned.)
- A line-driver engine (the maya/glm/ik2/hy4/ling family) on Windows in the stuck shape - a refused
  `TerminateProcess` with the child holding the card - must answer 503 at the next request's
  `ensure_engine` and never spawn a second engine beside the zombie. (FIX-REPORT's addition.)
- Linux regression sweep at the manager's discretion, as the REPORT and FIX-REPORT list:
  `serve.test_restart_recovery`, `serve.test_engine_stopped`, `serve.test_model_api`,
  `serve.test_load_crash` - none run here; the brief limits this session to the modules the work
  covers, and FIX-REPORT statically checked each against the changes (the #351 / multi /
  restart-recovery tests reap their engines before `restart()`, so the new line-driver guard passes
  them as before).

Boundary: everything read and written stayed inside the worktree (the discrimination worktree was
`scratch/oldreview`, gitignored, removed with `git worktree remove` afterwards; temp files under
`scratch/tmp`); the only interpreter path used was the brief's `/opt/llm/saguaro/.venv/bin/python`;
no GPU command, no engine build, no sub-agents; only `serve.test_exit_save` was run, once, from the
main tree. Nothing edited but this file; committed by name past the shared info/exclude that names
it, the house way.