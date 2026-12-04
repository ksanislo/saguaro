# REPORT - F2: the server never recovers after its engine restarts fail

Branch saguaro/q1-f2-server-restart-stuck, base dev (73b6338cb). Server-side Python only; no engine binary built or
run, no GPU touched, nothing outside the worktree (scratch work under ./scratch/, not committed).

## What was wrong (the P40, 12-04)

The card was held by another program (e.g. ComfyUI); all three QFN engine restart tries failed. Two symptoms:

1. **The stuck server.** After the failed restarts the server sat at `max_context 0` and from then on EVERY request
   got 503 "the model is starting; try again in a moment" - only a manual server restart recovered it. Two causes:
   `Service.prepare` (serve/server.py) checked `max_context <= 0` and raised the 503 BEFORE `run()`'s `ensure_engine`
   could ever try to start the engine again; and QFN's `__init__` zeroes `max_context` before READY
   (engines/qfn/serve/server.py:1317), so after a failed restart it stayed 0. `known_ctx` ("survives a failed
   restart", engines/qfn/serve/server.py:1418, generated serve/qfn_engine.py:968) was written but never read by the
   shared server - the QFN standalone server's own prepare reads it (engines/qfn/serve/server.py:6051), which is
   where the idea came from; the shared server (the one a batch config runs, serve/server.py:43-46) never got it.
2. **The empty body.** The first request right after `kill -9` ended with an empty answer (0 tokens, finish
   "length") instead of a clear error. Root cause: exception classes. The QFN driver raises its own `EngineDied`
   (serve/qfn_engine.py:236) and the line driver raises `EngineStartFailed` (serve/server.py:921); the shared
   server's request-path handlers catch only the server's own `EngineDied` (serve/server.py:903) - plus ValueError
   and a few others. An uncaught driver exception escaped `do_POST`'s chain (serve/server.py:9396-9415) and
   socketserver dropped the connection: an SSE stream that ended with no events and no `[DONE]` (which the web app
   renders as an empty answer, finish "length") and, non-streaming, no body at all. #1527 had fixed this exact
   shape inside the QFN driver ("a RuntimeError there left the turn with no answer",
   engines/qfn/serve/server.py:1404-1405) but the shared server still had the two gaps: a failed restart escaping
   `ensure_engine`, and a death mid-request escaping `generate`.

## What changed

- **engines/qfn/serve/server.py** (the source; serve/qfn_engine.py regenerated with
  tools/saguaro/extract_qfn_engine.py, diff limited to `restart`): `restart()` restores the context the last good
  start reported (`known_ctx`) when its final try fails - the shape the line driver has had since #351
  (serve/server.py:2080) - so requests keep their limit, size themselves against it and reach `run()`, which starts
  the engine again instead of answering "the model is starting" for good.
- **serve/server.py**:
  - `Service.prepare` (:6152-6163): `max_context <= 0` is no longer a permanent 503. While a start is under way
    (`engine.starting`, #344) it answers "the model is starting" as before; otherwise the request is sized against
    the last known context (`engine.known_ctx`, or the one a failed restart kept) and reaches `run()` ->
    `ensure_engine` -> restart. The context-error messages below use that figure too.
  - `Service.ensure_engine` (:4001-4037): a failed start is remembered (`self._start_failure`, :3732 - reason and
    time). Within `START_RETRY_S` (:293, 30 s, `SAGUARO_START_RETRY_S` sets another, 0 disables) no request tries
    again: it gets a 503 with the reason and a countdown ("the engine did not start (...); trying again in about
    N s") - the plan's back-off. After the window a request tries to start the engine again. A failed start is now
    always raised as the server's `EngineDied` ("the engine did not start: <reason>"): the line driver's
    `EngineStartFailed` and the QFN driver's `EngineDied` / `EngineStuck` / `GpuBusy` are all RuntimeErrors, and
    every request-path handler turns the server's `EngineDied` into a clean 503 that carries the reason - the web
    page and API clients see why the last start failed instead of an empty body.
  - `QfnEngine` (the `_qfn_engine_class()` wrapper the shared server runs the QFN driver through): `_as_death`
    (:10999) re-raises a driver-class death as the server's `EngineDied`, carrying the crash page's fields
    (`exit_code`, `lines`). Applied at the three places a request touches the driver directly: `generate` (the
    whole iteration, so `EngineDied` / `EngineSilent` / `QueueWaitExpired` from `_send`, `_control`,
    `_take_control`, the admission wait and the slot queues all arrive as the server's class), `restart` (a
    mid-answer restart that fails - `Service._sliced`'s - ends with a clean 503) and the VLEND / VRECLAIM commands
    (`_vlen_command`).

## Files

- engines/qfn/serve/server.py (`restart`)
- serve/qfn_engine.py (regenerated - the generator's output, `[strata]` -> `[saguaro]` as always)
- serve/server.py (`START_RETRY_S`, `_start_failure`, `ensure_engine`, `prepare`, `QfnEngine._as_death` /
  `restart` / `generate` / `_vlen_command`)
- serve/test_restart_recovery.py (new)
- REPORT-f2-server-restart-stuck.md (new)

## Commits (one per step, as the plan asked)

- e27e1e9df qfn: a restart whose every try fails keeps the last context (F2 step 1)
- 91c8ae51b serve: a dead engine is a clean 503 with the reason, and a failed start is retried (F2 step 2)
- d44f9cd19 tests: the server recovers after its engine's restarts fail (F2 step 3)
- (this report)

## Tests run (CPU only, one module at a time, /opt/llm/saguaro/.venv/bin/python)

- **serve/test_restart_recovery.py - 5 tests, OK** (new; the plan's two cases, on both drivers the shared server
  runs, over HTTP with fake engines in the #351 / StaleDoneAfterErr pattern):
  - `test_cycle` (LineDriverRestartRecovery, QfnDriverRestartRecovery): a request answers (200, 2 tokens); the
    engine is `kill -9`ed and cannot start (the marker file - the card held): the request gets a clean 503 carrying
    the reason ("the engine did not start: the engine exited before it was ready"), never an empty body, and
    `max_context` survives the failed start; the card is released but within the back-off window: 503 "trying again
    in about N s" and no start tried (`alive()` still false); after the window: a request starts the engine and
    answers (200, 2 tokens). That is the plan's "3 failed starts then a request -> new start attempt -> success"
    (the QFN driver's three tries happen inside the first failed request's restart).
  - `test_dead_engine_restarts_on_request` (both drivers): the engine is killed and CAN start: the request that
    finds it dead gets the restarted engine's answer - the plan's "dead engine before a request -> restart, not an
    empty answer".
  - `EngineDiesMidRequest`: the fake engine SIGKILLs itself right after its GEN (the kill -9 / OOM-killer shape):
    503 "the engine stopped unexpectedly (exit code -9); the next request restarts it" - before the fix this was
    the driver's own `EngineDied` escaping every handler: a dropped connection / empty body.
- **serve/test_server.py - 220 tests, OK** (the shared server's module: #351 `FailedRestartKeepsContext`, issue
  #27 `EngineDeath`, #805 `NoRoomOrNoToken`'s DONE-0-"length" case, and the prepare / ensure_engine paths touched
  here).
- **serve/test_qwen4_yield.py - 2 tests, OK** (the plan's named fake-QFN-engine module: the regenerated
  serve/qfn_engine.py still drives it).
- **serve/test_vision_elastic.py - 25 tests, OK** (the VLEND / VRECLAIM path whose `EngineDied` raises are now
  converted).
- **serve/test_load_crash.py - 18 tests, OK** (the crash page's EngineStartFailed / batch-driver EngineDied
  handling, adjacent to `ensure_engine`).
- **Not run: engines/qfn/serve/test_lifecycle.py** (the plan's other named module) and the rest of engines/qfn's
  test modules - they cannot be imported in this repo: engines/qfn/serve/server.py imports `serve.turbo_live`
  (:85), which is not in this subtree (pre-existing - the ImportError is at import time, before any code changed
  here; `git ls-files engines/qfn` has no turbo_live). They belong to the QFN project's own checkout; the card run
  below covers the QFN driver on real hardware.

No GPU: no engine or CUDA/HIP binary run, no nvidia-smi, nothing loaded onto a card. serve/qfn_engine.py is the
generator's output (regenerated after the source edit; the diff is the `restart` change only).

## GPU work left to the manager (the card test)

On a P40 box with a QFN model (the 12-04 setup). No rebuild - server-side Python; a server restart picks it up.

1. **kill -9, card free**: server up, a request answers (200). `kill -9 <engine pid>` (the engine's own pid - the
   `saguaro-qfn` process, not the server's), then a request right away: the server log shows "the engine had
   stopped (exit code -9); starting it again (a minute or two) ..." and the request answers 200 after the restart.
   Repeat 5x; no request may come back empty or as a dropped connection.
2. **kill -9, card held**: hold the card first with a card-holder program (e.g. a kept-running
   `python -c "import torch; torch.zeros(1, device='cuda')"` or ComfyUI), then `kill -9` the engine:
   - the first request must come back as a 503 JSON whose message names the failure ("the engine did not start:
     ...") - never an empty body;
   - within 30 s a second request must get the 503 with "trying again in about N s", and the server log must show
     NO new start attempt in the window (`SAGUARO_START_RETRY_S=5` shortens the window for the test);
   - release the card: after the window a request must start the engine and answer 200 - without restarting the
     server (the stuck-server recovery, the whole point of F2).
3. **The web page**: during (2) the Saguaro web app must show the 503's reason (the error message), not a blank
   answer; after the recovery it answers normally.
4. **A line-driver box** (if handy - maya / GLM / DS4): the same 1-2 with that config. The line driver's restart is
   one try per request and its context survived failed restarts since #351; what is new for it is the clean 503
   with the reason (item 2's first bullet - before the fix an `EngineStartFailed` escaped the handlers) and the
   back-off.

## Open questions

- The back-off window is the plan's "e.g. 30 s" as the default (`SAGUARO_START_RETRY_S`). The QFN driver's own
  restart already spaces its three tries 15 s apart (`RESTART_RETRY_S`, engines/qfn/serve/server.py:1745); the
  window starts when the third fails, so a card held for minutes costs one start attempt per 30 s, not per request.
  Whether 30 s is right for a P40's VRAM release time is a card question (item 2).
- The 503's reason is the driver's whole failure message, whitespace-collapsed - for QFN that includes the
  start-failure hint and the log tail, so it can be long on a real crash. The web page shows it as-is; if Ken
  wants it shorter, the hint alone (or the first line) would do - one place to change (ensure_engine's `why`).
- `prepare` now sizes a request against the last known context while the engine is dead (a stale figure); the
  request then waits for the restart inside `run()`. If a reload in between gives a smaller context, the request
  fails in `run()` with the context error, as before - only the sizing check uses the stale figure.
- The engines/qfn test modules cannot run in this repo (the missing `serve.turbo_live` in the subtree, pre-existing).
  The `restart()` change there is additive (a context restore on the final failed try); if the QFN project's own
  checkout runs its tests, `test_restart_waiters` (#1012 - restart while requests wait) and `test_lifecycle` are
  the two to re-run there.
- The reported empty body said "0 tokens, finish 'length'". With the conversion fix the request ends with a 503
  instead; if a client still shows an empty 200 after this, the remaining suspect is that client's own rendering of
  a stream that ended without `[DONE]` - nothing on the server side can produce that shape any more for a dead
  engine (the done-with-0-tokens-"length" answer remains only for an engine that really sends `DONE 0 ... length`,
  which is #805's territory and untouched here).