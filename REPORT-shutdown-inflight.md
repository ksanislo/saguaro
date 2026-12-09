# REPORT-shutdown-inflight: an answer in flight at SIGTERM returned HTTP 400 "I/O operation on closed file"

Plan: PLAN-shutdown-inflight.md. Done, step by step, committed per part. No GPU was touched: everything below is
CPU-only unit tests with fake engines; the card tests are left to the manager (listed at the end).

## The bug, found

The two incidents (12-08 mangonel via llama-swap stop; 12-09 mortar stall gate's mid-run restart) share one path:

1. A stop begins (SIGTERM, or an engine end under a request): `main()`'s shutdown (serve/server.py) sets
   `svc.stopping`, then - for the QFN engine, which has no `wrap()` - goes straight to `engine.close()`
   (serve/qfn_engine.py). `close()` writes STOP + QUIT and **closes the engine's stdin** while the request thread
   is still in flight.
2. The request thread's next write to that pipe (`_send` - every batch write - or the solo `generate`'s GEN write
   and its finally's STOP) raised `ValueError("I/O operation on closed file.")`: those writes caught only
   `OSError`/`AttributeError`, and a *closed* pipe is a `ValueError`, not an `OSError`.
3. The generation loop's `except ValueError` (serve/server.py, "the engine's ERR line") logged it as
   "[saguaro] the engine reported an error: I/O operation on closed file." and re-raised it.
4. `do_POST`'s `except ValueError` answered it as `HTTP 400 {"error": {"type": "invalid_request_error",
   "message": "I/O operation on closed file."}}` - the Python exception text sent to the client as if the request
   had been malformed.

The line driver (serve/server.py's own `StrataEngine`) had the same hole at every one of its stdin write sites.

## What changed (one commit per part)

1. **b3d7433ea** `serve/qfn_engine.py` - a closed pipe is a death, never a raw ValueError: `_send`, the solo
   `generate`'s GEN write and its finally's STOP catch `ValueError` beside `OSError` and raise `EngineDied`, which
   the server words by its `stop_why` (the existing clean path). (Also added a `stop()` - see part 5.)
2. **29755c2b2** `serve/server.py` - the same at the line driver's request-path writes: `generate`'s GEN write and
   its finally's STOP, `command()`, `wrap()`, `_generate_multi`'s GEN write and its two `STOP <rid>` writes,
   `pause()` and `stop()`. Best-effort writes ignore the closed pipe; the ones that report a death raise
   `EngineDied`.
3. **cac8dba36** `serve/server.py` - the generation loop's `except ValueError` while `self.stopping`: the stop's
   end, said as `EngineStopped` ("stopped: the server is shutting down", the 503 the EngineDied handler and
   `test_engine_stopped` already expect), the engine's last word kept in the log line only - so even a ValueError
   no write-site fix caught can no longer reach the client as a 400.
4. **d1bec50c1** `serve/server.py` - `do_POST` while `svc.stopping`: a `ValueError` that is not a `ContextOverflow`
   (a real request error keeps its 400) and an `EngineDied` alike go out as **503 + `Retry-After: 5`** naming the
   shutdown (new `_shutdown_503` helper) - never a 400 carrying exception text. The mid-stream `EngineDied`
   handlers (OpenAI + Anthropic) drop "; the next request restarts it" while stopping - the stream still ends
   properly (error event + `[DONE]`), which is the clean end for a streamed answer already under way.
5. **6c6607359** `serve/qfn_engine.py` - dropped part 1's `stop()`: nothing reaches it. The server's QFN wrapper
   (`QfnEngine`) overrides `stop()` as a no-op on purpose - a plain STOP ends only the control-lines request
   (`stop_req`, engines/qfn/src/program/generate.cpp:13932), never a batch slot's decode (that is `BSTOP <slot>`,
   generate.cpp:18307) - and `main()` needs none: `close()` already sends STOP before QUIT ("a request still
   running ends at its next step"), and with parts 1-4 the request it cuts finishes its answer (the engine's DONE
   still arrives) or gets the deliberate 503. Queued requests were already refused with the same 503 (the
   `self.stopping` check before the engine turn); `unload()` is FIFO-protected and never cuts a request.
6. **d6256d1a5, f4649808e** `serve/test_shutdown_inflight.py` - the unit test (below).

Note on the standing instruction "edit engines/qfn/serve/server.py and run
tools/saguaro/extract_qfn_engine.py": neither path exists in this tree - commit 3b064de7d ("QFN:
serve/qfn_engine.py is the source; delete Strata's dead server") removed them, and serve/qfn_engine.py's own
header says "This file is the source: edit it directly."  I followed the tree.

## Outcome per request state at a stop (what the plan asked for)

- **No token went out yet** (non-streamed, or streamed before the first chunk): 503 `server_error`
  "stopped: the server is shutting down" + `Retry-After: 5` - the client may retry against the next start.
  (A non-streamed request that waited long enough for R122's early 200 keeps its status; the error JSON rides in
  the body, as R122 says - the log says so once.)
- **Answer already streamed**: the stream ends properly - the tokens so far stand, then the error event and
  `[DONE]` (existing mid-stream end, now without "the next request restarts it" while stopping).
- **Engine honoured the STOP and sent its DONE before QUIT**: the answer ends cleanly with the tokens so far -
  200, finish_reason "length" (the server's normal end; `test_the_stop_lets_an_answer_finish_cleanly`).
- **Never**: a 400 `invalid_request_error`, or any Python exception text on the wire.

## Tests run and results (CPU only, fake engines)

- `python -m unittest serve.test_shutdown_inflight -v` - **4 tests, OK** (8.6 s):
  - `test_the_stop_cuts_a_request_with_a_503_not_a_400`: the STOP/QUIT shutdown ends the engine mid-answer (no
    DONE): the request gets the 503 + Retry-After, the log says "a request ended:", no "the engine reported an
    error", no "unexpectedly", no 400.
  - `test_the_engine_s_last_word_while_stopping_is_not_a_400`: the engine's ERR while stopping is the stop's 503;
    the ERR rides in the log line ("the engine's last word: ..."), not in a 400.
  - `test_the_stop_lets_an_answer_finish_cleanly`: the engine honours the STOP with its DONE - the answer in
    flight finishes cleanly: 200, the tokens so far, finish_reason "length".
  - `test_a_write_to_a_closed_pipe_is_a_death_not_a_value_error`: the incident's source - a write to the closed
    pipe (the batch `_send`, the solo `generate`'s GEN) raises `EngineDied`, never `ValueError`.
- `python -m unittest serve.test_engine_stopped -v` - **3 tests, OK** (2.5 s): the clean 503 and the real death's
  crash words (exit code + RAM hint) are unchanged.
- `python -m py_compile serve/server.py serve/qfn_engine.py serve/test_shutdown_inflight.py` - OK. No lint/typecheck
  config exists in the tree (no ruff/flake8/pyproject).

No other test modules were run (the plan names no others; everything above is the plan's "unit test with a fake
engine killed mid-answer").

## GPU tests left to the manager (the plan's "no card test needed beyond the stall gate's restart")

1. **Stall gate's mid-run restart** (the mortar incident, rc dc618c77c's setup): a QFN engine restarted while a
   request is in flight - the client must get a 503 (retryable), the log must show "a request ended:" / the
   engine's end, and never "I/O operation on closed file" or a 400 invalid_request_error.
2. **Shutdown under load** (the mangonel incident): SIGTERM (llama-swap stop) with answers in flight - streamed
   answers end with their `[DONE]`, non-streamed ones answer 200 (tokens so far) or 503 + Retry-After; no 400s.

## Open questions

- **A restart's cut request keeps the crash words**: a request whose engine is ended by a *restart* (not a server
  stop, so no `stop_why`) now gets the deliberate 503 "the engine stopped unexpectedly (exit code ...); the next
  request restarts it" with the usual `death_note` - which can still carry the RAM hint for an engine the server
  ended on purpose. Deliberate and retryable, as the plan asks, but the wording could grow a "the engine is being
  restarted" case; left out to keep this change to the incident.
- **Retry-After is 5 s** (the reloading path says 30): a stop usually means a supervisor starts again at once;
  easy to change if the manager prefers one number everywhere.
- **Part 1 added a `stop()` to the QFN driver that part 5 removed** (dead code once the wrapper's no-op override
  was checked): the history shows both; the final state has no `stop()` on the driver.