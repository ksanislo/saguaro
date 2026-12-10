# FIX-REPORT - REVIEW-RESULT's findings, fixed (port-win-shutdown-deadlock)

Both FIX-FIRST findings fixed, all three nits fixed. Four commits (93a57019eb finding 1 + its tests, 3021b77f34
finding 2 + its tests, 19528f2d44 nit 3 + its tests, cd52f73358 nit 4) and this report. `serve.test_exit_save`:
**24 tests OK** (the branch's 18 + 6 new), CPU-only, one module, `CUDA_VISIBLE_DEVICES` empty - details and the
manager's GPU list below. No GPU command run; everything written stayed in the worktree (the harness's temp files
went to `scratch/tmp` via `TMPDIR`, gitignored).

## FIX-FIRST

### 1. The dropped-connection shape (#5): the second `svc.unload()` site still dropped it - FIXED

**Changed** (serve/server.py:9285, :9323-9326, commit 93a57019eb): the review's second option - `QE.EngineStuck`
caught once in `_mapi_post` (lazy import, as everywhere else in the file), answered `503 {"error": str(e)}` in the
Ollama plain shape, with the neighbouring clauses' `answer_started` guard (re-raise once a stream started). This
covers the `keep_alive: 0` unload at :9520 and any future unload caller under `do_POST`; `/api/delete` (the other
`_mapi_post` caller, under `do_DELETE`) never reaches the engine and takes the same Ollama shape anyway. The
`/models/unload` site (:9206-9212) is untouched - it already answered correctly.

**Why not the mirror at the call site**: the review offered both; the single catch is the one that also closes the
shape for callers that do not exist yet, at the same size.

**Pinned** (nit 5's ask, same commit): `UnloadStuck.test_ollama_keep_alive_zero_answers_503` - POST `/api/chat`
with `{"messages": [], "keep_alive": 0}`, `svc.unload` patched to raise `QE.EngineStuck` -> 503 carrying the one
line. On the old code the exception matched none of `_mapi_post`'s clauses nor `do_POST`'s except chain (the
server's own `EngineDied` at :898 is an unrelated class) and the connection dropped - the test fails there.

### 2. The line driver's `restart()` kept the duplicate-spawn shape (#4) - FIXED

**Changed** (serve/server.py:2176-2182, commit 3021b77f34): after the kill and the 20 s wait, `poll() is None`
raises `EngineDied("the engine is still releasing GPU/RAM; retry starting after it exits")` - the same shape, same
words and place (before the spawn, and before `wait_gpu_release`, so it fails fast instead of after the 60 s GPU
wait) as the QFN driver's guards (serve/qfn_engine.py:1050-1054, :1507-1512). `EngineDied` is the line driver's
own class (serve/server.py:898) and the one every handler answers: `ensure_engine`'s `except RuntimeError` turns
it into a clean 503 (:4483-4487), and the request path catches `EngineDied` by name (:8167, :8694, :9597, :10229,
:10620, :10712). The QFN driver raises its own `QE.EngineStuck` because the server's wrapper converts it
(:11851); the line driver has no such wrapper, so raising the server's class is what makes every path answer.
The refused kill's `OSError`/`WinError 5` is still caught and passed (:2174-2175) - the wait runs either way -
exactly as basalt c9b7991e5 and the QFN driver do it.

**`stop()` / `_end()` not changed, deliberately**: the review's guard is about *spawning after a refused kill*,
and neither site spawns. `stop()`'s unconditional `ended = True` (:1982) now leads, through the next request's
`ensure_engine` -> `restart()`, to the same clean 503 instead of a second engine beside the zombie; raising from
`stop()` itself would change the shutdown paths (a part being ended in `close_for_restart`, the idle-unload
thread's retry) for no added safety - the QFN driver keeps `close()`'s raise for the unload answer only.

**Linux note**: the new branch fires only when the engine survives SIGKILL + 20 s (an uninterruptible sleep or a
stuck driver) - previously that shape spawned a second engine on Linux too; raising is strictly safer and matches
the QFN driver's guard already on this tree. Every normal path is unchanged: an engine ended by QUIT, SIGKILL or
its own exit is reaped before the wait ends, `poll()` says so, and the restart proceeds (pinned by
`LineRestartGuard.test_restart_starts_again_when_the_engine_is_gone`).

**Pinned** (commit 3021b77f34): `LineRestartGuard` - `test_restart_raises_when_the_engine_will_not_end` (the
refused-kill zombie shape: `EngineDied`, no spawn) and the gone-engine case above (`wait_gpu_release` and
`__init__` mocked: no process spawned, no GPU touched). Statically checked against the modules the manager sweeps:
`test_server.py`'s #351 `test_failed_restart`, `test_multi.py`'s rid test and `test_restart_recovery.py`'s
`LineDriverRestartRecovery` all reap the engine before `restart()`, so the guard passes there as before.

## Nits

### 3. `__init__`'s failed-start path closed the log gated on the wrong thread - FIXED

**Changed** (serve/qfn_engine.py:1055-1071, commit 19528f2d44): after the `EngineStuck` check (a still-running
engine keeps its pipes, log and pumps for `close()` - unchanged), `err_pump` is joined (2 s, as `close()` does at
:3258) and the log's close is gated on **that** thread: `if log and not (err is not None and err.is_alive())`.
The wrong `not ready_pump.is_alive()` condition is gone from the log gate - verified `ready_pump` never writes the
log (`_ready_pump` only queues lines, :1464-1479, and `_session_note` prints and sets fields, :1330-1372), so
`err_pump` is the log's only writer on this path. Effects, both as the review states: the failed engine's last
stderr lines now reach the log the crash diagnostics read (`start_log_tail` / `start_failure_hint`, :1094-1100)
instead of being dropped under a closed log, and a live `ready_pump` no longer keeps the handle open across the
transient-retry recursion's new start (:1088) - the per-retry fd leak. The bounded corner stays, as in `close()`:
a helper child holding stderr keeps `err_pump` (and the log) alive across retries, bounded by `START_RETRIES`.
`stdout` is still gated on `ready_pump` (its reader), stdin still always closed.

**Direct edit of serve/qfn_engine.py**: the run brief's "change engines/qfn/serve/server.py and run
tools/saguaro/extract_qfn_engine.py" names two paths deleted in 3b064de7d9 (verified absent); the file's own
header (:3) says "This file is the source: edit it directly", and the review confirms direct edits are the
established precedent (894dd005f4, 45f44c8361).

**Pinned** (same commit): `FailedStartLog` - a failed start (fake proc, `popen`/`end_leftover_engines`/
`transient_start_failure` mocked, no process spawned, no GPU) with `StampedLog.close` recorded: a blocked
`err_pump` keeps the log (`assert_not_called` - the old code closed it right there, gated on the dead
`ready_pump`, dropping the writer's lines), a finished one lets it go (`assert_called_once`).

### 4. NOTICE.md credited bfc632c4e, whose idea was not ported - FIXED

**Changed** (NOTICE.md:28-30, commit cd52f73358): the credit now lists only 720f7f35c and c9b7991e5 - the two
whose ideas were ported - matching CHANGELOG.md:24 and REPORT's open question 1 (bfc632c4e, the engine-side
pipe-wait burst polling, has no counterpart here). No pointer to the task report was added: NOTICE.md is a
permanent file and the report may not survive the merge; the omission is simply accurate now.

### 5. The server.py half of the change had no test - FIXED

**Changed** (serve/test_exit_save.py, `UnloadStuck`, commit 93a57019eb - with finding 1): the review's recipe -
a fake-svc test against **both** unload call sites. The `Served` harness (the real server on the mock engine, no
GPU, as test_wrong_model / test_model_api use it), `svc.unload` patched to raise `QE.EngineStuck`:
POST `/models/unload` -> 503 `{"error": {"message": ...}}` (the llama.cpp shape, pinning the pre-existing
handler) and POST `/api/chat` `{"messages": [], "keep_alive": 0}` -> 503 `{"error": ...}` (the Ollama plain
shape, pinning the new catch). Written against both sites, as the review notes, it is what would have caught
finding 1. The two new tests join the branch's 18: 24 total.

## INFO items - no action (as the review itself frames them)

- INFO 1 (the idle-unload thread catches `Exception` at serve/server.py:4712-4715, so `EngineStuck` prints a line
  and the thread retries - not "dies as a traceback"): a wording in REPORT-port-win-shutdown-deadlock.md's open
  question 3, conclusion unaffected; the report is the branch's historical record and was left as written.
- INFO 2 (CHANGELOG.md's two "1.3.6 (unreleased)" headings): pre-existing, "not this diff's to fix" - left.
- INFO 3 (`close()` joining both pumps adds up to ~4 s when readers are stuck): intended by the port, unreachable
  on the normal Linux path - left.

## Tests run (CPU-only, one module, no GPU)

`/opt/llm/saguaro/.venv/bin/python`, `CUDA_VISIBLE_DEVICES=` (empty), `TMPDIR=scratch/tmp` (the Served harness's
temp files inside the worktree), from the worktree root:

- `python -m py_compile serve/qfn_engine.py serve/server.py serve/test_exit_save.py` - clean.
- `python -m unittest serve.test_exit_save` - **24 tests OK** (10.2 s): the branch's 18 (budget/release rules,
  config key, supervisor spans, the four `close()` shapes + refused-kill pair, the three `StartGuard` guards) plus
  the 6 new: `UnloadStuck` x2 (finding 1 / nit 5), `LineRestartGuard` x2 (finding 2), `FailedStartLog` x2 (nit 3).
  No engine process is spawned by any new test (`popen` / `__init__` / `wait_gpu_release` mocked where a spawn or
  a GPU query would otherwise happen; `end_leftover_engines` mocked as the branch's own tests do).

The modules the manager sweeps (`serve.test_restart_recovery`, `serve.test_engine_stopped`, `serve.test_model_api`,
`serve.test_load_crash`) were not run here - the brief limits this session to the modules the work covers - but
each was checked statically against the changes: the #351 / multi / restart-recovery tests reap their engines
before `restart()` (the new guard passes), the QFN failed-start path with `log=None` is byte-identical in
behaviour (no `err_pump` exists there; the new gate skips), and `test_model_api`'s `keep_alive: 0` test mocks
`Service.unload` (no exception, unchanged path).

## GPU tests left to the manager (none run here)

- A Windows box with a card: start Qwen4/Flash-Next, unload mid-save (`/models/unload` or idle unload), and the
  stuck-engine shapes; verify the 503 lines appear and no second `saguaro-qfn` process spawns (Task Manager /
  `Get-Process`). (REPORT's list, stands.)
- The same stuck-engine unload through the Ollama path (POST `/api/chat` with `keep_alive: 0`) must answer 503,
  not drop the connection. (REVIEW-RESULT's addition, now that finding 1 is fixed.)
- NEW, finding 2: a line-driver engine (the maya/glm/ik2/hy4/ling family) on Windows in the stuck shape - a
  refused `TerminateProcess` with the child holding the card - must answer 503 at the next request's
  `ensure_engine` and never spawn a second engine beside the zombie.
- Linux regression sweep at the manager's discretion, as the REPORT lists: `serve.test_restart_recovery`,
  `serve.test_engine_stopped`, `serve.test_model_api`, `serve.test_load_crash` - none run here (see above).

Boundary: everything read and written stayed inside the worktree (temp files under `scratch/tmp`, gitignored);
the only interpreter path used was the brief's `/opt/llm/saguaro/.venv/bin/python`; no GPU command, no engine, no
sub-agents; each fix committed on its own with only its own files (`git add` by name).