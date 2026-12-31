# REPORT-capacity-facts-145

Six small corrections to `GET /capacity` and `GET /v1/models?installed=1`, one commit per step, on branch
`saguaro/q1-capacity-facts-145` off base `saguaro/q1-serve-capacity-145` (`59d57e3ace`). Contract:
`ref/CHOLLA-API.md` version 10/11 — where code and contract differ, the contract is right. Every change is
CPU-only and verified without a GPU: no engine started, no CUDA/HIP binary run, no `nvidia-smi`/`rocm-smi`.

Commits (oldest first):

| step | commit | subject |
|---|---|---|
| 1 | `baa95ee46c` | `context.advised` / `context_advised` remembered beside the load times |
| 2 | `04790be3be` | `blocked.reason` code + `blocked.message` |
| 3 | `8f47ef5dfa` | `/capacity`'s `error` said only while the state IS `failed` |
| 4 | `a552c5d413` | loading page: no installed entry is `loaded:true` |
| 5 | `fb54f5a951` | no error text in an answer carries a path (`errors.safe_message`) |
| 6 | `cce5de6c8d` | `error.code` `engine_crashed` only for an engine that ended by itself |

## What changed, per step

### 1 — `context.advised` remembered per model
`GET /capacity` and the installed entries now send the last known `context.advised` (a.k.a. `context_advised`)
for each model **on this machine**, remembered beside the load times — so it is also sent while the model is
**not** loaded (the idle-unload `/capacity`, the installed list). A model this machine never loaded leaves the
field out. A changed config of that model drops the remembered value: the run config's `stat` (ctime included, so
a write through the page that keeps mtime still drops it) is the stamp. The **loading page has no such memory and
says nothing** (it has no engine, so it has not measured an advice). Implemented as `Service._remember_advised` /
`_remembered_advised` / `_remembered_advised_all`, `_cfg_stamp` / `_cfg_stamp_fresh`; `capacity.installed_entries`
gained the `advised_seen=` parameter.

### 2 — `blocked.reason` is a code, `blocked.message` a sentence for people
`/capacity`'s `blocked` object now carries `reason` as a code and a one-sentence `message`:
- `cards_in_use` — a foreign program holds the cards' memory (the same `CardInUse` a waiting request's heartbeats
  carry). Message: *"another program is using the cards; the model loads by itself when the memory frees."*
- `cards_held` — the cards are reserved by a live **hold file** (the very reservation the start already obeys).
  Message: *"the cards are reserved for a while (a test); use another host, or try here again later."*

The watch (`_poll_blocked`) now checks the hold **first**, before the card's free memory is measured, via the new
`Service._card_hold_why()` (it calls `card_hold.check_start(...)` directly and discards `_notes` — the start gate
prints them; a poll every few seconds would only repeat them). The hold's own `refusal_words()` embed the hold
file's path, so those words **never reach the answer**: `blocked.message` is a static constant
(`BLOCKED_MESSAGES`), no path. New `Service._set_blocked(reason)`.

### 3 — `error` only while the state is `failed`
Contract line 12: `"error": {...}, failed; "at" = the last failed try, new on each; gone after the next good
load`. `/capacity`'s `capacity()` now emits `error` only under `if err and state == "failed"`. A load that starts
**after** a failure (state `loading` / `switching`) no longer carries the previous failure until that load ends —
matching the installed entries and the loading page, which already keyed their error on the `failed` state.

### 4 — loading page: no installed entry is `loaded:true`
While the loading page answers (state `loading` / `switching` / `failed`) **no** entry of the installed list is
`loaded:true` — the page has no engine yet, so `engine_alive` is `False` for every state it answers in and the
entries stay steady with `loaded:false`. `LoadState.installed_listing` now passes `engine_alive=False`
unconditionally. The **running server's** `?installed=1` is untouched: it keeps the loaded model `true` through a
switch (pinned by `test_steady_while_the_model_switches_or_unloads`).

### 5 — no error text in an answer carries a path
One helper, `errors.safe_message(text)`, run over the message of every answer that builds one:
- the HTTP **error envelope** (`errors.envelope` — the one conversion `EngineStartFailed`'s log path and a card
  hold's refusal ride through),
- `/capacity`'s `error` from a dead engine (`_note_engine_death`) and the loading page's error
  (`LoadState.error_answer`),
- the mid-stream **SSE error events** (event history, `EngineDied`, `WaitExpired`, `ValueError`).

A Windows drive, a UNC share, a home (`~`) or a run ending in a file's extension is taken out and the sentence
kept; an HTTP route (`/v1/models`, `/capacity`), a model name and a version string **stay**. A message with **no
path is sent byte for byte** (early return — no strip/collapse), so no existing assertion changes, and the
server's log keeps the full text (`self.error` is never mutated). The `_set_blocked` message is a path-free
constant by design, so it needs no wrap.

### 6 — `error.code` `engine_crashed` only for an engine that ended by itself
`LoadState.fail` now sets `failed_code = "engine_crashed"` only when the error is one the engine **ended on its
own** — the line engine's `EngineStartFailed` (died before READY) and either driver's `EngineDied` (the process
ended, e.g. the OOM killer) — **and** the existing proof holds (`exit_code is not None or crash_lines`). An engine
ended **on purpose** says no code: `EngineStopped` (a shutdown, a switch, an unload), `EngineFault` (an answer the
engine ended over its own error), the QFN driver's `EngineSilent` (a silence timeout) — and a load that failed
without the engine dying (a plain `RuntimeError`, a refused config) also say no code, as before. Classification
lives in the new `server._ended_by_itself(error)` (mirrors `_memory_refusal`'s lazy-import + cached-class
pattern). `LoadState.crashed` (the crash page) is left unchanged.

## Files

Six files, all Python (+392 / −61 vs base):

- `serve/capacity.py` — `installed_entries(..., advised_seen=, engine_alive=, error=)`; step-4 docstring.
- `serve/errors.py` — `safe_message()` + the precompiled path regexes; applied in `envelope()`.
- `serve/server.py` — the bulk: steps 1–6 (`_remember_advised*`, `_cfg_stamp*`, `BLOCKED_*`, `_card_hold_why`,
  `_set_blocked`, `_poll_blocked`, `capacity()`, `_note_engine_death`, `_ended_by_itself`, `fail`,
  `error_answer`, `installed_listing`, the SSE error events).
- `serve/test_capacity.py`, `serve/test_errors.py`, `serve/test_load_crash.py` — the tests below.

No `CHANGELOG.md` change (the plan: nothing new — part of the existing 1.4.5 `GET /capacity` entry). No
`.cu`/`.hip`/`.cpp`/`.hpp`/CMake file touched.

## Tests (one module at a time, CPU-only, all green)

| module | count | new/changed tests this branch |
|---|---|---|
| `serve.test_capacity` | **46 OK** | step 1 `test_the_advised_is_remembered_beside_the_load_times`; step 2 `test_blocked_while_a_hold_reserves_the_cards` (+ `BLOCKED_SCHEMA` gained `"message": str`); step 3 `test_error_only_while_the_state_is_failed`; step 4 `test_steady_while_the_engine_loads` flipped to `assertFalse` + a second switching server |
| `serve.test_errors` | **25 OK** | step 5 `test_safe_message_strips_paths_from_error_text` |
| `serve.test_load_crash` | **19 OK** | step 6 `FailedCode.test_the_code_is_engine_crashed_only_for_an_engine_that_ended_by_itself` |
| `serve.test_model_api` | **37 OK** | regression — exercises `?installed=1` (unchanged behaviour) |
| `serve.test_card_hold` | **12 OK** | regression — the hold the step-2 watch obeys |

Combined final run: **139 tests, OK** (`test_capacity + test_model_api + test_errors + test_load_crash +
test_card_hold`). Baseline before the branch was `serve.test_capacity` 43 OK; the branch adds 3 there (steps 1–3)
and 1 each in `test_errors` / `test_load_crash`. The pre-existing `ResourceWarning` noise from `serve/telemetry.py`
is unrelated and filtered when reading the output.

## Decisions

- **Step 1** — the remembered advice lives in `Service.speed_facts[model]` beside `load_s` (in-memory only); the
  loading page has no such memory, so it omits `context.advised`.
- **Step 2** — `blocked.message` is a static constant, never `refusal_words()` (which names the hold file's path);
  `_card_hold_why` discards `check_start`'s `_notes` (the start gate prints them; a poll would only repeat them).
  The watch needs `SAGUARO_HOLD_DIR` in `os.environ` because `check_start(env=None)` reads `os.environ`.
- **Step 4** — only the loading page forces `engine_alive=False`; the running server's `?installed=1` keeps the
  loaded model `true` through a switch (its own test pins this).
- **Step 5** — one helper; a path-free message is returned byte for byte so nothing existing changes; `self.error`
  keeps the full text (the log) and `/health` is left untouched (see open items).
- **Step 6** — "ended by itself" = `EngineStartFailed` or either driver's `EngineDied`, excluding `EngineStopped` /
  `EngineFault` / `qfn_engine.EngineSilent`; AND the existing proof (`exit_code` or `crash_lines`). The crash page
  (`crashed`) is unchanged.

## Open items (for the manager)

1. **`/health` still carries the full error text** (`server.py:12660`, `out["error"] = self.error`) plus the crash
   lines and the config basename. This is deliberate — `/health` is the supervisor/operational surface (issue #20:
   the 503 body llama-swap and the like require) and the log keeps the full text — but it is a response that can
   carry a path, so if step 5's "no path in any answer" is read to include `/health`, it is the one client-adjacent
   surface left unsanitized. Client-facing surfaces (`/capacity`, `/v1/models`, the error envelope, the loading
   page, the SSE events) are all sanitized.
2. **Message sites outside this branch's answer set are not yet sanitized.** These build messages from `str(exc)`
   and do not import `errors`, so they are outside the six steps: `serve/response_jobs.py:97,113` (background
   response error), `serve/responses.py:479` (responses API), `serve/mcp.py:72` (MCP), `serve/model_pull.py:392`
   (pull log). `errors.safe_message()` now exists, so a follow-up can run them through it; they are left here
   because they are separate surfaces and the plan scoped this branch to `/capacity` and `?installed=1`.

## HIP / CUDA

**No HIP/CUDA part.** All six changed files are Python; no `.cu`/`.hip`/`.cpp`/`.hpp`/CMake file, no engine code,
no kernel, no compile unit. Nothing was compiled and no GPU was used — the tests are CPU-only by construction
("no GPU, no engine, no nvidia-smi"). No build, HIP-syntax or card test is owed from this branch.