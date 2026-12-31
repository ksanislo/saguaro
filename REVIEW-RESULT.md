# REVIEW-RESULT-capacity-facts-145

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 59d57e3ace..HEAD` (7 commits: six numbered steps + the report) against
PLAN-capacity-facts-145.md and REPORT-capacity-facts-145.md. All six changes are Python; no
`.cu`/`.hip`/`.cpp`/`.hpp`/CMake file, no engine code touched (see "HIP / CUDA / GPU" below).

## Findings by severity

### Correctness bugs

None found. The six changes were walked line by line against the contract (ref/CHOLLA-API.md
version 11) and the plan:

- Step 1 (`serve/server.py:6016-6023`, `6149-6181`, `serve/capacity.py:118`): the remembered
  `context.advised` lives in `Service.speed_facts[model]` beside `load_s`, stamped with the run
  config's stat (mtime_ns, size, ctime_ns — `serve/server.py:12752-12774`); a changed config drops
  it at the next look. The context-reload flow (`serve/admin.py:66-91`) rewrites the config only
  after the new engine is up, so the remember/remembered pair never attributes a stale engine's
  figure to the new config outside the plan's own "a changed config drops it" rule. The running
  server's `?installed=1` (`serve/server.py:11245-11251`) and the idle-unload `/capacity` send the
  remembered figure; a model never loaded on this machine gets none — byte-identical to the
  contract's "left out until it was loaded once".
- Step 2 (`serve/server.py:341-350`, `6077-6131`): `blocked.reason` is now the contract's code
  pair and `blocked.message` a static one-sentence constant — the hold's own `refusal_words()`
  (which embeds the hold file's path, `tools/card_hold.py:384-391`) never reaches the answer. The
  watch checks the hold before the card's free memory, via the same `card_hold.check_start` the
  start gate runs (`serve/server.py:5219-5224`, `14060-14067`); hold files are always `<token>.json`
  (`tools/card_hold.py:515`), so even a leaked refusal would be path-strippable — but none leaks.
  `_set_blocked` swaps the whole dict in one step from the single watch thread; readers only ever
  read the attribute once (`serve/server.py:5987-5988`) — no nested acquire, no torn read.
- Step 3 (`serve/server.py:5982-5986`): `error` only under `state == "failed"`, matching the
  contract line and the installed entries' keying (`serve/server.py:11250`); `last_error` is still
  cleared when the engine is back (`serve/server.py:5285`), so "gone after the next good load" holds.
- Step 4 (`serve/server.py:12744-12747`): the loading page forces `engine_alive=False`, so no entry
  is `loaded:true` while it answers (loading / switching / failed); the running server's
  `?installed=1` is untouched (`engine_alive=loaded`, `serve/server.py:11249`).
- Step 5 (`serve/errors.py:103-135`): one helper, `safe_message()`, run over the envelope (the one
  conversion — `EngineStartFailed`'s `(see <log>)` at `serve/server.py:2136` and a card hold's
  refusal ride through it), `/capacity`'s dead-engine error (`serve/server.py:5903-5906`), the
  loading page's error (`serve/server.py:12690`) and the four mid-stream SSE error events. A message
  with no path is returned byte for byte (early return), so every existing answer is unchanged
  byte for byte; `self.error` (the log) keeps the full text.
- Step 6 (`serve/server.py:1192-1210`, `12583-12586`): `engine_crashed` now also requires
  `_ended_by_itself(error)`; the class check is ordered so the subclasses (`EngineStopped`,
  `EngineFault` of `EngineDied`, qfn's `EngineSilent` of qfn's `EngineDied`) are excluded before the
  base classes are matched — correct as written. The crash page (`crashed`,
  `serve/server.py:12588-12591`) is untouched.

### Nits

1. `serve/errors.py:106-112` — the POSIX path rule is extension-based (`.../<sep>/<run>.<1-8 chars>`):
   a path WITHOUT a file ending (e.g. a log named without an extension) is not taken out, while a
   drive (`C:\`), a UNC share and a home (`~/`) are caught by their start. Every real message source
   carries an ending (engine logs `.log`, hold files `.json`), and the report documents the heuristic,
   so this is a noted limit, not a leak today. The test pins the documented behaviour
   (`serve/test_errors.py:154-183`).
2. `serve/server.py:6016-6019` — `capacity()` re-remembers the figure on every call while the engine
   is alive, so a remembered value can only be as stale as the engine that computed it; the config
   stamp is the only drop. That is exactly the plan's rule; noted only so the manager knows the
   memory is in-process (a restart starts it over — the report says so too).

### Open items of the report (scope decisions left to the manager — not defects of this branch)

1. `/health` still carries the full error text plus crash lines (`serve/server.py:12660-12674`).
   Deliberate and documented: `/health` is the supervisor/operational surface (issue #20) and outside
   the CHOLLA contract's answer set (the contract's "no paths anywhere" governs the gateway API).
   Agreed with the coder's reading of the plan's scope ("six small corrections to /capacity and
   /v1/models?installed=1").
2. Message sites that build text from `str(exc)` without importing `errors` —
   `serve/response_jobs.py:97,113`, `serve/responses.py:479`, `serve/mcp.py:72`,
   `serve/model_pull.py:392` — are outside the plan's two endpoints and were left for a follow-up;
   `errors.safe_message()` now exists for them. Verified: `response_jobs.py` really does bypass the
   envelope. A follow-up plan item, not a gap of this branch.

## Plan conformance

Every numbered item the PLAN requires (plus its binding trailing requirements), each done (commit)
or missing:

| # | PLAN item | status |
|---|---|---|
| 1 | `context.advised` / `context_advised`: remember the last known value per model on this machine beside the load times, send it also when not loaded; never loaded = left out; a changed config drops it | done (`baa95ee46c`; `serve/server.py:6016-6023,6149-6181,12752-12774`, `serve/capacity.py:74,118`; test `serve/test_capacity.py` `test_the_advised_is_remembered_beside_the_load_times`) |
| 2 | `blocked.reason` a code (`cards_in_use`, `cards_held`), `blocked.message` one sentence for people; `cards_held` = a live hold file the start already obeys | done (`04790be3be`; `serve/server.py:341-350,6077-6131`; test `test_blocked_while_a_hold_reserves_the_cards` + `BLOCKED_SCHEMA` gained `"message": str`) |
| 3 | `"error"` only while state is `"failed"` | done (`8f47ef5dfa`; `serve/server.py:5982-5986`; test `test_error_only_while_the_state_is_failed`) |
| 4 | While the loading page answers, no installed entry is `"loaded": true` | done (`a552c5d413`; `serve/server.py:12744-12747`; test `test_steady_while_the_engine_loads` flipped per the plan itself + a second switching server added — the flip is the plan's own required behaviour, not a weakened assertion) |
| 5 | No error text in any answer carries a path; the log keeps the full text; one helper, one test | done (`fb54f5a951`; `serve/errors.py:103-135` + the five application sites listed above; test `test_safe_message_strips_paths_from_error_text`. The plan scopes the branch to `/capacity` and `?installed=1`; the report's open item 2 lists the other message sites as a follow-up — see above) |
| 6 | `error.code` `engine_crashed` only for an engine that ended by itself | done (`cce5de6c8d`; `serve/server.py:1192-1210,12583-12586`; test `FailedCode.test_the_code_is_engine_crashed_only_for_an_engine_that_ended_by_itself` covering both drivers' crash classes and all three on-purpose classes) |
| — | Tests, no GPU, one each | done (one new/changed test per step; all CPU-only — no engine, no GPU test run) |
| — | CHANGELOG: nothing new (part of the capacity entry) | done (no CHANGELOG change on the branch; the 1.4.5 `GET /capacity` entry exists at `CHANGELOG.md:16`) |
| — | One commit per step | done (six step commits `baa95ee46c`..`cce5de6c8d`, one per step, plus the report commit `3697bd70b0`) |
| — | Report `REPORT-capacity-facts-145.md` | done (present, matches the branch: 139 tests across the five modules, all OK on my re-run) |
| — | No AI attribution lines in commits | done (checked every commit body: no Co-Authored-By / Claude-Session / Assisted-by) |
| — | Push | the manager's job (12-20); the commits are on the local branch `saguaro/q1-capacity-facts-145` |

Tests re-run here (CPU-only, one module at a time, `/opt/llm/saguaro/.venv/bin/python -m unittest`):
`serve.test_capacity` 46 OK, `serve.test_errors` 25 OK, `serve.test_load_crash` 19 OK,
`serve.test_model_api` 37 OK, `serve.test_card_hold` 12 OK — 139 total, all green, matching the
report. The `serve/telemetry.py` `ResourceWarning` noise is pre-existing and unrelated.

## Rules checked

Rules checked: none touched — `plans/arch-next/SPEC-saguaro.md` is not in this worktree; the
brief's D-069 (no decision by a card's product name) was checked separately: the branch makes no
product-name decision (no hardware code touched) and `tools/lint/product_name.py .` exits 0.

## HIP / CUDA / GPU

- **HIP**: no HIP part — every file the branch changed is Python (diff: `serve/capacity.py`,
  `serve/errors.py`, `serve/server.py` + three test modules); no `.cu`/`.hip`/`.cpp`/`.hpp`/CMake
  file, so no HIP syntax check is owed.
- **CUDA**: no target the change touches (no CUDA source touched), so no CUDA build is owed.
- **GPU tests left to the manager**: none — the branch is CPU-only by construction; no test in the
  plan's set starts an engine or touches a card.

## Reviewer notes

- Read-only review: only `REVIEW-RESULT.md` was written; no code, no test, no other file edited;
  nothing committed by me.
- Locks/threads/stdout: `_set_blocked` and `_remember_advised*` touch no lock; `capacity()` calls
  `_remember_advised` OUTSIDE `status_lock` (`serve/server.py:5989-5994` vs `6019`); the watch thread
  prints nothing new (`_card_hold_why` discards `check_start`'s notes deliberately,
  `serve/server.py:6090-6092`) — no new stdout interleaving.
- `serve/qfn_engine.py` (the hand-edited "generated" file since 12-05) is NOT changed by the branch;
  `_ended_by_itself` only imports its classes lazily, mirroring `_memory_refusal`'s cached pattern.
- No paths outside the repo and no secrets in the diff; the only absolute paths are test fixtures in
  temporary directories and the documented `/data/llm/engine.log` example inside a test string.