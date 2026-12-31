VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT.md — request-facts-145 (local agent review, read-only)

Diff `eed2daf9c6..HEAD`, 8 commits, oldest first: step 1 `4e5a90234b`, step 2 `3f0ced5f4e`, the manager's
`0e91552088` + `48a253c2bd` (kept, not undone — plan lines 14-15), step 3 `1c8c6c39b4`, step 4 `cbac55bf36`,
step 5 `73bb3c0b07`, report `53d1402667`. 14 files, +1007/-50: 10 `.py`, `CHANGELOG.md`, `docs/USING.md`,
`serve/web/monitor.js`, `REPORT-request-facts-145.md`. No C++, no CUDA, no HIP, no CMake, no generated file
(`serve/qfn_engine.py` untouched — vacuously satisfies the brief's generated-file rule). Re-read against
`PLAN-request-facts-145.md` and `REPORT-request-facts-145.md`; every gate re-executed here CPU-only, no GPU of
any kind (no engine, no card, no nvidia-smi/rocm-smi load).

## Findings by severity

No correctness bug at any severity. The five steps build the contract (`ref/CHOLLA-API.md` "Errors",
"Requests") exactly; the two manager commits sit intact between steps 3 and 4; feature behaviour for a client
that sends none of the new fields is unchanged (the additions are additive fields, one new route, one new
header, and the two intended behaviour fixes the plan itself names — Ollama's too-long code and any-case names).

### Nits (none blocking)

- **N1 — CHANGELOG length over the plan's guideline.** `CHANGELOG.md:30-36`: the 1.4.5 section now carries two
  bullets (7 lines) where plan line 9 says "CHANGELOG (1.4.5, 3 lines)". The content is complete and in the
  section's style; the guideline is overshot, nothing is absent. Noted for the manager, not a defect.
- **N2 — a defensive default reads two ways.** `StreamJob._started` (`serve/server.py:9396-9400`) returns `True`
  when the stat is absent (contract "unknown = true"), while the handler's `_request_started`
  (`serve/server.py:9811-9822`) returns `False` for the same absent-stat state ("reached a route, but the engine
  never read a token"). Unreachable in practice — a `StreamJob` only exists after `Service._answer` has published
  the stat on the shared cancel (`serve/server.py:8261-8262`) — so no answer carries the wrong fact today; noted
  so the two readers stay deliberately different, not accidentally so.

### Observations — the report's two open questions, reviewed and agreed as scope decisions for the manager

- **O1 — the post-headers error body is not stamped (agreed: out of scope).** `_collect_wait`'s waited-request
  path (`serve/server.py:9931-9936`) answers an error whose 200 already went out with the ERR envelope unstamped.
  Contract line 52 requires "started" on "Every 5xx"; this answer is status 200, and contract line 53 covers
  exactly this path ("Check the body for 'error'") without naming the field. It is neither a 5xx nor a stream's
  error event, so neither the contract nor plan step 2 ("every 5xx ... and in a stream's error event") reaches it.
  The coder's "left as is" and the flag are correct; the manager may still want the field there for symmetry.
- **O2 — `response.failed` carries no "started" (agreed: out of scope, the manager's call).** The Responses
  stream's failure event (`serve/responses.py:475-482`) carries the Responses API's own error object
  (`{"code": "server_error", "message": ...}`), not the ERR envelope the contract's Errors section defines
  ("body as today ... also in a stream's error event"). The contract never names `response.failed`, and the
  non-streaming twin does become a stamped 500 via `code_of` + `_json` (`serve/server.py:11568`, `9788-9791`).
  Whether a Responses-API-shaped failure event should carry the field is a contract question for the manager, not
  a gap against this plan.

### Checked and clean

- **Correctness.** Step 1's sizes ride ERR-1 alone (`serve/errors.py:146-150`, pinned by the stray-kind test);
  `ContextOverflow` carries them (`serve/server.py:1146-1160`); `prepare`'s reordering keeps every old path —
  the only behaviour change is the plan's own: a too-long prompt against a last-known context is refused at once
  while starting/unloaded instead of the 503, and a fitting request keeps the retryable 503
  (`serve/server.py:7394-7431`, F2's restart path intact). Step 2 stamps one place (`errors.stamp_started`,
  `serve/errors.py:160-177`) fed by the request's own state; every 5xx site routes through the handler's `_json`
  (`serve/server.py:9788-9791`) or the loading gate's (`:12378-12381`, always false — nothing of a loading-gate
  request began), and every stream error event that exists is stamped (OpenAI `:11701-11716`, Anthropic
  `:11814-11827`, Ollama `:10409-10416`, the resume job `:9407-9413`); unknown = true, false for model_loading /
  switch / load / held cards per the manager's binding rule (`errors.py:174-175`, `test_request_facts.py:407-413`).
  Step 3's route sits after the door's key and before the model gate and prepare, so nothing runs and nothing is
  waited for (`serve/server.py:11062-11066`); `anthropic_prompt` mirrors `prepare`'s thinking rules exactly
  (`serve/families/__init__.py:131-146` vs `serve/server.py:7064-7070`), no MCP tools (the route adds none).
  Step 4's name is charset-gated at the door (`serve/server.py:4316`, `:11337-11346`), stored on the stat
  (`:8267`), shown on the Now/queued/history rows (`:4583`, `:6176`, `:8894`) and the log line (`:8941`), and
  used for display and log only — never rights or order (no other reader of `_client`). Step 5's any-case lookup
  is one rule across `match_name` / `find_config` (`serve/model_api.py:45-67`, `:94-118`) with the exact-spelling
  tie-break (`exact_key`/`spellings`/`spelled_as`, `:71-91`); the gate short-circuits an exact loaded spelling
  with no listing read and gives the loaded model the name when no exact spelling exists
  (`serve/server.py:10158-10186`), strict names and the N2 alias shadowing unchanged.
- **Locks / threads / stdout.** No lock is taken by any new code (the one `status_lock` in the diff is the test's
  own read helper, `test_request_facts.py:102-104`); the stat is published once and read field-wise (both fields
  init in `RequestStat.__init__`, `:4495`/`:4526` — no torn read); the done log line is still one `print` with
  the client suffix inside it (`serve/server.py:8940-8942`), so stdout interleaving is unchanged; no new thread.
- **Tests exercise the change.** `serve/test_request_facts.py` (34, new) runs a live server on the mock engine
  and would fail against the base for every step (the sizes, `started`, the route, the name, the twin 409);
  `test_wrong_model.py` `CaseNames` + the switching twin, `test_load_by_name.py`'s tie-break, `test_model_api.py`
  's `find_config` twins, `test_route_auth.py`'s route row, `test_starting.py`'s loading-gate `started:false` are
  all additive or strengthened — no existing test turned from answered to refused, no assertion weakened (the one
  edited expectation, `test_starting.py:79-81`, gains the new field; the manager's `48a253c2bd` retargets the
  unknown-case unit to ENGINE_FAULT because MODEL_LOADING is now expressly false, not unknown — that is the
  manager's own rule, kept).
- **No paths outside the repo, no secrets.** The only absolute path in the diff is the venv interpreter the
  report names for running tests; no key, token or session id anywhere; the client name is charset-gated so
  nothing unsafe is stored or logged.
- **D-069.** No card-product-name decision: no added line names a card (the `P40` in the diff is a base comment
  carried as context); `tools/lint/product_name.py` exits 0.
- **Env / generated files.** No new `SAGUARO_*` read (`tools/check_env_ban.py` rc 0, 3169 reads all allowlisted);
  `serve/qfn_engine.py` and `env_switches.py` untouched.

## Plan conformance

| Plan item | Status | Where |
|---|---|---|
| Preamble: build the contract exactly; Python only, no cards; one commit per part | done | all 5 step commits; no C++, no card |
| 1. context_length_exceeded carries prompt_tokens / max_tokens (left out when unnamed) / limit on every answer path, incl. Ollama; refusal before read/queue; test it incl. unloaded/loading | done (`4e5a90234b`) | `serve/errors.py:130-151`, `serve/server.py:1146-1160`, `:7394-7431`, `:10083-10095`; tests `test_request_facts.py` ContextFacts/OverflowUnit/RefusedBeforeTheQueue/RefusedWhileNotReady |
| 2. "started" on every 5xx and every stream error event, one place, off the request's own state; unknown = true; tests: engine dies before/during read/answer, loading, wait_expired, shutdown | done (`3f0ced5f4e` + manager `0e91552088`, `48a253c2bd`) | `serve/errors.py:160-177`, `serve/server.py:9788-9791`, `:9811-9822`, `:12378-12381`, stream sites above; tests StartedFacts/StartedWhileLoading/StartedWaitExpired/StartedWhileStopping/StartedUnit/NeverBegun |
| 3. POST /v1/messages/count_tokens: Anthropic body in, {"input_tokens": n} out; same key rule as /v1/messages; must not wait for a running read | done (`1c8c6c39b4`) | `serve/server.py:11062-11066`, `serve/families/__init__.py:107-152`; tests CountTokensAnthropic/CountedWhileHeld, `test_route_auth.py:122-123` |
| 4. X-Saguaro-Client in the Monitor's rows and the log line; escaped, length-limited | done (`cbac55bf36`) | `serve/server.py:4316`, `:11337-11346`, rows `:4583`/`:6176`/`:8894`, log `:8941`, `serve/web/monitor.js`; tests ClientName/ClientNameLive |
| 5. Model names in any case on one shared lookup; exact spelling wins between case-twins, else the loaded one; tests on OpenAI, Anthropic, Ollama | done (`73bb3c0b07`) | `serve/model_api.py:45-118`, `serve/server.py:10158-10186`; tests `test_wrong_model.py` CaseNames + switching twin, `test_load_by_name.py`, `test_model_api.py` |
| 6. NOT implemented here (done by wait-lines-145, merged on the integration) | done — correctly left alone by plan line 12 | report step 6; `row_started` is int-145-prep's, not this tree's (plan line 17: nothing owed here) |
| docs/USING.md, CHANGELOG 1.4.5, REPORT max 40 lines | done | `docs/USING.md:24-32`, `:148-160`; `CHANGELOG.md:30-36` (N1: over the 3-line guideline); report is 24 lines |
| Manager 12-31: started false for model_loading/switch/load/held cards, true otherwise; do_POST clears _req_cancel first; go on with step 4 | done (manager's commits kept) | `serve/errors.py:174-175`, `serve/server.py:10909`; step 4 committed after them |

Every numbered item is done on a commit; nothing is left for a later pass. The two open questions the report
raises (O1, O2) are scope decisions on paths the plan and contract do not require, correctly flagged rather than
silently passed — they are not plan items.

Rules checked: none touched (`plans/arch-next/SPEC-saguaro.md` absent — verified, `plans/` itself absent;
`ref/RULES.md` 1.4.1 + the 12-28 addition and the brief's D-069 checked instead).

## GPU / CUDA / HIP — stated, not deferred

No CUDA build and no HIP check are owed by this branch, and neither is deferred: the change touches no
`.cu`/`.cuh`/`.hip`/`.cpp`/`.hpp`, no CMake target, no `compile_commands.json` entry — every changed file is
Python, one Markdown pair and one ES module (`git diff --name-only eed2daf9c6..HEAD`). GPU tests left to the
manager: **none owed** — the branch starts no engine and changes no card behaviour; the standing integration runs
(the full ctest, the 668-file HIP sweep, the CUDA/HIP builds, the serve suites) cover it.

## Tests re-run here (one at a time, CPU only, `/opt/llm/saguaro/.venv/bin/python`)

`serve.test_request_facts` 34 OK · `serve.test_wrong_model` 26 OK · `serve.test_load_by_name` 10 OK ·
`serve.test_model_api` 32 OK · `tools.test_config_names` 29 OK · `serve.test_starting` 24 OK ·
`serve.test_route_auth` 8 OK · `serve.test_errors` 24 OK · `serve.test_server` 255 OK · `serve.test_models` 73 OK
· `serve.test_conversations` 40 OK · `serve.test_dashboard` 110 OK (imports `monitor.js` under the Node stubs) —
665 total, all green, matching the report's batches. Gates: `tools/lint/err_lint.py` clean,
`tools/check_env_ban.py` rc 0, `tools/lint/product_name.py` rc 0. The report's full 1387-test set is broader than
the modules the change touches; the twelve above are the ones that exercise it, re-executed rather than taken on
the report's word.

## Housekeeping

`tools/test_repo_tidy.py` is red at the tip over the committed REPORT files — `REPORT-strict-model-names-145.md`
was already in the tree at the base (`eed2daf9c6`), so it was red before this branch, as the report says; the
standing pattern commits these with `git add -f` and the manager's merge drops them. `REVIEW-RESULT.md` is the
only file I wrote and committed (named-path `-f`, the standing pattern); no code edited, no `git add -A`, no
`git stash`, no `cd` out, relative paths only, no sub-agents, no GPU test binary / engine / nvidia-smi load, no
Co-Authored-By / Claude-Session / Assisted-by lines, nothing pushed (the manager's job).