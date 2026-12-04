# REPORT-f6-switch-who.md (12-04)

Plan: PLAN-f6-switch-who.md - the server says WHO switched the model, and can be pinned.
Base: dev (saguaro/dev), branch saguaro/q1-f6-switch-who. One commit per numbered step, plus this report.
No GPU anything: the mock engine only, CPU-only tests; no engine binary, no nvidia-smi.

## What changed

### Step 1 - every switch logs who asked it (commit 116ef2cc0)

serve/server.py, handler helpers next to `_json`:

* `_who()` - the client's address and its User-Agent when it sends one;
* `_switch_log(path, requested, resolved)` - one line per switch:
  `[saguaro] model switch: <path>: <requested> -> <config> (from <address>, User-Agent "...")`;
* `_unload_log(path, model)` - one line per unload by request, the same fields:
  `[saguaro] model unload: <path>: <model> (from <address>, User-Agent "...")`.

Where they are called, and the path label each carries:

| path | label | where |
|---|---|---|
| POST /models/load (the swap branch) | `Models page` | `_mapi_target(..., load=True)` after `svc.switch_model` |
| POST /api/models/switch (the page's own Switch) | `Models page` | `_models("switch")` after `svc.switch_model` |
| /v1/chat/completions, /v1/responses, /v1/messages naming another installed model | `OpenAI load-by-name` | `_load_by_name` after `svc.switch_model` |
| POST /api/chat, /api/generate naming another installed config | `Ollama /api` | `_mapi_target(..., load=False)` after `svc.switch_model` |
| POST /models/unload | `Models page` | `_llamacpp_model("unload")`, only when the unload happened (state "unloaded") |
| /api/chat, /api/generate with an empty body and keep_alive 0 | `Ollama /api` | `_mapi_chat`, only when the unload happened |

The old `[saguaro] load by name: <from> -> <to> (requested by a chat)` line is replaced by the unified one (one line
per switch, now with the address and the User-Agent).  docs/SETTINGS.md: the `SAGUARO_LOAD_BY_NAME` row's log-line
description updated to match.

### Step 2 - pin_model (commit 93dce31d9)

* serve/server.py: `pin_model_setting(cfg)` - on only when the run config has `"pin_model": true`;
  `--pin-model` on the server's command line; main() sets `svc.pin_model` from either and prints one line at the
  start ("model pinned: ...").  No environment variable was added (the plan names the config key and the flag).
* Refusals, both a 409 whose message names the config asked for and the config loaded:
  - `_mapi_target` (so POST /models/load and the Ollama /api chat/generate swap), checked after the "it is the
    loaded model" answer and before the manage gate and the restart check;
  - `_load_by_name` (the /v1 chat routes), checked at the same point in its flow.
* The Models page's own Switch (POST /api/models/switch) is NOT refused by the pin - the owner's choice (it is also
  behind `_own_page`, the app's own page only).  Unloads are not switches: the pin leaves them alone.
* docs/SETTINGS.md: a `"pin_model"` row in the Config keys table (after `"idle_unload_s"`).
* The setup does not write the key: setup.py never mentions it (checked - it also does not write `load_by_name` or
  `model_management`; nothing to remove).

### Step 3 - tests (commit fd07d27c0)

serve/test_switch_who.py, 14 tests against the mock engine (the `Served` harness of serve/test_models.py, a temp
models folder with the GLM config running and the DeepSeek one installed):

* `Setting` (2): pin_model_setting off by default, on for `"pin_model": true`.
* `Who` (6): /models/load, the /v1 load-by-name, the Ollama /api chat and the page's own Switch each log exactly one
  `model switch:` line carrying the label, the client's address (127.0.0.1), the User-Agent sent ("who-test/1.0"),
  the requested name and the resolved config; an unload by request logs its `model unload:` line both over
  /models/unload and over /api/generate keep_alive 0 (Service.unload mocked - the mock engine cannot unload, the
  pattern test_model_api's keep-alive test uses); the old "requested by a chat" line is gone; a request for the
  loaded model logs no switch.
* `Pinned` (6): the pin refuses the /v1 load-by-name, the Ollama /api chat and /models/load with a 409 naming both
  configs and switching nothing; it allows the Models page's own Switch (202, the config becomes the one to start);
  the loaded model still answers on /api/chat and /v1/chat/completions; an unload still works.

## Files

* serve/server.py (steps 1-2)
* serve/test_switch_who.py (new, step 3)
* docs/SETTINGS.md (steps 1-2)

## Tests run

* `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_switch_who -v` - **14 tests, OK** (the module the plan
  names; run once, after the last edit to it).
* `/opt/llm/saguaro/.venv/bin/python -m serve.server --help` - `--pin-model` shows with its help text (argument
  parsing only; no server started).
* No GPU work of any kind, so nothing to hand to the manager for GPU.

Adjacent modules that exercise the changed code but that the plan does not name - NOT run here (per the run-only-
what-the-plan-names rule); all CPU/mock, for the manager if wanted:

* serve/test_model_api.py - `test_swap_on_request` runs the very /api/chat and /models/load swap branches changed here;
* serve/test_load_by_name.py - the load-by-name setting and name matching (untouched, adjacent);
* serve/test_models.py - `Page.test_switch*` runs POST /api/models/switch (the path that now logs);
* serve/test_server.py - the /models/load, /models/unload route tests and the idle-unload tests;
* serve/test_switch.py - the switch start behaviour (untouched, adjacent).

## Open questions

1. The delete-then switch: deleting the running model on the Models page with a `then` switches inside
   `Service._delete_running` - no who-line is logged for that switch (the delete's own log line already names both
   models, and the caller's address is one step away in the handler).  Step 1's three paths do not include it; left
   alone.  Say the word if it should log a "Models page" line too.
2. "Models page" labels two endpoints: the page's own Switch (/api/models/switch) and llama.cpp's /models/load (the
   plan's background calls POST /models/load "the Models page" - Open WebUI's Models page uses it).  Both log the
   same label; the requested name and the resolved config tell them apart in the line.
3. The pin's 409 is checked before the manage gate, so a client without the API key also gets the 409 (naming the
   loaded config) instead of the gate's 403 when the pin is on.  The loaded config's name is public over /api/tags
   and /api/ps anyway; moving the check one line down (after the gate) hides it from unauthenticated callers if that
   is preferred.
4. No CHANGELOG entry: the plan does not ask for one and 1.2.14 is unreleased - the manager may want a line in the
   dev section at release time.