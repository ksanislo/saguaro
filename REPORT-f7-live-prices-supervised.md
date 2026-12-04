# REPORT - F7: "Update API prices once a day from OpenRouter" works under llama-swap

Branch `saguaro/q1-f7-live-prices-supervised`, base `aef295ff3` (dev). Four steps, one commit each, plus this report.
CPU-only throughout: no GPU code touched, no engine run, no GPU tests (there are none for this change).

## What changed

The plan: `serve/server.py` refused `POST /api/savings/live` under a supervisor (`svc.supervisor` set, i.e.
llama-swap) with the message "...switches the models: change models there" - wrong advice, because turning live
prices on needs NO restart: `savings.Ledger.set_live` applies at once (`book.set_live`) and only SAVES the choice
for the next start.

### Step 1 - the switch works under a supervisor; the choice is kept where the server owns it (commit a11220ee5)

- `serve/server.py`
  - `do_POST`: `/api/savings/live` removed from the list of asks refused under a supervisor; the handler itself is
    unchanged (it already applied at runtime and answered with the new report). Its comment now says the choice is
    saved in the run config, or under a supervisor in the savings ledger file.
  - `main()`: the `savings.Ledger` is built with `supervised=bool(supervisor)` and `live=` now resolved from three
    sources - `savings.live_enabled(cfg.get("live_prices"), saved=savings.saved_live(led))`.
- `serve/savings.py`
  - New `saved_live(path)`: the ledger file's (`token-savings.json`) top-level `"live_prices"`, as True/False, or
    None when the file is missing, unreadable or says nothing (a non-bool value says nothing).
  - `live_enabled(cfg_value, env, saved)`: precedence at the start is now SAGUARO_LIVE_PRICES > the run config's
    `"live_prices"` > the choice saved in the ledger file (the first two as before; `saved` defaults to None, so
    every existing call behaves identically).
  - `Ledger.__init__(..., supervised=False)`; `Ledger.set_live`: under a supervisor the choice is written to the
    ledger file's own `"live_prices"` (the file the server already writes) and NOT to the run config - the
    supervisor owns those; with no ledger file (`SAGUARO_SAVINGS_PATH=off`) it applies to that start only. The
    `SAGUARO_LIVE_PRICES` runtime refusal (env says the opposite: 400, nothing written, no fetch) is unchanged.
  - `Ledger.reset` keeps the saved choice (a setting, not a count).
  - Module docstring documents where the switch's choice is kept and the start's precedence.
- `docs/SETTINGS.md`: the "Live API prices" section says the switch saves `"live_prices": true` in the run config -
  or, under llama-swap, which owns the run configs, in `token-savings.json`, read back at the start behind the
  environment and the config.

Unsupervised behaviour is unchanged: the switch still saves `"live_prices"` in the run config.

### Step 2 - the refusals that stay name what is refused and why (commit 61a596081)

`serve/server.py`, three places that refused under a supervisor with "...change models there (pick another model
id), not here":

- the POST list (`/api/port`, `/api/network`, `/api/update`, `/api/models/settings|switch|delete|leftovers`,
  `/api/context`, `/api/turbo`, `/api/pull`, `/api/delete`) now answers: "this server runs under <supervisor>,
  which starts, stops and switches the models and owns their configs: <path> would restart this server, move it or
  rewrite a config it owns, so it is refused here - make that change in <supervisor>, not through this server".
- `start_last_good` and `start_again` (the failed/crash page's buttons) now say the supervisor owns the starts and
  the config cannot be started from here - start it in <supervisor>.

All three still name the supervisor (the existing tests assert only the "llama-swap" substring, which they keep).

### Step 3 - the web page (commit 321309075)

`serve/web/settings.js`, `Savings()`: the switch already shows under llama-swap (the Savings section has no
supervisor gate; the server-side 409 was the only thing stopping it, removed in step 1) and its POST goes to this
server like every other `api/` call. The row's sub-text now adds, when `S.health.supervisor` is set: "This server
runs under <supervisor>, which owns the run configs: the switch is kept in this server's own savings file and
survives restarts." The request path is tested in step 4 (`Page.test_the_live_switch_under_a_supervisor`).

### Step 4 - tests (commit ed95be444)

`serve/test_savings.py`, +5 tests (urlopen mocked throughout, as the module is):

- `Page.test_the_live_switch_under_a_supervisor` (the request path): with `svc.supervisor = "llama-swap"` and a
  supervised ledger, `POST /api/savings/live {"live": true}` answers 200 with `live: true` (no 409), the fetch
  starts, the choice lands in `token-savings.json` and NOT in the run config; `POST /api/port` is still 409 and
  the message names `/api/port` and `llama-swap`.
- `SupervisedLive.test_supervised_the_choice_goes_to_the_ledger_file_not_the_config`: the switch applies at once,
  the daily fetch starts, the choice is in the ledger file, the run config untouched.
- `SupervisedLive.test_the_choice_survives_a_restart`: a second start reading `live_enabled(None, saved=
  saved_live(...))` comes back live (and its fresh cache dials nothing); turning it off writes the ledger again,
  not the config.
- `SupervisedLive.test_the_environment_and_the_config_still_beat_the_saved_choice`: env > config > ledger;
  `saved_live` returns None for a missing/unreadable/non-bool file and for `None`.
- `SupervisedLive.test_reset_keeps_the_saved_choice`: `reset()` zeroes the counts and keeps `"live_prices"`.

Unsupervised ("config as today") stays covered by the existing `OpenRouterPrices.test_the_setting_and_its_priority`
and `test_the_environment_beats_the_switch_while_running` (run, pass).

## Files

- `serve/savings.py`, `serve/server.py`, `serve/web/settings.js`, `serve/test_savings.py`, `docs/SETTINGS.md`
- this report.

`serve/qfn_engine.py` untouched (generated; nothing in this plan touches `engines/qfn/` - `engines/qfn/serve/server.py`
has no `/api/savings/live` of its own, checked).

## Tests run and results

- `python -m unittest serve.test_savings -v` - **Ran 42 tests, OK** (the plan's test module; CPU-only, no network:
  urlopen is mocked). The 5 new tests pass; the 37 existing ones pass unchanged.
- Syntax checks only (not test modules): `py_compile` on `serve/savings.py`, `serve/server.py`,
  `serve/test_savings.py`; `node --check` on the edited `serve/web/settings.js` (via a scratch copy, removed).

Not run (the plan names no other modules; per the run rules only the plan's modules are run):

- `serve/test_server.py` (`test_under_a_supervisor_the_supervisor_owns_the_server`), `serve/test_starting.py`
  (`test_the_button_is_refused_where_it_cannot_work`), `serve/test_load_crash.py`
  (`test_the_button_refuses_a_supervisor_and_a_vanished_config`) touch the step-2 messages; each asserts only that
  the 409 message contains "llama-swap", which the new messages keep.
- `serve/test_dashboard.py` walks the page's JS with node; the `Savings` section is not exported for that walker,
  and the settings.js change is a string in the row's sub (parse-checked above).

GPU tests for the manager: **none** - no GPU code was touched, built or run.

## Open questions

1. A stale `"live_prices"` in a supervised run config shadows the page's choice. The plan fixes the start's
   precedence as env > config > ledger, and that is what is implemented. But `saguaro.py` copies `live_prices`
   from the install's most recent config into new configs (`SERVER_KEYS`, saguaro.py:6611), so a supervised config
   can carry an explicit `"live_prices": false` from before: the page's switch then writes the ledger, yet the next
   start reads the config's false and the switch appears off again. If the manager wants the page's supervised
   choice to win, either the precedence inverts when `supervised` is set (ledger > config), or `set_live` under a
   supervisor drops the stale key from the config (which the plan forbids - the config is the supervisor's).
   Shipped `configs/*.json` carry no `live_prices`, so this only bites installs that copied one.
2. Under llama-swap with the model unloaded, the Savings row keeps its existing gate: the page asks nothing
   (`unloaded()`), so the switch is not shown until the model is ready - asking would make llama-swap load the
   model. Deliberately unchanged (the plan asks that the switch show and work, which it does once the model is on
   the card); say the word if it should show even unloaded (it would need a request that does not load the model,
   which behind `/upstream/` does not exist).
3. `SAGUARO_SAVINGS_PATH=off` under a supervisor: the switch applies to that start only (no file to keep it in);
   documented in `set_live`'s docstring, not refused. Fine as is?