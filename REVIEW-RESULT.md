VERDICT: MERGE-WITH-NITS

Reviewed `git diff aef295ff39277160d6732a20f5f972b2ae7dec93..HEAD` (5 commits: a11220ee5 step 1, 61a596081 step 2,
321309075 step 3, ed95be444 step 4, 5e558b92c report) against PLAN-f7-live-prices-supervised.md and
REPORT-f7-live-prices-supervised.md. No correctness bugs and no blockers found; the change does what the plan asks
and the feature-OFF (unsupervised) path is unchanged. One small thread/lock-discipline nit and three observations
(the last two are the report's own open questions, confirmed).

## What I ran / checked

- `python -m unittest serve.test_savings -v` (the plan's test module, CPU-only, urlopen mocked): **Ran 42 tests, OK**
  - the 5 new ones pass, the 37 existing pass unchanged (matches the report).
- `node --check` on serve/web/settings.js (via a scratch copy, removed): syntax OK.
- Read-only checks of the step-2 message tests, the generated-file rule, the lock discipline and the feature-OFF
  paths (details under Findings / Verified below). No GPU code touched, built or run.

## Findings

### Nit 1 - `Ledger.reset()` reads shared state outside its lock (threads/locks)

`serve/savings.py:693` computes `keep` (reading `self.doc["live_prices"]`) *before* `with self.lock:` at
`serve/savings.py:694`, while the rest of the method reads `self.doc` (`prices`) under the lock. The server is a
`ThreadingHTTPServer` (`serve/server.py:9897`, `serve/server.py:10021`), so a concurrent `POST /api/savings/live`
(`set_live`, which writes `live_prices` under the lock) can land between the `keep` read and the lock acquisition;
`reset()` would then rebuild `doc` from the stale `keep` and drop the just-written choice from `token-savings.json`.
The window is narrow (two rare Settings actions) and there is no deadlock risk - `Ledger.lock` and `PriceBook.lock`
are never nested - but it is a lock-discipline slip on a threaded server. Fix: move the `keep = ...` line inside the
`with self.lock:` block. Non-blocking.

### Observation 2 - the unsupervised start now reads the ledger back (feature-OFF edge case)

`main()` passes `saved=savings.saved_live(led)` unconditionally
(`serve/server.py:11598-11599`). On a purely unsupervised install the ledger file never gains a top-level
`live_prices` (only the supervised branch of `set_live` writes it, `serve/savings.py:577-583`), so `saved_live`
returns None and the start is byte-identical to before - the feature-OFF requirement holds. But on a *mixed* install
(a prior supervised run wrote `live_prices` into the shared `token-savings.json`, and a later unsupervised run uses a
config that has no `live_prices`), the unsupervised start now enables live prices from the ledger where it previously
did not. This follows the plan's documented "env > config > ledger" precedence and is arguably right (the user's
choice persists across modes), but it is a behaviour change on the unsupervised path in that edge case. Flagging for
awareness, not as a defect.

### Observation 3 - a stale supervised config `live_prices` shadows the page's choice (report open question 1, confirmed)

Config beats ledger at the start, and `saguaro.py` copies `live_prices` into new configs (`SERVER_KEYS`,
`saguaro.py:6611`; the copy itself at `saguaro.py:6628`). A supervised config that inherited an explicit
`"live_prices": false` would make the page's supervised switch appear to do nothing across a restart (the switch
writes the ledger, the next start reads the config's false). The report documents this and notes the shipped
`configs/*.json` carry no `live_prices`, so it only bites installs that copied one. The precedence is the plan's, so
this is not introduced by the change; worth a follow-up if the manager wants the supervised page choice to win.

### Observation 4 - the switch is not shown under llama-swap while the model is unloaded (report open question 2, confirmed)

The Savings row keeps its existing `unloaded()` gate (`serve/web/settings.js:384`), so under llama-swap with the
model off the card the page asks nothing and the switch is not shown until the model is on it. The plan asks that the
switch "show and work under llama-swap"; it does once the model is loaded. Deliberately unchanged and transparently
reported (showing it unloaded would need a request that does not load the model). Not a blocker.

## Verified (no action needed)

- **Feature-OFF path unchanged.** Unsupervised `set_live` still writes the run config (`serve/savings.py:584-593`);
  `live_enabled(..., saved=None)` is identical to the old two-arg form for every existing call
  (`serve/savings.py:294-303`); the two `Ledger(...)` calls in `serve/test_server.py:2076` and `serve/test_server.py:2108`
  do not pass `supervised` and are unaffected. `saved_live(None)` (SAGUARO_SAVINGS_PATH=off) returns None
  (`serve/savings.py:284-285`), so that path is unchanged too.
- **Locks.** No nested acquire of a non-reentrant lock anywhere: the supervised `set_live` releases `Ledger.lock`
  before calling `book.set_live` (`serve/savings.py:577-594`); `report()` calls `book.refresh()` before taking
  `Ledger.lock` (`serve/savings.py:661-662`); `_save()` takes no lock. The new supervised write follows the existing
  `with self.lock: ... self._save()` pattern (`set_price`, `add`, `reset`).
- **Generated file.** `serve/qfn_engine.py` is unchanged and needed no regeneration: it is generated from
  `engines/qfn/serve/server.py` by `tools/saguaro/extract_qfn_engine.py`, which extracts only `StrataEngine`/`Vision`
  et al. - none of this change's files are its source, and `engines/qfn/serve/server.py` has no `/api/savings/live`
  of its own (grep: none).
- **Step-2 messages.** The three tests that assert them - `serve/test_server.py:4331-4335`,
  `serve/test_starting.py:206-209`, `serve/test_load_crash.py:210-214` - check only the "llama-swap" substring, which
  the new messages keep (they interpolate the supervisor name). The old text ("change models there", "pick another
  model id") is gone from `serve/` and `docs/` (grep: none).
- **Tests exercise the change.** `Page.test_the_live_switch_under_a_supervisor` (`serve/test_savings.py:342`) drives
  the real handler and asserts 200 (not the old 409), the ledger write and the config-owning 409;
  `SupervisedLive.test_the_choice_survives_a_restart` (`serve/test_savings.py:740`) exercises the read-back. Both
  would fail without the change. The request path the plan asks for is covered.
- **No secrets, no external absolute paths** in the diff; the tests use `tempfile` and clean up in `tearDown`.
- **Commits are per-step**, each touching only its files (step 1 savings/server/docs, step 2 server, step 3 settings.js,
  step 4 tests, then the report).

## GPU tests for the manager

**None.** No GPU code was touched, built or run - the change is pure Python/JS in `serve/` and `docs/`. The test
module the plan names (`serve.test_savings`) is CPU-only with the network mocked.