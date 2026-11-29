# S1 - Settings: the client-network allow list and the low-priority idle grace - report

Base: dev (1.2.5-dev, on top of the merged serve/allow-networks). Settings gets a "Network"
group: the "allow" list and the low-priority idle grace, saved into the run config the way the
Port setting saves.

## What changed

### 1. Server - serve/server.py (commit 6f8817798)
- `GET /api/network` -> `Service.network_info()`: `{"allow": [...], "idle_s": 5.0, "saved": bool}` -
  the allow list as the running server holds it (`Server.allow`, what `verify_request` checks), the
  grace as the queue reads it now, and whether a run config exists to save into.
- `POST /api/network` -> `Service.set_allow()` / `Service.set_priority_idle()`:
  - `"allow"` is validated exactly like start-up validates it (`parse_allow` - a bad entry names
    itself, nothing saved) and stored as the canonical strings (`10.0.0.5` -> `10.0.0.5/32`).
  - It is applied at once, not only at the next start: `verify_request` reads the live
    `httpd.allow`, so `set_allow` updates it (`serve()`/`take_over()` now keep `svc.http_server`).
    The page therefore says "no restart" instead of the restart sentence the plan allowed for a
    server that could not change it live. Loopback stays let in, so the page cannot lock itself out.
  - The idle grace validates 0..3600 s (0 = no grace, default stays 5), is set into the
    environment (the queue re-reads `SAGUARO_PRIORITY_IDLE_S` on every grant check, so it applies
    at once) and saved into the run config as a new config key `"priority_idle_s"`, read at start
    by `apply_server_env` - the environment variable and the config's own `"env"` entry keep the
    lead, as they do over every server setting.
  - Both save through a new `_save_run_config` (the tmp-file-and-replace the Port's `_save_port`
    used; `_save_port` now calls it too). A server without a config refuses, like the Port does.
  - Under a supervisor (`llama-swap`) POST is refused with the 409 the Port gets; foreign Origin
    403, non-JSON 415, like the other setting endpoints (`_own_page`).

### 2. Page - serve/web (commit 4e89609c2, plus edd6704df)
- `settings.js`: a "Network" section (after Model) in the existing `Row`/`set-block`/`field` look:
  "Answer only these networks" (a text input, Save like the thinking budget's, Enter saves, the
  bad entry said in place) and "Low-priority idle grace" (seconds, 0 = no grace). A supervised
  server gets the "its configuration, not this page's" note; a config-less one gets the read-only
  rows with where to set it instead. Exported for the dashboard test, as `Tools`/`About` are.
- `server.js`: `loadNetInfo`, `saveAllow`, `saveIdleGrace`, and the entry check in words -
  `allowError` (octets <= 255, prefix <= 32; IPv6 by shape incl. a scope, prefix <= 128;
  `parse_allow` still has the last word on save) and `idleError` (0..3600).
- `state.js`: `S.netInfo`; `sprite.svg`: a globe icon; the dialog now loads seven rows.

### 3. Tests - serve/test_server.py, serve/test_dashboard.py (commit 93f1c9e32)
- `test_server.NetworkSettings` (11 tests): the GET (applied list from the config, the default 5,
  saved); a list saved as `parse_allow` reads it and then refused/allowed by `verify_request` at
  once; emptying it back to every client; bad entries (`400`, message names it, config untouched);
  the grace saved and read back (`priority_idle_seconds()`, 0 kept); bad graces refused; both
  fields or one; foreign Origin 403; no-config refusal; supervisor 409; the `"priority_idle_s"`
  config key and its precedence (env > config env > key > default 5).
- `test_dashboard`: the unloaded-gate test now expects the seven asks incl. `api/network`;
  a new `PageLogic` test renders the Network section (list and grace as the server has them, the
  config-less note with no Save offered, the supervisor note) and checks `allowError`/`idleError`.

### 4. Docs - docs/SETTINGS.md (commit c52a60b5e)
New config row `"priority_idle_s"`; the `"allow"` and `SAGUARO_PRIORITY_IDLE_S` rows now say the
page shows and saves them and that changes are followed at once.

## Tests run (one module at a time, no servers beyond the mock-engine test servers)
- `serve.test_server`: baseline OK (186), after the change OK (197).
- `serve.test_dashboard`: baseline OK (91), after the change OK (92).
- `node --check` on the changed JS; a Node render smoke of the new section (scratch, removed).

## Open questions
- Live vs restart for the allow list: applied live (see above). If Ken prefers the saved-only
  wording, it is the page's sentence and `set_allow`'s two lines, not the shape of the API.
- The idle grace's 3600 s cap is my choice (the plan only fixed the default at 5).
- A config-less server cannot change either setting from the page (Port precedent); a live-only
  change there would need the page to say "until the next start".
- CHANGELOG.md untouched (written at release).
