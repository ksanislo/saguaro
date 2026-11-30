# W1 (1.2.5) - opening / reloading the web page must not wake an unloaded model

Card: reload of the web interface on mangonel (llama-swap in front of Saguaro, models on demand) loaded the live
Qwen3.8-Flash-Next-UD-Q4_K_XL profile (11:09:50 PST); the engine came up "ready" and served no request.

## 1. Every request the page sends at load and on its timers, and which are model-routed

A request is model-routed under llama-swap when it resolves to `/upstream/<id>/...` (the page's own path), or to a
`/v1/*` path, or any path that carries a model id (the plan's step 1). The page's load-time and timer asks:

- `watchStarting` / `poll` (server.js) - while the model is off the card they ask only llama-swap's own
  `GET <root>running` (origin two levels up: loads nothing). When the model is `ready` they ask `health` and
  `metrics` under `/upstream/` - the model is already up, so nothing is started.
- boot chain (app.js): `loadChats` (browser storage, no fetch), `applyHealth` (no fetch), `loadMcp`, `loadTurbo`,
  `loadUpdate`, `resumePending` - all refuse while `unloaded()` (P125n). `poll` timer: 1 s `metrics`, 5 s `/running`
  while off-card, 10 s `mcp`/`loadMcp` - all gated.
- Settings / Models / Savings / Sidebar loaders (settings.js, models.js `loadModels`, sidebar.js `useSavings`,
  turbo.js) - refuse while `unloaded()`; the Savings popover and Settings dialog only open on a user action.
- The one exception: **the Models page's `SupervisedModels` fetched `<root>v1/models` at open-or-reload** (models.js).
  That is a `/v1/*` path llama-swap routes to a model and starts it for. Its ask sits at the **origin root**, not
  under `/upstream/`, so the metrics gate never considered it. This is exactly the card: a reload on the Models view
  started the profile, llama-swap answered the listing, and the engine served no real request.

Empirical check (scratch/probe.mjs, the repo's Node page harness): a behind-llama-swap page opened with the model
off the card asks **only** `["/running"]` and boots `unloaded` - the chat/monitor boot chain is clean. `v1/models` was
the only load-time model-routed ask left in the page.

## 2. What changed

- `serve/web/server.js` - new `loadSwapModels()`: reads the Models list from llama-swap's own
  `GET <root>running` (the way `swapState`/`swapRunning` already read it), which loads nothing. A 404/401/403 or a body
  that is not llama-swap's `{"running": [...]}` shape is "no gate" and returns `null`; a blip also returns `null`. It
  never sends a `/v1/*` or `/upstream/` request.
- `serve/web/models.js` - `SupervisedModels` now calls `loadSwapModels()` instead of `fetch(<root>v1/models)`. It lists
  the models `running` reports (with each one's state), and "open" stays a link to that model's page (`<root>upstream/<id>/`)
  - the deliberate click, a user action. When there is no gate it shows **"Model not loaded - it starts when you send a
  message ..."** rather than the old "The model list did not load (HTTP ...)" error. The now-unused `headers` import was
  dropped.

## 3. Saguaro without llama-swap is unchanged

`SupervisedModels` renders only when `/health` names a supervisor (ModelsPage). With no supervisor the Models page still
uses `loadModels()` (`api/models`) as before. Plain Saguaro (the server is the model) polls `metrics`/`health` relative
to its own port as it always did. No server-side (`serve/server.py`) change, so no `qfn_engine.py` re-extract.

## Files changed
- serve/web/server.js
- serve/web/models.js
- serve/test_dashboard.py (new Node page tests)

## Tests run (one module at a time)
- `serve.test_dashboard.PageLogic` - 41 OK, including the two new W1 tests:
  - `test_the_models_page_lists_from_running_and_never_asks_v1_models`: the Models view asks only `<root>running`,
    returns the running models, and the page text carries no `v1/models` warm-up.
  - `test_the_models_page_shows_not_loaded_when_running_refuses`: a 404 `<root>running` gives `null` (the unloaded
    branch) after asking only `running`, and the page text has the unloaded sentence.
- `serve.test_new_engines_ui` - 39 OK (loads models.js in Node).
- `serve.test_starting.PageStart` - 5 OK (the starting/gate behaviour is untouched).

## Open questions
- **Static page files still live under `/upstream/<id>/`.** On the *default chat view* the page's JS already asks only
  `/running` at an off-card reload, so it wakes nothing; but the browser must still fetch `index.html` and `web/*.js`
  under `/upstream/<id>/` to draw the page, and a proxy that starts a model for every `/upstream/<id>/*` request will
  start the profile to serve them. Closing that fully is a proxy-mapping decision (serve the Saguaro web UI at a
  non-model-routed path, or open the page on Saguaro's own port as docs/RELEASE-CHECKS.md suggests); it lives in
  `/etc/llama-swap/config.yaml`, outside this worktree, so it is not changed here. The W1 fix removes the one model-
  routed request the page itself was *sending* at load.
- **The `/running` list can be shorter than `/v1/models`.** llama-swap's `running` lists models it currently holds
  (ready / starting), not necessarily every configured profile, so the supervised Models list may show fewer rows than
  the old `/v1/models` did. Accepted: listing must not wake a model, and "open" still reaches any model's page.
- **No `/running` on an older proxy / a refused key**: `loadSwapModels()` treats it as "no gate" and shows the unloaded
  sentence; this matches the gate's existing "an answer that is not llama-swap's shape is no gate: poll as today" rule.
