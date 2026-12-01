# R6 report - docs/USING.md's API section matches the server's real routes

Role: coder. Plan: `PLAN-r6-api-doc-audit.md`. Branch: `saguaro/q1-r6-api-doc-audit`, base dev.
Docs + one test only; no code under serve/ or saguaro.py was touched; nothing GPU was built or run.

## What changed

1. **Route inventory** (step 1, no files): every path the request handlers in `serve/server.py` answer, read out of
   the `do_GET` / `do_POST` / `do_DELETE` blocks of both the running `Handler` (make_handler) and the `LoadingHandler`
   (make_loading_handler): method, path, the api-key gate (`_authorized`), the own-page gate (`_own_page` /
   `_foreign_page`), the model-management gate (`_mapi_gate`), the request fields each dialect reads
   (`serve/frontend.py` `openai_to_messages` / `anthropic_to_messages`, `serve/responses.py` `normalize_request`,
   `serve/model_api.py` `_options`/`chat_to_openai`/`generate_to_openai`, `Service.check_request`,
   `check_request_sampling`) and the answer codes. serve/frontend.py registers no routes of its own (it is the
   conversion layer for `/v1/messages`); serve/model_api.py answers through the Handler's `/api/*` and `/models/*`
   routes. 69 distinct routes.
2. **docs/USING.md** (commit `eff75da91`): the old file named only three routes in prose and no fields; nothing in
   it was wrong, so nothing was removed or renamed - the API bullet now points at a new **## The HTTP API: every
   route** section: auth / CORS / error-code paragraph, five tables (chat APIs; page+status+listing;
   Ollama-shaped model API; own-page dashboard controls; the loading page) with all 69 rows, per-API field lists
   with the real names (`max_tokens`/`max_completion_tokens`, `return_progress`, `stop` vs `stop_sequences`,
   `reasoning_effort` / `reasoning.effort` / `chat_template_kwargs` / Anthropic `thinking.budget_tokens` /
   `output_config.effort`, the `repeat_penalty`/`repeat_last_n` aliases, `ignore_eos`, `logit_bias`,
   `logprobs`+`top_logprobs`, `loop_guard`, `turbo`, `priority` + `X-Saguaro-Priority`), the Responses allowed-field
   set (anything else is a 400), and four short curl examples (chat, messages, responses, pull; the priority
   header is covered by the existing bullet and the field lists). The existing `8080` claim was checked against
   the code: saguaro.py's `--port` default is 8080 (the `serve.server` module's own CLI default is 8095, dev
   only) - kept as is.
3. **tools/test_api_doc.py + .github/workflows/tests.yml** (commit `c5104b8e9`): the new test parses the `do_*`
   blocks (path `==`, `in (...)` lists including the multi-line supervisor one, `startswith()` families mapped
   through `PREFIX_ROUTES` - a family with no map entry fails and names its line) and docs/USING.md's
   `| METHOD | /path |` rows, and checks both directions: every registered route documented, every doc row still
   registered, plus a guard that the extraction itself saw the three chat dialects. tests.yml gets its own step
   next to `test_settings_doc.py` so a docs gap names itself in the run log (the tools discover picks it up too).

## Route -> code line -> doc line

69 routes; the code column is where the path is first matched (routes that also appear in the supervisor-refusal
list at serve/server.py:9020 or in the reload/load-by-name pre-checks around 9139-9156 list their first line;
`/api/tags &c` share one `path in (...)` line, `/models` + `/v1/models` likewise, and the `/v1/...` chat rows also
recur at 9151/9153/9156/10211).

| Method | Path | serve/server.py | docs/USING.md |
|---|---|---|---|
| DELETE | `/api/delete` | serve/server.py:8751 | docs/USING.md:168 |
| DELETE | `/v1/responses/{id}` | serve/server.py:8749 | docs/USING.md:63 |
| GET | `/` | serve/server.py:8840 | docs/USING.md:130 |
| GET | `/api/catalog` | serve/server.py:8762 | docs/USING.md:162 |
| GET | `/api/context` | serve/server.py:8874 | docs/USING.md:187 |
| GET | `/api/models` | serve/server.py:8903 | docs/USING.md:199 |
| GET | `/api/network` | serve/server.py:8885 | docs/USING.md:191 |
| GET | `/api/port` | serve/server.py:8881 | docs/USING.md:189 |
| GET | `/api/ps` | serve/server.py:8762 | docs/USING.md:161 |
| GET | `/api/pull/status` | serve/server.py:8762 | docs/USING.md:163 |
| GET | `/api/report` | serve/server.py:8916 | docs/USING.md:210 |
| GET | `/api/savings` | serve/server.py:8907 | docs/USING.md:204 |
| GET | `/api/tags` | serve/server.py:8762 | docs/USING.md:160 |
| GET | `/api/thinking-budget` | serve/server.py:8878 | docs/USING.md:193 |
| GET | `/api/turbo` | serve/server.py:8889 | docs/USING.md:195 |
| GET | `/api/turbo/options` | serve/server.py:8893 | docs/USING.md:197 |
| GET | `/api/update` | serve/server.py:8911 | docs/USING.md:208 |
| GET | `/api/version` | serve/server.py:8762 | docs/USING.md:159 |
| GET | `/fonts/{name}` | serve/server.py:8769 | docs/USING.md:133 |
| GET | `/health` | serve/server.py:8847 | docs/USING.md:134 |
| GET | `/mcp` | serve/server.py:8835 | docs/USING.md:143 |
| GET | `/metrics` | serve/server.py:8812 | docs/USING.md:136 |
| GET | `/metrics/prometheus` | serve/server.py:8822 | docs/USING.md:137 |
| GET | `/models` | serve/server.py:8939 | docs/USING.md:139 |
| GET | `/models/sse` | serve/server.py:8759 | docs/USING.md:173 |
| GET | `/props` | serve/server.py:8956 | docs/USING.md:141 |
| GET | `/settings` | serve/server.py:8831 | docs/USING.md:144 |
| GET | `/slots` | serve/server.py:8959 | docs/USING.md:142 |
| GET | `/status` | serve/server.py:8925 | docs/USING.md:135 |
| GET | `/v1/models` | serve/server.py:8939 | docs/USING.md:140 |
| GET | `/v1/responses/{id}` | serve/server.py:8766 | docs/USING.md:62 |
| GET | `/v1/status` | serve/server.py:8970 | docs/USING.md:138 |
| GET | `/v1/strata/stream` | serve/server.py:8973 | docs/USING.md:149 |
| GET | `/web` | serve/server.py:8784 | docs/USING.md:132 |
| GET | `/web/{name}` | serve/server.py:8794 | docs/USING.md:131 |
| POST | `/api/chat` | serve/server.py:9009 | docs/USING.md:169 |
| POST | `/api/context` | serve/server.py:9020 | docs/USING.md:188 |
| POST | `/api/conversations/{id}/priority` | serve/server.py:9032 | docs/USING.md:211 |
| POST | `/api/delete` | serve/server.py:9009 | docs/USING.md:167 |
| POST | `/api/generate` | serve/server.py:9009 | docs/USING.md:170 |
| POST | `/api/last-good/start` | serve/server.py:10189 | docs/USING.md:222 |
| POST | `/api/load-again` | serve/server.py:10198 | docs/USING.md:223 |
| POST | `/api/models/delete` | serve/server.py:9020 | docs/USING.md:202 |
| POST | `/api/models/leftovers` | serve/server.py:9020 | docs/USING.md:203 |
| POST | `/api/models/settings` | serve/server.py:9020 | docs/USING.md:200 |
| POST | `/api/models/switch` | serve/server.py:9020 | docs/USING.md:201 |
| POST | `/api/network` | serve/server.py:9020 | docs/USING.md:192 |
| POST | `/api/port` | serve/server.py:9020 | docs/USING.md:190 |
| POST | `/api/pull` | serve/server.py:9009 | docs/USING.md:164 |
| POST | `/api/pull/cancel` | serve/server.py:9009 | docs/USING.md:165 |
| POST | `/api/savings/live` | serve/server.py:9020 | docs/USING.md:207 |
| POST | `/api/savings/prices` | serve/server.py:9091 | docs/USING.md:206 |
| POST | `/api/savings/reset` | serve/server.py:9080 | docs/USING.md:205 |
| POST | `/api/show` | serve/server.py:9009 | docs/USING.md:166 |
| POST | `/api/thinking-budget` | serve/server.py:9056 | docs/USING.md:194 |
| POST | `/api/tokens` | serve/server.py:9130 | docs/USING.md:148 |
| POST | `/api/turbo` | serve/server.py:9020 | docs/USING.md:196 |
| POST | `/api/turbo/options` | serve/server.py:9074 | docs/USING.md:198 |
| POST | `/api/update` | serve/server.py:9020 | docs/USING.md:209 |
| POST | `/detokenize` | serve/server.py:9136 | docs/USING.md:147 |
| POST | `/models/load` | serve/server.py:9003 | docs/USING.md:171 |
| POST | `/models/unload` | serve/server.py:9003 | docs/USING.md:172 |
| POST | `/settings` | serve/server.py:9012 | docs/USING.md:145 |
| POST | `/tokenize` | serve/server.py:9133 | docs/USING.md:146 |
| POST | `/v1/chat/completions` | serve/server.py:9139 | docs/USING.md:60 |
| POST | `/v1/messages` | serve/server.py:9139 | docs/USING.md:65 |
| POST | `/v1/responses` | serve/server.py:9139 | docs/USING.md:61 |
| POST | `/v1/responses/{id}/cancel` | serve/server.py:9006 | docs/USING.md:64 |
| POST | `/v1/strata/cancel` | serve/server.py:9015 | docs/USING.md:150 |

(`GET /health` and `/models` + `/v1/models` are also answered by the LoadingHandler at serve/server.py:10169 and
10179 during a start/switch; OPTIONS is answered for `/v1/*` only and registers no path literal - it is a prose
row, not a table row.)

## Tests run and results (CPU only, no GPU)

- `python tools/test_api_doc.py` -> 4 tests, OK.
- `python -m unittest discover -s tools -p "test_api_doc.py"` (the CI discover shape) -> OK.
- Guard sanity: deleting the `POST /detokenize` row from USING.md -> 1 failure naming it; adding a fake
  `GET /nope` row -> the stale-row failure; both reverted, green again.
- serve/test_*.py and the rest of the tools suite were not run: no file under serve/ or saguaro.py changed
  (the plan names only the new module); the tests.yml steps cover both on the CI runner.
- GPU tests: none to list - nothing engine-side was built or run; the card round is unaffected by this change.

## Things the audit noticed in the code (said, not changed - the code is the truth for the docs)

1. `POST /v1/messages/count_tokens` (Anthropic's token count) is not answered - a Claude Code-style context meter
   calling it gets 404. The prompt counter exists only as `/api/tokens`, which takes the API key like every other
   POST but has no own-page gate (serve/server.py:9130). Candidate follow-up: answer it, and consider gating
   `/api/tokens` with the others.
2. `GET /metrics` (`requests=all`) and `GET /api/update` (`force=1`) test the raw path for the marker rather than
   parsing the query - any path containing the word matches (serve/server.py:8816, 8915). Harmless today.
3. `cors_origins` and the OPTIONS preflight cover `/v1/*` only, so a page on another address cannot call
   `/tokenize`/`/detokenize` even when allowed (serve/server.py:8602). Documented as-is.
4. `GET /v1/responses/{id}?stream=true` replays a **background** run's retained events; on a plain stored
   response it is a 409 "background event history is no longer retained" (serve/server.py:8657-8661) - the docs
   row says background replay.
5. `POST /api/models/switch|settings` answer 202 while `delete`/`leftovers` answer 200 unless something is still
   deleting (serve/server.py:9306); the docs paragraph says the settings/restart ones are 202.
6. `GET /settings` returns only the shared defaults (`{"shared", "defaults"}`), not the run config - the row says
   so; and `GET /props?model=` 404s for any name but the loaded one.

## Open questions for the manager

- Implement `/v1/messages/count_tokens` (finding 1)? It is the one Anthropic-route field/route clients expect
  that is absent.
- Should `cors_origins`/OPTIONS be widened beyond `/v1/*` (finding 3), or stay a deliberate v1-only surface?
- The test keeps USING.md's route table honest in CI; it deliberately does not check the field lists (that diff
  was done by hand, request-field by request-field, against the code). A field-level test would need the server
  importable - left out to keep it a two-file regex check like test_settings_doc.py.
