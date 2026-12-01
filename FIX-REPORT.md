# FIX-REPORT - the REVIEW-RESULT findings on the R6 docs audit

One commit per finding; docs and the report only, no code touched (the review asked for exactly that, and
`serve/qfn_engine.py` is untouched so nothing re-extraction-related moves). Every claim below was re-checked
against `serve/server.py` / `serve/responses.py` before the wording changed.

| Finding | What changed (or why not) |
|---|---|
| 1 (medium) - `POST /api/tokens` marked **own page** with no gate | Fixed (`a0a74bd92`). Re-confirmed serve/server.py:9127-9132: the route parses the body and answers `svc.count_tokens(req)` with no `_own_page` call, so a non-JSON body is the generic 400, never a 415. The `**own page**` marker is dropped from docs/USING.md's row, and the report's "which is own-page" sentence is corrected; both now leave the gating decision as the code-side follow-up the review and REPORT finding 1 hand to the manager. |
| 2 (medium) - model-API header "404 off" is false for `POST /api/show` | Fixed (`987a87226`). Re-confirmed serve/server.py:8314-8324: `_mapi_post` handles `/api/show` before any `_mapi_gate`, unlike its pull/cancel/delete siblings. The section header now reads "404 off, except `POST /api/show`, which answers either way". |
| 3 (medium) - "under a supervisor they answer 409" overstates the section | Fixed (`27f3140c7`). Re-confirmed the refusal set at serve/server.py:9020-9023 (do_POST only): the sentence now names the POSTs that would restart, move or rewrite (`/api/context`, `/api/port`, `/api/network`, `/api/turbo`, `/api/update`, the four `/api/models/…` ones, `/api/savings/live`, plus the model API's `/api/pull` and `/api/delete`) and says every other row answers normally - so thinking-budget, turbo/options, savings/reset|prices and the priority POST, and all GETs, are no longer claimed to 409. |
| 4 (minor) - "500 (a stored response that failed)" | Fixed (`cd0d45f62`, re-wrap `83f55aebd`). The docs now say the 500 is a non-stream response whose run failed (the `code_of` at serve/server.py:9429) and that GETting a stored failed response is a 200 of the stored body (serve/server.py:8721-8722). |
| 5 (minor) - `include` omission in the `/v1/responses` field list | Fixed (`522a250e9`). The list now names both accepted `include` values: `["message.output_text.logprobs"]`, and `["reasoning.encrypted_content"]` only with `reasoning.effort` `"none"` (serve/responses.py:140-143). |
| 6 (minor) - the settings-202 sentence misses `/api/port` | Fixed (`256eba44c`). serve/server.py:9255-9261 answers 202 whenever `set_port` takes a valid port; the sentence says so explicitly. |
| 7 (minor) - report said "five short curl examples", has four | Fixed (`ee2313617`). Recounted: exactly four `curl` blocks remain in docs/USING.md; the report now says four. |
| 8 (minor) - `tools/test_api_doc.py` future-proofing | Not changed, deliberately. The review itself records it as a noted trade-off "like the same trade-off already made in `test_settings_doc.py`": there is no column-0 triple-quoted string in any `do_*` body today, and a real fix means replacing the indentation-based `do_blocks` scan with a full AST walk of the handler bodies - a test rewrite beyond "docs + that test", touching the shape CI runs, while the sentinel test already guards the current extraction. Left as documented debt; if the manager wants it, the fix is to drive the route extraction off `ast.walk` of the `do_GET`/`do_POST`/`do_DELETE` subtrees (scratch/check_ast.py, used in the review, shows the way). |

## Tests run (CPU-only, the plan's named modules, one at a time)

- `/opt/llm/saguaro/.venv/bin/python tools/test_api_doc.py` - 4 tests, OK (rerun after the re-wrap too).
- `/opt/llm/saguaro/.venv/bin/python -m unittest discover -s tools -p "test_api_doc.py"` - the CI shape, 4 tests, OK.

No serve/ or tools-module code changed, so the rest of the suite was not re-run (the tests.yml steps cover it);
this branch touched no engine, CMake, or server code.

## GPU tests for the manager

None. The diff (this fix pass and the audited change beneath it) is docs plus a two-file CPU test; nothing
engine-side or server-side was built or is affected, so the card round has nothing to run for this branch.
