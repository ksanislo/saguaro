# REVIEW-RESULT - R6 docs/USING.md API audit, second pass (diff 61c3043..HEAD, fixes 2c7a4bc..a0a74bd reviewed)

**MERGE-WITH-NITS** - all three FIX-FIRST sentences and all four nits of the previous pass are fixed exactly as
asked (each re-confirmed against the code below), the 69-route inventory holds in both directions, and the test is
green in both CI shapes; what is left is one stale column in the report and one section-heading precision gap,
neither worth blocking on.

Scope as before: `docs/USING.md` (+189), `tools/test_api_doc.py` (new), `.github/workflows/tests.yml` (+3), the
report and fix-report. Nothing under `serve/`, `engines/` or `saguaro.py` changed in any of the 14 commits, so the
OFF-behaviour paths stay byte-identical, the generated-file rule (`serve/qfn_engine.py` only via
`engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py`) is not engaged, and no lock, thread or
stdout path is touched (the test is a single-threaded two-file read). No secrets, no out-of-repo paths, no
forbidden commit trailers in any of the 14 messages.

## Findings by severity

### Minor

1. **The report's `docs/USING.md` line column is stale at HEAD.** The route table at
   REPORT-r6-api-doc-audit.md:43-113 was exact when written (`01cc2670f`: line 60 = `/v1/chat/completions`, 130 =
   `/`, 222 = `/api/last-good/start` - verified in `git show 01cc2670f:docs/USING.md`), but the fix pass added
   lines to USING.md above the tables (e.g. `27f3140c7` +4/-1, `cd0d45f62`/`83f55aebd` re-wrap) and never
   re-synced it: every one of the 69 rows is now +1 (chat table, e.g. REPORT:109 claims USING.md:60, the row is
   at 61), +2 (page/status + model API, e.g. REPORT:45 claims 168, DELETE `/api/delete` is at 170) or +6
   (dashboard + loading tables, e.g. REPORT:112 claims 223, `/api/load-again` is at 229; measured per row in
   scratch/doc_line_drift.txt). The `serve/server.py` column is still exact (server.py untouched). Fix: re-run
   `python tools/test_api_doc.py --routes` and re-point the doc column, or say the drift aloud in FIX-REPORT -
   a docs-deliverable bookkeeping miss, nothing user-facing.
2. **The dashboard section's "(**own page**)" heading overstates `POST /api/conversations/{id}/priority`.**
   docs/USING.md:181 marks the whole section own page and 183-184 promise "a foreign page gets 403 and any
   content type but JSON a 415"; the row sits at USING.md:217. Its handler (serve/server.py:9032-9048) has the
   door checks only (`_authorized` + `_foreign_page` at 8999 - so the 403 half is true, and the comment at
   9033-9036 says door-only is intentional), but no `_own_page` call, unlike every other POST of the section
   (9058, 9238, 9252, 9266, 9288, 9312, 9330, 9348, 9360): a non-JSON body there is a 400 from the parse at
   9039-9043, never the 415 of 9209-9211. Same class as last round's finding 1 but weaker (a section heading,
   no inline marker). Related precision: the intro's "answered only for Saguaro's own page" (USING.md:49-50) is
   browser semantics only - curl and SDKs send no Origin and pass both 8979-8988 and 9205-9216 with the key.
   One sentence (name the priority POST as door-gated, as the code comment already words it) or moving the row
   out of the section closes it; gating it in code is the manager's call, like the `/api/tokens` sibling.

### Notes (no action wanted)

3. The previous round's finding-8 test trade-off stands as recorded (FIX-REPORT.md:16): the indentation-based
   `do_blocks` scan silently drops routes behind a re-indented or annotated `def do_GET(self) -> None:` style,
   and the sentinel test (tools/test_api_doc.py:131-138) only guards six routes. Observed today: `do_POST`'s
   scan swallows every class method defined after it and `do_DELETE`'s swallows LoadingHandler's `do_OPTIONS`
   (serve/server.py:10227, no path literal) - both harmless, and an independent scan of every `"/..."` literal
   in the two handler scopes (scratch/scan_path_literals.txt, 112 hits) attributes no route wrongly: the
   pre-do_* helpers match only paths already matched in the do_* blocks (`_mapi_get`/`_mapi_post`
   8301-8335, `_static` 10130-10148, `_response_*` via the `/v1/responses/` prefixes).
4. For the manager (pre-existing, outside this diff): docs/SETTINGS.md:2333 (`trusted_origins`) and :2365
   (`/api-monitor` page, `/api/requests` route) name surfaces that appear nowhere in serve/ or saguaro.py -
   the new test only enforces USING.md rows, and R6's SETTINGS.md scope was request-field lists, but the next
   docs pass should reconcile them. The report's six "said, not changed" code findings still hold verbatim
   (no `/v1/messages/count_tokens` anywhere; raw substring markers `"requests=all"`/`"force=1"` at
   serve/server.py:8816/8915; CORS+OPTIONS `/v1/*`-only at 8602; background-replay 409 at 8657-8661; 202/200
   split at 9306-9307).

## What was re-verified independently

- **Fixes 1-7** (the previous review's findings): the `/api/tokens` row (USING.md:150) lost the marker and the
  code really has no `_own_page` (serve/server.py:9127-9131); the model-API header (USING.md:154) excepts
  `/api/show`, which is the *only* ungated member - `_mapi_get` gates at 8299, `_mapi_chat` at 8482, pull /
  pull-cancel / delete at 8326/8329/8332, `/models/load|unload` at 8215, `/models/sse` at 8577, and only
  `/api/show` at 8316-8324 skips the gate; the supervisor sentence (USING.md:186-189) names exactly the 13
  refusals of 9020-9023 and nothing else (thinking-budget, turbo/options, savings/reset|prices and the
  priority POST indeed keep working, all GETs read normally); the 500/GET-200 wording matches 9429 and
  8721-8722; the `include` values match serve/responses.py:134-143; `/api/port` 202 matches 9261; exactly four
  curl blocks (USING.md:90, 104, 122, 177).
- **Route inventory again from zero:** the test's extraction yields 97 match-sites / 69 unique
  `(method, path)` pairs with no unmapped prefix; docs/USING.md has exactly the 69 matching rows, both test
  directions green; the report's 69 code-line refs all hit their literal (the six pointing at the multi-line
  supervisor list at 9020 are the convention its preamble states, and equal the test's own line numbers).
- **Docs claims sampled against the code:** auth exceptions exactly `/`, `/web…`, `/fonts…`, `GET /health`
  (every other table row calls `_authorized` - do_GET 8812-8975, `_models_sse` 8581, `_response_resource`
  8691, do_POST door 8999, loading handlers 10181-10220); 401 body 8641; 413 pre-read 8094-8111; OPTIONS
  204/403 8618-8628; responses allowed-field set = USING.md:111-120 (responses.py:106-109); `input_items`
  after/limit 1-100 default 20/order desc (responses.py:76-97); thinking budget <2K/<8K tiers +
  `output_config.effort` (frontend.py:287-292, 721-734); `repeat_penalty`/`repeat_last_n` aliases 1247-1252;
  `top_logprobs` 0-20 1011-1020; `return_progress`→`prompt_progress` 7627; body-beats-header priority 9218-9225;
  metrics "last 12" 5597; port 8080 (`port = a.port or 8080`, saguaro.py:4157) vs the dev-only 8095 CLI default
  (serve/server.py:9766); loading page 503 `the model is loading` + `Retry-After: 5` (10115, 10218) and the
  switch-window `/models` + chat rows (10179, 10211).
- **CI:** the new tests.yml step sits after the venv is built and the tools `discover -p "test_*.py"` (line 78)
  picks the module up regardless.
- **Tests run here (CPU only, the plan's only named module):** `python tools/test_api_doc.py` and
  `python -m unittest discover -s tools -p "test_api_doc.py"` - 4 tests, OK, both shapes. No other suite was
  run (nothing under serve/ changed) and nothing GPU was built or run.

## GPU tests for the manager

None. The whole diff (audit + fix pass) is docs plus a CPU-only regex test; no engine, server or build file is
touched, so the card round has nothing to run for this branch.

## Verdict

MERGE-WITH-NITS: mergeable as is - nit 1 (re-point or annotate the report's doc-line column) and nit 2 (one
sentence on the priority POST's door-only gating) can ride in a docs follow-up or an amend; no code change is
required.
