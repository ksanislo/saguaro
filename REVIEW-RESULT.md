# REVIEW-RESULT - R6 docs/USING.md API audit (diff 61c3043..HEAD)

**FIX-FIRST** - the diff's scope, the test and 65 of the 69 doc rows are right, but three sentences in the
new docs section state things the code does not do (one of them an access-control claim), and this change
exists precisely to make the docs say what the code does. All three are one-line fixes; nothing in code
needs to change.

Files reviewed: `docs/USING.md` (+183), `tools/test_api_doc.py` (new, 166), `.github/workflows/tests.yml`
(+3), `REPORT-r6-api-doc-audit.md` (new). Nothing under `serve/`, `engines/` or `saguaro.py` is touched, so
every OFF-behaviour path is byte-identical and the generated `serve/qfn_engine.py` rule is not engaged; no
locks, threads or stdout are touched either (the test is a single-threaded two-file read).

## Findings

### Medium - docs text that the code contradicts (fix before merge)

1. **`POST /api/tokens` is marked *own page* but has no own-page gate.** docs/USING.md:148 carries the
   `**own page**` marker, whose meaning the same section defines at docs/USING.md:27-29 ("answered only for
   Saguaro's own page and only with an `application/json` body (else 415)"). The handler -
   serve/server.py:9130-9131 - has no `_own_page` call (compare `/api/thinking-budget` at 9058,
   `/api/savings/reset` at 9083): any client holding the API key gets 200 from any Origin with any content
   type, and a non-JSON body is the generic 400 from the parse at 9127, not a 415. The doc asserts a
   protection that does not exist - drop the marker (or note the plan's answer: the code is the truth;
   gating it is a code-side follow-up for the manager, together with REPORT finding 1). REPORT-r6-api-doc-audit.md:152 repeats the same wrong claim.
2. **"Ollama-shaped model API (on while `model_management` is on; 404 off)" is false for `POST /api/show`.**
   The header at docs/USING.md:130 covers the row at docs/USING.md:166, but `_mapi_post` answers `/api/show`
   with no `_mapi_gate` call at all - serve/server.py:8316-8324 - while every sibling row is gated:
   pull/pull-cancel/delete at 8326/8329/8332, the GET family in `_mapi_get` at 8299, chat/generate at 8482,
   `/models/load|unload` at 8215, `/models/sse` at 8577. With `model_management` off, `/api/show` still
   answers 200 for an installed name.
3. **"Under a supervisor (llama-swap) they answer 409" overstates the dashboard section.** docs/USING.md:161
   says *these* (the section's rows) answer 409 under a supervisor. The refusal list is only
   serve/server.py:9020-9023 (`port`, `network`, `update`, `models/settings|switch|delete|leftovers`,
   `context`, `turbo`, `pull`, `delete`, `savings/live`) and it lives in `do_POST` only, so every GET row of
   the section reads normally, and these POST rows in the same section are **not** refused:
   `/api/thinking-budget` (9056), `/api/turbo/options` (9074 - whose own comment at 9327-9328 says "it works
   under llama-swap"), `/api/savings/reset` (9080), `/api/savings/prices` (9091),
   `/api/conversations/{id}/priority` (9032). Say "the POSTs that would restart, move or rewrite" 409.

### Minor - wording and report accuracy

4. docs/USING.md:30 lists "500 (a stored response that failed)" among the answer codes. The 500 is the
   non-stream `POST /v1/responses` whose run failed (serve/server.py:9429); GET of a stored response with
   `status: "failed"` is a 200 of the stored body (serve/server.py:8721-8722). "a response that failed" is
   the truth; "a stored" misleads.
5. The `/v1/responses` field list (docs/USING.md:88-96) ends "Any other field is a 400" but omits
   `include: ["reasoning.encrypted_content"]`, which is accepted with `reasoning.effort=none`
   (serve/responses.py:140-143); `include` itself only appears parenthetically for logprobs.
6. docs/USING.md:160 ("the settings ones answer 202 when a reload or restart starts"): `POST /api/port`
   answers 202 unconditionally (serve/server.py:9261), not only when the move restarts anything. The report
   disclosed the sibling nuance at 9306 (REPORT finding 5) but not this one.
7. REPORT-r6-api-doc-audit.md:25 says "five short curl examples" and then names four; `docs/USING.md` has
   exactly four `curl` blocks (lines 90, 104, 121, 176). Miscount in the report only.
8. Future-proofing of `tools/test_api_doc.py`: `do_blocks` ends a block at the first non-blank line indented
   under 8 columns (tools/test_api_doc.py:62), so a triple-quoted string starting at column 0 inside a
   `do_*` body would silently truncate the scan - and `test_the_extraction_saw_the_api` (131-138) only
   guards six sentinel routes, so a *new* route behind such a cut would pass undocumented. Today there is
   no such string (verified below); noted like the same trade-off already made in `test_settings_doc.py`.

## What was verified independently (not taken from the report)

- **Route inventory.** An AST walk of both handlers' `do_GET`/`do_POST`/`do_DELETE`
  (`ast`, nested defs excluded; scratch/check_ast.py) collects exactly the test's 69
  `(method, path)` pairs == the 69 `| METHOD | /path |` rows of docs/USING.md. The only surface
  differences are benign and intentional: `path == ""` after `rstrip("/")` (serve/server.py:8840, 10128) is
  root `/`, which the test's `or "/"` maps correctly (tools/test_api_doc.py:96); the two `endswith` calls
  not parsed by the test (`/cancel` 9006, `/priority` 9032) are companions of `startswith` checks already
  mapped through `PREFIX_ROUTES` to the documented rows. No regex-based or variable-container path matching
  exists in the handler bodies. `OPTIONS` answers no path literal - correctly prose, not a table row.
- **Field lists.** Spot-checked against the code, all correct: roles incl. `developer`→system and
  `reasoning_content`/`tool_calls` (serve/frontend.py:619-643), `image_url`/`input_image`/`video_url`
  (211-212), `response_format` json_object/json_schema (529-536), `stop` vs `stop_sequences`
  (serve/server.py:1217-1219), `repeat_penalty`/`repeat_last_n` aliases (1247-1252), `logit_bias` (1291),
  `top_logprobs` 0-20 (1002), `ignore_eos` needing max_tokens (3725-3736), `loop_guard`/top-level `turbo`
  (1276-1288), `return_progress`→`prompt_progress` with `stream` (7627), body-beats-header priority
  (9218-9222), `max_completion_tokens`/`max_tokens` (9488), `chat_template_kwargs` (frontend.py:654-658),
  thinking budget <2K/<8K→Low/High/Max (frontend.py:287), `output_config.effort` (724), Anthropic
  `tool_choice` none/any/tool (718, 731-734), `?beta=true` ignored (9001), Responses allowed set with the
  naming 400 (serve/responses.py:106-112), `background` needs `store` (127), metadata 16 pairs (152),
  `truncation`/`service_tier` only (129, 144), `include` logprobs (131-139), stored only when `store: true`
  (serve/server.py:9467), `input_items` page after/limit 1-100 default 20 order asc/desc (responses.py:76-96),
  delete shape (8711), cancel-400-not-background (8742-8743), Ollama options/num_predict/think/format map
  (serve/model_api.py:127-158), generate prompt/system/images (196-208), keep_alive 0 unloads (8572),
  pull detach-202 / stream-false-waits / NDJSON default (8362-8375), delete 409 (8349), show verbose plan
  (8323), load/unload 409/400 and mgmt gate (8215, 8237-8240).
- **Auth, gates, codes.** 401 `authentication_error` (8641); CORS/OPTIONS `/v1/*` only (8599-8628);
  foreign-page 403 (8979-8988); own-page 415/403 (9209-9214); 413 over `SAGUARO_MAX_BODY_MIB` before the
  read (7952-7959, 8096); supervisor 409 (9025); 503+`Retry-After` while reloading/updating (9139-9146);
  loading-handler behaviour incl. `/health` 503 with progress (10169), switch-window listing (10179) and
  chat 503 `Retry-After: 5` (10211-10218); space padding (8140-8149); `[DONE]` (9537). Open routes are
  exactly the page, `/web…`, `/fonts…` and `GET /health` (8784-8847). Port: `saguaro.py` defaults to 8080
  (saguaro.py:4157), `serve()`'s own CLI default 8095 (serve/server.py:9766) - the report's note is right.
- **REPORT line refs.** ~40 spot-checked across both columns (e.g. 8751/8749/8840/8762/8916/8925/8939/
  9009/9020/9032/9056/9080/9091/9130-9139/9006/9015/10189/10198 and doc lines 60-65, 130-148, 159-173,
  187-211, 222-223); all hit the claimed lines. The six code-side "said not changed" findings check out
  (no `/v1/messages/count_tokens` anywhere; raw `requests=all`/`force=1` substring checks at 8816/8915;
  `/settings` returns only `{shared, defaults}` at 8833; 9306 status split; 8657-8661 background 409).
- **Tests.** `python tools/test_api_doc.py` and `python -m unittest discover -s tools -p "test_api_doc.py"`
  (the CI shapes, plan-named, CPU-only, touches no engine/GPU) - 4 tests, OK, both. Both check directions
  are real (the AST set and the doc set must match exactly; the fault-injection story in the report is
  consistent with the code). `.github/workflows/tests.yml:42-44` adds the own step and the tools discover
  (line 78) picks the module up.
- **Housekeeping.** No `Co-Authored-By`/`Claude-Session`/`Assisted-by` in the three commits; no secrets
  (`$KEY` placeholders only); the test reads two repo-relative files and writes nothing; no out-of-repo
  paths anywhere in the diff.

## GPU tests

None to hand to the manager: the diff touches no engine or server code, and the plan's named modules
(`tools/test_api_doc.py`, in both invocation shapes) ran green on CPU here.

## Verdict

FIX-FIRST: fix docs/USING.md findings 1-3 (and the report's two misstatements, 1 and 7), then merge;
findings 4-6 are wording the manager may fold into the same pass. No code change is required or wanted.
