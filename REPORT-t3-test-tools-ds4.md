# T3 (1.2.5) - serve.test_tools JsonMode.test_schema_reaches_the_model on tools/ds4/chat_template.jinja

## What was wrong and where it came from

`/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_tools` errored in
`JsonMode.test_schema_reaches_the_model` (subTest template='tools/ds4/chat_template.jinja'):
`prompt_for` (serve/test_tools.py:285) got a non-JSON `message.content` back and `json.loads` failed
(decoder.py raw_decode). Reproduced at HEAD (29 tests, 1 error).

Reproducing through the server directly showed the schema DOES reach the model - the ds4 prompt carries
"Return only a JSON object matching this JSON Schema ..." at the end of the `<｜System｜>` turn, ahead of
`<｜User｜>` - but the answer came back as `THINK_STOP_NOTE`
("(The answer was stopped: the model's thinking ended the turn without an answer.)"). The prompt ends
`<｜Assistant｜><think>` and the mock answers `</think>\n\n{"city": "Paris"}`; the `</think>` never closed
the reasoning, so the JSON stayed reasoning text, the turn emitted no content, and serve/server.py's
empty-answer fallback answered with the note (server.py:7156-7181).

Why nothing closed the thinking: `Service.run`'s `new_parser` (serve/server.py:6686) set
`token_only_end=True` for any DeepSeek template. A `token_only_end` parser closes its reasoning only at
the tokenizer's `</think>` *token id* (`close_reasoning()`, server.py:7116), never at the text
(`frontend.py:1604`). But the test's `ByteTokenizer` has no `</think>` special, so `think_end_id` is
None (server.py:3618-3621) and `MockEngine` can never emit the token - the reasoning can neither close
on text nor on a token that cannot exist.

The breaking commit is **`23e2e9c3f`** (P124q step 2, 2026-11-26, on dev since its merge):

    - token_only_end=(deepseek or kind == "qfn") and self.think_end_id is not None
    + token_only_end=deepseek or kind in ("qfn", "glm", "minimax", "hy4") and self.think_end_id is not None

Python's precedence makes the `and` bind to the `in (...)` test only, so the
`think_end_id is not None` guard - which the commit's own message says "guard[s] them all", and which is
what `token_only_end` means per frontend.py:1330 ("the vocabulary has the end of thinking as a
token") - no longer applies to `deepseek`.

Evidence:

* passed at `4abcc6659` (the commit that added the test, #763) and at `23e2e9c3f^`; failed at `23e2e9c3f`
  (trees exported with `git archive` under scratch/, only `serve.test_tools.JsonMode` run there);
  no bisect needed.
* 2fd6689c0 / d3b0d484e already logged the one ERROR as pre-existing on dev, reproduced from a base
  archive - consistent.

## Verdict: the CODE was wrong (not the test)

`23e2e9c3f` intended to widen the token rule to glm/minimax/hy4 while keeping it conditional on the
token existing; the rewrite's precedence dropped the `deepseek` side out of that condition. Real packs'
tokenizers DO name `</think>` (think_end_id set), so the token-only rule still holds there; only
tokenizers without the token were broken, and for them the text rule is the only possible one.

## Fix

serve/server.py `new_parser`: parenthesized the condition -

    token_only_end=((deepseek or engine_kind in ("qfn", "glm", "minimax", "hy4"))
                    and self.think_end_id is not None)

plus a comment sentence on why the whole rule needs the token to exist. No test changed;
tools/ds4/chat_template.jinja unchanged. Commit `ae3d682db`.

serve/qfn_engine.py: not touched by hand; `tools/saguaro/extract_qfn_engine.py` re-run - 153
definitions, byte-identical (the extracted closure is engines/qfn's engine driver, which this change
does not touch). engines/qfn/serve/server.py has no `token_only_end` site of its own (grep).

## Tests (each module run alone, one at a time, from the worktree root)

| module | before fix | after fix |
| --- | --- | --- |
| `serve.test_tools` | Ran 29, FAILED (errors=1: test_schema_reaches_the_model, ds4 subTest) | Ran 29, OK |
| `serve.test_server` | (213 OK per d3b0d484e/2fd6689c0) | Ran 213, OK |

## Files

* changed: serve/server.py (14 insertions, 11 deletions)
* added: REPORT-t3-test-tools-ds4.md (this file)

## Open questions / notes

* Precedence made invisible here was also why P124q step 2's own checks passed: every real engine it
  tested has the end-of-thinking token, and no module pins the no-token + deepseek-template combo except
  this test. A fake tokenizer carrying a `</think>` special (so `think_end_id` is set and the
  token-only path itself is exercised end-to-end) would be a worthwhile addition, but the plan named
  only the fix and the two modules, so nothing was added.
* The same `deepseek or` pattern appears nowhere else (grep `token_only_end`): one site in the shared
  server, none in engines/qfn's standalone server.
* Nothing else on dev depends on the broken form: with any real tokenizer
  `think_end_id is not None` and the flag is unchanged from 23e2e9c3f's behaviour.
