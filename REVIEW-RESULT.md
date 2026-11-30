# Review result - T3 (serve.test_tools ds4 JsonMode fix), diff d3b0d484e..HEAD

MERGE-WITH-NITS

Commits in scope: `ae3d682db` (serve/server.py fix), `58354d399` (report). Files: `serve/server.py`
(14+/11-), `REPORT-t3-test-tools-ds4.md` (new). No commit trailers (Co-Authored-By / Claude-Session /
Assisted-by absent); working tree clean.

## What was verified

* **The fix is correct.** `serve/server.py:6686-6700` now reads
  `((deepseek or kind in ("qfn","glm","minimax","hy4")) and self.think_end_id is not None)`. The
  broken form in `23e2e9c3f` was confirmed from `git show`: before it the guard wrapped both sides
  (`(deepseek or kind=="qfn") and think_end_id is not None`), after it Python precedence bound the
  `and` to the `in (...)` side only. The commit's own message says "think_end_id is not None
  guarding them all", and `serve/frontend.py:1330-1335` defines the flag exactly that way ("a
  vocabulary with none ... keeps the text search") - the fix restores documented intent.
* **The report's causal chain holds against the code.** `ByteTokenizer.SPECIALS` has no `</think>`
  (`serve/server.py:3264`) so `think_end_id` is None (`serve/server.py:3618-3621`);
  `tools/ds4/chat_template.jinja` contains `｜DSML｜` so `template.deepseek` is True
  (`serve/frontend.py:58`); a `token_only_end` parser ignores the text `</think>`
  (`serve/frontend.py:1603-1608`) and only the token closes (`serve/server.py:7119`), a token the
  mock engine cannot emit - so the answer fell to the think-stop-note fallback
  (`serve/server.py:7159-7184`, `THINK_STOP_NOTE` yielded at :7184) and `json.loads` errored at
  `serve/test_tools.py:285`.
* **Tests run, one at a time, from the worktree root:** `serve.test_tools` Ran 29, OK;
  `serve.test_server` Ran 213, OK - as the report claims.
* **The test really exercises the change, and the bisect claim is right.** Re-ran
  `serve.test_tools.JsonMode` against trees exported with `git archive` under `scratch/` (then
  removed): FAILED (1 error, JSONDecodeError) at `d3b0d484e`, FAILED at `23e2e9c3f`, OK at
  `23e2e9c3f^`, OK at HEAD. The breaking commit is exactly `23e2e9c3f` as reported.
* **Generated file clean.** `serve/qfn_engine.py` is untouched by the diff; the generator's only
  source is `engines/qfn/serve/server.py` (`tools/saguaro/extract_qfn_engine.py:9`), itself
  untouched and carrying no `token_only_end` site (grep over both servers), so the
  "re-derives byte-identical" claim is consistent. The generator was not re-run (it writes a repo
  file; outside this review's write scope).
* **Locks/threads/stdout:** the diff is one boolean expression plus comment text inside
  `new_parser`; no lock acquire, no thread and no print change. The other `think_end_id` consumers
  (`serve/server.py:6975`, `:6983`, `:7119`) key off `parser.token_only_end` and are unaffected.
* **No behaviour change where anything real depended on the old value.** The two forms differ only
  when (deepseek or qfn/glm/minimax/hy4) and `think_end_id is None` - a real pack's tokenizer has
  the token, and where it does not, the old True made the reasoning unclosable (the bug), so no
  previously-working path changes.
* **No paths outside the repo, no secrets** in the diff (the report cites the venv interpreter only
  as documentation, as the plan does).

## Findings

MEDIUM - none.
LOW:
1. No test pins the `token_only_end=True` side (deepseek-shaped template + a tokenizer that HAS a
   `</think>` special). The fix is pinned only in the no-token direction (`serve.test_tools`
   JsonMode ds4 subTest); `serve/test_server.py:67-68` builds such a tokenizer but pairs it with the
   non-deepseek `serve/chat_template.jinja`, so nothing asserts the flag's value when the token
   exists. The report self-declares this gap (REPORT-t3-test-tools-ds4.md:78-82) and the plan named
   no new test, so it is not blocking.
NIT:
2. REPORT-t3-test-tools-ds4.md:20 cites `server.py:7116` for the token close; at HEAD it is
   `serve/server.py:7119`. REPORT-t3-test-tools-ds4.md:16 cites 7156-7181 for the empty-answer
   fallback; at HEAD it is 7159-7184. Both cite the pre-fix positions (the fix added 3 comment
   lines); every other file:line anchor in the report (6686, 3618-3621, frontend.py:1330/:1604,
   test_tools.py:285) is exact at HEAD.
3. The report commit says REPORT-*.md was git-ignored (info/exclude) and added with `-f`; that
   cannot be confirmed from inside the worktree, and it is harmless either way (the file is tracked
   now, and `git status` is clean).

## Commands run

`/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_tools` (29 OK) and
`... -m unittest serve.test_server` (213 OK), each alone; plus the four `git archive` gate runs of
`serve.test_tools.JsonMode` above.
