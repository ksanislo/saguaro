# Review result — R7 server security review (`61c30431..HEAD`)

VERDICT: MERGE-WITH-NITS

Reviewed as the read-only reviewer: the 4 fix commits + report commit against
`PLAN-r7-server-security-review.md` and `REPORT-r7-server-security-review.md`. No code was edited.
All commands stayed in this worktree; temp output under `scratch/`. No GPU was used.

## 1. What was verified

- **Diff scope matches the report.** `git diff --name-only 61c30431..HEAD` = `serve/server.py`,
  `serve/test_security.py` (new), the REPORT — exactly REPORT §4. `serve/qfn_engine.py` is
  byte-unchanged and correct to be so: no `engines/qfn` source changed (the shared server's new
  `network_path`, `serve/server.py:2793-2801`, is identical to the generated engine's helper,
  `serve/qfn_engine.py:2950-2955`, whose source `engines/qfn/serve/server.py:3398` is present), so
  nothing needed re-extraction via `tools/saguaro/extract_qfn_engine.py`.
- **F1 (conversation-priority ceiling)** — `serve/server.py:9076-9091`. Correct: `max_priority` in a
  key entry is a queue LEVEL int (`key_entries`, `serve/server.py:8021-8028`), so
  `min(priority_level(want), cap)` (9082) is an int-vs-int cap and can only lower, mirroring
  `check_request` (`serve/server.py:3740-3743`). The cap comes from `self._auth_key` — the entry the
  server matched at `_authorized` (`serve/server.py:8666,8674`) — so body-injected `_key_*` fields
  (which only ride the separate stamping path, `serve/server.py:9266-9281`) cannot touch it.
  Bad level → `priority_level` raises the same message `set_conv_priority` would
  (`serve/server.py:381-387,5454`), and it raises before the row lookup just as before, so the
  400-before-404 order and wording are unchanged. `cap is None` (plain keys, keyless) falls to the
  old call exactly.
- **F2 (deep JSON → 400)** — `serve/server.py:9209-9213` (do_POST) and `8367-8370` (`_mapi_post`).
  Placement is right: `do_DELETE` runs `/api/delete` through `_mapi_post` outside do_POST's try
  (`serve/server.py:8786-8788`), and the frontend's DeepSeek arguments re-parse
  (`serve/frontend.py:581-588`) catches only `ValueError`, so its `RecursionError` reaches the new
  do_POST handler. `_fail` (9025-9031) guards a started answer; `_mapi_post`'s handler copies its
  existing ValueError pattern (`answer_started` re-raise). The loading handler
  (`serve/server.py:10128-10278`) parses no bodies, so it has no exposure.
- **F3 (download cap)** — `serve/server.py:2919-2930`. Capped at `body_limit()` (7983-7990); a
  successful download returns the identical bytes the old `r.read()` did, capped only past the
  limit, with the same 60 s per-read timeout as before. `ValueError` is the established 400 type
  for `Vision.load` (2944, and the loader call sites at `serve/server.py:11186-11205`).
- **F4 (network paths refused)** — `serve/server.py:2931-2943`. Matches the QFN loader
  (`serve/qfn_engine.py:3242-3254`) guard-for-guard, checked before `os.path.isfile`/`read_bytes`
  so nothing "looks at" a UNC path first; `file://` host extraction and the drive/`localhost`
  exception are the same regex; local paths (incl. `file:///abs`) still read. On Linux the refusal
  of `//host/...` changes what was a doomed local-path miss into a stated 400 — the intended fix,
  uniform as in QFN, and the OSError wrap makes a vanished file a 400 like QFN's.
- **Feature OFF / unchanged behavior.** F1 no-ops with `cap is None`; F2 adds only new except
  branches on an exception previously unhandled; F3 success path byte-identical; F4's intended
  refusal is asserted together with local paths still reading (`serve/test_security.py:241-252`).
  No existing check is weakened.
- **Locks / threads / stdout.** No new locks and no nested acquire: the F1 handler holds nothing
  while `set_conv_priority` takes `status_lock` once (`serve/server.py:5455`). No new threads; the
  fixes print nothing (the cap-log printer at 3788 is untouched). Tests acquire `status_lock` only
  from the test process, never holding it across a request.
- **Tests really exercise the fixes** (`serve/test_security.py`): F1 asserts high→low / normal→low
  clamps, at-ceiling passthrough, uncapped/plain-key/no-key unchanged paths and the 401 (83-125 —
  fails on base, which answered `200 high`); F2 sends 200k-deep bodies to `/v1/chat/completions`,
  `/settings` and `DELETE /api/delete` expecting 400 (159-172 — base dropped those connections);
  F3 runs a local endless-stream server and asserts the cap trips at `SAGUARO_MAX_BODY_MIB=1` plus
  a small file still downloading (218-232); F4 asserts refusal messages per path shape and local
  reads (241-252). One class per finding, six tests, no GPU, 127.0.0.1 only, env restored in
  `finally`.
- **Tests re-run by this review** (CPU only, one module at a time, `python -m unittest`):
  `serve.test_security` 6/6 OK; `serve.test_priority` 95/95 OK; `serve.test_server` 214/214 OK.
  Matches REPORT §5. GPU items left to the manager exactly as the report lists them.
- **Clean-list spot checks.** `hmac.compare_digest` in both handlers (`serve/server.py:8673`,
  `10156`); `verify_request` closes outside the allow list before any read
  (`serve/server.py:9707-9718`); `client_allowed` maps `::ffff:` to IPv4, strips scope ids, matches
  version-consistently, loopback always (`8066-8078`); zero `X-Forwarded` in `serve/server.py` —
  the only consumer is the `trusted_proxies`-gated logging helper (`serve/logctx.py:184`), not
  wired into access control. No `shell=True`/`os.system`/`os.popen` anywhere in `serve/*.py`.
  Report line references spot-checked (2793, 3720, 5445, 8066, 8367, 8673, 9067-9090, 9209, 9266,
  9707, 10156, logctx 184) — all match the code.
- **Hygiene.** Five commits, one per fix (each touching only `serve/server.py` + its test) plus the
  report; no `Co-Authored-By`/`Claude-Session`/`Assisted-by` trailers; no secrets (test keys are
  fake); no paths outside the repo in the changes; working tree clean apart from `scratch/`.

## 2. Findings (none blocking)

1. **LOW (pre-existing, same block as F3)** — the shared server's URL download still does not wrap
   fetch failures: an unreachable/failed `http(s)` image URL raises `URLError`/`OSError` from
   `urlopen`/`read` (`serve/server.py:2918-2923`), which no `do_POST` handler catches, so it still
   ends in a traceback and a dropped connection — the very thing QFN's loader wraps into a clean
   400 (`serve/qfn_engine.py:3267-3268`). The unbounded-read version had the same hole, so the diff
   neither introduces nor worsens it, but since F3 rewrote exactly this block, a follow-up should
   add the same `(OSError, HTTPException)` wrap for consistency.
2. **INFO** — F1's clamp is silent: `check_request` logs a capped key once per run
   (`serve/server.py:3741-3742,3788-3795`) while the conversation-control clamp
   (`serve/server.py:9081-9082`) prints nothing; the operator only sees the lowered level in the
   response. Consider reusing `_note_priority_cap`.
3. **INFO** — the new `do_POST` `RecursionError` handler (`serve/server.py:9209-9213`) prints no
   traceback and blames the body, unlike the shape-error handler beside it that
   `traceback.print_exc()`s (`9223-9226`); a genuine server-side runaway recursion would read as
   "body nested too deeply" with no log. Low likelihood (RecursionError here is nearly always
   `json.loads`), so acceptable as is.

## 3. Bottom line

All four fixes are correct, minimal, individually committed with tests that fail on the base, and
the three named modules pass (6/95/214). Nothing found that the release must wait on; nit 1 is a
worthwhile follow-up. The report's clean-list, scope claims and the GPU/test hand-off list are all
accurate. Design questions Q1-Q5 remain for the manager as stated in the report.
