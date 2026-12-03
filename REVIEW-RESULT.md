# REVIEW-RESULT - W1 page-load smoke (diff f717dd2a..b07ca3e4 vs PLAN-w1-page-smoke.md / REPORT-w1-page-smoke.md)

FIX-FIRST

## Findings, by severity

1. HIGH - the playwright success path crashes: `UnboundLocalError: local variable 'problem'`.
   `tools/card_tests/page_load.py:246-256`: `problem` is bound only on the CLI branch (line 254); the
   playwright branch throws the load's problem-string away into `_` (line 250), but line 256
   `return ok, reason, problem` reads it. On any machine where `import playwright.sync_api` works and the
   page loads, `check_page` raises before returning, `main()` (line 290) has no guard, and the tool dies
   with a traceback and exit 1 without ever printing its ONE line - the plan's primary browser path
   ("Playwright if importable") is broken on every playwright-equipped box. Reproduced here by calling
   `check_page("http://h:1", "playwright", None)` with `load_playwright` stubbed to the success tuple: it
   raises `UnboundLocalError`. No test catches it because every suite mocks `PL.check_page` wholesale
   (`tools/card_tests/test_page_load.py:108,145,206,216`) and this box has no playwright, so the branch is
   never entered (report open question 4's stub gap is exactly what hid it). Fix: capture the fourth value
   at page_load.py:250 (`load_playwright` already returns `""` there, line 243) and add one test that runs
   the real `check_page` over a stubbed `load_playwright` (and a stubbed `load_chromium`, to pin both
   branches of this function).

2. LOW - playwright browser leaked on a rare failure path. `tools/card_tests/page_load.py:224-231`: the
   `try/finally` that closes the browser starts at line 232, but `launch()`/`new_page()`/listener wiring
   run at lines 224-231; an exception there (e.g. in `new_page`) propagates to `check_page`'s catch
   (line 251), the CLI fallback proceeds, and the launched browser process is never closed. Move
   `launch()` inside the `try` or wrap 224-231.

3. LOW - the real-browser test's preflight turns a hung chromium into a test error instead of a skip.
   `tools/card_tests/test_page_load.py:335-338`: `subprocess.run(..., timeout=60)` with no `try/except`,
   so `TimeoutExpired` - precisely the pathological browser behavior the probe exists to tolerate
   (report's "hang-then-FAIL" finding) - escapes as an ERROR. Catch it and `skipTest`, as the
   empty-DOM case does at line 340-342.

4. INFO - `--key-file` is silently not checked when no browser exists: `main()` SKIPs at
   `tools/card_tests/page_load.py:268-271`, before the key logic at 274-288. Identical ordering in
   `tools/page_check.py:168-171`, so consistent house behavior; noted only because the key line then never
   appears even though the flag was given.

5. INFO - the Models-link marker is a loose substring: `">Models</span>"` (page_load.py:74) also matches
   e.g. `<span>All Models</span>`. Drift is pinned at the source level instead
   (`test_page_load.py:242`, and verified live: `serve/web/sidebar.js:313` writes
   `showView("models")...<span>Models</span>` within 90 chars). Acceptable as written.

## Brief checklist

- Feature OFF / byte-identical paths: PASS. The diff is purely additive - 2 new tool files + 18 testdata
  fixtures + CHANGELOG.md and docs/RELEASE-CHECKS.md lines. `git diff --name-only f717dd2a..HEAD` shows no
  existing code file touched: `tools/page_check.py`, `serve/`, `engines/` are unchanged, so every existing
  runtime path is byte-identical.
- Locks / threads / stdout interleaving: PASS. page_load.py is single-threaded, no locks at all (no nested
  acquire anywhere); chromium runs via `subprocess.run(capture_output=True)` so nothing interleaves stdout;
  one line printed per run. The test's `ThreadingHTTPServer` (test_page_load.py:317-325) is a daemon
  thread with correct `shutdown()`-then-`server_close()` ordering and a silenced `log_message`.
- Generated file rule: PASS. `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are not in the diff -
  untouched, so no `tools/saguaro/extract_qfn_engine.py` re-extraction is owed (matches REPORT line 97).
- Tests really exercise the change: MOSTLY. `decide()`, `static_asset()`, `describe_failure()`,
  `missing_panels()`, `referenced_assets()`, `main()`'s line/key/browser-choice logic all run against
  real-format chromium fixtures, and the panel markers pass live against `serve/web` sources
  (`composer-input` x1 and `model-card__name` x2 in chat-view.js; sidebar.js:313). The exception is
  `check_page`/`load_playwright` themselves - stubbed everywhere - which is how finding 1 survived. The
  real end-to-end browser test exists and is correct in shape; it skips only on this sandbox's loopback
  isolation (40-byte DOM probe), as documented.
- Paths / secrets: PASS. No repo-external paths in the new files (the only `/opt/...` mention is the
  Run-line in the test docstring, the approved interpreter); tempfile use follows `page_check.py`'s
  precedent. No secrets anywhere in the fixtures; the planted test secret is asserted absent from every
  line (test_page_load.py:152-163), and the key reaches `key_check` only as an Authorization header.
- Tests run (CPU only, the plan's only named module, TMPDIR under scratch/):
  `tools/card_tests/test_page_load.py` - 25 tests, OK, 1 skipped (RealStaticPage's sandbox guard),
  matching the report. No GPU is anywhere near this change; nothing named by the plan is left to the
  manager GPU-wise. The manager's CPU follow-ups are the report's own list (lines 85-96): the suite on a
  normal box where RealStaticPage can run, `tools/test_page_check.py` to confirm the loopback isolation is
  environmental, and one live `[playwright]` run - which finding 1 must be fixed before first.
- Plan conformance: the plan's `docs/RELEASE-CHECKLIST.md` genuinely does not exist in this tree
  (`docs/` has only `RELEASE-CHECKS.md`); the command landed in its per-machine bullet list with the
  deviation recorded in the report - reasonable. SKIP exits 0, idle no-model page passes, `[playwright]`/
  `[chromium]` tag, key never printed, `--disable-gpu` only, never :8080 - all as specified. Commit
  trailers clean (no Co-Authored-By / Claude-Session / Assisted-by).

Bottom line: one-line fix for finding 1 (plus a `check_page` test that does not mock `check_page`),
findings 2-3 cheap while in there; then this is a clean MERGE.
