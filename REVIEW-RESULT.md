# REVIEW-RESULT - W1 page-load smoke, re-review (diff f717dd2a..32278733 vs PLAN-w1-page-smoke.md / REPORT-w1-page-smoke.md / FIX-REPORT.md)

FIX-FIRST

## Findings, by severity

1. HIGH - the recorded console logs were never committed: on a fresh clone the plan's test module does not
   run. `tools/card_tests/test_page_load.py:80` (`recorded()`) reads `console.log` from every scenario
   directory, and `test_decisions` (:96-103) loops all six - but none of the six `console.log` fixtures is
   in git: `.gitignore:11` ignores `*.log`, no negation covers `tools/card_tests/testdata/`, and `git
   ls-files tools/card_tests/testdata/page_load/` lists only dom.html, expect.txt and network.json per
   scenario (commit d72ae3301 silently shipped 3 of the 4 fixture files). The house already hit and solved
   this: `.gitignore:12` carries `!serve/testdata/*.log` for its committed .log fixtures - the matching
   rule here (`!tools/card_tests/testdata/page_load/*/*.log`) is simply missing. Reproduced: this worktree
   runs the module 33 tests / OK / 1 skipped (matching FIX-REPORT), because the ignored files still sit
   untracked here; a clean `git archive HEAD` extraction (scratch/cleancheck) runs `RecordedLogs` to
   `FAILED (errors=6)` - `FileNotFoundError: .../testdata/page_load/static_404/console.log`. Every release
   machine, CI checkout and the manager's own follow-up clone get the error, not the smoke - the recorded
   logs are the plan's CPU-test centrepiece ("the PASS/FAIL decision on recorded console/network logs"),
   so this is exactly "tests that really exercise the change" failing outside the author's directory.
   Fix: add the negation (the `serve/testdata` precedent shows re-inclusion works here - only the file
   pattern is excluded, no parent dir), add the six files, and verify once from a clean clone.

2. LOW - the playwright path counts one uncaught throw as two console errors: `page_load.py:228`
   (`pageerror`) and `:231` (console `type == "error"`) both fire for every uncaught exception (playwright
   raises a pageerror AND logs the console "Uncaught ..." line), so the one line says `2 console error(s)`
   for a single throw and can name a different "first" than the same page's `[chromium]` line. The verdict
   (FAIL) is right either way; the network double-count got the dedup (`FAILED_RES` filter, :229-231) and
   the exception double-count did not. De-dup or drop one listener.

3. INFO - carried/added nits, none blocking:
   - (prior 4, unchanged deliberately) `--key-file` is never checked when no browser exists: `main()`
     SKIPs at `page_load.py:270-273`, before the key logic at :276-290 - identical to `page_check.py:168-171`,
     consistent house behavior.
   - (prior 5, unchanged) `">Models</span>"` (:74) is a loose substring; drift is pinned at the source
     level instead (`test_page_load.py:360` regexes `showView("models")` within 90 chars of
     `<span>Models</span>`; verified live at `serve/web/sidebar.js:313`).
   - REPORT-w1-page-smoke.md:26-28 states the static rule as "`, /`, `/index.html`, `/web/**`, `/fonts/**`,
     or a static extension" - `static_asset()` (page_load.py:101-104) has no `/fonts/` rule. Behaviorally
     moot (top-level fonts still match the STATIC_EXT half), but the report overstates the code.
   - `RealStaticPage`'s preflight profile dir is a fixed name, `tempfile.gettempdir()/page-load-preflight`
     (test_page_load.py:455), removed at :465 - two concurrent runs of the suite collide.
   - playwright's worst-case wall time is `goto 30 s + wait_for_selector 30 s + grace` ≈ 61 s
     (page_load.py:235-240) against the CLI's 45 s subprocess timeout (:207); fine, just not "the same
     settle" the docstring (:38-40) implies.

## Previous round's findings - verified fixed

- Finding 1 (HIGH, UnboundLocalError): `page_load.py:252` now binds `problem` from `load_playwright` on
  the success path, and the `CheckPage` class (test_page_load.py:296-344) runs the REAL `check_page` over
  stubbed loaders plus `main()` over the real `check_page` - the gap that hid the crash is closed.
- Finding 2 (LOW, browser leak): `browser = None` and `launch()` moved inside the try, finally closes only
  when non-None (page_load.py:224-244); `PlaywrightBrowserLeak` (:242-293) pins throw-after-launch closes,
  throw-at-launch closes nothing, clean load returns `(dom, [], [], "")`.
- Finding 3 (LOW, preflight hang): `subprocess.run(timeout=60)` wrapped, `TimeoutExpired` → `skipTest`,
  `rmtree` in the finally (test_page_load.py:456-465).
- Findings 4-5 (INFO) deliberately untouched, as FIX-REPORT says; unchanged and still acceptable.

## Brief checklist

- Feature OFF / byte-identical paths: PASS. Purely additive (25 new files, 0 existing changed);
  `git diff f717dd2a..HEAD -- serve/ engines/ tools/page_check.py tools/test_page_check.py` is empty, and
  nothing outside the two new files and the two doc lines imports `page_load`.
- Locks / threads / stdout interleaving: PASS. page_load.py is single-threaded, no locks anywhere; chromium
  runs via `subprocess.run(capture_output=True)` (:207), exactly one line printed per invocation (:303);
  the test's ThreadingHTTPServer (:435-443) is a silenced-log daemon thread, `shutdown()` before
  `server_close()`.
- Generated file rule: PASS. `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are untouched, so no
  `tools/saguaro/extract_qfn_engine.py` re-extraction is owed (report and fix-report agree).
- Tests really exercise the change: FAIL - see finding 1. In this worktree the 33 tests are genuinely
  load-bearing (`decide()` on six real-format scenarios, verdict line, key never printed, browser choice,
  real `check_page`, launch leak, panels pinned against live `serve/web` sources - `composer-input` +
  `model-card__name` in chat-view.js, `model-btn` in chat-view/models/monitor.js, sidebar.js:313 -, and
  the static/API split). The real playwright module path stays stubbed (no playwright on this box), as the
  report says.
- Paths / secrets: PASS. No repo-external paths in the new files (the only `/opt` mention is the Run line
  naming the approved interpreter); the planted key is asserted absent from every printed line
  (test_page_load.py:148-176); no key-like strings in the fixtures (grep clean); the key reaches the server
  only as an Authorization header (page_check.py:147).
- Tests run (CPU only, the plan's named module, one at a time, TMPDIR under scratch/):
  `tools/card_tests/test_page_load.py` - 33 tests, OK, 1 skipped (RealStaticPage's sandboxed-browser
  guard), matching FIX-REPORT; then the clean-checkout reproduction of finding 1 (scratch/cleancheck,
  RecordedLogs → 6 errors). No GPU command run, nothing built, no model loaded.
- Plan conformance: one PASS/FAIL line with errors/failed-statics/panels, `[playwright]`/`[chromium]`
  tag, SKIP exit 0 with reason, idle no-model page passes, key read from file and never printed,
  `--disable-gpu` only, tests on ephemeral 127.0.0.1:0 (never :8080); `docs/RELEASE-CHECKLIST.md` truly
  does not exist (docs/ has only RELEASE-CHECKS.md) and the deviation is recorded in the report; commit
  trailers clean (no Co-Authored-By / Claude-Session / Assisted-by).

Bottom line: one blocker - ship the six ignored console.log fixtures (ignore-rule + add + verify from a
clean clone); finding 2 is a two-line fix worth doing in the same pass. Both done, this is a MERGE.
