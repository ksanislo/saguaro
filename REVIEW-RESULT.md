# REVIEW-RESULT - W1 page-load smoke, third review (diff f717dd2a..d7b1d378 vs PLAN-w1-page-smoke.md / REPORT-w1-page-smoke.md / FIX-REPORT.md)

MERGE

## Previous rounds' findings - all verified fixed

1. HIGH (fixtures not in git) - FIXED and independently re-verified. `.gitignore:13` now carries
   `!tools/card_tests/testdata/page_load/*/*.log` (the `serve/testdata` precedent one line up), and `git
   ls-files tools/card_tests/testdata/page_load/` lists all 24 files - the six `console.log` recordings
   included. Re-checked the way the finding was made: a clean `git archive HEAD` extraction
   (scratch/cleancheck) runs `tools/card_tests/test_page_load.py` to **35 tests, OK, 1 skipped** - the
   round-2 `FAILED (errors=6)` FileNotFoundError reproduction is gone.
2. LOW (playwright counted one uncaught throw twice) - FIXED. `UNCAUGHT` (page_load.py:69) drops the
   console "Uncaught ..." copy of a throw the `pageerror` listener already records, symmetric to
   `FAILED_RES` for the network copy (:235-236). `PlaywrightErrorDedup` (test_page_load.py:302-345) fires
   the captured handlers over the module-level stub and pins both sides: one throw is one error, a real
   `console.error()` still counts and keeps its place. Safe as written: serve/web spawns no Web Worker
   (grep clean), and every main-frame uncaught exception fires a playwright pageerror - so a dropped
   console copy is never the only signal of a break.
3. The carried nits are all addressed in the round-2 commits: REPORT-w1-page-smoke.md:27-28 now states
   `static_asset()` as it is written (page_load.py:107 - `/`, `/index.html`, `/web/` or a static
   extension, no `/fonts/` rule); `RealStaticPage`'s preflight profile dir is a unique
   `tempfile.mkdtemp(prefix="page-load-preflight-")` with `rmtree` still in the finally
   (test_page_load.py:507-517); the settle docstring states the two real budgets instead of claiming they
   are the same (page_load.py:38-42: playwright ≈ 2x WAIT_S + grace, CLI capped at WAIT_S inside a
   WAIT_S+15 timeout).

## Remaining nits - none blocking

1. INFO - `check_page` is annotated `-> tuple[bool, str, str]` (page_load.py:253) while the
   playwright-fell-over branch returns `(None, ...)` at :259 - the annotation should allow `None` (that
   very `None` is main()'s documented fallback cue at :298). Cosmetic; `CheckPage.
   test_playwright_that_raises_is_the_fallback_signal` pins the behavior.
2. INFO - round-1 priors 4-5 stay deliberately untouched, as agreed: `--key-file` goes unchecked when no
   browser exists (SKIP returns at page_load.py:276-278 before the key logic - identical to
   page_check.py:168-171), and `">Models</span>"` (:77) is a loose substring pinned at the source level
   instead (test_page_load.py:412 regexes `showView("models")` within 90 chars of it; live at
   serve/web/sidebar.js:313).

## Brief checklist

- Feature OFF / byte-identical paths: PASS. Purely additive (32 files, every existing-file hunk is an
  insertion: 1 .gitignore line, 13 CHANGELOG lines, 12 doc lines); `git diff f717dd2a..HEAD -- serve/
  engines/ src/ tools/page_check.py tools/test_page_check.py` is empty, and nothing outside
  page_load.py/test_page_load.py imports the new tool (the `page_load` grep hits elsewhere are unrelated
  test-method names: serve/test_dashboard.py:1432, tools/test_page_check.py:212).
- Locks / threads / stdout: PASS. page_load.py has no locks and no threads; chromium runs through
  `subprocess.run(capture_output=True)` (:210); exactly one line is printed per invocation (:277, :286,
  :293, :304, :308). The test suite's only thread is the silenced-log ThreadingHTTPServer daemon
  (test_page_load.py:487-490), `shutdown()` before `server_close()`.
- Generated file rule: PASS. `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are untouched across
  the whole diff - no `tools/saguaro/extract_qfn_engine.py` re-extraction owed.
- Tests really exercise the change: PASS. decide() over six recorded scenarios in real chromium-156
  format (console.log lines match PC.CONSOLE_LINE; the console_error fixture is the 1.2.2
  `startingView` throw); the REAL `check_page` over stubbed loaders and `main()` end to end; the
  dedup test drives the real `load_playwright` through the captured event handlers; the three panel
  markers are pinned against the live serve/web sources; and this round re-ran the whole module from a
  clean archive, so the suite now provably survives a clone.
- Paths / secrets: PASS. No repo-external paths in the new files (the only absolute path is the approved
  venv interpreter on the Run line, test_page_load.py:54); never :8080 (the browser test binds
  127.0.0.1:0); the planted key is asserted absent from every printed line (:169-188) and reaches the
  server only as an Authorization header (page_check.py:147); the fixture grep for key-like strings hits
  only `web/tokens.css`.
- Tests run (CPU only, the plan's named module, one at a time, TMPDIR under scratch/):
  `tools/card_tests/test_page_load.py` - in-tree: **35 tests, OK, 1 skipped** (RealStaticPage's
  sandboxed-browser guard, as the report describes); clean-archive: **35, OK, 1 skipped**.
  `py_compile` of page_load.py clean. No GPU command run, nothing built, no model loaded, no engine.
- Plan conformance: one PASS/FAIL line naming console errors, failed requests for the page's own files
  and the three panels (:9-13, :121-141); [playwright]/[chromium] tag; no-model idle state passes
  (:139-140 + the idle_no_model recording); SKIP with reason, exit 0, no browser (:276-278, :304-305);
  key read from file and never printed (:282-295); `--disable-gpu` only; the plan's throwaway-localhost
  browser test with a skip guard (:465-527); the doc line in docs/RELEASE-CHECKS.md's per-machine list
  (the plan's RELEASE-CHECKLIST.md demonstrably does not exist - docs/ checked); CHANGELOG 1.2.9 bullet.
  Commits are per step, single author, and trailer-clean (no Co-Authored-By / Claude-Session /
  Assisted-by anywhere in f717dd2a..HEAD).

## Left to the manager (per the report - CPU runs this sandbox cannot make)

- `tools/card_tests/test_page_load.py` on a normal box (RealStaticPage should RUN, not skip) and
  `tools.test_page_check` (W2's suite, confirms the loopback isolation is this sandbox, not the tree).
- One live `[playwright]` run on a box whose venv has playwright - the only path stubbed here.
- The per-machine release line against the live install once the model is up.

Bottom line: both round-2 findings verified fixed from a clean extraction, the carried nits landed, and
the brief passes on every axis - MERGE.
