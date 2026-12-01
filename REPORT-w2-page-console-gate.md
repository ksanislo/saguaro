# W2 - page-load gate: every web page loads in headless Chromium with no console errors

Plan: `PLAN-w2-page-console-gate.md` (work-queue 11-26: "add a headless-chromium page load (console errors = FAIL)
to every machine's smoke"). All three steps done, one commit each; no GPU touched.

## What changed

**Step 1 - the check, widened from one page to every page** (`tools/page_check.py`, commit 9f47c0666).
The plan asked for `tools/card_tests/page_check.py` "or extend the existing page check if one exists (grep
page_check, p124d-page-check)": the grep found P124d's `tools/page_check.py` - already wired into the release
checks - so this extends it rather than forking the console parser a second time under `tools/card_tests/`.
It used to open the base URL only; now it loads every page the server serves - `serve/web/app.js` is one app that
routes its views by the address hash, so the pages are the base URL plus `#models`, `#monitor` and `#settings` -
one headless chromium run each. Per page it collects the CONSOLE lines chromium writes with
`--enable-logging=stderr` (console errors, uncaught exceptions and failed requests all land there - a failed
subresource is logged as a console error), and waits for the app's own ready state: the shell with **that page's
own view** drawn (the view's root class as a whole class token - `chat` / `mdl` / `mon` / `settings`; the token
match keeps `chat-head` from passing for the chat view and `mon__scroll` for the Monitor) or the loading screen
while the model is still loading. A shell that drew without its view - the break the one-page check could miss, a
view whose component throws during render - is a FAIL. Output: one PASS/FAIL line per page plus a summary line;
exit 0/1 as before; the no-chromium SKIP line and the `--key-file` proof against `/v1/models` are unchanged.
Playwright was not picked: the venv does not ship it (checked - `ModuleNotFoundError`), and the check must run on
every machine's own box, where the person's installed chromium is the one dependency to rely on (and a PC without
one prints SKIP instead of failing the release over a missing browser).

**Step 2 - the release smoke** (`docs/RELEASE-CHECKS.md`, commit eee45a1b2). The per-machine page line stays one
line and now says the tool loads every page (chat, Models, Monitor, Settings) and fails a shell without its view;
it also names the automated half: `tools/test_page_check.py` runs inside the always-run tools suite and drives the
same check against the mock engine, skipping cleanly where there is no chromium. (No smoke *script* runs the
browser: `maya_nightly.py` benches the engine only, and CI installs no chromium - the doc bullet under "What still
needs a person" is where the per-machine run lives, and the tools suite is the automation every push gets.)

**Step 3 - the test** (`tools/test_page_check.py`, commit 08e56ad5d). New `ViewMarker` class: the whole-token rule
on fixed DOMs (chat-head / mon__scroll / mdl__page / dialog-scrim / settings-btn must not pass as the views), the
shell-without-its-view FAIL and the right-view passes, and a tripwire pinning `PAGES` (addresses + markers) to the
root classes `serve/web/chat-view.js`, `models.js`, `monitor.js`, `settings.js` really write, so a renamed class or
route trips the test instead of turning the check green over a page it no longer reads. The real run against
`serve.server --engine mock` (skipped without chromium, the tool's own SKIP case) now asserts all four page lines
plus the summary line instead of one page. The P124d parser/decision tests are kept unchanged.

## Files

- `tools/page_check.py` - widened to the four pages (PAGES table, `view_drawn()`, `decide(..., view, name)`, per-page loop)
- `docs/RELEASE-CHECKS.md` - the per-machine page bullet, + the automated-half sentence
- `tools/test_page_check.py` - ViewMarker class, four-page real run, app-marker tripwire
- `REPORT-w2-page-console-gate.md` - this report (force-added past the shared REPORT-*.md exclude, the house way)

## Tests run (all CPU-only: no engine, no GPU binaries; chromium runs `--headless --disable-gpu`)

- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_page_check -v`, stdin /dev/null:
  after step 1 (old test file against the new tool): **9 OK**; after step 3 (final): **13 OK in 106 s** with
  chromium 156 at /usr/bin/chromium - includes the live four-page run against the mock engine.
- By hand against the same mock server: all four pages PASS ("all 4 page(s) loaded clean", exit 0, ~106 s), and a
  dead port FAILs all four pages with exit 1.
- Scratch logs under `scratch/` (server log, exit note); `serve/qfn_engine.py` untouched (not generated - not needed).

## GPU tests for the manager

Nothing GPU is owed by these three files (two Python, one doc). For completeness, the page line itself is a
per-machine release item, not a GPU test - but running `python3 tools/page_check.py http://127.0.0.1:<port>`
against a machine's LIVE install (engine loaded, under llama-swap where that is how the box runs) is exactly what
docs/RELEASE-CHECKS.md now says to do on every machine at release; the browser side is CPU-only.

## Open questions

1. Each page load burns nearly the whole 30 s virtual-time budget (the app's /health poll keeps virtual time
   busy), so the four-page run takes ~100 s where P124d took ~25 s. Fine for a release smoke; if it should be
   quicker, a shorter budget or one chromium session driving the four hashes would do it - not done here, the
   per-page isolation is the simpler failure report.
2. CI runners have no chromium (`tests.yml` installs none), so the RealPage test skips there and CI exercises the
   parser/decision/marker logic only - installing chromium in CI would make the browser gate real per push; the
   plan's "skip cleanly when no Chromium" is honoured either way. Left for the manager.
3. `#about` (the old address) is not a fifth page - the app opens Settings' About tab from it - so the Settings
   page covers it; say the word if an explicit `#about` load is wanted too.
4. `maya_nightly.py` could gain a page-check step (the server is up while the bench runs) to catch a page break
   nightly rather than at release; out of this plan's scope, noted here since the work-queue's line says "every
   machine's smoke".
