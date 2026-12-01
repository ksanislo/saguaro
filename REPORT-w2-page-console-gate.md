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
- `tools/test_page_check.py` - ViewMarker class, four-page real run, app-marker tripwire (+ the route-table pin)
- `serve/web/chat-view.js` - the review round's fix: `onScroll` returns when the scroller ref is gone (the boot's
  view switch unmounts the chat under a queued scroll - the flake that made this gate red)
- `REPORT-w2-page-console-gate.md` - this report (committed as an ordinary file: no `REPORT-*.md` exclude exists in
  this tree - `.gitignore` and the gitdir exclude carry none, and `git check-ignore` is clean for it; the wording
  here said "force-added past the shared exclude" until the review's nit 4 corrected it)

## Tests run (all CPU-only: no engine, no GPU binaries; chromium runs `--headless --disable-gpu`)

- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_page_check -v`, stdin /dev/null:
  after step 1 (old test file against the new tool): **9 OK**; after step 3: **13 OK in 106 s** with chromium 156 at
  /usr/bin/chromium. That flat number is not the whole story, and this is where the review said so (REVIEW-RESULT.md
  HIGH): the same module run twice more on the same machine gave **run 1: 12 OK + 1 FAIL, run 2: 13 OK**. The FAIL
  was the gate being right - loading `#monitor` logged `Uncaught TypeError: Cannot read properties of null (reading
  'scrollHeight')`, an intermittent page-side race: a scroll queued while ChatPage was on screen is delivered after
  the boot's `route()` switches to Monitor and the unmount nulls `scroller.current` (serve/web/app.js:121-122). Not
  code this diff touched, but W2 made that red the always-run tools suite, so it was fixed here: the null-ref guard
  in `onScroll` (`ea1d7f23e`, the guard chats.js:356 already had). Re-measured on the fixed tree: **13 OK three times
  over** - 112.2 s / 108.7 s / 106.2 s (scratch/fix-module-run1.log, -run2, -run3) - and **12 direct `#monitor`
  loads through the tool's own loader (8 sequential, 4 parallel) with 0 console errors**
  (scratch/monitor_hammer.py -> scratch/fix-monitor-hammer.log). The flake was cold-start timing dependent (the
  reviewer saw 1 FAIL in 2 module runs and 0 in 12 direct loads of their own), so the guard - not the run count - is
  what closes it; a manager run on the machine where the race was easiest to catch is still worth it.
- By hand against the same mock server: all four pages PASS ("all 4 page(s) loaded clean", exit 0, ~106 s), and a
  dead port FAILs all four pages with exit 1. Re-run after the review round (scratch/fix-tool-run2.log): the four
  PASS lines again, the chat one now printed as the bare base rather than `http://host/:`.
- Scratch logs under `scratch/` (server log, exit note); `serve/qfn_engine.py` untouched (not generated - not needed).

## Review round (REVIEW-RESULT.md)

One FIX-FIRST - the flake above, closed by the page-side guard (`ea1d7f23e`) - and four nits, each with its own
commit: the chat line prints the base it loaded (`c06074574`, corrected by `92102480c`, because the loaded URL must
keep its `/` - chromium loses a `#hash` off a path-less `http://host#models`), the loading-screen rule said out loud
in the tool's docstring and in the release-checks bullet (`5c05702dd`, `f07db4175`), the tripwire pinned to
`app.js`'s route table beside the view classes (`45ddb5750`), and this report's exclude wording corrected.
`FIX-REPORT.md` maps every finding to its commit or to the reason it was left, and lists what runs on a card. The
round touched no GPU: it ran the plan's one module and the tool by hand against `serve.server --engine mock`.

## GPU tests for the manager

Nothing GPU is owed by these files (two Python, one JS guard, two docs). For completeness, the page line itself is a
per-machine release item, not a GPU test - but running `python3 tools/page_check.py http://127.0.0.1:<port>`
against a machine's LIVE install (engine loaded, under llama-swap where that is how the box runs) is exactly what
docs/RELEASE-CHECKS.md now says to do on every machine at release; the browser side stays CPU-only (`--disable-gpu`).
The round that adds it asks one thing of a card box rather than of a card: run the four-page line, and
`python -m unittest tools.test_page_check` a couple of times, on the machine where the flake was easiest to catch -
with a real model loaded the boot's chat -> Monitor switch races the first paint differently than the mock engine
does, and the guard should read green there.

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
