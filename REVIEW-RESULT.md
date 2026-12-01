# REVIEW-RESULT - W2 page-load gate, round 2 (diff ec560a76..1599ecd1, PLAN/REPORT/FIX-REPORT-w2-page-console-gate.md)

MERGE-WITH-NITS

Round 1 (REVIEW-RESULT as of 0e831882b, kept in history) was FIX-FIRST. The FIX-FIRST and three of the four nits
are closed as described below; the fourth nit's own "correction" is wrong now (LOW 1). No new correctness bug found;
the plan's module ran green here twice (tests below). Findings, by severity.

## Findings

### LOW 1 - the report's exclude wording, "corrected" by round 1's nit 4, is the wrong way round again
REPORT-w2-page-console-gate.md:48-50 now states "no `REPORT-*.md` exclude exists in this tree - `.gitignore` and the
gitdir exclude carry none, and `git check-ignore` is clean for it". The shared gitdir exclude DOES carry it:
`git check-ignore --no-index -v` reports `REPORT-*.md` (exclude line 28), `REVIEW-RESULT.md` (line 42),
`FIX-REPORT.md` (line 43) - and FIX-REPORT.md:80 itself cites that same exclude's line 43 for its own force-add.
The plain `git check-ignore` that round 1's nit relied on says "clean" only because the file has been TRACKED since
d093d8e90 force-added it (the index beats the ignore rules; `--no-index` is what the check needs). d093d8e90's own
message ("force-added past the shared REPORT-*.md exclude") matches the tree; the round-2 wording inverted it.
Cosmetic - all three files are tracked either way - but the sentence now documents a verification method that gives
the wrong answer. Re-verify with `git check-ignore --no-index -v` before touching the wording again.

### LOW 2 - the Monitor page's marker is not Monitor's own: a #monitor that renders the Models view still passes
PAGES asks for the whole class token `mon` on the Monitor page (tools/page_check.py:59, checked at 113-115), but
`mon` is the shared layout class of BOTH views: Monitor's root is `class="mon"` (serve/web/monitor.js:1128) and
Models' root is `class="mon mdl"` (serve/web/models.js:996) - the test even pins the sharing
(tools/test_page_check.py:120, "Models' main is `"mon mdl"` as well"). So a `#monitor` load whose router delivered
the Models page would draw `mon`, pass the check, and never exercise the Monitor. The route tripwire
(tools/test_page_check.py:160-167) catches the likeliest cause (a renamed route), so the residual risk is a router
that misroutes without renaming - narrow, and strictly better than the pre-W2 one-page check; recorded rather than
blocking. If it is ever tightened: require `mon` and NOT `mdl` for the Monitor entry, or give Monitor a root token
of its own.

### INFO 1 - the chat-page route pin matches a substring any `!h…` would satisfy
The route-table tripwire asserts the literal `"!h"` for the chat page (tools/test_page_check.py:166) inside
`route()` (serve/web/app.js:101-106). The three hash assertions `h === "models"|"monitor"|"settings"` fail loudly on
a rename, but `!h` also matches `!hash`, `!hsh`, ... - a renamed hash variable would slip past only the chat pin.
`"else if (!h "` or a small regex would pin it as tightly as the others.

### INFO 2 - a base carrying a query string gets its slash into the query
`url = f"{base}/{frag}"` (tools/page_check.py:189): `http://host/?q=x` becomes `http://host/?q=x/#models`, so the
added `/` lands inside the query value and `?q=` reads `x/`. The tool's documented input is a bare
`http://host:port` base (page_check.py:23-24, docs/RELEASE-CHECKS.md:232), so this is out of the contract; noted
only.

### INFO 3 - RealPage's free-port grab is the usual bind-then-release race
tools/test_page_check.py:180-183 binds port 0, closes, and starts the server on that port; a colliding process in
between makes the server die and setUpClass raise with its log (196-197) - a loud failure, not a false green.
Existing pattern; no action.

## Round 1 - closed

- HIGH (the gate test flaky, `#monitor` `scrollHeight` throw): fixed on the page side - the `onScroll` null guard,
  serve/web/chat-view.js:557-561, the same `if (!s) return;` form as serve/web/chats.js:356; `node --check` clean;
  the report records the flake the flat "13 OK" hid (REPORT-w2-page-console-gate.md:54-67) and FIX-REPORT.md
  explains why the test was NOT softened (a console error is the tool's own FAIL contract, tools/page_check.py:110-111).
  This round adds two green module runs on this tree (tests below): post-guard, five consecutive clean module runs
  across the two machines, 0 FAILs. A race is closed by the guard, not the run count - the manager box repeat stays
  listed (FIX-REPORT.md:103-106).
- LOW nit (loading screen greens four pages with no model): said out loud in the tool's docstring
  (tools/page_check.py:11-13) and the release bullet (docs/RELEASE-CHECKS.md:237-240); behaviour kept, as the nit allowed.
- LOW nit (tripwire pinned strings, not the router): tools/test_page_check.py:160-167 now pins `route()`'s table too
  (see INFO 1 for the strength of the chat pin); the rendered-page half stays RealPage-only, which is the plan's
  skip-cleanly case.
- LOW nit (the `PASS http://host/:` line): only the printed chat address is the bare base
  (tools/page_check.py:189-190, asserted at tools/test_page_check.py:219-220); the loaded URL keeps the `/` chromium
  needs before a `#hash` (92102480c).
- LOW nit (the REPORT-*.md-exclude wording): "corrected", and the correction is finding LOW 1.

## Checked clean (file:line)

- Generated file: `serve/qfn_engine.py` is not in the range - `git diff --name-only ec560a76..HEAD` lists exactly
  seven files (FIX-REPORT.md, REPORT-w2-page-console-gate.md, REVIEW-RESULT.md, docs/RELEASE-CHECKS.md,
  serve/web/chat-view.js, tools/page_check.py, tools/test_page_check.py). No hand edit, no regeneration owed.
- Feature OFF: the no-chromium SKIP + exit 0 (tools/page_check.py:169-171) and the whole `--key-file` proof
  (144-158, 172-186) are outside the diff - byte-identical to P124d; `decide()`'s new args default to the old
  shell-only rule (106-116); exit codes unchanged (197-201). The only shipped page-code change is the `onScroll`
  guard (serve/web/chat-view.js:560-561): every path that did not previously throw a TypeError runs the identical
  statements. `serve/web/*.js` is served straight from the tree (serve/server.py:8799) - no bundle to miss;
  `node --check` and `py_compile` clean.
- Locks / threads / stdout: the diff adds no locks and no threads anywhere; the tool is one sequential page loop
  printing one line per page then the summary (tools/page_check.py:187-201); the test starts the mock server and the
  tool as sequential subprocesses with captured output (tools/test_page_check.py:186-187, 213) and the server's log
  to a file (185) - nothing can interleave into the asserted stdout. No nested acquisition of a non-reentrant lock
  (none exists).
- Tests really exercise the change: ViewMarker drives `view_drawn`/`decide` on fixed DOMs including the
  shell-without-view FAIL (tools/test_page_check.py:112-145); the tripwire pins PAGES to the four root classes and
  the route table (147-167) - all marker strings verified present in the current serve/web (chat-view.js:569,
  models.js:996, monitor.js:1128, settings.js:584, app.js:101-106); RealPage runs the real tool end to end and
  asserts the four page lines plus the summary (212-220). CI runs this suite on every push
  (.github/workflows/tests.yml:72, the "always" suite docs/RELEASE-CHECKS.md:33), RealPage skipping without chromium
  (:170) - the plan's "skip cleanly when no Chromium". The why-chromium-not-playwright reason holds: the venv has no
  playwright (`ModuleNotFoundError` re-checked here).
- Whole-token matching: `view_drawn` (tools/page_check.py:100-103) cannot read `chat-head`, `mon__scroll`,
  `mdl__page`, `settings-btn` as a view; the bare tokens `chat|mon|mdl|settings` occur only in the four view roots
  (grep over serve/web; LOW 2 is the one sharing that remains).
- No paths outside the repo, no secrets: the chromium profile is a `tempfile.mkdtemp` (tools/page_check.py:126 -
  P124d's existing behaviour); the key is read from `--key-file` and never printed (172-186); the only
  personal-looking path is the unchanged chromium-log fixture string tools/test_page_check.py:30,32, which is parsed,
  never opened; this round's logs are under ignored `scratch/` (.gitignore:21) and the tree is clean.
- Commits: 13 in the range, `%(trailers)` empty on every one (no Co-Authored-By / Claude-Session / Assisted-by);
  one numbered step per commit (9f47c066 tool, eee45a1b doc, 08e56ad5 test, d093d8e9 report); the review round is one
  commit per finding - the two two-file commits (c06074574, 92102480c) are each the tool fix plus its own assertion.
- Plan: step 1 extended the existing P124d check (no page check exists under tools/card_tests/ - only card shell
  scripts there); step 2 keeps one per-machine line and names the automated half (docs/RELEASE-CHECKS.md:232-244,
  and maya_nightly.py indeed runs no browser - grep clean); step 3 is the test above. Open questions 1-4 in the
  report are questions for the manager, not claims of unmet scope.

## Tests run here (CPU-only; stdin /dev/null; one module at a time; mock engine; chromium `--headless --disable-gpu`)

- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_page_check -v`: run 1 -> **13 OK in 111.1 s**
  (scratch/review2-module-run1.log); run 2 -> **13 OK in 109.7 s** (scratch/review2-module-run2.log). No FAIL - the
  round-1 flake did not reproduce on the guarded tree.
- Static: `node --check serve/web/chat-view.js` clean; `py_compile` clean on both tools files; playwright absent from
  the venv (the tool's stated reason for the chromium CLI).
- No GPU touched: no engine, no CUDA/HIP binary, no nvidia-smi.

## GPU tests for the manager

Nothing this diff owes a card: two Python tools files, one docs file, one three-line JS guard, and three report/review
files. What stays a per-machine run (it needs the machine's loaded model, the browser side is CPU-only):
`python3 tools/page_check.py http://127.0.0.1:<port> [--key-file <the install's key file>]` against each machine's
LIVE install at release (docs/RELEASE-CHECKS.md:232-241), and the repeat of that line plus
`python -m unittest tools.test_page_check` a couple of times on the box where the `#monitor` race was easiest to
catch, so the guard reads green with a real model (FIX-REPORT.md:99-106).
