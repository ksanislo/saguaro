# REVIEW-RESULT - W2 page-load gate (diff ec560a76..d093d8e9, PLAN/REPORT-w2-page-console-gate.md)

FIX-FIRST

## Findings by severity

### HIGH - the delivered gate test is flaky at HEAD here; the report's "13 OK" is not reproducible
`tools/test_page_check.RealPage.test_every_page_load_passes` (tools/test_page_check.py:204) FAILED on the first
full run here and passed on the second, on the same machine (chromium 156.0.8078.79, mock engine, CPU-only):

- run 1 (scratch/review-page-check-tests.log): `FAIL http://127.0.0.1:43269/#monitor: 1 console error(s), first:
  Uncaught TypeError: Cannot read properties of null (reading 'scrollHeight')` - tool exit 1, module 12 OK + 1 FAIL
  in 109.5 s.
- run 2 (scratch/review-page-check-tests2.log): 13 OK in 104.9 s.

The tool's verdict was correct by its own contract (a console error is a FAIL - page_check.py:108-109): the gate
caught a REAL, intermittent uncaught TypeError while loading `#monitor`. It is not code this diff touches (the diff
is two Python files and a doc): the throw is page-side, and the only unguarded `.scrollHeight` read on an object
that can be null is the chat scroller's `onScroll` reading `scroller.current` after the component has unmounted
(serve/web/chat-view.js:557-558) - which is exactly what a `#monitor` boot does: boot renders ChatPage, route()
(serve/web/app.js:101-106, 122) switches the view, the unmount nulls the ref. Every other read is guarded
(serve/web/chats.js:356-357, serve/web/chat-view.js:388 and 393, 523-524, serve/web/ui.js:70-72). Flake rate seen
here: 1 FAIL in 2 module runs; 0 in 12 direct `#monitor`/four-page loads against cold and warm mock servers
(4 single loads, 2 whole-tool runs, 4 parallel loads) - cold-start timing dependent, not reproducible on demand.

Why this blocks: the diff makes this the always-run half of the gate (docs/RELEASE-CHECKS.md:240-243 "the tools
suite (always run, section 1)"; section 1 line 33; CI runs `unittest discover -s tools` - .github/workflows/tests.yml:72),
and the per-machine release line can now fail on it too. Before merge: triage the page-side throw (a one-line
`if (!s) return;`-style guard in chat-view.js, or whatever the trace shows) or otherwise stabilise the test - and
either way the REPORT's flat "13 OK in 106 s" (REPORT-w2-page-console-gate.md:50-52) must record the flake, since
the whole point of W2 is that a console error on load is a FAIL.

### LOW - the loading screen greens all four pages without any view ever drawing
tools/page_check.py:115-116 keeps P124d's rule - `.start` passes on its own - so with a model that never loads, all
four pages PASS while no view is exercised (the only hint is the --key-file note "the key was not checked (the model
is still loading)", tools/page_check.py:152-153). Pre-existing semantics multiplied by four, deliberately kept;
fine for a live-install smoke (a loaded model is the precondition) - worth one doc sentence if not intended.

### LOW - the tripwire pins source strings, not the router, and nothing in CI catches route drift
tools/test_page_check.py:147-159 pins PAGES to marker strings inside chat-view.js/models.js/monitor.js/settings.js,
not to the hash-route table in serve/web/app.js:101-106. A renamed route makes RealPage FAIL loudly (a `#models`
load renders the chat view, no `mdl` token - good, no silent green), but on the chromium-less CI runner (no chromium
step in tests.yml; the skip at tools/test_page_check.py:162) no per-push test catches that drift at all. Accepted
plan-wise ("skip cleanly when no Chromium"); noted for the record.

### LOW - cosmetic report/doc inaccuracies
- The chat page line prints `PASS http://host/:` (tools/page_check.py:187 builds `f"{base}/{frag}"`) while the
  summary prints the bare base (194-197). Cosmetic; grep shows no consumer of the lines outside docs.
- The report says the report file was "force-added past the shared REPORT-*.md exclude"
  (REPORT-w2-page-console-gate.md:46) - no REPORT-*.md exclude exists in this tree (.gitignore and the gitdir
  exclude carry none; `git check-ignore` is clean for every committed REPORT-*). Harmless wording.

## Checked clean (with file:line)

- Generated file: `serve/qfn_engine.py` is not in the diff (`git diff --name-only` over the range: the four files
  only). No generator run, none needed.
- Feature-off / no-browser path byte-identical: SKIP line + exit 0 unchanged (tools/page_check.py:167-169); the
  key-file proof is untouched (142-156, 170-184); `decide()`'s new args default to the old shell-only verdict
  (104, 114), exit codes unchanged (194-198).
- Locks/threads/stdout: nothing added - page_check is single-threaded with sequential prints (185-198), the test
  starts its mock server and tool as sequential subprocesses (tools/test_page_check.py:178, 205). No nested lock
  acquisition anywhere in the diff.
- Whole-token markers are collision-free in the current tree: `view_drawn` (98-101) cannot match chat-head,
  mon__scroll, mdl-add or settings-btn; grep over serve/web/*.js finds the bare tokens `chat`, `mon`, `mdl`,
  `settings` only in the four view roots (chat-view.js:565, models.js:996 `"mon mdl"`, monitor.js:1128,
  settings.js:584) - and the marker strings the tripwire asserts are all present there.
- No paths outside the repo (tempfile profiles are P124d's existing behaviour, tools/page_check.py:124), no secrets:
  the key is read from a file and never printed (171-184).
- Plan honoured: step 1 extended the existing P124d check (grep `page_check`/`p124d-page-check` finds only
  tools/page_check.py - no page check under tools/card_tests/); the why-chromium-not-playwright reason is stated
  (tools/page_check.py:13-15, report) and no playwright exists to rely on; step 2 keeps one per-machine line and
  names the automated half (docs/RELEASE-CHECKS.md:232-243; maya_nightly.py indeed runs no browser - grep clean);
  step 3 tests the widened check with a clean skip without chromium.
- Commits: exactly one numbered step each - 9f47c066 (tool), eee45a1b (doc), 08e56ad5 (test), d093d8e9 (report),
  one file per commit, no Co-Authored-By/Claude-Session/Assisted-by trailers in any of the four.

## Tests run here (CPU-only; stdin /dev/null; one module at a time; mock engine, chromium --disable-gpu)

- `python -m unittest tools.test_page_check -v`: run 1 -> 12 OK + RealPage FAIL (the #monitor console error above);
  run 2 -> 13 OK in 104.9 s. Logs in scratch/review-page-check-tests{,2}.log.
- `tools/page_check.py` by hand against a fresh mock server twice: exit 0, all four pages PASS
  ("all 4 page(s) loaded clean"); direct #monitor loads: 4 cold-server + 4 parallel, all clean.
- No GPU touched: no engine, no CUDA/HIP binaries, no nvidia-smi.

## GPU tests for the manager

Nothing GPU is owed by these four files. The only browser run with a model loaded is the per-machine release line
itself - `python3 tools/page_check.py http://127.0.0.1:<port> [--key-file ...]` against a live install under
llama-swap where that is how the box runs (docs/RELEASE-CHECKS.md:232-241) - a manager/per-machine run, not a GPU
test; worth repeating on the machine where the HIGH flake's page race is easier to catch.
