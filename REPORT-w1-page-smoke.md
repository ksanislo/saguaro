# W1 report - the web page loads clean: a smoke check (Saguaro 1.2.9)

Plan: PLAN-w1-page-smoke.md. Commits (this branch, saguaro/q1-w1-page-smoke, on saguaro/dev f717dd2a1):

- `7adc2282c` step 1: tools/card_tests/page_load.py
- `d72ae3301` step 2: tools/card_tests/test_page_load.py + tools/card_tests/testdata/page_load/ (6 scenarios)
- `0a4e43f14` step 2 nit: the key file read through a with-statement (ResourceWarning the tests showed)
- `138a55dca` step 3: docs + CHANGELOG lines
- (this file) step 4: the report, `git add -f` past the shared REPORT-*.md exclude, the house way

## What changed

The gate item closed: no release smoke opened the web page. New per-machine smoke command, one PASS/FAIL line:

- `tools/card_tests/page_load.py <base-url> [--key-file F]` - opens the chat page in a headless browser, waits
  for the app to settle, prints ONE line naming the console errors, the failed requests, and whether the main
  panels rendered: chat box (`#composer-input`), model line (`.model-card__name`, `model-btn` accepted),
  sidebar Models link (`<span>Models</span>`). Browser: playwright when this python imports it, else the
  PATH chromium/chrome (`--headless --dump-dom --enable-logging=stderr --v=0`, virtual-time-budget to settle);
  the line says which ran ([playwright]/[chromium]); playwright whose launch fails falls back to the CLI
  chromium; no browser prints SKIP and exits 0. A server with no model loaded passes: the idle state (booted
  shell with panels, or the loading screen while the engine comes up) with no errors is a PASS. `--key-file`
  is read from the file, checked against /v1/models (page_check.key_check reused), noted, never printed.
  Imports page_check for the chromium log reading, browser list, .shell/.start/view tokens and the key check.
  Exit 0 on PASS/SKIP, 1 on FAIL.
- Decision rule (pinned by tests): any console error fails; a failed request fails only when it is one of the
  page's own static files (`/`, `/index.html`, `/web/**`, or a static extension; `static_asset()` keeps no
  `/fonts/` rule of its own - top-level font paths match on their extension) - API paths
  (health, metrics, /v1/*, /api/*, mcp, settings, props, running, tokenize) are the other smoke checks'
  territory and a still-loading model answers 503s on purpose (that is the plan's no-model case). Measured on
  this box's chromium 156 while writing it: the CLI logs NO line at all for a dead request (fetch-404, img,
  css all silent on `--enable-logging=stderr`), so the CLI path asks the server itself for every static file
  the dumped DOM references (relative refs joined off the page URL); playwright's response/requestfailed
  events give the same list for free. Settling never waits for networkidle (the settled page polls /metrics
  every second forever).
- `tools/card_tests/test_page_load.py` + `tools/card_tests/testdata/page_load/<scenario>/` (console.log,
  network.json, dom.html, expect.txt): the PASS/FAIL decision on RECORDED console/network logs - real
  chromium 156 stderr lines and real chromium DOM dumps of the mock-engine page and of the idle loading
  screen; scenarios clean_shell, console_error (the 1.2.2 throw), static_404, idle_no_model (API 503s, still
  PASS), shell_without_chat_box, nothing_drawn. Plus argument handling (one line in/out, the tag, the
  trailing-slash base, the problem note), the key file (secret planted, asserted never printed; unreadable =
  FAIL, empty = note), the browser decision (playwright wins, CLI fallback, SKIP exit 0), the panel markers
  pinned against serve/web sources, the static/API split, and the plan's real test: serve/'s static page from
  a throwaway ThreadingHTTPServer on 127.0.0.1, PL.main run against it, PASS exit 0 expected (skipUnless a
  chromium; a preflight probe skips when this PC's browser cannot reach a local server at all).
- `docs/RELEASE-CHECKS.md`: the per-machine list (the section's "what still needs a person" bullets, next to
  the existing `tools/page_check.py` line) gains the `python3 tools/card_tests/page_load.py` line. The plan
  names `docs/RELEASE-CHECKLIST.md` - this tree has always called the file RELEASE-CHECKS.md; noted as done
  there.
- `CHANGELOG.md`: a 1.2.9 draft bullet recording the gate item's closing.

## Environment finding (shaped the design; important)

This cloud sandbox's `/usr/bin/chromium` is a wrapper that does NOT share this session's network namespace:
connections to 127.0.0.1/localhost (and mostly to the box's own LAN IPs) never reach a server started here -
netlog shows the socket "established" inside the browser's view while the server accepts nothing, or the page
load times out with a 40-byte empty DOM. It worked in a few intermittent windows (through which all hand runs
below ran), and was closed again during the final test runs. Consequences, both deliberate:

1. The RealStaticPage test preflights the browser→server route and SKIPS ("sandboxed browser") when nothing
   arrives, instead of reporting the sandbox as a page break. `tools.test_page_check`'s RealPage (W2's) has no
   such guard and would hang-then-FAIL here - left alone (not this plan's file), listed for the manager below.
2. All browser-dependent behavior was still verified by hand in the working windows (next section).

## Tests run (CPU only - no GPU was anywhere near this change; nothing built)

Run one module at a time, the only module the plan names, per the rules:

- `/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_page_load.py` - three runs: **25 tests, OK, 1
  skipped** each time (the skip is RealStaticPage's sandbox guard firing in a closed window; TMPDIR kept under
  scratch/). No warnings on the final run.
- `py_compile` of page_load.py clean; `--help` OK.

Hand verification of the tool itself (working windows; CPU mock server / static file server on free ports,
never :8080, no model loads, `serve.server --engine mock` which is this repo's CPU-only scripted engine):

- `PASS http://127.0.0.1:8835: [chromium] idle state: the loading screen drew (no model loaded yet)` - the
  static serve/web page over a throwaway http.server whose /health 404s (the plan's no-model idle state).
- `PASS http://127.0.0.1:8831: [chromium] chat box, model line and Models link drew` - `serve.server
  --engine mock`, booted shell, the three panels read off the real rendered DOM.
- `FAIL ...: neither the app shell nor the loading screen drew within 30 s`, exit 1 - dead port.
- `FAIL ...: 1 console error(s), first: boom on load; 1 failed request(s): /web/missing.css 404`, exit 1 -
  planted page; also caught and fixed the relative-URL join bug this run exposed.
- `SKIP http://127.0.0.1:9: no browser on this PC - neither playwright ... nor chromium ...`, exit 0 - PATH stripped.

## Left to the manager (no GPU is needed by this change itself; these are box runs this sandbox cannot make)

- `tools/card_tests/test_page_load.py` on a normal machine: RealStaticPage should RUN there (browser reaches
  localhost) instead of skipping; also run `tools.test_page_check` (W2's suite) to confirm this sandbox's
  loopback isolation is environment-only, not tree-wide.
- On a PC where the python venv has **playwright** installed: run page_load.py once against a live install -
  the [playwright] collector (its response/requestfailed/console/pageerror wiring) is the only path here that
  was never exercised end-to-end (this box has no playwright module; its decision logic is the same decide()).
- The release line per machine, as documented: `python3 tools/card_tests/page_load.py
  http://127.0.0.1:<port> [--key-file <the install's key>]` once the page says the model is up, plus the llama-swap
  installs' own port per the doc's existing note. That run rides the loaded model (the person's release step);
  nothing about it builds or touches a GPU beyond the server that is already running.
- serve/qfn_engine.py and engines/qfn/serve/server.py: untouched, so no re-extraction owed.

## Open questions

1. Overlap: tools/page_check.py (P124d/W2) already loads every page the server serves and is the release doc's
   line; page_load.py is the plan's single-line card-box version with panels and playwright. Both docs now
   carry their line. Worth deciding later whether they merge (page_load could grow page flags, or page_check
   could import this decide()) - left as the plan wrote it: add page_load, keep both.
2. Reading of "failed requests (4xx/5xx, missing static files)": I count a request against the verdict only for
   the page's own static files, so the plan's "server with no model loaded" case (whose endpoints legitimately
   503 while loading) stays a PASS. If the intent was EVERY 4xx/5xx fails the line, flip static_asset() into a
   warning note instead - one function, tests pin both sides today.
3. The plan's `docs/RELEASE-CHECKLIST.md` does not exist in this tree; the command went into
   docs/RELEASE-CHECKS.md's per-machine bullet list (its "What still needs a person" section). I did not add a
   row to the section-1 tool table - that table is the release's CPU/GPU tool roster and the page lines live in
   the per-machine bullets. Say the word if a table row is wanted too.
4. The playwright branch is unit-tested only (stubbed) on this box - it cannot be made to run here. One live
   run on a playwright-equipped PC would close it.
5. The model-line marker pair (`model-card__name` for the fresh empty chat, `model-btn` accepted) follows
   today's Greeting/Header markup; a redesign of the empty state trips the source pins on purpose.
