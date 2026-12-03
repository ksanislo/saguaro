# FIX-REPORT - W1 page-load smoke: the REVIEW-RESULT findings, finding by finding (f717dd2a..7f47854ba)

One commit per finding: finding 1 -> 824bcfa29, finding 2 -> b42bfcece, finding 3 -> 200391584, this report
-> the commit that follows. Everything below ran CPU-only - no GPU anywhere near this change, nothing was
ever sent to one; the plan's single named module (tools/card_tests/test_page_load.py) ran after every fix,
one module at a time, TMPDIR under scratch/.

## Finding 1 (HIGH) - the playwright success path crashed - FIXED (824bcfa29)

Reproduced first, exactly as the review described: `check_page("http://h:1", "playwright", None)` over a
stubbed `load_playwright` returning the success tuple raised `UnboundLocalError: cannot access local
variable 'problem'`. The fix is the review's one-liner: `tools/card_tests/page_load.py:250` now captures
the load's fourth value instead of `_` (`load_playwright` already returns `""` there on a clean run), so
the `return ok, reason, problem` at the bottom reads a bound variable on both branches.

Pinned the way the review asked - with tests that run the REAL `check_page` and stub only the loaders
(the old suites all mocked `check_page` itself, which is what hid the crash): a new `CheckPage` class in
`tools/card_tests/test_page_load.py` covers both branches - playwright success carries the verdict through
(ok True, problem ""), a playwright console error fails with the right phrase, the chromium branch carries
its problem note ("chromium exited 1"), a raising `load_playwright` still returns the (None, reason)
fallback signal - plus `test_main_over_the_real_check_page_prints_its_one_line`, which runs the whole
`main()` with ONLY `load_playwright` stubbed and asserts the exact `PASS ... [playwright] chat box, model
line and Models link drew` line. That last test is the regression itself: it dies with the traceback the
manager's live `[playwright]` run would have died with.

## Finding 2 (LOW) - playwright browser leaked when setup threw - FIXED (b42bfcece)

`load_playwright` now keeps `browser = None` and does `launch()` INSIDE the `try`: a `new_page()` or
listener-wiring exception after a successful launch reaches the `finally`, which closes the browser
(guarded on `not None`, so a `launch()` that itself throws still has nothing to close). The exception
propagates unchanged, so `check_page`'s catch and the CLI fallback behave exactly as before.

Pinned by a new `PlaywrightBrowserLeak` class that stubs a fake `playwright.sync_api` module into
`sys.modules` (this box has no playwright, so the real function was never otherwise runnable in tests):
a throwing `new_page` still closes the browser, a failing `launch` closes nothing, and a clean stubbed
load returns `(dom, [], [], "")` and closes the browser once. The stub installs and restores
`sys.modules["playwright"]`/`["playwright.sync_api"]` around each call.

## Finding 3 (LOW) - a hung chromium preflight escaped as a test ERROR - FIXED (200391584)

`RealStaticPage`'s preflight `subprocess.run(..., timeout=60)` is wrapped: `TimeoutExpired` now
`skipTest`s (the pathological hang is exactly what the probe exists to tolerate), and the profile-dir
`shutil.rmtree` moved into a `finally` so it runs on both paths. Verified directly: with the probe
stubbed to raise `TimeoutExpired`, the test reports skipped, zero errors, zero failures.

## Finding 4 (INFO) - `--key-file` unchecked when no browser exists - NOT CHANGED, deliberately

The review itself calls it "consistent house behavior": `tools/page_check.py:168-171` skips in the exact
same place, before its key logic, and the review filed no fix. Changing only page_load would split the
two page tools' behavior, and reordering page_check is out of scope (its byte-identical OFF paths are
what the brief checklist certifies). If the house ever wants the key line printed without a browser, it
is one deliberate change to both tools together.

## Finding 5 (INFO) - the `>Models</span>` substring is loose - NOT CHANGED, as the review concluded

"Acceptable as written": the drift this could miss is already pinned at the source level
(`Panels.test_markers_live_in_the_app` regexes sidebar.js for `showView("models")` within 90 chars of
`<span>Models</span>`), and a stricter DOM-substring rule would buy marginally more precision in the
marker at the cost of matching the exact whitespace the app happens to write today. Left as specified.

## Runs (CPU only, no GPU, no model loads, never :8080)

- baseline before touching anything: `tools/card_tests/test_page_load.py` - 25 tests, OK, 1 skipped
  (RealStaticPage's sandboxed-browser guard), matching the report and the review.
- after fix 1: 30 tests, OK, 1 skipped. After fix 2: 33 tests, OK, 1 skipped (five CheckPage + three
  PlaywrightBrowserLeak tests over the baseline 25). After fix 3: 33 tests, OK, 1 skipped - the same
  single sandbox skip as at baseline, nothing newly skipped or errored.
- the finding-3 except path: probe stubbed to `TimeoutExpired` -> skip, 0 errors / 0 failures (one-off
  script, scratch/).
- `py_compile` over both edited files. No GPU command of any kind was run; `serve/qfn_engine.py` is
  still not in the diff and owes no re-extraction (nothing in `engines/` or `serve/` was touched).

## Left to the manager

- GPU: nothing. The review agrees - "No GPU is anywhere near this change; nothing named by the plan is
  left to the manager GPU-wise."
- CPU follow-ups (the report's own list, unchanged, now unblocked):
  1. `tools/card_tests/test_page_load.py` on a normal box, where `RealStaticPage` really runs instead of
     sandbox-skipping (here /usr/bin/chromium shares no loopback with the session).
  2. `tools/test_page_check.py` on that box, to confirm the loopback isolation is environmental (not
     named by this plan, so this session ran it not at all).
  3. one live `[playwright]` run of `tools/card_tests/page_load.py` on a playwright-equipped box -
     finding 1 crashed precisely this run; it is now fixed and unit-pinned end to end.
  4. the per-machine release line (docs/RELEASE-CHECKS.md) once a model is up.
