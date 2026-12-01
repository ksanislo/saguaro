# FIX-REPORT - W2 page-load gate, round 2 (REVIEW-RESULT.md over ec560a76..d093d8e9)

One FIX-FIRST and four nits. Every finding below gets its change and commit, or the reason it was left. All runs
CPU-only: `tools.test_page_check` (the plan's one module) one at a time, plus `tools/page_check.py` by hand against
`serve.server --engine mock`; chromium ran `--headless --disable-gpu`. No engine, no CUDA/HIP binary, no nvidia-smi.
Round's commits: `ea1d7f23e`, `c06074574`, `5c05702dd`, `f07db4175`, `45ddb5750`, `92102480c`, `451b74422`.

## FIX-FIRST - HIGH: the delivered gate test is flaky at HEAD; the report's "13 OK" is not reproducible

**Fixed on the page side, and the flake is recorded.** Two commits, as the finding asks for two things:

- `ea1d7f23e` - the throw itself, in `serve/web/chat-view.js` `onScroll`, exactly where the review's trace lands
  (was 557-558): `const s = scroller.current, gap = s.scrollHeight - ...` read the ref with no guard, and a scroll
  queued while ChatPage was on screen is delivered after the boot's `route()` (`serve/web/app.js:121-122` renders
  the app, then routes `#monitor`) unmounts the page and nulls the ref. The fix is the three-line form the file's
  other readers already use - `chats.js:356` has `if (!s) return;`, `chat-view.js:388` guards its textarea ref the
  same way, `chat-view.js:524` guards with `!!s &&`, `ui.js:70` guards before its `scrollHeight`. Re-checked the
  remaining readers to be sure this was the only reachable one: `md.js:214-216` reads a `pre` it just matched inside
  a streaming code block (no code block exists on a boot, and it is not on a view switch), and `chat-view.js:532`
  captures its ref inside its mount effect, where the ref is set before the effect runs. Returning early when the
  view is gone updates nothing that still exists (`chatView.lastTop`/`onJump` belong to the mounted chat), so the
  guard cannot mask a real scroll.
- `451b74422` - the report. `REPORT-w2-page-console-gate.md` now carries the review's own two runs (run 1: 12 OK +
  1 FAIL with the `#monitor` `scrollHeight` console error; run 2: 13 OK) beside the original flat "13 OK in 106 s",
  the cause, the fixing commit and this round's re-measurement.

**Not done, deliberately:** the finding's alternative - stabilising the test. No retry, no sleep, no narrowed
assertion: the review is right that a console error on load is the tool's own FAIL contract
(`tools/page_check.py:108-109`), so a green-through-any-throw gate would have un-taught the lesson W2 exists for.

**Measured on the fixed tree** (all CPU-only, stdin /dev/null, one module at a time):

- `tools.test_page_check`: **13 OK** three times over - 112.194 s, 108.711 s, 106.157 s
  (`scratch/fix-module-run1.log`, `-run2.log`, `-run3.log`). Each run is the four-page boot, so 3 more `#monitor`
  boots through the always-run path.
- `tools/page_check.py` by hand against a fresh mock server: four PASS lines + `all 4 page(s) loaded clean`, exit 0
  (`scratch/fix-tool-run2.log`, server log `scratch/fix-mock-server.log`).
- `scratch/monitor_hammer.py` - the failing page alone, through the tool's own `load_page`/`console_errors`:
  **8 sequential + 4 parallel `#monitor` loads, 0 console errors, 0 problems** (`scratch/fix-monitor-hammer.log`).
- The honest limit, said as the review said it: the flake was cold-start timing dependent (their rate: 1 FAIL in 2
  module runs, 0 in 12 direct loads; mine post-fix: 0 in 3 module runs + 12 direct). Runs cannot prove a race
  gone - the argument that closes it is that the named line is now guarded and was the only unguarded read on the
  boot's path. A repeat on the box where the race was easiest to catch stays in the report's manager list.
- `node --check serve/web/chat-view.js` clean (module and script forms). No `serve/` Python touched, so
  `serve/qfn_engine.py` stays untouched and un-regenerated - still absent from `git diff --name-only ec560a76..HEAD`
  (up to this file the range is six: the plan's report, the review's own file, `docs/RELEASE-CHECKS.md`,
  `serve/web/chat-view.js` and the two tools files).

## LOW nit 1: the loading screen greens all four pages without any view ever drawing

**Said, not changed** - `5c05702dd` (the tool's docstring) and `f07db4175` (the `docs/RELEASE-CHECKS.md` bullet).
The `.start`-passes-on-its-own rule is P124d's, kept on purpose for a live-install smoke, so the review's "worth one
doc sentence" is what landed: both places now say a loaded model is the precondition, that a model which never loads
prints four PASS lines while exercising no view, and to run the line once the page says the model is up. Changing
`decide()` to fail a loading screen would break the per-machine release run on a box that is still loading - which is
what the rule exists to tolerate - and the `--key-file` note already names the same window.

## LOW nit 2: the tripwire pins source strings, not the router; nothing in CI catches route drift

**Half closed** - `45ddb5750`. `test_pages_match_the_app` still pins the four root-class markers, and now also reads
`serve/web/app.js`'s `route()` body and asserts each `PAGES` address is routed there: `!h` for the chat, and
`h === "models"` / `h === "monitor"` / `h === "settings"` for the hash pages. A renamed route now trips the
always-run tools suite on a chromium-less CI runner instead of only showing up as a `RealPage` FAIL on the one PC
that has a browser. Negative control `scratch/router_pin_control.py`: clean `app.js` trips nothing; renaming each
route trips exactly that page; renaming `route()` itself fails loudly (the `index()` raises rather than passing).
**Left open, as the review accepted it:** with no browser there is nothing to load, so the rendered-page half of the
pin stays `RealPage`-only - the plan's "skip cleanly when no Chromium" is what CI gets.

## LOW nit 3: cosmetic report/doc inaccuracies

- **The `PASS http://host/:` line** - `c06074574`, then corrected by `92102480c`, and the correction is the useful
  part: the first attempt printed *and loaded* `base + frag`, and chromium loses a `#hash` off a path-less
  `http://host#models`, so the hand run reported "the shell drew but not the Models view" for all three hash pages.
  The loaded URL keeps its `/`; only the chat's printed address is the bare base, which is what the summary line
  prints and what `test_every_page_load_passes` now asserts. Two notes for the record: the break was caught by the
  hand run, and the widened `RealPage` test asserts each hash page draws its own view, so the always-run suite would
  have caught the same shape of break - which is the check working, not a new hole.
- **The "force-added past the shared `REPORT-*.md` exclude" wording** - corrected in `451b74422`: the report now says
  the file is committed as an ordinary file, that neither `.gitignore` nor the gitdir exclude names `REPORT-*.md`,
  and that the review's nit 4 corrected the wording. (`FIX-REPORT.md`, this file, is the one that *is* excluded -
  the gitdir exclude line 43 - hence `git add -f`, the house way.) The four original commit messages keep the old
  wording; history is not rewritten for it.

## Checked clean in the review - nothing owed, re-verified where it was cheap

`serve/qfn_engine.py` out of the diff (re-checked above); the feature-off/no-browser SKIP path and the `--key-file`
proof untouched (this round changed only the per-page loop's printed address and the docstring above it);
no locks, threads or stdout interleaving added (`page_check` is still one sequential loop, the test still starts its
server and tool as sequential subprocesses); markers collision-free; no paths outside the worktree, no secrets - the
only new files written are under `scratch/` (`router_pin_control.py`, `monitor_hammer.py`, the mock server logs, the
module and tool logs), which is ignored. Commits: one finding each, no `Co-Authored-By` / `Claude-Session` /
`Assisted-by` trailers on any of the seven.

## GPU tests for the manager

Nothing this round owes a card: it changed one JS guard, two tools files and two docs, and every check above ran on
CPU with `--disable-gpu`. What is still a per-machine/card-box run, unchanged from the plan's report plus one ask:

1. `python3 tools/page_check.py http://127.0.0.1:<port> [--key-file <the install's key file>]` against the LIVE
   install on each machine at release (engine loaded, under llama-swap where the box runs that way) -
   `docs/RELEASE-CHECKS.md` section "What still needs a person". The browser side is CPU-only; it needs the machine
   because the model is what the page talks to.
2. On the box where the `#monitor` race was easiest to catch: that four-page line again, and
   `python -m unittest tools.test_page_check` a couple of times, to see the guard green with a real model loaded -
   the mock engine boots faster than a real one, so the boot's chat -> Monitor switch races the first paint
   differently there.
3. The standing nightly/page question the report already carries (a `maya_nightly.py` page step) - out of scope
   here, and it would run on the machine's chromium, not on a card.
