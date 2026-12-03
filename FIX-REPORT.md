# FIX-REPORT - W1 page-load smoke, round 2: the re-review's findings, finding by finding (64e7ef672..5993c5862)

The re-review (REVIEW-RESULT.md, verdict "one blocker ... both done, this is a MERGE") re-checked
f717dd2a..32278733 and verified all five round-1 findings fixed. This round's work: one commit per finding -
finding 1 -> e9f584591, finding 2 -> 1616e9ef9, the three cheap nits -> 4ee9b1e4b, c7c4d1987, 5993c5862,
this report -> the commit that follows. (Round 1's FIX-REPORT survives verbatim in commit 322787333.)
Everything ran CPU-only - no GPU anywhere near this change, nothing was ever sent to one; the plan's single
named module (tools/card_tests/test_page_load.py) ran after every fix, one module at a time, TMPDIR under
scratch/.

## Finding 1 (HIGH) - the recorded console.log fixtures were never committed - FIXED (e9f584591)

Confirmed before touching anything: `git ls-files tools/card_tests/testdata/page_load/` listed 18 files -
dom.html, expect.txt, network.json per scenario, never the six `console.log` - `.gitignore:11` (`*.log`)
swallowed them at d72ae3301 and no negation covered the directory, exactly as the review says. The fix is
the review's, and the house's: the line above (`!serve/testdata/*.log`) proves re-inclusion works with only
the file pattern excluded, so `.gitignore` gained the matching

    !tools/card_tests/testdata/page_load/*/*.log

and the six files themselves went in (`git check-ignore -v` now reports the negation as the last match; the
`git add` needed no `-f`). The review's own verification method, run after the commit: `git archive HEAD`
extracted to scratch/cleancheck and the module run from there - the extraction contains the six console.log
files and `RecordedLogs` no longer raises: **33 tests, OK, 1 skipped**, the same numbers the in-tree run
produces. The plan's CPU-test centrepiece now survives a clone.

## Finding 2 (LOW) - one uncaught throw counted as two console errors - FIXED (1616e9ef9)

The network double-count had its filter (FAILED_RES drops the console "Failed to load resource" copy of a
request the response/requestfailed listeners record); the exception double-count got the symmetric one.
`page_load.py` gained `UNCAUGHT = re.compile(r"^\s*Uncaught\b")` and the playwright console listener now
drops `m.type == "error"` lines that match it - the console's copy of the throw the `pageerror` listener
already records - so one throw is one error, named consistently with the page's own `[chromium]` line. Real
`console.error()`s, the FAILED_RES split and the type filter are untouched.

Pinned by a new `PlaywrightErrorDedup` class: the playwright stub (lifted from `PlaywrightBrowserLeak` to a
module-level `stub_playwright`, the three existing tests unchanged around it) captures the `page.on`
handlers and fires them during a stubbed `goto` - a pageerror plus its "Uncaught ..." console copy yields
exactly one error; a real console.error stays, and in order, with the FAILED_RES and non-error-type drops
still holding. Verified load-bearing the same way the review wants tests: replayed against the PRE-fix
`page_load.py` (extracted, old listener) the new tests fail 2/2 - DETECTED; against the fixed one, green.

## Nit (INFO, carried) - REPORT-w1-page-smoke.md overstates static_asset() with /fonts/** - FIXED (4ee9b1e4b)

The decision-rule line now states the rule as the code has it (`/`, `/index.html`, `/web/**`, or a static
extension) and says so outright: `static_asset()` keeps no `/fonts/` rule of its own, top-level font paths
match on their extension. Docs only - the behaviorally-moot point the review called it.

## Nit (INFO, carried) - the preflight's fixed profile-dir name - FIXED (c7c4d1987)

`RealStaticPage`'s preflight uses `tempfile.mkdtemp(prefix="page-load-preflight-")` instead of the fixed
`tempdir()/page-load-preflight` two concurrent suite runs would fight over; the finally's rmtree still
cleans it on both the normal and the TimeoutExpired path. That run landed in one of the sandbox's
intermittent working windows, so it doubled as real evidence: **35 tests, OK, ZERO skipped** -
the plan's real-browser test genuinely ran chromium against the throwaway 127.0.0.1:0 server, mkdtemp
preflight included, and PASSED end to end.

## Nit (INFO, carried) - the docstring's "does the same" settle claim - FIXED (5993c5862)

The module docstring now states the real numbers instead of the false equivalence: playwright's worst case
is goto 30 s + wait_for_selector 30 s + grace (~61 s wall), the CLI's virtual-time budget caps chromium at
WAIT_S inside the WAIT_S + 15 subprocess timeout. Docstring only, behavior untouched.

## Prior findings 4 and 5 (INFO) - NOT CHANGED, as agreed

`--key-file` un-checked when no browser exists (identical to page_check.py:168-171, the review's "consistent
house behavior") and the loose `>Models</span>` substring (drift already pinned at the source level by the
sidebar.js regex) stay deliberately untouched, per the re-review's own "unchanged and still acceptable".

## Runs (CPU only, no GPU, no model loads, never :8080, qfn_engine untouched)

- baseline before touching anything: 33 tests, OK, 1 skipped - matching the review's numbers exactly.
- after fix 1: in-tree 33 OK / 1 skipped; clean `git archive HEAD` extraction 33 OK / 1 skipped (was
  `FAILED (errors=6)` there before the fix).
- after fix 2: 35 tests, OK, 1 skipped; negative replay of the two new tests over the pre-fix module:
  FAILED (failures=2) - the tests exercise the change.
- after the preflight nit: 35 tests, OK, 0 skipped (the working-window run described above).
- final, after every commit: in-tree 35 OK / 1 skipped; fresh `git archive HEAD` of the final HEAD 35 OK /
  1 skipped. `py_compile` clean over both edited files.
- `git diff f717dd2a..HEAD -- serve engines tools/page_check.py tools/test_page_check.py` is still empty -
  `serve/qfn_engine.py` and `engines/qfn/serve/server.py` remain untouched, so no
  `tools/saguaro/extract_qfn_engine.py` re-extraction is owed. Commit trailers carry no Co-Authored-By /
  Claude-Session / Assisted-by lines.

## Left to the manager

- GPU: nothing - the review agrees ("No GPU command run" applies to this fix round just as to the branch).
  No GPU test exists for this change to leave unrun.
- CPU follow-ups (round 1's list, unchanged):
  1. `tools/card_tests/test_page_load.py` on a normal box, where `RealStaticPage` runs by right instead of
     through a sandbox window (it did get one honest real run this round - 0 skips - but confirm it).
  2. `tools/test_page_check.py` (W2's suite) on that box - not named by this plan, so never run here.
  3. one live `[playwright]` run of `tools/card_tests/page_load.py` on a playwright-equipped box - the
     dedup filter is unit-pinned over a stubbed sync_api only; a live uncaught-throw page would close it.
  4. the per-machine release line (docs/RELEASE-CHECKS.md) once a model is up.
