# Fix report - REVIEW-RESULT.md (round 2) against the M5 branch (PROPOSAL 6/7, ADDENDUM 6/7)

The round-2 review: one FIX-FIRST finding and three nits - all four fixed, one commit each, every behavioural
one verified by running the pre-fix code as well as the fixed (the review's own range `f7339a90..HEAD` untouched;
the round-1 report is history, `5d3790fa2`). Fix range `e0ffdb9bc..40afa6339`.

## Finding 1 (FIX) - the Experts card throws for Hy4-Flash before its first answer - fixed (78659207d)

`serve/web/monitor.js`: `Tiers`' tiers-check reads `t && t.now` before `t.now`, the shape its two neighbours
at :488 and :498 already use - :498 lets a hy4 page through with `tiers: null` on purpose (its card is the
start's INFO placement, shown before an answer's readings) and `serve/server.py` leaves `tiers` null until the
first STAT, so the line `e46f48e58` put there threw on every Hy4-Flash start and restart. Verified by running
both files in Node over four pre-STAT pages (scratch script after `scratch/hy4-check.mjs`): HEAD throws
`TypeError: Cannot read properties of null (reading 'now')` on `hy4NoStat` and renders the card with one STAT;
the fixed file renders the card in both and changes nothing else (ik2's words-only card, glm's no card).
The test: no page rendered an hy4 page before, so the hy4-before-first-STAT page went into
`test_tier_advice_never_prints_without_the_experts_card` (the test the same window's finding 6 created) - its
card is present (`aria-label="Experts"`, from the INFO placement) and no tier advice prints without a STAT to
advise from; pre-fix that render throws, so the node run exits non-zero and the test fails before and passes
after. `hasExpertTiers` (:455) was checked, not changed - it guards `t` itself, as the review said of :89.

## Finding 2 (NIT) - dead CSS the rewrite left, and a report line that says it was deleted - fixed (6fbec445a)

`serve/web/monitor.css`: `.tiles`, `.tiles--4`, `.tile`, `.tile__sub` and `.tile .spark` deleted. Producer check
over `serve/web/*.js` and `tools/*.mjs`: nothing emits those classes (the only name hit is `mtiles--4`, a
different rule), and no remaining CSS references them - the phone fold only restyles `.mtiles`/`.mtiles--4`,
and `.mtile .spark`/`.sys__tile .spark` are the sparkline rules in use; `.sw--free` stays. That makes
`REPORT-m5-monitor-context.md`'s line true rather than editing it: those rules have now actually gone with the
old card (`.tierbar` had already gone, `.tile .spark` and `.tiles--4` are part of the named families). No test
reads the stylesheet, so there is nothing to run this out of; `serve.test_dashboard` re-run anyway: OK.

## Finding 3 (NIT) - the low-RAM banner reads a floor the engine prints even when it parks nothing - fixed (b5ad3278c)

`serve/web/monitor.js` `memoryPressure`: the low-RAM line takes the gate the parked-budget rule already had,
hoisted to one `budget = +pk.budget_bytes > 0` both rules use. The review's first option; the reason it is the
right one here: `generate.cpp` sets `free_bytes` from `SAGUARO_PARK_FREE_MIB` (16384 default) and prints
`park_free_mib` on every serve whatever the cache is, while `park_budget`/`budget_bytes` is the engine's
`budget_live()` and reads 0 with `--conversation-cache-mib 0` - so the gate says nothing exactly when the
"close other programs" advice would describe a mechanism that cannot run. (`park_free_mib` appears in no other
engine's INFO either, so the other engines' floors were already 0; `eng.park_pool` was rejected as the gate -
it is the pool switch, not the budget, and the budget is the figure the sibling rule already trusts.) The
doc comment now says why. Test: `test_memory_pressure_gets_a_banner` gains the cache-off page (the synthetic
under-floor page with `budget_bytes: 0`) - pure call returns `[]`, and the rendered Banners carry neither line
(verified in Node: the pre-fix file nags it with the one line, the fixed one is silent, and the legitimate
under-floor/over-budget page keeps both lines). `REPORT-m5-monitor-context.md`'s ADDENDUM 7 bullet now tells
the gate too. No report open-questions line was needed since the rule itself changed.

## Finding 4 (NIT) - one tooltip sentence spells the same unit two ways - fixed (40afa6339)

`serve/web/monitor.js`: `Full size 96.0 GB at the start; 4.25 GiB given back...` became all-GiB - the review's
"the ADDENDUM's own wording should win" (`ref/ADDENDUM.md` item 6: "gave back N GiB"), which is also how the
engine's own log line spells it; both figures are binary sums, so nothing of the number changes. The cell's
`71.2 / 96.0 GB` label is `gb()`'s card-wide "GB" convention and stays (the tooltip explains the log's figure,
which is a GiB sum). Pinned by a new page-logic test
`test_the_ram_tooltip_names_its_give_back_once_and_in_one_unit`, which renders the page three ways and slices
the RAM cell's tooltip out of the markup (htm strips `key`, so the anchor is the cell's `sw e-ram` swatch):
shrunk (full sentence, one GiB spelling), re-extended (sum named, no "Full size"), and no give-back (sum
silent) - and asserts no tooltip carries a `GB` spelling at all (verified: HEAD's file prints `96.0 GB` there,
the fixed one `96.0 GiB`). `REPORT-m5-monitor-context.md`'s quoted tooltip follows, with a parenthetical that
both figures are binary.

## Tests run (the plan's modules, one at a time, this checkout)

`serve.test_dashboard` 97 OK (96 + the new tooltip test; run after each of the four fixes, and the touched
test alone before and after) · `serve.test_server` 188 OK (final, after all four) ·
`tools/test_helper_dashboard.mjs` PASS (renders the Tiers card and Banners this branch touched).
Pre-fix checks ran from `git show HEAD:<file>` copies under `scratch/` (`hy4-check.mjs`, `mp-check.mjs`,
`tip-check.mjs`); no repository file was touched for them.

No change to `serve/qfn_engine.py` or `engines/qfn/serve/server.py`: all four fixes live in the shared
`serve/web/`, its tests and the report, so nothing was owed to `tools/saguaro/extract_qfn_engine.py`.
