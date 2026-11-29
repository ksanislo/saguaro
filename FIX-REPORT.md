# Fix report - REVIEW-RESULT.md (round 3) against the M5 branch (PROPOSAL 6/7, ADDENDUM 6/7)

The round-3 review: one FIX-FIRST finding and two nits - all three fixed, one commit each, the behavioural one
verified by running the pre-fix file as well as the fixed. Fix range `f2743f44e..2a556279f` (69b74f0c5,
26f2f201f, 2a556279f); the round-2 report is history, `78989b149`.

## Finding 1 (FIX) - the Pinned RAM cell claims a give-back that never happened on Inkling 2 - fixed (69b74f0c5)

`serve/web/monitor.js`: the current / full contrast is gated on `engine_kind === "qfn"` (one `ramPair` in the
cell's rule). The review's engine gate, not the `gave > 0` gate, for its stated reason: QFN's other relief route
(`layer.cpp:1129`) shrinks tiers with no line to sum, so a sum gate can hide a real shrink; the engine gate is
exact, because the pair is only two views of one tier where the INFO figure *is* the tier (QFN's `generate.cpp`
INFO and STAT), no other engine reports an INFO `ram_gb` at all, and Inkling 2's pair is structurally apart
(server.py's `ik2_log_facts` whole pinned set against `ik2_stat`'s that minus the VRAM cache - the 14.7 against
4.7 its own `test_server.py:3416/:3424` pin). The give-back sentence needs no second gate: its line is QFN's own
and `ExpertRamGaveback.poll` returns 0.0 for drivers without `log_path`/`log_start`, which is every ik2 run's.

Verified by running both files through one render (scratch script after `ram-check.mjs`, over `serve/web` and a
copy of `f2743f44e`'s `monitor.js` in `scratch/w-r3/pre|post`): pre-fix the offload page's cell reads
`160 · 4.7 / 14.7 GB` with "Full size 14.7 GiB at the start.", and with every expert in VRAM `0 · 0.0 / 14.7 GB`
with the same sentence - a claimed 14.7 GiB give-back on a tier holding nothing; the fixed file shows `4.7 GB`
and `0.0 GB` with no "Full size" and no other change, and QFN's cell is untouched (`71.2 / 96.0 GB`, the full
give-back sentence).

The test: `test_the_ram_tooltip_names_its_give_back_once_and_in_one_unit` (the review's second option) now
renders a fourth page - the ik2 INFO (`ram_gb 14.7`, `cache_gb 10.0`) with the STAT its `ik2_stat` derives
(`vram_gb 10.0`, `ram_gb 4.7`) - and pins the cell to one figure three ways: the legend cell's GB text is
`4.7 GB`, its tooltip carries no "Full size", and the page has no `4.7 / 14.7` anywhere; the QFN page now also
pins its pair text `71.2 / 96.0 GB` (the extraction regex was widened from the title to the whole cell, the
round-2 assertions keep working on `[0]`). Pre-fix that test fails (the cell text is the pair, verified over the
`pre` copy), after it passes. `REPORT-m5-monitor-context.md` follows in the same commit: the ADDENDUM bullet
says the contrast is on QFN, and the open-question line now states the gate and why the ik2 pair can never
contrast.

## Finding 2 (NIT) - the two-card row shows an empty column when one card is absent - fixed (26f2f201f)

`serve/web/monitor.css`: `.row2 > :only-child { grid-column: 1 / -1; }` - the review's rule - so the lone
Context card spans the row when the engine reports no expert tiers (dense: no STAT; the ik2 drafts-only STAT
this branch renders at `test_dashboard.py:2117`; hy4 `experts=0`), while two cards keep the 1fr/1fr pair. The
review's parenthetical asked for the same rule at the 1020px fold; it is deliberately not repeated there:
`.row2` itself sits outside the media query, so the new rule already applies at the fold, where one column makes
the span what auto-placement gives anyway - a duplicate would be a rule with no effect, the kind round-2
finding 2 flagged. The reverse case (no `max_context`, the review calls it theoretical) needs nothing: the lone
Experts card auto-places in the first track, and the half-width complaint was the Context card's. No test reads
the stylesheet and no render asserts CSS, so there was nothing to pin; the page-logic renders keep passing.

## Finding 3 (NIT) - the task report trails the branch it describes - fixed (2a556279f)

`REPORT-m5-monitor-context.md`: the tests-run table's final row reads `serve.test_dashboard` (97) with the note
that that is 94 plus the three page-logic tests the fix rounds added (the review's count, verified here), and
the "Tests updated and added" bullet names all four new `serve/test_dashboard.py` tests with what each pins -
`test_memory_pressure_gets_a_banner` (plus its parking-off half, true since b5ad3278c),
`test_the_context_card_is_a_headline_a_bar_a_legend_and_a_disclosure`,
`test_tier_advice_never_prints_without_the_experts_card` (with the round-2 hy4 page) and
`test_the_ram_tooltip_names_its_give_back_once_and_in_one_unit` (with this round's ik2 pair) - as the plan
asks of the report, rather than leaving them to this file alone.

## Tests run (the plan's modules, one at a time, this checkout)

`serve.test_dashboard` 97 OK (after finding 1 and at the tip; the touched test alone first, and the extended
test over the pre-fix file in `scratch/` as described above) · `serve.test_server` 188 OK ·
`tools/test_helper_dashboard.mjs` PASS (it renders the Tiers card and Banners the finding touched). One note:
run as `python -m serve.test_server` that module reports "Ran 185" - the same gap reproduces at the branch base
`f7339a90c` (185 that way, 188 as `python -m unittest serve.test_server`, checked in a scratch worktree), so it
is a pre-existing quirk of loading that module as `__main__`, not this branch's; the review's 188 is the
`unittest` form, which is what is quoted here.

No change to `serve/qfn_engine.py` or `engines/qfn/serve/server.py`: all three fixes live in `serve/web/`, its
test and the report, so nothing was owed to `tools/saguaro/extract_qfn_engine.py`.
