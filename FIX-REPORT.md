# Fix report - REVIEW-RESULT.md against the M5 branch (PROPOSAL 6/7, ADDENDUM 6/7)

All six findings fixed, one per commit; every fix verified by failing before and passing after where the fix is
behavioural (findings 2, 3 and 6 carry the tests, and findings 3 and 6 were re-run against the pre-fix file).
Range `3432804c2..b645d9dc3`.

## Finding 1 (FIX) - grey legend swatches on both cards - fixed (87c94899e)

`serve/web/monitor.css`: each of the seven `.c-*` colours and the three `.e-*` colours now also names its
`.sw.x` form (`.c-vram, .sw.c-vram { ... }`, and likewise for `.c-ram/.c-parked/.c-free/.c-reused/.c-fresh/
.c-written` and `.e-vram/.e-ram/.e-ssd`) - the review's first option, the pattern `.sw.c-free`'s ring already
used. `(0,2,0)` beats the base `.sw` rule in the legend block, so `<i class="sw c-vram">` (ctxCell) and
`<i class="sw e-vram">` (ecell) get the PROPOSAL 2.7 colours on every engine and theme, and the free swatch's
`background: transparent` applies again under its ring. The bars' bare `<i class="c-vram">` segments still take
the plain class, and the GPU map's `--gm-c` swatches are untouched (`.gpumap .sw` never carried these classes).
Chosen over moving the colour rules after `.sw` to keep each card's colours in its own section of the file.
The node renders cannot see the cascade, so this one is pinned by markup only (finding 2's test asserts the
`sw c-*` classes are exactly what the CSS colours); the colour itself remains an eyeball item, as the report's
open questions say.

## Finding 2 (NIT) - ContextCard unpinned - fixed (b645d9dc3)

`serve/test_dashboard.py` (PageLogic): `test_the_context_card_is_a_headline_a_bar_a_legend_and_a_disclosure`
renders the real page over `ref/metrics-mangonel.json` and slices the Context section out, pinning: the sub
("limit 8 × 1M positions"), the headline ("1.62M / 8.39M tokens", 19.3%), the bar's four exact segment widths
and its full aria reading, the four fixed legend cells with their `sw c-vram/c-ram/c-parked/c-free` swatches,
counts and GB (300k/3.5, 1.32M/15.5, 2.22M/26.1 · 9 chats, 4.56M), and the closed `<details>` disclosure - its
two `<dl>` lines and nine turn-save rows (newest first, `main` among them). The fallback renders the same page
with `context: null`: sub "the newest of 2 answers being written", the headline against `engine.max_context`
(106k / 1.05M, 10.1%), the "VRAM window · 32K" marker at 3.125%, exactly the fresh/written/free segments (no
`c-vram` anywhere in the card), three legend cells, and the engine facts without the save table. The ages are
`Date.now()`-dependent and deliberately not pinned. Fails against the pre-M5 card, passes against the new one.

## Finding 3 (NIT) - unsynchronised give-back sum - fixed (a290fa3e4)

`serve/server.py` `ExpertRamGaveback`: `__init__` gains `self.lock = threading.Lock()` and `poll` runs its whole
body under it, so two `/metrics` readers (two tabs) polling the same window can no longer both add the same
lines - the review's point that the ConvCacheLog this copies needs no lock only because its snapshot state is
idempotent is written into the lock's comment, as is the reason a sum is not. The related edge is fixed with it:
`size < self.pos` (the log emptied mid-run) now restarts `self.gb` from the file's new content together with
`self.pos`, instead of re-reading the surviving give-back lines a second time. `serve/test_server.py`
`ExpertRamGiveback` feeds a rotated log between the sums and pins the figure is not doubled (14.0 before the
fix, 10.5 after - verified by running the test against the pre-fix `poll`); the replacement line carries a
longer number so the following "another start" really is a different offset. The lock itself is not testable
without threads racing on wall-clock timing, so it is not pinned.

## Finding 4 (NIT) - tooltip gated on the cell, printed at one decimal - fixed (2e9ed3bf2)

`serve/web/monitor.js` Tiers: the e-ram tooltip is built from two parts now - the full size (only while the cell
shows "current / full", where the contrast is what the sentence is for) and the give-back sum, named whenever
`gave > 0` whatever the cell shows (a tier re-extended to its full size keeps its history in
`tiers.ram_gaveback_gb`). The sum prints `fmt(gave, 2)`, matching the two decimals `metrics()` rounds to, so
the report's "4.25 GiB given back" can actually show. With both parts present the tooltip reads as before
("... over PCIe. Full size 96.0 GB at the start; 4.25 GiB given back to keep RAM free."); with only the sum it
reads "... over PCIe. 4.25 GiB given back to keep RAM free." No test pinned the old wording.

## Finding 5 (NIT) - dead leftovers - fixed (688efe160)

`serve/web/monitor.css`: `.lgrid--2` deleted (nothing uses it - the phone fold restyles `.lgrid` and
`.lgrid--3` directly in the 767px block) and `.sw--vram/.sw--ram/.sw--disk` deleted (unused since the rewrite;
`.sw--free` stays - the GPU map still uses it). `serve/web/monitor.js`: the unused `ago` import removed
(`agoShort` is what the saves table calls). `serve/test_dashboard.py`: `sysNone`'s stray indent space removed.

## Finding 6 (NIT) - tier advice without the Experts card - fixed (e46f48e58)

`serve/web/monitor.js`: the card's own null rule became the exported pure `hasExpertTiers(t, eng)` - a STAT is
required, and an Inkling 2 STAT carrying only its drafts' figures (no `vram_used`, no `ram_used`) reports no
tiers. `Tiers` calls it where its inline condition stood, and `Banners` gates `tierAdvice` on it, so the advice
can never print for a card that is not on the page. The word-only ik2-before-first-STAT branch is untouched
(`tierAdvice({})` says nothing anyway). Pinned by
`test_tier_advice_never_prints_without_the_experts_card`: the drafts-only STAT renders neither card nor advice
while the same STAT with `vram_used`/`ram_used` renders both - fails against the pre-fix monitor.js, passes
against the fixed one. The ds4 helper/failed/plain banner assertions (the advice that does have a card) still
pass unchanged.

## Tests run (the plan's modules, one at a time, this checkout)

`serve.test_server` 188 OK · `serve.test_dashboard` 96 OK (94 + the two new page-logic tests) ·
`serve.test_new_engines_ui` 38 OK (its `contextFacts` rows test exercises the monitor.js touched here) ·
`tools/test_helper_dashboard.mjs` PASS (renders the Tiers and Banners this branch touched).

No change to `serve/qfn_engine.py` or `engines/qfn/serve/server.py`: nothing here belongs to the extracted
engine, so no extraction was run.
