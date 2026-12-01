# Review - S13 the console Monitor's fixed columns (e4bd70e1..1054d1dcd, full range incl. the review-fix round)

MERGE-WITH-NITS - both HIGH findings of the first round are genuinely fixed (fit-ladders that give up
whole columns, pinned by the 80/90/100/116 sweep), the k-suffix and the honest clamps landed, and
38/38 tests pass; what is left is one narrow rounding band that can still put a "…" in a number
cell, plus small honesty/consistency nits, none worth blocking the merge.

All checks were run in this worktree; `PYTHONPATH=./scratch/pylibs
/opt/llm/saguaro/.venv/bin/python tools/test_setup_dash.py` -> **38 tests OK** (the report's claim
reproduced, golden compares green). Rich 15 / Textual 8.2.8 under the ignored `scratch/pylibs`.
The first run showed one failure, `test_only_maya_s_tabs_and_starting_maya_before_it_runs`
(tools/test_setup_dash.py:636-663) - a timing race in the serve-screen test (the stand-in server
read "Ready" before the 0.2 s pause asserted "Starting Saguaro"); it exercises code this diff does
not touch, and the full module was green on an immediate re-run. Pre-existing flake, not S13.

## Findings by severity

### 1. LOW - gbfix's GB band 999.95..1000 GB renders "1000.0 GB" and field() clips it to "1000.0 …"
tools/setup_dash.py:251-255: `f"{g:.1f} GB" if g < 1000 else ...` - a value whose GB figure *rounds*
to 1000.0 (bytes/2^30 in [999.95, 1000), a ~52 MB window near a TB of K/V) is 9 cells in an 8-cell
CACHE field, and `field()` (setup_dash.py:240-241) clips it with an ellipsis: verified
`D.gbfix(999.96 * 2**30)` -> `"1000.0 …"`. That is the exact class of cell the fix round removed
elsewhere - a number showing as "…". The TB branch below it already guards this shape
(`min(g / 1024, 999.9)`, :255); the GB branch needs the same (`min(g, 999.949...)` or testing
`g < 999.95`). None of the sweep/grid fixtures lands in the band (the tests use exact 999 * 2^30
and TB-scale values), so the tests miss it; one assert would pin it.

### 2. NIT - the big digits' empty state is 3 cells wider than any reading, so "tok/s" slides there
tools/setup_dash.py:306-309: `dg = "-"` pads to `"    -"` = five 4-cell glyphs = 20 cells, while
every real reading carries the dot's single cell and totals 17 (`big` :201-210, "." keeps one
column): verified the card's line 1 at 28 cells with rate=None vs 25 at 52.1 tok/s. It is far
better than the base commit's 4-vs-17 shift and only occurs before any request has a decode speed,
but the report (:22 "never moves whatever the speed is") and CHANGELOG overstate: the card test
(tests/test_setup_dash.py `test_the_card_lines_hold_their_length`) compares non-None readings only,
so the empty state is unpinned. `big(" -")`-style 17-cell blank (or "-" as two glyphs) would close
it.

### 3. NIT - the card's 2-cell chats counter ellipsizes past 99 where the NOW counters read "99+"
tools/setup_dash.py:313 and :320 (`nfix(chats, 2)` / `nfix(reading_n, 2)`): 100 concurrent chats
read `"1… chats"` (`clip` at :236-237) - verified - while the review round made the NOW counters
honest ("99+", :361-363) for exactly this reason. Theoretical value (100 simultaneous writers),
but the two counters now disagree about what past-99 means.

### 4. NIT - both fit-ladders bottom out without a floor; under the last rung the even-reduce returns
tools/setup_dash.py:746 (`requests`) and :627 (`gpus`): `next(..., REQ_LAYOUTS[-1] /
GPU_LAYOUTS[-1])` still draws the smallest fixed set when the box cannot hold even that - at a
40-cell render the last rung's own columns clip again ("Re…", "Dec…"; verified at 40 and 55 cells).
Unreachable on the real screen (the 80-column fold gives these boxes `full` = width-5 >= 75 > 61 /
50), so benign today; a `width < 61` / `< 50` "table too narrow" line would make the guarantee total.

### 5. NIT - the big digits parse the rate with `float()` where every other number goes through `num()`
tools/setup_dash.py:306 (`float(rate)`): the review round hardened the KPI against a fact arriving
as text via `num` (:339-340) and `nfix`/`r5` (:305) tolerate a string too, but a text rate would
raise here and drop the whole card behind the draw() banner (:930-936) instead of blanking. `rate`
comes from numeric fields today - consistency note only.

### 6. Carried, disclosed and accepted (no action asked)
- `compact()` of a negative can reach 6 cells ("-99.9k") and `field()` would clip it
  (setup_dash.py:100-113, :240-241) - no negative counts exist; the FIX-REPORT explains the stay.
- NOW's prio/meter/meta cells (2/10/12) stay literals beside `CW` (setup_dash.py:393-404); correct
  and grid-pinned, the "one width table" claim is partial for NOW.
- The NOW meta column needs a 49-cell box: the 96-column golden's "now" section lost "136/32.0k"
  (threshold 44 -> 49, setup_dash.py:389) - the trade the report discloses as its open question.

## Previous round's findings - verified fixed
- HIGH 1/2 (the Rich tables ellipsizing their own numbers): `REQ_LAYOUTS`/`req_fit` (105/83/73/61,
  setup_dash.py:729-737) and `GPU_LAYOUTS`/`gpu_fit` (96/74/50, :605-611) give up whole columns;
  `fill()` now passes `full` to `gpus` (:962). `test_the_rich_tables_never_ellipsize_their_own_numbers`
  renders 80/90/100/116 with smallest+huge readings, asserts no "…" anywhere, surviving headers
  whole, and API/Load appearing exactly at the ladders' rungs - it fails on the pre-fix code, so it
  really pins the fix. I re-probed 80/90/100/116: clean.
- MEDIUM 3 (the lying 999.9 clamp): k glyph in `DIGITS` (:41), `1.2k` past 999.9 (top 99.9k,
  :307-308), pinned by the card test's 1,000/1,500/9.9M renders.
- LOW 4/5: `dur` reads "99:59:59" and `ago_s` "999h 59m" at their tops (:123, :135) with the honest
  readings pinned under the top; the NOW counters read "99+" (:361-363); `speed()`'s VRAM-hit local
  is `hit_n`, the `h` shadow is gone (:339).
- The report-overstatement nit is corrected in the S13 report (the 49/60-cell NOW rungs now stated).

## Brief checklist - verified
- Correctness of the core: `CW` (setup_dash.py:149-150) drives both the convs header (:459-461) and
  `_conv_row` (:430-439) - same cells, same separators; row = 73+vw = box-1 with
  `vw = width - CW_FIXED - 1` (:457); "Tool call" at 9 kills the reported shift; words are the only
  flex and are `ljust`-filled (:433). NOW rows: the same slots, meta counts its full 12 (:388, :403),
  full row = box-1 from the 70-cell box up (arithmetic verified: 60+vw, vw = width-61, :393).
- Behaviour with the feature OFF / byte-identical paths: no flag exists; `git diff --name-only`
  shows only CHANGELOG.md, FIX-REPORT.md, REPORT-s13-dash-fixed-columns.md, REVIEW-RESULT.md,
  docs/MONITOR.md, tools/setup_dash.py, tools/test_setup_dash.py,
  tools/goldens/dashboard-mangonel.txt - zero files under serve/, so every server/web path is
  untouched.
- Locks / threads / stdout: no lock anywhere in setup_dash.py (nothing to nest); the poll thread
  (:902-911) and draw()/put() (:913-977) are untouched by the diff; no print() and no new stdout
  writes, so no interleaving risk.
- Generated file: serve/qfn_engine.py untouched (zero serve/ files in the range), so no
  extract_qfn_engine.py run was due and none was faked; no generated file hand-edited.
- Tests really exercise the change: `FixedColumns` asserts the header-vs-row grid at style-stripped
  offsets on `CW` itself, the clamps, the k glyph in `DIGITS`, the ladders via `req_fit`/`gpu_fit` -
  all would fail pre-S13; the golden re-pinned; 38/38 OK (modulo the unrelated flake above).
- Paths / secrets: no paths outside the repo in code; docs only mention `scratch/pylibs` and the
  venv's python as how the tests ran; no secrets anywhere in the diff.
- Commits: 10 in range, one per review step (2 code + k + docs + report, then this round's),
  house-style messages, no Co-Authored-By / Claude-Session / Assisted-by trailers.

## Verdict
MERGE-WITH-NITS: fix the gbfix rounding band (finding 1, one-line `min` plus one assert) when next
in there; the rest are notes. The fix round resolved both HIGH findings and the MEDIUM exactly as
asked, and pinned each with a test that fails on the old code.
