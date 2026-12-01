# Fix report - S13 the console Monitor's fixed columns (review e4bd70e1..82884d3f, fixed on top)

Every finding from REVIEW-RESULT.md, what became of it, and where. Run after each step:
`PYTHONPATH=./scratch/pylibs /opt/llm/saguaro/.venv/bin/python tools/test_setup_dash.py` - **38 tests, OK**
(the 36 the review re-ran, plus the sweep and the clamp check); the golden compared green after every step, it
needed no re-pin. Nothing under `serve/` changed, so `serve/qfn_engine.py` stayed untouched and no re-extraction
was due. Render probes live in `scratch/probe_fix.py` (both tables 75..116, both clean, before-and-after kept).

## Commits

- `b86cec55c` - findings 1 + 2 and the test gap 6 (the two tables share one root cause, the review says fix and
  pin them together).
- `9b3cfb3e4` - finding 3 (the big digits).
- `1255efe89` - findings 4 + 5 (the clamps, the counters, the `h` shadow).
- `1205101c9` - finding 7's cheap nits in the CHANGELOG, the S13 report and docs/MONITOR.md.

## Finding by finding

### 1. HIGH - the Recent requests table truncated its own numbers (FIXED, b86cec55c)

Confirmed first (`scratch/probe_fix.py`): clean only at box >= 105 (wide) and 83 (narrow), exactly the review's
numbers - Rich measures a `width=w` column at `w` plus the 1-cell padding each side (`Table._measure_column`,
`_get_padding_width` with `pad_edge=False` sharing the edges), and under the table's natural width its
even-reduce shrinks the fixed cells and `overflow="ellipsis"` eats them. Fix: the table picks its column set down
a fit-ladder (`REQ_LAYOUTS` / `req_fit` = sum(RW) + 2n - 2): all eleven from 105 cells, without API and Prefill
from 83, without VRAM hit from 73, without Status from 61. What does not fit is given up whole - as it already
was at the old `wide >= 90` gate - so a number shows as digits or not at all, never as "103,3…". A 100-column
terminal (~95-cell box) now shows the nine-column set with every number whole, where it used to ellipsise five
columns. The `requests(m, width)` contract and its call from `fill()` are as before.

### 2. HIGH - the GPUs table clipped its numeric columns (FIXED, b86cec55c)

Confirmed: with my probe fixture the full set clips below 96, not the 95 the review's fixture first showed whole -
the flex name's share is the same math (`gpu_fit` = sum(GW) + 2n + 1, the +1 being the "GPU" header's room beyond
Rich's 2-cell flex minimum). `gpus()` takes a `width` now (default 120, and `fill()` passes `full` - the box had
no gate at all, the review's note), and gives up whole columns down `GPU_LAYOUTS`: all six from 96 cells, without
the Load bar from 74, without the PCIe link from 50. Only the name still flexes, unchanged. The Snapshot pins the
gpus section through `gpus(m, 96)` - the full set's own threshold, byte-identical to the pinned golden.

### 3. MEDIUM - the big digits showed a wrong number past 999.9 (FIXED, 9b3cfb3e4)

`rate` >= 1000 rendered five glyphs of "999.9". Now the speed takes the plan's k suffix: a `k` glyph joins
`DIGITS` (font8x8's, in the table's bit-0-left style) and the digits read `1.2k` (top `99.9k` - the field's top,
which reads as a top). The format keeps exactly one dot among four full glyphs, padded to five glyphs, so every
big-digit line is the same width it was - the card test renders 1,000 / 1,500 / 9.9M tok/s and pins the four
digit lines to the small reading's length; "1500.0 renders 999.9" (the review's probe) is now 1.5k.

### 4. LOW - dur clamped the hours digit but kept the real minutes/seconds (FIXED, 1255efe89)

`dur(101 h 00:47)` said "99:00:47", a clock face for hours it never had; it reads "99:59:59" now - the column's
top, honest like the TOK/S field's "999.9", still eight cells. `ago_s` past 999 h the same way: "999h 59m".
Under the top nothing changed (pinned: `dur(99 h 59 s)` still "99:00:59", `dur(3661)` "1:01:01",
`ago_s(3725)` "1h 2m"). The review's "100h +" alternative also fits eight cells but reads as prose in a
clock column; the top was the one listed first and it reads like the field maxing out.

### 5. LOW - NOW counters capped at 99 and speed() re-shadowed h (FIXED, 1255efe89)

123 queued read "Writing 99"; the counter field now reads "99+" past 99 (2+1 cells on a line that is alone and
wide-boxed anyway - every row below starts where it did, the grid test covers the rows not the counters line).
`speed()`'s VRAM-hit local is `hit_n` now, not `h` - `h` is the history dict from the top of the function, and
as the review says, one edit away from a trap.

### 6. TEST GAP - no test rendered the tables where they did not fit (FIXED, b86cec55c)

`FixedColumns.test_the_rich_tables_never_ellipsize_their_own_numbers`: both tables at 80 / 90 / 100 / 116 with
the smallest and the largest readings each way - no "…" anywhere in the renderings (the sweep's GPUs fixtures
carry no card names, so the only ellipsis left to find would be a clipped number or header), every surviving
column named whole in the header, the API and Load columns appearing exactly at the boxes `req_fit` /
`gpu_fit` say hold them, and the small/huge line lengths still matching. On the pre-fix code every width under
the gate fails it (it did, while developing: the old ellipses reappeared). Plus `test_the_clamps_read_their_top`
(findings 4-5) and the k assertions in the card test (finding 3).

### 7. NITs

- Report overstated "one cell narrower than its box at every width" - **fixed** (1205101c9): the S13 report now
  says what is true (from the 70-cell box up; under it the rows hold their fixed 49 / 60 cells, no wrap) and its
  `dur` / counter / GPU lines match the fixed behaviour; the CHANGELOG draft and docs/MONITOR.md gained the
  narrow-box ladder, the k past 999.9 and the "reads its top" wording, so the docs tell what the code does.
- `compact()` of a negative can reach 6 chars ("-99.9k") and `field()` would clip it - **not changed**: no
  negative token counts exist in practice (the review agrees), and `compact()` has no width budget to shorten
  against; teaching it the sign would move the pinned `"1000k"` five-cell edge the S13 report discloses, for a value that
  never arrives. Left as disclosed.
- The NOW rows' prio/meter/meta cells (2 / 10 / 12) sitting hard-coded beside `CW` - **not changed**: the review
  calls it correct (the grid test pins the NOW rows' own offsets), and replacing three literals means reworking
  the `vw = width - 37 - …` arithmetic around them for zero behaviour change - a tidy-up this review pass should
  not smuggle in. Noted for whoever names them.

## Behaviour worth knowing

- Recent requests at a 100-column terminal drops API and Prefill (whole, with the header agreeing) - the box
  could not hold eleven fixed cells; the GPUs box between 74 and 95 columns drops the Load bar. Which columns
  show depends on the box only, never on a value - which is what the ticket asked for.
- The sweep asserts "no ellipsis at all" for its own fixtures; with real GPU names the flex name column may
  still ellipsize (unchanged, and disclosed in the S13 report's open questions).
