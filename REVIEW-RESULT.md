# Review - S13 the console Monitor's fixed columns (e4bd70e1..82884d3f)

FIX-FIRST - the Conversations / NOW / Throughput-card work is right and well tested, but the two
Rich tables (Recent requests, GPUs) now ellipsize their own numbers at ordinary terminal
widths, a regression this change introduces, and their tests never render those widths.

All checks were run in this worktree; `PYTHONPATH=./scratch/pylibs
/opt/llm/saguaro/.venv/bin/python tools/test_setup_dash.py` -> **36 tests OK** (the report's claim
reproduced, golden compares green). Rich 15 / Textual 8.2.8 under the ignored `scratch/pylibs`.

## Findings by severity

### 1. HIGH - the Recent requests table truncates its own numbers at almost every width under ~105
tools/setup_dash.py:692-693 (`RW`), :702-707 (`add_column(..., width=RW[col], overflow="ellipsis")`
over `Table(..., expand=True, padding=(0, 1), pad_edge=False)`), :703 (`wide = width >= 90`).
The fixed cells sum 85, but Rich measures a `width=w` column as `w + 2` for the horizontal
padding, so the wide layout's natural width is ~105 (the narrow one ~83). When the box is
narrower, Rich's fallback in `_calculate_column_widths` ("last resort, reduce columns evenly",
rich/table.py ~:565-570) shrinks the fixed columns and `overflow="ellipsis"` eats the cells the
code just padded to full width. Rendered probes (scratch/probe_rows.py, scratch/probe_edges.py):
- box 90: `'16:59:…'`, `'103,3…'`, `'Reu…'`, `'2…'`, `'VRAM …'` - even the Time column truncates;
- box 95 and 100 (a 100-column terminal gives the box ~95): Prompt `'103,3…'`, Prefill `'2…'`,
  Decode `'29…'`;
- box 75 and 80 - the 80-column fold rule the plan orders kept: `'16:59:…'`, `'Reus…'`, `'29…'`.
Clean only at box >= 104 (wide) or 82-89 (narrow). The base commit renders the same fixture clean
at every width 75..116 (scratch/setup_dash_old.py + scratch/probe_old.py), so this is introduced
by this change; the `wide >= 90` threshold predates the fixed widths and was not raised. Columns
no longer move when values change (the grid test passes), but which numbers show as "…" moves
when the terminal width changes - what the ticket was about, in a different guise.

### 2. HIGH - the GPUs table clips its numeric columns at boxes under ~95
tools/setup_dash.py:588 (`GW`), :603-607. Fixed cells 83 + 2 padding a column leave the flex
name column (ratio=1) nothing once the box shrinks, and the same even-reduce then clips the
numbers themselves: box 90 renders `'15.7 /    16…'`, `'71 /     …'`, `'58…'`; box 80 worse
(`'1.7 …'`). Base code was clean from box 90 up. The re-pinned golden at 96
(tools/goldens/dashboard-mangonel.txt, "gpus" section) is the *first* width where the numbers are
whole, so it hides this; the report's open question mentions only the name ellipsis under ~105
columns, not number clipping. The GPUs box gets no width gate at all (setup_dash.py:919).

Both share one root cause: the width tables are honoured only above the (padding-included)
natural width, and neither table's threshold was raised to match. Fix: gate `wide` on
sum(RW)+2-a-column (or drop per-column padding / shrink the cells), gate the GPUs numbers the
same way, and pin it in the test (see 6).

### 3. MEDIUM - the Throughput big digits show a wrong number, not a suffix, past 999.9
tools/setup_dash.py:299-300: any rate >= 1000 renders the five glyphs "999.9". `rate` is the
engine's total across chats when several write (setup_dash.py:289), so a fast small model with
12 chats really can read 1,200 tok/s - the headline number then lies by hundreds instead of
taking the k-suffix shortening the plan orders (font8x8 has no "k" glyph; DIGITS space added at
:39, but no k). Verified: rate 1500.0 renders "999.9".

### 4. LOW - `dur` clamps the hours digit but keeps the real minutes/seconds
tools/setup_dash.py:120-121: dur(101 h 00:47) -> "99:00:47" - an off-by-hours reading in the NOW
TIME column and requests' Took; `ago_s` (:128) same shape ("999h Xm" past 999 h). Width holds
(8 cells) as the plan allows shortening, but "99:59:59" (or "100h +") would be honest; today it
looks like a real clock.

### 5. LOW - NOW counters silently cap at 99 and `speed()` re-shadows `h`
tools/setup_dash.py:350: 123 queued reads "Writing 99" (disclosed in the report's counters line).
tools/setup_dash.py:329 rebinds `h` - the history dict from :285 - to the VRAM-hit number; no
later use of either, so no bug today, but the name collision is a trap one edit away.

### 6. TEST GAP - the tests that "exercise" the Rich tables never render a width where they fit
tools/test_setup_dash.py:331-332 renders requests only at 116, :338 renders GPUs at the default
120, and both only assert the two readings' line *lengths* match - ellipsised columns would pass
the same assertion (finding 1 truncates at 90-103 where real monitors are, e.g. a 100-column
terminal). Boxes renders requests at 116 (:135) and GPUs at 120 (:127); the Snapshot pins GPUs at
96 (:687), the narrowest whole-numbers width. Add a render at 80/90/100/116 asserting no "…"
inside the numeric cells (and no truncated header words) and both HIGH findings would have
surfaced. The Conversations / NOW / card tests are genuinely strong (80/120/200, every state
word, every priority with dot and dash, tiny and longest values per column, header-vs-row grid
offsets on style-stripped lines).

### 7. NITs
- Report overstates: "a full NOW row is one cell narrower than its box at every width" - true
  only from box 70 up; at 49-59 and 60-69 the rows hold fixed 49 / 60 cells (verified, no wrap,
  so benign); the thresholds move meta/meter to 49/60 from 44/55, dropping "136/32.0k" from NOW
  on ~100-column terminals (visible in the re-pinned golden's "now" section) - disclosed.
- compact() of a negative can reach 6 chars ("-99.9k") and `field()` would clip it to "-99..."
  (setup_dash.py:99-112, :233-234) - no negative token counts exist in practice; compact's
  "1000k" (999,999) fills the 5-cell field exactly, as the report says.
- The NOW rows' prio/meter/meta cells (2/10/12) are hard-coded magic beside CW
  (setup_dash.py:380-391), unlike the Conversations grid's all-CW layout; correct, but the "one
  width table" claim is partial for NOW.

## Brief checklist - verified
- Correctness of the core: one CW table (setup_dash.py:142-143) drives both the convs header
  (:446-448) and `_conv_row` (:417-426) - header/row offsets and the box-1 fold verified at 74
  cells on an 80 render; "Tool call" at 9 fixes the reported shift; the words column is the only
  flex and is padded (:420).
- Behaviour with the feature OFF / byte-identical paths: no flag exists; `git diff --name-only`
  shows exactly CHANGELOG.md, REPORT, docs/MONITOR.md, tools/setup_dash.py, tools/test_setup_dash.py,
  tools/goldens/dashboard-mangonel.txt - nothing under serve/, so no serve path changes at all
  (the check is vacuous rather than passed by the code itself).
- Locks / threads / stdout: no lock appears anywhere in setup_dash.py; the one-second poll thread
  (:859-868) and draw()/put() (:870-934) are untouched by the diff; no print() in the file and no
  new stdout writes, so no line interleaving risk.
- Generated file: serve/qfn_engine.py untouched (zero serve/ files in the diff), so no
  extract_qfn_engine.py run was needed and none was faked; no generated file hand-edited.
- Tests really exercise the change: FixedColumns (:201-339) asserts the grid on stripped text and
  the card's min/max line-length equality; 36/36 OK including the re-pinned golden; the plan's
  `grep -rn setup_dash tests/ serve/` finds no serve test (only a docstring in
  tools/saguaro_top/main.py), matching the report. Gap: finding 6.
- Paths / secrets: no paths outside the repo and no secrets anywhere in the diff.
- Commits: four, matching the plan's steps; no Co-Authored-By / Claude-Session / Assisted-by
  trailers; CHANGELOG 1.2.5 draft and docs/MONITOR.md match the behaviour.

## Verdict
FIX-FIRST: raise the two tables' thresholds (or their padding/cell budgets) so the fixed cells
are only drawn when the box can hold them, add the width sweep test from finding 6, and fix the
big-digits clamp (finding 3) while in there. The Conversations/NOW/card half of the change is
mergeable as-is.
