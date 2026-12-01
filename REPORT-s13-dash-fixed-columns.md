# S13 report - the console Monitor's table columns no longer shift (1.2.5)

## What changed

**tools/setup_dash.py** - every table the screen draws now builds its header and its rows from one width table,
each column fixed to the longest value it can ever hold; a value that could still grow takes a k/M suffix rather
than widening, and only the title column flexes:

- **One width table (`CW`, with `CW_FIXED`)**: STATE 9 ("Tool call"; "Thinking" was 8 - Ken's report), PRIORITY 8
  ("Normal" and its dot; `PRIO_W` now reads from `CW`), #ID 6 ("#12345" - five digits, was four), TURNS 5, CTX 5
  ("10.0M" - compact()'s widest), CACHE GB 8 ("999.9 GB", TB above), OUT 9 ("99.9M out"), TOK/S 5 ("999.9" or a k
  suffix), TIME 8 ("99:59:59"). The `convs` header is built from the same dict as `_conv_row`.
- **The flexing column is filled**: the conversation's words are clipped *and* padded to their cell, so nothing
  after them shifts as a title is typed; a narrow box shortens the words column and its header word (never a slot),
  and the 80-column fold rule holds (a full row is one cell narrower than the box).
- **Fixed number fields** (Ken's follow-up - "some of the numbers changing can alter the line length"): new
  `field()` / `nfix()` (fmt's commas until they leave the field, then compact()'s k/M - 9.9 -> 10.0 -> 100 -> 1,234
  never change a width) / `gbfix()` (GB to 999.9, TB above); `_rate` is a fixed 5-cell field (was 6 with a widening
  fallback); `dur` past 99 h reads its top "99:59:59" and `ago_s` past 999 h reads "999h 59m" (the review: the field's
  honest top, not a real clock's minutes), so the TIME column holds eight cells.
- **Throughput card**: the big font8x8 digits sit right-aligned in five glyphs (a blank digit glyph was added to
  `DIGITS`, and a k for speeds past 999.9 - the rate is the engine's total while several chats write, and twelve
  chats of a fast small model really can read 1,200) so the "tok/s" label never slides; the DECODE/PREFILL lines'
  chats / last / peak numbers and the
  Time/token, VRAM hit, Drafts kept and Requests KPIs all sit in `nfix`/`field` slots, so the second KPI column
  never moves when the first's digits change.
- **NOW rows**: the same 9-cell state slot, five-digit #ID with a separating space (a five-digit id used to collide
  with the words), the rate in 5 and the time in 8 fixed cells, the meta slot counting as its full 12 cells whatever
  it holds (`meta2` clip 14 -> 12), and the Writing/Reading/Queued counters in 2-cell fields, reading "99+" past 99
  (the review: never a silent count that is not the count). The
  columns now appear when the box can hold their fixed room: meta >= 49 cells, meter >= 60, words >= 70 (was
  44 / 55 / 70) - a full NOW row is one cell narrower than its box from the 70-cell box up (under it the rows hold
  their fixed 49 / 60 cells, no wrap; the review's nit about this sentence).
- **GPUs table** (`GW`): Load 20 (bar + share + " mean"), VRAM 18 ("999.9 / 1,024 GB"), Power 17
  ("1,000 / 1,000 W"), Temp 6, PCIe 22 ("Gen5 x16 · 99,999 MB/s", a k suffix past it) as fixed Rich `width=`
  columns with the numbers right-aligned; only the GPU name flexes (ratio + ellipsis). Rich measures a fixed column
  at its cell plus the 1-cell padding each side, so the whole set only draws whole from a 96-cell box - narrower
  boxes drop the Load bar (from 74) and then the PCIe link (`gpu_fit`) rather than clip a number (the review's
  HIGH finding 2).
- **Recent requests table** (`RW`): fixed widths for every column (P 2, Time 8, Status 10, API 9, Prompt 9,
  Reused 6, Prefill 9, Output 9, Decode 7, VRAM hit 8, Took 8) with `nfix` numbers and the status word cut to its
  cell - the whole set needs 105 cells with their padding, so narrower boxes give up API and Prefill (from 83),
  then VRAM hit (73) and Status (61) whole (`req_fit`, the review's HIGH finding 1) - the 80-column fold's
  ~75-cell box lands on the third rung, every number whole.
- Idle rows' "N out" figure now uses compact() too ("1.23k out" past 999), so the OUT column holds its nine cells.

**tools/test_setup_dash.py** - new `FixedColumns` class (the plan's test): every state word, every priority (dot,
plain, none) and the shortest and longest value per column rendered at 80 / 120 / 200 columns - every line is as
wide as the header, every separating cell is a space at the offset the width table names, and the right-aligned
header words end where the table says; the NOW rows get the same grid check; the Throughput card is rendered with
the smallest and the largest values and every line comes back the same length; the GPUs and requests tables render
identically wide with tiny and huge readings. The asserts that had pinned the shifting layout follow the padded
fields ("Thinking  Normal   #11", "14.0 /    16 GB", "88 /    180 W", "prefill   383", "Read ./PLAN-…" at 76 cells,
…).

**tools/goldens/dashboard-mangonel.txt** - re-pinned with `SAGUARO_SNAPSHOT=1` (throughput, now, conversations and
gpus sections; context and experts unchanged).

**CHANGELOG.md, docs/MONITOR.md** - a 1.2.5 draft entry and the MONITOR section's wording (per the S12 house way).

## Files

tools/setup_dash.py, tools/test_setup_dash.py, tools/goldens/dashboard-mangonel.txt, CHANGELOG.md,
docs/MONITOR.md, this report.

## Tests run

The venv has no Textual/rich, so both were installed into the ignored `scratch/pylibs/`
(`pip install --no-cache-dir --target ./scratch/pylibs rich textual` -> rich 15.0.0, textual 8.2.8) and run as
`PYTHONPATH=./scratch/pylibs /opt/llm/saguaro/.venv/bin/python …`, one module at a time:

- `tools/test_setup_dash.py` - **38 tests, OK** (the 32 before plus the 6 `FixedColumns` tests - the review added
  the tables' width sweep and the clamp check; the golden re-pinned once at the S13 commit and comparing green
  ever since, including unchanged through the review fixes). Baseline before any change: 32 OK.
- `tools/test_setup_tui.py` - **25 tests, OK** (it hosts the same Dashboard).
- `grep -rn setup_dash tests/ serve/` found no serve test covering the terminal dashboard (the plan's grep): the
  web `monitor.js` is not touched and has no python test for it.

## Open questions / judgement calls

- **NOW columns at mid widths**: a fixed meta slot needs its full room, so the column (and the meter's threshold)
  moved up (49 / 60 vs 44 / 55 cells): on a ~100-130-column terminal, where NOW sits in a half-width box, the meta
  and progress-meter columns now appear from 107 / 132 columns instead of 97 / 118. The alternative was a
  per-row-shifting meta column - the bug itself.
- **GPU names ellipsize in boxes under ~105 columns** (the 96-column golden shows `0 …`): the fixed number columns
  take their room and only the name flexes, as the plan orders. Below 96 cells the Load bar is dropped (then PCIe),
  so the numbers stay whole and the name gets back room; the 120-column box shows the names whole. The review's HIGH
  finding 2 was that a box under 96 *clipped the numbers* - now it gives up whole columns instead, pinned by the
  sweep test.
- **On exactly 80 columns the conversation column is one cell** (the fixed columns need 73 cells + separators):
  rows still fold whole rather than wrap; the header word is cut to its cell there.
- `compact()` says "1000k" for 999,999 (five cells, fits the field - cosmetic).
- The System strip tiles and the totals strip keep their old flow: the tiles are equal-ratio cells that never move
  (their numbers change inside a tile with nothing after them) and the totals line is prose with nothing to its
  right - outside the plan's named list. Say the word and they get fixed fields too.
- Nothing in `serve/` (and no generated file, engine, lock or thread) was touched; `serve/qfn_engine.py` untouched,
  no re-extraction needed.
