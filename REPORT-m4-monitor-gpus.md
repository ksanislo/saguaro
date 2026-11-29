# M4 - Monitor: GPUs as one table, the six-tile System strip, the header model line (REPORT)

Saguaro 1.2.5, branch `saguaro/q1-m4-monitor-gpus` on M3's branch. Scope per PLAN: PROPOSAL's change list
item "5 - GPUs" (the plan's Change 6) - the GPU table with memory bar, used GB, load, power, temperature,
PCIe in, totals row, card-heading model and tooltip split age - and item "8 - Hardware becomes the System
strip" (the plan's Change 8) - six tiles with sparklines plus the static model line in the header - with
ADDENDUM 8 (Apple unified memory, AMD and Pascal rows: missing values show "–" with the same geometry,
tested with a payload where those fields are absent). No servers started, no GPUs touched, no sub-agents
used, `serve/qfn_engine.py` untouched. Matched against `ref/mockup.html` rule for rule and the real
`ref/metrics-mangonel.json`; the design was verified by rendering the real page in Node, not by eye over
`ref/shot-*.png` (see Open questions).

## What changed

### The GPU table (commit 1)

`serve/web/monitor.js` (`GpuMap` rewritten; new pure `gpuModelsLine`, `gpuAdvice`, internal `gpuLinkLine`,
`gpuLayers`, `heat`), `serve/web/monitor.css` (`.gtab/.ghead/.grow/.gbar/.cellm/.mini`).

- **One grid, fixed tracks**: `.ghead/.grow` are `92px | minmax(120px,1fr) | 92 | 78 | 78 | 58 | 92` - GPU |
  Memory | Used GB | Load | Power | Temp | PCIe in - under a header row of uppercase labels; rows are
  nothing but numbers, so no live value moves a column. The card is `GPUs` with the legend above the grid
  and focus-highlining (`.gtab[data-focus]`) unchanged; opening a row still shows the parts with their
  sentences.
- **The per-card readings each got their column**: Memory is the stacked bar (the old big GPU bar, same
  segments, the hatched pool-lending sub-segment); Used GB is `15.7 / 16`; Load and Power are the number
  over a 44px mini meter (`.cellm`/`.mini`, no words - the meter says what "load"/"W" used to); Temp is
  `58 °C` coloured through `heat()` (`.is-warm` at 80+); PCIe in is `2 MB/s` via `mbps()`.
- **A totals row "All"** takes over what the hardware cards' GPU tiles said: used/total summed, Load the
  mean of the cards, Power all cards together over the summed limit (`233 / 280 W`), Temp the hottest card
  (tooltip "hottest card"), PCIe in summed - each taking the server's `gpu_*` aggregate when it exists and
  falling back to the per-card rows when it does not.
- **The card heading carries the model**: `gpuModelsLine` gives "4 × Tesla T4" (or "Apple M4 + RX 9070 XT +
  Tesla P4" when the cards differ) and the card sub reads `4 × Tesla T4 · PCIe Gen3 x16`; a row carries its
  own card name only when the names differ, and the expert-layer split went to a quiet `L 0–10` under the
  GPU number instead of a per-card section.
- **Split age and notes moved into tooltips**: the row's `title` is the split age ("split as of 11 s ago" /
  "split as measured at the start"); the pool-lending note sits on the hatched segment itself ("Reading a
  prompt: the pool lends it up to 1.0 GB (hatched)"). The restart advice is `gpuAdvice` (pure) rendered as
  an info Banner in `Banners` - it stopped being a sentence under the rows.
- **ADDENDUM 8**: a reading a card does not have is a "–" in the same slot - muted text in the plain cells,
  a plain dash with the mini meter left empty under Load/Power - so an Apple/AMD/Pascal page keeps its
  geometry exactly (pinned by the test: 3 rows × 2 meters, 3 openable rows, one totals row, the link named
  once).
- **Phone width**: the row re-wraps to two lines - id · used GB · temp · PCIe on line 1, the bar on line 2
  - with Load and Power hidden; the grid never reflows at desktop width.
- The old `.gpustat`, `.gpurow__line` and `.gputip` rules went with the per-GPU stat rows.

### The System strip and the header model line (commit 2)

`serve/web/monitor.js` (`Hardware` → `System`, new pure `monitorModelLine`, `cpuName`), `serve/web/monitor.css`
(`.sys/.sys__tile/.tval/.mon__model`).

- **Six fixed tiles**: GPU load, GPU power, PCIe to GPUs, CPU, RAM, Disk read - a label, a value with its
  unit in a fixed slot and the 24px sparkline, `repeat(6, minmax(0,1fr))`, 3 across below 1020px and 2 on
  a phone; one unit and one precision a tile (load and CPU % 0 dp, GB 1 dp, MB/s via `mbps()`).
- **The sub lines became tooltips**: "mean of 4 cards", "PCIe Gen3 x16 on every card", "Xeon E5-2660 v2 ·
  20 cores · 40 threads", "71.7 GB pinned for experts", "write 0.5 MB/s". **VRAM and GPU temperature tiles
  are gone** - the GPU table shows both per card and in its All row.
- **The static model line**: the header under `Monitor` says `Qwen3.8 Flash Next · UD-Q4_K_XL ·
  4 × Tesla T4 · Saguaro 1.2.4-pre` (`monitorModelLine`, pure: name in a `<b>`, then quant · GPUs ·
  Saguaro version); before the first /metrics the line renders empty but keeps its height, so the header
  never jumps. The subtitle "The model, its experts and this machine, live." is gone.
- `gpuEach` (the per-GPU loop that built the old cards) and the `rate` import went with them.

### Page-logic test (commit 3)

`serve/test_dashboard.py` - `PageLogic.test_the_gpu_table_and_the_system_strip_are_fixed`: the pure helpers
(`gpuModelsLine`/`gpuAdvice`/`monitorModelLine`) and the real `MonitorPage` rendered in Node over
`ref/metrics-mangonel.json` plus three synthetic states - pins the card sub, header row, the `GPU 0 ·
L 0–10 · 15.7 / 16 · 40% · 71 W ("71 W of a 70 W limit") · 58 °C · 2 MB/s` row, the `All · 62.9 / 64 · 45%
· 233 / 280 W · 63 °C (hottest) · 293 MB/s` totals row and the split age in the row's title (8 mini meters,
no per-row name, no old subtitle, no `Hardware` heading); the ADDENDUM 8 page (Apple with no power,
temperature or PCIe; AMD reporting everything; Pascal with no PCIe; and no `gpu_*` aggregate at all) shows
exactly 3 muted "–" cells with the full geometry, mixed card names in the heading and rows, the 83 °C card
warm; the lending page puts "the pool lends it up to 1.0 GB (hatched)" on a 10%-wide `gbar__lent`; the held
page renders the advice as a `callout--info` Banner; the System strip is the six tiles with their tooltips
and no VRAM/temperature tile; the model line and its empty-but-reserved pre-metrics state. No pinned
strings of existing tests changed (nothing pinned the old card text - grepped).

## Files

`serve/web/monitor.js`, `serve/web/monitor.css`, `serve/test_dashboard.py`, this report. Commits: "the GPU
table (Monitor redesign 6)", "the six-tile System strip and the header's static model line (Monitor
redesign 8)", "the GPU table and the System strip get their page-logic test". `lib.js`: not touched -
`compact`/`agoShort`/`mbps`/`modelLabel` were exactly what the columns and tiles needed.
`tokens.css`/`components.css`: not touched - the table and tiles use existing `--st-*` tokens, in both
themes, at phone width. `serve/server.py`, `serve/qfn_engine.py`: not touched.

## Tests run (one module at a time) and results

| Module | When | Result |
|---|---|---|
| `serve.test_dashboard` (92) | baseline, before any edit | OK |
| `serve.test_server` (186) | baseline, before any edit | OK |
| `tools/test_helper_dashboard.mjs` (node) | baseline, before any edit | PASS |
| `serve.test_dashboard` (92) | after steps 1 and 2 | OK |
| `serve.test_server` (186) | after step 1 and final | OK |
| `tools/test_helper_dashboard.mjs` | after each step and final | PASS |
| `serve.test_dashboard` (93, with the new test) | final | OK |
| `serve.test_right_now` (7), `serve.test_read_heartbeat` (19), `serve.test_new_engines_ui` (38), `serve.test_conversations` (14) | final, neighbours touched for safety | OK |

Rendering verified in Node (scratch, then pinned by the new test): over the mangonel payload the GPUs card
reads `4 × Tesla T4 · PCIe Gen3 x16` with rows `GPU 0 · L 0–10 · 15.7 / 16 · 40% · 71 W · 58 °C · 2 MB/s`
and `All · 62.9 / 64 · 45% · 233 / 280 W · 63 °C · 293 MB/s`; the header reads `Qwen3.8 Flash Next ·
UD-Q4_K_XL · 4 × Tesla T4 · Saguaro 1.2.4-pre`; the tiles read `GPU load 45 %`, `GPU power 233 / 280 W`,
`PCIe to GPUs 293 MB/s`, `CPU 46 %`, `RAM 165.3 / 252 GB`, `Disk read 3 MB/s` - matching the mockup's
text except the CPU tile's precision (Open questions), - and the synthetic Apple + AMD + Pascal page keeps every column's geometry with only dashes where
readings are absent.

## Open questions

- **CPU % precision**: the mockup's tile shows `45.7` with a decimal; PROPOSAL 2.3's rule (one unit and
  one precision a tile; load-type readings at 0 dp) was followed, so the tile shows `46`. If the mockup's
  decimal is wanted, it is one `fmt()` width in `System`.
- **`ref/shot-*.png` were not inspected by eye**: this session's model cannot view images, so the match was
  made against `ref/mockup.html` - the markup, classes and CSS values were copied rule for rule and the
  rendered text pinned by the test - not against the rendered screenshots. A visual pass by a human (or a
  later session with image input) is the one check this report cannot claim.
- **The "–" under Load and Power is not muted** (a plain dash over an empty mini meter, so the meter's
  track still shows the slot), while the plain cells use the muted dash - the same absence, two markups,
  matching how each cell is built; harmless, but worth one sweep if a token for "no reading" ever lands.
- **Aggregate fallback**: the All row prefers the server's `gpu_*` aggregates and falls back to summing /
  mean / max over the per-card rows; a server whose aggregates disagree with its rows shows the aggregates,
  as everywhere else on the page.
