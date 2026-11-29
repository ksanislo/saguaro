# CLI2 report - saguaro top: the sections (Saguaro 1.2.5)

## What changed

`tools/saguaro_top/view.py` was rebuilt from the CLI1 frame into the section screen the plan
asks for: the redesigned web Monitor (ref/PROPOSAL.md, ref/ADDENDUM.md) laid out on a terminal
grid and rendered from `/metrics` - header, Throughput, Now, Conversations, GPUs, Experts +
Context, system strip - with the whole-section drop order down to the 80x24 minimum. GPU memory
bars now split by part in the web `.gpumap` colours (added to `render.py`). A new render-test
module pins the screen in 36 golden text files and proves nothing jumps. No servers, no GPUs, no
`serve/qfn_engine.py` touched; everything validated offline against `ref/metrics-mangonel.json`
+ `ref/health-mangonel.json`.

### Sections (top to bottom)

- **Header** - `saguaro-top Saguaro <version>` + model · quant · `4 × Tesla T4` · `PCIe Gen3 x16`
  line, and a **fixed-width state pill** `[ Writing · 2  ]` / Reading / Paused / Idle / `down` -
  all exactly 17 cells, so the pill never nudges anything (Paused fires from
  `live.paused_for_priority` or a paused chat, per ADDENDUM #2).
- **Throughput** - `DECODE · TOK/S` / `PREFILL · TOK/S` labels with the units (the big figures
  carry no trailing text), one fixed sub-line each (`N chats · peak X · all chats Y` /
  `last X · peak Y`, peaks compact), a decode **and** a prefill braille history graph (block /
  ascii fallbacks) and the KPI strip (Time/token, VRAM hit, MTP kept, Requests).
- **Now** - the Writing / Reading / Queued counters, then **one row per active request**:
  state badge (writing/thinking/reading/paused), the H/N/L priority letter (ADDENDUM #1),
  `#conv`, first words, tok/s (a reading row shows its prefill rate), a 10-cell progress meter
  (generated/max, prompt_read/prompt_total while reading), compact `gen/max` and `m:ss`.
- **Conversations** - the web table as fixed columns: `STATE | P | #ID | CONVERSATION | TURNS |
  CTX | CACHE (vram+ram GB) | OUT | TOK/S | TIME`; active first, then idle by last-turn time,
  5 rows + `+N more idle`; an idle row shows its age in the Time column ("47m").
- **GPUs** - a header row, then one row per GPU: layers (`0-10`), the **memory bar by part**
  (largest-remainder cells coloured by the `.gpumap` part colours), `used/total GB`, load,
  power/cap, temp (danger red at >= 80 C), PCIe MB/s - `'-'` in the same slot when a kind lacks
  the figure (ADDENDUM #8, tested with a GPU kind whose util/power/temp/PCIe are null) - plus
  the `All` totals row.
- **Experts and Context** - one line each: `EXPERTS 67.9% VRAM <bar vram|ram> 61.2 tok/s ·
  12.1 ms/tok RAM · 0.0 tok/s SSD` and `CONTEXT 19.3% 1.62M/8.39M <bar vram|ram|parked|free>
  300k VRAM 1.32M RAM 2.22M parked ×9 4.56M free` (the free term appears only from width 88).
- **System strip** - CPU, RAM used/total GB, disk read/write MB/s, one quiet line.

### Small screens

Whole sections drop in a fixed order - **system strip, then Experts and Context, then
Conversations** - and only after that do the Now rows (then GPU rows) trim with a `+N more` line.
The 80x24 minimum keeps header, Throughput, Now and GPUs; the drop order and the 80x24 keep set
are pinned by tests. Chart and bar widths stretch with the terminal width only (never with
values).

### Nothing jumps

Every live figure sits in a fixed slot: compact 3-s.f. token counts padded to 5 cells, rates in
6-cell slots (`_rate` compacts absurd magnitudes instead of overflowing), `ms/tok` and disk in
5-cell slots (`_f5`/`_m5`), MB/s always 0 dp with separators, GB 1 dp right-aligned, durations
`m:ss`/`h:mm:ss`, ages `2m`/`1h 34m`. The stability test renders the real payload and a mutated
one (7.1 vs 106.8 tok/s, a 1.6k-token answer, h:mm:ss elapsed, `9999999` requests, `999` tokens
context, a GPU kind with no util/power/temp/PCIe, a paused chat, counters 0/1/12) and asserts
the two frames have identical per-line cell widths at every size and graph mode.

## Files

| File | Change |
|---|---|
| `tools/saguaro_top/view.py` | rebuilt: the sections above, `_seg_bar` (part bars), the Paused pill state, fixed drop order, slot formatters `_rate`/`_f5`/`_m5` |
| `tools/saguaro_top/render.py` | `PART_PALETTE` - the twelve `--gm-*` part colours quoted from `serve/web/monitor.css` `.gpumap` (dark) merged into `PALETTE`, plus their hue-safe sixteen-colour map |
| `tools/saguaro_top/test_view.py` | new: goldens, frame shape (exactly `height` lines, every line <= `width`), no-escape 'none' goldens, graph-kind checks, drop order, 80x24 keep set, pill fixed width across all five states, disconnected keeps the geometry, nothing-jumps |
| `tools/saguaro_top/goldens/*.txt` | new: 36 goldens - 80x24 / 120x40 / 200x60 x truecolor/256/16/none x braille/block/ascii, from `ref/metrics-mangonel.json`; re-pin with `SAGUARO_TOP_GOLDENS_UPDATE=1` |

## Tests run (one module at a time)

```
python -m unittest tools.saguaro_top.test_caps    -> 14 tests OK
python -m unittest tools.saguaro_top.test_render  -> 10 tests OK   # palette/escapes unchanged by the new roles
python -m unittest tools.saguaro_top.test_graphs  -> 15 tests OK
python -m unittest tools.saguaro_top.test_view    -> 12 tests OK   # 36 goldens + drop order + pill + nothing-jumps
```

Offline smoke (scratch, not committed): every colour x graph x size combo renders with no line
over `width`; a value-mutated payload matches the base payload's line widths exactly;
`--once --vt100` against a closed port prints a pure-ASCII disconnected frame and exits 1;
`view.build` never mutates the payload.

## Commits (one per step)

1. `8558a2d71 saguaro_top sections:` the section screen + the part-colour palette
2. `4f1f2a59b saguaro_top sections tests:` 36 goldens + the layout disciplines
3. `0301e2fbd saguaro_top sections:` RAM slot alignment (with the goldens that pin it)

## Notes / decisions

- The web Throughput KPI strip belongs to that section, so it stays (the plan's
  "big numbers + graphs + peak" plus the four KPIs); the **totals footer and the Recent
  requests table are out of this step's section list and were dropped** from the frame.
- The Now counters are Writing/Reading/Queued as the plan words them; paused rows show their
  `paused` badge and the pill says Paused - no separate Paused counter (the web Queued includes
  them, and a fourth counter was not in the plan).
- Sections drop all-or-nothing (with their separator blank); only Now/GPU rows trim. This is
  what "sections drop out in a fixed order" reads as; partial Conversations tables would make
  the header row's meaning wobble.
- The Experts "in VRAM" headline is `tiers.now.vram_used / engine.experts` (16,677/24,576 =
  67.9% - the PROPOSAL example), not `vram_used / vram_slots` (100%).
- `gm_pool`/`gm_used` reuse the accent green as `.gpumap` does; `gm_rest` is the
  ink-muted-over-surface-3 mix computed at the dark tokens.
- In the `none` colour level the part bars render as one solid run (the geometry holds; the
  split simply loses its colour - a colourless VT100 cannot show the parts either way).
- Idle conversations have no `priority` in today's payload, so their P slot shows `'-'`; it
  fills with H/N/L when task f1's conversation priority lands.

## Open questions

- The CLI1 questions still stand (default port 8080, an auto-discovered run config for
  `--key`, whether `--once` stays public).
- Should the Conversations table grow beyond 5 rows on a very tall screen (web shows 5 + a
  disclosure; a terminal has no click, so it is pinned at 5 with the `+N more idle` count)?
- The decode history comes from `tiers.history.tok_s` (120 samples) and the prefill from
  `history.prefill_tok_s` (60); a braille cell at 200 columns is wider than the 60 s window, so
  the old end pads blank. Keep (honest: no data older than the window) or resample the series?
- Whether the plan's later CLI step wants the ADDENDUM #3 flags column (icons + tooltips) as a
  fixed column here too; there is no tooltip in a terminal, so a 3-glyph slot is feasible.
