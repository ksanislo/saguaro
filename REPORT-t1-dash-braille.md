# T1 - the Textual dashboard's graphs at btop resolution: braille, 2 samples a character (Saguaro 1.2.8)

Coder report. Plan: `./PLAN-t1-dash-braille.md`. Commit `8efd51bf5` (one commit - the three steps
were built and verified as a single green tree, so they go in together; `serve/qfn_engine.py` was
never in the picture here and was not touched). No GPU, nothing outside the worktree, nothing built.

## What changed

### 1. A braille mode for the dashboard's graphs (step 1)

`tools/setup_dash.py` gained a braille form of its sparkline that **reuses** the plain monitor's
`tools/saguaro_top/graphs.braille()` rather than copying it - `from saguaro_top import graphs as
top_graphs`, then `top_graphs.braille(series, width, height)` draws the dots. One cell carries
2 sample columns x 4 dot rows, so the same width now holds **twice the history** the blocks did (the
window graphs.braille reads is `2 * width` samples, newest at the right).

- `spark(values, width, top=None, color=None, tall=False)` now dispatches on `graph_mode()`: braille
  goes to the new `spark_braille()`; everything else keeps the exact block path that was there.
- `spark_braille()` calls `graphs.braille()` for the glyph string and `graphs._window()` for the
  samples that went into each cell, then paints each cell in its own colour (see step 2).

**Which graphs got what** (the plan asks this be said):

| Graph | Block | Braille |
|---|---|---|
| Throughput card - **tok/s hero** | 1 row, 8 levels | **2 rows, 8 dot levels** (`tall=True`): the card is one line taller, and it matches the blocks' 8 levels |
| Throughput card - prefill | 1 row | 1 row, 4 dot levels |
| Experts card - per-tier sparks | 1 row | 1 row, 4 dot levels |
| System strip - tile sparks | 1 row | 1 row, 4 dot levels |

Only the tok/s hero takes the 2-row form: the Experts card and the System strip build their rows
**one line a row** (a taller spark would re-tower the whole grid and the fold), so "where the layout
has the room" is only the Throughput card. `test_the_throughput_takes_the_second_row_for_its_hero`
pins exactly this: the card grows by one line in braille, the big digits and the other two cards keep
their line count.

### 2. Default, the switch, and per-cell colour (step 2)

- **Default follows caps.** `graph_mode()` is `"braille"` when `saguaro_top.caps.utf8_output()` says
  stdout carries UTF-8, `"block"` otherwise (an ascii terminal keeps the blocks - and ascii is the
  plain renderer's own mode, `caps.detect` already falls back to ascii there). Detection happens once
  (cached in `_graph_mode`), the cycle starts from whatever was showing.
- **b cycles braille / block**, like the plain monitor's `g`. The `Binding("b", "graphs")` rides the
  `Dashboard` widget, so both Saguaro's foreground screen (`setup_tui.SetupApp`) and the standalone
  `./saguaro.sh monitor` (`MonitorApp`) take it; `MonitorApp` also carries it as an app-level binding
  (its `hints` now read `[q->Quit] [b->Graphs] [up-down->Scroll]`). The action cycles the mode and
  calls `draw()` at once, so the boxes redraw immediately - and because a braille box's shape differs
  from its block box, `put()` lays the changed boxes out again and leaves the rest drawn-only.
- **`--graph` reaches the screen too.** `saguaro_top.main.dashboard_app(..., graph=...)` passes
  `--graph braille|block` into `MonitorApp.__init__`, which pins the mode when it is one the screen
  draws. `ascii` is left to the plain renderer's own detection (the dashboard has no ascii graph; a
  terminal that needs ascii has no block characters either, so its default is already blocks).
- **Colour per column pair.** A cell is two samples, so its colour is the one the block sparkline
  would give the **higher** of the two: faint (`FAINT`) while neither rises (no sample, or both <= 0),
  the graph's own colour (`color or ACCENT` - the sunset accent for tok/s, the info blue for prefill)
  from the moment one does. That is exactly `spark_braille`'s per-cell rule.

### 3. Tests (step 3)

- New `GraphModes` class in `tools/test_setup_dash.py` (7 tests): the braille spark is
  `graphs.braille`'s own output and holds the whole series in half the cells; the higher-of-two colour
  rule (a `[.. 3.0 ..]` cell paints in the graph colour, a `[0 .. 0]` and a `[None .. None]` cell stay
  faint); the tall form is `graphs.braille(..., 2)` and blocks ignore `tall`; `b` cycles and an
  unknown mode raises; the default tracks the caps rule (patched `utf8_output`); which card grows;
  and the goldens.
- **Goldens** of one known series in both forms, the `tools/saguaro_top/goldens` style - written
  through `SAGUARO_SNAPSHOT=1` (the existing Snapshot mechanism), compared otherwise:
  `tools/goldens/dashboard-graphs-braille.txt` (1-row and 2-row) and `.../dashboard-graphs-block.txt`.
- The whole-screen `Snapshot` test now pins **block** form (setUp sets the mode, tearDown restores),
  so the existing `dashboard-mangonel.txt` snapshot does not silently turn on whatever locale the
  test process runs under.
- The attach test `test_the_dashboard_attaches_and_q_quits` now cycles on `b` too (dots -> blocks ->
  dots through the real keypress and a live redraw), folded into the existing test so it adds no new
  leaked poll thread.
- `test_main.py`: the dashboard mock takes the `--graph` argument, and a new
  `test_graph_pins_the_dashboard_screen_too` pins that `--graph block` reaches `dashboard_app`.

## Files

- `tools/setup_dash.py` - braille mode (`graph_mode`/`set_graph_mode`/`cycle_graph_mode`,
  `spark_braille`, `spark` dispatch, `tall` on the tok/s hero), the `b` binding + `action_graphs` on
  both `Dashboard` and `MonitorApp`, `MonitorApp` takes `graph=`, hints updated, module docstring.
- `tools/saguaro_top/main.py` - `dashboard_app(..., graph=)` passes `--graph` to the screen; help text
  and the `run()` docstring note the dashboard `b`.
- `tools/test_setup_dash.py` - `GraphModes` (7), goldens, Snapshot pinned to block, attach test
  cycles on `b`.
- `tools/saguaro_top/test_main.py` - dashboard mock takes `--graph`; new pass-through test.
- `tools/goldens/dashboard-graphs-braille.txt`, `tools/goldens/dashboard-graphs-block.txt` - new.

## Tests run (CPU only, one module at a time; nothing built, no GPU, no real server)

The venv at `/opt/llm/saguaro/.venv` has no rich/textual, so I installed the bundled wheels from
`third_party/wheels` offline into `scratch/pylibs` (gitignored) and ran each module with
`PYTHONPATH=scratch/pylibs`.

- `tools/test_setup_dash.py` - **45 OK** (was 38: +7 in `GraphModes`). Re-run clean a second time; the
  `Start.test_only_maya_s_tabs...` timing test is a known pre-existing flake on the shared box (it
  races the stand-in server against a 0.2 s card window) - it passes when run alone and in every green
  full-suite run; it is unrelated to this change and untouched by it.
- `tools/saguaro_top/test_main.py` - **26 OK** (one new: the `--graph` pass-through).
- `tools/saguaro_top/test_graphs.py` - **15 OK** (the reused `graphs.braille` still pinned).
- `tools/saguaro_top/test_caps.py` - **14 OK**.
- `tools/saguaro_top/test_render.py` - **12 OK**.
- `tools/saguaro_top/test_view.py` - **19 OK** (36 plain-renderer goldens, the plain `--graph` ladder).
- Spot checks: default `graph_mode()` reads `braille` on a UTF-8 stdout and `block` under
  `PYTHONIOENCODING=ascii`, confirming the caps rule on the screen.

## GPU / live tests left to the manager (none were owed here - this is CPU rendering only)

No GPU work, no build, no engine, no server started by these tests. Nothing in this change touches the
GPU, so there is **no GPU test to run**. What the CPU tests cannot cover and a person should eyeball on
a real UTF-8 terminal against a running server (`./saguaro.sh monitor`), which is a display check, not
a GPU check:

1. Braille dots actually render (not `?` or a fallback) on a real UTF-8 terminal, and blocks do on an
   ascii / `--vt100` one.
2. `b` redraws every graph live (dots <-> blocks) without a layout jump, and the `[b->Graphs]` hint is
   right.
3. The 2-row tok/s hero looks balanced on a real terminal, and the Throughput card still folds to 80
   columns with it (the fold is unit-tested at the box level, not seen).
4. The per-pair dot colour reads as the intended sunset accent for tok/s / info blue for prefill on a
   truecolor terminal (styles are asserted at the span level, not seen).

## Open questions

1. **Scale of the braille dots.** btop's braille scales over the window's own low/high; the block
   sparkline scaled `0..hi` with a `top=` hint. The hero (tok/s, min often near 0) looks the same
   either way, but a System-strip tile that used its `top=` (e.g. GPU load at top 100) will look
   busier in braille because it scales to its own min/max. I kept `graphs.braille`'s scaling to honour
   "reuse it, do not copy it" and left `top=` as the block form's only hint. If Ken wants a fixed
   `0..top` baseline in braille too, `graphs.braille` would need an optional `top`/`baseline` argument
   (a shared-primitive change the plain monitor also uses) - flagging rather than editing that shared
   primitive here.
2. **b vs the plain monitor's g.** The plan said "b ... like the plain monitor's g"; I bound `b` (the
   plan's literal key). The plain `monitor` still uses `g`; the dashboard now uses `b`. Say if the two
   should be unified to one key.
3. **2-row where there's "room".** I read "room" as layout room (a card that is not built one-line-a-
   row), not per-terminal height, and gave the 2-row form only to the tok/s hero. If Ken means the
   prefill (or even the tiles) should double-height when the terminal is tall, that is a follow-up
   height-gate on top of what's here.
