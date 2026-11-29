# CLI1 report - saguaro top: the terminal core (Saguaro 1.2.5)

## What changed

A new stdlib-only package, `tools/saguaro_top/`, giving the terminal half of the Saguaro monitor:
capability detection, a renderer over the web app's colour tokens, graph primitives, a screen
driver, and the fetch loop that reads the engine server's own `/metrics` and `/health` (with the
API key from `--key`, a `--config` JSON's `api_key`, or `SAGUARO_API_KEY`). No servers were
started, no GPUs touched; the frame was validated offline against the real payload
`ref/metrics-mangonel.json`.

### Files (all new)

| File | What |
|---|---|
| `tools/saguaro_top/__init__.py` | the package, usage |
| `tools/saguaro_top/__main__.py` | `python3 -m tools.saguaro_top` |
| `tools/saguaro_top/caps.py` | capability detection: the colour ladder COLORTERM=truecolor/24bit -> truecolor, TERM `*256color*` -> 256, a colour TERM -> 16, NO_COLOR / TERM=dumb / empty / vt52/vt100/vt220/vt320 / not-a-tty -> none; braille when stdout is UTF-8 else ascii; `--colors`, `--graph`, `--vt100` overrides (overrides still win inside `--vt100`) |
| `tools/saguaro_top/render.py` | one palette - the dark `:root` colours of `serve/web/tokens.css` quoted token-for-token (ink/soft/muted, accent `#62bd7c`, info, ok, warn, danger, focus, line) - mapped per level: truecolor `38;2;r;g;b`, 256 the nearer of the 6x6x6 cube / 24-step grey ramp, 16 a hand-picked hue-safe role map (nearest-by-distance turned the saguaro green into grey), none plain text; bold `1`, dim `2` except in vt100 (no dim there; reset is `ESC [ m`); `strip_ansi` / `visible_width` |
| `tools/saguaro_top/graphs.py` | braille sparkline: 2 sample columns x 4 dot rows per cell, line or area, gaps for None, newest samples pinned right, short/long series padded/truncated; block (8 levels) and ascii (9 levels, '.'.. '@', space reserved for gaps) fallbacks; `bar()` meter (block/braille: █ over ░, ascii: # over .). Every mode emits exactly `width` characters |
| `tools/saguaro_top/screen.py` | alternate screen `?1049`, cursor hidden, full redraw from `ESC[H` + per-line `ESC[K` + `ESC[J` (no flicker), SIGWINCH flag + `get_terminal_size`, `atexit`/Ctrl+C/SIGTERM restore. `--vt100`: only `ESC [ 2J / H / K / J / m` - no alt screen, no cursor codes |
| `tools/saguaro_top/fetch.py` | `GET /health` + `GET /metrics` via urllib with `x-api-key` (what `serve/server.py`'s `_authorized` reads); every failure type -> `FetchError` with a short reason; `pick_key` for --key / --config ("api_key", list or "k1,k2", `none` = no key) / env |
| `tools/saguaro_top/view.py` | the frame, per ref/PROPOSAL.md + ADDENDUM.md: fixed formatters (compact 3 s.f., mbps always-MB/s-0dp with separators, GB 1dp, clock m:ss/h:mm:ss, ago 2m/1h 34m), right-aligned fixed slots, '-' in the same slot when a value does not apply, a fixed-width state pill (Writing/Reading/Idle or "disconnected"), hero pair with units in the labels, one fixed sub-line each, the 60/120-sample chart, a four-pair KPI strip, Now counters + up to 4 chat rows with state badges and the H/N/L priority letter, Context headline + bar, the GPU table (header row, numbers only, '-' cells for what a card cannot report, temperatures >= 80 in danger red, All totals row), the quiet System line, the totals footer; rows only drop when the screen is short, layout otherwise never moves |
| `tools/saguaro_top/main.py` | `--url/--host/--port --key/--config --interval (1 s) --timeout --colors --graph --vt100 --once`; per tick fetch health+metrics then one draw; a failed fetch keeps the last frame and marks it "disconnected" in place, never crashes; `--once` for scripts (exit 1 if the fetch failed) |
| tests | `test_caps.py`, `test_render.py`, `test_graphs.py` (unittest) |

## Tests run (each one at a time, the plan's four named areas)

```
python -m unittest tools.saguaro_top.test_caps    -> 14 tests OK   # env combinations -> colour level, graph, --vt100
python -m unittest tools.saguaro_top.test_render  -> 10 tests OK   # palette rgb == tokens.css; exact escapes at truecolor/256/16/none; attributes
python -m unittest tools.saguaro_top.test_graphs  -> 15 tests OK   # braille encoder exact cells; block/ascii exact strings; exact width everywhere; bars
```

Offline smoke (scratch/, not committed as tests): `view.build` over `ref/metrics-mangonel.json` +
`ref/health-mangonel.json` for all 4 colour levels x 3 graph modes x 4 terminal sizes x
connected/disconnected - no exceptions, frames exactly `height` lines; `--once` against a closed
port prints the disconnected frame and exits 1; vt100 screen output was asserted to contain only
`2J/H/K/J/m` codes.

## Commits (one per step)

1. `saguaro_top:` package + caps + test_caps
2. `saguaro_top:` renderer + palette tests
3. `saguaro_top:` graph primitives + tests
4. `saguaro_top:` screen/fetch/view/main + the run loop
5. `saguaro_top screen:` ESC [ m reset in vt100 mode (found by the smoke check)

## Notes / decisions made

- TERM=vt100/vt220/vt52 detect as colour level none (DEC hardware drew no colour); `--vt100`
  additionally pins graphs to ascii and escape codes to the VT100 set. `--colors`/`--graph`
  override both.
- The 16-colour map is per role rather than nearest-neighbour, with a test that keeps accent/ok/
  info/warn/danger off the greys.
- The frame targets >= 80x24; narrower terminals get the droppable rows (chats, system, footer)
  removed instead of wrapping. The KPI strip is the widest fixed line (~71 cols).
- `/health` is fetched first each tick (it needs no key) so the model line survives even when
  `/metrics` refuses; the loop keeps the last good metrics for the static fields and marks the
  pill "disconnected (reason)".
- Nothing in `serve/qfn_engine.py` or any server file was touched.

## Open questions

- Default port: 8080 chosen (serve/server.py's usual); should it instead read a discovered /
  llama-swap port, or require --port?
- Where the run config normally lives: `--config` is explicit today; a default path (or reading
  one from the supervisor) would make `--key` rarely needed.
- ADDENDUM fields that need server data the Monitor redesign tasks add (per-conversation priority
  override, paused_for_priority rows, the flags column icons, "on disk" conversations) render as
  plain badges / '-' now; the flag icons belong to a later CLI step.
- Whether to keep the `--once` flag public (used for the offline checks) or hide it.
