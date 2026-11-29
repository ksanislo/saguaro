# CLI3 report - saguaro top: entry points, keys, docs (Saguaro 1.2.5)

## What changed

The CLI monitor built by CLI1/CLI2 is now reachable, controllable and documented:
`./saguaro.sh top` / `saguaro.py --top` (and `START-SAGUARO.bat top`) route straight to
`tools/saguaro_top` before anything else in `saguaro.py main()` - no setup, no config
question, no venv packages, nothing started. `--config` is the installed run config
(`saguaro-<model>.json`): its `"port"` and `"api_key"` drive the connection. While it runs:
`q` quit, `c` cycle the colour level, `g` cycle the graph mode, `p` pause the refresh, `?`
a help line pinned to the bottom (the new `view.build` footer). `--once` prints one frame
and exits, `--plain` writes one plain frame per interval with no escape code at all. README
got a short section with one screenshot-like text block; `docs/MONITOR.md` is new. No server
was started, no GPU touched, `serve/qfn_engine.py` untouched; everything validated offline
against `ref/metrics-mangonel.json` + `ref/health-mangonel.json` and a closed port.

### Files

| File | Change |
|---|---|
| `saguaro.py` | `top_view()` + a prepass at the top of `main()`: a leading `top` or an exact `--top` anywhere delegates to `tools.saguaro_top` (its own `--config/--url/--key/--once/--plain/--colors/--graph/--vt100/--interval` parser) before signals, argparse, the venv exec and the config question; the module docstring - which is `--help`'s description - now lists `./saguaro.sh top` |
| `saguaro.sh`, `START-SAGUARO.bat` | comment lines mention `top` (the launcher has no menu; `%*` carries the word through, as tested) |
| `tools/saguaro_top/fetch.py` | `pick_config()` reads the run config JSON once; `pick_key` uses it; a missing/bad config falls back quietly (same rule as before) |
| `tools/saguaro_top/main.py` | `--config` gives the port (a real int, `--port` beats it, else 8080) and the key; `--help` says the config gives port and key and that a llama-swap host points `--url` at the engine's own port, not the swap's; the live loop naps in 0.2 s key polls (`Keys`) and redraws at once on a key; `p` stops fetching while the frame holds; `?` shows the footer; `q` returns 0; `--plain`: colours pinned to none, the screen driver never runs, one frame per interval; `--once` respects `--plain` too |
| `tools/saguaro_top/keys.py` | new: `Keys` (termios+tty.setcbreak+select on POSIX, msvcrt on Windows - stdlib only; cbreak keeps ISIG so Ctrl+C still works; a quiet no-op when stdin is not a tty; EOF stdin never busy-spins) and `apply_key`, the pure cycle/toggle over the live state dict, tested without a terminal |
| `tools/saguaro_top/view.py` | `build(..., footer=)` pins one muted, width-cut line to the last row and gives the sections `height - 1` - the frame is still exactly `height` lines and nothing above moves when they still fit (all 36 goldens unchanged) |
| `tools/saguaro_top/test_main.py` | new: 18 tests (below) |
| `tools/saguaro_top/test_view.py` | +3 footer tests |
| `tools/saguaro_top/__init__.py` | names the entry points, the keys and the five test modules |
| `README.md` | "In the terminal: ./saguaro.sh top" section + one screenshot-like text block (the real 120x40 colourless braille frame, the same bytes `test_view`'s golden pins) |
| `docs/MONITOR.md` | new: the usual runs, the llama-swap pointer at the engine's own port, the keys, the colour/graph ladder down to `--vt100`, `--once`/`--plain`, the options table |

## Tests run (one module at a time)

```
python -m unittest tools.saguaro_top.test_caps    -> 14 tests OK
python -m unittest tools.saguaro_top.test_render  -> 12 tests OK   # incl. the FIX-REPORT part-palette tests
python -m unittest tools.saguaro_top.test_graphs  -> 15 tests OK
python -m unittest tools.saguaro_top.test_view    -> 18 tests OK   # 15 + the 3 new footer tests, goldens unmoved
python -m unittest tools.saguaro_top.test_main    -> 18 tests OK   # arguments, keys, --once/--plain, the saguaro.py route
```

`test_main`: the defaults (`--port` None = config-then-8080), every option parsing, bad
choices exit 2, `--config` supplying port 43210 + key `k2` (list form) with the stubbed
fetch seeing exactly `http://127.0.0.1:43210/health`, and `--url`/`--port`/`--key` beating
the config beat by beat; `--once` stdout equals `view.build` of the payload line for line
(exit 0), a dead engine prints the "down" frame and exits 1; `--plain` emits two full frames
and zero `\x1b` bytes even with `--colors truecolor` asked; the key cycles close
(truecolor→256→16→none→truecolor, braille→block→ascii, p/? toggle, q/Q quit, unknown keys
inert); `Keys` on a StringIO stdin is a no-op; and the route as a user runs it -
`saguaro.py top --once --url http://127.0.0.1:1` exits 1 on the disconnected frame,
`--once --top --plain` (flag not first, not alone) the same, `top --help` lists
`--once/--plain/--config/--key/--vt100` and says llama-swap, `saguaro.py --help` mentions
`./saguaro.sh top`. No port ever listened: the live checks use 127.0.0.1:1 (refused) and the
rest stub the fetch.

Offline smoke (scratch, not committed): a piped live run drew disconnected frames for 3 s with
no traceback; `--plain` streamed 6 frames in 3 s with 0 escapes; the `apply_key` cycles; the
normal `saguaro.py --check --model nope` argparse path is untouched by the prepass (exit 2).

## Commits (one per step)

1. `ce6846977` entry: `--config` is the run config - port + key, the llama-swap sentence in --help
2. `0406b8691` entry keys: q/c/g/p/? + `keys.py` + the footer line in `view.build`
3. `9e7ace04f` entry: `--plain` - no escape codes at all, a frame per interval
4. `f6c3ad572` entry points: `top` / `--top` in saguaro.py before everything; .sh/.bat notes, docstring
5. `657b07a28` entry tests: `test_main` (18) + `__init__` usage
6. `7e8eed187` docs: README section + screenshot block, `docs/MONITOR.md`

## Notes / decisions

- The prepass matches a leading `top` or the exact token `--top`; argparse abbreviations
  (`--to`) are not wired for it. Delegation happens before `stop_signals()`, argparse and the
  "run through saguaro.sh" venv exec, so `python3 saguaro.py --top` on a bare system Python
  just works (stdlib only) and never creates a .venv.
- `--plain` pins colours to none even against `--colors truecolor`: "no escape codes at all"
  is the flag's promise; graph chars (not escapes) still follow `--graph`/detection.
- Keys: `c`/`g` cycle through all levels/modes including `none`/`ascii` and wrap; in `--vt100`
  mode `c`/`g` can still override (CLI1's rule that overrides win inside vt100). A partial
  escape sequence (arrow key) lands as unknown keys and is ignored. Paused skips only the
  fetch: the frame keeps being redrawn, so a terminal resize while paused still re-lays-out.
- The help footer doubles as the level readout ("c colours: 256") so a `c`/`g` press visibly
  took effect; the paused strip is one line. Both go through `_cut`, so a narrow terminal gets
  them truncated, never wrapping.
- Footer support in `build` only moves the drop budget by one row (`height - 1`), and only
  when a footer is passed - the goldens, taken without one, are byte-identical.
- The README screenshot is literally `goldens/120x40-none-braille.txt` trimmed of the bottom
  padding - so a layout change that re-pins the goldens can re-sync the README in one copy.

## Open questions

- Should `top` find the installed run config automatically when `--config` is not given
  (`configs()` already knows where they live), instead of falling back to 127.0.0.1:8080?
  Ken's single-config machines would then need no flags at all; the choice today keeps `top`
  free of any config discovery.
- CLI1's "where the key comes from" question is half-answered (`--config` now reads it):
  whether `SAGUARO_API_KEY` should also seed the port (an env `SAGUARO_URL`?) or stay a
  key-only variable.
- `--plain` and keys: `--plain` is log-shaped and deliberately installs no keyboard; if Ken
  wants `q` there too, `Keys` already no-ops on non-tty stdin and could be attached.
- `./saguaro.sh top` still runs saguaro.sh's venv logic first (it execs .venv's python); top
  itself needs no venv - worth bypassing in saguaro.sh, or is one venv per folder simpler?
- The CLI2 question about ADDENDUM #3's flags column (3-glyph fixed slot) still waits on a
  later CLI step; nothing in this step touched the sections.
