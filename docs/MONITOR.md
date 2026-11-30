# The terminal Monitor: `saguaro monitor`

`./saguaro.sh monitor` - alias `stats`; `saguaro.py --monitor`, `START-SAGUARO.bat monitor` - shows the dashboard's
Monitor figures in a terminal, refreshing once a second: the decode and prefill speeds with
their history graphs and peaks, what is running right now, the conversations, the GPUs with
each card's memory split by what fills it, the experts tiers and the context, the system
strip. The same discipline as the redesigned web Monitor: every live figure in a fixed-width
slot, "-" where a figure does not apply, nothing jumps. The terminal core is
`tools/saguaro_top`, Python stdlib only.

It reads the engine server's own `GET /health` and `GET /metrics` - both answer from the
server's bookkeeping - so it **never wakes an unloaded model**: the GPU stays parked while you
watch. Saguaro itself has to be running (the usual `./saguaro.sh` starts the model and its
server); `monitor` is only a viewer, it starts nothing.

```
    ./saguaro.sh monitor                    the usual case: the run config gives the port and the key
    ./saguaro.sh monitor --config saguaro-qwen3.8-flash-next.json
    ./saguaro.sh monitor --url http://127.0.0.1:8080
    ./saguaro.sh monitor --host 192.168.1.20 --port 8080 --key SECRET
    SAGUARO_API_KEY=... ./saguaro.sh monitor    the key from the environment instead
    ./saguaro.sh monitor --interval 2           refresh every 2 s
    ./saguaro.sh monitor --once --plain >> saguaro-monitor.log    one plain frame, for logs
    ./saguaro.sh monitor --vt100                a vintage terminal: no colour, ASCII graphs, VT100 codes only
```

On a **llama-swap** host, point it at the engine's own port - `--url http://127.0.0.1:<the
engine's port>`. The swap's port answers for every model and does not have `/metrics`; the
engine's does. `--help` (`monitor --help`) says this too.

## Keys

| key | what |
| --- | --- |
| `q` | quit (Ctrl+C does the same; the terminal is left as it was) |
| `c` | cycle the colour level: truecolor, 256, 16, none |
| `g` | cycle the graph mode: braille, block, ascii |
| `p` | pause the refresh (the port rests, the frame holds); `p` again resumes |
| `?` | the keys' help line, pinned at the bottom, with the current levels |

## Your terminal

The levels detect themselves and `c` / `g` override them live:

- **Colour**: `COLORTERM=truecolor` (or `24bit`) for truecolor, a `*256color*` TERM for 256,
  a colour-capable TERM for 16; `NO_COLOR`, `TERM=dumb` or an empty TERM, or not a terminal
  at all: no colour. The palette is the web Monitor's dark tokens, mapped per level.
- **Graphs**: braille dots when the output can carry UTF-8, ASCII otherwise; `block`
  (Unicode eighth-blocks) sits between them.
- **`--vt100`** is the vintage-terminal pin: no colour, ASCII graphs, and only the escape
  codes a real VT100 has (no alternate screen, no cursor codes). `TERM=vt52/vt100/vt220/
  vt320` already come up colourless.

The frame needs at least 80 columns and 24 rows; on shorter screens whole sections drop in a
fixed order (the system strip, then Experts and Context, then the Conversations table), and
on taller ones more of them appear.

## For scripts and logs

- `--once` fetches once, prints one frame, and exits 0 - or 1 when the fetch failed, with the
  pill reading "down" - for cron'd snapshots and tests.
- `--plain` prints a frame per interval and never emits an escape code at all (colours are
  pinned to none, the screen driver never runs), so the log reads as plain text.
- The same view is a library: `python3 -m tools.saguaro_top --once ...`.

## Options

| option | |
| --- | --- |
| `--config FILE` | the installed run config (`saguaro-<model>.json`): its `"port"` and `"api_key"` drive the connection |
| `--url URL` | the engine's base URL, for everything else |
| `--host H` `--port N` | default `127.0.0.1` and the config's port (else 8080); `--port` beats the config |
| `--key K` | the server's API key; beats the config and `$SAGUARO_API_KEY` |
| `--interval S` | refresh seconds (default 1) |
| `--timeout S` | fetch timeout seconds (default 4) |
| `--colors truecolor\|256\|16\|none`, `--graph braille\|block\|ascii` | pin what would be detected |
| `--vt100` | vintage: no colour, ASCII graphs, VT100 escape codes only |
| `--once` | one frame and exit (1 if the fetch failed) |
| `--plain` | no escape codes at all, one frame per interval (logs) |
