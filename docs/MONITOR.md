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

## What it looks like

Qwen3.8-Flash-Next UD-Q4_K_XL on 4x Tesla T4, two agent conversations writing:

```text
saguaro-top Saguaro 1.2.4-pre                                                                          [ Writing · 2   ]
Qwen3.8 Flash Next · UD-Q4_K_XL · 4 × Tesla T4 · PCIe Gen3 x16

DECODE · TOK/S                                              PREFILL · TOK/S
 49.6                                                       0.0        
 2 chats · peak   107 · all chats   32.6                    last   70.8 · peak  134k
                                                            ⡐⠒⠊⠊⠉⠉⠉⠢⢂⠤⣀⢁⡠⠤⢄⢄⠔⠉⠑⠒⠒⠉⠉⠔⢂⠤⠤⡈⠒⠑⠑⠒⠤⠤⠊⠑⠒⠒⠑⠑⠒⢂⠤⠤⠤⠒⠉⠉⠑⠉⠑⠊⠉⠑⠢⠤⡠⠤⠤⡐
                                                                                          ⢄⣀⣀⣀⣀⠤⠢⢄⣀⣀⣀⣀⣀⣀⡈⠒⠒⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⡠⠤⢄
 Time/token   16.3  VRAM hit   98.4%  MTP kept  30/66   Requests    743

 NOW   Writing  2  Reading  0  Queued  0
 thinking N #11   "Read ./PLAN-u84a-merge.md (and ./ref/ if present) and carry it…   21.7 ░░░░░░░░░░   136/32.0k    0:11
 thinking N #10   "Read ./REVIEW-BRIEF.md and carry it out. The plan is ./PLAN-ds…   27.9 ░░░░░░░░░░    46/32.0k    0:06

 STATE    P #ID   CONVERSATION                                                TURNS    CTX     CACHE   OUT  TOK/S   TIME
 thinking N #11   "Read ./PLAN-u84a-merge.md (and ./ref/ if present) and car…     6   334k   0.4+3.6   136   21.7   0:11
 thinking N #10   "Read ./REVIEW-BRIEF.md and carry it out. The plan is ./PL…    42   105k   0.4+0.9    46   27.9   0:06
 Idle     - #5    "Read ./PLAN-u84a-merge.md (and ./ref/ if present) and car…   338   328k   0.4+3.5   448      -     2m
 Idle     - #4    "Read ./PLAN-ds4-elastic.md (and ./ref/ if present) and ca…   153   260k   0.4+2.7   469      -    30m
 Idle     - #9    "Read ./REVIEW-BRIEF.md and carry it out. The plan is ./PL…    51   121k   0.4+1.0   440      -    47m
  +5 more conversations

 GPU   LAYERS MEMORY             USED GB LOAD  POWER W   TEMP PCIe MB/s
 GPU 0  0-10   ████████████████ 15.7/16.0  40% 70.9/70    58°C         2
 GPU 1  11-23  ████████████████ 15.7/16.0  42% 50.4/70    63°C         2
 GPU 2  24-35  ████████████████ 15.7/16.0  36% 44.6/70    55°C         1
 GPU 3  36-47  ████████████████ 15.7/16.0  61% 66.9/70    61°C       288
 All           ████████████████ 62.9/64.0   45%  233/280   63°C       293

 EXPERTS  67.9% VRAM ████████████████████████████████████████████████   61.2 tok/s ·  12.1 ms/tok RAM ·   0.0 tok/s SSD
 CONTEXT  19.3% 1.62M/8.39M █████████████████████░░░░░░░░░░░░░░░░░░░░░░  300k VRAM 1.32M RAM 2.22M parked ×9  4.56M free
 SYSTEM CPU  46% · RAM 165.3/ 251.9 GB · disk r     3 w     1 MB/s
```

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
