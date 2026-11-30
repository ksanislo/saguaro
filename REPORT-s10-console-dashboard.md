# S10 (1.2.5) - the console screens in OUR desert colours, and `./saguaro.sh monitor` = the same dashboard, attachable

Coder report. Branch `saguaro/q1-s10-console-dashboard`, four step commits + one fixup on top of dev.

## Where the branch started

The worktree was created from main + the S6 chain, but the plan's premise ("the m1-m5 + f1 chain merged into dev,
the fixture in serve/fixtures") was not yet in our history. Our HEAD was an ancestor of dev (`saguaro/qfn-first`),
so the run **fast-forwarded to db836dff1** (dev's tip: the Monitor-redesign merge 998bbb4d5 with the new
serve/web/monitor.js, monitor.css and serve/fixtures/metrics-mangonel.json, plus the S6 merge itself). No content
merge was needed and none of S10's commits rewrites history - later work sits on top of the chain it builds on.
(A `python3 -m venv .venv` + `pip install --no-index --find-links third_party/wheels textual` gave the Textual the
plan's tests ask for - the same wheels ./saguaro.sh installs; .venv is gitignored.)

## 1. The palette (step 1, commit 65c6d5636)

tools/setup_look.py stays the one palette module; every setup screen (questions, compiling, downloading, the
dashboard, the log) takes the desert dark tokens of serve/web/tokens.css :33-60. The mapping (Maya constant -> web
role -> value):

| constant | was (Maya) | now (role) | value |
| --- | --- | --- | --- |
| BG | #090a14 | --st-bg | #1c1714 |
| SURFACE3 | #1e2240 | --st-surface-3 (bar tracks, box fills) | #3b322b |
| LINE | #252a4a | --st-line (card lines, meter tracks) | #372e27 |
| EDGE | #3d4373 | --st-line-strong (outer boxes, scrollbars) | #4a3f36 |
| INK | #eceefe | --st-ink | #f3ece4 |
| INK_SOFT | #c3c7e6 | --st-ink-soft | #d8ccbf |
| MUTED | #8a8fb4 | --st-ink-muted | #ab9b8b |
| FAINT | #555b88 | the faintest hint ink: MUTED toward BG | #5c524a |
| ACCENT | #8b7cff | --st-accent (the saguaro green) | #62bd7c |
| ACCENT2 | #38bdf8 | --st-accent-2 (the logo's sunset) | #f2643c |
| ACCENT_TEXT | #b4aaff | --st-accent-text | #93d8a7 |
| INFO_TEXT | #7dd3fc | --st-info-text (identical in both sets) | #7dd3fc |
| OK / OK_TEXT / WARN / DANGER | (same hex) | --st-ok / --st-ok-text / --st-warn / --st-danger (identical) | #34d399 / #6ee7b7 / #fbbf24 / #fb7185 |
| TINT | #1d1b37 | --st-accent-tint as an opaque mix over BG | #263024 |
| THEME surface / panel | #11132a / #171a34 | --st-surface / --st-surface-2 | #26201b / #2f2822 |
| THEME name | "maya" | "desert" | - |

The gradient (`gradient()`, splash logo, box titles' hero digits) took the logo's three stops #f59e0b -> #f2643c ->
#e8508a. Colour roles follow the web: bars and sparklines are solid --st-accent (the violet->sky gradient they had
is gone; `bar()` and `spark()` now match the web meters), tiers' VRAM segment green, RAM info-blue, SSD warn-amber,
parked warn - as monitor.js. No screen keeps hexes of its own (setup_dash/setup_tui had none; verified by grep),
and a new test (test_setup_tui.py `test_the_palette_has_no_maya_hex_left`) pins that setup_look.py holds no
#8b7cff / #090a14 / #1e2240 and does hold the desert values. The `$maya-*` CSS variable names stay as internal
names (the web's own tokens.css keeps `--maya-side` for the same reason); their values are now desert, mapped in
one place (`SCREEN_VARS`).

## 2. The dashboard, evolved not replaced (steps 2-3, commits 510d1a6af + 04ca8faa2)

`./saguaro.sh monitor` (alias `stats`) now opens tools/setup_dash.py's Dashboard as a standalone Textual app
(`MonitorApp`) attached to a running server: `--url` / `--host` `--port` / `--key` / `--config` exactly as S6's
monitor takes them (same resolution order: key beats config beats `$SAGUARO_API_KEY`, port from the config), GET
/metrics once a second in the poll thread, `q` quits. The box above the numbers is the same `serving_card` the
foreground screen draws, so the dashboard URL and the API endpoints stay printed in the attached viewer too. While
the attached server has answered nothing, the loading box shows ("waiting for the server - the model may still be
loading"; with an engine log, as on the foreground screen, it still prints the GB-warm share).

The content follows the web Monitor's section order and wording, read off serve/web/monitor.js (no invented
figures), and the old plain renderer (tools/saguaro_top) keeps exactly `--once`, `--plain` and `--vt100` plus the
fallback when Textual is missing (one line, then the plain loop; its frames are byte-unchanged - the 36 goldens
and the once-vs-view.build test still pass untouched).

Before -> after - everything the current screen (setup_tui.py + setup_dash.py at db836dff1) shows, and where it
lives now:

| the screen showed before | now |
| --- | --- |
| the splash logo, step tabs, PC path, Ctrl+C question, question boxes, keys' bottom-border hints, the setup's Output box and step pages, the engine-Log tab (Tab / Esc), the "engine log: name" subtitle | unchanged (setup_tui.py) |
| the card with Step / Now / Progress while the setup runs | unchanged (setup_look.setup_card) |
| Model (name · quant · context), **Dashboard URL**, **API /v1/chat/completions (OpenAI) · /v1/messages (Anthropic)**, Status (Ready for ... · last answer ...; loading; stopped) | unchanged - the same `serving_card` above the boxes, also in the standalone monitor (model/quant/context from /metrics engine) |
| alerts: a reload, a hot GPU, a server that stopped answering (banners) | unchanged, above everything (web Banners' slot) |
| the loading box (share in big, GB of experts warm, which GPU, per-GPU rows, the time) | unchanged; gains the attached-viewer wording when there is no engine log |
| Throughput: the decode tok/s big, "tok/s", the state word ("writing now / reading the prompt / last request / waiting for a request"), prefill tok/s, the last-minute sparkline, the state badge + "312 tokens · 11s" + queued + the progress bar, Time per token, VRAM hit, Context used/max, Requests | web m1: the big digits (per-chat speed, or the engine total while several chats write) stay; the state words and the per-request progress move to **Now** (their web home); prefill gains its template line "· last X · peak Y"; a second (info-blue) prefill sparkline; KPI grid = Time/token, VRAM hit, **Drafts kept** (new, web), Requests. Context used/max lives on the new **Context** card. |
| Where the experts live: the tier bar, VRAM/Pinned-RAM/SSD counts + GB, the per-token tiles per engine (GLM/DeepSeek/MiniMax/Hy4/Inkling), the Monitor's advice at the thresholds | kept whole as **Experts** (web Tiers); QFN now mirrors monitor.js's qfn set (Promoted / From RAM / From SSD) |
| GPUs: a row a card - load, VRAM, power, temp, PCIe | kept; added the web's **All totals row** (mean load, summed power/limit, hottest temp, summed PCIe) |
| Hardware: eight tiles (GPU load, VRAM, Temperature, Power, PCIe, CPU, RAM, Disk read) with subs and sparklines | kept whole as **System** (the web dropped VRAM/temperature here; the screen must not lose them, and the GPU table's All row carries them too) |
| Recent requests: Time, Status (finish reasons Done/Max tokens/Stopped/Closed/Error), API, Prompt, Reused, Prefill, Output, Decode, VRAM hit, Duration s + the totals sentence | web Requests: adds the **Prio** column (f1) and shows **Reused as %** and **Took m:ss**; the totals line becomes the web's fixed strip "Since Sat 15:31 · Read 798k at 241 tok/s · Reused 115M · Written 441k at 51.0 tok/s · Loop guard 1 repeated tool call" |
| (nothing) | new **Now** card (m2): Writing/Reading/Queued counters + one fixed-column row per running request: state (Reading N/M with the staging heartbeat, Thinking, Writing, Tool call, Queued, Paused), priority badge (H/N/L, the set-here dot), #conv + first words, tok/s, meter, generated/max, elapsed |
| (nothing) | new **Conversations** table (m3): one row per conversation - live turn, Idle, **On disk** (ADDENDUM 5) - with priority (f1), Turns, Context used, Cache GB, Output, tok/s, time; five rows at most, active first, the rest folded as "N more idle" (web convFold) |
| (nothing) | new **Context** card (m5): used over the binding ceiling (tokens and %), the segmented In-VRAM / Streamed-in-RAM / Parked-in-RAM (with its GB and chat count) / Free bar + legend; without the engine's context lines, the newest request over max_context (Reused / Read new / Written / Free, the VRAM-window note) |

Fixed widths throughout (compact() at 3 s.f., m:ss durations, GB at 1 dp, "–" in the same slot): the test
`test_it_folds_to_80_columns` renders the boxes at 80/95/115 and asserts no line overflows; at narrow the top
rows stack (`.narrow`, the 100-column class the screen already used) and the Now row drops its columns in order
(words, then the meter) instead of wrapping.

## 3. Docs (step 4, commit afb2e51c7)

docs/MONITOR.md rewritten: the dashboard screen is the default and what it shows (its sections), the plain
renderer's place (--once / --plain / --vt100, the no-Textual fallback, its keys and folding), options. The
CHANGELOG 1.2.5 draft gains the one line. README untouched (another branch owns it).

## Files changed

- tools/setup_look.py - the desert palette, the 3-stop gradient, SCREEN_VARS, theme "desert"
- tools/setup_dash.py - the reworked sections (speed/now/convs/ctx/requests/tiers/gpus/hardware + helpers
  compact/dur/ago_s/meter/seg_bar/prio_tag), MonitorApp (the standalone attach), loading box wording
- tools/setup_tui.py - theme name, SCREEN_VARS, a NoMatches guard in draw_tabs (an event landing during screen
  teardown used to raise through the timer and strand pilot waits; found by the suite itself)
- tools/saguaro_top/main.py - the dispatch: dashboard by default, plain renderer for --once/--plain/--vt100 and
  as the no-Textual fallback (one line); plain frames untouched
- saguaro.py - monitor_view's docstring only
- tools/test_setup_tui.py, tools/test_setup_dash.py (Mangonel, Snapshot, Attach, Now/Context cases),
  tools/saguaro_top/test_main.py (Dashboard dispatch cases), tools/goldens/dashboard-mangonel.txt (new)
- docs/MONITOR.md, CHANGELOG.md
- scratch/dash-before.svg, scratch/dash-after.svg (evidence only, not shipped; committed with this report)

## Tests run (one module at a time, ./saguaro.sh's venv python with Textual 8.2.8)

- tools/test_setup_tui.py - 24 tests: OK (1 skip: the psutil child check) - includes the palette test
- tools/test_setup_dash.py - 31 tests: OK - boxes, the fixture's section texts, the golden snapshot of the
  rendered text against serve/fixtures/metrics-mangonel.json (pinned with SAGUARO_SNAPSHOT=1), the attach test
  against a fake /metrics server (loads the numbers, q quits), the loading-box test against a closed port, the
  foreground-screen and start-on-screen cases unchanged
- tools/saguaro_top/test_caps.py 14 OK, test_graphs.py 15 OK, test_render.py 12 OK, test_view.py 19 OK,
  test_main.py 25 OK (the --once frames are byte-identical to view.build's, the plain flags never touch the
  dashboard, the fallback is exactly one line)
- /usr/bin/python3 (no Textual): `saguaro.py monitor --once` still prints a plain frame (exit 1 on the dead
  port); default `monitor` prints the one-line fallback and runs the plain loop - checked by hand.
- serve.test_server and the engines untouched; serve/qfn_engine.py not hand-edited (nothing in the range
  touched engines/ or serve/server.py; only the generated engine's extraction inputs are under those, and they
  were not changed).

## Screenshots (scratch/, Textual export, against metrics-mangonel.json)

dash-before.svg (the screen as it looked: Maya palette, old boxes) and dash-after.svg (the desert palette, the
new section order: card, Throughput | Now, Conversations, Context | Experts, then GPUs, System, Requests below
the fold at 100x30).

## Open questions

1. The fast-forward: this branch now sits on dev's db836dff1 (it contains S6 and the m1-m5+f1 chain the plan
   assumes). If the review wants the S10 commits re-based under the chain instead, that is a rebase, not a
   rework - nothing in S10 touched the chain's files (serve/*, docs/MONITOR aside from S6's naming).
2. The System strip keeps VRAM and Temperature tiles the web dropped (addendum 2 says nothing shown may
   disappear, so they stayed; the GPU table's All row now carries the same figures a second time). A later
   review may pick one home for them.
3. The standalone viewer has no engine log, so its loading box cannot show GB-warm percentages; if a future
   monitor flag (--log?) points at the engine log, the box fills exactly as on the foreground screen.
4. The attached viewer decides "still loading" from "no /metrics answer yet"; if a server answers /metrics while
   the model is unloaded, the numbers show with idle figures. /metrics fields carry no load-state flag today
   (the web page uses its sidebar status); a "loading" field would let the box persist - not invented here.
5. Drafts kept reads tiers' live draft_acc/draft_off else the last request's (the web's speculationView also
   names the drafter; the terminal label stays plain "Drafts kept" to keep the slot fixed).
