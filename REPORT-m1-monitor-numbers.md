# M1 - Monitor: stable numbers and the throughput card (REPORT)

Saguaro 1.2.5, branch `saguaro/q1-m1-monitor-numbers` off `dev`. Scope per PLAN: PROPOSAL changes **1** and **2**
only (the Now card, tables, GPU/System/Context/Experts sections are changes 3-8 and were left alone).
No servers were started, no GPUs touched. No sub-agents used.

## What changed

### PROPOSAL change 1 - stable formatters + fixed-slot CSS (commit 1)

`serve/web/lib.js` - four new helpers next to the old ones (the old `fmt`/`rate`/`ago` stay for the other pages):

- `compact(n)` - a large count at three significant digits: `334212 -> "334k"`, `1621000 -> "1.62M"`, `1234 -> "1.23k"`.
- `clock(s)` - a duration the clock way: `66 -> "1:06"`, `5125 -> "1:25:25"`, `null -> "–"`.
- `agoShort(s)` - an age at its shortest: `42s`, `47m`, `1h 34m`.
- `mbps(mb)` - a transfer rate's number, **always MB/s**, 0 decimals, thousands separators
  (`1740.6 -> "1,741"`); the unit sits in the slot's `.u` (never a silent switch to GB/s like `rate()`).
  Its call sites (the GPU rows, the System tiles) come with changes 5 and 8; the helper is in place now.

`serve/web/monitor.css` - the fixed-slot utilities, rule-for-rule from `ref/mockup.html`:
`.slot` (inline-block, right-aligned, nowrap, `tabular-nums`), `.w4`-`.w7` (`min-width: Nch` - with tnum a `ch` is
one digit), `.lbl` (11.5px, 600, `.06em`, uppercase, muted, ellipsised) and `.u` (`.78em` muted unit).
Only `--st-*` tokens are used; light and dark inherit them, so both themes work.

### PROPOSAL change 2 - the Throughput card (commit 2)

`serve/web/monitor.js`, `Throughput()` rewritten; `serve/web/monitor.css` `.speeds`/chart/KPI rules.

- **Fixed labels with the unit in them**: "Decode · tok/s" / "Prefill · tok/s" (uppercased by `.lbl`). The state
  sentences ("engine total, 2 chats writing" / "writing now" / "reading the prompt" / "last request" /
  "waiting for a request" / "restoring 331,397 cached · reading 1,603 new · staging" / "not reading" - the
  PROPOSAL's worst offenders) are gone; the state lives in the header pill and the Now card, and a mostly-cached
  read's stage and done/new are already on its Now row (U5 heartbeat). The Prefill slot keeps "–" while a restored
  read only stages.
- **Hero grid** `minmax(0,1.25fr) minmax(0,1fr)`; the big figure is a `.slot` (min-width 4.1ch / 4.6ch) with
  nothing after it - "52.0", "106.8" and "–" all hold the width, so the unit can never shift.
- **One fixed-height (18px, ellipsised) sub-line per hero, always the same template** - the conditional
  " · all chats together 106.8" suffix (`eNote`/`peNote`) is deleted; "peak" and "all chats" are permanent slots
  that show "–": Decode `{n} chats · peak {x} · all chats {y}` while writing, `last {z} · peak {x} · all chats {y}`
  otherwise; Prefill `{n} chats · peak {x}` while reading, `last {z} · peak {x}` otherwise. One unit and one
  precision a slot (decode/peak 1 dp, prefill 0 dp). The peak prose (P124v: single-answer vs engine-sum peaks,
  with times) moved to the hero's `title` tooltip, unchanged in substance.
- **Chart**: 84px with faint gridlines and the `60 s ago … now` caption; the "No activity in the last minute"
  empty state stays.
- **KPI strip**: a 4-column grid with dividers (`.kpis`/`.kpi`), replacing the auto-fit `.stats`: **Time/token**
  (1 dp, ms), **VRAM hit** (1 dp, %), **Drafts kept · <drafter>** (0 dp, % - the drafter name moved into the
  label, the "30 of 66 drafted" detail into the tile's tooltip; off renders "off", nothing-drafted yet "–"),
  **Requests**. The `stat__note` lines are gone. Phone (<=767px): 2x2 with the mockup's divider rules.
- Verified rendering in Node over the real `ref/metrics-mangonel.json` plus reading/idle/nothing-yet/off/
  waiting states: writing gives `52.0`, `2 chats · peak 71.7 · all chats 106.8`, `last 200 · peak 1,578`,
  `TIME / TOKEN 16.3 ms`, `DRAFTS KEPT · MTP`, `REQUESTS 743` - matching the mockup's text; nothing appears or
  disappears between states.

### Tests touched

- `serve/test_read_heartbeat.py` (`test_the_server_marks_the_heartbeat_fields_on_the_live_view`): it pinned the
  deleted sentence `"cached · reading"` in monitor.js - it now pins `"staging · "` (the heartbeat on the Now rows),
  asserts `read_states` is still read, and asserts the old sentence is *gone*.
- `tools/test_helper_dashboard.mjs`: **pre-existing breakage** (unrelated to this task): it failed at baseline too,
  because `lib.js` evaluates `navigator` at import and the stub had none. Added the `navigator` stub; it passes
  again and now actually exercises monitor.js.
- `serve/server.py`: one stale comment (it described the deleted "restoring N cached · reading M new" label);
  code untouched. `serve/qfn_engine.py` was not touched and the extractor was not needed.

## Files

`serve/web/lib.js`, `serve/web/monitor.css`, `serve/web/monitor.js`, `serve/test_read_heartbeat.py`,
`tools/test_helper_dashboard.mjs`, `serve/server.py` (comment only). Commits: one per change ("Monitor redesign 1",
"Monitor redesign 2"), plus this report.

## Tests run (one module at a time) and results

| Module | When | Result |
|---|---|---|
| `serve.test_dashboard` (91) | baseline and after | OK |
| `serve.test_server` (186) | baseline and after | OK |
| `serve.test_read_heartbeat` (19) | baseline and after (updated pin) | OK |
| `serve.test_right_now` (7) | baseline and after | OK |
| `serve.test_new_engines_ui` (38) | baseline and after | OK |
| `serve.test_conversations` (14) | baseline and after | OK |
| `node tools/test_helper_dashboard.mjs` | baseline FAIL (missing navigator stub), after the stub fix | PASS |

## Open questions

- The mockup's Prefill sub-line reads `1 chat · peak …` while reading (the PROPOSAL text says `last {x} · peak {y}`
  unconditionally); I followed the mockup, with a fixed template per state. If the PROPOSAL wording is the one
  wanted, it is a one-line change.
- `mbps()` currently returns just the number (the unit goes in the slot's `.u`); changes 5/8 decide the final call
  sites. The old `rate()`/`ago()` still appear in the GPU/Hardware/Tiers/Conversations cards, which is exactly what
  changes 4-8 replace - removing them now would mean rewriting sections this plan does not cover.
- The `stat__note` CSS rule is kept: the Requests and Context cards (later changes) still use it today.
