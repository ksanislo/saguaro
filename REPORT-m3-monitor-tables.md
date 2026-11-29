# M3 - Monitor: Conversations and Requests as fixed tables, priority + flags columns (REPORT)

Saguaro 1.2.5, branch `saguaro/q1-m3-monitor-tables` on M2's branch. Scope per PLAN: PROPOSAL's change list
item "4 - Every table" (the plan's Change 5) - fixed-layout Conversations and Requests tables plus the totals
footer strip - with the priority badge column (ADDENDUM 1), the flags column (ADDENDUM 3) and the "On disk"
conversation state (ADDENDUM 5). The GPUs, System, Context and Experts sections stay for the later changes.
No servers started, no GPUs touched, no sub-agents used, `serve/qfn_engine.py` untouched (the extractor was
not needed). Matched against `ref/mockup.html`, `ref/shot-*.png` and the real `ref/metrics-mangonel.json`.

## What changed

### Conversations as a fixed table (commit 1)

`serve/web/monitor.js` (`Conversations`, new `convState`/`convFold`), `serve/web/monitor.css`.

- **`table-layout:fixed` with a `<colgroup>`** - Prio 28 | State 100 | Conversation 1fr | Turns 64 |
  Context 84 | Cache 76 | Output 120 | tok/s 76 | Time 76 | Flags 56, `table.t` rows 40px, every cell
  `nowrap` + `text-overflow:ellipsis`, sticky header, `min-width:820px` inside `.twrap` (phones scroll
  the fixed table sideways, it never reflows). The PROPOSAL's fixed columns came over with the ADDENDUM's
  two narrow ones beside them. (The vendored htm has no void-element list: the `<col>` tags must be
  written `<col/>` or they silently nest the rest of the table - found while rendering, pinned by the
  page-logic test.)
- **The meta line became columns**: the old "turn 6 · 334,149 tok · 3.9 GB cache" under the name is the
  Turns, Context (`compact()`) and Cache (1-dp GB) cells; Output is the running turn's meter +
  `generated` compact (the mockup's `.cprog`) or "448 out" for an idle row; tok/s is tok/s only - a
  reading row shows its prefill rate in the same slot, the "Reading" badge says which - an idle row its
  last turn's decode rate with the old full sentence as tooltip; Time is `clock()` m:ss running,
  `agoShort()` ("2m", "47m", "1h 32m", muted) idle, "–" when neither applies. Nothing is inserted or
  removed as the state changes.
- **Five rows plus a disclosure, stable order**: `convFold` keeps the server's order (active first, then
  by last turn - it shifts only when a turn ends, never on a tick), shows five rows with active first and
  parks the idle rest in a hidden second `<tbody>` behind "Show N more idle" / "Show fewer" (the mockup's
  `.more-rows` / `.show-more` rules). The card sub reads "2 active · 10 in slots or parked".
- **The priority column (ADDENDUM 1)**: the narrow fixed slot with `PrioBadge` - H accent / N plain / L
  muted, a muted "–" when the row carries no priority. Requests have it from `requests[].priority`;
  a conversation shows "–" until task f1 adds the per-conversation `priority` field, so the column is
  there and empty rather than coming and going.
- **The flags column (ADDENDUM 3)**: `flagList` reads up to three of Turbo (`turboBadge`), images
  (`images`), tool calls with their count (`tools`/`tool_calls`), a tripped loop guard (`loop_guard`),
  drafting off (`spec_off`) and a thinking level (`thinking`) from the row's turn (Conversations) or the
  request (Requests); the column keeps its 56px whatever is set, "–" when nothing is on.
- **The "On disk" state (ADDENDUM 5)**: a conversation whose `state` value is `on_disk` is an "On disk"
  row (warn, the fixed 84px slot) with the tooltip "written out to disk: dropped from RAM under pressure,
  its next turn reads it back" - visible, not gone; `convState` also carries the stepped-aside turn's
  "Paused" badge (ADDENDUM 2) into this table.
- The old `.conv__who`/`.conv__meta` rules went with the meta line.

### Requests as a fixed table + the totals footer strip (commit 2)

`serve/web/monitor.js` (`Requests`, `totalsLine` → `totalsStrip` + `TotalsStrip`), `serve/web/monitor.css`.

- **Fixed layout with a `<colgroup>`**: Prio 28 | Time 88 | Status 96 | API 76 | Prompt 1fr | Reused 76 |
  Prefill 76 | Output 70 | Decode 70 | VRAM hit 76 | Took 64 | Flags 56, `t-req min-width:900px`, the same
  40px ellipsised rows; "Show all 500" now scrolls the fixed rows inside `.twrap.is-all` (the old
  `.table-wrap`/`.table` rules stay for the Models page, `.table-wrap.is-all` - the requests card's only
  user - went).
- **Status is a dot plus a word with no pill for a finished answer** (`dot d-ok` + "Done", the mockup's
  `.dot` rules); the pill stays for the states that are not "Done" (Max tokens / Stopped / Closed /
  Error, and a muted dot for an unknown finish). **API got its own muted column**; the old Loop guard and
  Turbo pills left the status cell for the flags column (the `TurboBadge` pill - it came and went with
  the answer and moved the row - is deleted), so the whole row is fixed-width.
- **Reused is a percentage** (share of the prompt the cache held, 1 dp, `99.5<span class=u>%</span>`)
  and **Took is `clock()`'s m:ss** (`0:57`, `6:15`); Prompt/Prefill/Output stay the exact numbers, Decode
  1 dp strong, VRAM hit 1 dp in a slot. `requests[].priority` shows in the Prio column.
- **`totalsLine`'s one 6-to-10-clause sentence became `totalsStrip`** (exported, pure): a `.foot` strip of
  fixed label/value pairs - `Since Sat 15:31 · Read 798k at 241 tok/s · Reused 115M · Written 441k at
  51.0 tok/s · Loop guard 1 repeated tool call` - compact token counts, the loop guard's full story (what
  it cut, blocked, collapsed) in that item's tooltip, `Loop guard off` when it is off, and no strip at all
  for a server with no history. Over the mangonel payload the items come out exactly as the mockup's.

### Page-logic test (commit 3)

`serve/test_dashboard.py` - `PageLogic.test_the_conversation_and_request_tables_are_fixed`: the pure
helpers (`convFold`/`convState`/`priorityTag`/`flagList`/`totalsStrip`) and the real `MonitorPage` rendered
in Node (preact hook context via the existing wrapper pattern) over `ref/metrics-mangonel.json` plus a
synthetic state - pins the five-row fold `[11,10,5,4,9]`/`[8,3,7,6,1]`, `On disk`/`Paused`, H/N/L, three
flags at most with the tool count, `dot d-ok + Done`, `95.0%`/`99.2%` Reused, `0:12`/`6:15`/`0:57` Took,
the strip's exact text and its tooltip, and the "No requests yet"/no-strip empties. No pinned strings of
existing tests changed (nothing pinned the old table text - grepped).

## Files

`serve/web/monitor.js`, `serve/web/monitor.css`, `serve/test_dashboard.py`, this report. Commits:
"the Conversations table is fixed (Monitor redesign 5)", "the Requests table is fixed too", "the fixed
tables get their page-logic test". `lib.js`: not touched - M1's `compact`/`clock`/`agoShort` were exactly
what the columns needed. `tokens.css`/`components.css`: not touched - only `--st-*` tokens were used and
the fixed `.badge.st` slot already lives there. `serve/server.py`, `serve/qfn_engine.py`: not touched.

## Tests run (one module at a time) and results

| Module | When | Result |
|---|---|---|
| `serve.test_dashboard` (91) | baseline, before any edit | OK |
| `serve.test_server` (186) | baseline, before any edit | OK |
| `serve.test_dashboard` (91) | after the Conversations table | OK |
| `serve.test_dashboard` (92, with the new test) | after each of steps 2 and 3 | OK |
| `serve.test_server` (186) | final | OK |

Rendering verified in Node (scratch, then pinned by the new test): the Conversations card over the
mangonel payload reads `2 active · 10 in slots or parked` with rows `#11 Thinking … 6 · 334k · 3.9 GB ·
136 · 21.7 · 0:11` and idle `#5 … 448 out · 31.2 · 2m` behind "Show 5 more idle"; the Requests rows read
`N · 04:59:02 · • Done · OpenAI · 103,383 · 99.2% · 200 · 1,497 · 29.2 · 95.9% · 0:57`; the strip reads
`Since Sat 02:31 PM · Read 798k at 241 tok/s · Reused 115M · Written 441k at 51.0 tok/s · Loop guard 1
repeated tool call` - all matching the mockup's text, and no cell appears, disappears or changes width
between states.

## Open questions

- **On disk is page-ready, the server has no such row yet.** ADDENDUM 5 says the state comes "from the
  conversation's state value", and `convState` renders an "On disk" badge for `state: "on_disk"`; but
  `serve/server.py`'s `_live_conversations` only ever says `waiting/reading/thinking/tool/writing/idle`,
  and QFN's disk state is in its `sess_json` (surfaced as `engine.sessions` counts, and as
  `{"state":"on_disk"}` items in serve/test_dashboard.py's fixture). The dropped-under-pressure
  conversation keeping its row with `state:"on_disk"` is server-side work (like f1 for priority); until
  then the badge is dormant, "–"-free and geometry-safe.
- **Priority and flag fields**: the conversation Prio column shows "–" until task f1 adds the
  per-conversation `priority` (ADDENDUM 4's hover control comes with it); the flags column reads
  `images`, `tools`/`tool_calls` and `thinking` when the request row grows them (today's rows carry
  `turbo`, `loop_guard`, `spec_off` and `priority`). `live.priority`'s Now-row badge (ADDENDUM 1 also
  names the Now rows) is outside this plan's two tables - the Now rows keep the M2 tooltip.
- **Cache precision**: the Cache column shows one decimal GB (the mockup's `3.9`/`0.5`); tiny caches
  round to `0.0 GB` rather than switching unit - the exact bytes are in the Context card's details.
- **Idle-row ordering** stays the server's LRU (its `reversed(self.convs.values())`), which is "by last
  turn"; a conversation resumed out of that order re-sorts only at turn ends, as required.
