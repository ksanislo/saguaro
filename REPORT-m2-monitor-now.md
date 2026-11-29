# M2 - Monitor: state without geometry changes and the Now card (REPORT)

Saguaro 1.2.5, branch `saguaro/q1-m2-monitor-now` on M1's branch. Scope per PLAN: the fixed-width header state
pill and state badges, the "–" instead of removal (PLAN change 3), the Now card with one layout for 0/1/N chats
(PLAN change 4), and the "Paused" state badge (ADDENDUM 2). The Conversations/Requests tables, GPUs, System,
Context and Experts sections stay for the later changes. No servers started, no GPUs touched, no sub-agents used,
`serve/qfn_engine.py` untouched (the extractor was not needed). Matched against `ref/mockup.html`, `ref/shot-*.png`
and the real `ref/metrics-mangonel.json`.

## What changed

### PROPOSAL change 3 - state without geometry (commit 1)

`serve/web/monitor.js`, `serve/web/monitor.css`, `serve/web/components.css`.

- **The header pill is a fixed slot**: `monitorPill()` shows a state word and a count only -
  `Writing · 2 chats` / `Reading · 1 chat` / `Paused` / `Queued · 3` / `Idle` - in `min-width:156px`
  (`.mon__acts .pill`, phone: 0); the dot pulses only while the engine works (accent/info pills, the mockup's
  1.6 s pulse on app.css' keyframes). The connection states (server down / key / unloaded / switching / updating /
  reloading / connecting) keep sidebar.js `status()`'s wording unchanged, and the pill is scoped to the Monitor
  header, so chat-view/models pills keep their look. Verified over the mangonel payload and synthetic states.
- **The state badge is a fixed 84px slot**: `.badge.st{width:84px;justify-content:flex-start}` next to the other
  badge rules in `components.css` (the word ellipsises via `.badge__t`), used by the new `StateBadge` component.
- **The "Paused" state badge (ADDENDUM 2)**: a request with `paused_for_priority` (its own or the aggregate one)
  reads `Paused` (warn, same 84px slot as Thinking/Idle) instead of its own state, with the tooltip
  "paused for a normal request · resumes after the model goes idle"; the sentence "paused for a higher-priority
  request ·" is gone from the detail line. (The idle rule's own seconds - `SAGUARO_PRIORITY_IDLE_S`, the tooltip's
  "N s" - are not in /metrics; see open questions.)
- **"–" instead of removing anything**: the pill counts never read "0 chats"; every slot the new Now card has
  renders its inapplicable value as "–" in place (rate, meta, clock), and the counter shows a zero, muted.

### PROPOSAL change 4 - the Now card (commits 2 and 3)

`serve/web/monitor.js` (`RightNow` → `Now`, `chatsModel`), `serve/web/monitor.css`.

- **One layout for 0, 1 or N chats** (`aria-label="Now"`, head "Now" + "N slots" from `context.capacity.slots`):
  - the **counter strip** `.counters`: Writing / Reading / Queued from `live.writing` / `live.reading_n` /
    `live.queued` (a zero shows muted; `live.queued` counts the stepped-aside requests too, so "Queued includes
    them" holds); the per-row counts in `chatsModel().n` stay as the fallback for a server without those fields.
  - **fixed-height rows** `.nrow`, the mockup's grid `84px | 1fr | auto | 44px` with rows `22px | 18px`:
    line 1 = state badge, `#conv` plus the conversation's first words (ellipsised, leading quote stripped),
    tok/s in a `slot w5` (writing: decode 1 dp; reading: its own prefill 0 dp; paused/queued: "–");
    line 2 = the 4px progress `.nmeter` (info-tinted while reading), `generated / max` (or `read / total`)
    compact in `slot w6` with the dim "/ max" suffix, and the elapsed `clock()` `m:ss`, muted.
  - the **U5 read heartbeat** moved from the deleted single-chat card onto the read row: a mostly-cached read
    shows `staging · done / new` in the meta slot ("staging · " stays pinned by test_read_heartbeat).
  - the **empty state**: one centred line in the same box - `Nothing running` / `last answer 1,497 tokens ·
    29.2 tok/s · 0:57` (matches the mockup), `no request yet` without a server history, and the Reloading line
    while a context reload runs. The kv list ("Answers at once", "Waiting") and the "+N more" fold are gone.
- **The card's height follows Throughput**: `.mon__top` is `grid-template-columns: minmax(0,1fr) 360px` with
  `align-items:stretch` (one column below 1020px, where the list keeps its natural height again), and
  `.nlist{flex:1 1 0;min-height:0;contain:size;overflow-y:auto}` - more chats scroll inside the card; the top row
  of the page never changes height. The old `.now`/`.now__chat`/`.bar`/`.kv` rules and `.card--side` are deleted;
  the row keeps the old bar's aria (the meter carries the progressbar role and label) and the priority/Turbo tags
  that lost their column live on in the row's tooltip until the ADDENDUM's priority/flags columns come.
- **`chatsModel`** keeps the stable order (oldest start first, so rows never reorder on a tick) and the state
  counts, and returns them for 0, 1 or N chats (`{rows, n}` - `summary`/`shown`/`more` deleted).
- Commit 3: the mockup's `.meter` is named `.nmeter` here - `app.css` already spends `.meter` (loads before
  `monitor.css`) on the chat header's context meter, and `.mon__acts .pill` gives its 156px back at phone width.
- A follow-up commit renames the card in the eight `serve/server.py` comments/docstrings that said "Right now"
  (comments only, no code).

### Tests touched

- `serve/test_right_now.py`: `PageChatsModel` re-pinned to the new `chatsModel` (order `[7,4,3,2,8,6,5,1]`
  unchanged; `n = {writing:4, reading:2, queued:2}`; one chat now returns one row instead of `null`; nothing
  returns zero rows/counts; the "+N more" fold expectations are gone). The file docstring says "Now" now.

## Files

`serve/web/monitor.js`, `serve/web/monitor.css`, `serve/web/components.css`, `serve/test_right_now.py`,
`serve/server.py` (comments only). Commits: "Monitor redesign 3", "Monitor redesign 4", the `.nmeter`/phone-pill
fix, the comment rename, plus this report. `serve/qfn_engine.py`: not touched; `lib.js`: not touched (M1's
`compact`/`clock` were exactly what the rows needed).

## Tests run (one module at a time) and results

| Module | When | Result |
|---|---|---|
| `serve.test_dashboard` (91) | baseline and after every step | OK |
| `serve.test_server` (186) | baseline and after every step | OK |
| `serve.test_right_now` (7) | after (updated pin) | OK |
| `serve.test_read_heartbeat` (19) | after ("staging · " still pins, on the read row) | OK |
| `serve.test_new_engines_ui` (38) | after | OK |
| `serve.test_conversations` (14) | after | OK |
| `node tools/test_helper_dashboard.mjs` | after | PASS |

Rendering verified in Node by walking/rendering the real `MonitorPage`/`Now` over `ref/metrics-mangonel.json`
plus synthetic reading/idle/nothing/paused/queued states: the mangonel card reads
`Writing 2 · Reading 0 · Queued 0` with rows `Thinking #11 … 21.7 136 / 32.0k 0:11` and `… #10 … 27.9 46 / 32.0k
0:06`, the staging read `staging · 7.39k / 18.0k`, and the empty card `last answer 1,497 tokens · 29.2 tok/s ·
0:57` - all matching the mockup's text; no string appears or disappears between states.

## Open questions

- **Paused tooltip**: ADDENDUM 2 wants "resumes after N s idle", but the idle rule's seconds
  (`SAGUARO_PRIORITY_IDLE_S`, default 5) are not in /metrics, so the tooltip says "resumes after the model goes
  idle". Putting N in needs a small server-side field (out of this page-only scope).
- **Priority/Turbo left the Now rows**: the fixed-row design has no column for them and the mockup shows none;
  ADDENDUM 1/3 (fixed priority column, flags column) are another task's. Until then the row's tooltip keeps what
  the tags said. The pill's states go in the order `Reading` > `Writing` > `Paused` > `Queued` > `Idle`, so a
  busy engine with something waiting still reads `Writing · N chats` (the old status() showed "N queued" then).
- **Queued counter source**: `live.queued` (which counts a request that stepped aside back into the queue) is
  authoritative, so a paused answer shows in both its row and the Queued counter - as the ADDENDUM asks
  ("Queued includes them"); the row-count fallback `chatsModel().n` cannot see those, and only applies to a
  server without `live.queued`.
- The header's static model line (the mockup's `Qwen3.8 Flash Next · UD-Q4_K_XL · …`) is PROPOSAL change 8; the
  subtitle still stands here.
