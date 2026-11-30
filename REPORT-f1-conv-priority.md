# F1 - Per-conversation priority, set from the Monitor (REPORT)

Saguaro 1.2.5, branch `saguaro/q1-f1-conv-priority` on M5's branch. Scope per PLAN: ADDENDUM 4's control and
its server - a per-conversation priority override keyed by the id the Conversations card shows, beating each of
that conversation's requests' own `"priority"`, taken by a running answer at its next pause point through the
existing machinery (FIFO grants, `step_aside`/`can_pause`, the idle rule), kept while the conversation is in a
slot or parked and gone when it leaves the cache; `POST /api/conversations/<id>/priority`; the conversations
rows' `"priority"` / `"priority_set"`; the H/N/L badge in Conversations becoming a 3-way hover/tap control
with the "set here" dot; docs. No servers started by hand (the tests' in-process `serve(port=0)` as the
existing tests do), no GPUs touched, no sub-agents, `serve/qfn_engine.py` untouched and no hand-edit of it -
`engines/qfn` needed no change and the extractor was not run. `ref/mockup.html` carries no priority control at
all (it was written before the P column shipped), so the control is designed from the design tokens with the
fixed-table rules kept. The real `ref/metrics-mangonel.json` (conversations rows with no row-level `priority`)
is what the UI renders for "the old server", and it pins the page-logic half.

## What changed

### The conversation's own level, in the queue (commit f983a49d8)

`serve/server.py`. PROPOSAL's request-priority rules (R122) keep working unchanged; this adds the one level
that outranks them for a conversation.

- **`Conversation.priority`** (`None` = none set): the override lives on the conversation's row in
  `self.convs`, keyed by the id `/metrics` already shows. `run()` applies it after `_conv_open`, inside
  `status_lock`: `prio = stat.conv.priority` when set - so it beats the body field, the `X-Saguaro-Priority`
  header and the config default for this turn and every turn the row lives through. "Kept while it is in a
  slot or parked, gone when it leaves the cache" is exactly the row's life: `_conv_prune` drops idle rows
  (`conv_idle_s`) and the LRU's overflow, and the override goes with the row - a parked conversation keeps
  it, its next turn still runs at it, and after it is gone `set_conv_priority` 404s and the requests' own
  levels apply again.
- **A running answer takes it at its next pause point.** `_sliced` no longer captures the request's level
  once: it re-reads `stat.prio` at the top of every tick (both the read tick and the token tick run their
  `step_aside` decision at the level the conversation holds NOW), and a mid-answer set moves the request's
  FIFO claim with it: `FairLock.regrade_held(p)` flips this thread's `_held` entry to the new level,
  `stat.fifo_prio` tracks the level the current grant / place-in-line was taken at, and `_turn(..., stat=)`
  gives the place back at `stat.fifo_prio`. The (level, thread) pairs - the idle rule's "nothing normal or
  high runs", `_last_normal`'s victim choice, `_unhold` finding the giver's own entry - therefore keep
  finding the entry, and a release never looks for a level the grant no longer wears. The regrade happens
   at the tick top, before any step-aside decision: the pause line's `highest_active()` then names the level
   the answer really stepped aside for, not its own stale one. A level set moves EVERY turn the row
   carries - a set updates the `stat.prio` of each turn queued or running on that row, its newest or an
   older one still in line (round-1 finding 3: only `c.stat` was told, and `_conv_open` hands that to the
   latest request, so an older queued turn ran its whole turn at its request's own level). A request's
   queue ENTRY is never written from the API thread: it keeps the claim it was made with, and the turn
   moves there at its own first pause point, on its own thread, like a running one.
- The tick-top regrade rides in the tests commit (a0802c6a5) - it came out of writing the forward race.

### The API and the /metrics fields (same commit)

`serve/server.py`.

- **`Service.set_conv_priority(cid, value)`**: `priority_level(value)` first (the three names, anything else
  the same `ValueError` a request's field gets - checked before the id, so nothing half-happens), then under
  `status_lock`: unknown id → `None` (404); else the row records the level and every turn it carries -
  queued or running, its newest or an older one still in line - has `stat.prio` / `stat.priority` moved
  now (`_sliced` re-reads them; the FIFO claim follows at the pause point). Returns the row's new state,
  which is the POST's body.
- **`POST /api/conversations/<id>/priority`** with `{"priority": "high"|"normal"|"low"}`: behind
  `_authorized` like every POST in this handler (401 before the route when the server has a key and none
  came; no gate when none is configured - the same reading of "API key required" every other endpoint
  uses, and the Monitor posts with the key from its Settings through `api()`); a wrong or missing level
  400 naming the three, an id the cache does not have 404 naming the id, a row now gone from the cache 404.
- **`/metrics live.conversations[]`** gained `"priority"` (the level the row runs at: the conversation's own
  when set, its running turn's otherwise, `null` for a parked row with neither) and `"priority_set"` (an
  override is set - the dot). ADDENDUM 1's "conversations need a `priority` field (task f1 adds it)" is
  what that closes: the column M5 shipped stops showing "–" when there is something to show.

### Tests (commit a0802c6a5)

`serve/test_priority.py` - two new classes, 6 tests (80 → 86 in the module; the round-1 fix round adds the
older-queued-turn race below, 87).

- `ConversationPriority` (races through the service, the ResumingEngine pattern): precedence forward - an
  answer whose request says HIGH is cut for a running normal once its CONVERSATION is set low mid-answer
  (the seam stays intact, the pause line says `a low answer paused` / `for a normal-priority request`, the
  FIFO ends balanced); precedence reverse - a LOW answer that would step aside for the waiting normal
  (capacity 1) is set HIGH and never cut, completes in one engine call, and gives its place back at the
  moved level (`_held` empty, nothing leaked); every turn of the row (round-1 finding 3) - with two turns
  of one conversation queued behind a blocker the set moves BOTH stats' decision level (the older one is
  not `c.stat`) while their claims' levels stay, and the FIFO ends balanced; expiry - the row carries the
  level and `priority_set`,
  `_convs_list` says so, a bad level raises, and when the row leaves the cache the level is gone and
  setting it returns `None`.
- `ConversationPriorityApi` (in-process `serve(port=0)`, real HTTP): the running row's `priority`/
  `priority_set` before and after the POST and the exact 200 body; the parked row keeps its level and loses
  it with the cache, then 404s; the 400 for a bad or missing level (checked before the id) and the 404 for
  an id never opened; the key gate (401 before the route with a key set, the normal answer with the key).

### The Monitor's control (commit 5af2c37d5)

`serve/web/monitor.js`, `serve/web/monitor.css`, pinned in `serve/test_dashboard.py`.

- **`PrioCell`**: the badge in a Conversations row (`convPrio`: the conversation's own level when set here,
  its running turn's otherwise, "–" with nothing - an older server's payload still renders) is now a
  button; the H / N / L choices sit beside it and show on hover, focus-within or tap (`is-open`), one
  control open at a time (module-level, like a menu). A pick `POST`s `api/conversations/<id>/priority`
  through `api()` (the Bearer key from Settings, lib.js unchanged) and is error-toasted; on the reply the
  row shows the new level and the dot at once, and the next `/metrics` tick confirms the same values - the
  server stays the truth.
- **The fixed-table rules (PROPOSAL change 4, ADDENDUM 1) hold**: the column stays the fixed 28px and the
  row its 40px - the choices are absolute and open RIGHT, inside the row's own box. An absolute box is
  clipped by every `overflow:hidden` cell between it and its containing block, so the P cell - whose only
  content is the control, nothing to ellipsize - is the one td set to `overflow:visible`
  (`.t-conv td:first-child`); every other cell keeps the ellipsis rule, nothing else on the page moves, and
  inside `.twrap`'s sideways scroll at the phone width the choices open into the table's 820px, never out of
  the scroll box.
  Only existing `--st-*` tokens (surface, line-strong, shadow-soft, accent, r-pill), light + dark from the
  pair; `tokens.css`/`components.css` needed no change, and no formatter from `lib.js` was new.
- **The "set here" dot**: a 5px accent dot on the badge's corner (`prio__set`, ringed in the surface so it
  reads on any badge) only when `priority_set` - "this row's level was set here, not read off a request" -
  with its own tooltip. The `P` header's tooltip now says what the column does and the stale
  "until the server reports one" comment is gone.
- **Page-logic tests** (node, `serve/test_dashboard.py`): `test_the_conversation_and_request_tables_are_fixed`
  stays the fixed-table pin, its payload now riding a live row at the turn's own level and an On disk row
  with a set-here override (new pins: the control, the turn-level badge, the dot, the is-on choice); the new
  `test_the_conversation_priority_control_is_three_way_and_set_here` renders `PrioCell` directly and pins
  the three letters, the `aria-pressed`/`aria-expanded`/`aria-haspopup` states, the group label, the dot
  only on an override, "–" bare, nothing `is-open` at render, and `convPrio` as the pure model. The node
  helper `tools/test_helper_dashboard.mjs` touches no conversation/priority code and passes unchanged.

### docs/SETTINGS.md (commit d983779e0)

A paragraph after Request priority: the POST with the three names and its 400/404/401, the override
beating the requests' own levels and sticking while the conversation is in a slot or parked (gone with the
row), a running answer taking it at its next pause point with its queue claim moving there, and the
`priority` / `priority_set` fields with the Monitor's control.

## Tests

One module at a time, as the plan names them: `serve.test_priority` 87 OK (86 plus the round-1 finding-3
race), `serve.test_server` 188 OK,
`serve.test_dashboard` 98 OK (97 + the new control test), and `node tools/test_helper_dashboard.mjs .` PASS.
`serve.test_conversations` (14, not named by the plan but the module whose `/metrics` conversation-row
contract this change extends) was run as a precaution and passes without edits. No pinned string outside
the two dashboard tests changed. `serve/qfn_engine.py` untouched.

## Decisions and open questions

- **"API key required"** is read as every other endpoint reads it: `401` when the server has a key and the
  request carries none, no gate when no key is configured (a keyless local server keeps working, the
  Monitor sends its Settings key). Pinned in `test_the_endpoint_is_behind_the_api_key`.
- **The control has no way to clear an override, and a pick of the shown letter posts too** (round-1
  finding 2's conscious half): the plan gave the endpoint exactly the three names, so un-setting is an API
  change it did not ask for, and setting a level equal to the requests' own achieves the same run-level
  with the dot on. The other half was a bug-shaped no-op: the shown letter is the running turn's own level
  without an override, so tapping it - the pin, "make this level stick" - now POSTs like any other pick.
- **A live row's `priority` without an override is its running turn's level** (the request's own), not
  `null` - the badge then shows the level the conversation is actually running at, and `priority_set`
  (the dot) is what says it was set here. An idle row with no override is `null` → "–".
- **A finished request row after a mid-answer set** says the level the answer last ran at (`stat.priority`
  moves with the override) - the row reports the level it answered at, which is the level the override
  made it; the request's own field is not stored separately anywhere today.
- **Queue entries are never re-graded from the API thread.** A request that was already waiting when the
  level was set keeps its claim's level until its own first pause point; only the running grant moves,
  on its own thread, under the FIFO's lock (`regrade_held`). This keeps the (level, thread) pairing and
  the `_yields` claim counting intact. What the set *does* write, for every turn the row carries and not
  just its `c.stat` (round-1 finding 3's fix - the older queued turn used to be left out, running its
  whole turn at its request's own level), is the turn's decision level `stat.prio`: a waiting turn's
  step-aside decisions after the grant are already at the new level from its very first tick, and its
  claim moves there with the first `regrade_held` that follows.
- **The idle rule keeps counting honestly**: a LOW answer brought to HIGH starts the idle grace when it
  finishes (it ends as the level it ran at); a HIGH answer pushed to LOW does not step aside until its
  next tick - the plan's "next pause point" is exactly that tick, and the tests pin both halves.
- **The control's placement** (choices opening right, inside the row) is the one that keeps every fixed-
  geometry rule true at once - up/down popovers would clip against the card edge or the sticky header, and
  `position:fixed` would need JS positioning. It matches the mockup's language (pill, tokens, shadow-soft)
  as closely as a control the mockup never drew can.
- **`engines/qfn`'s own standalone page is out of scope**: it talks to its own metrics and never showed
  the Conversations card; the shared `serve/server.py` is what changed, so nothing needed re-extracting.
