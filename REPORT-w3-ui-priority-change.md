# W3 (1.2.6, Ken 11-26) - the web UI can change the priority of a waiting or running conversation

Four commits on `dev`, no GPU touched, nothing in `engines/` moved: the endpoint now moves a WAITING request in
the queue and is bounded by the caller's key ceiling, the H / N / L control sits on the Monitor's Conversations
row *and* in the chat's header, and the page knows which conversation a chat is because the server says so in the
answer's own stream.

| commit | part |
|---|---|
| `c7ae5dc7e` | 1. server: the waiting turn's move, the key's ceiling |
| `337d2b923` | 2. UI: the chat header's control, `strata_conv`, the capped message |
| `dc21d6e24` | 3. tests: the endpoint and the ceiling, the queue reordering, the header control's state |
| `0d21d61d1` | 3. docs: SETTINGS.md, USING.md, CHANGELOG.md |

## 1. The server (step 1)

f1 had left the endpoint half-built: it wrote `Conversation.priority`, which is what a conversation's *next* turns
run at, and nothing else. Two gaps, both closed:

**A waiting request's place.** The queue entries of `FairLock` carry a `tag` now - the request's `RequestStat` - on
`acquire` (`serve/server.py:508`), `enqueue` (`:543`) and `yield_place` (`:684`), which is what makes a place
findable from the conversation. `FairLock.regrade_queued(tag, p)` (`:598`) finds that entry in `_queue`, puts it
where the new level belongs and says whether it was still waiting at all; `regrade_held` (`:581`, f1's) is
untouched, so a grant a runner already holds still moves at its pause point and never under the runner's feet.
`Service.set_conv_priority(cid, value, ceiling=None, key_label=None)` (`:5447`) sets the conversation's level, and
for a turn still in the line also rewrites `stat.fifo_prio`, so the grant its entry wins is taken at the new level
and the release names it. Raising a queued turn to `high` puts it in front of the normals that arrived before it;
pushing it to `low` drops it behind them; both directions are pinned by a test.

**The key's ceiling (g9's rule).** `min(asked, ceiling)` - a key whose `max_priority` is `low` cannot raise a
conversation above `low`, and lowering is never blocked. The answer carries the level that was allowed plus
`"capped": true`; the log gets one line per key for the whole run,
`[saguaro] key 'agents': conversation priority high asked, low allowed`, and never the key itself. That wording is
`_note_priority_cap(..., what="conversation priority")` (`:3788`), a new parameter with a default, because two
tests pin the *request* line byte for byte. `_key_prio_cap()` (`:9306`) is now the single reader of the authed
key's `max_priority` and label - the request path and the route (`:9115`) both ask it, so the two cannot drift.

**Locking.** The FIFO is never touched while `status_lock` is held: the turns of the conversation are collected
under `status_lock` and regraded after it releases. The new order is `status_lock → fifo._cv` and the reverse never
happens, because `FairLock` knows nothing of the `Service` and cannot reach back for that lock.

## 2. Where a live change can reach an engine (the step-1 question)

The plan asked where QFN / GLM / DS4 / MM3 / IK2 read a per-slot priority and whether a live change can reach
them. **None of them reads one.** The pipe protocol carries `BGEN` / `BRA` / `BRP` / `BRE` and no level
(`serve/qfn_engine.py`, the same shape in the other drivers); every `prio` in the CUDA and C++ is a CUDA *stream*
priority. The scheduler is the server's `FairLock`, and it is the one place per slot - QFN through `--batch`, the
others through `--parallel` - so the change reaches all five engines by the same route: `Service._sliced` reads
`stat.prio` again on every tick, and from the next tick the step-aside decisions and the grant's level follow.
Where an engine genuinely cannot give up what a slot holds mid-turn - a batch slot's prompt read on an engine that
keeps no stopped read - it lands when that turn ends, which is what both controls' tooltips say out loud.
`SAGUARO_ADMIT_SHORT_FIRST` is a length rule applied at admit and is unaffected.

## 3. The UI (step 2)

- **The chat's header** (`serve/web/chat-view.js`): `chatPrio(chat, metrics)` (`:37`) is the pure half - which row
  is this chat's, and what it says; `ChatPrio()` (`:71`) renders the Monitor's own `.pctl` / `.prio` markup, so the
  same styles, the same `aria-haspopup` / `aria-expanded` / `role="group"` / `aria-pressed` keyboard path and the
  same open/closed state on the wrapper; `setChatPrio` (`:55`) posts and reconciles. It is in both chat heads
  (`:126` desktop, `:143` phone) and renders nothing while the server has no conversation for the chat.
- **How a chat knows its conversation:** `Service.run` stamps `sampling["_conv_id"] = stat.conv.id` as the
  conversation opens (`serve/server.py:6895`) and `openai_chunks` (`:7654`) - now a thin wrapper over
  `_openai_chunks` (`:7674`) - puts `strata_conv` on the stream **once**, and only for the app's own chats
  (`req["_api"] == "web"`, which `strata_resume` marks), so an API client's chunks are unchanged. The wrapper
  closes the run in its own `finally`, which is what keeps 3.12's "closing the answer closes its run" true.
  `serve/web/chats.js` stores the id on the chat (`chat.conv`) and saves it.
- **One capped message:** `monitor.js` exports `prioCapped(j, who)` (`:42`) - "This API key may not raise a
  conversation above *X*, so … is *X*" - called by the row's control and the chat's; `app.css` opens the header's
  menu leftward (`left: auto; right: 100%`) so it cannot hang off the header's edge.

## 4. Tests (step 3)

`serve/test_priority.py`:

- `ConversationPriority._queue_line` / `_queued_behind_one_answer` - the FIFO's line read as
  (request, conversation, level), which is readable only because the entry has a tag now - one answer on a
  capacity-1 engine with N chats queued behind it, all answering the same text so who the engine takes next is who
  finishes next.
- `test_a_waiting_turn_moves_in_the_queue_the_moment_its_row_is_set_high`: the line goes `[normal, normal]` →
  `[normal, high]` at once, that stat carries `prio` / `fifo_prio` / `priority` all high while the other row keeps
  `[normal, None]`, and it is the one that finishes first; nothing is left held or owed afterwards.
- `test_a_waiting_turn_pushed_to_low_waits_behind_the_ones_behind_it`: the downward press, which is what the
  control is usually for.
- `ConversationPriorityApi.test_the_page_s_own_stream_carries_the_id_its_control_is_keyed_by`: the page's stream
  carries `strata_conv` exactly once and it is the id the Conversations rows gained from that request; the same
  request as an API client carries no such field.
- `test_a_key_ceiling_caps_what_a_conversation_can_be_set_to`: high asked on a `low` key answers
  `{priority: low, priority_set: true, capped: true}` and the row reads low + set; `normal` is above a low ceiling
  too; `low` and an uncapped key's high come back as asked; the log line is the key's *name*, once for the run; the
  key itself never appears in it. (`/metrics` asks for the key once one is configured, so `metrics()` takes
  headers; and since the class shares one Service both new tests hand the Conversations cache on clean -
  `expire_rows()`, the way the class's own first test does it.)
- one stale pin fixed in `test_every_turn_of_the_row_takes_the_level_not_just_its_newest`: it still expected the
  queue entry at `normal` after the row was raised, which is exactly the behaviour this task removes.

`serve/test_dashboard.py`: `test_the_chat_header_control_shows_the_row_and_says_why_a_set_was_capped` - over a fake
`/metrics`: nothing rendered where the chat has no conversation; the badge, the "set here" dot and the aria state
of an override; the pause-point note in all four tips and *only* while `S.busy` holds the chat; "–" plus the
left-the-cache wording when its row is gone; `chatPrio`'s four pure cases; and the POST - `api/conversations/12/priority`
with `{"priority":"high"}`, a `capped` answer writing the ALLOWED level into the row and raising the ceiling toast,
a plain answer raising nothing, and a 404 raising "no longer in the server's memory" while still handing the error
to its caller.

## 5. What was run, and with what result

CPU-only, one module at a time, stdin from `/dev/null`, `/opt/llm/saguaro/.venv/bin/python`:

| command | result |
|---|---|
| `serve.test_fair` | 14 OK (before and after the `FairLock` change) |
| `serve.test_priority` | 95 OK after step 1; **99 OK** after step 3 (the 4 new tests) |
| `serve.test_priority.ConversationPriority` + `…PriorityApi` | 11 OK; `…PriorityApi` alone 5 OK, twice, for the order the new tests introduce |
| `serve.test_dashboard` | **102 OK** (the new header test plus the two Monitor control/table tests, 3 OK, first) |
| `serve.test_server` | 214 OK |
| `serve.test_conversations` | 14 OK |
| `serve.test_responses` | 25 OK (2 skipped - no OpenAI SDK here) |
| `serve.test_stop` | 20 OK (1 skipped) |
| `serve.test_multi` | 15 OK |
| `node --check` on `chats.js`, `chat-view.js`, `monitor.js` | clean |
| `tools/saguaro/extract_qfn_engine.py` | `serve/qfn_engine.py` byte-identical - nothing here belongs in `engines/qfn` |

Three CPU-only probes in `./scratch/` stand behind the claims the unit tests cannot make about timing:
`probe_reorder.py` (the queue line `[1, 1]` → `[1, 2]`, the blocker's step-aside log, finish order chat B 0.00 s /
chat A 1.54 s / blocker 3.03 s), `probe_conv_field.py` (the page's own stream: 28 chunks, `strata_conv=1`; the same
request as an API client: none), `probe_chat_prio.py` (the header control's five states and the capped / plain /
404 paths, driven through the real page modules under node).

## 6. GPU work left to the manager

Nothing in this task ran a model, and every figure above comes from mock or fake engines. What is owed on the
reference rig:

- press a **QFN batch** answer to Low mid-answer and raise it back to High, on `--batch` where the slot is shared -
  the level should move at the next pause point and the Conversations row should read it, set-here dot and all;
- the same on a `--parallel` engine (GLM / DS4 / MM3 / IK2), where the pause points are denser;
- a **waiting** turn raised to High under load - with RAM pressure and a parked conversation in the mix, since that
  is when a place in the line and a place in RAM are different things;
- the **ceiling** over a real `api_key` object entry: an agent's low, capped key setting a conversation you started
  from your own normal key, and the one log line per key in `maya.log`;
- `tools/test_golden.py` - no engine file moved, but the step-aside path is where a mistake would show up as an
  answer that stopped short;
- the browser by eye, which no test can cover: the header control's menu near the header's right edge (it opens
  leftward now), keyboard reach (Tab to the badge, Enter to open, H / N / L), the capped toast, and a phone width
  where the header is one line.

## 7. Open questions

- **CHANGELOG placement.** The item went into the `1.2.5 (unreleased - draft)` section, next to the Monitor-rebuild
  bullet that introduced the badge-as-control. The plan's header says 1.2.6 and no 1.2.6 section exists yet; say so
  and the item moves with a new heading.
- **A chat with no row yet shows no control.** The header's control is keyed by the id the server sends *in the
  answer*, so a chat whose first answer has not started streaming has nothing to set - and, by f1's rules, no
  conversation row to set it on either. Worth a look if the Monitor is ever expected to show a chat before its
  first token.
- **`strata_conv` goes to the app's own chats only.** An API client that resumes a conversation by id gets no such
  field, deliberately (its own headers already name the conversation). If a second page wants it, it is one
  condition away.
- **The terminal Monitor has no control.** `saguaro monitor` prints the level and spells it out (a terminal has no
  tooltip), and setting it from there would be a key binding on the `Conversations` section - not asked for, and
  the endpoint is ready for it.
