MERGE-WITH-NITS - W3 review (local agent): the web UI can change the priority of a waiting or running conversation

The endpoint does what the plan asks (a WAITING turn's place in the FIFO is found by the tag its
entry now carries and regraded at once; a running one moves at its next pause point; the caller's key ceiling caps
the *raising*), the seven findings are all Low and none blocks the merge: one stale id the page keeps across a server
restart, one window the control leaves open between moving the queue entry and moving `fifo_prio`, a log line said
before the row is looked up, and four doc/wording slips. Every run the report claims was reproduced here, CPU-only,
one module at a time: `serve.test_fair` 14 OK, `serve.test_priority` **99 OK** (152 s), `serve.test_dashboard`
**102 OK**, `serve.test_server` 214 OK, `serve.test_conversations` 14 OK, `serve.test_responses` 25 OK (2 skipped),
`serve.test_stop` 20 OK (1 skipped), `serve.test_multi` 15 OK, `node --check` clean on the three changed JS files.
Nothing in the diff runs a model and nothing here did either.

## What the change is

`FairLock`'s queue entries grow a sixth field - the request's own `RequestStat` (`serve/server.py:543-550`,
`acquire` `:508-509`, `yield_place` `:684-693`), which every request hands in (`:6201`, `:6204`, `:6232`, `:6681`),
and `regrade_queued(tag, p)` (`:598-621`) moves the entry carrying that tag under `fifo._cv` and notifies. Because
the grant order is recomputed from the entries' levels everywhere (`_first` `:492-506`, `waiting(above=)` `:767-775`,
`_idle_wait` `:528-541`), one level change *is* the reordering; `wait_turn` takes the grant at the entry's new level
(`:713-726`), which is why `set_conv_priority` also moves `stat.fifo_prio` (`:5490-5492`) so the release at `:6219`
names the level the grant was taken at. The ceiling is `min(asked, ceiling)` (`:5462-5466`) read from the key that
authenticated the call (`_key_prio_cap` `:9306-9314`, used by the route `:9126-9128` and by `_priority_header`
`:9331` - one reader, so the two cannot drift), on a level already stored as a level (`key_entries` `:8074-8086`)
and set only for a request whose key matched (`_authorized` `:8713-8723`, reset per request, so no keep-alive leak).
The step-1 question is answered correctly: no per-request level crosses the pipe (`SLOT_LINES = ("BT ","BDONE ",
"BRP ","BRA ","BRE ")`, `engines/qfn/serve/server.py:937-938`, and no level appears in any command the server writes
to an engine), the scheduler
is the server's `FairLock`, and the live change reaches all five engines because `_sliced` re-reads `stat.prio` on
every tick (`serve/server.py:6485-6488`).

## Checked and clean

- **Generated file**: `serve/qfn_engine.py` is not in the diff at all; re-running the generator into `scratch/`
  gives byte-identical output (153 definitions, 251428 B both sides), so nothing here belongs in `engines/qfn` and
  nothing was hand-edited.
- **Unchanged where the feature does not apply**: `strata_conv` is added only for `req["_api"] == "web"`, which only
  the page's own `strata_resume` sets (`:7654-7672`, `:9582`), an API client's chunks are untouched and the test
  pins that over real HTTP (`serve/test_priority.py:2484`); `openai_collect` ignores the field for a non-streamed
  answer (`:7877-7881`); `_note_priority_cap` keeps `what="priority"` as its default so the *request* line is byte
  for byte what it was (`:3788-3797`, pinned at `serve/test_priority.py:2162-2163`); an untagged entry (encode,
  reload, context manager) can never be moved (`:609-610`, `:614`); `FairLock` is used nowhere outside
  `serve/server.py` and its tests, and no test assumes a five-field entry.
- **The `req` object is one object**: the `{**req, ...}` copies at `:9598-9603` all happen before `openai_chunks`
  is built at `:9610`, so `sampling["_conv_id"] = stat.conv.id` (`:6891-6895`) lands in the dict the wrapper reads,
  and `run_with_mcp` passes that same dict to every round (`:7547`).
- **Locks**: `regrade_queued` acquires `fifo._cv` exactly once, from the control's thread, *after* `status_lock` is
  released (`:5467-5492`); the reverse order cannot occur at all - no `FairLock` method reaches for the `Service`, so
  nothing that holds `fifo._cv` can go and take `status_lock`. No nested acquire of either non-reentrant lock, and
  the FIFO is touched from the control's thread only outside `status_lock`, as the report says.
- **Threads and stdout**: no new thread; the one new line is a single `print(..., flush=True)` (`:3796`), so it
  cannot interleave with itself, and it names the key's name or a 6-hex hash, never the key (`serve/logctx.py:210`).
- **3.12's "closing the answer closes its run"** survives the extra generator layer: the wrapper's `finally` closes
  the body (`:7670-7671`), whose `contextlib.closing(run)` (`:7704`) then closes the run; `chunks.close()` in the
  stream's `OSError` path (`:9638`) reaches both.
- **The tests really exercise the change** (probed by neutering the code at runtime, in `scratch/prove_reorder.py`
  and `scratch/prove_api.py`, no file edited): with `regrade_queued` returning False the two new queue tests fail
  2/2 on exactly the move they pin (`[1, 1] != [1, 2]` for the press to High, `[1, 1, 1] != [0, 1, 1]` for the push
  to Low); with the ceiling dropped
  the cap test fails; calling the pre-W3 `_openai_chunks` fails the stream-id test (`0 != 1 : []`); restoring each
  turns them green again. The reordering tests also assert the *finish* order and that nothing is left held or owed
  (`_held == []`, `_yields == 0`), and the page test drives the real modules under node through the POST, the capped
  answer, a plain one and a 404.
- **No paths outside the repo, no secrets**: the diff adds no filesystem paths (only the report's mention of the
  venv's python); the keys the new test configures are `k-low` / `k-open` and it asserts `k-low` never reaches the
  log (`serve/test_priority.py:2549`).
- Commits are per part (server / UI / tests / docs) and carry no `Co-Authored-By`, `Claude-Session` or `Assisted-by`.

## Findings (all Low)

1. **The conversation id the chat keeps is persisted, and the server numbers conversations from 1 on every start.**
   `serve/web/chats.js:494-498` stores `chat.conv` and `saveChat` -> `persist` serialises the whole chat object into
   IndexedDB (`serve/web/chats.js:55-61`), while `_conv_ids = itertools.count(1)` restarts with the process
   (`serve/server.py:3597`). So after a restart `chatPrio` (`serve/web/chat-view.js:37-52`) binds the header's
   control to whatever live row now carries that id: it shows that conversation's level, and pressing H/N/L sets
   *that* conversation until the chat's own next answer re-sends `strata_conv`. Cheapest fixes: keep `conv` out of
   the saved record (drop it in `persist`, or make it non-enumerable as the streaming cache already is), or send a
   per-boot epoch beside the id. Worth noting in the report's open-questions list either way - §7 covers a chat with
   *no* row, not a chat pointing at the wrong one.
2. **A window between moving the queue entry and moving `fifo_prio`** (`serve/server.py:5490-5492`): the entry is
   moved and `fifo._cv` released inside `regrade_queued`, and `st.fifo_prio = p` happens after. If the waiting turn
   wins its grant in that window (the grant is taken at `p`, `:720-726`) and answers before the control's next
   statement, its release names the *old* level (`:6219`), `_unhold` finds no entry of its own at that level and
   pops another thread's (`:630-639`), leaving a phantom `(level, thread)` pair so `_idle_wait` and `_last_normal`
   read a skewed `_held` until the queue drains. No place leaks (`_used` is decremented on its own, `:753`) and the
   skew is transient, but it is free to close: `regrade_queued` already holds the lock and the tag *is* the stat, so
   it can set `tag.fifo_prio = p` there and return, instead of the caller doing it outside the lock.
3. **A capped ask for an unknown id still logs the cap line** (`serve/server.py:5464-5466` runs before the row is
   looked up at `:5468-5470`): a key at its ceiling pressing H on a conversation that has left the cache answers 404
   and spends the run's one line for that key on a set that never happened. Move the note below the row check if the
   line is to mean a set that landed.
4. **`FairLock`'s entry comment still lists five fields** (`serve/server.py:444`, `[token, units, asked at, queued
   again, priority]`) while `enqueue` appends a sixth (`:548-550`) and `regrade_queued` reads `e[5]` (`:614`). The
   class docstring two lines above the tag is the one place a reader looks for the shape.
5. **The header control's open state is one module boolean, not per conversation**
   (`serve/web/chat-view.js:48`, cleared only when the new chat has no row, `:74`): switch chats while its menu is
   open and it stays open on the *other* chat's conversation. `monitor.js` keys its own flag by row id
   (`serve/web/monitor.js:61-66`) and reads better for it.
6. **Wordings/citations in the report and the docs**: §3 says the header control is at "`:126` desktop, `:143`
   phone" - it is the other way round (`isPhone()` returns at `serve/web/chat-view.js:121-129`, so `:126` is the
   phone head and `:143` the desktop one); the CHANGELOG item sits under `### Saguaro 1.2.5 (unreleased - draft)`
   (`CHANGELOG.md:236`, section at `:22`) while the plan's header says 1.2.6, which the report itself flags and
   `VERSION` (`1.2.5-dev`) supports keeping; and the shared capped-wording refactor (`prioCapped`,
   `serve/web/monitor.js:42-45`) rides inside the *tests* commit `dc21d6e24` rather than the UI one - the message
   says so, so this is a note on commit shape, not a hidden change.
7. **By design, worth one confirmation**: the ceiling only caps upward (`serve/server.py:5463`, `p > ceiling`), so a
   low capped key can still *lower* a conversation you started from your own normal key - that is the plan's rule
   read literally ("a key may not raise above its ceiling") and the report states it, but it does mean a capped agent
   can push a person's running answer to `low`.

## GPU left to the manager (nothing here owed it, nothing here touched a card)

The report's §6 list stands and is the right list: press a QFN `--batch` answer to Low mid-answer and back to High
on a shared slot; the same on a `--parallel` engine (GLM / DS4 / MM3 / IK2) where the pause points are denser; a
waiting turn raised to High under load with RAM pressure and a parked conversation; the ceiling over a real
`api_key` object entry (agent's capped key on a conversation you started) with its one line in `maya.log`;
`tools/test_golden.py`, since the step-aside path is where an answer that stops short would show up; and the browser
by eye - the header menu opening leftward at the header's right edge (`serve/web/app.css:157`), Tab to the badge /
Enter to open / H-N-L, the capped toast, and a phone width where the header is one line (`:126` head, which no test
can reach). No CUDA/HIP binary, engine, or `nvidia-smi` load was run in this review; `node --check` and the eight
CPU-only unittest modules above are all that executed.
