# REPORT-port-conv-reuse

An agent's re-rendered reply no longer makes the whole prompt be read again.
Base: `saguaro/q1-rel-136-rc5` (v1.3.6-rc5), worktree branch `saguaro/q1-port-conv-reuse`.

## What the plan asked for, and what I could not do

`PLAN-port-conv-reuse.md` names two sources outside this worktree:
`/data/llm/saguaro-q1-up-strata-1211/REPORT-up-strata-1211.md` and
`/data/llm/logs/opencode-dev/plans/q1/upstream-1211/diffs/`. The run's rules forbid reading any path outside
the worktree, and `ref/` holds no copy of them, so **the port was made from the plan's own description and from
this codebase, not from the upstream diffs.** Everything below is our own code; the only thing taken from Strata
is the idea, which is what NOTICE.md and the commit body say. If the manager wants the port checked against the
real PRs 9262 / 9363, that comparison is still owed.

The plan also says "never commit REPORT/PLAN"; the run's instructions say to commit the REPORT. I followed the
run's instructions - this file is committed, with `git add -f`, because `REPORT-*.md` is excluded through the
shared `.git/info/exclude` (that exclusion is how the plan's rule is enforced). `PLAN-port-conv-reuse.md` itself
is untouched and uncommitted.

The run's instructions also say "Never edit serve/qfn_engine.py by hand: change engines/qfn/serve/server.py and
run tools/saguaro/extract_qfn_engine.py". **Neither path exists in this worktree**: `engines/qfn/` is there but
holds only the engine's C++ tree (`bench cmake include metal src strata_control tests third_party` - no `serve/`),
and `tools/saguaro/` has no `extract_qfn_engine.py`. `serve/qfn_engine.py`'s own header says "This file is the
source: edit it directly." I edited it directly, as the plan and the file both say.

## What changed

### `serve/qfn_engine.py`

- **`reply_words(msg)`** (module level): an assistant message as one line of words for comparing two spellings of
  the same reply - the reasoning out, whitespace folded, a tool call's arguments as JSON with the keys sorted, the
  content-parts form read as its text, a `<think>`/`<thinking>` block stripped.
- **`TurnReuse`** (module level, self-contained, no engine state): the record and the rule.
  - `remember(ids, gen, gen_tail, messages)` - one answered turn by its tokens.
  - `splice(messages, prompt, head, at)` - the tokens to send instead of `prompt`, or `None` for `prompt` as it is.
    Tries every remembered turn, newest first, and passes over a record whose history does not end just before the
    reply carried back (`at`), so a record left from two turns back cannot splice at the newest split and drop
    what the chat wrote in between.
  - `ready()`, `forget()`, `figures()`.
  - The splice is `ids + gen + prompt[len(head):]`: the remembered prompt, every token the engine made for the
    reply, then the new turn. The slot's held stream is `ids + gen[:-1]`, so the existing `_held_prefix` /
    `pick_slot` route the request back to the slot that holds it and read only the reply's last token plus the new
    turn. No engine change was needed for the routing.
- **`StrataEngine`**: `self.turns` (a `TurnReuse`, kept across a restart's `__init__` like `slot_cv` but emptied
  there - a new engine process holds nothing, so a record would reuse nothing and rewriting a prompt for it would
  only differ from the client's for nothing). A turn is remembered where the `BDONE` ends one cleanly, with
  `gen = out[gen0:]` (the slot's own held stream is that less its last token). A turn handed back to the main
  context, or one that was cancelled, is not remembered. The messages ride in as `sampling["_turn"]`, the same way
  `_gen_tail` and `_conv_label` already do.

### `serve/server.py`

- **`Service._reply_index(messages)`**: the last assistant message with a new turn after it (the reply an agent
  client carries back), else `None`.
- **`Service._turn_head(messages, at, tools, kwargs)`**: the prompt's tokens up to and including that message,
  rendered with no generation prompt - where the client's spelling of the reply ends.
- **`Service.prepare()`**: after the `_gen_tail` render, when the engine has a turn remembered and the request
  carries a reply back, it renders the head, asks `TurnReuse` for the splice and sends the result; one line in the
  server window says when it happened. `given["_turn"] = messages` for the engine.
- **Four plumbing sites** copy `_turn` onto the request/sampling dict the way they already copy `_gen_tail`:
  the `/v1/...` non-streaming path (9600), the Responses path (10588), the OpenAI path (10631) and the Anthropic
  path (10738).

### Fallbacks (all "exactly as before")

No turn remembered; the history moved before the reply (checked twice - message for message, and token for token
against the remembered prompt's history); the message carried back is not an assistant's; the prompt does not split
where the messages do (`prompt[:len(head)] != head`); the record is not the chat's last turn.

## What differs from the source

I could not read the source, so this is not a line-by-line port. Concretely, what I did differently from a plain
reading of the plan:

- The plan says "the last assistant turn". The implementation remembers **one turn per request** and tries every
  remembered turn newest first, so a side request (a title, a summary) answered between two turns of a chat does
  not hide the chat's record. Only the most recent turn of a conversation can ever splice, because a record whose
  history ends earlier is passed over.
- The reply guard is the message list, not the reply's text: `messages[:len(prev)] == prev` and
  `messages[len(prev)]` is an assistant message. `reply_words()` exists and is tested, but `splice()` does not
  call it - the server does not assemble the assistant message object it sent, and decoding `gen` back to text
  would not match a client's `tool_calls` rendering across templates. **So a client that put a different answer
  at that place would have its edit overwritten by the engine's own tokens.** It cannot happen in a conversation
  this server is continuing (the message right after the history we answered is the message we answered with),
  but it is the one assumption in the design and it is worth a second pair of eyes.
- No engine-side change to `pick_slot` / `_held_prefix`: the spliced prompt makes the holding slot's held prefix
  maximal by construction, so the existing routing already does the right thing.

## Files

- `serve/qfn_engine.py`
- `serve/server.py`
- `serve/test_qfn_turn_reuse.py` (new)
- `CHANGELOG.md` (one line under 1.3.6, in user words)
- `NOTICE.md` (the credit: Strata PR 9262 + the stacked 9363, MIT; our own code)

## Commits

| commit | what |
| --- | --- |
| `fdb5ff5945` | qfn: an agent's re-rendered reply no longer makes the whole prompt be read again |
| `bd1ca0e9b5` | qfn: tests for the re-injection of a re-rendered reply - opencode's and Hermes' shapes |
| `b74d21f154` | qfn: a turn remembered from earlier in the chat is passed over, not spliced at |
| `9d229df8ab` | 1.3.6: the changelog line for the re-injection, and Strata 9262/9363 credited |

## Tests run and their results

Only the module this task names, one at a time, on `/opt/llm/saguaro/.venv/bin/python` (Python 3.13.5):

```
python -m unittest serve.test_qfn_turn_reuse
Ran 23 tests in 1.659s

OK
```

`serve/test_qfn_turn_reuse.py` covers:

- `ReplyWords` (5): the reasoning out, whitespace folded; a tool call's arguments in either order; another answer
  does not agree; the content-parts form; a `<think>` block inside the answer.
- `TurnReuseRule` (11): the engine's own tokens go back in and are exactly `gen`; a history that moved, a message
  that is no reply, a prompt that does not split, a record from earlier in the chat, nothing remembered - all fall
  back; a side request's turn does not hide the chat's; a turn is not remembered without all of it; `forget()`;
  the ring's size.
- `PrepareSplices` (5): the real `Service.prepare()` over the real Qwen template (`serve/chat_template.jinja`)
  and `ByteTokenizer`, with **recorded opencode-shaped turns** (no `reasoning_content`, tool-call arguments
  re-ordered) and **recorded Hermes-shaped turns** (the answer wrapped in `<hermes:answer>`, whitespace folded);
  a chat ending on the user's own question pays no second render; an edited history falls back; the messages ride
  on to the engine.
- `EngineRemembers` (2): the real `StrataEngine` behind a fake engine speaking the batch protocol (the pattern of
  `serve/test_qfn_finish_slot.py`): a turn answered by a slot is remembered by its tokens (`ids`, `gen`, `tail`)
  and the next request of that conversation splices; `forget()` empties the records.

CPU only: no GPU, no engine binary, no network. The fake engine is a Python subprocess.

## Checks NOT run, and why

- **The rest of the `serve/` suite** (`unittest discover -s serve -p "test_*.py" -t .`): the run's instructions
  say to run only the test modules the plan names, and the plan names none. **This is the largest gap in this
  report** - `prepare()` is on every request's path and four plumbing sites changed. It should be run before a
  merge.
- **CUDA / HIP syntax checks, `tools/check_non_linux.py`**: no C++, CUDA or HIP source was touched (only
  `serve/*.py`), and the plan asks for those "when you touch shared core". `tools/check_non_linux.py` compiles
  the Metal build's host sources; nothing here is in that set.
- **No new build directories**, nothing built.

## The card test the manager should run

Nothing here can be checked without a card. On the Q4 box (or wherever Qwen4-35B-A3B runs):

1. Start the server as usual (`./saguaro.sh` / `START-SAGUARO.bat`) with the Qwen4 config.
2. Send a two-turn chat with an agent-shaped client, or by hand:
   - turn 1: `{"messages": [{"role":"system","content":"..."},{"role":"user","content":"<long prompt>"}]}`
   - turn 2: the same history plus `{"role":"assistant","content":"<the reply, re-written: no reasoning, tool
     arguments reordered>"}` and a new user turn.
3. Watch the server window: turn 2 must print
   `the reply the client sent back is the engine's own: N tokens of its spelling set aside for M the engine wrote`.
4. `/metrics`'s `live.chats` row for turn 2, and the turn record's `reused_tokens`, should show the whole prompt
   but the reply's last token reused - not 0. The first token should come in well under a second on a long chat
   (the plan's figure: 0.27 s against 48-49 s at 262K).
5. Negative case: edit the system prompt between turns. Turn 2 must NOT print the line, and `reused_tokens` must
   fall back to the turn-checkpoint figure it had before.
6. A restart between the two turns must also fall back (the records are emptied).

## Open questions

1. **The source was never read.** The port is from the plan's description. If PR 9262 / 9363 do something
   different (a different split point, a different guard, an engine-side change), this needs reconciling.
2. **The reply guard is the message list, not the reply's text** (see "What differs"). `reply_words()` is written,
   tested and unused by `splice()` - either wire it in (the server would have to assemble the assistant message it
   sent) or drop it.
3. **Memory.** Each record holds the prompt's token list and the messages. At 262K tokens that is of the order of
   10 MB per record as Python lists of ints, and `KEEP = 8`. The engine's own `slot_held` already holds the same
   kind of list per slot, so this is not new practice, but it is worth a look under a long conversation with
   several chats.
4. **The extra render.** `prepare()` now renders the prompt a third time when a turn is remembered and a reply is
   carried back (it already renders twice for `_gen_tail`). At 262K tokens that is real work on every agent turn.
   It is skipped when nothing is remembered, but not otherwise. Caching the head render, or deriving the split
   from the `_gen_tail` render, is left open.
5. **Turns that end early are not remembered** (a consumer that left before the `BDONE`, the `bdone_in` path, a
   hand-back to the main context, a cancellation). The next turn of such a chat falls back to today. Whether those
   are worth recording is open.
6. **Only the QFN batch driver records.** `TurnReuse` is generic and lives in `serve/qfn_engine.py` per the plan;
   other engines' `Service`s see no `turns` attribute and never splice. Whether the GLM / DeepSeek / MiniMax
   drivers should get the same is open.
7. **`/metrics` does not show `TurnReuse.figures()` yet.** It is written and tested but not published; wiring it
   into the Monitor / `/metrics` is a small follow-up.