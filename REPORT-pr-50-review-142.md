# pr-50-review-142 — report

Verdict: **TAKE WITH OUR FIXES** (PR #50 as merged, plus our `reply_carried` fix on top).
The two claimed behaviours are real and now tested; the guard that was supposed to make an
edit take effect did not, in the PR as written. One fault found and fixed in our own commit;
no other fault found. Nothing was pushed or opened on GitHub.

## What changed

- Step 1: `git merge --no-ff saguaro/pr-50` (merge `95943ba27e`). The PR is one commit
  (`9685f61e3b`, author unchanged) on top of `saguaro/q1-int-141l`'s base `74eace0bab`
  (1.4.1-beta.1). Clean merge, 4 files:
  `serve/qfn_engine.py`, `serve/server.py`, `serve/test_qfn_turn_reuse.py`,
  `serve/test_vision_elastic.py` (+137/-26).
- Step 5 (ours, `9709540ae3`): `serve/qfn_engine.py` `reply_carried` (+ helpers
  `_split_calls`, `_parse_call_block`, `_client_call`, `_canon_call`, `_canon_value`,
  `_fold_words`, `_after_last_think_close`, `_THINK_PAIR_RE`) and 3 tests in
  `serve/test_qfn_turn_reuse.py`. The author's commits were not rewritten.

## Review (step 2)

- `asked` vs `sent`: correct. `TurnReuse.remember` (`serve/qfn_engine.py:998`) compares the
  next prompt with the rendered `asked`, not the spliced `sent`; `prepare`
  (`serve/server.py:7085-7099`) sets `turn.asked = turn.sent = ids` before splicing and
  `turn.sent` after, and `turn.length` after image/video expansion (`serve/server.py:7284`).
  Resumed calls are remembered only when `hist` names the original length
  (`base != messages.length` returns, `serve/qfn_engine.py:1019`) — tested.
- `earlier` fallback (`serve/qfn_engine.py:1070-1072`): when the last reply is not spliced,
  the newest record whose `asked` still prefixes the rendered prompt and whose messages
  prefix the new request contributes its `history` (earlier replies in engine tokens).
  It is a superset of the pre-PR behaviour (which returned `None` there), never worse.
  It requires `messages[:len(prev)] == prev`, so other chats / side requests cannot match.
- Callers/threads: one shared `TurnReuse` per engine, ring snapshot under `self.lock`
  (`serve/qfn_engine.py:1059`), `hits`/`missed` under lock; batch slots each `remember`
  through the same lock. `_turn` rides one `Turn` per `prepare` (multi-round handlers
  re-`prepare`, so each round gets its own). Engines without `turn_reuse` carry no
  `_turn` key (tested). Saved chats: records are in-memory only, `forget()` on engine
  `__init__`/`restart` (`serve/qfn_engine.py:1397-1399`) — no on-disk schema, no
  migration; a restored chat simply re-renders until a turn is remembered.
- CUDA / HIP / Mac: the change touches only Python (`serve/*.py`); no
  `.cpp`/`.cu`/`.hip`/`.cuh` file changed, so no HIP `-fsyntax-only` check and no CUDA
  build apply (stated here per the plan — the full `hip_syntax_check.py` sweep was not
  run, and no GPU was used at any point).

## Faults

1. **Tool-call edits silently reverted** — `serve/qfn_engine.py:959` (PR version).
   `reply_carried` only checked `bool(calls) == bool(msg.get("tool_calls"))`, although
   the PR text says a word may not differ. An edited argument, name, dropped/added call,
   or text after the first `<tool_call>` (discarded by `partition`) was accepted and the
   engine's original spliced back. This is exactly the "edit must take effect" requirement.
   **Fixed**: calls are compared as a multiset of `(name, sorted arguments)` for the
   `<function=..><parameter=..>`, `<invoke name=..>`, `<arg_key>`/`<arg_value>` and JSON
   spellings (argument order and call order ignored, swapped values rejected); text
   outside call blocks is compared on both sides. A call spelling the parser does not
   read is counted, not compared (documented limitation, not guessed at).
2. **Word boundaries destroyed; stop/think tags unrecognised** — `serve/qfn_engine.py:958`
   (PR version). `"".join(...split())` deleted *all* whitespace, so `"one two"` matched
   `"onetwo"`. `_TAG_RE` did not match `< |im_end|>` or `< |/think|>`, so a finished
   reply whose decoded tokens carry the stop tag — and spaced/pipe think spellings —
   failed the guard and lost the splice (worse than pre-PR). The CPU tests missed this
   because their fake `gen` contains no stop token. **Fixed**: fold to single spaces
   (boundaries kept), tag regex accepts optional spaces/pipes, reasoning is dropped
   after the last think-close in any spelling.

Minor, not fixed (cosmetic): a fallback `(earlier, 0)` result is printed by `prepare`
(`serve/server.py:7097-7099`) as "for the 0 the engine wrote", and counts as a `missed`
in `figures()`. It is a cache win, not a hit; wording only.

## Tests (CPU only, `/opt/llm/saguaro/.venv/bin/python -m unittest`, one module at a time)

| Module | Result |
|---|---|
| `serve.test_qfn_turn_reuse` | **34 OK** (31 as merged, +3 ours) |
| `serve.test_vision_elastic` | **30 OK** (incl. new picture-chat respelling test) |
| `serve.test_turn3_reasoning_prefix` | **2 OK** (neighbour, uses `TurnReuse`) |

No C++/Python build system applies to `serve/*.py` (no lint config found in the tree);
`py_compile` passes on both changed production files.

Fail-without-change, both directions:

- Production files reverted to the first parent (pre-PR): `test_qfn_turn_reuse` fails to
  import (`reply_carried` absent); `test_vision_elastic` picture-chat test FAILs
  (`hits 0 != 1`). Restored from `HEAD` afterwards.
- Our fix reverted to the PR version: the 2 new `ReplyWords` tests FAIL
  (`test_an_edited_tool_call_is_not_carried`,
  `test_whitespace_folding_keeps_word_boundaries_and_the_stop_tag_is_no_word`).
  The new `TurnReuseRule` splice test passes on both (it guards the `text=` path,
  which the PR already had).

## Unmeasured claims — card tests needed (manager to run; none run here)

PR claims (measured on v1.4.0 / beta.1, 2× P40, Qwen4-35B-A3B UD-Q6_K, 4 slots,
`--kv-resident 32768`, elastic slots, picture encoder; no AMD, no Mac): 10 turns of a
reasoning-dropping agent re-read+new prompt tokens 102,767 → 57,914; an edited reply
reused 15,120 tokens before, from 14,956 after; "from the third turn, all 15 replies
recognised, no turn read more than 7,264 tokens" with and without pictures. Our fix
also changes tool-call handling, which the PR never measured on a card. Required card
tests (same machine/model/settings unless stated), pass rules exact:

1. **Respelling, no pictures, 10 turns.** Agent drops reasoning, folds whitespace every
   turn. Pass: `/metrics` `turn_reuse.hits == 9` (turns 2–10); each turn's `BRA`
   `reused` covers all but the new user turn + generation prompt; the
   `[saguaro] the reply ... for the N the engine wrote` line appears 9 times with
   `N` == the reply's generated token count. Fail if any turn re-reads the whole prompt.
2. **Edited reply.** Turn 3 edits one word of the carried reply. Pass: no hit and no
   splice line for that turn; the prompt sent equals `render_ids` of the edited messages;
   the prefix up to the previous reply still equals the previously sent prompt
   (`ids[:keep]` check as in `test_a_client_that_respells_every_reply_is_recognised_every_turn`);
   `missed["the reply was edited"]` increments. Repeat with a changed tool-call argument.
3. **Picture chat, respelled.** Image in turn 1, respelled replies, 4 turns. Pass:
   `hits == 3`; after turn 1 no turn re-reads the expanded image tokens (BRA `reused`
   covers the expansion); total read tokens ≤ turn 1 + new text per turn.
4. **Tool-call agent.** Reordered arguments/calls → hit; edited argument or added call
   → no hit and the edited call is in the next prompt verbatim.
5. **AMD + Mac smoke (unmeasured targets).** Same as (1) for 3 turns on RX 9070 XT
   (gfx1201) and on Mac: `hits == 2`, no crash, no worse re-read than pre-PR. This
   proves the Python-only change is backend-neutral; it does not re-measure speed.

## Open questions

- Unparseable tool-call spellings (any dialect not in `_parse_call_block`) are still
  count-only: an argument edit in such a dialect reverts. Which dialects does the QFN
  engine actually emit on the card? If more than the four parsed, extend the parser.
- The `earlier` fallback and multi-chat interleaving under batch slots are CPU-tested
  only via prefix guards; card test (1) with two interleaved chats would confirm.
- The fallback log line / `missed` accounting (minor item above) — leave as is, or
  count fallbacks separately in `/metrics`?
