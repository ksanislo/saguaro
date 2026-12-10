# REPORT-port-qwen4-tool-markup: Qwen4's tool-call markup leaking beside a call (PolyStrata PR 598, up-poly-1209 #6) - fixed, CPU-tested, no model needed

Base: the plan's `saguaro/release/1.3.5` (v1.3.5, 4e48ba2871) as carried by dev's 1.3.6-dev marker (39e2655b4f -
VERSION + the CHANGELOG's unreleased section; the serve/ tree is identical to 4e48ba2871, `git diff` empty, and
1.3.5 is an ancestor of the branch point). Branch `saguaro/q1-port-qwen4-tool-markup`; the first session's WIP
(c5a5128272, serve/frontend.py) sits on that base and is completed here, not reverted. PLAN-port-qwen4-tool-markup.md
left uncommitted as the house's (the shared info/exclude names it at :966, `git check-ignore -v --no-index`; the
exclude file itself never read). This report is force-added past the shared exclude that names it at :967 (the house
way per the REPORT/REVIEW precedent; disclosed here, the file never read directly). scratch/ is gitignored
(.gitignore:22) and stays out. Source: PolyStrata (MIT, https://github.com/simplexai-labs/PolyStrata) PR 598
`fix/tool-markup-beside-call` + REPORT-up-poly-1209.md §3 #6 (the copy in scratch/, the committed one living on the
up-poly-1209 branch f2a6464b69) - the idea re-implemented in our tree, no code copied; credited in NOTICE.md (step 3)
and the commit bodies.

## The bug (the plan's evidence, confirmed against our code)

Qwen4 on some turns writes the same tool call twice: once as markup the parser cannot read - the `function` tag
without its `=` (`FUNC_START` is `"<function="`, serve/frontend.py:859, so such a block never opens a call) - once
as the real call, which parses and emits `tool_call`. The block's shape is upstream's test block word for word (the
`BLOCK` constant at serve/test_qwen4_tool_markup.py:28: the `tool_call` wrapper, the `function` tag without the `=`,
the parameter tag, the three closing tags). Upstream's measured shape (REPORT-up-poly-1209 §3 #6, their PR 598):
Qwen4-35B-A3B-Unbound v1.1 IQ4_XS, Windows, 10 GB card - **1 leaking turn in 8 fresh chats, 0 in 6 after their
fix**; their repro needs no model (two pushes into their hold class), and ours does not either.

In our tree the dead block reaches the answer as content through the malformed-call path: the block's wrapper is the
model's call token - on the Qwen4 server path a special token the server writes as the parser's mark
(`server.py:7933-7934`; `call_marks` built at :4214) - so the parser opens a call at the mark, reads the body, and
`parse_tool_call` refuses it (no `=` after `function`, and no GLM name before the first tag:
`MalformedToolCall`, frontend.py:884-948). The never-announced arm then sent the whole block out as the answer's
content - #613's rule ("the answer's text, as the model wrote it") - and the real call that follows in the same
reply emitted its `tool_call` beside it: the client rendered the dead XML next to a call it had already made.

Confirmed in our tree before the fix: the first session's repro (scratch/repro.py, fed to the pre-fix parser copied
into scratch/prefix-check/) leaks in every shape - whole, streamed one character at a time, and the block alone all
carried the block's XML in `content` beside the call (scratch/prefix-check/check.py); the new test module fails 5 of
its 8 tests against the pre-fix parser.

## The fix (the plan's parts, one commit each)

**Step 1 (ccfaf4cc37) - the hold, completing the WIP.** `OutputParser` now holds a never-announced malformed block
instead of emitting it (`self._held_markup`, frontend.py:1713-1717; the arm at :2193-2212):

* a real call in the same reply **drops** it - when it is **announced** (`_start_call`'s `tool_start`, the streaming
  shape, :1802-1805) or **parses** (the `tool_call` event, :2218-2221; every parser shape, streamed or not) - the
  block being the same call written as markup;
* the reply **going on past it** releases it as the answer's text before the continuing text (the content branch's
  flush, :2086-2094: held while the buf is whitespace or a call-mark prefix - leading whitespace dropped as the
  call-opening check below drops it - or the mark with the body already after it);
* the reply **ending without a call** releases it (`finish()`'s flush, :2234; and `release()`, :1774-1783, where the
  server ends or judges the answer before `finish()` - the loop guard's stop at server.py:7905, the answer's end at
  :8129, the non-finite cut at :8188, "what was written stands");
* **consecutive dead blocks join one held block** (:2210), so a real call after two drops both;
* while a block is held, the buf's whitespace and an arriving call mark **wait with it** (the `i < 0` branch emits
  nothing, :2133-2137), so every split of the same text gives the same events - the streamed answer equals the
  whole (the tests pin steps 1/3/7 against whole for every shape);
* the body still goes to `parser.malformed` (the server's log line, server.py:6900-6905), and #613's
  announced-malformed rule stands (a call already announced goes out as written so far, marked incomplete).

This completes the first session's WIP (c5a5128272), which held the block but (1) **leaked when streamed** - its
flush check tested `buf.startswith(call_start)`, false while only the first `<` of the next call's tag had arrived
(the whole-text shape was fine; the repro's step=1 leaked) - (2) **released the older block when a second dead one
arrived** (leaking it beside the later real call), and (3) **did not drop the block when the real call was
announced** rather than parsed. The new test fails 3 of 8 against the WIP and 5 of 8 against the pre-fix parser -
both checked by swapping serve/frontend.py in and out of the working tree and restoring it (the tree verified clean
at each step).

**Step 2 (a458747d97) - the CHANGELOG line** under 1.3.6, beside the section's other line (the plan's "one line
under 1.3.6").

**Step 3 (9843a0bcf7) - the NOTICE.md credit**, the house way (the paragraph a port adds, after the Strata packs and
the Unsloth graft ones): what was carried and where, MIT License, Copyright (c) the PolyStrata contributors, their
repo URL, and the note that no code is copied (their hold is an event-level filter over their parser's events; ours
is the parser's own hold at its malformed-call path) and the file names its source in the comments. The queued 1.3.6
branch f7377e596's PolyStrata paragraph sits at the same place; when it merges, the two entries sit side by side
(its report disclosed the duplicate-credit risk).

## Exact results (what moves output bits, and why)

* **A turn that carries a dead markup block beside a real call no longer sends the block's XML as content** - that
  is the fix (upstream: 1 leaking turn in 8 -> 0 in 6 on their box). The call itself is unchanged: same name,
  arguments, id, `complete`, and the same `tool_start`/`tool_args` stream; the malformed log line is unchanged.
* **Every other turn's text is unchanged.** The block's content event can only move later (held until the next piece
  of the reply decides); the events' order and the concatenated text are the same - pinned by the streamed-equals-
  whole tests for every shape (and by the 15 standing modules below, which include the streamed-as-whole and
  every-split-agrees tests).
* **No engine change**: the model's tokens, sampling and everything under serve/'s engine side are untouched; this
  is the serve-layer output parser only. Determinism is unchanged.
* Disclosed edge: a dropped block's text no longer passes through `_track` (the fence / inline-code state the
  quoted-call rule reads, Strata #1058) - a dead block containing an unclosed code fence would no longer put the
  following text "inside code". Upstream's drop behaves the same (their held text never reaches the tracker); a dead
  tool-markup block carrying a fence is not a shape seen in the wild or upstream's evidence. No action.

## Files changed

* `serve/frontend.py` - the hold (+51/-6 against the pre-WIP base; the WIP's 32/-4 completed and corrected: the
  flush condition, the join, the announce-drop, the wait-with-block, the release-path flush, the comments).
* `serve/test_qwen4_tool_markup.py` - new, 141 lines, 8 tests (below). CI's discover picks it up without
  registration (tests.yml:104, `unittest discover -s serve -p "test_*.py"`).
* `CHANGELOG.md` - +1 line under 1.3.6.
* `NOTICE.md` - +8 lines, the PolyStrata paragraph.

## Tests run and results (CPU-only, one module at a time, /opt/llm/saguaro/.venv/bin/python)

The new module - `serve.test_qwen4_tool_markup`, 8 OK:

1. `test_the_dead_block_beside_a_real_call_is_not_content` - upstream's first test: prose + block + real call; the
   content is the prose alone, the call parses, `parser.malformed` keeps the body; whole == streamed at steps
   1/3/7.
2. `test_prose_after_the_block_is_released` - upstream's second test: the reply goes on past the block; the text
   (block included) still goes out, unchanged, before the continuation; steps 0/1/5.
3. `test_the_block_alone_goes_out_as_content` - no real call follows: the retry path, the block is the answer's
   text; the body logged.
4. `test_the_block_ending_the_reply_goes_out_as_content` - the block ends the reply: same.
5. `test_two_dead_blocks_then_a_real_call_drop_both` - both blocks dropped, both bodies logged; steps 0/1/5.
6. `test_an_announced_malformed_call_after_a_dead_block` - the held block is dropped when the announced call comes
   out; #613's incomplete-call rule stands (the call goes out as written so far, `complete=False`); steps 0/1/5.
7. `test_the_marks_shape_of_the_same_turn` - the Qwen4 server's shape (the call tokens as `CALL_MARK`): the same
   drop, the marks never reach the client; steps 0/1/3/7.
8. `Serving.test_the_dead_block_beside_a_real_call_is_not_content` - through the server (Q4Tok + Scripted: the call
   tokens as the pack's special tokens, the server handing them to the parser as marks): content = the prose, the
   call parses.

The closing tags in the test source are built by concatenation (the first session's repro did the same): a
tooling round-trip mangles the literal sequences - two writes of this report and the test module were truncated at
one before the trick was used everywhere.

The test catches the bug and the WIP's gaps: 5 of 8 fail against the pre-fix parser (HEAD~1's frontend.py), 3 of 8
against the WIP (HEAD's), both by swapping the file in and out and restoring (the working tree verified clean at
each step); 8 of 8 green with the fix.

The plan's "keep every existing tool-call test green" - all OK (skips are pre-existing environment conditions,
`skipUnless` on the Qwen4 pack's tokenizer dir / platform, none caused by this change):

| module | result |
|---|---|
| serve.test_tools | 29 OK |
| serve.test_qwen4_tool_tags | 12 OK |
| serve.test_server | 245 OK (#613's MalformedToolCallAnswers in it) |
| serve.test_deepseek_tool_block | 6 OK |
| serve.test_responses_tools | 15 OK |
| serve.test_qwen4_frontend | 14 OK |
| serve.test_qwen4_segments | 6 ran, 5 skipped (no Qwen4 pack tokenizer dir on this host) |
| serve.test_qwen4_yield | 2 OK |
| serve.test_inkling2_frontend | 46 ran, 1 skipped OK |
| serve.test_inkling2_nothink | 17 OK |
| serve.test_minimax_frontend | 13 ran, 1 skipped OK |
| serve.test_hy4_frontend | 34 ran, 3 skipped OK |
| serve.test_ds41_conformance | 36 OK |
| serve.test_loop_guard | 67 OK (the release()/loop-stop neighbour) |
| serve.test_think_budget | 11 OK (the late_close neighbour) |

The last five modules are the other OutputParser families whose code paths moved (`_release_raw`, the content
branch's flush, the `i < 0` wait): Inkling (the `holding`/note segment the restructure preserves), MiniMax
(`THINK_AGAIN` re-thinking), Hy4, DS4.1 (the DSML rewriter), plus the loop guard and the thinking budget.

Compile checks: `py_compile` clean on serve/frontend.py and the test module. No build is owed (pure Python, no
engine code). The repro scripts (scratch/repro.py, scratch/prefix-check/check.py) run clean / show the leak as
described above.

## GPU / card checks left to the manager (none run here - no GPU, no engine, no nvidia-smi)

Nothing in this change is GPU-bound (serve-layer Python; no engine rebuild). What a card box can add:

* **A served Qwen4 tool-call smoke per class** (T4 sm_75, P40 sm_61, RX 9070 XT gfx1201 - the plan's host classes):
  a live tool turn parses as before; if the degenerate turn recurs (upstream: 1 in 8 on their box, a Windows 10 GB
  card), the dead XML no longer renders beside the call. The leak is model behaviour, so it cannot be forced
  deterministically on a card - the unit tests pin the parser; the smoke confirms no regression on the real path.
* **CI**: the new module runs automatically in the serve discover lane (tests.yml:104) - no registration owed.

## Open questions

1. **Content-level dead markup.** Upstream's hold also scanned content text for a dead-markup tail
   (`dead_markup_tail`); ours holds only the malformed-call path - the shape our serving path produces (the call
   tokens are special tokens the server writes as marks, server.py:7933; the intake report mapped the fix onto the
   malformed path and the `_TOOL_PROTOCOL_MARKUP` sites, frontend.py:862/:1815). A fully literal dead block (the
   model writes the whole block as text without the call token) stays content text - but that shape is
   indistinguishable from prose about tool calling (test_qwen4_tool_tags' PROSE case must stay text), so holding it
   would need upstream's tail-only rule; if a real leak of that shape ever shows, the content-level hold is the
   follow-up.
2. **The WIP commit stays in history** (c5a5128272, "kept for the fresh session"); step 1 completes it - the three
   gaps are listed above. Disclosed, not reverted (the house kept WIPs as history elsewhere).
3. **The CHANGELOG's duplicate heading**: dev's 1.3.6-dev marker (39e2655b4f) added a second, empty "### Saguaro
   1.3.6 (unreleased)" heading beside the content-bearing one; the plan's line went under the first (where the
   section's other line lives). The duplicate is pre-existing and left to the release owner.
4. **The `_track` edge** (the Exact-results section): disclosed, no action.
5. **The release()/non-finite path** (server.py:8188: release then raise, no finish()): the held block now goes out
   there too ("what was written stands"); verified by code reading, not pinned by a test (the path needs an engine
   fault). The loop-guard and answer-end release sites are followed by finish() anyway (server.py:8316).

## Hygiene

Named-path commits only (frontend.py + test module / CHANGELOG / NOTICE / this report), never `git add -A`; no
attribution lines (no Co-Authored-By / Claude-Session / Assisted-by); the PLAN left uncommitted (exclude :966);
this report force-added past the exclude that names it (:967, the house way, the file never read); scratch/ for all
temp files (the pre-fix frontend copy, the check scripts, the commit messages), gitignored (.gitignore:22);
relative paths only, nothing outside the worktree read, listed or written (the sanctioned house python
/opt/llm/saguaro/.venv/bin/python excepted); no GPU of any kind (no engine, no CUDA/HIP binary, no nvidia-smi);
serve/qfn_engine.py untouched (the generated-file rule not engaged - engines/qfn/serve/server.py and
tools/saguaro/extract_qfn_engine.py not needed); no cd, no git stash, no pkill/pgrep; one request at a time, no
sub-agents; the plan's test modules run one at a time, as named.
