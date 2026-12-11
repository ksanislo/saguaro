# loop-guard-repeats: REPORT - the loop guard must not cut correct repeated answers

The plan (`PLAN-loop-guard-repeats.md`): `serve/loop_guard.py` removes a paragraph the model wrote in 3 or more of
its answers from the prompt (`collapse()`, gated by `echoes()`, ECHO_TURNS=3). A chat that asks the same thing three
times then sees its questions with no answers between them and the model answers the wrong one. The plan's cases:
`/data/llm/bench/onemode5-1210/wrong-cases/wrong-1796997655.json` and `wrong-1796988770.json` - copied to the tests
as small cases. Three items: (1) keep an answer whose own question (the user turn before it) asks for it again, and
when something is cut never leave a user turn without any answer text after it; (2) real loops must still be cut (a
paragraph repeated inside one answer; repeated answers or tool rounds to different or empty user turns), all existing
guard tests green; (3) tests for both, one at a time with the venv python under `nice -n 19`, no GPU, one changelog
line, commit by name.

## What changed

**1. `serve/loop_guard.py` - the fix (commit `f4061fcc94`, +59/-4).** `collapse()` only:

- A paragraph is no longer cut when it was written again under a question asked again: new state `asked` (a
  paragraph's key -> the set of user-turn indices it was written under, kept or cut), `q_at` (turn index -> the
  turn's question text's key), `u`/`q` (the user turn now and its text), so the cut condition
  `k in seen and not (q and any(q_at[j] == q for j in asked[k] if j < u))` keeps a paragraph that an earlier user
  turn with this turn's text also carried. The user asked, the model answered - not a loop (item 1). `talk()` pieces
  and repeats inside one message (`k in this`) are still cut as ever, so item 2's inside-one-answer repeat stands.
- The floor (item 1, second sentence): new `_answerless(out, seg)` and a `pend` list - when a turn that asked
  something (non-empty question text) ends (at the next user message, or after the last message) and no answer text
  is left in its span, the first answer the cuts would take away whole is restored (the appended message's content
  refilled, or a new assistant message inserted at its recorded offset in the turn's span) and `paras` is stepped
  back by the restored pieces. An empty user turn asked nothing, so its repeats are cut like any other loop's
  (item 2) - the floor's guard is `q and` at both flush sites. The round-cut path records `pend` too (a repeated
  round whose content was cut to nothing).
- `echoes()`, the generation-side guard (`LoopDetector`/`LoopGuard`/`ToolSafeGuard`), the tool-repeat/block/keep
  machinery and `serve/server.py` are untouched; the only caller of `collapse()` is `server._collapse` (unchanged,
  compatible: `Collapse`'s shape is the same, `paragraphs` only ever smaller when a restore happened). No generated
  file is involved (`serve/qfn_engine.py`, `engines/qfn/serve/server.py`, `tools/saguaro/extract_qfn_engine.py`
  untouched - there is no `loop_guard` copy under `engines/qfn`).

**2. `serve/test_loop_guard.py` - the tests (commit `07dab50860`, +111).** New `RepeatedQuestions` class, 6 tests
(see "Tests" below).

**3. `CHANGELOG.md` - one line (commit `09284e27e7`, +4).** A new `### Saguaro 1.3.6 (unreleased)` section above the
rc4 release section (rc4 is tagged and released; the house pattern from the int-136 merge puts unreleased work in a
new section), with the one bullet. An earlier edit of mine briefly dropped `github.com/` from the credits link above
it; caught by `git diff` and restored before committing - the committed diff is the 4 added lines only.

## The cases

The plan's case files are outside the worktree (`/data/llm/bench/...`) - off-limits under the run brief - and are
not in the git history either (checked: `find` in the worktree, `git log --all -S "1796997655"`,
`git log --all -- '*wrong*'`). The case was rebuilt from the plan's description as the small test cases: one
question asked three times, answered the same each time. `scratch/repro_repeats.py` (gitignored) showed the bug
before the fix - 3 asks: the collapse cut 4 pieces and left every user turn with no answer text after it; 4 asks:
6 pieces cut - and after the fix, `collapse` returns `None` (the prompt goes as it is) for both.
`scratch/probe_rule2.py` probes the item-2 shapes (inside-answer repeat, different-question repeats, empty-turn
repeats, the floor, reasoning). The rebuilt tests pin the same shapes.

## Tests run and their results

One module at a time, `nice -n 19 /opt/llm/saguaro/.venv/bin/python`, CPU only, no GPU, nothing queued on a card:

- `serve/test_loop_guard.py` before the fix's test additions: **Ran 67 tests - OK** (item 2: all existing guard
  tests stay green; run twice, after the fix and after the final flush-site change).
- `serve/test_loop_guard.py` with the new class: **Ran 73 tests - OK** (67 existing + 6 new).
- `serve.test_loop_guard.RepeatedQuestions` alone: **Ran 6 tests - OK**:
  - `test_the_same_question_asked_again_keeps_its_answer` - the failure case (Q,A x3 + the question now): every
    answer stays between the questions, no question left without its answer.
  - `test_a_repeated_question_keeps_its_reasoning_too` - the same for `reasoning_content`.
  - `test_a_cut_never_orphans_a_question` - the floor: three different questions each answered with the same single
    paragraph; all three answers stay (without the floor the collapse would leave two questions hanging).
  - `test_a_paragraph_repeated_inside_one_answer_is_cut` - item 2: the second copy inside one answer is cut, the
    first stays, the collapse still cuts.
  - `test_a_repeated_answer_to_a_different_question_is_cut` - item 2: the repeat to the different questions is
    cut, each answer keeps its new text, no question orphaned.
  - `test_a_repeated_answer_to_an_empty_user_turn_is_cut` - item 2: the empty turns' repeats are cut (the floor
    does not fire for a turn that asked nothing).
- `py_compile` on `serve/loop_guard.py` and `serve/test_loop_guard.py`: clean.

## GPU checks left to the manager

None owed: the change is pure Python prompt construction (no engine, no CUDA/HIP, no build), and the module ran
CPU-only on the mock engines. Optionally, a served-chat smoke on any card - a chat that asks the same question three
times, watching the model answer the last one - would confirm end-to-end; nothing in this diff is GPU-bound.

## Open questions

1. **The rebuilt case vs the real JSONs.** If `wrong-1796997655` / `wrong-1796988770` differ in shape from "one
   question three times, the same answer" (slightly different question wording, tool calls mixed in), the fix covers
   them only when the question texts match after whitespace normalisation (`_key`) - a paraphrased repeat of the
   question is still cut. If the manager can drop the JSONs into the worktree, the tests can be re-cut against them.
2. **Item 1b vs item 2, resolved.** "Never leave a user turn without any answer text after it" and "repeated
   answers ... to different ... user turns [must still be cut]" collide when the repeated answer is a turn's whole
   answer. The resolution taken: the floor protects turns that asked something (non-empty text) - a question is
   never left hanging - while empty turns are cut per item 2. Consequence: a single-paragraph answer repeated to a
   different question is kept (the cut is undone); with any other text in the answer, the repeat is cut. If the
   manager wants those cut too (accepting a hanging question), the change is dropping the `q and` guard at the two
   flush sites.
3. **Prefix stability, a rare edge.** `collapse()`'s docstring promises "each message depends only on the ones
   before it, so the next request's prompt starts the same." The floor's restore depends on the turn ending (the
   next user message or the end of the list), so a request that ends mid-turn - after an assistant message, before
   the next user turn - can restore where the next request would not (a later answer in the same turn may keep the
   turn answered). Real requests end with a user or tool message, so this does not arise in practice; the existing
   prefix test (`test_the_next_request_starts_the_same`, tool rounds, empty content) is unaffected and green.
4. **`asked` records cut paragraphs' turns too**, so a paragraph cut under Q2 can justify keeping it under a later
   Q2 repeat (the user asked Q2 twice; the first answer to it was itself a cut repeat of an earlier question).
   Deliberate - the plan's rule is about the question being asked again - but noted for the record.
5. **The report's commit.** The plan says "REPORT-loop-guard-repeats.md is not committed"; the run brief says to
   write it and commit it. Committed per the brief, force-added past the shared `info/exclude` that names it (the
   house way per the earlier reports); noting the conflict here.

## Commits (named paths, no attribution lines)

- `f4061fcc94` serve: the loop guard's collapse keeps a correct repeated answer ... (`serve/loop_guard.py`)
- `07dab50860` loop-guard-repeats: tests for both sides ... (`serve/test_loop_guard.py`)
- `09284e27e7` loop-guard-repeats: the changelog line ... (`CHANGELOG.md`)
- this report (`REPORT-loop-guard-repeats.md`, force-added)

Branch `saguaro/q1-loop-guard-repeats` on `cb90505ea7` (Saguaro 1.3.6-rc4). Temp files under `scratch/`
(gitignored): `repro_repeats.py`, `probe_rule2.py`.