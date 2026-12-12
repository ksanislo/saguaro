# FIX-REPORT-port-conv-reuse

Fixes for `REVIEW-RESULT.md` on the `PLAN-port-conv-reuse` branch (conversation turn-reuse / re-injection, the
port of Strata PRs 9262 + 9363). One commit per fix, named paths only, no attribution lines. The named test
module `serve.test_qfn_turn_reuse` passes **28/28** (it was 23/23 at review; five tests added), CPU only - no
GPU, no engine binary, no network.

**Disposition:** the four merge blockers are fixed (M1, M2, M3 and L1 - the card test's own verification line),
and every cheap follow-up is fixed (L2, L3, N1-N5). The three findings the review itself marks document /
informational / follow-up (L4, L5, N6) are documented below rather than code-fixed, each with the review's own
rationale. Nothing in the diff was left unaddressed.

**Generator-rule note.** The fixes edit `serve/qfn_engine.py` directly. The task's boilerplate ("edit
`engines/qfn/serve/server.py`, regenerate through `tools/saguaro/extract_qfn_engine.py`") does not apply here:
neither path exists in this worktree, and `serve/qfn_engine.py`'s own header (:2) says "This file is the
source: edit it directly." The review confirms this under "Checked and clean" - the change did not bypass a
generator that exists here.

## Finding -> change

### Medium (merge blockers)

**M1 - the MCP tool loop remembers round 1's stale messages, so the feature dies for MCP conversations.**
Fixed (`06bdaaf9b5`). `run_with_mcp` (serve/server.py) now refreshes `sampling["_turn"]` and
`sampling["_gen_tail"]` on every round, mirroring the exact conditional pattern the four HTTP handlers already
use, so round 2+ remembers its own round's messages instead of round 1's. *Not unit-tested:* driving the MCP
tool loop through a fake batch protocol is impractical, so this rides on the review's card-test step 5 (a
two-round `strata_mcp` web-app chat) on the GPU.

**M2 - multi-segment answers remember an extended prompt with a stale boundary, so the next turn always falls
back (the feature is lost under load and in thinking mode).** Fixed (`900aa4dedc`) with the review's preferred
option - a dedicated boundary key, *not* `_gen_tail` itself, which has other consumers (the `gt=` engine key at
serve/server.py:2488 and the Monitor's conversation row at :7746). `TurnReuse.remember` takes a new `hist`
argument carrying the **original prompt's length**; the record stores `hist`; `splice` derives the boundary from
`hist`, falling back to `len(ids)` when `hist` is absent or stale. `Service._resumed_sampling` now returns a
fresh dict per call and sets `sampling["_turn_hist"] = len(ids)`; the four resumed sites pass it; the engine's
BDONE reads `_turn_hist`, else falls back to hand-back detection (`len(ids) if len(prompt) > len(ids) else
None`). Three tests added: `test_a_multi_segment_answer_splices_from_the_original_prompt_s_length`,
`test_a_resumed_call_remembered_without_its_boundary_falls_back` (pins the stale-way fallback), and
`test_a_resumed_call_is_remembered_from_the_original_prompt_s_length` (engine-side; calls `generate` directly
with `_turn`/`_gen_tail`/`_turn_hist`).

**M3 - the reply guard checks the message list, not the reply's content, so a client that edits or reverts the
assistant message there has its edit silently overwritten by the engine's original tokens.** Decision:
**documented the assumption; did not wire a content check** (`f0395e1628`). The review offered two options; a
content check is hard - the server would have to assemble the assistant message it sent and compare across
templates - so instead the assumption is stated where the guard lives (a comment at the `back = messages[at]`
guard, serve/qfn_engine.py:1008-1011) and in the CHANGELOG ("Saguaro 1.3.6" section, lines 36-38: "It takes the
answer sent back as the model's own re-spelled, so an answer the client edited or reverted has the model's
original put back in its place - the edit is not kept."). This makes it a conscious choice rather than a
surprise. `reply_words()` stays tested but unused outside the tests (see N6). Card-test step 6 exercises this
on the GPU.

### Low

**L1 - the splice log line printed the wrong number, and it is the line the card test keys on.** Fixed
(`33fab8a393`). `TurnReuse.splice` now returns `(tokens, len(gen))`, and `prepare` prints the reply's own token
count (`spliced[1]`) instead of `len(spliced) - len(ids) + len(head)`, which evaluated to remembered-prompt +
reply. `test_opencode_s_turn_comes_back_with_the_engine_s_own_tokens` now pins the line through
`contextlib.redirect_stdout`. The card-test step 3 figure is correct now.

**L2 - `hits` / `missed` were written outside `TurnReuse.lock`.** Fixed (`8e0a6be8a3`). The three
mutually-exclusive increments in `splice` now take `self.lock` (a leaf lock - no nesting; the scan still runs
lock-free on a ring snapshot). *Not deterministically unit-tested* (a lost update is hard to force); the fix is
trivially correct and every existing test still passes.

**L3 - `hits` counted splices that `prepare` then threw away.** Fixed (`28ec7684cb`). A hit is now counted only
when `len(out) != len(prompt)` - exactly `prepare`'s keep condition (`len(spliced[0]) != len(ids)`) - so a
verbatim client's no-op splice is not counted. `test_a_verbatim_client_is_not_counted_as_a_hit` pins it.

**L4 - image/video conversations never splice (the engine remembers vision-EXPANDED ids; `splice` compares
against the rendered, pre-expansion prompt).** Documented, not code-fixed. `vision.expand` (serve/server.py:6732)
runs after the turn-reuse block, and the handler sends the expanded ids to the engine, so once any picture is in
the conversation `hn <= hist` / `prompt[:hist] != ids[:hist]` refuse every record. This is a **safe fallback**
(no prompt is corrupted) but a feature gap for vision chats (opencode sends screenshots). The review says it is
"Worth a report line at least"; a real fix would require `splice` to operate on the expanded ids, which is not
a nit and is out of scope here. Card-test step 7 confirms the fallback is the accepted behaviour.

**L5 - on a deepseek template the feature can never fire.** Documented, not code-fixed. `_gen_tail` stays 0 for
deepseek (serve/server.py:6687-6694), so every record's `hist = len(ids)` and `hn <= hist` refuses. The review
calls this **informational**: the qfn engine and the deepseek template ship paired, so the combination is
unlikely in practice, and the guard there is silent (it falls back to the client's own prompt; nothing is
corrupted).

### Nits

**N1 - `given["_turn"]` was set unconditionally, a behaviour delta on the feature-OFF path.** Fixed
(`1093db0a82`). Moved `given["_turn"] = messages` inside `if turn_reuse is not None:`, so a non-qfn engine's
request carries no `_turn` key and the feature-OFF path is byte-identical. Added a `NoTurnsEngine` stub and
`test_an_engine_without_a_turn_log_carries_no_turn_key`. (Verified every `_turn` reader uses `.get()` guarded by
`is not None`, so dropping the key for non-qfn engines is inert.)

**N2 - `test_a_restart_empties_the_records` never restarted the engine.** Fixed (`f243217cf5`). The test now
calls `engine.restart()` for real (re-applying the fake `Popen` for the respawn) and asserts `ready()` is False
and `figures()["kept"] == 0`, covering the restart path (`restart()` -> `__init__`). Verified non-flaky over
three runs; `close()` ends the fake engine in 0.0 s.

**N3 - the test file had no trailing newline.** Fixed (`9ff7dcfb1b`).

**N4 - `Service.turns` (a `TurnLog`) and `StrataEngine.turns` (a `TurnReuse`) shared a name on different
objects.** Fixed (`c0478542f8`). Renamed `StrataEngine.turns` -> `turn_reuse` - the safer side, because
`Service.turns` is consumed by `serve/test_turn_metrics.py`, which is not a named/runnable module here. Updated
the guard/assign/`forget`/`remember` in qfn_engine.py, the `getattr` and the local in `prepare()`
(serve/server.py:6703-6711), and the `StubEngine` stub plus every `engine.turns` reference in the test file. The
test-local `TurnReuseRule.self.turns` (a standalone `TurnReuse`, not the engine's attribute) and `Service.turns`
(the `TurnLog`) are untouched. A pure rename (29 lines changed, 29 added / 29 removed, no behaviour change);
28/28 tests pass.

**N5 - the restart comment overstated why the object is kept across a restart.** Fixed (`a19c5a2b11`). The
comment now says the object is carried for its `hits`/`missed` figures, "not a necessity" - unlike `slot_cv`'s
waiters, which must be kept because something external holds them.

**N6 - `figures()` is not published on `/metrics`, and `reply_words()` is dead code outside the tests.**
Documented, not code-fixed, per the review's "fold into M3's decision and the `/metrics` follow-up."
`reply_words()` stays tested but has no production caller - M3's decision was to document the assumption rather
than wire a content check, so there is nothing for it to be called by yet. Publishing `figures()` on `/metrics`
is a follow-up: the figures exist and are tested, they are simply not served.

## Tests run

The one module the plan/report names, run alone, CPU only (no GPU, no engine binary, no network):

```
CUDA_VISIBLE_DEVICES= SAGUARO_KEEP_LEFTOVERS=1 TMPDIR=scratch \
  /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_qfn_turn_reuse
```

**Ran 28 tests - OK** (~1.1 s). `SAGUARO_KEEP_LEFTOVERS=1` makes the test's real `StrataEngine.__init__` call to
`end_leftover_engines` a no-op, so the run cannot signal any live engine on the box; `TMPDIR=scratch` keeps the
test's `tempfile.TemporaryDirectory()` inside the worktree. **The rest of the `serve/` suite is still unrun** -
the report's "largest gap" stands, and M1 is exactly the kind a broader suite would have caught, which is why it
rides on the card test below.

Five tests were added during the fixes (23 -> 28), verified against `716f49c94b`:
`test_a_multi_segment_answer_splices_from_the_original_prompt_s_length`,
`test_a_resumed_call_remembered_without_its_boundary_falls_back`,
`test_a_resumed_call_is_remembered_from_the_original_prompt_s_length` (all M2),
`test_an_engine_without_a_turn_log_carries_no_turn_key` (N1), and
`test_a_verbatim_client_is_not_counted_as_a_hit` (L3). L1's figure is now pinned by the existing
`test_opencode_s_turn_comes_back_with_the_engine_s_own_tokens`; N2's restart is now real inside the existing
`test_a_restart_empties_the_records`.

## GPU / card tests for the manager (none run here)

The review's card test (REVIEW-RESULT.md, "GPU / card tests for the manager") stands, updated for these fixes:

1. **Splice line (step 3):** the second figure is now the reply's own token count (L1 fixed) - no longer
   remembered-prompt + reply. Judge it by either figure now.
2. **Negative cases (steps 5-6):** edit the system prompt, and restart between turns - both must fall back
   silently (no line, `reused_tokens` at the checkpoint figure).
3. **Multi-segment (M2):** run two concurrent long chats (or lower `SAGUARO_FAIR_SLICE_S`) so an answer is
   fair-sliced, then send the next turn - the splice line **must now appear** (it did not before the fix).
4. **Thinking budget:** a chat whose answer hits its thinking budget (so the answer spans two engine calls), then
   the next turn - same expectation as 3.
5. **MCP (M1):** a web-app chat with `strata_mcp` over two rounds, then a follow-up request - it **must now
   splice** on the follow-up (it did not before the fix).
6. **Edited reply (M3):** carry the assistant reply back EDITED (different text at that position) - the splice
   fires and the engine's original tokens replace the edit. M3's decision documents this as accepted; if it is
   *not* acceptable, a content check must be wired in before merge.
7. **Image (L4):** a chat carrying a picture, then the next turn - it falls back (no line). Confirm that is the
   accepted behaviour.

## Notes

- **Commits,** on top of `716f49c94b` (the implementer's report), one per fix: `33fab8a393` (L1), `06bdaaf9b5`
  (M1), `900aa4dedc` (M2), `f0395e1628` (M3), `8e0a6be8a3` (L2), `28ec7684cb` (L3), `1093db0a82` (N1),
  `9ff7dcfb1b` (N3), `a19c5a2b11` (N5), `f243217cf5` (N2), `c0478542f8` (N4).
- **This file** (`FIX-REPORT.md`) is listed in `.git/info/exclude` (alongside `REVIEW-BRIEF.md`,
  `REVIEW-RESULT.md`, `PLAN-port-conv-reuse.md`). It is committed here with `git add -f` per the task's explicit
  instruction to commit it, following the `REPORT-port-conv-reuse.md` precedent (committed via `-f` with the
  conflict disclosed).