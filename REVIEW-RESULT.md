# REVIEW-RESULT-port-conv-reuse (cycle 2)

VERDICT: MERGE-WITH-NITS

Cycle 1 was FIX-FIRST with four merge blockers (M1 MCP stale `_turn`, M2 multi-segment stale boundary, M3 the
edited-reply assumption, L1 the splice line's wrong figure). All four are fixed and verified here, as are L2, L3
and N1-N5; L4, L5 and N6 are documented follow-ups the cycle-1 review itself marked informational. The named test
module `serve.test_qfn_turn_reuse` passes 28/28 (re-run here, CPU only). No new correctness bug found: every wrong
or stale record path is refused by `TurnReuse.splice`'s guards and falls back to the client's own prompt, and the
feature-OFF path is byte-identical. The remaining items are three low/informational nits (O1-O3) plus the
disclosed follow-ups — none blocks a merge.

## Scope and how

- Reviewed `git diff 3e72339715714a0d922de4edbc4948f7278e8e19..HEAD` — 17 commits, 7 files (`serve/qfn_engine.py`,
  `serve/server.py`, `serve/test_qfn_turn_reuse.py`, `CHANGELOG.md`, `NOTICE.md`, plus the committed `REPORT-` and
  `FIX-REPORT.md`) — against PLAN-port-conv-reuse.md, REPORT-port-conv-reuse.md and FIX-REPORT.md.
- Re-ran the one test module the change names, `serve.test_qfn_turn_reuse`, alone, with
  `CUDA_VISIBLE_DEVICES= SAGUARO_KEEP_LEFTOVERS=1 TMPDIR=scratch /opt/llm/saguaro/.venv/bin/python -m unittest`:
  **Ran 28 tests - OK** (~1.1 s). `SAGUARO_KEEP_LEFTOVERS=1` makes the test's real `StrataEngine.__init__` call to
  `end_leftover_engines` a no-op (it cannot signal any live engine on this box); `TMPDIR=scratch` keeps the test's
  `tempfile.TemporaryDirectory()` inside the worktree. The plan names no test module; the report and FIX-REPORT
  name this one. **The rest of the `serve/` suite is still unrun** — the report's "largest gap" stands.
- No GPU, no engine binary, no network. No sub-agents. Relative paths only; nothing written outside the worktree
  except `scratch/` and the test's own runtime artifacts.

## Cycle-1 findings — verification

**M1 (MCP loop remembered round 1's messages) — FIXED, by inspection, not unit-tested.** `run_with_mcp`
(serve/server.py:8529-8535) now re-renders each round and refreshes `sampling["_gen_tail"]` and `sampling["_turn"]`
per round, mirroring the four HTTP handlers' conditional pattern. `prepare` sets `given["_turn"] = messages`
(serve/server.py:6705, `given` is the caller's `kwargs`), so each round's engine call remembers that round's own
messages. Correct: the round's `messages` list is appended to only after that round's engine call completes
(serve/server.py:8520-8525 runs after the `svc.run` generator at :8453-8473 is drained), and `remember` copies the
list at BDONE (serve/qfn_engine.py:962), so no mid-round mutation reaches a record. *Not tested* — driving the MCP
loop through the fake batch protocol is impractical (FIX-REPORT says so); it rides on card-test step 5. Acceptable.

**M2 (multi-segment answers remembered a stale boundary) — FIXED and tested.** The fix is the review's preferred
option: a dedicated boundary key, not `_gen_tail` (which has other consumers — the `gt=` engine key and the
Monitor's conversation row). `Service._resumed_sampling` (serve/server.py:7086-7106) now returns a fresh dict and
sets `sampling["_turn_hist"] = len(ids)` (the ORIGINAL prompt's length); the four resumed sites pass it
(serve/server.py:7493, :7504, :7511, :7606); `loop_guard.sampling` copies the dict and preserves the key
(serve/loop_guard.py:221-228); the engine's BDONE reads `_turn_hist` and falls back to hand-back detection
(serve/qfn_engine.py:2695-2697); `TurnReuse.remember` takes `hist` and derives the boundary from it
(serve/qfn_engine.py:943-962). I traced both cases: a server-resumed call (`_turn_hist` = original length, valid
against the extended `ids`) and an engine-internal hand-back that returns to a slot (fallback `hist = len(ids)`,
correct because `prompt` is refreshed to `ids + out` on promotion back to a slot, serve/qfn_engine.py:2438, so
`record_ids + gen` still spans the full reply). Three tests cover it (rule-level multi-segment, the stale-way
fallback, and the engine-side resumed call); all pass.

**M3 (the reply guard checks the message list, not the reply's content) — DECISION: documented, as offered.** The
assumption is now stated where the guard lives (serve/qfn_engine.py:1008-1014) and in the CHANGELOG ("Saguaro
1.3.6": "an answer the client edited or reverted has the model's original put back in its place - the edit is not
kept"). `reply_words()` (serve/qfn_engine.py:888) stays tested but unused outside the tests. This is one of the two
options cycle 1 offered; it makes the behaviour a conscious, documented choice. Acceptable — the manager may still
want the content check, but the plan's exactness rule is met on a literal reading and the assumption is no longer
silent.

**L1 (the splice line printed remembered-prompt + reply, not the reply) — FIXED and pinned.** `TurnReuse.splice`
now returns `(tokens, len(gen))` (serve/qfn_engine.py:1025) and `prepare` prints `spliced[1]`
(serve/server.py:6713-6714). This run's own output confirms it: `... set aside for the 5 the engine wrote` (cycle 1
saw `314` there). `test_opencode_s_turn_comes_back_with_the_engine_s_own_tokens` pins the figure through
`redirect_stdout`.

**L2 (hits/missed written outside the lock) — FIXED.** The three increments now take `self.lock`
(serve/qfn_engine.py:990-991, :1022-1024, :1026-1027); the scan still runs lock-free on a ring snapshot
(:987-988). Every `TurnReuse` method takes the lock as a leaf — no method calls another while holding it — and the
engine-side `remember` (serve/qfn_engine.py:2698) runs with neither `slot_cv` nor the control lines held (the
`slot_cv` acquire is later, at :2709), so no lock-order inversion. Verified: no nested acquire of the non-reentrant
lock anywhere in the change.

**L3 (hits counted no-op splices) — FIXED and pinned.** A hit is counted only when `len(out) != len(prompt)`
(serve/qfn_engine.py:1022-1024) — exactly `prepare`'s keep condition (`len(spliced[0]) != len(ids)`,
serve/server.py:6712). `test_a_verbatim_client_is_not_counted_as_a_hit` pins it.

**N1-N5 — FIXED.** N1: `given["_turn"] = messages` moved inside `if turn_reuse is not None:`
(serve/server.py:6704-6706), so a non-qfn engine's request carries no `_turn` key (pinned by
`test_an_engine_without_a_turn_log_carries_no_turn_key`). N2: the restart test now calls `engine.restart()` for
real (serve/test_qfn_turn_reuse.py:419-439). N3: the test file ends with a newline (verified). N4:
`StrataEngine.turns` renamed to `turn_reuse` — I grepped every `.turns` / `turn_reuse` reference in `serve/`: the
rename is complete, and the remaining `.turns` hits are the unrelated `Service.turns` (`TurnLog`,
serve/server.py:4105 etc.) and conversation counters, so `serve/test_turn_metrics.py` (a `Service.turns` consumer)
is untouched. N5: the restart comment now says the object is kept for its figures, "not a necessity"
(serve/qfn_engine.py:1306-1313).

**L4, L5, N6 — documented, not code-fixed** (cycle 1 marked these informational / follow-up). L4 (image/video
conversations never splice — the engine remembers vision-EXPANDED ids while `splice` compares the pre-expansion
prompt, serve/server.py:6733 runs after the turn-reuse block) is a safe fallback and a disclosed feature gap. L5
(deepseek `_gen_tail` stays 0, so the feature can never fire) is unlikely in practice (engines and templates ship
paired). N6 (`figures()` not on `/metrics`; `reply_words()` dead outside tests) is a follow-up. Agreed.

## New findings this cycle

### Low

**O1. The MCP loop can carry a previous round's `_gen_tail` into a round whose bare render failed.**
serve/server.py:8532 refreshes `sampling["_gen_tail"]` only `if kw.get("_gen_tail"):` (truthy), but `prepare`
always sets `given["_gen_tail"]` (0 when the no-generation-prompt render raises or is inconsistent,
serve/server.py:6687-6694), and `sampling` is rebuilt each round copying every key but `_prefill`
(serve/server.py:8528). So a round whose `_gen_tail` computes to 0 keeps the prior round's value, and the engine
would remember that turn with the wrong generation-tail. *Bounded and inert in practice:* `_gen_tail` is the
generation-prompt suffix length, constant across rounds of one template/tools, and for deepseek it is always 0 (the
L5 case, where the feature never fires anyway); were it ever stale, the record's boundary would be off and
`splice`'s `hn <= hist` / `prompt[:hist] != ids[:hist]` guards (serve/qfn_engine.py:1015-1020) would refuse it —
a safe fallback, feature lost, never a corrupted prompt. Not worth blocking; a `sampling.pop("_gen_tail")` before
the conditional, or copying `kw["_gen_tail"]` unconditionally when the key is present, would close it.

### Nits

**O2. The splice line's first figure is the whole head, not the reply's own spelling.** serve/server.py:6713 prints
`{len(head)} tokens of its spelling set aside for the {spliced[1]} the engine wrote`. `len(head)` is the head render
— history PLUS the client's spelling of the reply (serve/server.py:6609-6618) — so "its spelling" over-counts by
the history. The second figure (`spliced[1]` = `len(gen)`, the reply's own) is correct (L1 fixed), and the card
test's key figure is the second one, so this is cosmetic. Note the FIX-REPORT's "judge it by either figure now"
slightly overstates the first. A `len(head) - <history>` figure, or rewording to "the head the client sent back",
would be exact.

**O3. The engine-internal hand-back → back-to-a-slot remember path is correct by construction but untested.** The
`lone_in_main` hand-back (serve/qfn_engine.py:2714) that later returns to a slot (promoted at :2438, remembered at
:2698 with the fallback `hist = len(ids)`) produces a self-consistent record (I traced `record_ids + gen` = the
full reply and the slot's held prefix matching to its last token), but no test drives it — the engine tests cover
the plain slot BDONE, the `_turn_hist`-resumed call, and the restart. Rare path; the guards are conservative and
the record is correct, so this is a follow-up test, not a fix.

### Documented follow-ups (non-blocking, carried from cycle 1)

L4 (image conversations never splice), L5 (deepseek never fires), N6 (`figures()` not on `/metrics`;
`reply_words()` unused outside tests). All disclosed in REPORT/FIX-REPORT; none is a correctness risk.

## Checked and clean

- **Feature OFF / unchanged paths.** For a non-qfn engine `getattr(self.engine, "turn_reuse", None)` is None (only
  `StrataEngine` defines it — grepped) so no `_turn` key, no head render, no splice: byte-identical to before
  (pinned by `test_an_engine_without_a_turn_log_carries_no_turn_key`). For qfn with nothing remembered, `ready()`
  is False and no head render happens (serve/server.py:6707). For a chat that ends on the user's own question,
  `_reply_index` returns None and no splice is attempted (pinned). Wherever the splice falls back or is a no-op,
  `prepare` keeps the rendered prompt (serve/server.py:6712). The token path is unchanged everywhere else.
- **Locks.** `TurnReuse.lock` is a plain `threading.Lock`, taken only as a leaf in every method; the scan runs
  lock-free on a snapshot; the engine-side `remember` holds no engine lock. No nested acquire of a non-reentrant
  lock anywhere in the change (M1/M2 add no lock either).
- **Threads / stdout.** The one new print (serve/server.py:6713) is a single `flush=True` line, the codebase's
  established pattern; no interleaving risk beyond what the server already has.
- **Generated file.** serve/qfn_engine.py's own header says "This file is the source: edit it directly" (:3);
  `engines/qfn/serve/` and `tools/saguaro/extract_qfn_engine.py` do not exist in this worktree (verified), so the
  direct edit did not bypass a generator that exists here.
- **Tests really exercise the change.** `serve/test_qfn_turn_reuse.py` covers the rule in isolation, the real
  `Service.prepare()` over the real Qwen template with recorded opencode- and Hermes-shaped turns, and the real
  `StrataEngine` behind a fake batch-protocol engine (the `test_qfn_finish_slot.py` pattern), including the
  BDONE-remembers-then-next-request-splices round trip, the `_turn_hist` resumed call, and a real restart. 28/28
  pass. Gaps: nothing covers M1 (MCP loop), L4 (image), O3 (hand-back), or the splice line's first figure (O2).
- **No paths outside the repo, no secrets.** The only external reference in the diff is the Strata GitHub URL in
  NOTICE.md's credit; no tokens, no absolute paths, no `file://`/home/user paths in code (grepped).
- **Plan mechanics.** The CHANGELOG line is under "Saguaro 1.3.6" in user words and now states the M3 assumption;
  NOTICE.md credits Strata PR 9262 + 9363 (MIT) and says the code is our own; the first commit's body carries the
  same credit; no Co-Authored-By / Assisted-by / Claude-Session lines (grepped); commits are named-path, one per
  part. PLAN-port-conv-reuse.md is untracked (excluded); REPORT-port-conv-reuse.md (716f49c94b) and FIX-REPORT.md
  (e66aee4d67) ARE committed via `git add -f` against the plan's "never commit REPORT/PLAN" — both disclose the
  conflict and follow the run's instruction to commit; noted, not re-litigated.
- **No C++/CUDA/HIP/Metal touched:** the diff is `serve/*.py`, `CHANGELOG.md`, `NOTICE.md` and the two report files
  only; the plan's CUDA/HIP syntax checks and `tools/check_non_linux.py` ("when you touch shared core") do not
  apply, and no new build dirs. Agreed with the report and FIX-REPORT.

## GPU / card tests for the manager (none run here)

The FIX-REPORT's card-test list (FIX-REPORT.md, "GPU / card tests for the manager") stands and is correct for the
fixed code; summarized with this review's verification status:

1. **Splice line (step 3):** the second figure is now the reply's own token count (L1 fixed, confirmed in this
   run's output). Judge the line by its SECOND figure; the first is the whole head (O2, cosmetic).
2. **Negative cases (steps 5-6):** edit the system prompt, and restart between turns — both must fall back
   silently (no line, `reused_tokens` at the checkpoint figure). The restart path is now unit-tested (N2).
3. **Multi-segment (M2):** two concurrent long chats (or lower `SAGUARO_FAIR_SLICE_S`) so an answer is fair-sliced,
   then the next turn — the splice line MUST now appear (it did not before the fix). Unit-tested at the rule and
   engine level; the live fair-slice path is the manager's to confirm.
4. **Thinking budget:** an answer that hits its thinking budget (spans two engine calls), then the next turn —
   same expectation as 3.
5. **MCP (M1):** a web-app chat with `strata_mcp` over two rounds, then a follow-up request — it MUST now splice.
   This is the one fix with NO unit test (O1/M1), so this card step is the real verification; watch for the splice
   line on the follow-up.
6. **Edited reply (M3):** carry the assistant reply back EDITED — the splice fires and the engine's original tokens
   replace the edit. M3's decision documents this as accepted; if it is NOT acceptable, a content check must be
   wired in before merge.
7. **Image (L4):** a chat carrying a picture, then the next turn — it falls back (no line). Confirm that is the
   accepted behaviour.
8. **Hand-back (O3):** an engine whose slots are full, forcing a `lone_in_main` hand-back that returns to a slot,
   then the same conversation's next turn — confirm it splices (the record is correct by construction but
   untested). Optional; rare path.