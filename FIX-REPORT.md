# FIX-REPORT - REVIEW-RESULT.md against PLAN-turn-reuse-families-144.md

Verdict addressed: FIX-FIRST (one blocking finding F1, nits N1-N5).  CPU only throughout - no GPU, no engine, no
nvidia-smi/rocm-smi; every command stayed inside the worktree, logs and probes under scratch/.  Commits:
b86b3acdcc (F1 + N2 + the tests), 526161dbb8 (N1, the REPORT's sentence), this report (with -f: FIX-REPORT.md
matches the shared git dir's exclude, the way every prior report and review commits itself).

## F1 (FIX-FIRST) - the three call readers drop text after the last call: FIXED, b86b3acdcc

The finding, confirmed as stated: `reply_carried`'s contract (serve/qfn_engine.py:1258-1264, "text after the last
call is another reply") is honoured by the qwen tag path (`said = text[:first] + text[last_close:]`) but not by the
three readers this branch adds - NemoChonk's `[TOOL_CALLS]`, Muse Glimmer's `<atem:invoke>` and Inkling 2's
`<|content_invoke_tool_json|>` each set `said` to the text before the first call and never kept the text after the
last call block, so a client that stripped trailing prose after a tool call was taken for "the engine's own" and
`TurnReuse.splice` put the engine's original back over the edit (the REVIEW-RESULT M3 class).

Fail-before, measured here against the pre-fix module (scratch/f1/qfn_engine_head.py, `git show HEAD:serve/
qfn_engine.py`, the FAMILIES notation plus a tail): nemochonk, ik2 and glimmer carried=True for the bare call sent
back after call+tail (must be False) and refused the reply that kept the tail in content (must be True); glm, ling
and mm3 were already correct - their `</tool_call>` closes set `last_close`.  This matches the review's table.

What changed, all in `_split_calls` (serve/qfn_engine.py:1117-1191):

- The `[TOOL_CALLS]` branch tracks the last block's end (`after`, the `[ARGS]` object's end when it decodes) and
  returns `said + " " + text[after:]` (:1129-1142) - mirroring the tag path's `text[last_close:]`.
- The tag branch tracks the same (`after = max(after, end)` over the block spans, :1180) and, where no `/tool_call`
  close set `last_close` - Glimmer's and Inkling 2's blocks have none - keeps `text[after:]` in `said` (:1184-1190).
  The qwen/glm/ling/mm3 `last_close` path is byte-for-byte the old expression, unchanged.
- Inkling 2's block span is capped at the JSON object's end (`raw_decode` at the block start, :1174-1179): its
  prose between the `{...}` and `<|end_message|>` was inside the span (the span ran to the close tag), so it never
  reached the word comparison even with the tail kept.  The cap only fires where the block starts with a JSON value
  (raw_decode raises otherwise), so no qwen/glm/ling/mm3/glimmer block is affected - their blocks start with a tool
  name or a tag, not JSON.
- The `" "` where a block was: without it, dropping the block joins the word before it to the tail's first word
  (`bash` + ` and also read README` -> `bash and...` is fine, but Inkling 2's `<|message_model|>bash` mark followed
  directly by the tail joined to `bashand`, and `_FAMILY_MARKS_RE`'s `[A-Za-z_][\w.-]*` name match then ate the whole
  joined word - the tail vanished from the fold and the bug survived the first fix attempt; measured, scratch/
  tail_check2.py run between the two edits).  `_fold_words` folds whitespace, so a clean reply's fold is unchanged.

Tests added, serve/test_host_turn_reuse.py: `ReplyCarriedPerFamily.test_text_after_the_last_call_is_another_reply`
(:102 - per family: the tail-kept reply carried, the bare call refused) and
`PrepareSplicesPerFamily.test_text_after_the_last_call_keeps_the_edit` (:174 - prepare level: the engine wrote
call+tail, the client sent the bare call back, the splice refuses - "the reply was edited" - and the request's own
prompt comes back).  The review asked for the ReplyCarriedPerFamily case per family; the prepare-level case pins
the same invariant through the real `Service.prepare`.  No existing assertion changed.

After the fix: all six families carry the tail-kept reply and refuse the bare one; qwen unchanged (the review's own
probes scratch/tail_after_call.py and scratch/tail_check2.py, re-run here: every row now reads as the contract
requires).

## Nits

- **N1 - the REPORT overstates the guard gap: FIXED, 526161dbb8.**  Re-measured against the base guard
  (scratch/failbefore_check.py's method, re-run here): GLM and Ling were already carried by the base (they write
  Qwen's `<think>` + `<tool_call>` notation - base=True for both, plain and call spellings); the extension was
  load-bearing for NemoChonk, Inkling 2, MiniMax-M3.1 and Glimmer (base=False -> new=True), four families.  Both
  places the REPORT said it - the "What changed" bullet and the step-2 verdicts paragraph - now say four, with the
  measurement cited.  The code was never in question; only the report's sentence was.
- **N2 - the `[TOOL_CALLS]` branch is family-blind: FIXED (comment), in b86b3acdcc.**  The review's ask was "a
  comment or a family hint when F1 is fixed"; the comment is at the branch (serve/qfn_engine.py:1125-1127): the
  branch fires on any text holding the literal, a qfn reply where the model merely wrote that string included, and
  the failure mode is a safe miss (the branch's `said` then disagrees with the client's content - not carried,
  never a false splice).  A family hint would mean threading the family into `_split_calls`, whose callers
  (`reply_carried`, and through it `TurnReuse.splice`) do not carry one - a wider change than the nit asks for, and
  the safe-miss mode is already pinned by the qfn suites passing unchanged.
- **N3 - the invented family marks can match prose: NO CHANGE.**  The review itself routes this as "noted only so
  the manager knows": both sides are folded identically, so a false carry needs an edit landing exactly inside a
  stripped mark, and the REPORT already discloses the marks are invented here and pinned per family by
  ReplyCarriedPerFamily.  Nothing to fix that the disclosure does not already cover.
- **N4 - the REPORT's `-f` commit vs ref/RULES.md 12-28: NO CHANGE - the manager's standing decision.**  The review
  routes it as "not re-litigated here, flagged for the manager's standing decision", on the branch's own precedent
  (37ed0ea257, 21cddc7bc9) with the coder's disclosure.  This report follows the same pattern (`-f`, named-path
  add) rather than settling the question.
- **N5 - no switch, no load-time log line: NO CHANGE - the manager's to settle.**  The review states the plan item
  is done and the rule tension is the manager's: the plan says "turn it on" (PLAN:11), the qfn precedent
  (c648f3bfb1, the branch's base) carries neither, and the REPORT discloses both (REPORT's Open questions).  A
  SAGUARO_* switch is not a cheap edit - a new env read owes config/env_reads_allow.txt and docs/SETTINGS.md (the
  review's own check_env_ban note), and OFF-until-measured would contradict the plan's step 3 - so it stays the
  later unit the REPORT frames it as.

## Re-run here (CPU only, one module at a time, venv python)

| module | result |
|---|---|
| serve.test_host_turn_reuse | 9 OK (was 7; the two new F1 tests) |
| serve.test_qfn_turn_reuse | 34 OK - qfn unchanged by the fix |
| serve.test_qfn_turn_reuse_stop | 12 OK |
| serve.test_model_host | 70 OK, 59 skipped (the card toy) - incl. the gate test |
| serve.test_turn3_reasoning_prefix | 2 OK |
| serve.test_vision_elastic | 34 OK |

All match the review's re-run figures except test_host_turn_reuse, which grew by the two F1 tests.  Fail-before for
F1 measured against the pre-fix module (above); no test weakened - the diff only adds tests and the guard fix.

## HIP / CUDA

The fix changes no C++/HIP/CUDA file (serve/qfn_engine.py and serve/test_host_turn_reuse.py - both Python; the N1
commit touches only REPORT-turn-reuse-families-144.md), so no HIP syntax check is owed and no CUDA target is
touched; nothing deferred.  The 668-file sweep belongs to the integration (ref/RULES.md:4).  No new SAGUARO_*
setting is read, so no config/env_reads_allow.txt or docs/SETTINGS.md change is owed.

## The GPU tests left for the manager (none ran here - no GPU, no engine)

The REPORT's four card runs stand unchanged, and one more now that the guard reads a tail:

1. For each family now on (qfn, glm, ling, mm3, ik2, nemochonk, glimmer), a two-turn agent chat with the reasoning
   sent back: turn 2 must log the splice and hold the prompt's prefix (REPORT:100-113's item 1).
2. A picture chat per tower family: the picture's span and IMG1 blob kept, the splice hitting (item 2).
3. ds4 and hy4 on a card: the feature off, answers exactly as before (item 3).
4. A tool-loop chat per family on: the call's tokens stay the engine's own across the loop (item 4).
5. New with F1: a chat where the model's answer carries prose after its last tool call, and the client sends the
   call back with the prose dropped, must NOT splice (the edit stands) - and with the prose kept in the message's
   content, must splice.  CPU-pinned by test_text_after_the_last_call_keeps_the_edit /
   ..._is_another_reply; the card run confirms it on a real generation.