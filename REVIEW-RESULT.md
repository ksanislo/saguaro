# L10 review - verdict: MERGE-WITH-NITS

Review of `git diff 9f7b54390..HEAD` (commits `0e0800b78` step 2, `2fd8df6c2` report) against
PLAN-l10-ling-role-end.md / REPORT-l10-ling-role-end.md. Read-only; nothing but this file written.

## Verified sound

- **The diagnosis holds.** Engine side: `emit_token` prints `T <id>` before the stop check
  (src/ling/ling_main.cu:1386-1393, `is_eos` = `c.is_stop_id` at :986, no `!no_stop` guard - serve mode
  always honours stops, incl. the drafter's accept rounds at :1536/:1539); `--no-stop` exists only on
  the chat/bench path (:1748, checked before printing at :1957 - which is why engine-direct 2K runs
  looked clean); the vocab scan collects `<|role_end|>` into `stop_ids` (src/ling/ling_model.cu:960,
  `is_stop_id` src/ling/ling_model.hpp:62-64). All report line references check out.
- **The fix is the right shape and the smallest one.** serve/server.py:3752 adds
  `_special_ids("<|role_end|>")` to `stop_ids`; :3763 adds `"<|role_end|>"` to `stop_texts` inside the
  existing single-token guard (:3759-3764). Single-id case: the loop breaks at server.py:7268-7295 with
  `finish="stop"` and the token's text never reaches the parser (nothing is fed before the break);
  spelled-out case: the held-tail scan at :7319-7343 cuts mid-marker, `stopped` -> `finish="stop"` at
  :7379. Both mirror the GLM `<|user|>` precedent (:3735-3737) exactly.
- **Feature OFF / other models unchanged.** Both entries pass through `_special_ids` (server.py:3332-3334
  semantics; returns `[]` unless the encoding is one token) and the `stop_texts` guard filters non-specials,
  so every vocabulary without a single-token `<|role_end|>` gets byte-identical `stop_ids`/`stop_texts`
  and identical loop behaviour; a `<|` in their answers stays text. Grep shows `role_end` used only by the
  Ling family (tools/ling/chat_template.jinja, saguaro.py:5824, src/ling/), so no other shipped model
  picks the entries up.
- **Locks / threads / stdout:** the change acquires no lock, starts no thread and adds no print - no new
  nesting and no new interleaving surface (the touched code is `Service.__init__` and the token loop;
  `status_lock` at :7753 is untouched).
- **Generated file rule:** `serve/qfn_engine.py` is not in the diff, and none of the diff's roots are its
  generator's roots - the generator extracts from engines/qfn/serve/server.py
  (tools/saguaro/extract_qfn_engine.py:9,13-15), not the shared `Service` - so no extract was owed. The
  report says the same and is right.
- **Tests really exercise the change.** Re-ran on CPU, one module at a time:
  `serve.test_server.LingRoleEnd` 3 OK; `serve.test_server` 219 OK (67 s, matches the report's 219 =
  216 + 3); `scratch/ling_role_end_tokenizer_check.py` PASSED; `py_compile` clean on both touched files.
  Stronger: ran the HEAD `LingRoleEnd` against the base `serve/server.py` (`git show 9f7b543:serve/server.py`
  in a scratch copy) - both marker tests fail with exactly the incident symptom
  (`'...in a loop.<|role_end|>and again', 'length'`), the lookalike test passes; the 8 further errors in
  that scratch run are artifacts of the incomplete copy (e.g. WebApp savings pricing needs directories
  the copy lacks - the same test passes in the full tree), not base-code failures.
- **Scope:** diff touches only serve/server.py (2 hunks), serve/test_server.py (1 class), CHANGELOG.md
  (one bullet under the 1.2.8 draft), plus the REPORT; no out-of-repo paths read or written, no secrets,
  no commit trailers (Co-Authored-By/Claude/Assisted-by greps clean). Commit-per-step and house message
  style followed. The plan's "copy the incident logs into ref/" was impossible inside the worktree and
  the report says so and answered from code + CPU tokenizer instead - the right call.

## Nits (none blocking)

1. LOW - serve/server.py:3760-3761: the new comment reads "Ling's `<|role_end|>` rides here too: past its
   trained length the 12-02 run let the marker through into the answer", which pins the incident on the
   spelled-out shape; the report's own open question 1 says the shape is unknown and expects the single
   token (the :3752 entry is the one that would have caught it). Reword to "the run let the marker
   through; either shape ends the answer now" or similar.
2. LOW - behaviour note, not a regression: because Ling's `eos_ids` is `set(stop_ids)` (server.py:3793),
   a *quoted* single-token `<|role_end|>` inside a code fence still ends the turn (:7266 makes `quoted`
   require `t not in eos_ids`) while the spelled-out variant is quote-skipped by the fence rule (:7332-7334).
   This asymmetry is exactly how every other engine's EOS already behaves (DeepSeek's
   `<｜end▁of▁sentence｜>`), and it is the intended "treat it as the engine-EOS" choice; noting for the record.
3. LOW - thinking-mode behaviour change to watch on the card: a single-token `<|role_end|>` that arrives
   while the parser is still `reasoning` with nothing answered now takes the EOS branch at :7220-7224
   (stop or think-restart) where before its text streamed into the reasoning. Consistent with the other
   engines' EOS handling and flagged as open question 3 in the report; the report's manager list should
   keep that thinking-on card case.
4. INFO - the `eos_ids == stop_ids` classification relies on Ling's pack tokenizer naming no `"eos"` in
   `special_ids`; the tokenizer's keys are GGUF keys (tools/strata_tokenizer.py:199,316) as the report
   says, but the real Ling pack GGUF is not in this worktree to confirm. Behaviourally moot: the answer
   ends at the marker under either classification; only the quote-skip nuance of nit 2 rides on it.

## Left for the manager (GPU - nothing here touched a card)

The report's list stands and is complete: (1) the 270K incident re-run (expect no `<|role_end|>` in the
text, `finish_reason: stop`; the engine's `T` lines say which shape the model wrote); (2) one short Ling
request through the server; (3) one drafter-on (MTP) answer; (4) optionally the full serve suite as CI
runs it. No GPU code was built or run here; CPU tests only.
