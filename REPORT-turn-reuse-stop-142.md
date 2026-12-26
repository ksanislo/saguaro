# REPORT-turn-reuse-stop-142

Item `turn-reuse-stop` (ref/FOLLOWUPS-141.md:130): answers that end by themselves were never
remembered by `TurnReuse`, because the generator was closed before `remember()` ran. Proved, quantified,
and fixed. CPU only; no card run, no GPU/HIP/CUDA build (Python only - no HIP part, so no HIP check;
CUDA targets untouched).

## What was true

`TurnReuse.remember()` was called only in `generate_batched`'s BDONE branch
(`serve/qfn_engine.py:3103-3115` before this job). The server breaks out of its token loop on the first
stop id and closes the generator (`serve/server.py:8457-8458`, `8681`); closing runs
`generate_batched`'s `finally`, which collects the BDONE after an EOS (`_bdone_after_eos`,
`serve/qfn_engine.py:2380`, called at `:3149`) for the figures but never called `remember()`. So every
answer ending by its own stop token - including every tool-call answer, which ends the same way - was
lost. An answer the consumer drained to BDONE (max_tokens, `length`) was remembered. A cancelled or
partial answer was not, and still is not.

## Step 1 - proof (committed ff64cdd2ec)

New `serve/test_qfn_turn_reuse_stop.py` (fake batch engine behind the real `StrataEngine`, real
`Service`/`openai_chunks`, a `RealTok` byte tokenizer mapping specials to the pack's real EOS ids
248044/248046 so `Service.stop_ids` and the engine's `EOS_IDS` agree). Pre-fix: 8 tests, 4 failures,
4 passes.

- FAIL pre-fix: stop token, streaming; stop token, collected (`openai_collect`); tool-call ending
  (`finish_reason=tool_calls`); engine-direct break-on-EOS + `close()`.
- Pass pre-fix (controls): max_tokens (`length`) x2; client leaves mid-answer (cancel + close) x2,
  still not remembered after the fix - the rule did not change.

## Step 2 - what was lost (committed cea0c4e4ec)

`LossCounting` in the same file, on the fake engine: the fake's `BRA` now reports `reused=` as the
common prefix with the previous request's held stream (prompt + all but its last token). Pre-fix the
test failed at "the stop answer was remembered". The loss, measured once remembered:

- Without a record, the next turn's rendered prompt shares only `len(ids1)` tokens with the held
  stream; the reply's tokens (all `len(gen)`, here 4: `65, 66, 67, <|im_end|>`) and everything after
  them are read again.
- With the record, `prepare()` splices: `ids2[:len(ids1)+len(gen)] == ids1 + gen`, `hits == 1`, and the
  next request's `engine.last["reused"] == len(ids1) + len(gen) - 1` (the held stream; the slot serves
  the whole prompt but the reply's last token). Yes, the next turn re-read the answer before the fix.

## Step 3 - fix (committed 2291560100)

Smallest change, rule unchanged:

- `serve/qfn_engine.py:2727` - new `StrataEngine._remember_turn(prompt, out, gen0, ids, sampling,
  cancel)`: the BDONE branch's logic moved verbatim (cancel guard, `_turn` required, `_turn_hist`
  boundary derivation, `_gen_tail`).
- `serve/qfn_engine.py:3123` - the BDONE branch now calls `_remember_turn`.
- `serve/qfn_engine.py:3161-3166` - the `finally` EOS path now also calls `_remember_turn` (on the EOS
  token alone when no BDONE arrives in `_bdone_after_eos`'s 2 s; a `nonfinite` BDONE remembers
  nothing, as the BDONE branch never reached `remember()` there). A cut/partial/client-left answer
  reaches neither site, exactly as before.
- `serve/server.py:7084` - one wording line: the turn is remembered "when the reply is finished
  (its BDONE, or the EOS token's close)".

No change to which answers may be put back: `TurnReuse.remember`/`splice` untouched, no switch added
(the feature already existed; this only stops it dropping finished answers).

## Tests run (one module at a time)

- `serve.test_qfn_turn_reuse_stop` - 9 tests, OK (pre-fix: 4 failures in step 1, 1 in step 2).
- `serve.test_qfn_turn_reuse` - 28 tests, OK.
- `serve.test_qfn_finish_slot` - 2 tests, OK.
- `python -m py_compile serve/qfn_engine.py serve/server.py serve/test_qfn_turn_reuse_stop.py` - OK.

## What still needs a card (manager)

1. Real engine, one chat: answer ending on `<|im_end|>`, next turn carrying the reply back re-rendered
   (reasoning dropped / tool-call args reordered) - check `/metrics` `turn_reuse.hits` increments and
   the next turn's `reused` is the held stream (prompt + reply - 1), not just the history; first-token
   time at long context (262K class) against the unpatched behaviour.
2. Same for a tool-call turn followed by a tool result, and for a `max_tokens` cut (control: was
   already remembered).
3. A client disconnecting mid-answer must still leave nothing remembered and the slot must free at
   BDONE (the fake-engine test covers the logic; confirm no slot leak on the real engine).
4. `_bdone_after_eos` timing: confirm the BDONE lands within its 2 s on the real engine under load
   (the fix remembers on the EOS alone if it does not, so this is now a figures-only concern).

## Open questions

- Answers ending on a client stop string (not a stop id) or on a loop-guard stop still reach neither
  site and are not remembered; the plan did not ask for them and the rule was not to change. Decide
  separately if those should count as finished.
- `_bdone_after_eos` only fires when `out[-1]` is in `EOS_IDS` (248044/248046). A QFN-family template
  whose turn-end token is not one of those would still lose the record on close; the plan's scope was
  the Qwen engine's stop token.
