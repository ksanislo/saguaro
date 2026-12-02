# L10 REPORT - Ling-3.2-air: "<|role_end|>" printed into the answer (Saguaro 1.2.8)

Branch `saguaro/q1-l10-ling-role-end`, base `9f7b54390` (1.2.8 dev). No GPU was built or run; no
server was started; nothing outside this worktree was read, listed or written.

## Step 1 - which shape it was, and where the marker slipped through

The plan's evidence folder (`/data/llm/logs/incidents/20261202-ling-270k/`) is outside this
worktree and was not readable; `ref/` as delivered holds the reference forward (`ref/ling.py`,
`ref/glm.py`, `ref/load.py`, `ref/upstream-llama.cpp`), not the logs. The question was answered
from the code plus a CPU exercise of the tokenizer's GGUF path.

**Engine side: the single-id stop IS honoured, on every serve path.** `ling::Model` collects the
turn markers by scanning the GGUF vocab - `<|role_end|>`, `<|endoftext|>`, `<|im_end|>`,
`<|eot_id|>` (`src/ling/ling_model.cu:960`, `stop_ids` + `is_stop_id` in
`src/ling/ling_model.hpp:62-64`). The serve loop's `emit_token` (`src/ling/ling_main.cu:1386`)
checks `is_eos` for every token it emits - plain decode AND the drafter's accept rounds
(`ling_main.cu:1536/1539`) - and serve mode has no `--no-stop` (that flag exists only on the chat
path, `ling_main.cu:1748/1957`). A YaRN crossing only changes positions, not these checks. So the
engine stopped at the marker and its DONE said `stop`.

**Server side: that is where the marker reached the text.** `emit_token` prints `T <id>` *before*
checking `is_eos` - the wire every engine speaks: the engine sends its turn-end token and the
SERVER ends the answer at it and keeps its text out (the comment at `serve/server.py:3735`, for
GLM's `<|user|>`: "the engine stops on it, and it must not reach the answer's text either"). The
server's two lists never learned Ling's marker:

* `self.stop_ids` (`serve/server.py:3737-3754`) - GLM, DeepSeek, MiniMax, Hy4, ERNIE, Inkling
  entries, no Ling;
* `self.stop_texts` (`serve/server.py:3762-3764`) - the spelled-out scan, same story.

So whatever shape the model wrote, the token's text - `token_bytes` returns a CONTROL token's
literal (strata_tokenizer.py `token_bytes`) - streamed into the answer while the DONE said stop.

**The tokenizer, on CPU** (no real GGUF here; `scratch/ling_role_end_tokenizer_check.py` writes
the smallest Bailing-shaped GGUF with `tools/gguf_writer.py` and reads it with
`tools/strata_tokenizer.py`): with the markers as GGUF token type 3 (CONTROL) - which is what the
HF `added_tokens` and the llama.cpp conversion of `bailingmoe3` write - `<|role_end|>` encodes to
ONE id with `parse_special=True` (what the server's `_special_ids` rule sees) and to 12 ordinary
byte pieces with `parse_special=False` (so the spelled-out variant is possible for the model); a
vocab that has no such token encodes the string to pieces too, which is why the lists are guarded
by "single-token encodings only". `PASSED`.

**Verdict.** (b)-shaped root cause, generalized: a single-id stop WAS honoured - inside the engine
- but the server, which is the one that must swallow the marker's text, did not know Ling's
marker at all; and the (a)-shaped safety net (stop STRING) was missing too. Both are one-entry
fixes in `serve/server.py`; the incident's raw ids (which of the two the model literally wrote)
can be read off the card re-run's engine log, and the fix covers both regardless.

## Step 2 - the fix, files changed

Commit `0e0800b78` ("L10 step 2 ..."):

* `serve/server.py` - `Service.__init__`: `self.stop_ids` gains `_special_ids("<|role_end|>")`
  (single-token case: the loop breaks at 7268 with `finish="stop"`, the token's text is never fed
  to the parser); `self.stop_texts` gains `"<|role_end|>"` (spelled-out case: the held-tail scan
  at 7319 cuts the answer mid-piece, `stopped` -> `finish="stop"` at 7379). Both ride the existing
  guard "only markers that are special tokens in this vocabulary count", so every model without a
  single-token `<|role_end|>` in its vocab is untouched and a `<|` in their answers stays text.
  Ling's `eos_ids` is `stop_ids` (the pack tokenizer's `special_ids` carries GGUF keys, no `eos`
  word), so the marker is treated as Ling's engine-EOS (quote-skip does not apply to an EOS, and
  `ignore_eos` now bans it too) - consistent with every other engine's EOS. No engine change, no
  wire change.
* `serve/test_server.py` - new `LingRoleEnd` class (3 tests) beside `SpelledStopMarker`:
  marker as one CONTROL token -> answer ends, finish `stop`, no marker text; marker spelled out of
  ordinary bytes -> same; `a <|role|> tag and a partial <|role_end` -> passes whole, finish
  `length`.
* `CHANGELOG.md` - the bullet under "Saguaro 1.2.8 (unreleased - draft)".

`serve/qfn_engine.py` untouched - its generator roots are QFN's engine driver
(`tools/saguaro/extract_qfn_engine.py`), not the shared `Service`, so no extract was owed.
`ref/ling.py` was consulted for the architecture only; not modified.

## Tests run (CPU only, one at a time, no GPU, no server)

* `scratch/ling_role_end_tokenizer_check.py` (via /opt/llm/saguaro/.venv/bin/python) - PASSED
  (outputs above).
* `python -m unittest serve.test_server.LingRoleEnd -v` - 3 OK.
* `python -m unittest serve.test_server` (the module carrying the new CPU test - the plan names
  only "a CPU test") - **219 OK** (216 before the change + 3 new), 80 s.
* `py_compile` clean on `serve/server.py` and `serve/test_server.py`.

## Left for the manager (GPU / card)

1. Re-run the incident case (RX 9070 XT, test/batch128, Maya-S, `--ctx 524288`, the 270,005-token
   prompt, temp 0, max_tokens 80): the answer must end at the marker - no `<|role_end|>` in the
   text, `finish_reason: stop`. Optionally note whether the engine log's `T` lines end with the
   single marker id (single-token case, expected) or with `<|`/`role`/`_end`/`|>` pieces
   (spelled-out case) - the fix covers both, this only records which the model wrote.
2. One short Ling server request (a 2K prompt through the API, not engine-direct): confirms the
   ordinary end-of-turn path through the server (engine-direct `--bench` never showed the marker
   because the chat path checks the stop before printing, `ling_main.cu:1957`).
3. Ling drafting on (MTP): one answer through the server with the drafter active - its accept
   path emits through the same `emit_token`; the server-side fix is drafter-agnostic.
4. Optionally: the rest of the serve suite as CI runs it (not plan-named, not run here).

## Open questions

1. Whether the 270K run wrote the marker as one token or spelled it - only the incident logs /
   the card re-run say; behaviourally moot now (both shapes end the answer with `stop`).
2. Should `<|endoftext|>`-class handling change for Ling at all? It already passes:
   `_special_ids("<|endoftext|>")` is in `stop_ids` today, and the engine's vocab scan treats it
   as a stop too - unchanged here.
3. A quoted `<|role_end|>` INSIDE Ling's reasoning (thinking on): the server's quote-skip at
   7213 exempts only non-EOS markers and Ling's marker is its EOS, so a quoted marker in the
   thinking ends the turn with the existing think-resume rules (7222-7228) - same as DeepSeek's
   EOS behaves. Card case with thinking on could confirm it is not a regression for Ling's
   `<think>` flow; not plan-named, left untested on purpose.
