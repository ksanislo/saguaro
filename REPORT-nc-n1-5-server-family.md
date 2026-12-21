# REPORT-nc-n1-5-server-family.md — NemoChonk N1.5: the server family

Branch `saguaro/q1-nc-n1-5-server-family` on `saguaro/q1-int-nc0` (`c6823bbd2`). Plan: PLAN-nc-n1-5-server-family.md
(row N1.5 of ref/PLAN-nemochonk.md), the Glimmer server family gl1-4 as the shape (`serve/families/glimmer.py`
read on `saguaro/q1-gl1-4-server-family`; same registry, no second pattern). CPU only throughout: no GPU, no
engine, no card, no `nvidia-smi`; the fake backend only. No engine code (N1.1's).

Commits, one per step (named paths, plain messages, no attribution lines):

| commit | step |
|---|---|
| `12d4c9c7c` | 1 — the pin: `tools/mistral5/chat_template.jinja` + `README.md` |
| `d7e4e5f26` | 2 — the Tekken tokenizer: `tools/strata_tokenizer.py` + `tools/test_mistral5_tokenizer.py` |
| `0f22fda0d` | 3 — `serve/mistral5_encoding.py` |
| `1c457155b` | 4 — the wiring (`serve/families/mistral5.py`, frontend, server, families registry, maya_quants) |
| `5a40b0c21` | 5 — the tests (`serve/test_mistral5_encoding.py`) |
| (this one) | 6 — the report |

## What was built

**1. The pin (`tools/mistral5/`).** Mistral's v15 chat template at `tools/mistral5/chat_template.jinja`, sha256
`8a731f597bcac465af105334c782462e495ebeaf44a270ceb01aef87c31a2ab7`. **Authored to the published spec, not
copied from the release**: the model's own files are not in this worktree (the manager's rule — stay inside it),
and the README says so in as many words; the port is re-checked against the real jinja when setup (N1.7)
downloads the release. What the pin carries: the `[SYSTEM_PROMPT]` header (the first system/developer message,
`[AVAILABLE_TOOLS]` with each tool's JSON line and the calling instructions — `[TOOL_CALLS]name[ARGS]{json}`,
one line per call — and `Reasoning effort: low / high / max`, the template's own map
`{'low': 1024, 'high': 8192, 'max': 32768}` refusing anything else in its own words), the
`<|system|>` / `<|user|>` / `<|assistant|>` / `<|tool|>` turns, the assistant's reasoning inside
`<|think|> ... <|/think|>`, its tool calls as `[TOOL_CALLS]` lines (arguments a mapping; the jinja's own refusal
for a JSON-string arguments and for a nameless tool result), the `<|image|>` / `<|video|>` placeholders N1.6's
vision path swaps, `"<|"` broken in caller text and in the tools' and calls' JSON, the `<|assistant|>`
generation prompt, and no BOS in the text (the engine adds the vocabulary's).

**2. The Tekken tokenizer (`tools/strata_tokenizer.py`, `tools/test_mistral5_tokenizer.py`).** The model's
262K-vocabulary byte-level BPE, tiktoken-style, in the shared module beside the other families' pres:

- `TEKKEN_PATTERN` — the GPT-4 family's tiktoken-style Split: contraction, word with an optional non-letter
  lead and combining marks, digit runs of at most three, punctuation runs, newlines, whitespace. `tekken` is
  known to the pre list; merges by rank, no `ignore_merges`, no normalizer. The pattern is the fixture's
  transcription until the release's `tokenizer.json` arrives — and a `tekken.json` that names its own Split is
  read as written, tiktoken-style (`Tokenizer(pattern=)` override; `Tokenizer.from_tekken()` reads the model
  folder's file: `tokens` / `merges` / `token_type` / `special_ids` as the published vocab header carries them;
  a file without tables is refused).
- The fixture (`tools/test_mistral5_tokenizer.py`): a small vocabulary written from the vocab header's shape —
  the 256-byte alphabet, the merge chain, and the v15 marks as CONTROL tokens (`<|system|>` … `<|video|>`,
  `[TOOL_CALLS]` / `[ARGS]`) at ids 265–276 — through both sources the server uses: `from_tekken` and
  `from_gguf` (`tokenizer.ggml.pre = "tekken"`), plus `extract()`'s `tokenizer/` pack and `from_dir`.

**3. `serve/mistral5_encoding.py`** — the v15 format in one module, beside `serve/glimmer_encoding.py` as the
plan's shape says:

- `render(...)` — the template in Python, **at parity with the pinned jinja case for case** (the test module
  proves it, 19 cases): the header above, the turns, the think block, the effort line, tool calls as
  `[TOOL_CALLS]name[ARGS]{json}` lines, the tool message's name looked up by `tool_call_id` when it has none,
  `"<|"` broken everywhere (caller text, tools' JSON, calls' JSON), the media placeholders, and the template's
  own refusals as `Mistral5TemplateError` in the template's own words. Effort handling: nothing named sets
  nothing and the template's own default (high) applies; "thinking off" is low; `medium` and `xhigh` come from
  the server's map as `high` / `max` under the client's name; anything else the template refuses.
- `Mistral5Rewriter` — the streaming answer parser: `<|think|> ... <|/think|>` is the reasoning (the parser
  starts in it — the model always thinks), a `[TOOL_CALLS]` line closes it and opens a call that becomes
  GLM-form markup for OutputParser, and the arguments' JSON object is read character by character **with its
  string state tracked, so a `[TOOL_CALLS]` or `[ARGS]` inside one of its strings is the argument's text and
  never a mark — Basalt #3201's bug**. String values stream piece by piece and others whole, several calls are
  several lines with the break between them structure, marks are held while they may still be arriving (the
  tests cut every case at every single byte), off-shape call text goes out as the answer's as it is consumed
  (the announced call closed with what streamed — a call cut off by max_tokens ends the way OutputParser ends
  it), and a `</think>` and a reopening mark never leave one `feed()` together (OutputParser's drop, Glimmer's
  `_safe` rule).
- The family's numbers: `STOP_TOKENS` (the EOS), `SAMPLING` (the model card's temperature 1.0 / top_p 1.0 /
  min_p 0.005), `EFFORT` (low 1024 / high 8192 / max 32768; default high; "thinking off" = low — there is no
  "off", the model always thinks a little), `ANSWER_RESERVE = 32768`, `force_prefill`, `effort_for`,
  `PRE_TOKENIZER = "tekken"`.

**4. The wiring.**

- `serve/families/mistral5.py` — the family's piece beside the encoding module, as gl1-4 did: `force_prefill`
  (a required call's opening — `[TOOL_CALLS]name[ARGS]`, or the marker alone when no name is chosen),
  `parser_kwargs`, `stops` (the EOS), `sampling`, `effort_for`, `SPECIALS` (the fixture's ids 265–276; the
  release's GGUF replaces them — the server resolves the marks through the loaded tokenizer either way, so
  nothing here is load-bearing until the real vocabulary lands), `TEMPLATE` (the pin), `FAMILY` / `NAME`.
- `serve/frontend.py` — `ChatTemplate.mistral5` detected (`[TOOL_CALLS]` + `reasoning_effort_map` in the
  source); the render branch (the effort table above); `openai_to_messages` / `anthropic_to_messages` take
  `mistral5=` and keep a call's id and a tool message's name (the template names a result by them);
  `OutputParser(mistral5=)` reads the answer through `Mistral5Rewriter` (its `schemas` empty — the rewriter's
  JSON values need none).
- `serve/server.py` — the stops on `stop_ids`, `prepare()`'s forced-call prefill in the template's own form,
  NemoChonk's `thinking` always on (it always thinks — thinking off is effort low), the parsers built with
  `mistral5=`, and the four adapter call sites.
- `serve/families/__init__.py` — `chat_prompt` passes the flag. `tools/maya_quants.py` — `MODEL_DEFAULTS`'
  mistral5 row (the model card's sampling, effort high) and `family_of`'s branch (`saguaro-mistral5`,
  `maya-mistral5`, the installer's family).

**5. The tests** (`serve/test_mistral5_encoding.py`, `tools/test_mistral5_tokenizer.py`) — below.

## Decisions and readings (for the manager)

- **The model's own files are not in this worktree**, so the pin is authored to the published spec
  (ref/PLAN-nemochonk.md's N1.5 row, the model card, the decisions file) and `tools/mistral5/README.md` says
  so. The port is re-checked against the real jinja, and the ids below against the real GGUF, when setup
  (N1.7) downloads the release; both are in the card-check list.
- **The fixture's ids (265–276) are the fixture's.** The published vocab header says 262K tokens with the
  marks after the byte alphabet; the exact ids are the release's to confirm. Nothing in the server is keyed to
  them (marks resolve through the loaded tokenizer), so a wrong guess here is a test-fixture correction, not a
  code change.
- **`TEKKEN_PATTERN` is the GPT-4 family's Split** — the published description of Tekken — transcribed into
  the fixture until the release's `tokenizer.json` arrives; a `tekken.json` naming its own Split is read as
  written. If the release's Split differs, the fixture's pattern changes and the round trips re-prove it.
- **The Basalt #3201 rule is the rewriter's core.** Basalt's parser read `[TOOL_CALLS]` / `[ARGS]` wherever it
  found them, including inside JSON string values, so a model writing `{"q": "[ARGS]"}` had its arguments
  torn apart. Here the arguments object is scanned with its string state tracked (quote parity, backslash
  escapes): inside a string, marks are text; outside, they are structure. Nested objects and arrays are read
  with `json.JSONDecoder.raw_decode` whole (their content never reaches the mark scanner), so markers at any
  nesting are argument text. The tests cut every case at every single byte to prove it.
- **Text with no marks before any `<|think|>` lands in reasoning** — the parser starts in the reasoning state,
  because the model always thinks (the plan's reading: "thinking off" is effort low, there is no off). A model
  that answers directly with no think block would have its answer read as reasoning; the real model's
  behaviour on that is a card check, and the fix if it misbehaves is one state in the rewriter.
- **`maya_quants`' family names assume the engine binary** (`saguaro-mistral5` / `maya-mistral5`); N1.1's
  engine does not exist yet in this tree. If the engine job names it differently, the row's `family_of`
  branch follows.

## Tests run, with results (CPU only, one at a time)

The plan's two, in the two modules (the venv has no pytest; `python -m unittest`):

- `serve.test_mistral5_encoding` — **Ran 27, OK**: the pin's sha256; detection (`[TOOL_CALLS]` +
  `reasoning_effort_map` in the source; the GLM, Inkling, Qwen4 and gl1-4 templates detected as themselves);
  the effort table through the server's map (None → high, low, medium → high, high, xhigh → max, max, off →
  low); **the port against the jinja itself, case for case** (19 cases: the turns, the think block, the effort
  line, a tool round by id and by name, escaped control chars, media placeholders, control-sequence refusal —
  and the three refusals by message, verbatim); the streaming parser over an 11-case table (plain answer,
  think then answer, one call, two calls, a call cut off mid-arguments, JSON values of every shape, markers
  inside strings at every nesting, a required call's prefill, empty arguments) **fed whole and at every
  single-byte cut**; reasoning never reaching the answer; the server's stops; thinking + answer in order; the
  efforts through `prepare()` (the line in the prompt, the budget in `max_new_tokens`, off = low); the default
  effort; a tool call end to end; a marker in a string streamed through; the required call's prefill named /
  any-tool / nothing-written; `tool_choice: none` (the prompt tool-free); the OpenAI and Anthropic round
  trips; **the fake engine end to end through `/v1/chat/completions` with a tool call**; the family's numbers
  and `maya_quants`' row.
- `tools.test_mistral5_tokenizer` — **Ran 9, OK**: the fixture written from the vocab header's shape through
  both sources (`from_tekken` — the file's own Split read as written, a file without tables refused — and
  `from_gguf`, `tokenizer.ggml.pre = "tekken"`), `extract()`'s `tokenizer/` pack and `from_dir`, the v15
  marks as CONTROL tokens (single tokens with `parse_special`, text without), the call line's round trip, the
  corpus round trips, and the 30K one-class runs (#27783).

Regression checks on the shared files the wiring and the tokenizer touched (not plan-named, run to catch
collateral): `tools.test_glimmer_tokenizer` (5, OK), `tools.test_tokenizer_glm` (11, OK),
`tools.test_tokenizer_inkling` (4, OK), `tools.test_tokenizer_qwen4` (9, OK), `serve.test_families` (1, OK),
`serve.test_ik2_streaming` (3, OK), `serve.test_inkling2_frontend` (46, OK, 1 skipped — the upstream's
`checked_config_effort` pin), `tools.test_maya_quants` (26, OK), `tools.test_maya_own_quants` (36, OK, 1
skipped).

HIP syntax check, run as the rule says (this job is Python only — zero C++ diff — so there is nothing new for
the compiler; the check is the tree's): `python3 tools/hip_syntax_check.py --rocm
/data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`:
**src/ 101 of 101, engines/qfn 82 of 82 — clean for gfx1201**.

Not committed: nothing (the working tree is clean; the scratch probes used during development left nothing
behind).

## What the card checks must prove later (the manager's)

1. **The real template**: the release's `chat_template.jinja` (setup, N1.7) against the port — replace the
   pin, re-run `serve.test_mistral5_encoding`'s PARITY suite; any drift is the pin's to fix, the port's to
   follow.
2. **The real tokenizer**: the release's `tekken.json` / GGUF (262K vocabulary) — the fixture's Split, merges
   and ids (265–276) against the real file; a long real prompt through the engine's own tokenizer is owed
   there (N1.1 loads it through the same path).
3. **The efforts on the real model**: low / high / max at their budgets (1024 / 8192 / 32768), "thinking off"
   = low actually reducing the reasoning, and the answer_reserve 32K in the engine's ModelSpec (N1.1's).
4. **The parser against a real model's stream**: the `[TOOL_CALLS]` lines as the real model writes them,
   markers inside JSON strings (Basalt #3201's shape) from a real generation, the forced-call prefill
   producing a well-formed line, and the degenerate shapes (a think block never closed, a call the model never
   completes) — the rewriter's readings above are this tree's.
5. **The sampling**: temperature 1.0 / top_p 1.0 / min_p 0.005 on the card (the model card's), and the
   golden-logit / parity checks N1.1 owes (this job built no engine code).

## Open questions

- The pin, the Split and the ids are spec-authored until the release lands (above) — N1.7's downloads turn
  them from authored to verified; the test modules are written so the swap is a file replacement and a re-run.
- `maya_quants`' mistral5 row assumes the engine binary names (`saguaro-mistral5` / `maya-mistral5`) N1.1's
  setup will write; if the engine job names it differently, the row's `family_of` branch follows.
- The engine's `ModelSpec` reading of `ANSWER_RESERVE` (32768) and the effort budgets is N1.1's side; the
  server hands them over (`effort_kwargs`, `prepare()`), nothing here enforces them.