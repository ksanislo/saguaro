# REPORT-gl1-4-server-family.md — GL1.4: Muse Glimmer 1.5 30B's server family

Branch `saguaro/q1-gl1-4-server-family` on `rel-140b9` (`ba4dc3f9b`). Plan: PLAN-gl1-4-server-family.md
(row GL1.4 of ref/PLAN-glimmer.md §7, its §4 rows, §§3/5/6), ref/DECISIONS-ken-glimmer.md binding (Q13 (a):
xhigh default, agents may ask high, "thinking off" = low per llama.cpp #35191, answer_reserve 32K).
CPU only throughout: no GPU, no engine, no card, no `nvidia-smi`; the fake backend only. No engine code.

Commits, one per step (named paths, plain messages, no attribution lines):

| commit | step |
|---|---|
| `acf615864` | 1 — the pins: `tools/glimmer/chat_template.jinja` + `generation_config.json` + `README.md` |
| `253d4a5f1` | 2 — `serve/glimmer_encoding.py` |
| `8fb981217` | 3 — the wiring |
| `df0a1f84e` | 2/3 fixes the tests found |
| `ca6111df1` | 4 — the tests |
| (this one) | 5 — the report |

## What was built

**1. The pins (`tools/glimmer/`).** Meta's `chat_template.jinja` copied byte for byte from
meta-models/Muse-Glimmer-1.5-30B rev `4bc2b4050e6e` (Apache-2.0, the model's own file), sha256
`ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3` — the GGUF rev `916bf4e6737f` carries the
identical template (checked at pin time; the README says so). `generation_config.json` likewise: the sampling
(temperature 1.0, top_p 0.95, top_k 64) and the reasoning-effort map the port and the family read.

**2. `serve/glimmer_encoding.py`** — the ATEM format in one module, beside `serve/qwen4_encoding.py` /
`ds41_encoding.py` as the plan's §4 row says:

- `render(...)` — Meta's template in Python: turns `<|start|>role[ to=..]<|message|>..<|eom|>|<|eot|>`, the
  channels self / commentary / user / tool, namespaces and deferred tools (`defer_loading`, `tool_name_only`,
  `tool_search`), multi-message turns, media placeholders (`<|patch|>` / `<|video|>`), timestamps, response
  formats, the system prompt's "Reasoning effort" → "Reasoning strength" renames, and the template's own
  refusals as `GlimmerTemplateError` in the template's own words. The jinja's `is sameas` semantics
  (defer_loading false vs undefined) are reproduced. No BOS in the text: the jinja's `bos_token` is undefined in
  the server's Jinja environment and the engine adds the vocabulary's BOS (200000) itself.
- `AtemRewriter` — the streaming answer parser: `to=self` is the reasoning, `to=commentary` / `to=user` the
  answer's text, a tool recipient's `<atem:function_calls><atem:invoke name=..><atem:parameter ..>` block becomes
  GLM-form tool-call markup for OutputParser (string parameters stream as JSON-escaped pieces — DsmlRewriter's
  rule, #403 — others whole). Marks held while they may still be arriving, however the stream is cut.
- The family's numbers: the stops (EOS 200001, `<|eot|>` 200008 — `<|eom|>` 200007 ends a message inside a
  turn, never the turn), the generation_config's sampling, the efforts (low 8 / medium 32 / high 256 / xhigh
  512; default xhigh; "thinking off" = low, #35191; there is no "off"), `ANSWER_RESERVE = 32768` (Q13 — the
  engine's ModelSpec reads it; the server side needs nothing), `effort_for`, `force_prefill`, and
  `PRE_TOKENIZER = "inkling2"`.

**3. The wiring.**

- `serve/families/glimmer.py` — the family's piece beside the encoding module: `force_prefill` (a required
  call's opening: the message header to the tool, ending at `to=` with no name), `parser_kwargs`, `stops`,
  `sampling`, `effort_for`, `SPECIALS` (the GGUF's ids), `TEMPLATE` (the pin).
- `serve/frontend.py` — `ChatTemplate.glimmer` detected (`<atem:function_calls>` + `reasoning_effort_map` in
  the source); the render branch (Q13: nothing named sets nothing and the template's own xhigh default applies,
  "thinking off" is low, medium as given, max and unknown the default); `openai_to_messages` /
  `anthropic_to_messages` take `glimmer=` and keep a call's id and a tool message's name (the template names a
  result by them); `OutputParser(glimmer=)` reads the answer through `AtemRewriter`.
- `serve/server.py` — the stops on `stop_ids` (200001 / 200008; `<|eom|>` not among them), `prepare()`'s
  forced-call prefill in the template's own form, Glimmer's `thinking` always on (it always thinks — the parser
  is always in the reasoning state), the parsers built with `glimmer=`, and the four adapter call sites.
- `serve/families/__init__.py` — `chat_prompt` passes the flag. `tools/maya_quants.py` — `MODEL_DEFAULTS`'
  glimmer row (the generation_config's sampling, effort xhigh) and `family_of`'s branch (`saguaro-glimmer`,
  `maya-glimmer`, the installer's family).

**4. The tests** (`serve/test_glimmer_encoding.py`, `tools/test_glimmer_tokenizer.py`) — below.

## Decisions and readings (for the manager)

- **`families/glimmer.py` was read as `serve/families/glimmer.py`.** The plan's §4 row says "serve/ families +
  per-family encoding modules" as the how and names `families/glimmer.py` + `serve/glimmer_encoding.py` as the
  deliverables; a top-level `families/glimmer.py` descriptor would have to be registered in `families.ORDER`
  (breaking `tools/test_family_descriptors.py`) and would put Glimmer into setup before GL1's engine ships.
  The family's server-side piece sits beside the other families' in `serve/families/`, the format itself in
  `serve/glimmer_encoding.py` — the same split `qwen4` / `ds41` use.
- **llama.cpp's test-chat cases (PR #35191) are not in this tree.** The plan's first test says "equals Meta's
  jinja for llama.cpp's test-chat cases"; the parser and its cases live in the llama.cpp tree
  (`common/parsers/muse-glimmer.cpp`, not vendored here — `ref/` carries only the patch of its test-chat cases).
  The parity cases in `serve/test_glimmer_encoding.py` are this tree's own, over the same ground the plan names
  (tools, multi-message, deferred tools, every effort level, plus namespaces, media, timestamps, control
  sequences and the template's refusals). If the manager pulls #35191's cases, the four in
  `ref/llamacpp-pr35191-test-chat.patch` are parser test-chat cases (thinking disabled, tool_choice none) - they
  drop into the test module's `PARSER` table (the Parser suite), not the render-parity `PARITY` table: the
  template never sees `enable_thinking` or `tool_choice`, the frontend translates them before rendering.
- **The CUDA sm_75 build rule has no target here.** This job is Python only — zero C++ diff — so there is
  nothing for nvcc to compile; the rule is the C++ jobs' (p4 units, nc-n0). The HIP syntax check was run
  anyway: 91/91 clean for gfx1201.
- **Parser design points the tests pinned** (`df0a1f84e`): a required call's prefill is fed to the parser by
  the server before it generates (`pre_events`, server.py:7646) — the rewriter is not primed with it, and an
  unfinished header at the end stays in (header text is protocol, never the answer; prose with no `<` at all
  still goes out); the plain state resyncs at any turn mark, so a `<|eot|>` the model quotes in prose is not
  answer text; off-shape junk is consumed as it goes out (no doubled text at the next cut); a `</think>` and a
  reopening mark never leave one `feed()` together (OutputParser drops a `THINK_AGAIN` that arrives while it is
  not in its content state — the same quirk Inkling's rewriter has).
- **Degenerate shapes** (a model that writes a call block with no header at all, or a header it never
  completes, then stops): the block goes out as text / the fragment stays in, rather than being read as a call.
  llama.cpp's parser's behaviour on those is unverified here (its source is not in the tree) — a card-check-era
  comparison if the manager wants it.

## Tests run, with results (CPU only, one at a time)

The plan's four, in the two modules (the venv has no pytest; `python -m unittest`):

- `serve.test_glimmer_encoding` — **Ran 28, OK**: the pinned copy's sha256; detection (and the other
  templates'); the effort levels at the template (bare → xhigh 512, none/off → low 8, low 8, medium 32, high
  256, xhigh 512, max 512, auto 512); **the port against the jinja, case for case** (28 cases: tools,
  namespaces, deferred namespaces in both modes, deferred flat, tool round trips by id and by name, multi-turn,
  control sequences, every effort, response formats, timestamps, cutoffs, developer role, media, empty params —
  and the three refusals compared by message, the classes differing by design); the streaming parser however
  the stream is cut (steps 1/2/3/5/7/13/1000 **and every two-piece cut** of every case — reasoning+answer,
  reasoning+call, commentary+call+answer, two calls, escaped string values, integer values, completed headers,
  self-after-commentary, off-shape bodies, prose); a call cut off by max_tokens (OutputParser's own ending);
  reasoning never reaching the answer; the server's stops (200001 / 200008 in, `<|eom|>` out); thinking +
  answer; the efforts through the request path; the run config's default effort; a tool call; the required
  call's prefill named and any-tool, with the body read from the stream; the degenerate empty answer;
  `tool_choice: none` (the prompt tool-free); the multi-message turn; the tool round trip's ids and names
  (OpenAI and Anthropic); **the fake engine end to end through `/v1/chat/completions` with a tool call** and
  through `/v1/messages`; the family's numbers; `maya_quants`' defaults.
- `tools.test_glimmer_tokenizer` — **Ran 5, OK**: a synthetic `inkling2` GGUF (the ATEM marks as CONTROL
  tokens, a merge chain) through the whole path serve uses — `from_gguf`, `extract()`'s `tokenizer/` pack,
  `from_dir` — the pre-tokenizer name and pattern (`inkling2` ∈ O200K, MINIMAX_PATTERN, ignore_merges), the
  marks as single tokens with `parse_special` and as text without, whole-vocab hits and the BPE chain, a
  corpus round trip; **the 30K one-class runs (#27783)**: 30K letters, 30K digits, 30K CJK, 30K words and a
  100K run — each encodes and round-trips.

Regression checks on the shared files the wiring touched (not plan-named, run to catch collateral):
`serve.test_families` (1, OK), `serve.test_inkling2_frontend` (46, OK, 1 skipped — the upstream's
`checked_config_effort` pin), `serve.test_ik2_streaming` (3, OK), `tools.test_maya_quants` (26, OK),
`tools.test_maya_own_quants` (36, OK, 1 skipped), `tools.test_tokenizer_inkling` (4, OK).
`tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`: **91 of 91 clean**.

The scratch harnesses (`scratch/gl14_smoke2.py`, `scratch/gl14_parser_smoke.py`) are the parity/parser probes
developed against; the modules above are the committed form. Not committed: nothing under `scratch/`.

## What the card checks must prove later (the manager's)

1. **The real GGUF's tokenizer**: the 201,024-token vocabulary and the `inkling2` pre-tokenizer on the real
   file (rev `916bf4e6737f`) — the tests here use a synthetic small vocabulary (the pre-tokenizer and the BPE
   are the model file's; the size is not what #27783 turned on, but the real file is the real check). The
   engine (GL1.1) loads it through the same path; a long real prompt (30K+ tokens, one class included) through
   the engine's own tokenizer is owed there.
2. **The template's ids against the real vocabulary**: 200000/200001/200007/200008/200022/200023/200091/
   200092/201818 as the GGUF's specials, and the stops firing on a real generation (the model ending at
   `<|eot|>` / EOS, `<|eom|>` mid-turn not ending it).
3. **The efforts on the real model**: low/medium/high/xhigh at their token budgets (8/32/256/512), "thinking
   off" = low actually reducing the reasoning (#35191's behaviour, the PR is open upstream), and the
   answer_reserve 32K in the engine's ModelSpec (GL1.1's `describe()`).
4. **The parser against a real model's stream**: the ATEM blocks as the real model writes them (whitespace and
   newlines inside `<atem:parameter>` values, parallel calls across messages, `tool_search` for deferred
   tools), the forced-call prefill producing a well-formed block from the real model, and — if the manager
   pulls them — llama.cpp's #35191 test-chat cases against the port.
5. **The sampling**: temperature 1.0 / top_p 0.95 / top_k 64 on the card (the generation_config's), and the
   golden-logit / parity checks GL1.1 owes (this job built no engine code).

## Open questions

- The degenerate shapes above (headerless call blocks, never-completed headers) — this tree's reading;
  llama.cpp's parser is the authority if the manager wants it matched exactly.
- `maya_quants`' glimmer row assumes the engine binary names (`saguaro-glimmer` / `maya-glimmer`) GL1.1's
  setup will write; if the engine job names it differently, the row's `family_of` branch follows.