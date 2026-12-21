# NemoChonk's v15 chat template and the Tekken tokenizer

`chat_template.jinja` is the v15 template: the header block (`[SYSTEM_PROMPT]`, the tools and their calling
instructions, `Reasoning effort: low | high | max`), the turns (`<|system|>` / `<|user|>` / `<|assistant|>` /
`<|tool|>`), the assistant's reasoning inside `<|think|> ... <|/think|>`, and its tool calls as
`[TOOL_CALLS]name[ARGS]{json}` lines - one line per call.  `serve/mistral5_encoding.py` renders it in Python;
`serve/test_mistral5_encoding.py` checks the port against this jinja case for case.

**Provenance (read this).** The model's own files were not in this worktree when this family was written
(N1.5 runs beside N0, and the release's repo is not vendored here): this template is authored to the published
spec - PLAN-nemochonk.md's N1.5 row (the Tekken tokenizer, Mistral's v15 template, reasoning effort
low/high/max, the [TOOL_CALLS]/[ARGS] tool calls, the sampling defaults) and the model card's format as the
plan describes it - and it is pinned here as the port's reference.  When setup (N1.7) downloads the release,
the model's own `chat_template.jinja` and `tekken.json` replace these: the loader reads whatever the model
folder carries (`Tokenizer.from_tekken`, `--chat-template` below), and the port is re-checked against the real
jinja (the parity test takes the pin's path as its argument).  The Tekken vocabulary's real ids replace the
fixture's (serve/families/mistral5.py's SPECIALS names the fixture's; the server resolves the marks through
the loaded tokenizer either way).

A tokenizer folder for `saguaro-mistral5` takes this template:

    python tools/strata_tokenizer.py --gguf <first shard> --out <folder> --chat-template tools/mistral5/chat_template.jinja

The model's files are under Mistral 5's licence (the release's own; see ref/LICENSE-mistral5.md's analysis in
ref/PLAN-nemochonk.md section 2).  `tools/test_mistral5_tokenizer.py` checks the tokenizer path (the GGUF's
vocab and merges with the `tekken` pre-tokenizer, and `tekken.json`); `serve/test_mistral5_encoding.py` the
template and the answer parser.