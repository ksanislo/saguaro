# NemoChonk's chat template and the Tekken tokenizer

`chat_template.jinja` is the pack's own template (Mistral-style): the bos mark (`<s>`), `[SYSTEM_PROMPT]`
blocks, `[AVAILABLE_TOOLS]` with the tools' JSON and `[MODEL_SETTINGS]{"json_schema": ..., "reasoning_effort":
...}` before the first `[INST]` turn, the assistant's reasoning inside `[THINK] ... [/THINK]`, its tool calls
as `[TOOL_CALLS]name[ARGS]{json}` (several calls written whole, one after another), `[TOOL_RESULTS]` for tool
messages, and the EOS (`</s>`) after every assistant turn.  `serve/mistral5_encoding.py` renders it in Python;
`serve/test_mistral5_encoding.py` checks the port against this jinja case for case.

**Provenance (read this).**  This is the model's own template, not an authored stand-in: it is the
`chat_template.jinja` the NemoChonk server family has carried since v1.2.23 (commit 00d97d20a,
`tools/nemochonk/chat_template.jinja`, blob a28f9322efc2068139b8991bcb2a11739262261a, identical through
v1.2.29), wired there as the pack's official template.  It replaced the v15-spec pin this family was first
written against (PLAN-nc-chat-format: the pack's real template is Mistral-style - `[INST] / [THINK] /
[TOOL_CALLS] ... [ARGS]` - and the pin's detection would not fire on it).  The byte-identity against the
published GGUF's `tokenizer.chat_template` key is a follow-up to check against the pack (the pack at
/opt/llm is outside this worktree).  The fixture's tokenizer ids still stand as fixture ids: the release's
GGUF vocabulary replaces them (the server resolves the marks through the loaded tokenizer either way;
`[THINK]` / `[/THINK]` are single tokens 34 / 35 in the pack's own vocabulary).

A tokenizer folder for `saguaro-mistral5` takes this template:

    python tools/strata_tokenizer.py --gguf <first shard> --out <folder> --chat-template tools/mistral5/chat_template.jinja

The model's files are under Mistral 5's licence (the release's own; see ref/LICENSE-mistral5.md's analysis in
ref/PLAN-nemochonk.md section 2).  `tools/test_mistral5_tokenizer.py` checks the tokenizer path (the GGUF's
vocab and merges with the `tekken` pre-tokenizer, and `tekken.json`); `serve/test_mistral5_encoding.py` the
template and the answer parser.