# gl-tool-name-142 - a Glimmer tool call named `read.read`

## Step 1: where it comes from

The model writes it, not our code. The parser takes the name only from the call block's own
`name` attribute and never joins it with the message's recipient (`serve/glimmer_encoding.py`,
`AtemRewriter`, `invoke_attr`); the prompt template shows its examples as
`example_tool_name_1.example_function_name_1` in both the `to=` header and the invoke, and Meta's
examples are what the model copies (already recorded in `docs/research/GLIMMER-PARITY.md:66-70`).
Prompt rendering does not double a name: `_render_tool_defs` writes a namespace member once as
`ns.member`, `_render_atem` writes the call's name as given.

By reading and by tests, the pre-existing state (commit `01bd265cb7`, already in the base):

- tool without a namespace, `read.read` / `functions.read` for offered `read`: already fixed - the
  suffix after the last dot was used when it was itself an offered name.
- namespace + name, `home.light` for offered `home.light`: already correct (offered as written).
- doubled namespace, `home.home.light`, or a stray prefix `x.light` for offered `home.light`:
  **not fixed** - the suffix `light` is not an offered name, so it went through unchanged.
- two calls in one answer: each invoke is resolved separately, so the first call was fixed and the
  second was not; streaming in pieces is safe for this, since `invoke_attr` waits for the `>`
  closing the attribute before the name is read.
- ambiguity: a bare `read` beside `files.read` (or two namespaces with the same leaf) was resolved
  to the bare tool by the suffix rule - guessing between two tools.
- NemoChonk's parser (`serve/mistral5_encoding.py`, `Mistral5Rewriter`) shares only
  `OutputParser`; it took no tools at all, so a dotted name went through unchanged there too.

## Step 2: the fix

One rule in both parsers: a name that is not offered as written, and contains a dot, resolves to
the offered tool whose leaf (the part after the last dot) is that name's leaf - only when exactly
one offered tool has that leaf. A dotless name, an unknown leaf, or a leaf shared by two offered
tools (bare `read` beside `files.read`) goes through unchanged. Never guess between two tools.

- `serve/glimmer_encoding.py`: new `_resolve_name(name, offered)`; the `invoke_attr` branch calls it
  with the schema map's keys (namespace members are `ns.member`, as before). The corrected name is
  also the one used for the parameter-schema lookup.
- `serve/mistral5_encoding.py`: `Mistral5Rewriter(tools)` now keeps `_offered_names(tools)` (flat,
  wrapped and namespace shapes) and applies the same `_resolve_name` when the name is complete,
  at `[ARGS]`.
- `serve/frontend.py`: passes `tools` to `Mistral5Rewriter` (as it already did to `AtemRewriter`).

No switch, no output change for correctly written names. No GPU, HIP or CUDA code touched, so no
HIP/CUDA build is owed; the parsers are CPU-only Python.

## Step 3: tests

- `serve/test_glimmer_encoding.py` (`Parser`): `test_a_doubled_namespace_name` - offered
  `home.light`, bare `read`, two namespaces with a `light` leaf, and bare + namespaced `read`;
  doubled, stray-prefix, dotless, offered-as-written and unknown-leaf names; streamed at steps
  1/7/1000, one non-streamed feed (`stream_tools=False`), and every two-piece cut of a doubled
  namespaced name. `test_two_doubled_calls_in_one_answer` - two calls in one answer, both doubled.
  (These failed before the fix: 16 failures, all the namespaced-doubling and ambiguity cases.)
- `serve/test_mistral5_encoding.py` (`Parser`): `test_a_doubled_name` - doubled, stray-prefix,
  offered-as-written, unknown and dotless names streamed at steps 1/7/1000, two calls in one
  answer, one non-streamed feed, and the bare-beside-namespaced ambiguity case.

## Tests run (one at a time, CPU only)

- `python -m unittest serve.test_glimmer_encoding` - 38 tests, OK.
- `python -m unittest serve.test_mistral5_encoding` - 34 tests, OK.

No GPU tests are owed: no engine, kernel or device code changed; nothing was run on a card.

## Open questions

- None blocking. The leaf rule also resolves a stray prefix (`x.light` -> `home.light`) when the
  leaf is unique; if that is ever judged too generous, restricting resolution to names whose
  prefix is the offered tool's own namespace (or a repeat of it) would be a one-line change in
  both `_resolve_name` helpers, with the `x.light` / `other.read` test cases flipped.
