# FIX-REPORT.md - the review's findings, fixed (branch saguaro/q1-nc-chat-format)

The review (REVIEW-RESULT.md) was FIX-FIRST on one ground (F1, the deferred template source) plus two nits
(N1, N2).  Between the review and this run the manager lifted the block himself: PLAN.md's MANAGER note records
that he read the published pack's GGUF - its `tokenizer.chat_template` key is 4959 bytes, sha256
4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986, and is NOT the 17947-byte blob (2ad40121...)
this branch had pinned from the repo's history - and left the key's byte copy in the worktree at
ref/gguf-chat-template.jinja, with the instruction: pin THAT, rework the family against it, say what the old
blob was, keep the tests on the real one.  That instruction subsumes F1's unblock and is what this run did.

Commits, in order (each one numbered step of the plan above):

| commit | what |
|--------|------|
| 52cf7b309 | the pin: tools/mistral5/chat_template.jinja is a byte copy of the GGUF's key (sha 4cd6d842... verified), and the README's provenance section says what the 17947-byte blob was |
| 2fce37a31 | serve/mistral5_encoding.py's render() reworked to the real template, branch for branch |
| 1f7fe938a | serve/frontend.py: the mistral5 branch converts a client's response_format into the template's json_schema; the detection / keeps_thinking comments follow the real template |
| 091f82f1f | serve/families/mistral5.py: its paper follows the real pin, and nit N1 (the trailing newline) |
| da09a0e28 | serve/test_mistral5_encoding.py on the real template (new sha, new parity ground, the N2 case) |
| c4ecaa421 | BLOCKED.md removed - the block is lifted, the step it named is done |

## F1 (FIX-FIRST) - the plan's template-source step, deferred - FIXED

What was blocked: PLAN-nc-chat-format.md:4-6 says to read the template from the pack's GGUF; the pack sits
under /opt/llm, outside the worktree, and the run rules refuse that read.  The coder had substituted the
repo-history blob (00d97d20a's tools/nemochonk/chat_template.jinja) and deferred the byte-identity check.

What happened: the manager read the pack himself and found the substitution WRONG - the published GGUF's
template is not the repo-history blob - and left the real template in the worktree (ref/gguf-chat-template.jinja)
with the rework instruction.  Done here:

- **Pin** (52cf7b309): tools/mistral5/chat_template.jinja is now a byte copy of the GGUF's
  `tokenizer.chat_template` key - 4959 bytes, sha256 4cd6d842...368986, matching the manager's figure and the
  ref/ copy byte for byte.  test_public_copy and test_the_pins check the pin against that sha.
- **Rework** (2fce37a31): render() is a faithful port of the real template - no aggregation pass, no role-order
  validation, no response_format reading (the real template has none of those).  It walks the raw messages with
  the template's own first/last flags: one [INST]...[/INST] pair over consecutive user messages with the
  content macro's blank-line state joining their texts; [SYSTEM_PROMPT] per system message; the assistant's
  reasoning_content as [THINK]...[/THINK] ahead of its content; a run's tool_calls accumulated from its first
  message and written whole at its last ([TOOL_CALLS]name[ARGS], a string's arguments verbatim, an empty one as
  {} via the template's `or {}`); the EOS after the turn unless it carries `prefix` (the server's prefill
  continuation - the real template's own field, now honoured); a tool run's results matched to the run's call
  ids and written in call order with the unmatched and the idless after (the template refuses nothing here);
  [AVAILABLE_TOOLS] with the type the template writes itself and each entry tojson'd; [MODEL_SETTINGS] as the
  template's dict through tojson (json_schema ahead of the effort when set); the effort's falsey default and
  its "reasoning_effort must be low, high or max" refusal in the template's own words; "Unsupported content for
  <role>" and "Unsupported role: <role>" as its refusals.  The empty-conversation / single-message /
  assistant-content refusals are gone - the real template has none, and an empty conversation now renders as
  the bos alone, as the jinja does.  The old blob's machinery (the aggregation pass, allowed_next, the
  render_content macro port, _json_schema_of's template role) is deleted; json_schema_of stays as the
  server-side conversion (1f7fe938a) because the real template takes the schema itself.
- **Detection / family numbers**: unchanged and still correct - the real template holds "MODEL_SETTINGS" and
  "[INST]" (frontend.py:92's pair fires on it; grep: no other template in the tree holds either, the ref/ and
  scratch/ copies of the same file aside), the marks are the same strings in both templates, so
  Mistral5Rewriter, the parser, the stops (</s>), think_end_id and the loop guard's boundary needed no change,
  and the fixture's SPECIALS ids stand (the marks' order in the fixture vocabulary is untouched).
- **Tests on the real one** (da09a0e28): the parity ground follows the published template's own behaviour -
  the response_format cases become its json_schema (the client's response_format reaches it through the
  server's conversion, covered end to end by Serving.test_response_format, which passes unchanged), plus cases
  over the ground the old blob never had: consecutive user messages, a falsey effort, an empty tools list,
  prefix, a tool result's image part, two tool runs back to back, duplicate / unknown / idless results (now
  rendered, not refused), and the template's own refusals (an image part on the assistant, a thinking part on
  the user and on the tool).  serve.test_mistral5_encoding 31/31 OK, tools.test_mistral5_tokenizer 9/9 OK.

**What the 17947-byte blob was** (the manager's question): NOT the published pack's template.  It carries the
same marks but a different body - it reads `response_format` (the published template takes `json_schema`
directly), and it adds a default system message, the `developer` role, role-order validation, a same-role
aggregation pass, a trailing-image reorder and empty-conversation refusals the published template does not
have, and it refuses an unknown effort in different words.  Whether it came from an older pack revision, the
other NemoChonk geometry, or was authored as a superset cannot be told from this worktree - no commit or doc
in the tree records its source (00d97d20a only calls it "official") - and the published GGUF is the authority.
It is now replaced by the pin; tools/mistral5/README.md records all of this.

BLOCKED.md is removed (c4ecaa421): the step it named is done, not deferred.

## N1 (nit) - serve/families/mistral5.py lost its trailing newline - FIXED

Fixed in 091f82f1f (the one character restored; the same commit updates the file's paper to the real pin).

## N2 (nit) - a tool without `function`: the port's clear error vs the jinja's UndefinedError - FIXED (case added)

The review offered "either align the message or add a parity case; the port's clear error is defensible as
is".  Taken: da09a0e28 adds test_tool_without_function - the jinja fails through its own UndefinedError (the
undefined name reaching tojson), the port through its clear Mistral5TemplateError naming what is missing, and
the test records the two as diverging on purpose (the template's own raise_exception refusals still match word
for word in test_port_parity).  The port's message is unchanged - aligning it to an UndefinedError would make
the server's error worse, and the divergence is now pinned rather than uncovered.

## Verification (CPU only - no GPU, no engine, no card touched)

- `serve.test_mistral5_encoding` 31/31 OK (scratch/venv, which carries jinja2 + regex): port-vs-jinja parity
  over the PARITY cases on the real template incl. every refusal, the parser on every cut and every two-piece
  split, serving end to end on the scripted engine.
- `tools.test_mistral5_tokenizer` 9/9 OK (scratch/venv; TMPDIR under scratch/).
- HIP syntax check, re-run as the rules require: `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
  -> "src/ 103 of 103, engines/qfn 82 of 82 HIP compiles clean for gfx1201" (compile-only; no card used).
- The pin's byte-identity: sha256 of tools/mistral5/chat_template.jinja = 4cd6d842...368986 = the manager's
  figure for the GGUF's key and the ref/ copy's hash.
- 30-case port-vs-jinja smoke over the new ground before the render commit (scratch/smoke-render.py):
  byte-identical on every case, refusals' messages identical.
- serve/qfn_engine.py not touched (not in the diff); no locks, threads or logging code touched.

## GPU tests left to the manager

- The plan names no GPU test (a CPU-only chat-format task); none was run here and none is expected of the merge.
- Carried over from the review, unchanged: the NemoChonk family's engine-side card tests (tools/nemochonk/
  nc_cards.py and friends) belong to the fork lineage's engine work; whoever first runs the family on a card
  should run those, plus a card-side check of the stop/EOS and think_end plumbing this branch's lineage sets
  (serve/server.py:4713, :7128), and - new with this rework - a card-side check that the model's real output
  obeys the real template's marks (the parser side is covered on the scripted engine only).

## One note for the merge

This FIX-REPORT.md is committed per the run's instruction (git add -f; it is on the task-paper exclude).
The repo's own task-paper rule (tools/test_repo_tidy.py's test_no_task_files_tracked: FIX-REPORT among the
task patterns) wants task papers dropped at the merge - git rm --cached them in the merge commit, as 15a9a3cea
did for REPORT-int-nc0.md - otherwise that check goes red on the merged tree.