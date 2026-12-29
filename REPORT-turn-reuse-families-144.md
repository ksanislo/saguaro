# REPORT-turn-reuse-families-144

PLAN-turn-reuse-families-144: the next turn does not read the last answer again, for every family.  Base
saguaro/q1-int-144.  CPU only - no card run, no engine start, no nvidia-smi/rocm-smi load.  Commits:
76050c08d3 (the guard), b50fce621a (the host's families + the tests), this report (committed with -f per the
branch's precedent: ref/RULES.md 12-28's exclude, the plan names the report a deliverable).

## What changed

- **serve/model_host.py** - `TURN_REUSE_FAMILIES` (new, with the per-family citation) and the load's gate:
  `self.family == "qfn"` -> `self.family in TURN_REUSE_FAMILIES`.  The driver then remembers a finished answer's
  tokens (its `_remember_turn`, in use since c648f3bfb1) and `Service.prepare` splices (serve/server.py:7073),
  exactly as for qfn.  **On: qfn, glm, ling, mm3, ik2, nemochonk, glimmer.  Off: ds4, hy4** (the table below).
- **serve/qfn_engine.py** - the reply guard (`reply_carried` and its helpers) now reads the other families'
  spellings; additive, Qwen's spellings match as before (the qfn suites pass unchanged).  Without this the splice
  never fired for the four whose notation is not Qwen's - NemoChonk, Inkling 2, MiniMax-M3.1, Muse Glimmer: the
  guard compared the client's reply against the engine's raw notation and refused it as "the reply was edited"
  (measured, below; GLM and Ling write Qwen's own notation, so the base guard already read them).
- **serve/test_host_turn_reuse.py** (new) - the per-family tests, like serve/test_qfn_turn_reuse.py's.
- **serve/test_model_host.py** - the gate at the host's load: the reuse families remember, ds4/hy4/toy do not.
- Plan steps 1-2 changed no tree file (the analysis is this report; the measurement script is scratch/
  `turn_reuse_measure.py`, scratch/ being gitignored), so the commits are the two step-3 pieces and this report.

## Step 1 - what each template does with an earlier answer's thinking

| family | template (the pinned copy) | an earlier answer's thinking | the next prompt |
|---|---|---|---|
| glm | serve/glm5_chat_template.jinja:143-153 | KEEPS: `clear_thinking` defaults false and the server never sets it - a past turn's `reasoning_content` renders `<think>..</think>` | reply w/o thinking: the turn renders without the think block (the client's spelling); with thinking: as the engine wrote it; tool call: `<tool_call>NAME<arg_key>..` |
| ling | tools/ling/chat_template.jinja:118-135 | KEEPS by default (`preserve_thinking` true); false: only the turns after the last user query | as glm's; a preserve_thinking=false request renders the history shorter, so the record's history check refuses it - the turn re-reads, safely |
| nemochonk | tools/mistral5/chat_template.jinja:68-72 | KEEPS: `[THINK]..[/THINK]` ahead of the turn (frontend.py:165's keeps_thinking) | same shape; calls as `[TOOL_CALLS]name[ARGS]{json}` |
| ik2 | tools/ik2/chat_template.jinja:70-72 | KEEPS: the `<\|content_thinking\|>` segment; a call's arguments are canonicalised (dictsort), so a client's re-ordering renders the same | same shape; calls as `<\|message_model\|>NAME<\|content_invoke_tool_json\|>{"name":..,"args":..}` |
| mm3 | tools/mm3/chat_template.jinja:177-182 | KEEPS: "Render thinking for every assistant turn (all-turn visible)" | same shape; calls `]<]minimax[>[<tool_call>]..<invoke name=..><key>..` |
| glimmer | tools/glimmer/chat_template.jinja:256-258 | KEEPS: `reasoning_content` renders `<\|start\|>assistant to=self<\|message\|>..<\|eom\|>` | same shape; calls in `<atem:function_calls>`/`<atem:invoke>` |
| ds4 | serve/ds41_encoding.py:697,790-795 | DROPS at the next user turn in a tool-less chat (DeepSeek's own serving does; SAGUARO_DS4_KEEP_THINKING=1 keeps); KEEPS when tools are defined / inside a tool loop | the tool-less chat's next prompt expects the thinking GONE - the splice would put it back |
| hy4 | serve/fixtures/hy4_flash/chat_template.jinja:30-35,286-289 | MIXED: `preserved_thinking` defaults false WITHOUT tools (history renders empty think tags), true WITH tools; no_think always empty | the tool-less chat's next prompt expects the thinking GONE |

## Step 2 - what the next turn reads again today, and whether the splice is right

Measured with scratch/turn_reuse_measure.py: the real ChatTemplate over each family's pinned template, the test
tokenizer (serve/server.py's ByteTokenizer - the run's rules keep me inside the worktree, and the real tokenizers
live under /opt/llm/models, outside it), a stub engine: turn 1 answered (the engine's gen in the family's own
notation, thinking included), the client sends the reply back without the thinking (and, the tools variant, a tool
call), turn 2 prepared with and without the turn log.  `reread` = tokens the next turn reads again (the prompt
minus what its prefix with the engine's own tokens holds):

| family | variant | prompt | reread today | reread after | hits |
|---|---|---|---|---|---|
| glimmer | no-tools / tools | 922 / 3185 | 118 / 217 | 55 / 55 | 1 / 1 |
| nemochonk | no-tools / tools | 252 / 480 | 60 / 60 | 19 / 19 | 1 / 1 |
| ling | no-tools / tools | 319 / 1135 | 122 / 166 | 66 / 66 | 1 / 1 |
| ik2 | no-tools / tools | 423 / 664 | 166 / 184 | 53 / 53 | 1 / 1 |
| glm | no-tools / tools | 244 / 890 | 78 / 119 | 34 / 34 | 1 / 1 |
| mm3 | no-tools / tools | 1034 / 2129 | 79 / 195 | 27 / 27 | 1 / 1 |
| ds4 | no-tools | 361 | 113 | 113 | 0 - "the history moved" (safe: ds4 has no _gen_tail, so the generation opening never reproduces) |
| ds4 | tools | 1641 | 246 | 42 | 1 - the encoder KEEPS thinking when tools are defined, so the splice is right there |
| hy4 | no-tools | 643 | 252 | 172 | 1 - the guard passes, but the template DROPS the thinking: the splice would put it back |
| hy4 | tools | 1615 | 406 | 172 | 1 - the template keeps it with tools |

Verdicts: the six families whose template keeps the thinking splice (the plan's rule: "where the template KEEPS
thinking and only the client's spelling differs, the splice is always right").  ds4 and hy4 are the table below.
The guard gap was real, for four of the six: before serve/qfn_engine.py's extension the base guard missed
NemoChonk, Inkling 2, MiniMax-M3.1 and Glimmer with "the reply was edited" (measured against the base,
scratch/failbefore_check.py: base=False, new=True for all four - their notations are not Qwen's `<think>` +
`<tool_call>`); GLM and Ling write Qwen's own notation, so the base guard already read them (base=True for both,
new=True unchanged - the extension is additive for them too).

## Step 3 - what is on, and the table for the manager

On (serve/model_host.py's TURN_REUSE_FAMILIES): **qfn, glm, ling, mm3, ik2, nemochonk, glimmer**.  Pictures:
serve/test_host_turn_reuse.py's PicturesKeepTheirPlace runs a picture chat through the real prepare branch
(NemoChonk's, the marker's span and the IMG1 blob): the splice still hits, the picture's span stays where the
tower reads it, the engine's tokens are the reply's - the picture path is unchanged by the feature (the splice
replaces the reply's tokens only; the media step re-expands the record's markers against the request's pictures,
as it does for qfn today).

| family | the question for the manager |
|---|---|
| ds4 | Its encoder keeps thinking when tools are defined (measured: the splice hits and the re-read drops 246 -> 42, correct) and drops it at the next user turn without them (measured: falls back safely today - ds4 has no _gen_tail).  The gate is per family, not per request: **enable ds4 for tool conversations only, or leave it off?**  (SAGUARO_DS4_KEEP_THINKING=1 keeps thinking in both - with it, the splice is right for both; that is the switch's decision, not this job's.) |
| hy4 | Its template keeps thinking WITH tools (measured: the guard passes, the splice would be right) and drops it WITHOUT (measured: the splice would put it back where the template expects it gone - a behaviour change).  **Enable Hy4 for tool conversations only (a per-request condition), or leave it off?** |

## Tests run (CPU only, one at a time, venv python)

| module | result |
|---|---|
| serve.test_host_turn_reuse (new) | 7 OK - the guard's reading of each family's notation; the prepare-level splice per family (reply without thinking, tool call with reordered arguments, edited reply refused, history moved falls back); the picture chat |
| serve.test_qfn_turn_reuse | 34 OK - qfn unchanged by the guard extension |
| serve.test_qfn_turn_reuse_stop | 12 OK |
| serve.test_model_host | 70 OK, 59 skipped (the card toy) - incl. the new gate test |
| serve.test_turn3_reasoning_prefix | OK - uses TurnReuse |
| serve.test_vision_elastic | 34 OK - uses TurnReuse |

Fail-before, shown during development: the glimmer edited-call case slipped through before the `<atem:invoke>`
block's span started at the tag (the name lives in the tag - counted, not compared, let it pass), and the picture
test's record held the expanded span before remember() got the request's Turn (the driver's own path) - both
fixed, both now green.  No test weakened; the guard's "a call spelling this does not read is counted, not
compared" rule is unchanged.

## HIP / CUDA

The branch changes no C++/HIP/CUDA file (serve/model_host.py, serve/qfn_engine.py, the two test modules - all
Python), so no HIP syntax check is needed and no CUDA target is touched; nothing is deferred.  No new SAGUARO_*
setting is read (no config/env_reads_allow.txt or docs/SETTINGS.md change; check_env_ban not triggered).

## The card runs for the manager (no GPU ran here)

For each family now on (qfn, glm, ling, mm3, ik2, nemochonk, glimmer), on the manager's cards:

1. Start the model host with the family's real pack.  A two-turn agent chat whose client sends the last reply back
   without its reasoning_content: turn 2 must log `[saguaro] the reply the client sent back is the engine's own:
   H tokens of its spelling set aside for the G the engine wrote`, the BRA must show the prompt's prefix holding
   (reused > 0, new_read only the new turn's tokens), and the answer must equal the same chat with the client
   carrying the reasoning verbatim (the spliced prompt is what the template renders when the reasoning is carried).
2. A picture chat (the families with towers): the picture is placed (IMG1 blob, the span), turn 2's splice hits,
   the picture is still read - as before the feature.
3. ds4 and hy4 on a card: the feature is off - no turn_reuse, answers exactly as before (regression).
4. A tool-loop chat (assistant call -> tool result -> assistant) per family on: the call's tokens are the engine's
   own across the loop (the guard compares the call as a multiset; arguments' order must not matter).

## Open questions

- The two table rows above (ds4, hy4) - the manager's decision.
- The guard's family readers (the `[TOOL_CALLS]` raw_decode, the atem/invoke-json spans, the family marks
  `]<]minimax[>[`, `]~b]`, `[e~[`, the message headers) are invented here - neither reference (QFN's guard read
  Qwen alone; DS4_EP has no reply guard) had an answer for them; they are pinned per family by
  serve/test_host_turn_reuse.py's ReplyCarriedPerFamily and fall back to "counted, not compared" when unread.
- No load-time log line: mirrored from the qfn precedent (c648f3bfb1 has none; the splice logs per hit).  ref/
  RULES.md's "one log line at load" is for the speed jobs' measured changes; this is the plan's "turn it on",
  following the qfn precedent - said here because the two rules point apart.
- No switch: as above, the qfn precedent carries none and the plan says turn it on; a SAGUARO_* switch per family
  would be a later unit if the manager wants it off until measured.
