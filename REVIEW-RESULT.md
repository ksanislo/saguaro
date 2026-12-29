VERDICT: FIX-FIRST

# REVIEW-RESULT - PLAN-turn-reuse-families-144 (the next turn does not read the last answer again, for every family)

Diff reviewed: `git diff c648f3bfb1a46a50d4fad897cba625451446279a..HEAD` (76050c08d3 the guard's family readers,
b50fce621a the host's families + the tests, 6d183e3162 the REPORT). Five files: serve/model_host.py,
serve/qfn_engine.py, serve/test_host_turn_reuse.py (new), serve/test_model_host.py, REPORT-...144.md. Read against
PLAN-turn-reuse-families-144.md and REPORT-turn-reuse-families-144.md. Everything below re-run here, CPU only, no
GPU, no engine, no nvidia-smi/rocm-smi.

## The one blocking finding (correctness)

**F1 - the new call readers drop text after the last call, so an edited reply is spliced over (FIX-FIRST).**

`reply_carried`'s contract (serve/qfn_engine.py:1237-1243): "A changed word, a changed tool call (its name or
arguments, added or dropped), **or text after the last call is another reply** - the splice must not put the
engine's original back in place of an edit." The qwen tag path honours it: `said = text[:first] + text[last_close:]`
keeps everything after the last `</tool_call>` (serve/qfn_engine.py:1169).

The three readers this branch adds do not. Each sets `said` to the text **before** the first call and never keeps
the text **after** the last call block:

- NemoChonk `[TOOL_CALLS]` - serve/qfn_engine.py:1122-1137: `said = text[:pos.start()]` (line 1125); the loop
  spans each `[TOOL_CALLS]name[ARGS]{json}` but any text after the last JSON (up to the next marker / end of text)
  is in neither `said` nor a span, so it never reaches the word comparison.
- Muse Glimmer `<atem:invoke>` - serve/qfn_engine.py:1147-1151 + 1169: blocks start at the invoke tag, but
  `last_close` is only ever set by a `/tool_call` close (line 1141-1142), which Glimmer never writes, so
  `said = text[:first]` and text after the last `</atem:invoke>` is dropped.
- Inkling 2 `<|content_invoke_tool_json|>` - serve/qfn_engine.py:1152-1156 + 1169: same shape, same drop.

Measured (scratch/tail_after_call.py, scratch/tail_check2.py - the test file's own FAMILIES notation plus a tail):

| case | carried? | should be |
|---|---|---|
| nemochonk, engine wrote call + `" and also read README"`, client sent the bare call back | **True** | False |
| glimmer, engine wrote call + tail, client sent the bare call back | **True** | False |
| ik2, engine wrote call + tail, client sent the bare call back | **True** | False |
| qwen, same edit (text after `</tool_call>`) | False (correct) | False |

So for these three families a client that strips text following the last tool call is taken for "the engine's own",
and `TurnReuse.splice` puts the engine's original tokens - the dropped text and all - back over the edit. That is
exactly the failure the guard exists to prevent, and exactly the class fixed as REVIEW-RESULT M3
(serve/qfn_engine.py:1390: "without this a client that edits its last answer had the engine's original tokens put
back in place of the edit"). The new branches reintroduce it.

Reachability, stated plainly so the manager can weigh it: the edit must be text after the last call, which for
NemoChonk means the model emitting prose after the `[TOOL_CALLS]` JSON - the pinned template renders the call last
then EOS (tools/mistral5/chat_template.jinja:82), so it is off-distribution and uncommon; Glimmer's and Inkling 2's
notations end the turn with a terminator right after the call, making it rarer still. It is narrow, but it is a
reproduced violation of the guard's stated safety invariant, in code this branch turns on for six more families,
and no test covers it (the per-family tests send clean calls with no trailing text). The fix is small: in all three
readers, keep the text after the last call block in `said`, mirroring the tag path's `text[last_close:]`
(serve/qfn_engine.py:1169) - track the last block's end and append `text[that:]` to `said` - and add a
trailing-text-edited case to serve/test_host_turn_reuse.py's ReplyCarriedPerFamily for each family.

## Nits (non-blocking)

- **N1 - the REPORT overstates the guard gap.** "before serve/qfn_engine.py's extension, every non-Qwen family
  missed with 'the reply was edited'" (REPORT:60-61). Measured against the base guard
  (scratch/failbefore_check.py): GLM and Ling were **already carried** by the base (they use Qwen's `<think>` +
  `<tool_call>` notation, so the old readers read them - base=True for both). The extension was load-bearing for
  NemoChonk, Inkling 2, MiniMax-M3.1 and Glimmer (base=False -> new=True), four families, not "every non-Qwen
  family". The code is fine (the extension is additive and correct for all); only the report's sentence is off.
- **N2 - the `[TOOL_CALLS]` branch is family-blind.** It fires on any text containing the literal `[TOOL_CALLS]`
  (serve/qfn_engine.py:1123), including a qfn reply where the model merely wrote that string. The failure mode is
  a safe miss (the branch's `said` then disagrees with the client's content -> not carried), not a false splice,
  and the qfn suites pass unchanged - but a qfn-shaped reply is routed through the NemoChonk reader. Worth a
  comment or a family hint when F1 is fixed.
- **N3 - the invented family marks can match prose.** `_FAMILY_MARKS_RE`'s `\]~!?b...`, `]<]...[>` etc.
  (serve/qfn_engine.py:1075-1080) strip from both sides identically, so a false carry needs an edit landing exactly
  inside a stripped mark - contrived. The REPORT already discloses the readers are "invented here" and pinned by
  tests; noted only so the manager knows the marks are best-effort.
- **N4 - the REPORT's `-f` commit vs ref/RULES.md 12-28.** "REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are
  never committed into the branch's tree" (ref/RULES.md:14). The REPORT was committed with `-f`; the branch's
  exclude does list REPORT-turn-reuse-families-144.md and the plan names the report a deliverable, and the coder
  disclosed it (REPORT:5-6, the commit message). Same pattern the prior reviews routed to the manager
  (37ed0ea257, 21cddc7bc9) - not re-litigated here, flagged for the manager's standing decision.
- **N5 - no switch, no load-time log line.** ref/RULES.md:7 wants "every change behind its own switch, OFF until
  measured, and one log line at load". This turns the feature on at load with no switch and no load line. The
  REPORT discloses the tension and follows the qfn precedent (c648f3bfb1, this branch's base, has neither) and the
  plan's explicit "turn it on" (PLAN:11); it offers a per-family SAGUARO_* switch as a later unit. The plan item is
  done; the rule tension is the manager's to settle, as the REPORT frames it.

## Plan conformance

Every numbered item the PLAN (and the ref/RULES.md it names as binding) requires, each marked done (commit) or
missing. None missing, none deferred by the coder.

| # | PLAN item | status |
|---|---|---|
| 1 | Read each template: what it does with an earlier answer's thinking, and the next prompt's shape (reply w/o thinking, with it, with a tool call) | done - REPORT step 1's table; the cited template lines re-verified here for all eight families (glm5_chat_template.jinja:149-153, ling:127-135, mistral5:68-72, ik2:70-72, mm3:177-182, glimmer:256-258, ds41_encoding.py:790-795, hy4_flash:30-35/286-289) |
| 2 | Per family: how many tokens the next turn reads again today, and whether the splice is right (real tokenizers under /opt/llm/models where present, else the test tokenizers) | done - REPORT step 2's measured table; the test tokenizer was used because the real ones live outside the worktree (PLAN allows "else the test tokenizers"); the measurement script is scratch/turn_reuse_measure.py (scratch/ is gitignored, so uncommitted - the plan does not require it in the tree) |
| 3 | Turn it on for the families where 2 is clear; the others as a table with the question for the manager; pictures: a chat with pictures must behave as before | done - TURN_REUSE_FAMILIES (serve/model_host.py:60, gate at :385) on qfn/glm/ling/mm3/ik2/nemochonk/glimmer; ds4 + hy4 in the REPORT's table as questions; pictures covered by PicturesKeepTheirPlace (serve/test_host_turn_reuse.py) which re-runs a picture chat through the real prepare branch |
| 3a | Tests per family like serve/test_qfn_turn_reuse.py's | done - serve/test_host_turn_reuse.py (new, 7 tests); fail-before confirmed here (scratch/failbefore_check.py): the base guard misses nemochonk/ik2/mm3/glimmer and the new one reads them, glm/ling/qwen unchanged, edited calls refused by both |
| - | REPORT-turn-reuse-families-144.md | done - committed 6d183e3162 (with -f, see N4) |

The FIX-FIRST verdict is **not** a plan-conformance failure - every item above is done. It rests entirely on the
correctness defect F1, reported per the brief's "correctness bugs ... by severity": a reproduced violation of the
guard's stated safety invariant, in code this branch turns on for six more families, and the same class the repo
fixed as M3. F1 is narrow (its reachability is set out in the finding), so the fix is small and the unit is
otherwise merge-ready; but a guard that can be bypassed is not merged as-is. Fix F1 (and add its test) and this is
a MERGE.

## What was checked and re-run here (CPU only)

- **Tests, one at a time, venv python** (all re-run, all pass): serve.test_host_turn_reuse 7 OK;
  serve.test_qfn_turn_reuse 34 OK (qfn unchanged by the guard extension); serve.test_qfn_turn_reuse_stop 12 OK;
  serve.test_model_host 70 OK / 59 skipped (the card toy), incl. the new gate test; serve.test_turn3_reasoning_prefix
  2 OK; serve.test_vision_elastic 34 OK. These match the REPORT's table exactly.
- **Fail-before** (scratch/failbefore_check.py): the new tests exercise the change - the base c648f3bfb1 guard
  returns False for the nemochonk/ik2/mm3/glimmer plain and call spellings, the new one True; glm/ling True under
  both (no regression); an edited call is refused under both. No test was weakened (the diff only adds
  serve/test_host_turn_reuse.py and the gate test to serve/test_model_host.py; no existing assertion changed).
- **Feature OFF unchanged**: a family outside TURN_REUSE_FAMILIES gets no `turn_reuse` (serve/model_host.py:385),
  so `Service.prepare`'s whole reuse block is skipped (`turn_reuse is not None` gate, serve/server.py:7073-7087) -
  byte-identical to before. qfn is still in the set, so its path is unchanged; the guard edits are additive and the
  qfn suites pass unmodified. ds4/hy4/toy confirmed absent from the set and from turn_reuse by the new gate test.
- **Locks / threads / stdout**: the diff adds no lock, no thread, no `print`. `TurnReuse.lock` is acquired in
  `remember` and (to copy the ring) in `splice`; `reply_carried` runs outside the lock (serve/qfn_engine.py:1363-1392)
  - no nested acquire of the non-reentrant lock. The model_host gate runs once at load, single-threaded. The splice's
  one print keeps its `flush=True` (serve/server.py:7085-7086), so stdout lines do not interleave.
- **Generated file**: serve/qfn_engine.py is edited directly here. Per the standing instruction its generator has
  been gone since 12-05; no generator produces it (the only tools/ references are the historical rename rules), so
  the direct edit is the current convention, not a generated-file violation.
- **No C++ / HIP / CUDA in the diff** (`git diff --name-only`: two .py source, two .py tests, the REPORT). No HIP
  syntax check is owed - the branch changes no HIP file - and no CUDA target is touched, so no CUDA build is owed.
  Nothing deferred. (The 668-file sweep belongs to the integration, per ref/RULES.md:4.)
- **check_env_ban** rc 0 (3204 reads, all allowlisted): no new SAGUARO_* setting is read, so no
  config/env_reads_allow.txt or docs/SETTINGS.md change is owed (REPORT:98 confirmed).
- **Paths / secrets**: the diff reads and writes only repo-relative paths and tempfile.mkdtemp; the new tests clean
  up what they make (the model_host helper rmtree's its tempdir; the picture test unlinks the IMG1 blob and relies
  on picture_dir's atexit rmtree, serve/server.py:3286-3292 - the existing convention). No secret, key or token.
- **D-069**: no decision is made by a card's product name. TURN_REUSE_FAMILIES is chosen by each template's
  thinking behaviour, not by a card; the REPORT names cards only in the manager's card-run instructions. Clean.

## The card runs left for the manager (none ran here - no GPU)

As the REPORT lists (REPORT:100-113): for each family now on, a two-turn agent chat with the reasoning sent back
must log the splice and hold the prompt's prefix; a picture chat must keep its picture's span and blob; ds4/hy4 must
behave exactly as before (the feature is off); a tool-loop chat per family on must keep the call's tokens the
engine's own. These need the manager's cards; this review ran no engine, no GPU, no nvidia-smi/rocm-smi.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent in this worktree - verified); ref/RULES.md
1.4.1, the 12-28 additions, and D-069 checked instead (the switch/log-line rule N5, the report-commit rule N4, and
the card-name rule are the three that bear on this diff). tools/review_lint.py run on this file: see below.