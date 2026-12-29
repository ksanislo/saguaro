VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - PLAN-turn-reuse-families-144 (re-review after the coder's FIX-REPORT)

Diff reviewed: `git diff c648f3bfb1a46a50d4fad897cba625451446279a..HEAD` at 3769df4035 - the original three commits
(76050c08d3 the guard's family readers, b50fce621a the host's families + the tests, 6d183e3162 the REPORT), this
review's prior FIX-FIRST round (F1, nits N1-N5, committed as 270b0de29a's REVIEW-RESULT.md), and the coder's fix
round: b86b3acdcc (F1 + N2 + the two tests), 526161dbb8 (N1, the REPORT's sentence), 3769df4035 (FIX-REPORT.md).
Seven files in the whole diff: serve/model_host.py, serve/qfn_engine.py, serve/test_host_turn_reuse.py (new),
serve/test_model_host.py, REPORT-/FIX-REPORT/REVIEW-RESULT .md. Read against PLAN-turn-reuse-families-144.md,
REPORT-turn-reuse-families-144.md and FIX-REPORT.md. Everything below re-run here, CPU only, no GPU, no engine, no
nvidia-smi/rocm-smi, worktree-contained, scratch/ for logs and probes.

## The prior FIX-FIRST (F1): resolved, verified independently

The prior review's F1 - the three call readers this branch adds (NemoChonk's `[TOOL_CALLS]`, Muse Glimmer's
`<atem:invoke>`, Inkling 2's `<|content_invoke_tool_json|>`) each set `said` to the text before the first call and
dropped any text after the last call block, so a client that stripped trailing prose after a tool call was taken for
"the engine's own" and the splice put the engine's original back over the edit, against `reply_carried`'s stated
invariant ("text after the last call is another reply", serve/qfn_engine.py:1261-1262) - is fixed in b86b3acdcc:

- the `[TOOL_CALLS]` branch tracks the last block's end (`after`, the `[ARGS]` object's end when it decodes) and
  returns `said + " " + text[after:]` (serve/qfn_engine.py:1129-1142), mirroring the tag path's `text[last_close:]`;
- the tag branch tracks the same (`after = max(after, end)`, :1181) and where no `/tool_call` close set
  `last_close` - Glimmer's and Inkling 2's blocks have none - keeps `text[after:]` in `said` (:1184-1190); the
  qwen/glm/ling/mm3 `last_close > first` path is the old expression unchanged (:1182-1183);
- Inkling 2's block span is capped at the JSON object's end (`raw_decode` at the block start, :1174-1179), so prose
  between the `{...}` and `<|end_message|>` reaches the word comparison instead of being swallowed by the span;
- the `" "` where a block was keeps two words from joining as the marks come out - verified: without it Inkling 2's
  `<|message_model|>bash` mark + tail joined to one word the name-mark regex then ate (the FIX-REPORT's account,
  :34-38; my probe's ik2-join row pins the fixed shape: folded = 'and also read README').

Verified here, not taken on report:

- my own probe (scratch/review_f1_probe.py, written for this review): for all six families plus the qwen tag path,
  engine-wrote call+tail -> client kept the tail in content: carried True; client sent the bare call back: carried
  False; clean call sent back bare: carried True. ALL OK, all eight rows.
- the two new tests pin it at both levels: ReplyCarriedPerFamily.test_text_after_the_last_call_is_another_reply
  (serve/test_host_turn_reuse.py:102, per family) and PrepareSplicesPerFamily.
  test_text_after_the_last_call_keeps_the_edit (:174, through the real Service.prepare: "the reply was edited",
  the request's own prompt back). Both pass.
- the fix commit's test change is additive only (git show b86b3acdcc -- serve/test_host_turn_reuse.py: two new test
  methods, no existing line touched); no assertion weakened anywhere in the branch's test diff.
- reachability of the old bug, for the record: the pinned mistral5 template renders the call last then EOS
  (tools/mistral5/chat_template.jinja:82), so a tail after a call is not the template's own shape - the fix covers
  the model-outputs-prose-after-its-call case and any hand-built spelling, which is the invariant's shape.

## Nits from the prior round: dispositions checked

- **N1 (the REPORT overstated the guard gap) - FIXED, 526161dbb8, verified.** Both places (REPORT:14-18 "the four
  whose notation is not Qwen's - NemoChonk, Inkling 2, MiniMax-M3.1, Muse Glimmer"; REPORT:61-65) now say four with
  the measurement cited. Re-ran scratch/failbefore_check.py against the base guard: glm/ling base=True new=True
  (they write Qwen's own notation), nemochonk/ik2/mm3/glimmer base=False new=True - exactly the corrected sentence.
- **N2 (the `[TOOL_CALLS]` branch is family-blind) - answered by comment, b86b3acdcc, accepted.** The comment is at
  the branch (serve/qfn_engine.py:1125-1127): it fires on any text holding the literal, and the failure mode is a
  safe miss (said then disagrees with the client's content -> not carried, never a false splice). Threading the
  family into `_split_calls` would widen the change past what the nit asks; the qfn suites passing unchanged pin the
  safe-miss shape.
- **N3 (the invented family marks can match prose) - no change, stands as the prior review routed it.** Both sides
  are folded identically, so a false carry needs an edit landing exactly inside a stripped mark; the REPORT discloses
  the marks are invented here (REPORT:122-125) and ReplyCarriedPerFamily pins each family's spelling. Noted only so
  the manager knows.
- **N4 (the `-f` commits vs ref/RULES.md 12-28's exclude) - no change, the manager's standing decision.** The
  12-28 rule ("REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are never committed into the branch's tree") and
  the branch's own practice (every prior review/report commits itself with `-f` past the shared git dir's exclude,
  lines 42-43 of .git/info/exclude) point apart; the coder disclosed it (REPORT:5-6) and the FIX-REPORT follows the
  same pattern rather than settling it. This review commits itself the same way (named-path `-f` add).
- **N5 (no switch, no load-time log line vs ref/RULES.md:7) - no change, the manager's to settle; not a conformance
  failure.** The plan's step 3 says "Turn it on for the families where 2 is clear" (PLAN:11) and the branch's base
  (c648f3bfb1) turned turn-reuse on for qfn with neither a switch nor a load line - the precedent the coder followed,
  disclosed at REPORT:126-130. A SAGUARO_* switch is not a cheap edit (a new env read owes config/env_reads_allow.txt
  + tools/gen_env_switch_table.py + docs/SETTINGS.md per RULES.md 12-28) and OFF-until-measured would contradict the
  plan's step 3. The plan item is done; the rule tension is disclosed and routed, which is what RULES.md's "invent
  only where neither has an answer, and say so" asks for.

## Findings of this round

None blocking, none correctness. One observation:

- **O1 (the REPORT's test table predates the F1 tests).** REPORT:85 still says serve.test_host_turn_reuse "7 OK";
  the module now has 9 (the two F1 tests). The FIX-REPORT documents the delta ("9 OK (was 7; the two new F1 tests)"),
  so the record is traceable - noted only so the manager is not surprised by the two numbers.

## Plan conformance

| item | state |
|---|---|
| 1. read each template: an earlier answer's thinking (dropped/kept/tool-loop-only) and the next prompt without thinking, with it, and with a tool call - all eight families | done (6d183e3162, REPORT:24-35; the cited template lines re-verified here for all eight: serve/glm5_chat_template.jinja:143-153, tools/ling/chat_template.jinja:118-135, tools/mistral5/chat_template.jinja:68-72, tools/ik2/chat_template.jinja:70-72, tools/mm3/chat_template.jinja:177-182, tools/glimmer/chat_template.jinja:256-258, serve/ds41_encoding.py:697+790-795, serve/fixtures/hy4_flash/chat_template.jinja:30-35+286-289) |
| 2. per family: how many tokens the next turn reads again today (real tokenizers under /opt/llm/models where present, else the test tokenizers), and whether the splice is right for that model | done (6d183e3162, REPORT:37-65; scratch/turn_reuse_measure.py - the test tokenizer, the plan's own fallback, the real ones being outside the worktree this run may not read; the six keepers splice with hits=1, ds4/hy4 the table's two questions) |
| 3. turn it on for the families where 2 is clear; the others as a table with the question for the manager; pictures: a chat with pictures behaves as before | done (b50fce621a: TURN_REUSE_FAMILIES serve/model_host.py:62 + the load's gate :385 - qfn, glm, ling, mm3, ik2, nemochonk, glimmer on; ds4/hy4 the table REPORT:76-79; the picture chat pinned by PicturesKeepTheirPlace serve/test_host_turn_reuse.py:210-259, passing: the splice hits, the marker's span stays, the IMG1 blob carries the picture) |
| tests per family like serve/test_qfn_turn_reuse.py's | done (b50fce621a + b86b3acdcc: serve/test_host_turn_reuse.py, 9 tests - the guard's reading per family, the prepare-level splice per family, edited replies and dropped tails refused, history-moved fallback, the picture chat; plus the gate test serve/test_model_host.py:622-641) |
| REPORT-turn-reuse-families-144.md | done (6d183e3162, corrected 526161dbb8 per N1; the fix round recorded in FIX-REPORT.md 3769df4035) |

Every numbered plan item is done on a commit; the ds4/hy4 rows are the plan's own "table with the question for the
manager", not a deferral. The prior round's single FIX-FIRST rests on F1 alone, and F1 is fixed and verified above -
so no conformance ground for FIX-FIRST remains.

## Re-run here (CPU only, one module at a time, venv python)

| module | result |
|---|---|
| serve.test_host_turn_reuse | 9 OK (the two F1 tests included) |
| serve.test_qfn_turn_reuse | 34 OK - qfn unchanged by the guard extension and the F1 fix |
| serve.test_qfn_turn_reuse_stop | 12 OK |
| serve.test_model_host | 70 OK, 59 skipped (the card toy) - incl. the gate test |
| serve.test_turn3_reasoning_prefix | 2 OK - uses TurnReuse |
| serve.test_vision_elastic | 34 OK - uses TurnReuse |

All match the FIX-REPORT's table. Also here: scratch/review_f1_probe.py (the F1 invariant, eight rows, ALL OK);
scratch/failbefore_check.py re-run (the N1-corrected guard-gap facts, FAILS: 0); tools/check_env_ban.py rc 0
(3204 reads, all in the allowlist - the diff reads no new SAGUARO_*); tools/review_lint.py on this file (OK, run
after writing it); the step-1 template citations re-read for all eight families.

Correctness checks behind the verdict: feature OFF unchanged - a family outside TURN_REUSE_FAMILIES gets no
turn_reuse at the load (serve/model_host.py:385, the gate test pins ds4/hy4/toy None) and Service.prepare's reuse
block is skipped for it (serve/server.py:7073-7087, untouched by the diff); for qfn the gate is the old `== "qfn"`
equivalently and the guard's extensions are additive to Qwen's spellings (the 34+12 qfn tests pass unchanged, and
the fail-before run shows glm/ling carried by the base as before). Locks: no new lock or thread in the diff; the
guard runs outside TurnReuse.lock (records copied under it, serve/qfn_engine.py:1384-1385; reply_carried at :1413
after the release; hits/missed updated under it); no nested acquire. Stdout: no new print; the splice's line keeps
flush=True (serve/server.py:7085). Generated file: serve/qfn_engine.py edited directly per the standing instruction
(its generator is gone since 12-05; nothing in tools/ produces it). Test hygiene: the new tests clean what they make
(addCleanup rmtree at serve/test_model_host.py:623-624, the picture blob's addCleanup unlink at
serve/test_host_turn_reuse.py:229-230, picture_dir's atexit rmtree at serve/server.py:3286-3292) - RULES.md 12-28's
"also when it fails" covered by addCleanup. No path outside the repo in the diff, no secrets. D-069: the families are
chosen by template behaviour, no card product name in the diff (grep clean).

## HIP / CUDA

The diff touches no C++/HIP/CUDA file - serve/model_host.py, serve/qfn_engine.py and the two test modules are all
Python (git diff --name-only: four .py, three .md). No HIP part in any changed file, so no HIP syntax check is owed
and no compile_commands.json entry is touched; no CUDA target is touched, so no CUDA build is owed. The 668-file
sweep belongs to the integration (ref/RULES.md:4). Nothing deferred, nothing blocked - no BLOCKED.md written.

## The GPU tests left for the manager (none ran here - no card, no engine, no GPU)

The REPORT's four card runs stand (REPORT:104-117), and the FIX-REPORT's fifth:

1. per family now on (qfn, glm, ling, mm3, ik2, nemochonk, glimmer), a two-turn agent chat with the reasoning sent
   back: turn 2 logs the splice line, the BRA shows the prompt's prefix holding (reused > 0), and the answer equals
   the same chat with the client carrying the reasoning verbatim.
2. a picture chat per tower family: the picture's span and IMG1 blob kept, the splice hitting - as before.
3. ds4 and hy4 on a card: the feature off, answers exactly as before (regression).
4. a tool-loop chat per family on: the call's tokens stay the engine's own across the loop (argument order must not
   matter).
5. new with F1: a chat where the answer carries prose after its last tool call - client sends the call back with the
   prose dropped: must NOT splice (the edit stands); with the prose kept in content: must splice.

## Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 1.4.1 + 12-28 and
D-069 checked instead (the switch/load-line tension at RULES.md:7 routed to the manager as N5, the -f commit pattern
at 12-28 as N4, both disclosed by the coder); review_lint OK.

---

Process: REVIEW-RESULT.md the only file written and committed (named-path add, `-f` past the shared git dir's
exclude entry the way every prior review on this branch commits it); no code edited; worktree-contained (no path
outside it read, listed or written); scratch/ for every log and the one new probe script; relative paths only; no cd,
no git stash, no pkill -f/pgrep -f; no sub-agents; the plan's test modules run one at a time; no GPU, no engine, no
nvidia-smi/rocm-smi; no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A; nothing pushed (the
manager's job - the branch's commits are the plan's push step satisfied, per the brief of 12-20).