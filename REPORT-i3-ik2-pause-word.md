# I3 - the keep-off solo pause word vs the server's continued-read promise (a2 brief 7, the G9 review's MEDIUM)

Branch `saguaro/q1-i3-ik2-pause-word` off dev @ d3353fec8, 12-01. PLAN-i3-ik2-pause-word.md, evidence at
ref/REPORT-a2-parity-refresh.md brief 7. No GPU touched: no CUDA/HIP binaries run, no engine, no nvidia-smi;
build not required (see "What ran").

## What the words and the behaviour really were

Read the code (all cites at this worktree's HEAD):

- The engine (src/ik2/ik2_main.cu, cites at this branch's HEAD, i.e. after the step-2 comment lines): SOLO
  READY is `READY %d stop pause[ keepread]` (:13976-13978); `keepread` rides behind
  `(keep_n > 0 && (!drafter || draft_snap_on()))` (:13978, the gate shared with the keep through
  `draft_snap_on()` :10536-10539). A read a STOP *or* a PAUSE ends keeps what it read at `read_pos`
  only under that same gate (:14889-14910); **where the keep is off it takes the rewind** - back to the latest
  snapshot the request kept, else `reset()` (:14911-14934, the stderr note says "nothing is kept there ... the
  cache rewinds"). An ANSWER cut by STOP/PAUSE is kept at the token it wrote whatever the keep setting
  (the paused-answer note :15161-15170). So the engine's announcement (the word's absence) is truthful and its
  behaviour with the keep off is the rewind.
- The server (serve/server.py): `keeps_stopped_read = can_pause and exe != maya-metal` (:1691) - the pause word
  alone promised the continued read - and the engine_kind=ik2 solo fallback unconditionally set it True when
  no word was said (:1745-1746, P125l's rule). So for a G9-or-newer solo line `stop pause` with the keep off,
  the driver promised a continued read the engine does not give: a priority step-aside cut (:6553-6568) landed
  on a read that rewound, exactly the G9 review's MEDIUM (8f84fafdf: "the pause word alone gives
  keeps_stopped_read (server.py:1596-1597) so keep-OFF ik2 solo loses the R122-cut read").

## The fix: server-side - the words decide (brief 7's "keepread gates keeps_stopped_read for ik2")

The plan's two options, checked against the code: "the engine keeps what it read when it pauses solo with keep
off (then it says so with the keepread word)" would CHANGE engine behaviour - refused; the engine really
rewinds, so it announces that it does not, and the server must stop promising. The engine already announces it
(the absent word behind the keep's gate); what lied was the server reading `pause` as the read keep. The
alternative engine-side shape (brief: "say `pause` only where a cut read survives") was rejected too: `pause`
is the truth for ANSWERS (kept regardless of keep_n, :15156-15165) and for --parallel reads (a PAUSE keeps a
reader's rows at its last finished pass, :13967-13970); dropping it would have cost both.

serve/server.py, the ik2 block after the READY loop (now :1747-1764): for a SOLO ik2 with no `keepread` word,
`keeps_stopped_read = not self.can_pause` -
- `stop [pause] keepread` -> True (the engine says its keep is real);
- `stop pause` without it -> **False**: a G9-or-newer keep-off line; its solo reads are never preempted and
  run to their end (the next request re-reads what it likes - what the engine always really did);
- a bare `stop` (predating BOTH words, P125l's era, whose keep had no switch to contradict) -> True, P125l's
  fallback unchanged;
- MULTI untouched: the cut gates on can_pause + multi (:6554) where the PAUSE keep is real.
`can_pause` itself stands everywhere: answers are still cut over the PAUSE wire, which the engine keeps.
Engine behaviour unchanged; no other engine's rule touched (GLM/hy4 pair pause with a real keep, ds4 says no
pause, maya-metal stays excluded).

## Files / commits

1. `fba655a8b` - serve/server.py: the rule above; the loop comment (:1692-1701) and the ik2 block comment
   (:1747-1764) re-said, ik2_main.cu cite anchors refreshed to this worktree (the old ones had drifted).
2. `5be13ba56` - src/ik2/ik2_main.cu READY comment ONLY (the comment block, :13958-13975): says the pair is
   what server.py reads (its commit body cites pre-shift lines; the anchors below are at this branch's HEAD).
   The pinned format strings `"READY %d stop pause multi=%d\n"` / `"READY %d stop pause%s\n"` and the keep
   gate are byte-identical; no code, so no rebuild owed for it.
 3. `6c4b5628b` - serve/test_priority.py (see tests).
 4. `97c60c7bf` - CHANGELOG.md: the 1.2.6 draft row.
 5. `3b66fc19e` - comment-only: the ik2 cite anchors written into the server rule comment and the test file
    re-anchored again (+5, the step-2 comment lines had shifted the engine file); all anchors quoted in this
    report are at HEAD after it.
serve/qfn_engine.py untouched and not regenerated: its source engines/qfn/serve/server.py was not touched
(grepped: neither the ik2 rule nor engine_kind fallbacks live there).

## What ran (the venv python, one module at a time, CPU only)

- serve.test_priority (the plan's module, brief 7's matrix): baseline before any edit **95 OK**; after the
  fix **97 OK** (95 + the 2 new tests), the whole module run three times across the steps (95 + the 2 new
  tests), the last run at final HEAD `3b66fc19e`; serve.test_priority.ReadsPreempt alone **21 OK**, and the
  two gate classes re-run once more after the anchor commit.
- New tests:
  - `TheReadKeepDriver.test_the_pause_word_gives_the_cut_and_the_keep` moved: solo `stop pause` -> can_pause
    yes, keeps_stopped_read NO; multi `stop pause multi=4` unchanged (its flag stands).
  - `TheReadKeepDriver.test_the_ik2_solo_read_keep_is_the_word_not_the_pause`: solo word matrix
    `stop keepread`/`stop pause keepread` -> True, `stop pause` -> False (the three-engine source pins of
    test_the_three_engines_print_the_word_the_driver_reads pass untouched - the engine says what the driver now
    reads).
  - new fake `Ik2KeepOffRead` (the driver shape I3 gives: can_pause from the word, no keeps_stopped_read;
    PAUSE ends the stream at the next step with a cancel DONE) and
    `ReadsPreempt.test_an_ik2_solo_read_with_the_keep_off_finishes_and_only_its_answer_pauses`: a low read runs
    through (every chunk exactly once, `resumed_from == []`, no "prompt read paused" line) while the low ANSWER
    steps aside over the PAUSE wire exactly once ("a low answer paused", pauses == 1) and the normal one goes
    first; the driver word-parsing itself is pinned by the TheReadKeepDriver pair, matching the house split
    (parse in that class, gate behaviour with in-process fakes in ReadsPreempt, as the mm3/ds4/hy4 cases do).
- Mutation check (scratch/, no leftovers): restoring the old always-True rule makes exactly the two
  word-matrix pins fail ("True != False : READY 4096 stop pause"); `git checkout -- serve/server.py` restored
  and the module re-ran 97 OK. py_compile clean on both touched py files (server.py, test_priority.py).
- No build: no GPU toolchain run (the engine diff is comment-only inside a `//` block; the serve side is pure
  Python). ik2 CPU test binaries (ik2_plan_test etc.) were not named by the plan and were not run.

## GPU / card checks left to the manager (brief 7's card row, reshaped by the fix)

- With the keep off (`SAGUARO_IK2_KEEP=0`, KV-streaming, KV-Q4, or drafter without `SAGUARO_IK2_DRAFT_SNAP`)
  a LOW solo prompt read must now NEVER be cut: no "prompt read paused" line for it, its PP reuse figures
  never drop mid-request, and a waiting NORMAL goes first by the ANSWER's pause; the answer resumes at its
  token (server "the low answer continues", engine "paused at N tokens ... kept there").
- Keep-on solo (default keep_n=4): the old card row unchanged - a priority-cut read still pauses at its chunk
  boundary and continues there with `prompt read continued: K of N tokens reused`, K > 0.
- --parallel unchanged: PAUSE cuts stay (reader keeps at its last finished pass); a plain STOP still resets.
- An OLD saguaro-ik2 binary (pre-G9, its line a bare `READY <ctx> stop`) should still get its reads cut-and-kept
  (the P125l fallback) - worth one row that the fallback shape still behaves with the new server.

## Open questions

1. A binary predating P125l too (also a bare `stop`) still gets P125l's True and over-promises (it rewinds,
   like the keep-off shape). The words cannot tell it from a P125l-era keep-on binary; the fallback compromise
   is kept as-is and now documented at the rule. If the fleet has any such binary left, the fix for that is a
   version gate (INFO engine=), not a word.
2. docs/INKLING2.md:163-166 ("Serving.") still describes the solo line as `READY <ctx> stop` and --parallel as
   `stop multi=N` - missing G9's `pause` (drift that predates this plan; the `keepread` clause there is
   correct). Not pinned by the module the plan names, so left untouched; the docs sweep should re-say it
   (and could then say the pair rule too).
3. Whether the `pause`-implies-keep base rule at serve/server.py:1691 should ever fire for an engine that
   could say `pause` without any keep promise: today only ik2 does, and the ik2 block now overrides it;
   future engines should say `keepread` (the word is the truth), which the loop already honours.
