# REVIEW-RESULT.md - card-runner-fixes2 code review (round 3), git diff 46cd633e..HEAD vs PLAN/REPORT-card-runner-fixes2.md (+ FIX-REPORT.md)

VERDICT: MERGE - the three fixes do what the plan says, the feature-OFF path is byte-identical on the real
table, the plan's test module passes (62 OK), the prior rounds' MEDIUM-1/LOW-1/LOW-2/LOW-3 are closed and
re-verified live, and no finding of any severity stands against the code. Two INFO observations are recorded
below; neither is a defect and neither needs action. Nothing is owed before merge except the card witnesses
listed for the manager at the end (none run here, no GPU build owed).

Reviewed read-only: `git diff 46cd633e5928e82fa7eb8a025bfb82f61d97092b..HEAD` - 11 commits, eight files
(bench/card-1310/{ports,arms,run_batch,table,test_card1310}.py + REPORT/FIX-REPORT/this). The five delivery
commits (70236f4cec p40 rows, 4ec1a26d23 bug 1, d8ce9e1730 bug 2, 3573b66d9f bug 3, 96b2fb1b53 report), the
prior FIX-FIRST review (b28ffca775) and its four fix commits (055977e916 report/MEDIUM-1, 51b9ba83d2 LOW-1,
f8adfc2daa LOW-2, 2193a2c450 LOW-3), the prior MERGE re-review (a51e116379) and the two FIX-REPORT commits
(cd6575be48, b6f85cea2f). Since the prior MERGE the only change is FIX-REPORT.md (report-only) - the code at
this HEAD is byte-identical to the code that round verified; this round re-derived every check independently.
Everything below was checked by running the code CPU-only (no GPU, engine, server or nvidia-smi); the raw
output is under scratch/ (r3-diff-*.txt, r3-identity.txt, r3-cur/ref-sm61.txt).

## The three fixes - correctness (each does what the plan says)

* Bug 1 (reads, 4ec1a26d23): `arms.rep_prompts` (bench/card-1310/arms.py:197-207) deep-copies the batch's
  prompts and prepends `card1310-nonce rep R run N` at the VERY START of every prompt's first message, so
  nothing the engine kept can match; the nonce is a function of (rep, run) ALONE, never of the load, so the
  same rep of another load sends the SAME prompt and the exactness compare across a port's off/on arms stays
  valid (pinned: FreshPromptTest.test_unique_per_rep_stable_across_loads). `run_arms` (arms.py:352-377) sends
  the nonced prompts per rep and per decode run. The engine's own per-request line is parsed
  (`REUSED_LINE` arms.py:379 = `saguaro serve: prompt \d+ tokens = (\d+) reused`, matching the engine's real
  emit at engines/qfn/src/program/generate.cpp:29068 - the chunk and RHB lines do NOT match, pinned by
  ReusedAssertTest.test_reused_counts_parse); `reused_check` (arms.py:387-400) requires every request of a rep
  to show 0 reused, the resumed arm's turn 2 (the request that MEASURES the reuse) the one allowed nonzero.
  `run_load` (run_batch.py:732-758) marks the engine log before each rep, reads its own slice after (the logs
  only grow - cardrun.log_mark/read_log, tools/card_tests/cardrun.py:425-438), records `reused_per_rep` and
  asserts; a violation raises, riding the existing FAIL-LOAD machinery (the batch goes on). The nonce makes
  rep 2+ a fresh prompt, so the 20-40K tok/s 'reads' cannot recur.
* Bug 2 (--only/--except, d8ce9e1730): the one path that wrote a switch outside the selection was the cross
  partner's off value. `ports.loads` now computes the table's own switch set (`row_switches`,
  bench/card-1310/ports.py:442) and writes a cross partner's off only when the partner is NO row's switch
  (ports.py:443-445: `if cross.get("switch") and cross["switch"] not in row_switches`); when the partner IS a
  row, that row's own scope decides (in scope -> the switch loop already wrote its off; outside -> UNSET). The
  pon//cross/ arms still set the partner ON (the arm's own definition, not an off value). `row_switches` is the
  WHOLE table's switch set (ports.py:442), so a partner that is another host's row also stays unset - correct
  per the plan's rule (a switch outside this host's selection stays unset); no current row is affected (the
  real-table schedules are unchanged, below). Pinned by OutOfScopeTest (test_card1310.py) incl. the real table.
* Bug 3 (decode noise, 3573b66d9f): `--decode-reps N` (default 3, run_batch.py:969-972) - the decode arm
  answers N times per run, each a fresh nonced prompt (the run index is on the nonce, so run 2+ is not a cache
  hit either). `arms.fold_decode` (arms.py:327-349) folds the n records into ONE: the MEDIAN decode_tps is the
  figure the row grades; decode_samples/median/min/max/spread_pct/reps ride with it; run 0's sha/text stays
  the exactness anchor. `port_figure` carries the samples into the off/on arms (run_batch.py:884,889) and
  `table.row` says "[decode median of N, spread lo-hi]" (table.py:160-167). The estimate counts the N answers
  (run_batch.py:920-928). `--interleave` (ports.py:576-578, run_batch.py:973-976) re-orders A B A B
  (`ports._interleaved`, ports.py:524-544): every on-load (on/ AND pon/ - pon carries kind "on",
  ports.py:480) preceded by its own baseline instance (baseline, baseline-2, ... - distinct Loads, one server
  start each); cross//config/ follow in order; a schedule with one baseline or <2 on-loads comes back
  unchanged. `run_batch.baseline_for` (run_batch.py:932-946) pairs each on-load with the baseline beside it
  (the load right before it when it is a baseline, else the first), so a clock drift lands on both arms of an
  A/B alike. The knob is recorded in results.json (run_batch.py:1150-1151). Pinned by FoldDecodeTest and
  InterleaveTest (incl. baseline_for's pairing and the table cell).

## The prior rounds' findings - resolution (re-verified live this round)

* MEDIUM-1 (the report's open question 1, the p40 companion collision) - FIXED at 055977e916, re-verified:
  `companions` (ports.py:361-367) reads a companion as a HOST-KEYED block (`(p.get("companion") or
  {}).get(host)`), so sm61-expert-grp's FLAT companion `{"SAGUARO_SM61_DEFAULTS": "1"}` (ports.py:165) is
  silently DROPPED - it never enters base_env and there is nothing for the switch loop to write over. Live:
  `--except sm61-table` gives baseline {SM61_EXPERT_GRP=0} / on/sm61-expert-grp {SM61_EXPERT_GRP=1} -
  SAGUARO_SM61_DEFAULTS simply UNSET, so "the companion stands" is false either way; with BOTH rows in scope
  the switch loop writes sm61-table's off=0 over any host-keyed companion, so --except sm61-table (or a table
  change) is owed regardless. The report now states this truthfully (REPORT-card-runner-fixes2.md:179-195) and
  leaves the manager the companion's SHAPE decision (host-key the row, or teach companions() the flat block)
  plus the regression pin owed once decided - the right call: changing the row's shape unasked would pre-empt
  the manager and alter the schedule the overnight A/B depends on. The p40 dump line (REPORT:156-157) is
  complete and matches the live planner exactly. The two p40 rows are byte-for-byte the manager's copy (below).
* LOW-1 (reused_check passed vacuously on an empty/unparseable slice) - FIXED at 51b9ba83d2: `arms.reused_note`
  (arms.py:402-412) - when a rep SENT requests (run_batch.py:752 `sent=bool(arm_recs)`) and its slice parsed
  ZERO lines, the record's notes carry "the engine log's '0 reused' line was not found - the assertion checked
  nothing", so the plan's assertion can no longer degrade to a silent no-op if a release rewords the line. It
  is a note, not a fail (the nonce - the real fix - is on the prompts either way; reused_per_rep carries the
  raw counts). Pinned by test_reused_note_says_when_the_assertion_checked_nothing.
* LOW-2 (the folded decode arm's summed wall vs a one-request budget) - FIXED at f8adfc2daa: run_load's OVER
  BUDGET label for an arm carrying decode_samples reads "(the SUM of N answers, not one request's wall)"
  (run_batch.py:744-747), so the note is not read as a clocks/box breach when every answer stayed inside
  budget; the load's own --max-min check is untouched. (fold_decode's decode_samples - what the label reads -
  is pinned by FoldDecodeTest; the label lives in the card-only wiring.)
* LOW-3 (--decode-reps accepted 0/negative) - FIXED at 2193a2c450: main() rejects `--decode-reps < 1` with a
  SystemExit (run_batch.py:1007-1010), closing both halves (0 sent ONE answer - run_arms' gate is
  `decode_reps > 1`, arms.py:367 - while estimate() multiplied by 0; a negative made the arm term negative).
  Pinned by test_decode_reps_below_one_is_rejected (0 and -1 both raise through rb.main --dry-run).
* INFO-1 / INFO-2 - recorded no-change at cd6575be48/b6f85cea2f, correctly (the card wiring's first witness is
  the card run, per the plan's "unit tests for the planner (no card)"; row_switches is the whole table's set,
  consistent with the plan's rule). No change was the right answer to either.

## New findings

None of any severity. Two observations, neither a defect:

* INFO (display nuance): the decode cell's spread suffix (table.py:163-167) iterates `(off, on)` and breaks at
  the FIRST side with >1 sample, so with both arms repped (the normal case) the suffix shows the OFF arm's
  spread beside an "off->on (delta%)" cell; the ON arm's spread is not shown. The graded figures are right
  regardless (off/on decode_tps are each that arm's median, the delta is correct), and both arms run the same
  decode_reps under the same conditions, so the two spreads are comparable. A reader could mis-take the
  suffix as covering both arms or the on arm. Display only; no action owed (recorded for completeness, in the
  spirit of the prior round's wording observations).
* INFO (residual, mechanism of the prior INFO-1): the decode arm's consecutive runs differ only in the run
  digit ("...rep R run 0" vs "...run 1"), sharing a ~8-12-token prefix before the nonce diverges. Whether run
  1+ is a cache hit therefore depends on the engine's KV-reuse granularity exceeding that prefix (typical
  chunk/block sizes do; the read arm's per-rep nonces diverge even earlier, at the rep digit). The on-card
  '0 reused' witness (below, item 1) is the check - reused_check fails the load if any non-resumed request
  shows reuse - so this is self-defending on the card, not a fixable-off-card defect.

## The brief's checklist - checked, no finding

* Correctness: see the three fixes above; the fix commits are exactly what FIX-REPORT says. fold_decode's
  anchor (run 0's sha), the exactness compare (port_figure feeds arms.exactness the raw base_fig/on_fig, NOT
  the off/on output dicts, run_batch.py:894-895, so the added decode_samples key cannot disturb it), the
  resumed arm's single legitimate nonzero (arms.py:300-318: turn 1 fresh, turn 2 reuses - the one allowed),
  _interleaved's per-instance env copies (Load.__init__ dict-copies env/config/ports, ports.py:374-381, so no
  aliasing between baseline and baseline-2), and baseline_for's predecessor pairing all check out.
* Feature OFF unchanged: re-ran scratch/check-schedule-identity.py at THIS HEAD - 22 cases (mangonel/mortar,
  default + every single-row --only/--except) name/kind/env/ports/config-identical pre-fix vs post-fix, "ALL
  IDENTICAL" (scratch/r3-identity.txt); the only deltas are the documented baseline NOTE text and the
  deliberate step-0 p40 rows. --interleave off returns the schedule as built (ports.py:519-521 `if interleave:`
  guards _interleaved); --decode-reps 1 runs the decode arm once (arms.py:367 gate). The report's schedule
  dumps match live output exactly - I re-ran them: mortar plain (10 loads), mortar --interleave (15 loads,
  baseline..baseline-6 + pon/sfx-skip then the three cross/), mortar --only sfx-skip (4 loads, the two env
  keys), mangonel --interleave (8 loads), p40 plain (3 loads, the corrected dump line), p40 --interleave
  (4 loads), p40 --except sm61-table (2 loads, SM61_DEFAULTS unset).
* Locks/threads/stdout: the diff adds no lock and no thread (chats2's threads are pre-existing,
  arms.py:283-300); the new prints are sequential single lines in main()/schedule_text; reused_note only
  appends to the per-load rec["notes"] (single-threaded within run_load). No nested acquire of a non-reentrant
  lock (the batch's pre-existing lock is untouched - no new acquire/creation in the diff).
* Generated file: serve/qfn_engine.py is NOT in the diff (`git diff --name-only 46cd633e..HEAD`: the five
  bench files + the three reports only); engines/ and the generator are untouched - the report's "the
  generator was not needed" is correct.
* Tests really exercise the change: the plan's one module, run once CPU-only -
  /opt/llm/saguaro/.venv/bin/python bench/card-1310/test_card1310.py - "Ran 62 tests ... OK", matching the
  fix commits' counts (60 after bug 3, +1 LOW-1, +0 LOW-2, +1 LOW-3 = 62). The new classes pin every new pure
  decision (OutOfScopeTest x4 incl. the real table, FoldDecodeTest x3, InterleaveTest x4 incl. baseline_for
  and the table cell, FreshPromptTest x3, ReusedAssertTest x3 incl. the LOW-1 note) and the three hosts'
  --dry-run runs main() end to end off-card (test_protocol_steps_{mangonel,mortar,p40}, rc 0). No test reaches
  a port, a card or a real socket; temp files stay under the git-ignored scratch/ (the house _scratch_root
  rule) - confirmed by the run's output paths.
* No paths outside the repo, no secrets: the diff adds no absolute path (scan of added lines clean; the
  /tmp and /opt strings are pre-existing card-protocol text, unchanged - e.g. the dry-run's "no /tmp written"
  at run_batch.py:1109 is pre-existing); no key material (the key stays read-into-a-variable, never printed -
  pinned by test_read_key).
* p40 rows byte-for-byte the manager's: the two sm61 rows diff identical against ref/card-1310-current/ports.py
  (scratch/r3-cur-sm61.txt == scratch/r3-ref-sm61.txt), and ref/card-1310-current/ports.py.orig-p40 is
  byte-identical to the pre-rows bench file (`git show 46cd633e:bench/card-1310/ports.py`), so the rows are
  the only delta.
* Commits: one per step, named paths only (`git show --stat` on each of the four fix commits + the two report
  commits), no Co-Authored-By / Claude-Session / Assisted-by trailers or subjects (checked across the range);
  the worktree is clean and scratch/ is git-ignored.

## The GPU/card tests left to the manager (none was run here; no GPU build owed)

No engine, server or GPU code changed anywhere in the range, so no build or engine unit-test obligation rides
with it. The card witnesses the fixes owe (REPORT-card-runner-fixes2.md:161-175, FIX-REPORT.md:52-73):

1. Bug 1: a read arm with --reps 2 or more on any box - every rep's engine-log slice must show "= 0 reused"
   on every request but the resumed arm's turn 2, and rep 2's read must no longer read 20-40K tok/s; also
   check record.json's reused_per_rep is NON-EMPTY for each rep (an empty list now also carries LOW-1's note
   in the record's notes) - this is also the witness for the decode-run nonce-prefix INFO above.
2. Bug 2: a mortar run with --only on a subset - no load's test config may carry a switch outside the
   selection (the GFX12_DEFAULTS=0 witness: the loads' config.json env). Note the current table has no row
   whose switch is another row's cross partner, so the leak path only fires on a table like the manager's
   runtime one (REPORT open question 5) - re-run the fixed planner against that table before the next batch.
3. Bug 3: --decode-reps 3 on the unlocked P40 - the decode cell's median and spread, the samples in the record
   (and LOW-2's SUM-labelled budget note if the arm goes over); --interleave on the card - the baseline
   instances are real server starts (one record.json each under out/loads/, each re-running the figure arms -
   the interleave's real cost is a full load per baseline, not only a server start) and each on-load's figure
   pairs with the baseline beside it.
4. The p40 rows' own A/B (sm61-table, sm61-expert-grp) - HELD until the manager decides MEDIUM-1's companion
   shape: with the flat companion as kept, neither the full schedule nor --except sm61-table puts
   SAGUARO_SM61_DEFAULTS=1 on expert-grp's arms (companions() drops it, ports.py:361-367); with both rows in
   scope --except sm61-table (or a table change) is owed regardless.
5. Open question 2 (REPORT:196-197): HOSTS["p40"]["grade_1310"] still says "NOTHING ... skip it for this
   batch" while the two p40 rows schedule three loads on p40 - kept byte-for-byte as the manager's copy has
   it; the manager may want it updated before the p40 run.

## How this review was carried out

Read the full range diff and each fix commit's own diff; re-derived every claim independently and live: ran
the plan's test module once CPU-only (62 OK), re-ran scratch/check-schedule-identity.py at this HEAD (22 cases
ALL IDENTICAL), re-ran all of the report's schedule dumps against the live CLI (mortar plain/--interleave/
--only sfx-skip, mangonel --interleave, p40 plain/--interleave/--except sm61-table), confirmed the engine's
log line (generate.cpp:29068) against REUSED_LINE, the p40 rows' byte-equality with the manager's copy
(cmp), companions()' host-key lookup and the flat companion's drop, Load's env copy (no aliasing in
_interleaved), the estimate's xN and the dry-run prints, the commit list/trailers and the diff's file set.
Nothing outside the worktree was read, listed or written; no GPU, engine, server or nvidia-smi was touched;
no sub-agents; no questions asked; relative paths only; no cd, no git stash; REVIEW-RESULT.md the only file
written (committed below); scratch artifacts left in place as evidence (scratch/r3-*).