# REPORT-card-runner-fixes2.md - the three bugs in bench/card-1310/run_batch.py, fixed off-card

PLAN-card-runner-fixes2.md, carried out step by step.  Base: card-prep-1310 (the runner, commit 46cd633e59);
./ref/card-1310-current/ is the copy the manager ran (the p40 rows added in ports.py - kept, step 0 below).
Everything here is CPU-only: no card, no engine, no server, no nvidia-smi, no /tmp write outside the
worktree's scratch/; the GPU/card work the fixes owe is listed at the end for the manager.

Commits, in order (each step's own commit, named paths only):

    70236f4cec  card-runner-fixes2: bench/card-1310 - the p40 rows from the manager's copy, kept
    4ec1a26d23  card-runner-fixes2: bug 1 - every rep sends a fresh nonced prompt, and the engine log's
                '0 reused' is asserted
    d8ce9e1730  card-runner-fixes2: bug 2 - --only/--except: out-of-scope switches stay unset in every load
    3573b66d9f  card-runner-fixes2: bug 3 - --decode-reps (the median and the spread) and --interleave
                (A B A B)
    (this report: the fifth)

## Step 0 - the p40 rows, kept (70236f4cec)

The plan's base clause: ref/card-1310-current/ is the copy the manager ran, with the p40 rows added in
ports.py - keep them.  The two overnight 12-15 rows (sm61-table: SAGUARO_SM61_DEFAULTS, and
sm61-expert-grp: SAGUARO_SM61_EXPERT_GRP with the SAGUARO_SM61_DEFAULTS=1 companion) went into
bench/card-1310/ports.py byte-for-byte as the manager has them (the ref copy's ports.py.orig-p40 is
byte-identical to the pre-rows bench file, so the rows are the only delta), ahead of the nine 1.3.10 rows.
The two test pins the rows move were updated (test_1310_table_shape: the eleven-row names set, the p40
hosts, the companion; test_demo_shows_the_plan_case: p40's scope is the two rows, not the empty list).
HOSTS["p40"]["grade_1310"]'s "NOTHING ... skip it for this batch" text is kept as the manager's copy has
it - the rows contradict it (open question 2).

## Bug 1 - the reads (4ec1a26d23)

The 12-14/15 runs' figure: with --reps > 1 a read arm's rep 2+ re-sent rep 1's saved conversation (the
server's KV prefix / conversation cache matched the identical prompt) and measured the cache at 20-40K
tok/s "reads".

* arms.py: `rep_prompts(prompts, rep, run)` deep-copies the batch's prompts with a unique nonce line at
  the VERY START of every prompt's first message (`card1310-nonce rep R run N`), so nothing the engine
  kept can match it.  The nonce is a function of the rep (and the decode arm's run) alone - NEVER of the
  load - so the same rep of another load sends the SAME prompt and the exactness compare across a port's
  off and on arms stays valid.  `run_arms` takes the rep and sends the nonced prompts.
* arms.py: `REUSED_LINE` / `reused_counts` parse the engine's own per-request line ("saguaro serve:
  prompt N tokens = R reused ...", engines/qfn/src/program/generate.cpp:29068), and `reused_check` is the
  assertion: every request of a rep must show 0 reused - the resumed arm's turn 2, the request that
  MEASURES the reuse, is the one allowed nonzero.
* run_batch.py `run_load`: the context guard counts the prompts actually sent (the rep-0 nonces on them,
  in their longest form); each rep marks the engine log before it runs, reads its own slice after, records
  the counts in the record (`reused_per_rep`) and asserts them - a violation raises, so the load is a
  FAIL-LOAD (the plan's gap-2 machinery: the port is graded FAIL-LOAD, the batch goes on) rather than
  reporting cache hits as reads.

## Bug 2 - --only/--except (d8ce9e1730)

The mortar run's leak: GFX12_DEFAULTS=0 written into every load for a row outside the selection.  The
planner's one path that wrote a switch outside the selection was the cross partner's off value:
`base_env.setdefault(cross["switch"], off)` fired for every in-scope crossed row, partner or not - so a
partner that IS a row's switch got its off value written even when that row was filtered out by
--only/--except.

ports.loads() now computes the table's own switch set (`row_switches`) and writes a cross partner's off
value only when the partner is NO row's switch (sfx-skip's and grid-pad's SAGUARO_MTP_DRAFT_PASSES,
q8-onecopy's SAGUARO_DENSE_MMQ - the pin keeps the cross's (0,x) arm clean, and both are no row anywhere).
When the partner IS a row, that row's own scope decides: in scope, its off value is already written by
the switch loop; outside the selection, UNSET - the plan's rule ("out-of-scope switches stay unset").
The pon/ and cross/ arms still set the partner ON: that is the arm's own definition, not an off value.
The module and loads() docstrings and the baseline's note say the rule.

The current table has no row whose switch is another row's cross partner, so the leak path only fires on
a table like the manager's runtime one (the 12-15 rows or a row added at runtime - the gfx12-defaults
branch's own A/B ran with SAGUARO_GFX12_DEFAULTS=0 as the off arm); OutOfScopeTest pins the rule with
test rows, and on the real table --only/--except keep their shape (the selection dump below).

## Bug 3 - the decode noise (3573b66d9f)

One 512-token answer per arm is +-47 % on an unlocked card (the P40's two clock states moved an unchanged
binary's decode that much).

* `--decode-reps N` (default 3, run_batch): the decode arm answers N times per run, each a fresh nonced
  prompt (the run index is on the nonce, so run 2+ is not a cache hit either - bug 1's mechanism covers
  this too).  arms.`fold_decode` folds the n records into ONE: the MEDIAN decode_tps becomes the figure
  the row grades, and `decode_samples`, `decode_median`, `decode_min`, `decode_max`, `decode_spread_pct`
  and `decode_reps` ride with it; run 0's answer keeps its sha (the exactness compare's anchor - every
  load's run 0 sends the same prompt).  port_figure carries the samples into the off/on arms and
  table.row's decode cell says "[decode median of N, spread lo-hi]".  The dry run's estimate counts the
  decode arm's N answers (p40's arms estimate: ~120 s -> ~160 s).
* `--interleave` (run_batch, ports.loads, ports.py's CLI and schedule_text): the schedule re-orders A B
  A B - every on-load (on/ and pon/) bracketed by its own baseline instance (baseline, baseline-2, ... -
  distinct loads, one server start each: the interleave's cost), the cross/ and config/ loads following in
  the planner's order.  A schedule with one baseline or fewer than two on-loads is already A B and comes
  back unchanged.  The figures pair each on-load with the baseline beside it (`run_batch.baseline_for`:
  the load right before it when it is a baseline, the schedule's first baseline otherwise), so a clock
  drift lands on both arms of an A/B alike.  The knob is recorded in results.json and the dry run prints
  the interleave note.

## Files changed

    bench/card-1310/ports.py        the p40 rows; the partner-off rule (bug 2); loads(interleave=),
                                    _interleaved, schedule_text, the CLI's --interleave, the docstrings
    bench/card-1310/arms.py         rep_prompts, REUSED_LINE/reused_counts/reused_check, run_arms(rep=,
                                    decode_reps=), fold_decode, the docstring's bug note
    bench/card-1310/run_batch.py    run_load's nonce/reused wiring, --decode-reps, --interleave,
                                    baseline_for, port_figure's samples, estimate's decode reps, the
                                    docstring's three-bug note, the dry-run prints
    bench/card-1310/table.py        the decode cell's median-and-spread suffix
    bench/card-1310/test_card1310.py  the pins updated (eleven rows, p40's scope) and the new tests
                                    (OutOfScopeTest, FoldDecodeTest, InterleaveTest, FreshPromptTest,
                                    ReusedAssertTest)

serve/qfn_engine.py was NOT touched (the fixes are runner-side; the generator was not needed).

## Tests run and their results (off-card, one at a time)

    /opt/llm/saguaro/.venv/bin/python bench/card-1310/test_card1310.py

after each step (the plan names this module - the planner's unit tests, no card):

    baseline (card-prep-1310):   Ran 44 tests - OK
    step 0 (the p40 rows):       Ran 44 tests - OK   (the two pins updated, no new tests)
    step 1 (bug 1):              Ran 49 tests - OK   (+FreshPromptTest x3, +ReusedAssertTest x2)
    step 2 (bug 2):              Ran 53 tests - OK   (+OutOfScopeTest x4)
    step 3 (bug 3):              Ran 60 tests - OK   (+FoldDecodeTest x3, +InterleaveTest x4)

Every run OK; the last run's 60 include the three hosts' --dry-run protocol prints (they exercise
run_batch.main end to end, off-card) and the new pins.  No other test module was run (the plan names
none; the changes are bench/card-1310-only and nothing outside it imports them).

## Schedule dumps, before and after

The full dumps are under scratch/card-runner-fixes2/ (schedule-before-*, schedule-before-p40rows-*,
schedule-after-*, selection-*); the shapes:

**mortar, plain schedule** - before (base and the manager's copy alike) and after: the same ten loads
(the fix changes no env on the full table - the partners are no rows):

    baseline  on/q8-onecopy  on/sfx-skip  on/grid-pad  on/cache-root-run  on/arena-prefault
    cross/q8-onecopy  pon/sfx-skip  cross/sfx-skip  cross/grid-pad

**mortar, --only sfx-skip** - before and after: the same four loads, the same two env keys
(SAGUARO_SFX_SKIP + the MTP_DRAFT_PASSES pin - no row); only the baseline's note text changed:

    baseline {SFX_SKIP=0, MTP_DRAFT_PASSES=0}   on/sfx-skip   pon/sfx-skip   cross/sfx-skip

**mortar, --interleave (after)** - fifteen loads, every on-load bracketed:

    baseline  on/q8-onecopy  baseline-2  on/sfx-skip  baseline-3  on/grid-pad  baseline-4
    on/cache-root-run  baseline-5  on/arena-prefault  baseline-6  pon/sfx-skip
    cross/q8-onecopy  cross/sfx-skip  cross/grid-pad

**mangonel, --interleave (after)** - eight loads:

    baseline  on/sfx-skip  baseline-2  on/cache-root-run  baseline-3  pon/sfx-skip
    cross/sfx-skip  config/engram-table

**p40** - before (the base): the empty baseline (one load, nothing set - the box graded no port);
after (the manager's rows kept): three loads -

    baseline {SM61_DEFAULTS=0, SM61_EXPERT_GRP=0}  on/sm61-table {SM61_DEFAULTS=1, SM61_EXPERT_GRP=0}
    on/sm61-expert-grp {SM61_DEFAULTS=0, SM61_EXPERT_GRP=1}

and with --interleave: baseline, on/sm61-table, baseline-2, on/sm61-expert-grp.

## The card work owed (the manager's - none of it was run here)

No engine, server or GPU code changed, so no build or unit-test obligation rides with the fixes; the
fixes themselves need card time to witness:

1. bug 1: a read arm with --reps 2 or more on any box - every rep's engine-log slice must show
   "= 0 reused" on every request but the resumed arm's turn 2 (the record's reused_per_rep carries the
   counts), and rep 2's read must no longer read 20-40K tok/s.
2. bug 2: a mortar run with --only on a subset - no load's test config may carry a switch outside the
   selection (the GFX12_DEFAULTS=0 witness: check the loads' config.json env).
3. bug 3: --decode-reps 3 on the unlocked P40 - the decode cell's median and spread, and the samples in
   the record; --interleave on the card - the baseline instances are real server starts (one record.json
   each under out/loads/) and each on-load's figure pairs with the baseline beside it.
4. the p40 rows' own A/B (sm61-table, sm61-expert-grp) is the manager's overnight obligation, unchanged
   by this run - except for open question 1 below, which decides what its baseline actually carries.

## Open questions

1. The p40 table's companion collision (pre-existing in the manager's copy - the ref dump shows the same;
   CORRECTED per REVIEW-RESULT.md MEDIUM-1 - the first version of this paragraph misdescribed the mechanism
   and offered a remedy that does not work): sm61-expert-grp's companion is the FLAT block
   {"SAGUARO_SM61_DEFAULTS": "1"} (ports.py, meant to stand on BOTH its arms), but companions() reads a
   companion as a HOST-KEYED block (`(p.get("companion") or {}).get(host)`), so the flat block is silently
   DROPPED - it never enters the baseline's env, and there is nothing for the switch loop to write over.
   Verified live: the p40 loads carry SAGUARO_SM61_DEFAULTS=0 on expert-grp's arms from sm61-table's off
   value alone (the dump above), and with --except sm61-table the schedule is baseline {SM61_EXPERT_GRP=0}
   / on/sm61-expert-grp {SM61_EXPERT_GRP=1} - SAGUARO_SM61_DEFAULTS simply UNSET, so "the companion
   stands" is false either way.  The row's note ("issue #16 v2 ... on top of the sm_61 table") would go
   unhonoured, silently - the same class of wrong measurement the three bugs in this plan exist to kill.
   The remedy is the manager's decision on the companion's SHAPE: host-key the row's companion
   ({"p40": {...}}) or teach companions() the flat block - and note that with BOTH rows in scope the switch
   loop still writes sm61-table's off over a host-keyed companion, so --except sm61-table (or a table
   change) is owed regardless.  Not touched here: the rows are kept byte-for-byte as the manager has them,
   companions() is pre-existing and unchanged, and test_1310_table_shape pins the row's data only - once the
   shape is decided, a pin that the p40 loads carry the companion is the regression test owed.
2. HOSTS["p40"]["grade_1310"] still reads "NOTHING: ... skip it for this batch" - kept byte-for-byte from
   the manager's copy, now contradicted by the two p40 rows.  The manager may want the text updated.
3. reused_check allows up to ONE nonzero reused count when the resumed arm is in scope (turn 2 measures
   the reuse).  A stricter per-request mapping would need the engine log's lines correlated with the
   requests - rotation and the chats2 pair's concurrency scramble the order - so the check counts rather
   than maps.  A rep whose resumed turn 2 legitimately reused 0 AND another request reused once would
   pass the check; the nonce makes that shape unlikely, and reused_per_rep carries the raw counts.
4. The folded decode record's wall_s is the SUM of its N answers, and --max-arm-s (one request's budget,
   default 300 s) is checked against that sum - on a slow card the OVER BUDGET note can fire on the
   folded arm though every individual answer stayed inside budget.  The load's own budget check
   (--max-min) uses the load's wall, which includes everything either way.
5. Bug 2's witness lives in OutOfScopeTest's test rows, not the real table: no current row's switch is
   another row's cross partner, so the GFX12_DEFAULTS leak path only fires on a table like the
   manager's runtime one.  If the manager's 12-15 ports.py carried rows beyond the two kept here, the
   fixed planner should be re-run against that table before the next card batch.
6. EST_ARM_S (the dry run's per-arm seconds) is still an assumption from docs/BENCHMARKS.md's card rows;
   the decode arm's is now counted x--decode-reps, but a 512-token answer on a P40 is minutes, not the
   20 s assumed - the estimate's OVER-BUDGET words name --arms as the scope.