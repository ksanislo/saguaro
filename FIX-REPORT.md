# FIX-REPORT.md - REVIEW-RESULT.md's findings, dispositioned (card-runner-fixes2, re-review round)

Review: REVIEW-RESULT.md (a51e116379) - re-review of the full range 46cd633e..HEAD, verdict MERGE:
"the one FIX-FIRST blocker (the prior review's MEDIUM-1) is corrected and verified live; the three LOW
nits are fixed with pins; no new finding of any severity stands against the code... No change is
required before merge."  Its "New findings" section is empty; the only items are two INFO observations,
each explicitly dispositioned by the reviewer ("No action" / "Carried as-is").  This report records the
disposition of every finding and observation; there was nothing to fix in code this round, so no code
commit is owed.  Everything below was checked inside the worktree, CPU-only: the re-review's two
observations were re-verified against the code at this HEAD and the plan's one test module
(bench/card-1310/test_card1310.py) was run once - "Ran 62 tests ... OK".  No GPU, engine, server or
nvidia-smi was touched; no GPU build is owed (no engine/server/GPU code changed anywhere in the range).

## FIX-FIRST findings - NONE

The re-review found no FIX-FIRST finding (the prior round's single FIX-FIRST blocker, MEDIUM-1, was
fixed at 055977e916 and the re-review verified it live).  No code or report change is owed.

## The prior round's findings - all closed by the four fix commits, re-verified by the re-review

* MEDIUM-1 (report's open question 1, the p40 companion collision): FIXED at 055977e916; the re-review
  re-verified every claim live (companions() host-keys the companion so sm61-expert-grp's flat
  companion is dropped, --except sm61-table leaves SAGUARO_SM61_DEFAULTS unset, the dump line complete).
  The manager's shape decision (host-key the row, or teach companions() the flat block) and the
  regression pin owed once decided remain open items for the manager (REPORT:190-195).
* LOW-1 (reused_check passed vacuously on an empty/unparseable slice): FIXED at 51b9ba83d2
  (arms.reused_note + run_load wiring + pin).
* LOW-2 (folded decode arm's summed wall vs one-request budget): FIXED at f8adfc2daa (SUM-labelled
  OVER BUDGET note).
* LOW-3 (--decode-reps accepted 0/negative): FIXED at 2193a2c450 (SystemExit below 1 + pin).
* INFO-1 / INFO-2: recorded as no-change at cd6575be48; the re-review confirms both dispositions.

## The re-review's two INFO observations - both NO CHANGE, per the reviewer's own disposition

1. INFO (wording): _interleaved (ports.py:524-544) puts a baseline BEFORE each on-load, so the last
   on-load has no baseline after it and "bracketed" is really "preceded".  NO CHANGE: the reviewer's
   verdict is "No action" - the pairing that matters is baseline_for (run_batch.py:932-946), which takes
   the load right BEFORE an on-load, consistent with the placement, and InterleaveTest pins "an on-load's
   predecessor is a baseline" (test_card1310.py:654-668).  I re-verified both claims against the code at
   this HEAD: _interleaved appends (baseline, on) pairs only (ports.py:539-542), and the word "bracketed"
   lives in user-facing help text and docstrings (ports.py:99,421,526,577; run_batch.py:72,933,936,974,
   1079) and in test names/comments (test_card1310.py:30,651,660,678,684); renaming it across all three
   files - including the pins' own vocabulary - for a word the reviewer judged not a defect would churn
   the tree the MERGE verdict covers with no behavioral change.  Left as the reviewer left it.
2. INFO (residual, already open): open question 3 (REPORT:198-202) - reused_check counts rather than
   maps, so a rep whose resumed turn 2 legitimately reused 0 AND another request reused once would pass.
   NO CHANGE: the reviewer carries it as-is - the nonce makes that shape unlikely and reused_per_rep
   carries the raw counts; it is not fixable without engine-log request correlation (rotation and the
   chats2 concurrency scramble the order).  Already documented in the report's open questions; nothing
   further to record.

## The GPU/card tests left to the manager (none was run here; no GPU build owed)

The re-review's list (REVIEW-RESULT.md:130-151), unchanged by this round:

1. Bug 1: a read arm with --reps 2 or more on any box - every rep's engine-log slice must show
   "= 0 reused" on every request but the resumed arm's turn 2, and rep 2's read must no longer read
   20-40K tok/s; also check record.json's reused_per_rep is NON-EMPTY for each rep (an empty list now
   also carries LOW-1's note in the record's notes).
2. Bug 2: a mortar run with --only on a subset - no load's test config may carry a switch outside the
   selection (the GFX12_DEFAULTS=0 witness: the loads' config.json env).
3. Bug 3: --decode-reps 3 on the unlocked P40 - the decode cell's median and spread, the samples in the
   record (and LOW-2's SUM-labelled budget note if the arm goes over); --interleave on the card - the
   baseline instances are real server starts (one record.json each under out/loads/) and each on-load's
   figure pairs with the baseline beside it.
4. The p40 rows' own A/B (sm61-table, sm61-expert-grp) - HELD until the manager decides MEDIUM-1's
   companion shape: with the flat companion as kept, neither the full schedule nor --except sm61-table
   puts SAGUARO_SM61_DEFAULTS=1 on expert-grp's arms (the companion is dropped by companions(),
   ports.py:361-367); and with both rows in scope --except sm61-table (or a table change) is owed
   regardless.
5. Open question 2 (REPORT:196-197): HOSTS["p40"]["grade_1310"] still says "NOTHING ... skip it for
   this batch" while the two p40 rows schedule three loads on p40 - kept byte-for-byte as the manager's
   copy has it; the manager may want it updated before the p40 run.

## Verification this round

* Test module (the plan's, CPU-only, once at this HEAD): "Ran 62 tests ... OK" - matching the
  re-review's count.
* Observation 1's mechanism re-checked in the code (ports.py:539-542 pairs baseline-before-on; no
  trailing baseline; baseline_for pairs on the predecessor, run_batch.py:932-946).
* No code, schedule or generated file changed this round; serve/qfn_engine.py remains untouched across
  the range.  No paths outside the worktree read, listed or written; scratch/ (git-ignored) holds the
  verification output.

## Commits (this round)

    (this report: the only commit - the re-review owed no code change)