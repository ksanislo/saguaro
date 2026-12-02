# Review - I3 the keep-off solo pause word vs the server's continued-read promise

MERGE-WITH-NITS

Reviewed `git diff d3353fec8..HEAD` (serve/server.py, serve/test_priority.py, src/ik2/ik2_main.cu,
CHANGELOG.md, REPORT) against PLAN-i3-ik2-pause-word.md / REPORT-i3-ik2-pause-word.md, at HEAD 7f2e90545.
CPU only: the plan's module run twice (see "Runs"); no GPU tool, no engine, no nvidia-smi; nothing touched
outside this worktree.

## What is right (checked, file:line at HEAD)

- The rule is correct and minimal: serve/server.py:1747-1748, solo ik2 with no `keepread` now takes
  `keeps_stopped_read = not self.can_pause` - `stop pause` (keep OFF) -> False, bare `stop` (pre-G9) ->
  P125l's True. The engine really is the pair-shape the rule reads: solo READY is
  `"READY %d stop pause%s\n"` with `keepread` behind `keep_n > 0 && (!drafter || draft_snap_on())`
  (src/ik2/ik2_main.cu:13976-13978, draft_snap_on() :10536-10539), and the keep-off cancelled read takes
  the rewind/reset branch ("nothing is kept there ... the cache rewinds", :14911-14934). Every cite
  re-anchored by 3b66fc19e verifies at HEAD (13972-13975, 14820-14822, 14842-14844, 14860-14866,
  14911-14934, 15161-15170).
- Feature OFF / old shapes unchanged: `keepread`-said skips the block (serve/server.py:1702-1706); multi
  skipped (:1747); the base `pause` rule (:1691) and the hy4 (:1765-1766) / mm3 (:1705-1706) fallbacks are
  untouched; a bare-stop line gets `not can_pause` = True, exactly P125l's old value. The only value that
  changes is solo-ik2-`stop pause`-without-keepread - the buggy shape - True -> False.
- Consequence in the gate: the read step-aside needs keeps_stopped_read for solo
  (serve/server.py:6553-6558), so such reads now run to their end; the ANSWER cut needs only can_pause
  (:6600-6607, :6610-6619), so fair slices/R122 still pause answers over the PAUSE wire - matching the
  engine keeping answers at the token written (:15161-15170). No lock or thread changes: the assignment is
  in `__init__` before the stdout pump starts (:1768-1769), no new lock acquire anywhere in the diff; the
  changed behaviour only suppresses the "prompt read paused" print for those reads, print paths unchanged.
- Generated file rule honoured: serve/qfn_engine.py untouched and correctly not regenerated - its source is
  engines/qfn/serve/server.py (tools/saguaro/extract_qfn_engine.py:9), whose grep shows only the unrelated
  QFN slot_keepread (:1373-1376), no ik2 rule to mirror.
- Engine diff is comment-only (all +/- lines are `//`); the pinned format strings are byte-identical at
  :13976-13978, and test_the_three_engines_print_the_word_the_driver_reads (serve/test_priority.py:1533)
  pins those strings against the new rule - engine says what the driver now reads.
- Tests really exercise the change: TheReadKeepDriver.start spawns a real StrataEngine over a scripted
  READY (serve/test_priority.py:1483-1491), so :1573 (moved: solo `stop pause` -> can_pause yes,
  keeps_stopped_read NO; multi stands) and :1597 (word matrix True/True/False) drive the real parse code;
  either flip of :1748 fails them. ReadsPreempt:1058 drives the real Service preemption with the
  Ik2KeepOffRead fake (:322) holding exactly the config :1748 produces (pinned by the pair), asserting the
  read runs through (one pass, resumed_from empty, no read-pause line) while the answer pauses once. This
  matches the report's mutation claim (old rule fails exactly the two word pins).
- No secrets, no paths outside the repo in the diff (the tests' tempfile.mkdtemp helper predates it);
  CHANGELOG row and REPORT consistent with the diff.

## Findings

1. MINOR (residual, not introduced here): the SAGUARO_FAIR_READ_S timer path cuts a prompt read on
   can_pause alone - serve/server.py:6527-6536 has no keeps_stopped_read test - so a keep-off solo ik2
   with that env on still gets a read PAUSE that lands on the rewind branch. Off by default
   (fair_read_seconds, :848) and the same already held for maya-metal, so no regression; but REPORT's open
   question 3 should widen: the read-pause sites (6527 too, not just :1691) read the pause word where the
   keep may be off.
2. NIT (test hygiene, predates the diff): five test classes are defined BELOW the
   `if __name__ == "__main__": unittest.main()` guard (serve/test_priority.py:2513 vs :2517, :2576, :2613,
   :2648; same shape at the base commit), so `python -m serve.test_priority` silently runs 92 of 97 -
   PicturesNotStreamed, StopReachesTheEngine, ClosingTheOtherWrappersClosesTheirRun x2, IdleGraceDefault
   never execute that way. The report's "97 OK" is only reproducible via
   `python -m unittest serve.test_priority` (verified below). Worth a housekeeping move of the guard to
   the file's end; no test in this diff lives below it.
3. INFO: scratch/ still holds pre-existing leftovers (card-test-lost-read.sh, i3-commit3.txt; ignored by
   .gitignore:21). The report's "no leftovers" covers only the mutation check, which is true (git status
   clean); harmless otherwise.

## Runs (this review, venv python, one module at a time, CPU only)

- `python -m serve.test_priority` -> Ran 92, OK (the guard quirk, finding 2).
- `python -m unittest serve.test_priority` -> **Ran 97 OK** at final HEAD 7f2e90545 (matches the report's
  97 = 95 baseline + 2 new).
- No build run: the engine change is comment-only, the serve change pure Python; no ik2 CPU binary or GPU
  tool touched.

## GPU / card checks left to the manager (the report's reshaped card rows, unchanged by this review)

- keep-OFF solo ik2 (SAGUARO_IK2_KEEP=0 / KV-streaming / KV-Q4 / drafter without SAGUARO_IK2_DRAFT_SNAP):
  a LOW solo read NEVER cut (no "prompt read paused", PP reuse never drops mid-request); a waiting NORMAL
  goes first by the ANSWER's pause and the answer resumes at its token.
- keep-ON solo (default keep_n=4): old row unchanged - cut read pauses at its chunk boundary, continues
  with "prompt read continued: K of N reused", K > 0.
- --parallel: PAUSE cuts stay (reader keeps at its last finished pass); plain STOP still resets.
- One row on an OLD pre-G9 binary (bare `READY <ctx> stop`): P125l's cut-and-keep fallback still behaves.
- If SAGUARO_FAIR_READ_S is enabled anywhere in the fleet, finding 1 belongs in that row.
