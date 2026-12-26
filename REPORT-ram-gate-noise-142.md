# REPORT-ram-gate-noise-142 - the gate's memory check must not fail on noise, and must still catch a slow leak

Step 1 (analysis, scratch/step1_series_analysis.py - scratch/ is gitignored, so nothing to commit): block-resampling
the level series of ref/series.txt (678 answers, +-0.5 GiB swing, blocks of 100, seed 142), the slope rule's
false-fail rate and what a leak of L MB an answer looks like (P(slope rule fails), 200 resamples per cell):

| answers | false-fail at the 2 MB limit | L seen for sure (P>=95%) | P(4 MB) | P(20 MB) |
|---------|------------------------------|--------------------------|---------|----------|
| 300     | 11.9% (239/2000)             | 6.0 MB                   | 81%     | 100%     |
| 600     | 0.5% (10/2000)               | 4.0 MB                   | 96%     | 100%     |
| 1000    | 0% (0/2000)                  | 3.0 MB                   | 100%    | 100%     |

The failed build's own series reproduces at +4.75 MB an answer; 20 MB fails at any length. SLOPE_MIN_ANSWERS = 600:
the least length where the slope rule rarely false-fails and sees the 4 MB slow leak for sure.

Step 2 (commit 024e716c60, tools/ram_growth.py): `run` - when only the slope rule failed and the level holds, and
the slope is not over EXTEND_SLOPE_MB = 10 (a real leak fails at once), it goes on to EXTEND_ANSWERS = 1000 answers
on the same server (the plan's tail, run_load's new `start`) and that verdict counts; both figures printed; a dead
server or a missing ledger stays a FAIL. `judge`/`evaluate` - says how many answers it had; below 600 a slope verdict
is refused: NOT-RUN with the reason, never PASS (a level FAIL still fails - the level rule reads no slope).

Step 3 (commit b944569eec, tools/test_ram_growth.py): both series as fixtures (the 300-answer run gets no slope
verdict, the 678-answer level run passes); 20 MB and 4 MB an answer over 1000 answers FAIL; level noise passes;
the carry-on, the 10 MB instant fail and a server dying mid-carry-on tested through `run`. release_gate.py's time
limit: the step script has no wall-clock limit and neither has ssh_run; the run's own limits are per request
(--timeout 1800 s) and the model load's (--wait-s) - the longer run multiplies answers, not limits; nothing to
raise, pinned by a new test. Docstrings and RELEASE-CHECKS step 9 say so.

Tests run: tools/test_ram_growth.py only (the plan's), after each step: 21 OK (step 2), 31 OK (step 3, after one
assertion fixed - the FAIL line prints the slope without its sign). No HIP or CUDA check: the
branch changes Python and docs only (no HIP part). GPU tests left to the manager: the ram-growth step itself on a
card host (engine + model), and hip_syntax_check.py's full sweep (integration runs it once).

Open questions: the gate step still defaults to 300 answers and PASSes there when the slope holds - a 4 MB leak
hides 19% of the time at 300 (caught only when the slope shows over 2 MB, then rejudged at 1000); --ram-answers
600+ would close that at the cost of the longer load. The soak's RAM judge is now NOT-RUN below 600 soak answers
(a short soak's RAM goes unjudged, by the plan's rule).