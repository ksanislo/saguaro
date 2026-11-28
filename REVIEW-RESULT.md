# REVIEW-RESULT - P124q stage-regrow, round 2 (read-only; HEAD 19d222954, base bdc5130db, plan PLAN-p124q-stage-regrow.md, report REPORT-p124q-stage-regrow.md + FIX-REPORT.md)

MERGE-WITH-NITS

Scope: the range bdc5130db..HEAD also carries the already-reviewed release/1.2.4-pre content (the
plan's mandated rebase - honored: merge-base(HEAD, saguaro/release/1.2.4-pre) = 3e481fcea = the
release tip; the manager's cause-fix 68a3fd39b, session.cpp:238-244 (host-copy condition in
session_slot_fit's early return), is an ancestor and no P124q commit redoes it). The P124q commits
(d72f04e32, e5946d15a, c20741fd0, b2b2ccc86, 6a724e108, 2d55b3fed, e2e04c035 + report/evidence
commits) touch only engines/qfn/include/strata/core/read_backing.hpp, engines/qfn/src/program/
generate.cpp, engines/qfn/src/core/read_backing_test.cpp, the two reports and one fixture
(per-commit --stat); no *.py among them.

## Round-1 findings -> fixes: all eight verified in the tree

1 (BLOCKER, step 3): both survivable refusal sites now drain under the pinned predicate before the
  BRE - generate.cpp:17769-17776 (pipe_drain + sync_stages, after reader.join() at 17737) and
  generate.cpp:18547 (pipe_drain; finish is reached only with the job's inflight back at 0,
  generate.cpp:18831, and the job's unstarted pieces cancel through the failed latch at
  18431/18435); the decision is pure and pinned (read_backing.hpp:116-118, read_backing_test.cpp:
  156-164). Honest limit kept: no GPU here, the drain is not live-exercised (FIX-REPORT finding 1).
2 (MEDIUM): the queued run's failed lend mirrors adm_read's (generate.cpp:18210-18238): stderr note,
  BRE per held read, slot given back, adm_stop_of nulled (18227 - without it a BSTOP would dangle
  into the destroyed job), run goes on; ERR+exit only per read_failure_fatal(true, poisoned).
  lend()'s mid-failure leaves per-participant state consistent (loan returned or relaid per PfPart,
  16645-16758), so the next adm_lend_covers re-lends - survivable, verified by reading the loop.
3 (MEDIUM): read_backing_test now exercises the decisions with the live/counterexample numbers
  (132 checks - my re-run says 132 OK, see Verification).
4 (LOW): run_far_read picks the LARGEST elastic need (read_backing.hpp:100-105,
  generate.cpp:18180-18199); per-stage need = stage_cells_elastic of the read's OWN session
  (18191-18194). I re-derived boundedness: the picked read is fed and finishes (its per-stage needs
  are covered by its own loan), so the max rotates down - no livelock, see Info 6.
5 (LOW): device_poisoned() (generate.cpp:2774-2778) is vram_short's clear-and-re-peek idiom; all
  four sites serve-thread-only (17458, 17761 after the join, 18219, 18537).
6/7/8 (NIT/INFO): refs re-grepped (pf_parts 9710 ✓, set_session 17481 ✓, gate loop prefill.cpp:3301,
  err at 3306 ✓); hang-0749-gdb.txt is untracked under gitignored scratch/ (check-ignore clean,
  nothing tracked under scratch/ but the pre-existing card-test-lost-read.sh); the two live deaths
  are committed as serve/fixtures/mangonel-p124q-refusals.txt (no secrets in it).

## Findings this round, by severity

### LOW 1 - the held-read BRE loop gives the slot back without clearing its ple wiring
generate.cpp:18220-18229 (the failed-lend BRE loop) sets reading/ids/checks and nulls adm_stop_of,
but leaves `bslot_ss[0][slot]->ple` set - every sibling that releases a read-less slot clears it:
finish() generate.cpp:18500, cy_drop_stopped generate.cpp:17236, and adm_read's swap.undo
generate.cpp:17503. The value was set by the multi take at generate.cpp:18267-18274; while
ss.ple.ready() stays true the next take overwrites it, but ready() is a live gate
(engines/qfn/include/strata/core/expert_source.hpp:470, `on && ncpu >= 8 && ngpu_p >= 4`), so a
flip between the BRE and the next admission leaves the dead read's PleRun installed on the slot's
session where the sibling paths would leave an empty one. Minimal fix: inside the loop add
`bslot_ss[0][(size_t) hj->r.slot]->ple = strata::core::PleRun{};` - one line, same shape as 17236.

### LOW 2 - the refusal classification is pinned only by the test's own copy of the words
read_refusal (read_backing.hpp:76-81) matches four substrings; the producers are prefill.cpp:3306-3308
and generate.cpp:21370-21372, 21380, 21396. I verified the texts match today. But nothing ties them:
read_backing_test.cpp:130-137 re-types the strings, so a future wording change keeps the 132 checks
green while a survivable refusal silently reverts to ERR + exit 1. The drift direction is safe
(refusal -> fatal), but this is exactly the protocol-pinning the repo does elsewhere (the
heartbeat's EngineSideContract printf test) - a shared constant, or one check that each producer
site's literal matches read_refusal's patterns, would close it. Same for `refusal` being decided
from words at all: a refusal that prefill words differently tomorrow is fatal again.

### LOW 3 - carried, stated honestly, still owed: the wiring and the live drain
The generate.cpp half of the fix - rses index-alignment (generate.cpp:17442-17443, 18019-18021,
18197), the BRE+done serve-loop continuation (17456-17463 -> caller generate.cpp:19045-19051), and
the drain sequence at 17769-17776/18547 - is exercised by hand-derivation and the pure-decision
tests only; the CPU-only harness cannot run it and the plan forbids GPU runs. FIX-REPORT finding 3
and finding 1 say so rather than papering over it. Keep it in release notes: the step-2/step-3 fix
needs one mangonel-shaped card run before the 1.2.4 gate.

### INFO 4 - one report reference still drifted
REPORT-p124q-stage-regrow.md:85 cites the pre-existing generate.cpp warning at 16247; at this HEAD
it is 16277 (my build agrees; FIX-REPORT:91 already says "now 16277"). Everything else re-grepped
in 0582a0a28 checks out.

### INFO 5 - a BSTOP landing mid-run ends a held read as a refusal, not a cancel
cy_drop_stopped runs before each run (generate.cpp:19474), so stopped held reads are gone before
the lend; one that arrives after that and before the failed-lend BRE loop (18220) gets
`BRE ... lending ... failed` instead of `BRA <slot> 0 cancel`. The server treats BRE and BRA 0
alike for a released slot (serve/qfn_engine.py:1685), so this is cosmetic ordering, not a protocol
break - noted because the loop deliberately skips the j.stop check.

### INFO 6 - the run's single loan cannot cover two reads whose per-stage needs cross
run_far sizes stage k's loan from the picked read's stage-k session (generate.cpp:18190-18197), so
a held read with a SMALLER max-need but a BIGGER need on some other stage yields every run while
the dominator is held (18677/18714/18781 gate on lent_reaches). Bounded, not a livelock: the
dominator's own gates are all covered, so it feeds, finishes, and the next run picks the next
largest. Identical in class to the pre-fix residual and explicitly documented (FIX-REPORT finding
4, report open question 3); listed so the card run knows what to look for.

## Checks that passed

- Fresh build dir scratch/review-p124q-sm75, the plan's exact configure (sm_75, CUDA on,
  conversation tests on): `ninja strata` exit 0, saguaro-qfn links; zero warnings from the three
  changed files (log scratch/review-build-strata.log); generate.cpp's only warning is the
  pre-existing unused `w` at 16277, in untouched code (identical line at 3e481fcea).
- The module the plan names, run one at a time: scratch/review-p124q-sm75/read_backing_test ->
  "read_backing_test: 132 checks OK", matching REPORT:88. No GPU runs.
- Defect 1 equivalence: with rses null (every solo call site) stage_covers reduces to the base
  expression byte-for-byte (read_backing.hpp:61-64 vs the pre-d72f04e32 inline; `have <= 0` early
  return preserved); SAGUARO_STAGE_REACH=0 / SAGUARO_STAGE_HEADROOM=0 keep their meaning - the
  clamps stay in Prefill::stage_cells_elastic (prefill.cpp:1964-1974) and stage_loan_covers only
  sees the clamped need, need==0 -> whole-context-only (read_backing_test.cpp:97-124).
- Defect 2 protocol: BRE is the established per-request error line (it exists at base
  3e481fcea generate.cpp:17245/17700/18392; serve/qfn_engine.py:519-520 lists it, :2322/:2369
  raise it as the request error) and a bare ERR is deliberately absent on survivable paths (open
  question 1) - correct: control-line waiters would read an unsolicited ERR as their own answer
  (serve/qfn_engine.py:1611). ERR+exit stays for poisoned contexts and non-refusals
  (generate.cpp:17778-17782, 18549); the fatal ERR-after-BRE ordering matches the base.
- Defect 2 story holds: the gate checks the session the chunk RUNS ON (prefill.cpp:3301-3312,
  sg.ss) while the lend sized from pf_parts' construction-time `ses` (9710) - exactly the
  mismatch d72f04e32 removes; the fixture's numbers recompute (stage_cells_elastic(30000,32768,
  786432)=163840;   (30000,65536,786432)=196608, test lines 101-102/114).
- Liveness: the failed-lend BRE path BREs every held read and continues (18220-18241); a read
  admitted after the failed lend fails its own request at the gate or the next run's BRE; lend()
  failure points leave PfPart state self-consistent (16621-16758 read in full).
- Locks/threads: the new code acquires no mutex; pipe_drain/sync_stages/device_poisoned run on the
  serve thread with in_mu NOT held (adm_read: after reader.join() at 17737 and outside the
  17728-17732 lock; finish: the run loop's in_mu block 18759-18772 closes before 18833/18847);
  ckpt_pool.give and the stop-pointer nulling follow cy_drop_stopped's existing pattern.
- stdout interleaving: every new write is one full-line printf + fflush (17453-17460, 17772-17783,
  18218-18234, 18548-18550); other threads' BRP/RHB lines are likewise single-call, so interleaving
  is line-granular on distinct protocol lines, as the pump already tolerates.
- Generated file: tools/saguaro/extract_qfn_engine.py re-run twice -> serve/qfn_engine.py
  byte-identical (git status clean before/after); no P124q commit touched any *.py, and
  engines/qfn/serve/server.py is untouched inside the P124q commit set.
- Hygiene: no /data//tmp//opt/ or user paths in any committed file (grep over the diff); the only
  tracked additions are the 3 C++ files + 2 reports + 1 fixture; gdb dump stays untracked and
  gitignored; `git log bdc5130db..HEAD --format='%B'` contains no Co-Authored-By, Claude-Session or
  Assisted-by lines; the rebase is exactly onto the release tip (merge-base = 3e481fcea).

Verdict: MERGE-WITH-NITS - the two defects and the hang guard are implemented as planned, the
round-1 fixes are all real, the tests pin the decisions with the live numbers (132 OK at a fresh
sm_75 build), and the OFF/env-off paths are unchanged; take LOW 1 (one line) and LOW 2 (a pinning
check) on the way in, and carry LOW 3's card run as the release gate.
