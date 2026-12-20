Rows 2, 6 and 7 of PLAN-p3-delete-engine-refusals-2 are FIX-FIRST grounds the coder cannot fix from this worktree: row 6 needs p3-pause-engine's hold mechanism (not landed here) plus card verification, and rows 2 and 7 are scope decisions only the manager can make (the plan's "the Broker supplies the staging floor" and "item 1's grep post-condition must hold" premises are not met by grow-path, and the remaining grep hits belong to successor jobs that have not landed).

## Why

The review (REVIEW-RESULT.md, verdict FIX-FIRST) grades three required plan items as missing or deferred, and
each is blocked on something outside the coder's reach:

- **Row 6 (the `ram`/`vram` finish words)** needs a true hold-and-retry mechanism that p3-pause-engine has not
  added.  Verified first-hand: `5b194aeeb2` / `7c045390c2` (p3-pause-engine) are NOT ancestors of HEAD, and
  `pause_path.hpp` is absent from this worktree.  The three sites (generate.cpp:19573 YaRN move, :20251
  end_slots_vram, :29315 solo one-shot) are serve-loop/pipeline runtime paths with no CPU-testable coverage, so a
  change here could not be verified short of a card.  The dependency chain (ref/REVIEW-RESULT.md:73-74) places
  p3-pause-engine before p3-delete-engine-refusals, but this job's base is grow-path - so row 6 is sequenced
  behind a job that has not landed.
- **Row 2 (`give_floor`)** has no "Broker figure" to substitute.  Verified first-hand: grow-path's Broker added a
  second seat (the rank-7 working-minimum seat at 0, generate.cpp:18905) but kept `give_floor` (:17591, passed as
  the routine seat's staging ring at :17915) exactly as it was; evict_experts.hpp:12-13/:88-96 requires the caller
  to size the staging ring.  Deleting `give_floor` would leave the routine seat's ring unsized (F1's blocker).
  The coder pinned the invariant instead of deleting - the right move, but not the deletion the plan names.
- **Row 7 (item 1's grep post-condition)** cannot fully hold from this job alone.  Verified first-hand: 16
  "no RAM/VRAM is left" hits remain in `engines/qfn`, and every one is owned by a successor job that has not
  landed (the 10 solo-session ERR paths -> `p3-delete-solo-session`; the expert-cache stderr generate.cpp:9380 +
  verify.cpp:892 -> `p3-delete-qe-refusals`; the 4 comment-shaped hits document still-LIVE refusals and drop only
  with them).  Deleting them here would violate the plan's own governing constraint ("delete only what the P3
  paths have replaced; nothing new") and collide with those jobs.  The env-read clause is met (the name is gone
  from `engines/qfn`; check_env_ban 3118/2265 unchanged).

## What I tried / verified

- Read the full diff `f92329d0b3..HEAD` line by line; re-verified all 13 base line numbers in the report's
  deleted list byte-exact (scratch/review_base_generate.cpp).
- Re-verified every blocking reason first-hand: the row-2 two-seat design (generate.cpp:17591/:17915/:18905 +
  the :17871-17880 comment + evict_experts.hpp:12-13/:88-96); the row-6 dependency (git merge-base
  --is-ancestor on 5b194aeeb2/7c045390c2 -> NOT ancestors; pause_path.hpp absent); the row-7 grep count (16 hits
  in 4 files, scratch/review_grep_plan_strings.txt, matching the report's successor table exactly).
- Ran the plan's named CPU modules one at a time: tools/test_delete_engine_refusals.py 6/6 OK;
  tools/check_env_ban.py rc 0 (3118/2265); tools/lint/stdout_lint.py 7 failures, all pre-existing on base.
- Confirmed the landed rows (1/3/4) are correct and the QE treats the collapsed `ram`->`solo` marker alike
  (serve/qfn_engine.py:2698/:2727), so the FIX-FIRST verdict rests on plan conformance alone - there is no
  correctness defect in the code that did land.

## What would unblock it

- **Row 6**: land p3-pause-engine's hold mechanism (then re-sequence row 6 behind it), and verify the three
  finish-word sites on cards (CB2).  A manager sequencing decision: either bring p3-pause-engine into this job's
  base or defer row 6 to a job after it.
- **Row 2**: a manager scope call - either accept the `Row2StagingRingStaysSized` pin as row 2's realisation
  (grow-path did not replace `give_floor`, so there is nothing to delete it against), or supply the staging-floor
  figure/replacement the plan assumed and delete `give_floor` against it.
- **Row 7**: a manager scope call - either accept the slice-scoped closure (the env-read clause met; the grep
  clause closes with `p3-delete-solo-session` and `p3-delete-qe-refusals`), or deliberately re-scope the
  solo-ERR / expert-cache / comment deletions into this job (overriding F1's successor assignment and the
  "nothing new" constraint).

None of the three is new coder plate: the coder's analysis and disclosures are accurate and endorsed, and a
further review round cannot resolve a scope decision or land a job that has not landed.