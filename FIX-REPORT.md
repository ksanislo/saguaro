# FIX-REPORT.md - p3-delete-engine-refusals, round 23: REVIEW-RESULT.md (5af8fad5e, round 22) answered finding by finding

No code, plan, config or test change this pass. The round-22 verdict is FIX-FIRST on a single finding, F1, and the
review's own words on F1 are: "A twenty-second coder round cannot resolve a scope decision; nothing is added to the
coder's plate", the call "is the manager's", and option 1: "If accepted, this branch needs no further work". The
review records every blocking reason as re-verified FIRST-HAND this round, endorses the coder's handling "across
rounds 6-22", and calls the correct handling of this review "a review that carries no nits". The review carries NO
nits - its Info items I1-I4 are explicitly "Info (no action)". This pass re-verified every blocking reason and
every correctness claim first-hand again (below, not taken on trust), reproduced the plan's run list one at a time
CPU only (logs scratch/fix23/), and changed nothing; the scope call stays the manager's. Round 4's self-taken
re-scope was reverted in round 5 (`8470d670e`) as not the decision of record and is not repeated; the plan of
record remains the manager's original 16-line text.

## F1 (FIX-FIRST) - the required deletions are deferred; not changed, and here is why nothing further is owed

The round-22 review re-verified all blocking reasons first-hand; this pass re-verified them again first-hand, one
by one, on the current tree (HEAD 5af8fad5e, `git status` clean, worktree == HEAD):

1. **Ancestry (re-run this round, `git merge-base --is-ancestor`, scratch/fix23/ancestry.txt)**: grow-path step 1
   (`e08d7e9453`) and its nit (`0f8b6d75a0`) - the replacements for the ONE deleted slice - ARE ancestors of base
   `16db01c3af`; the Broker (`4b736da5f0`), neither of base nor HEAD, and the grow-path tip (`f92329d0b3`) are NOT
   ancestors of HEAD. The plan's governing rule ("Delete only what the P3 paths have replaced; nothing new")
   therefore forbids landing the deferred deletions here: their replacements are not in this branch, so anything
   deleted in their place would be "new".
2. **The `SAGUARO_ELASTIC_SLOTS_MIB` reads remain and size the slot table** - re-read verbatim this round at
   `engines/qfn/src/program/generate.cpp:7847` and `:17983`
   (`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`);
   `engines/qfn/src/plan/plan_main.cpp` re-scanned this round: 73 lines, 0 matches for `budget|SAGUARO_ELASTIC` -
   no plan-supplied budget figure exists anywhere in the tree; deleting the reads now sizes the slot table by
   nothing.
3. **`give_floor` (def `generate.cpp:17856`, `const int64_t give_floor = 128;`, re-read this round) sizes the
   staging ring** - `evict_experts.hpp:11-13` (re-read this round: "MEM-8 removes the fixed 128-slot floor and puts
   the expert VRAM floor at the staging ring the expert stream needs, which the caller sizes and passes in
   (`staging_slots`) - never a compiled constant") and the engine's own comment `generate.cpp:18136` (re-read:
   "until p3-grow-path's Broker lands it is the routine floor"). Occurrences re-counted this round
   (scratch/fix23/give_floor.txt: 20 lines - the def, the live uses, and the comments). Deleting it now leaves the
   ring unsized; the caller that would size it is the Broker, not an ancestor of base (point 1).
4. **`give_tail`** - grep re-run this round over generate.cpp: exactly 2 occurrences (scratch/fix23/give_tail.txt) -
   the def at `:19262` and its only use at `:19408` inside `slot_admit_fit`'s refusal. It goes with point 5's
   strings or stays.
5. **`slot_admit_fit`'s refusal strings** - re-read verbatim this round at `generate.cpp:19402-19408`
   (scratch/fix23/admit_refusal.txt: "no RAM is left to pin ...", "no VRAM is left for ...", "the slot budget
   (SAGUARO_ELASTIC_SLOTS_MIB) has no room for ..."). They drive the admission classifiers that key on those exact
   message prefixes - `:22620`'s BRA `ram`/`solo` rule and `:30197-30217`'s `adm_ram`/`adm_solo` (`:30213` matching
   the budget literal) - re-read this round (scratch/fix23/classifiers.txt), and whose pins pass on their own
   literals (`serve/test_batch_admit_fallback.py` re-read this round: `:401` extracts the classifier's own lines,
   the fixture is fed the engine's own error shapes as literals). Deleting the strings without the Broker's
   admission wait would leave admission refusing with the classifiers silently dead while their pins keep passing
   on their literals - worse than the refusal. The replacement is not in this branch (point 1).
6. **The `ram`/`vram` finish words outside the deleted slice** - `generate.cpp:19796` (`slot_end(b, "vram", true)`,
   the YaRN move), `:20471` (`slot_end(b, "vram", false)`, end_slots_vram), `:29474` (`finish = vram ? "vram" :
   "ram"`, the serve loop's finish classification) - all re-read this round and all live; grow-path's carried M2
   ("the plan title not yet true engine-wide"); deleting them here would be "new", not the plan's "delete only what
   the P3 paths have replaced".
7. **Item 1's grep post-condition re-counted this round with the plan's exact strings** (scratch/fix23/
   grep_exact.txt): 24 hits in 4 files - generate.cpp 21, verify.cpp:892 1, device_error.hpp:7 1,
   vram_park_pick.hpp:2 1 - identical to the review's count. Every one is in the REPORT's disclosed set, on a
   successor path whose replacement is not in base: the solo/restore/parked ERR paths and the expert-cache stderr
   and verify.cpp (p3-delete-solo-session Wave E / p3-delete-qe-refusals Wave F), the admit refusal and
   classifiers (grow-path step 2); the dependency chain re-read in `ref/P3-BREAKDOWN.md`. The plan's "history
   comments ... you also drop" clause has NO remaining work on this branch: the deleted slice's own old wording is
   recorded by no comment anywhere, and the comment-shaped hits that remain (generate.cpp:8255, :26498,
   device_error.hpp:7, vram_park_pick.hpp:2 - re-read this round) document refusals that are still LIVE (:26500/
   :26504's solo ERRs, the expert cache, vram_reclaim) - dropping them now would strip rationale from live code
   this job has not replaced, violating the plan's own "nothing new" constraint. The allowlist clause is N/A: no
   env read of a deleted name was removed (check_env_ban rc 0 this round, 3116/2263).

The review's three options for the manager stand unchanged, and the coder's recommendation with them:

- **Option 1 - accept the re-scope:** the branch merges as it stands (the review's verification supports the slice
  it lands); the plan is amended in the manager's name and the remainder re-filed to grow-path step 2 /
  p3-delete-solo-session / p3-delete-qe-refusals. If accepted, this branch needs no further work.
- **Option 2 - require the deletions here:** fails on the verified costs above (ring unsized, slots sized by
  nothing, classifier pins passing on literals while the real classifier goes dead, plan's own constraint
  violated).
- **Option 3 - re-sequence the plan** behind grow-path step 2: outside this branch.

## Nits - none in the review; the Info items are "no action"

The round-22 review carries no nits. Its Info items, answered as the review itself directs:

- **I1 (stdout lint's 9 failures)** - honoured, no action taken: re-verified pre-existing first-hand this round -
  the 8 sibling `*_test.cpp` files have zero diff in the range (`git diff --name-only 16db01c3af..HEAD --
  '*_test.cpp'` = 0) and `generate.cpp:4335-4341` (the lint's 4337/4339 hits) is byte-identical base vs HEAD
  (scratch/fix23/base_4337.txt vs head_4337.txt, diff empty) and outside the range's single hunk. Owned by their
  jobs' lint allowlist work, not this branch.
- **I2 (engine build/link unproven on CPU)** - no action possible CPU-only; restated as GPU work owed below.
- **I3 (`tools/engine_lines.py`'s `-std=c++17`)** - NOT changed, declined a sixteenth time for the review's own
  verified reasons: shared harness (`serve/test_batch_admit_fallback.py` also consumes it); the plan's run clause
  forbids running the other consumer here so a `-std=c++20` switch is unverifiable; C++20 is not a safe superset
  for arbitrary C++17 fixture code; the new fixture is C++17-clean today (the pin re-ran green under the unchanged
  flag this round). For the harness owner.
- **I4 (cited line numbers and spec citations)** - the ones bearing on F1 re-verified first-hand above; the rest
  carried as verified by the review.

## Verification this round - the plan's run list, one at a time, CPU only (logs scratch/fix23/)

No code changed, so these confirm the tree rather than a change:

1. **The pin** (`tools/test_delete_engine_refusals.py`): 12/12 OK, rc 0, in BOTH forms (module:
   scratch/fix23/pin_module.txt; standalone: scratch/fix23/pin_standalone.txt) - no skips, the host-compiled
   fixture compiled and ran. CTX-1 tag present exactly once in the tree (the pin's own anchor), zero in base.
2. **check_env_ban**: rc 0 - "3116 reads, all in the allowlist (2263 pairs)" (scratch/fix23/env_ban.txt),
   identical to every prior round; the allowlist correctly untouched (the update clause is conditioned on an env
   read of a deleted name being removed, of which there are none).
3. **stdout lint** (`tools/lint/stdout_lint.py`): rc 1 with the same 9 failures, all pre-existing on base
   (scratch/fix23/stdout_lint.txt; I1 above).
4. **Tree identity re-run**: `git diff 77571511df..HEAD -- engines/ tools/ serve/ config/` = 0 bytes
   (scratch/fix23/tree_identical.txt) - the code tree is byte-identical to the state rounds 2-3 verified; the
   engine diff remains the single hunk `@@ -19535,13 +19535,11 @@` (`grep -c '^@@'` = 1, re-run).

No engine build, no GPU, no engine binary, no nvidia-smi, no CUDA/HIP test binaries. `serve/qfn_engine.py`
untouched (never edited by hand; the generated-file rule is trivially satisfied - 0-line diffs in serve/, config/,
tools/saguaro/ in the range).

## GPU work owed (the manager's) - restated

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at the
  next settle, never ending ram/vram, the neutral hold line on stderr.
- The engine build/link on a card rig (I2 - unproven on CPU; `-fsyntax-only` and the fixture build are the only
  compile evidence).
- The blocked remainder when the scope call and grow-path step 2 / the re-filed jobs land: give_floor (with the
  staging ring's sizing), the SAGUARO_ELASTIC_SLOTS_MIB reads (against the plan's figure - none exists in the tree
  yet, with the `config/env_reads_allow.txt` update), give_tail, slot_admit_fit's refusal and its classifiers, the
  engine-wide ram/vram finish words; then item 1's grep closes with p3-delete-solo-session and
  p3-delete-qe-refusals.
- grow-path's own owed list (CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13 proof, pin_budget_test) stands
  independent of this job.

## Process

Review-answering pass only: no code, plan, config or test edited (FIX-REPORT.md the only file written);
named-path add, never `git add -A`; no GPU, no engine binary, no nvidia-smi, no CUDA/HIP test binaries; relative
paths only, worktree-contained; `scratch/fix23/` for the logs (`ancestry.txt`, `tree_identical.txt`,
`grep_exact.txt`, `give_floor.txt`, `give_tail.txt`, `classifiers.txt`, `admit_refusal.txt`, `base_4337.txt`,
`head_4337.txt`, `pin_module.txt`, `pin_standalone.txt`, `env_ban.txt`, `stdout_lint.txt`); the plan's run list
run one at a time; no cd, no cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines. Round 22's FIX-REPORT superseded, in history at 8c961c3ba;
earlier rounds at 66c72cb96/983a72309/64001e51a/9cb6089b5/d4b4ad5107/f626a2d1f6/dd110a1030+aec0d46662/
1f579c6f4e/17bf59688d/1d8d167ffe/525016e9f/1a7a4d5b2/6e68fb79a/1eb766579/94af2432c.