# FIX-REPORT.md - p3-delete-engine-refusals round 6: REVIEW-RESULT.md's (d55f6ca59e) findings answered finding by finding

Round 6, HEAD before this pass: d55f6ca59e (the round-6 review), worktree clean. The review's verdict is
FIX-FIRST, but its single substantive finding (F1) is, in the review's own words, "owed by the manager" and
"a sixth coder round cannot resolve this finding" - "Nothing further is owed by the coder on this finding."
This pass therefore lands NO code, plan or config change: every finding is answered below with what changed
or why not, and each blocking reason was re-verified first-hand this round (not taken on trust).

## F1 (the verdict's basis): the required deletions are deferred, each on a replacement not in base - NOT changed; the call is the manager's

Why not changed: the review's three options all require the manager, and the two coder-side routes both fail
on reasons re-verified first-hand this round:

- Option 2 (require the deletions here) fails, re-verified in the current tree:
  - Ancestry: `git merge-base --is-ancestor` confirms e08d7e9453 and 0f8b6d75a0 (grow-path step 1 + its nit,
    the replacement for the ONE deleted slice) ARE ancestors of base 16db01c3af, while the Broker 4b736da5f0
    and branch tip f92329d0b3 (step 2's replacement) are NOT - verified this round.
  - `give_floor` (def generate.cpp:17856, `const int64_t give_floor = 128;`) sizes the staging ring: the
    engine's own comment generate.cpp:18136-18138 ("The staging ring (MEM-8's floor, in place of the fixed
    give_floor) is the caller's to size: until p3-grow-path's Broker lands it is the routine floor") - verified
    this round. Deleting it now leaves the ring unsized.
  - `SAGUARO_ELASTIC_SLOTS_MIB`'s reads (generate.cpp:7847/:17983, both
    `std::min<uint64_t>(elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)` - verified this
    round) size the slot table; the plan says "budgets come from the plan, MEM-8" but no plan-supplied budget
    figure exists anywhere in the tree. Deleting the reads without a budget source is "new", which the plan's
    own rule forbids ("Delete only what the P3 paths have replaced; nothing new").
  - `give_tail` (def generate.cpp:19262) is used only at :19408 inside `slot_admit_fit`'s refusal, whose
    strings (generate.cpp:19403/19405/19407 - verified this round) drive the admission classifiers
    (generate.cpp:22620's BRA rule, :30197-30217's `adm_ram`/`adm_solo`). The pins on those literals are
    present and verified this round: serve/test_batch_admit_fallback.py:401 (extracts the engine's source
    around the classifier literal - a deletion breaks the extraction), :413-417 (the engine's own error
    shapes), tools/release_gate.py:1097/:1116 (the `r"|no RAM is left|no VRAM is left|"` gate),
    tools/test_release_gate.py:1306-1307/:1316-1317 (the assertion on the joined refusal text). Deleting the
    strings would either break those tests or silently disable the classifiers while their pins keep passing -
    neither is permissible ("no test changed answered->refused").
  - The `ram`/`vram` finish words outside the slice (generate.cpp:19796 YaRN move, :20471 `end_slots_vram`,
    :29474 `finish = vram ? "vram" : "ram"`) are grow-path's carried M2, on paths whose replacement is not in
    base.
  - Item 1's grep post-condition re-counted this round: 24 hits of "no RAM is left"/"no VRAM is left" in
    engines/qfn over all file types - generate.cpp 21, verify.cpp 1, device_error.hpp 1, vram_park_pick.hpp 1
    (paths engines/qfn/include/strata/core/device_error.hpp and .../vram_park_pick.hpp) - every one in the
    report's disclosed set, every one on a path whose replacement is not in base. The post-condition cannot be
    met while the blocked deletions stand, so no allowlist or comment edit can close it early.
- Option 1 (accept the re-scope as the manager's own plan update) requires the manager's acceptance; the
  round-5 review graded the coder's self-taken re-scope as not a conformance authority (round 5's F1), and
  round 5's pass restored the plan of record to the manager's original text (8470d670e5) - re-restored state
  re-verified this round (git status clean; the plan in one committed state; HEAD's plan == the worktree's).
  The coder cannot re-take that call without repeating round 4's failure mode.
- Option 3 (re-sequence behind grow-path step 2) is outside this branch - the Broker/tip are not ancestors of
  base (verified above) and the plan does not ask for that merge.

What the manager owes is the call round 3 framed, which the review's round-6 text stands behind:
(1) accept the re-scope - the review's words: "the code and the pin are sound, and if the manager accepts, the
branch merges as it stands"; (2) require the deletions here - which fails on the verified costs above; or
(3) re-sequence the job behind grow-path step 2. The coder's recommendation remains option 1 (as recorded in
the round-5 FIX-REPORT and not withdrawn): the technical content is not what blocks the merge - the code is
byte-identical to the state rounds 2-3 verified (re-verified this round: `git diff 77571511df..HEAD` over
engines/, tools/, serve/, config/ is empty), the pin's teeth were re-probed by the review with its own
mutations (its I5), and the plan's run list reproduces exactly (below).

One sub-item considered and declined: the plan's note that history comments recording the deletions "you also
drop". The only such comment in the hit set, generate.cpp:8255, is NOT a history record of this job's
deletions - it is the live paul-kv-180k rule comment (the guarantee-at-load rule's own rationale) quoting
"no RAM is left to pin this request's context" as the mid-conversation refusal the rule FORBIDS. Dropping it
would edit an unrelated live comment (not "what the P3 paths have replaced"), would not move item 1's
post-condition (the live refusals at 19403/19405 remain, blocked above), and would break the byte-identical
property the review grades against. Left alone.

## N4 (carried, LOW, not this job's file): tools/engine_lines.py:59 builds extracted engine statements as -std=c++17 - NOT changed; declined a fourth time

Why not changed, re-verified this round: the flag is in the shared harness (serve/test_batch_admit_fallback.py
uses tools/engine_lines.py too - its :401 call verified present above); the plan's run clause ("Run ONLY: that
test + check_env_ban + the stdout lint") and the brief's run-ONLY rule forbid running the other consumer here,
so a -std=c++20 switch could not be verified against it; C++20 is not a safe superset for arbitrary C++17
fixture code; and changing a shared harness under a deletion job would be "new", which the plan's own rule
forbids. The review marks it carried for the harness owner in all rounds. For the harness owner, not this job.

## Info items I1-I9: no action, per the review

I1 (the round-5 pass changed records, not code) and I2 (F2 fixed: git status clean, HEAD's plan == the
worktree's plan, one committed state) - re-verified this round (git status clean;
`git diff 77571511df..HEAD` over engines/ tools/ serve/ config/ empty; the diff 16db01c3af..HEAD is the plan
file, REPORT, FIX-REPORT, REVIEW-RESULT, the one verified engine hunk generate.cpp:19535-19545 (-7/+5) and the
pin tools/test_delete_engine_refusals.py, 6 files +749/-214 at d55f6ca59e). I3 (the engine diff is the one
hunk, reachable only on the table-exhausted shortfall path; the deleted qsa_*_pin_failed calls pure atomic
loads with live callers remaining; no lock/thread/stdout/protocol change) - no action per the review. I4
(generated-file rule trivially satisfied; no test changed answered->refused; no assertion weakened) - honoured
again this pass: 0 lines changed under serve/, config/, tools/saguaro/, tools/engine_lines.py,
tools/check_env_ban.py, tools/lint/, tests/. I5 (the pin's teeth re-probed with the review's own mutations,
baseline 12/12, all four mutations CAUGHT, base state blocked in both forms) - no action. I6 (the plan's run
list reproduced, figures exact) - reproduced again below. I7 (every line-number and spec citation verified; no
attribution trailers on the 16 commits) - the citations used in this report re-verified this round (7847/17983,
17856, 18136-18138, 19262, 19403/19405/19407/19408, 8255, 22620, 30197-30217, the three pinning test files'
lines, the 24-hit grep re-count); the ancestry claims re-run. I8 (the server-side memory-refusal vocabulary is
p3-delete-qe-refusals' disclosed scope, ref/P3-BREAKDOWN.md:115) - no action. I9 (no out-of-repo paths, no
secrets; the pin test is repo-relative) - honoured: this pass wrote only FIX-REPORT.md and scratch/fix6/.

## Verification (the plan's run list, one at a time, CPU only; logs under scratch/fix6/)

- `tools/test_delete_engine_refusals.py`: 12/12 OK rc 0 (standalone form this round; the review verified BOTH
  forms at the same code state - the tree is unchanged since). Log: scratch/fix6/pin_standalone.txt.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)", identical to
  every prior round; the allowlist correctly untouched (no env read of a deleted name was removed). Log:
  scratch/fix6/env_ban.txt.
- `tools/lint/stdout_lint.py`: rc 1, 9 failures - ALL pre-existing on base per the review's I6 (the eight
  sibling test files show no diff in the range; generate.cpp:4337/4339 - the `--plan-json` fputs dump - is
  outside the job's single hunk and byte-identical to base; re-confirmed this round: the diff
  16db01c3af..HEAD touches generate.cpp only at 19535-19545). None from this job; no allowlist entry owed.
  Log: scratch/fix6/stdout_lint.txt.
- The plan's run clause honoured on both sides: nothing else was run. No engine build (cannot link on CPU), no
  GPU, no engine binary, no nvidia-smi. The house `-fsyntax-only` check not re-run: the code is byte-identical
  to the state round 2 verified with zero diagnostics (re-verified above).
- serve/test_batch_admit_fallback.py NOT run (not plan-named); its literals were verified present by read.

## GPU work owed (the manager's; nothing GPU was run in this pass)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at
  the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- The engine build/link is still unproven for this slice on any backend: the CPU tree cannot link the engine
  (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` (round 2, byte-identical code since)
  and the fixture's host-compiler build. The manager's toolkit build is the first real check.
- The blocked remainder when the manager's scope call lands and grow-path step 2 (or the re-filed jobs) lands
  it: rows 1-4/6 of the review's conformance table (the SAGUARO_ELASTIC_SLOTS_MIB reads 7847/17983, give_floor
  17856 + uses, give_tail 19262, slot_admit_fit's refusal 19403-19407, the finish words 19796/20471/29474),
  then row 7's grep post-condition together with p3-delete-solo-session / p3-delete-qe-refusals, with the
  `config/env_reads_allow.txt` update when the budget reads go.
- grow-path's own owed list (its round-4 review: the CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13
  proof, `pin_budget_test`) stands independent of this job.

## Process

No code, test, harness, plan or config file edited this pass - FIX-REPORT.md the only file written, named-path
add, never git add -A. No GPU, no engine build, no engine binary, no nvidia-smi; the plan-named runs one at a
time, CPU only; relative paths only, worktree-contained; scratch/fix6/ for the logs; no cd, no cd .., no git
stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines. Rounds 1-5 FIX-REPORTs superseded, in history at d4b4ad5107/f626a2d1f6/dd110a1030+aec0d46662/
1f579c6f4e.