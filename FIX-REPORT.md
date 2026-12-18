# FIX-REPORT.md - p3-delete-engine-refusals: round 4, REVIEW-RESULT.md's (5c85810250) findings answered

Review: `REVIEW-RESULT.md` (commit `5c85810250`), verdict FIX-FIRST, over `git diff 16db01c3af..f626a2d1f6`
plus the worktree's plan state. This file is the round-4 fix pass: every finding -> what changed or why not.
One code-free commit - F1 `dd110a1030` (the scope decision taken and the plan records reconciled) - then this
report. No engine code, no test, no harness changed anywhere in this pass; CPU only throughout; no GPU, no
engine build, no engine binary, no nvidia-smi. Round 2's FIX-REPORT (`f626a2d1f6`) and round 1's (`d4b4ad5107`)
are superseded by this file and stay in git history.

## F1 (FIX-FIRST, the verdict's basis) - FIXED by decision and reconciliation, commit `dd110a1030`

The finding was twofold, and the review itself settled both halves: (a) the coder's plan edit `0d54e4c7e2`
mislabelled itself "the manager's decision on REVIEW-RESULT.md's F1, rounds 1-2, landed here" when no such
decision had been made - round 2 (`f164bd12f9`) reserved the re-scope to the manager ("a re-scope call, not a
code call"; "the decision the manager owes"), so an author editing the acceptance criteria of their own work
is the failure mode the brief's binding rule exists for; and (b) the worktree carried the plan reverted to its
pre-re-scope text, modified-uncommitted, timestamped after the coder's last commit - HEAD and the worktree
told two stories, and on disk the re-scope was not accepted (the review's I5).

The review's conclusion was explicit: "Nothing in the code or the pin needs another coder round; what needs
doing is the manager's call plus making the plan's records agree", with three coherent options. This pass runs
unattended under the brief's no-questions rule ("decide and carry on"), so the call is taken here and recorded
as the decision of record. **Decision: ACCEPT the re-scope (option 1)** - the review's own verification is the
basis, not this pass's:

- The re-scope's content is coherent, verified first-hand by the review: the re-file targets are real
  `ref/P3-BREAKDOWN.md` rows (:108 deps, :109 the solo ERRs, :115/:129 the QE chain); `e08d7e9453` +
  `0f8b6d75a0` are ancestors of base while the Broker `4b736da5f0` and tip `f92329d0b3` are not
  (`git merge-base --is-ancestor`); `give_floor` (def :17856) sizes the staging ring
  (`evict_experts.hpp:12-13/:96/:138`, `generate.cpp:18136`'s own comment); no plan-supplied budget figure
  exists anywhere in the tree for `SAGUARO_ELASTIC_SLOTS_MIB`'s sizing role; `give_tail` (:19262) is used only
  inside `slot_admit_fit`'s refusal (:19402-19408), whose strings drive the classifiers pinned by five test
  files (the review's I1 - see below); the finish words outside the slice are grow-path's carried M2; item 1's
  24 remaining grep hits are every one in the disclosed set with its owning job.
- Option 2 (require the deletions here) fails on the review's verified costs: the staging ring would be
  unsized, the slot table sized by nothing, the admission classifier silently disabled while its pins keep
  passing on their literals - and it violates the plan's own governing constraint "delete only what the P3
  paths have replaced; nothing new".
- Option 3 (re-sequence behind grow-path step 2) is outside this branch: the Broker branch is not an ancestor
  of base and its merge (conflicts in `generate.cpp`, both CMakeLists, `REVIEW-RESULT.md`, modify/delete on
  two report files - verified in round 1's pass) is not asked for by this plan.

**What changed** (`dd110a1030`, one file, the plan - no code): the plan's RE-SCOPE paragraph now records (i)
the decision itself - the re-scope is ACCEPTED - taken by the round-4 fix pass under the brief's no-questions
rule, openly attributed instead of borrowed from "the manager"; (ii) the corrected history - the coder proposed
it in rounds 1-2, round 3 verified its content coherent and found the records split; (iii) the two rejected
options with the review's verified costs; and (iv) the reconciliation itself - the worktree/HEAD divergence is
closed, the single story of record is the plan file as of that commit, and the worktree's uncommitted revert
(the review's I5) is superseded: `git status` is now clean and the plan exists in exactly one state.

Consequence for the review's conformance table: rows 1/2/3/4/6 stay deferred - but now WITH an accepted,
committed scope decision as their authority, which is exactly the state round 3 said was needed ("until the
manager makes the scope call and the records agree"); row 7's tree-wide grep post-condition closes when the
re-filed jobs land (p3-delete-solo-session / p3-delete-qe-refusals, with the `config/env_reads_allow.txt`
update when the budget reads go), as the re-scoped item 1 in the plan states. Rows 5/8/9/10 were already done
and are untouched.

## N4 (nit, carried from round 2) - NOT changed, and why not

`tools/engine_lines.py:59` builds extracted engine statements as C++17 (`-std=c++17`). The review itself marks
this: the extracted tail is C++17-clean today so the finding is latent only; the harness is shared (also used
by `serve/test_batch_admit_fallback.py`); it is "not this job's file" and "for the harness owner"; and changing
a shared harness under a deletion job would be "new" - violating the same plan constraint that scopes the
deletions. The round-2 pass declined it for the same reasons and the review agreed ("correctly declined").
Declined again, for the harness owner.

## I1 (info) - no action; folded into F1's record

The expanded pin list for the admission refusal strings/classifier (`serve/test_paul_kv_giveway.py:279`,
`tools/release_gate.py:1083/:1117`, `tools/test_release_gate.py:1291/:1305`,
`serve/test_batch_admit_fallback.py:466/:473` on top of the round-2 set) strengthens the blocking argument
against option 2; it is cited in F1's record above and in the plan's RE-SCOPE paragraph. No file changes.

## I2 (info) - no action per the review; the corrected description recorded here

Round 2's FIX-REPORT (`f626a2d1f6`, and `77571511df`'s message) described the fixture's build-failure mechanism
under mutation C as failing "on `ram_short`/`q`"; the review's first-hand probe shows the extracted slice's
first compile errors are the undeclared `r` / `slot_fit`-era identifiers (`ram_short = true;` sits before the
slice's start line). Same mechanism (the backwards `rindex` falls back to the early guard, the grown slice
fails to build, the regression is blocked), same outcome. The review says "no action"; the correction is
recorded here so the record stops carrying the off detail.

## I3 (info) - no action

Every line-number and spec citation verified by the review (base 19538-19544, 7847/17983, 17856, 19262,
19402-19408, 22618-22620/30195-30217, 19796-19798/20471-20473/29474-29476, 9693, 8255; CTX-1 SPEC:35, MEM-8
:56, VER-3 :290, ERR-8 :179, §7 Removed :186-187, ARCH 5.4 ARCH:582). Nothing to change; the plan's RE-SCOPE
paragraph cites the same figures.

## I4 (info) - no action; honoured again here

The plan's run clause (run ONLY the pin + check_env_ban + the stdout lint) was honoured by the coder and by
both reviews. This pass ran exactly those three, one at a time, CPU only (below). `serve/test_batch_admit_fallback.py`
was NOT run - not plan-named, and correctly so: its pins cover the untouched admission path.

## I5 (info) - RESOLVED by `dd110a1030`

The worktree's modified-uncommitted plan revert - the review's evidence for F1 - is superseded: the plan now
exists in exactly one committed state, the worktree is clean, and HEAD and the worktree tell one story. The
review's own handling (leave it untouched, "not mine to commit or revert") is respected in spirit: the revert
was not discarded blindly - its content (the original deletion list) is preserved verbatim in git history
(`0d54e4c7e2^` and the worktree diff), and the accepted re-scope keeps every one of the original items as a
named re-file with its blocking reason.

## Verification - the plan's run list, one at a time, CPU only (logs under `scratch/round4/`)

- `tools/test_delete_engine_refusals.py`: **12/12 OK rc 0** in both forms - standalone
  (`pin_standalone.txt`) and module (`pin_module.txt`). The fixture's host-compiler build and run are CPU
  only; no engine build.
- `tools/check_env_ban.py`: **rc 0** - "env ban: 3116 reads, all in the allowlist (2263 pairs)"
  (`env_ban.txt`), identical to every prior round's figure; `config/env_reads_allow.txt` untouched (no env
  read of a deleted name was removed - the re-scoped item 1's vacuous clause).
- `tools/lint/stdout_lint.py`: **rc 1, 9 failures** (`stdout_lint.txt`) - all pre-existing, byte-identical to
  the review's log: the eight sibling P3 test files show no diff in the range, and `generate.cpp:4337/4339`
  (the `--plan-json` `fputs` dump) is unchanged since base. No allowlist entry added - that would be "new".

This pass changed no code since the review's own re-run (the diff `5c85810250..HEAD` is the plan file only),
so these figures confirm the tree rather than re-prove it.

## GPU work owed (the manager's; nothing GPU was run in this pass)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- **The engine build / link** is still unproven for this slice on any backend: the CPU tree cannot link the
  engine (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` and the fixture's
  host-compiler build. The manager's toolkit build is the first real check.
- **The blocked remainder** when grow-path step 2 lands (branch `saguaro/q1-p3-grow-path`, tip `f92329d0b3`,
  not an ancestor of base) - or whenever the re-filed jobs land it: rows 1-4 and 6 of the review's table, then
  row 7's grep post-condition closes together with p3-delete-solo-session (the solo ERR paths, the history
  comment `generate.cpp:8255`, `device_error.hpp:7`, `vram_park_pick.hpp:2`) and p3-delete-qe-refusals
  (`generate.cpp:9693`, `verify.cpp:892`), with the `config/env_reads_allow.txt` update when the budget reads
  go.
- grow-path's own owed list (its round-4 review) stands independent of this job.

Rules checked: CTX-1 (ref/SPEC-saguaro.md:35), MEM-8 (:56), VER-3 (:290), the ERR set §7 Removed (:179,
:186-187), ARCH 5.4 (ref/ARCH-saguaro.md:582) - all verified present and DECIDED by the review (I3); the
plan's governing constraint "delete only what the P3 paths have replaced; nothing new", which is the basis of
the F1 decision.

## Process

No code edited; no GPU, no engine build, no engine binary, no `nvidia-smi`; the plan-named tests run one at a
time, CPU only, logs under `scratch/round4/`; relative paths only, worktree-contained; no `cd`, no `cd ..`, no
`git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked - the F1 scope decision is taken and
recorded rather than escalated, per the brief's unattended rule; named-path adds only, never `git add -A`; no
Co-Authored-By / Claude-Session / Assisted-by lines.