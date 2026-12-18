# FIX-REPORT.md - p3-delete-engine-refusals: round 5, REVIEW-RESULT.md's (a8d254b2d1) findings answered

Review: `REVIEW-RESULT.md` (commit `a8d254b2d1`, round 5), verdict FIX-FIRST, over `git diff 16db01c3af..aec0d46662`
plus the worktree's state. This file is the round-5 fix pass: every finding -> what changed or why not.
Two commits: `8470d670e5` (the plan of record reconciled - F2 fixed, F1's record component fixed) and this
report. No code, test, harness or config file changed anywhere in this pass (`git diff a8d254b2d1..HEAD`
before this report is the plan file only); CPU only throughout; no GPU, no engine build, no engine binary,
no nvidia-smi. Rounds 1-4 FIX-REPORTs are superseded by this file and stay in git history
(`d4b4ad5107` / `f626a2d1f6` / `dd110a1030`+`aec0d46662`).

## F1 (the verdict's basis) - record component FIXED (`8470d670e5`); the deletions stay deferred, and why not

The finding has two halves. The review settled both, and this pass answers each with the action it allows.

**(a) The self-taken re-scope - FIXED in the records, `8470d670e5`.** The review's ground: round 4's answer to
the deferred deletions was a plan re-scope the coder "accepted ON THE MANAGER'S BEHALF" (`dd110a1030`), and an
openly-attributed self-decision is still a coder deferral - the coder editing the acceptance criteria of their
own work is the failure mode the brief's binding rule exists for, so the HEAD plan's RE-SCOPE paragraph is not
a conformance authority. Fixed by committing the worktree's revert: `PLAN-p3-delete-engine-refusals.md` is
back to the manager's original text - the plan in effect when the work started, the one the review grades
against - so the coder's self-taken re-scope is out of the plan of record, and **round 4's self-taken decision
is withdrawn as not the decision of record**. Its history stays in git (`0d54e4c7e2`, `dd110a1030`) and its
content is preserved in `REPORT-p3-delete-engine-refusals.md` and the round-4 FIX-REPORT; the recommendation
lives in this report, where a coder's recommendation belongs, not in the plan.

**(b) The deferred deletions - NOT landed here, and why not.** Every one of rows 1/2/3/4/6/7 was re-verified
first-hand by the review this round (its F1), and the blocking reasons are the review's verified facts, not
this pass's: `give_floor` (def `generate.cpp:17856`) sizes the staging ring - the engine's own comment
`:18136-18138` says the ring's size is the caller's "until p3-grow-path's Broker lands"; no plan-supplied
budget figure exists anywhere in the tree for `SAGUARO_ELASTIC_SLOTS_MIB`'s sizing role (the reads
`:7847/:17983` have nothing to take); `give_tail` (`:19262`) is used only inside `slot_admit_fit`'s refusal
(`:19403-19407`), whose strings drive the admission classifiers (`:22620`, `:30197-30217`) whose pins keep
passing on their literals in `serve/test_batch_admit_fallback.py:401/:413-417`, `tools/release_gate.py:1097/:1116`,
`tools/test_release_gate.py:1306-1307/:1316-1317`; the finish words outside the slice (`:19796/:20471/:29474`)
are grow-path's carried M2; item 1's 24 grep hits are every one in the disclosed set owned by
p3-delete-solo-session / p3-delete-qe-refusals (real `ref/P3-BREAKDOWN.md` rows `:108-109/:115/:129`). Landing
them here would leave the staging ring unsized, size the slot table by nothing, silently disable a pinned
classifier, and violate the plan's own governing constraint "delete only what the P3 paths have replaced;
nothing new" - the review's option 2, which the review itself holds fails on these verified costs. The review's
verdict on this half is explicit: "a fifth coder round cannot resolve it"; the call is the manager's. This pass
does not re-take it (that is what (a) un-did) and does not land the deletions (that is option 2's verified
failure); it records the ask:

- **Option 1 (the coder's recommendation): accept the re-scope as the manager's own plan update.** The review's
  own words on the technical state: "the code and the pin are sound, and if the manager accepts the re-scope
  (option 1 of round 3's three) the branch is mergeable as it stands." The re-filed rows close when
  grow-path step 2 / p3-delete-solo-session / p3-delete-qe-refusals land. If the manager takes this option,
  the plan update is the manager's to make (or to order made in the manager's name); this branch's code needs
  nothing further.
- Option 2 (require the deletions here): fails on the review's verified costs above.
- Option 3 (re-sequence behind grow-path step 2): outside this branch - the Broker `4b736da5f0` and tip
  `f92329d0b3` are not ancestors of base (re-verified by the review), and the plan does not ask for that merge.

Conformance, against the original plan (the plan of record as of `8470d670e5`): rows 5/8/9/10 done (the slice
`1d7ea3545c`, the pin's lineage, the run list below, `64bc9c1e3d`); rows 1/2/3/4/6/7 deferred pending the
manager's scope call - the review's table, unchanged by this pass except that the plan now carries no
coder-authored acceptance criteria and the records tell one story.

## F2 (new, records) - FIXED, `8470d670e5`

The review found round 4's reconciliation claim false: `git status` was NOT clean, the worktree carried
`PLAN-p3-delete-engine-refusals.md` modified-uncommitted reverted to its pre-re-scope text (mtime after both
round-4 commits), HEAD and the worktree telling two stories. Fixed by committing that revert: the plan now
exists in exactly one committed state, HEAD and the worktree carry the same (original) plan, and `git status`
is clean (verified after the commit). The direction chosen is the original text, for the reasons in F1(a): the
review grades against the original plan, and the reconciliation must not leave the coder's self-edit as the
plan of record. The round-4 FIX-REPORT's I5 claim ("git status is now clean and the plan exists in exactly one
state") is corrected here: it was false at review time; it is true again as of `8470d670e5`, in the original
direction rather than the re-scope's.

## N4 (carried, LOW, not this job's file) - NOT changed, and why not

`tools/engine_lines.py:59` builds extracted engine statements as `-std=c++17`. Declined again, for the reasons
the review itself records and adds to: the review marks it "carried unchanged", "correctly declined twice by
the coder", "for the harness owner"; the harness is shared (`serve/test_batch_admit_fallback.py` uses it too),
and the plan's run clause (run ONLY the pin + check_env_ban + the stdout lint - and the brief's "run ONLY the
test modules the plan names") forbids running that other consumer here, so a `-std=c++20` switch could not be
verified against it - C++20 is not a safe superset for arbitrary C++17 fixture code (e.g. `u8""` literals
becoming `char8_t`), so the change carries a real, unverifiable-here risk of silently breaking a shared test;
and changing a shared harness under a deletion job would be "new", violating the same plan constraint that
scopes the deletions. The pin (the only plan-named consumer of the harness) is re-run green below under the
unchanged flag, confirming the latent-only status the review states. For the harness owner.

## I1-I8 (info) - no action per the review

I1 (round 4 changed no code) - true and still true of this pass: `git diff a8d254b2d1..HEAD` is the plan file
plus this report; the engine code stays byte-identical to the state rounds 2-3 verified. I2 (the deleted
`qsa_*_pin_failed` calls are pure atomic loads) - no action; the review's verification stands. I3 (the engine
diff is exactly one hunk `19535-19545`) - no action. I4 (generated-file rule trivially satisfied) - honoured
again: this pass changed no file under `serve/`, `tools/saguaro/` or `config/`. I5 (no test changed from
answered to refused) - no action; the pin re-run green below. I6 (no out-of-tree paths, no secrets, no
attribution trailers) - honoured again (Process below). I7 (the pin's teeth probed with the review's own
mutations, all CAUGHT) - no action; the tree was untouched by that probe and by this pass. I8 (every citation
verified) - no action.

## Verification - the plan's run list, one at a time, CPU only (logs under `scratch/fix5/`)

- `tools/test_delete_engine_refusals.py`: **12/12 OK rc 0** in both forms - standalone (`pin_standalone.txt`)
  and `-m unittest` (`pin_module.txt`). The fixture's host-compiler build and run are CPU only; no engine build.
- `tools/check_env_ban.py`: **rc 0** - "env ban: 3116 reads, all in the allowlist (2263 pairs)" (`env_ban.txt`),
  identical to every prior round; `config/env_reads_allow.txt` untouched (no env read of a deleted name was
  removed - the deleted stderr only NAMED the vars in message text).
- `tools/lint/stdout_lint.py`: **rc 1, 9 failures** (`stdout_lint.txt`) - all pre-existing, identical to the
  review's log: `generate.cpp:4337/4339` (the `--plan-json` `fputs` dump, outside the job's single hunk,
  byte-identical to base) and the eight sibling P3 test files (no diff in the range). None from this job; no
  allowlist entry added - that would be "new".

This pass changed no code (above), so these figures confirm the tree rather than re-prove it - the same
position as round 4's pass, and the figures match the review's re-run exactly. `serve/test_batch_admit_fallback.py`
was NOT run - not plan-named, and correctly so.

## GPU work owed (the manager's; nothing GPU was run in this pass)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- **The engine build / link** is still unproven for this slice on any backend: the CPU tree cannot link the
  engine (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` and the fixture's host-compiler
  build. The manager's toolkit build is the first real check.
- **The blocked remainder** when the manager's scope call lands and grow-path step 2 (or the re-filed jobs)
  lands it: rows 1-4 and 6 of the review's table (`SAGUARO_ELASTIC_SLOTS_MIB` reads, `give_floor`, `give_tail`,
  `slot_admit_fit`'s refusal, the finish words), then row 7's grep post-condition closes together with
  p3-delete-solo-session / p3-delete-qe-refusals, with the `config/env_reads_allow.txt` update when the budget
  reads go.
- grow-path's own owed list (its round-4 review) stands independent of this job.

## Rules checked

CTX-1 (ref/SPEC-saguaro.md:35), MEM-8 (:56), VER-3 (:290), the ERR set section 7 Removed (:179, :186-187),
ARCH 5.4 (ref/ARCH-saguaro.md:582) - all verified present and DECIDED by the review (its I3/I8); the plan's
governing constraint "delete only what the P3 paths have replaced; nothing new", which is the basis of F1's
"why not" and of N4's decline.

## Process

No code edited; no GPU, no engine build, no engine binary, no `nvidia-smi`; the plan-named tests run one at a
time, CPU only, logs under `scratch/fix5/`; relative paths only, worktree-contained; no `cd`, no `cd ..`, no
`git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked - the F1 scope decision is recorded as
owed to the manager (this report, option 1 recommended) rather than re-taken by the coder, and the plan of
record carries no coder-authored acceptance criteria; named-path adds only, never `git add -A`; no
Co-Authored-By / Claude-Session / Assisted-by lines.