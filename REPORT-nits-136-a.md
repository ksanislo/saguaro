# REPORT - nits-136-a: the review nits of the two passed 1.3.6 branches (no GPU)

## Status

Part 1 (ik3, `saguaro/q1-ik3-inkling-64k-oom-hip`): both LOW findings fixed, one commit each, wording-only in
`REPORT-ik3-inkling-64k-oom-hip.md` - L1 `ad56ec69c`, L2 `1285f8594`. The review's one CPU test re-run green.
Part 2 (dm1, `saguaro/q1-dm1-qwen4-dmtp`): branch `saguaro/q1-nits-136-a2` created at the dm1 tip `8689ed3f3`;
all five findings (N1, O1-O4) are the reviewer's own "nothing owed" marks, so per the plan's skip rule none was
fixed and the branch carries no commit; the review's one CPU check re-run green. No GPU, no engine, no
nvidia-smi/rocm-smi, nothing built beyond the two CPU checks below. No code changed anywhere - both parts are
documentation-only.

## Branch and worktree topology (one deviation, forced by the run rules)

- The task branch `saguaro/q1-nits-136-a` started at `ec20e9978` (the ik3 branch's own base, not its tip). It was
  fast-forwarded to the ik3 tip `cbe5175a6` (`git merge --ff-only saguaro/q1-ik3-inkling-64k-oom-hip`) before the
  nit commits, so the branch is "based on ik3" as the plan says and each nit commit is a minimal diff against the
  reviewed report. The fast-forward brings in the ik3 branch's two doc commits (the report `1d61c766b` and the
  review `cbe5175a6`), nothing else.
- The plan asks for Part 2 in a second worktree (`git worktree add ../saguaro-q1-nits-136-a2 ...`). The run rules
  forbid writing any path outside this worktree, and `../saguaro-q1-nits-136-a2` is outside it, so the second
  worktree was NOT created. Instead the named branch `saguaro/q1-nits-136-a2` was created in this worktree
  (`git checkout -b saguaro/q1-nits-136-a2 saguaro/q1-dm1-qwen4-dmtp`), reviewed, and then the task branch was
  checked back out. `saguaro/q1-nits-136-a2` exists at exactly `8689ed3f3` (the dm1 tip) with no commits - the
  manager can move it into a worktree of its own if the two-branch shape is wanted.
- This report lives on the task branch `saguaro/q1-nits-136-a`, force-added past the shared info/exclude line that
  names `REPORT-*.md` (line 903, queried via `git check-ignore`, never read) - the house way; the PLAN stays
  uncommitted, also the house pattern (excluded at line 902).

## Part 1 - ik3 review (REVIEW-RESULT.md at the ik3 tip): per nit

The review found no code defect (the fix `0ff044f33` + `1bef252e2` was re-reviewed line by line and stands) and no
MEDIUM; its two LOWs are both report wording in `REPORT-ik3-inkling-64k-oom-hip.md`. Both fixed, wording only:

- **L1 - FIXED (`ad56ec69c`).** The review: the report's "On CUDA the whole block compiles out (`work_need = 0`)"
  hides that the grow's floor is not HIP-only - CUDA's floor rises 64 -> 192 MiB (`src/ik2/ik2_main.cu:693`,
  `src/ik2/ik2_plan.hpp:82-87`), within the plan's cuBLAS scope but unstated. The report's bullet now says the
  `#ifdef MAYA_USE_HIP` block compiles out but the floor is computed unconditionally (:693), so on CUDA
  `kv_grow_floor(0, 0, 0)` = `kKvGrowRoom` + `kBlasFallbackSlack` = 192 MiB where the pre-fix floor was a flat
  64 MiB (`0ff044f33` replaced `const size_t floor_b = (size_t) 64 << 20;` - re-verified against the commit), a
  CUDA grow now keeps 128 MiB more free than before (tighter reach on an at-the-edge card, where a grow that used
  to land can now fail the request with the message), conservative, within the plan's cuBLAS scope
  (`kBlasFallbackSlack` names cuBLAS at ik2_plan.hpp:83-84), not a HIP-only effect. The arithmetic was re-checked
  against the tree: `kv_lazy_work_have` is 0 on the non-HIP side (ik2_main.cu:3265), `work_need` 0 (:691).
- **L2 - FIXED (`1285f8594`).** The review: "a tier that cannot give that much fails the request with the existing
  message instead of crashing" is true only when the driver also refuses the commit - a partial tier give with the
  commit landing proceeds with free < floor (pre-existing shape, the fix widens the margin); wording only, no code
  action. The report's bullet now carries that qualification at the claim itself: `kv_take` may give partially (its
  walk ends at the floor, ik2_main.cu:741-743) and if the commit then lands anyway (free still >= `need_b`) the
  grow returns true with free < `floor_b` and the request proceeds; the corner predates the fix (the old flat
  64 MiB floor fed `short_of` the same way) and the fix widens the margin rather than changing the shape.
- No other ik3 finding exists (the review has no INFO/NIT/OBSERVATIONS sections beyond L1/L2; its "GPU tests left
  to the manager" is "none outstanding"). Nothing was skipped in Part 1; nothing needs a card.

## Part 2 - dm1 review (REVIEW-RESULT.md at the dm1 tip): per finding

The review's verdict: MERGE-WITH-NITS, "no HIGH/MEDIUM/LOW", one cosmetic nit and four carried observations, all
pre-existing or disclosed. Per the plan's rule - fix every LOW/NIT/INFO the reviewer marked fixable, skip ones
marked "nothing owed" or needing a card - every dm1 finding is skipped, because the reviewer marked each one
no-action. Per finding:

- **N1 (cosmetic) - LEFT.** README.md:127-129's DMTP sentence chains inside the Qwen3.8-Flash-Next bullet because
  the models list has no Qwen4-35B-A3B entry of its own. The reviewer's own disposition: "Optionally, a later pass
  could give Qwen4-35B-A3B its own sentence (with its license - the pre-existing gap) and move the DMTP note there.
  No action owed for this merge." That is a "nothing owed" mark, and the fix it describes is not a wording tweak
  but filling the pre-existing gap (a new models-list entry with a license claim - the reviewer: the current
  placement is "the only place to carry the note without inventing a new entry"). For the record, the tree would
  ground such a pass: tools/qwen4/models.json:33-38 names Qwen4-35B-A3B (repo Qwen/Qwen4-35B-A3B) with
  "license": "apache-2.0", and LICENSE.qwen4 at the repo root is the Apache-2.0 text - but the reviewer deferred
  the entry to a dedicated later pass, so it is left to the manager's call, not done here.
- **O1 - LEFT.** engines/qfn/tools/qwen4_dmtp/dmtp_ref.py:33's DMTP_NPY_DIR default is one dev box's path outside
  the repo. The reviewer: "Fixed on the unmerged win2-drafter-audit sibling (e58b18a35 ...). The manager takes one
  or reconciles ... Not this diff's doing; no action owed now." A manager reconciliation between two branches
  (the fix sits on an unmerged sibling), and marked no-action - skipped.
- **O2 - LEFT.** The two layer-index conventions (dmtp.hpp:9 / dmtp_ref.py:18-19 1-based vs target_layer_ids
  0-based). The reviewer: "consistent within each ... nothing to change." Skipped - nothing owed.
- **O3 - LEFT.** The report's "774 commits past the dm1 base" figure (776 at current HEAD). The reviewer:
  "accurate as of the run's start ... The rebuild-needed substance is unaffected." A figure note, no action.
- **O4 - LEFT.** The two valid setup invocation forms (README's `--setup --draft dmtp` vs MODELS.md's
  `./setup.sh --model qwen4-35b-a3b --draft dmtp`). The reviewer: "consistent, no action." Skipped - nothing owed.
- None of the five needs a card; the dm1 review's GPU list for the manager (the report's seven items: dmtp_check
  on a card + split taps equal per row, acceptance + solo decode vs MTP on T4/4-card/P40/9070 XT, the interleaved
  + end A/B under agent load, the round-cost profile, the split's P2P check, a full sm_75 + HIP rebuild, batch
  DMTP as feature work) stands - neither review added to or removed from it.

## Tests run (CPU-only, one at a time - exactly what each review ran, per the plan)

- Part 1, the ik3 review's one named module, re-run: `g++ -std=c++17 -Wall -Wextra -O1 tests/ik2_plan_test.cpp -o
  scratch/ik2_plan_test` then run -> "ik2_plan_test: ok", exit 0, no warnings (g++ 14.2.0, Debian).
- Part 2, the dm1 review's one execution, re-run: py_compile of engines/qfn/tools/qwen4_dmtp/dmtp_ref.py and
  dmtp_check.py (the repo venv's python, CUDA_VISIBLE_DEVICES empty) -> OK, exit 0; bytecode held under scratch/
  (scratch/dmtp_ref.pyc, scratch/dmtp_check.pyc), as the review did.
- Not run: the two dm1 guard modules (tools/test_readme_models.py, tools/test_docs_new_engines.py) - the dm1
  review verified them by inspection, not by running (its own words: "the only execution was the CPU-only
  py_compile above"), and this run edits no file they guard (the README sentence is untouched - N1 left). No
  other test module was run (the run rule: only the modules the plan/review name).
- HIP: no HIP or CUDA code was changed (both parts are report wording), and this host has no nvcc or hipcc
  (`which` empty), so no GPU syntax check was possible or attempted - the plan's "hip syntax check only if the
  tree has tools for it" is not engaged. serve/qfn_engine.py untouched (no code in either part).

## GPU tests left to the manager

Nothing new. Part 1: the ik3 review leaves none outstanding (the plan's mortar card proof stands at these
commits; the report lists the same batch as an optional re-run witness). Part 2: the dm1 report's seven-item list
stands as the hand-off (listed above under O1-O4's context); this run added to and removed from it nothing, and
ran no GPU command of any kind.

## Files

- Changed: `REPORT-ik3-inkling-64k-oom-hip.md` (two wording commits, `ad56ec69c` + `1285f8594`, named path only
  each; the file was already tracked on the branch via the fast-forward, so no force-add was needed for the edits).
- Written: `REPORT-nits-136-a.md` (this file; force-added past the shared exclude that names it, line 903 - the
  house way; the PLAN stays uncommitted).
- Branches: `saguaro/q1-nits-136-a` = ik3 tip `cbe5175a6` + the two nit commits; `saguaro/q1-nits-136-a2` = dm1
  tip `8689ed3f3`, no commits (nothing owed).
- Scratch (gitignored, working material only): `scratch/ik2_plan_test` (the built test binary),
  `scratch/dmtp_ref.pyc` + `scratch/dmtp_check.pyc`, and the review/report copies read via `git show`
  (review-ik3.md, review-dm1.md, report-ik3-orig.md, readme-dm1.md, models-dm1.json).

## Open questions

- For the manager, from Part 2: (1) N1's optional later pass - give Qwen4-35B-A3B its own models-list sentence
  (the tree's facts: models.json:38 apache-2.0, LICENSE.qwen4 the Apache-2.0 text) and move the DMTP note there,
  or keep the disclosed placement; (2) O1's reconciliation - take the unmerged sibling e58b18a35's DMTP_NPY_DIR
  fix or rewrite it here (the dm1 report's open question 5); (3) whether to keep the `saguaro/q1-nits-136-a2`
  branch shape given the second worktree was not created (run rules) - the branch is ready to move.
- From Part 1: none. The two LOWs are fixed; the ik3 review's own "GPU tests left to the manager: none
  outstanding" stands.

## Run-rules compliance (this run)

Worktree-internal only - no path outside it was read, listed or written (the shared info/exclude queried solely
via `git check-ignore`; the plan's second-worktree path deliberately not created); relative paths only; no cd, no
git stash, no pkill/pgrep -f; no sub-agents; no GPU, no engine, no nvidia-smi/rocm-smi, nothing GPU built; the
two CPU checks above one at a time; serve/qfn_engine.py untouched; named-path commits only (the two ik3 report
edits and this report), no Co-Authored-By / Claude-Session / Assisted-by lines; the fast-forward and the
in-worktree `checkout -b` are the only non-commit git state moves, both disclosed above.