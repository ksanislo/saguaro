# REVIEW-RESULT - nits-136-a (local agent, read-only)

MERGE

`git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` is five commits and three files, +365 lines,
documentation only (`git diff --stat`): REPORT-ik3-inkling-64k-oom-hip.md (added 1d61c766b, wording edited
by the two nit commits ad56ec69c + 1285f8594), REVIEW-RESULT.md (the ik3 review, cbe5175a6), and
REPORT-nits-136-a.md (9f980010a). No code. I re-verified every claim the report makes against the tree and
the history, re-ran both CPU checks the plan names, and confirmed each Part 2 skip against the plan's rule.
No finding owes action; one INFO is recorded below.

## Part 1 - the two ik3 LOW fixes

- Both commits touch only their named path (REPORT-ik3-inkling-64k-oom-hip.md), wording only, one nit per
  commit, as the plan requires (`git show --stat` on ad56ec69c and 1285f8594: one file each).
- **L1's new text** (REPORT-ik3-inkling-64k-oom-hip.md:37-42) matches the code line for line:
  - The floor is computed unconditionally: src/ik2/ik2_main.cu:693
    `const size_t floor_b = ik2plan::kv_grow_floor(0, work_need, kv_lazy_work_have(M));` sits after the
    `#endif` of the `#ifdef MAYA_USE_HIP` block (which ends at :692).
  - On CUDA `work_need = 0` (src/ik2/ik2_main.cu:691, the `#else` arm) and `kv_lazy_work_have` returns 0
    (:3265, the non-HIP twin; the HIP arm is :3263).
  - `kv_grow_floor(0, 0, 0)` = `kKvGrowRoom` (64 MiB, src/ik2/ik2_plan.hpp:82) + `kBlasFallbackSlack`
    (128 MiB, :83-84) = 192 MiB (:85-87); the slack's comment names cuBLAS at :83 ("hipBLAS / rocBLAS /
    cuBLAS workspaces"), so the report's scope claim holds.
  - The pre-fix floor was a flat 64 MiB: 0ff044f33's diff removes
    `const size_t floor_b = (size_t) 64 << 20;` (present at 0ff044f33^:src/ik2/ik2_main.cu:629) and puts
    the kv_grow_floor call in its place - re-verified against 0ff044f33^ directly.
  - "a CUDA grow now keeps 128 MiB more free ... can now fail the request with the message" is consistent
    with short_of() asking for need_b + floor_b (src/ik2/ik2_main.cu:705-709); conservative, not a bug.
- **L2's new text** (:31-36) matches the code:
  - kv_take can give partially and still return true: it returns false only when `freed == 0`
    (src/ik2/ik2_main.cu:2570-2576, the "nothing left to give" sentence), so a partial give (0 < freed <
    bytes) returns true at :2596; the walk stops at each pool's take_plan floor
    (`std::max(P.n_load / 4, 1)`, :2427-2429; "at the floor, or too small" :2430), and the comment at :742
    says "the walk ends at the floor" - inside the cited :741-743.
  - If the commit then lands, the grow proceeds: the failure block (:739-752) returns false only when the
    commit was refused twice; a landed commit falls through to the zeroing and `return true` at :786, i.e.
    the request proceeds with free possibly below floor_b. Exactly the corner the text now discloses.
  - "That corner predates the fix": the pre-fix code had the same shape - the flat floor_b at
    0ff044f33^:src/ik2/ik2_main.cu:629 fed short_of at :644 identically. Accurate.
- The final file reads coherently after both adjacent edits (:28-42 re-read in full; the L2 and L1 clauses
  interleave without duplication or broken sentences).
- The test that pins the floor's terms is still in place and non-vacuous: tests/ik2_plan_test.cpp:260-275
  (kv_grow_floor(0,0,0) == 192 MiB, pending workspace kept, rdna_moe_bytes' arithmetic at the mortar's
  shape, rows not-yet-grown / grown / larger, the 64K card row's floor). Rebuilt and re-run below.

## Part 2 - the five dm1 findings left

- The plan's skip rule ("skip ones marked 'nothing owed' or needing a card") covers all five: I re-read the
  dm1 review (`git show saguaro/q1-dm1-qwen4-dmtp:REVIEW-RESULT.md`) and every disposition is the
  reviewer's own no-action mark, quoted correctly by the report:
  - N1 (dm1 review :77-86): "No action owed for this merge" - the fix would fill the pre-existing gap (no
    Qwen4-35B-A3B models-list entry of its own), which the reviewer deferred to a dedicated later pass.
  - O1 (:87-91): "Not this diff's doing; no action owed now" - the fix sits on unmerged sibling e58b18a35;
    confirmed e58b18a35 is a commit object and NOT an ancestor of HEAD (`git cat-file -t`,
    `git merge-base --is-ancestor`).
  - O2 (:93-98): "nothing to change" - the two layer-index conventions are consistent within each file;
    confirmed src citation engines/qfn/include/strata/core/dmtp.hpp:9 ("layers 1, 11, 21, 31", 1-based) vs
    engines/qfn/tools/qwen4_dmtp/dmtp_ref.py:18-19 (target_layer_ids 0, 10, 20, 30, 39).
  - O3 (:100-102): "The rebuild-needed substance is unaffected" - the 774-vs-776 figure note.
  - O4 (:104-108): "consistent, no action" - both setup invocation forms exist and match their docs.
- The tree facts the report records for N1's possible later pass check out: tools/qwen4/models.json:33-38
  names Qwen4-35B-A3B (repo Qwen/Qwen4-35B-A3B) with "license": "apache-2.0" at :38, and LICENSE.qwen4 at
  the repo root is the Apache-2.0 text (first lines re-read).
- Branch shape: saguaro/q1-nits-136-a2 exists at exactly 8689ed3f3 = the tip of saguaro/q1-dm1-qwen4-dmtp,
  with no commits on top (`git rev-parse` both; the branch's reflog carries one entry, "branch: Created
  from saguaro/q1-dm1-qwen4-dmtp"). The plan's second worktree (../saguaro-q1-nits-136-a2) lies outside
  this worktree and the run rules forbid writing there; the report discloses the deviation, and the HEAD
  reflog confirms the in-place `checkout -b` to 8689ed3f3 and back with no commit between (moving to a2 at
  HEAD@{2}, back at HEAD@{1}). Accepted: the named branch is at the right tip and ready for the manager.
- The dm1 report's seven-item manager GPU list stands unchanged (REPORT-dm1-qwen4-dmtp.md at the dm1 tip,
  :131-151: dmtp_check on a card with split taps equal per row; acceptance + solo decode vs MTP on
  T4/4-card/P40/9070 XT; the interleaved + end A/B under agent load; the round-cost profile; the split's
  P2P check; a full sm_75 + HIP rebuild; batch DMTP as feature work) - the report neither adds to nor
  removes from it, correctly.
- The report's account of why the two dm1 guard modules were not run is accurate: the dm1 review verified
  them by inspection, not execution (its words: "the only execution was the CPU-only py_compile above",
  dm1 REVIEW-RESULT.md:135, and :29-30 "verified them by inspection instead of re-running"), and this run
  edits no file they guard (the diff touches no README or docs file - N1 left).

## Brief checklist

- **Correctness bugs - none.** The diff carries no code; every code citation in the two nit commits and in
  REPORT-nits-136-a.md re-opens verbatim at the line numbers above.
- **Behaviour with the feature OFF - unchanged by construction.** No code path is touched; the ik3 review's
  OFF analysis (kv_grow's early return at src/ik2/ik2_main.cu:664 when elastic is off) is untouched by a
  docs-only diff.
- **Locks / threads / stdout interleaving - not engaged.** No code changed; the diff adds no lock, thread
  or output line.
- **Generated file - untouched.** serve/qfn_engine.py is in none of the five commits (`git diff --stat`
  shows the three .md files only); no regeneration needed, the extract rule was not engaged.
- **Tests that really exercise the change - yes, for the arithmetic the wording describes.** The change is
  wording; the floor terms it describes stay pinned by tests/ik2_plan_test.cpp:260-275, which I rebuilt and
  re-ran (below). The constants re-verified here independently: 64 + 128 = 192 MiB
  (src/ik2/ik2_plan.hpp:82-83).
- **Paths outside the repo - none written; the mentions are records or disclosures only.**
  ../saguaro-q1-nits-136-a2 (the plan's worktree path, deliberately not created), ~/scratch/ik3/build and
  /data/llm/saguaro-ik3/build-ik3 (where the plan's builds ran on mortar/mangonel - records, already
  accepted as such by the ik3 review), ../src/ik2/ik2_plan.hpp (the test's own include). The only working
  material is scratch/ (git-ignored, .gitignore:22), whose contents match the report's Files list.
- **Secrets - none.** Scanned the whole diff; the only "secret"-shape hits are the ik3 report's quoted
  needle-passphrase sentence and the ik3 review's own checklist wording.
- **Report accuracy - all procedural claims re-verified.** Exclude lines via `git check-ignore`:
  PLAN-nits-136-a.md at info/exclude:902, REPORT-nits-136-a.md at :903 (the report's "line 903" is exact),
  REVIEW-RESULT.md at :42; the PLAN is uncommitted (`git ls-files` returns nothing for it) while
  REPORT-nits-136-a.md is tracked (force-added, the house way). The fast-forward from ec20e9978 (branch
  created from saguaro/dev, reflog) brought in exactly the ik3 branch's two doc commits
  (`git log ec20e9978..cbe5175a6` = 1d61c766b + cbe5175a6, nothing else). No attribution lines in any of
  the five commits (trailers and bodies scanned, empty). Named-path commits only. The ik3 review's "GPU
  tests left to the manager: none outstanding" (REVIEW-RESULT.md at cbe5175a6, :121) stands as the report
  says.

## Info (no action owed)

- REPORT-nits-136-a.md:114 describes the task branch as "ik3 tip cbe5175a6 + the two nit commits"; the
  branch also carries the report commit itself (9f980010a), which the same section discloses as "Written".
  Self-referential and harmless - noted for completeness only.

## Tests run / GPU tests left to the manager

- Run, CPU-only, one at a time - exactly the checks each review ran:
  - ik2_plan_test (Part 1's named module): `g++ -std=c++17 -Wall -Wextra -O1 tests/ik2_plan_test.cpp -o
    scratch/ik2_plan_test` then run -> "ik2_plan_test: ok", exit 0, no warnings.
  - py_compile (Part 2's named check): engines/qfn/tools/qwen4_dmtp/dmtp_ref.py and dmtp_check.py through
    /opt/llm/saguaro/.venv/bin/python with CUDA_VISIBLE_DEVICES empty -> OK, exit 0, bytecode under
    scratch/ (scratch/dmtp_ref.pyc, scratch/dmtp_check.pyc). The worktree's copies are byte-identical to
    the dm1 tip's (`git diff saguaro/q1-dm1-qwen4-dmtp` over both files is empty), so this re-run witnesses
    the same bytes Part 2 checked.
  - Not run: tools/test_readme_models.py and tools/test_docs_new_engines.py - the dm1 review inspected them
    rather than executing them, and this run edits no file they guard (reasoning above).
- No GPU work: no CUDA/HIP binary built or run, no engine, no nvidia-smi/rocm-smi. This host has no nvcc
  or hipcc (`which` empty), so the plan's conditional HIP syntax check never engaged - and no HIP/CUDA code
  changed in the first place.
- Left to the manager: ik3 - none outstanding (the ik3 review's own record, standing at these commits).
  dm1 - the dm1 report's seven-item list stands unchanged (items listed above under Part 2).

## Verdict

MERGE. The diff is documentation only; the two nit fixes are wording that matches the code exactly (every
citation re-opened, both the CUDA floor rise and the partial-give corner verified against kv_grow, kv_take
and the pre-fix source), Part 2's five skips each follow the plan's skip rule with the dm1 reviewer's own
no-action marks, saguaro/q1-nits-136-a2 sits at the dm1 tip with the single disclosed worktree deviation,
both CPU checks are green, and there are no secrets, no out-of-repo writes and no generated-file drift.
The open questions at REPORT-nits-136-a.md:122-126 are addressed to the manager and are appropriately
deferred.