# Review of PR-EVAL-3 (ec560a762..7ad2bb437) - verdict: MERGE-WITH-NITS

Scope verified: one commit (`7ad2bb437`), one file, `REPORT-pr-eval-3.md` (+175 lines, no deletions).
No code, no build files, no `serve/qfn_engine.py` (not in the diff), no test run - consistent with the plan's
"No code changes, no GPU" and with the report's own claims (REPORT-pr-eval-3.md:4-5, 143-146). The OFF-behavior,
lock-nesting, thread and stdout-interleaving checks are vacuous for a markdown-only diff. The plan names no test
module, so nothing was run here either; verdicts below were verified with git only.

## Verified sound (the report's load-bearing claims reproduce)

- Base: HEAD parent `ec560a762` = the u87 merge; VERSION says `1.2.5-dev` (REPORT-pr-eval-3.md:9). `v1.1.87` and
  `840462141` are ancestors of HEAD (line 10). `v1.1.88` = `3ab51d48c` exists, is 21 commits after v1.1.87, and is
  NOT in HEAD (lines 13-16) - all checked with `git merge-base --is-ancestor` / `git log v1.1.87..v1.1.88`.
- Ref census (line 26): exactly 825 `refs/remotes/origin/pr/*`; >#1406 there are exactly the 23 listed numbers
  (1407, 1408, 1412-1420, 1422-1428, 1432, 1437-1439, 1441); no refs for 1409/1410/1411 (line 28).
- The 43 old heads (Table B): every one is byte-identical to its `pr-<n>` local branch, and none is an ancestor of
  v1.1.87 or v1.1.88 (lines 29-31) - re-ran all 86 checks. The 43-number set matches pr-eval-2's LATER (35, counting
  1310/1312 separately) + 1.2.6 (7: 1247 1326 1342 1343 1346 1369 1370) + #1243 after-KL set exactly
  (ref/REPORT-pr-eval-2.md table) - no silent drop, #1277 (SKIP) and #1360 ("NOTE for Ken") correctly excluded.
- All cited commits exist: `04cb110ca f6512c89f 314f847af 70cca1d7b f3323ec7e e2bae9e38` inside v1.1.87 (#1407/
  #1408/#1411/#1416/#1395-double, lines 12, 17, 46-48, 53); `7935fc2ae 221bc038f 2f2d9660b 3cea09871 d842b3f77`
  inside v1.1.88 (lines 58-62); `d3b0d484e` (pr-take-2) and `daa88be6d` in HEAD; `0a96d2ac1` vs `daa88be6d` are the
  same-subject pair (line 52).
- Take-now list (lines 128-141) re-checked against `scratch/prs/pr*.diff`:
  - #1417: single hunk `@@ -101,11 +101,13 @@` in `src/ds4/ds4_pool.hpp` (line 54 "ds4_pool.hpp:101" exact), src-only
    apply CLEAN; content matches the description (deadline checked only every 256th spin, wake path untouched);
    `tests/ds4_pool_test.cpp` exists in dev (line 54).
  - #1413: src hunks CLEAN; new `glm_dense_mv.cuh` + 4 call sites in `glm_fast.cu`; gate is
    `__CUDA_ARCH__ >= 800` + 163,840 B smem opt-out `MAYA_GLM_DENSE_MV=0` - so T4/P40/V100/AMD stay on the old mv
    kernels exactly as line 50 claims; the SAGUARO_ rename note (line 132) is needed and flagged.
  - #1428: full diff applies CLEAN; env names are `DS4_EXL3_NT` / `DS4_EXL3_NT<dev>` with no MAYA_ prefix
    (line 136's "already carries no MAYA_ prefix" verified in the diff's getenv lines).
  - #1412: the PR's `serve/test_server.py` addition is exactly 66 lines (line 49); our exposure citations hold -
    GLM `<arg_key>` parsing in `serve/frontend.py` (constants at :771, value handling at :945-950, the ":947-950
    region") and the `glm_effort` gate at `serve/server.py:6755`.
- Conflict citations reproduce exactly: #1402 fails at `src/core/glm_fast_path.cu:1300` (line 79), #1307 CMake hunk
  fails at `CMakeLists.txt:1009` (line 99). #1310/#1312/#1316 apply CLEAN to dev now (line 107) - reproduced.
- Ling state: `c0f0d0860` (#1342 fix) is on `saguaro/q1-l3-ling-cpu-pascal-hip` (line 114); none of the L0-L3
  branches or `saguaro/q1-pr1369-ling` is merged into dev (line 22); `SAGUARO_GLMD_MLA_DEC_RDNA` present on L3
  (line 113).
- Paths/secrets: no secrets anywhere in the diff. Only outside path mentioned is the sanctioned origin location
  `/data/llm/maya/.git` (the plan itself, PLAN-pr-eval-3.md:4). Analysis artifacts all under gitignored `scratch/`
  (.gitignore:21; the files exist). The `REPORT-*.md` exclude is in the shared gitdir's `info/exclude:28`
  (shown by `git check-ignore -v`), so the force-add at line 38 is the documented house way (ref/REPORT-pr-eval-2.md
  is committed the same way). The fetch wrote refs into the shared gitdir - that is the plan's own command, and the
  v1.1.88 tag arrived by git's tag auto-following through the PR heads stacked on it (#1437/#1438/#1439/#1441), not
  by an extra network call; the report discloses this honestly (line 146).

## Nits (report accuracy only; none changes a verdict)

1. REPORT-pr-eval-3.md:77 (#1406 row): "still conflicts at `ik2_kernels.cu:9520`" does not reproduce -
   `git apply --check scratch/prs/pr1406.diff` fails first at the `src/ik2/ik2_kernels.cu` hunk based at :1627, and
   `--3way` conflicts across :1627-:94xx; no hunk is based at :9520 (nearest hunks :9482/:9427). The LATER verdict is
   right; the line number should be :1627.
2. REPORT-pr-eval-3.md:66 vs :32-33: #1437's "4.5k lines" matches the diff against `840462141` (4,557 insertions),
   not the v1.1.88 fork point the Method says it used for the four stacked PRs (3,308 insertions). Pick one basis.
3. REPORT-pr-eval-3.md:55-57: "#1418 ... its two commits are inside #1420" - the #1418 head is literally an ancestor
   of origin/pr/1420, but the #1419 head is not; #1420 carries a rebuilt equivalent (`75c852d61`). Content claim
   holds; ancestry wording is loose. (#1419's full diff also applies CLEAN standalone, stronger than line 56 says.)
4. REPORT-pr-eval-3.md:10: "v1.1.87 and origin/main (`840462141`) ... are both ancestors of HEAD" was true when the
   report was committed (05:23:38) - the `origin/main` reflog shows it fast-forwarded to `3ab51d48c` (v1.1.88) at
   05:25:07 by a periodic `fetch -q origin --tags` outside this pass. As of this review origin/main is v1.1.88 and is
   NOT an ancestor of HEAD; re-verify that line if it is quoted later.
5. REPORT-pr-eval-3.md:63: #1427 "1.2k lines" understates the diff (1,321 insertions + 707 deletions ~2.0k); the
   ranking claim ("biggest GLM change of the batch") still holds among the new GLM PRs.
6. REPORT-pr-eval-3.md:113: #1346's head `2537610b6` is not an ancestor of the L3 branch - it landed as a renamed
   cherry-pick. The row's own "byte-for-byte under renames, per the L3 review" wording covers this; only the header
   word "landed" could mislead an ancestry-checker.

## GPU / card work left to the manager (nothing owed by this pass - none was run here, none is owed by the report diff)

- pr-take-3 follow-ups (REPORT-pr-eval-3.md:149-152): #1417 lane profile (perf only); #1413 sm_75 glm_fast build +
  HIP check (CPU-only builds); #1428 HIP syntax check (CPU-only) then the 9070 XT `DS4_EXL3_NT=1/2/3` A/B; any
  sm_80+ A/B only if such a card joins the fleet.
- Carried forward from pr-eval-2 for the LATER set (REPORT-pr-eval-3.md:153-154): ik2 split A/B on the 2x T4 pair
  (#1405/#1406/#1399/#1415 family), hy4 `--tp 4` A/Bs (#1358/#1373/#1350/#1317/#1432), GLM box A/Bs (#1425/#1427/
  #1441/#1226), #1420 8-conversation concurrency, L3's RX 7000-series run for #1346.

## Process notes

- Commit-per-step: the plan's steps 1-2 are fetch+analysis writing only to gitignored scratch/; step 3 is the report,
  committed once (7ad2bb437) - matches REPORT-pr-eval-3.md:37-38. Commit message carries no Co-Authored-By /
  Claude-Session / Assisted-by lines.
- Reviewer hygiene: this review ran git queries only (plus one `git apply --3way` probe, which touched only the
  worktree and was reverted; `git status` is clean at 7ad2bb437). No GPU, no network, no outside paths.
