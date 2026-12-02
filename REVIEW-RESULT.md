# REVIEW-RESULT - U90-PREVIEW (read-only upstream analysis), diff 3cc532d4..HEAD (f8cf38ad1)

MERGE-WITH-NITS

## Scope and shape (clean)

The whole diff is the report itself: `git diff --name-only 3cc532d4..HEAD` = `REPORT-u90-preview.md`
only (+347), in four commits (steps 1-4). No source, no build file, no generated file: `serve/qfn_engine.py`
untouched (its source `engines/qfn/` untouched), so the OFF-path / byte-identical-paths, lock-nesting,
thread and stdout-interleaving checks are vacuous for this diff. The plan named no test module and no
code change, and the report claims none was run - consistent: nothing was built, no GPU was touched, no
test module is available to re-run. No secrets (the added lines carry no credential shapes; the only
absolute path in the pass is in the *plan*'s line 9, not in the diff). Commits carry no Co-Authored-By /
Claude-Session / Assisted-by trailers. The report was force-added past the shared `info/exclude`
`REVIEW-RESULT.md`/`REPORT-*.md` patterns, the house way.

## What I re-derived (the report's load-bearing claims hold)

Merge state: `git merge-base HEAD v1.1.90` = `3ab51d48c` = v1.1.88 exactly, v1.1.88 an ancestor of HEAD,
VERSION `1.2.6-dev`, tags v1.1.88/89/90 = 3ab51d48c / c9f556014 / aad6b12c5; `v1.1.88..v1.1.89` = 9
commits, `v1.1.89..v1.1.90` = 11, together exactly the 20 SHAs of `ref/upstream-v1190-commits.txt` (20
lines) (:11-13, :21, :35).

The trial merge, re-run without touching the worktree (`git merge-tree --write-tree HEAD v1.1.90`, then
`git merge-file` on the stage blobs; output in `scratch/review-u90/`): **exactly 23 conflicted paths =
21 content + 2 modify/delete**, the same 23 paths as the report's list (:93-153), 46 files touched by
the range so 23 clean, and the report's clean-merge lists (:74-83) enumerate exactly those 23. Per-file
hunk counts I reproduce: saguaro.py 14, `src/ik2/ik2_main.cu` 51, `tests/ik2_kernels_test.cu` 7,
`serve/model_pull.py` 3, `serve/models.py` 2, `CMakeLists.txt` 2, `docs/SETTINGS.md` 2,
`src/ik2/ik2_kernels.cuh` 2, and 1 for the rest; `src/ik2/ik2_off.cuh` really is a whole-file block (one
389-line hunk over a 198-line ours / 190-line theirs file); `docs/SETTINGS.md` hunk 2 is theirs 684 lines
against ours 0 (:104's "684-line"); `src/core/glm_prefill.cu`'s single conflict is comment-only and the
MFMA code hunk auto-merged (merged tree 84558434d, `glm_prefill.cu`: `if (want_mfma &&
gb::mla_mfma_supported())`). Rename detection confirmed: saguaro.py's stage-1 blob is `v1.1.88:maya.py`
(3185f85ce), i.e. upstream's maya.py hunks land as content conflicts in saguaro.py, not modify/delete
(:68-69). Both modify/delete paths are absent from HEAD and untouched on dev since the merge-base (empty
`git log 3ab51d48c..HEAD --` for both) (:149-153). Clean-merged content really landed under upstream
names: `include/maya/gpu_kernel.h`, `include/maya/sycl_compat/{cuda_runtime,cublas_v2,cuda_fp16,cuda_fp8}.h`
+ `intrinsics.hpp`, `src/platform/sycl_onemkl_shim.cpp`, `tests/sycl_compat_test.cpp`,
`tools/test_setup_intel.py`; `serve/server.py`:3297 `not in ("metal", "intel")` + :4728 the intel
telemetry flag; `serve/telemetry.py`:817 `_WinIntelGpu` / :839 `_IntelDrm`;
`src/kernels/cuda/glm_batch.cu`:1914 `mla_attn_mfma_kernel`; the `__CUDA_ARCH__ < 700` guard in
`src/kernels/cuda/glm_dsa_indexer.cuh` (6e78dc064) and 070e0d2c4's 4-line `__builtin_memcpy` in
`pack_act16` (`src/hy4/hy4_vision.cu`:67); `THREE_SCENE_PROMPT` in `serve/web/turbo-core.js`.

Rename layer: `MAYA_SYCL_PROF/GEMM/EVENTS` and `MAYA_ENABLE_SYCL`/`MAYA_SYCL_ONEMKL`/`maya_sycl_runtime`
are real v1.1.90 names (CMakeLists.txt:82-105); `"maya (Intel):"` really has exactly 2 sites
(`include/maya/sycl_compat/cuda_runtime.h`:232, `src/ik2/ik2_main.cu`:10633) and no rule today;
`tools/test_setup_intel.py`:92 `import maya`, :108 `maya.HIP_ARCHS`, `self.maya` x5 - no NAMES rule
touches them (the rules at `tools/saguaro/rename_rules.py`:186-198 match `maya.py`/`maya.sh`/`maya-
nightly`/`maya-vision-`-style texts only); CMakeLists' 154 `MAYA_` lines confirmed. 22 of the 23 listed
bare `IK2_*` names are new in v1.1.90 and absent from dev (:246-250; `IK2_TEST_XE_*` resolves to
`IK2_TEST_XE_Q8_ONLY`/`IK2_TEST_XE_ATTN_ONLY`), and dev's renamed exception
`SAGUARO_IK2_LANE_NUMA` is where the report says (`src/ik2/ik2_lane.cpp`:623,
`src/ik2/ik2_main.cu`:6204).

PR refs: refs exist to #1470; newer than #1441 they are exactly the 22 named, and the 7 gaps (#1444
#1447 #1448 #1451 #1458 #1459 #1469) really have no refs (:256-268); none is an ancestor of v1.1.90 and
`git cherry v1.1.90 origin/pr/<n>` emits no `-` line for any of the 22 (so none is patch-identical);
fork bases check out exactly as stated - #1442-#1449 at v1.1.88, #1450-#1464 at c9f556014, #1465-#1470
at aad6b12c5 (via `merge-base origin/pr/<n> v1.1.90`); pr-eval-3's four (#1412 #1413 #1417 #1428) are
not in v1.1.90 either. Per-file 3-way of every PR's own hunks onto dev (scripted, blobs only) is clean
for all 22 except the modify/delete shapes the report names: #1449's `maya.py`, #1457's
`serve/ling_vision.py` + `serve/test_ling_vision.py`, #1466's `serve/test_prompt_memo.py`, #1468's
`src/ds4/ds4_rhelper.inc`. Every env knob the PR table cites exists in that PR's own diff (#1442 exl3,
#1443 `GLM_DFLASH_FUSED`/`_GRAPH`, #1446 `GLM_CPU_PIN_1S`/`GLM_X3_OVERSUB` both off, #1449 gfx90a
wave64 + product_name, #1450 `DS4_PEER_VMM`/`DS4_HIP_PEER_AR_DECODE`, #1453 `IK2_PEER_DIRECT_SIGNAL`,
#1454 `IK2_PFX`, #1456 `MPOL_LOCAL` + `IK2_NUMA_BALANCE` opt-out, #1460 `DS4_TPS`, #1461 `DS4_HC_MSN`,
#1462 `DS4_ROUTE_WARP`/`DS4_X_EARLY`/`DS4_PUB_FOLD`/`DS4_ROUTER_ROWS`, #1463 `DS4_KV_ONE`/`DS4_FIN_FOLD`,
#1464 `DS4_ATTN_PF`, #1465 `IK2_IQ_FAST` (on unless =0), #1467 `DS4_PIPE`), and #1466's premise checks:
dev's `serve/` has zero `prompt_memo`/`PromptMemo` hits while v1.1.90's has the class
(`serve/server.py`:2832) and its use (:3277). Dev-side features the section-2 "ours brings" list cites
are all present (ik2_main.cu: `SAGUARO_IK2_PF_GPU1` x8, `SAGUARO_IK2_HOST_STAGE` x4,
`SAGUARO_IK2_ALLOC` x6, `SAGUARO_IK2_LT_STORE` x3, `kv_take` x30, `g_two` x58, `keepread` x7, `P125l`
x10; `src/ik2/ik2_pascal.{cu,cuh}`), and the hunk-number citations match the coder's own dumps in
`scratch/u90-preview/*.hunks.txt` (hunk 17 = PF_GPU1, hunk 45 = elastic pools + `kv_take`; 51 / 65 / 14
/ 7 hunks).

## Findings

1. MEDIUM, `REPORT-u90-preview.md`:286 (#1464 row) and :337-338 (open question 6): `DS4_ATTN_PF` is
   described as read-ahead "**by default** on HIP", "**default on**", and OQ6 asks whether to land it
   "with the default flipped off". It is opt-in: the PR's own code initialises `int attn_pf = 0;` and
   only reads the env var when set (`scratch/u90-preview/prs/pr1464.diff`:152, :161), and the PR's
   SETTINGS row says `MAYA_DS4_ATTN_PF` | off (0) | (:9). Nothing else in the row is wrong, and "later"
   stays the right verdict (it still wants the 9070 XT A/B), but the default-flip risk and OQ6 as posed
   do not exist - fix the row (and drop OQ6) before this feeds the merge plan.
2. LOW, `REPORT-u90-preview.md`:71 "The 150 conflict hunks" (repeated in the step-2 commit message):
   the report's own per-file numbers sum to 161 (1+1+2+1+2+1+1+1+2+1+1+1+1+1+7+2 = 26 small + 14
   saguaro.py + 3 model_pull + 2 models + 51 ik2_main.cu + 65 ik2_kernels.cu), and my ort re-run gives
   163 (README.md is 3 hunks, not 2; `ik2_kernels.cu` 66 by my method against the dump's 65; every other
   count matches). The merge's hunk work is understated by ~8% - the four-big-files estimate is what the
   manager sizes the u90-merge branch by.
3. LOW, `REPORT-u90-preview.md`:211 (and the step-3 commit message) "No collisions: no `SAGUARO_SYCL_*`
   exists in our tree": `SAGUARO_SYCL_BIN` is a live dev setting - `docs/SETTINGS.md`:2233 and :2326,
   `engines/qfn/serve/server.py`:3904 and :3908, generated `serve/qfn_engine.py`:3427 and :3431
   (introduced by 3e0ef5fd6). It does not collide with the three names being renamed (PROF/GEMM/EVENTS),
   but the sweep as written is false and the `SAGUARO_SYCL_` namespace is already dev-owned (an Intel
   launcher script for the qfn engine), which is worth knowing when upstream's SYCL settings arrive.
4. LOW, `REPORT-u90-preview.md`:246 lists `IK2_ATTN_MMA` among the bare names "all absent from our tree
   today (collision sweep run: nothing)". It is not: dev carries it as `SAGUARO_IK2_ATTN_MMA`
   (`src/ik2/ik2_main.cu`:3595, :4958, :10983) and the bare spelling is upstream's since before v1.1.88
   (`v1.1.88:src/ik2/ik2_main.cu`:9593). So it is not a new knob, and :247-250's "one dev exception" is
   two (IK2_LANE_NUMA and IK2_ATTN_MMA) - the SETTINGS delta must not land a bare `IK2_ATTN_MMA` row.
5. LOW, `REPORT-u90-preview.md`:213-214: of the three macros named, only `MAYA_USE_HIP` is carried on
   dev (cmake/hip_backend.cmake, include/maya/...): `MAYA_USE_SYCL` and `MAYA_LAUNCH` have zero hits in
   HEAD (MAYA_USE_SYCL arrives with v1.1.90; `MAYA_LAUNCH` exists only in upstream files, e.g. the
   deleted `tests/ik2_mail_test.cu`). The recommendation (compile-time macros, not env names, leave them)
   still stands; the cited evidence does not.
6. NIT, `REPORT-u90-preview.md`:217 cites `cmake/saguaro_old_names.cmake` for the main tree's kept
   `MAYA_ENABLE_*` options: that file is `engines/qfn/cmake/saguaro_old_names.cmake`; the main tree's is
   `cmake/maya_old_names.cmake` (`docs/DIVERGENCE.md`:751 says exactly this split).
7. NIT, `REPORT-u90-preview.md`:221-228 recommends adding `maya_sycl_runtime`/`maya-onemkl` to
   "`rename_rules.EXC_TEXT` beside maya_kernels/maya_mmq". maya_kernels/maya_mmq are *not* EXC_TEXT
   entries: they are kept because no NAMES rule matches CMake target names
   (`tools/saguaro/rename_rules.py`:181-183 comment; the rules at :186-198), while EXC_TEXT (:242+) is
   the list of old-name mentions that must stay and be **reported** by `--check`. The conclusion (keep
   the two target names) is right; an EXC_TEXT entry is the wrong mechanism and would add `--check`
   noise.
8. NIT, `REPORT-u90-preview.md`:13 ":9 in v1.1.89 @ `4967f88ca`" and the v1.1.89 table (:24-33): the tag
   `v1.1.89` is c9f556014 (4967f88ca is its parent, the VERSION/CHANGELOG bump), and the table says
   "oldest first" while placing c9f556014 before its own parent 4967f88ca. Counts (9/11) and the rows
   themselves are right.
9. NIT, `REPORT-u90-preview.md`:151 "theirs' changes are one line each" for the two modify/delete files:
   `tests/ik2_mail_test.cu` is 1+/1- (the `MAYA_LAUNCH` hunk) but `tools/test_port_portability.py` is
   4+/3- across three edits (the sycl_compat skip dir, `__builtin_LINE`, `MAYA_USE_SYCL` +
   `MAYA_GPU_PORTABLE` in NON_MSVC).
10. NIT, `REPORT-u90-preview.md`:39 "maya.py +284" for ca6337556: that commit touches maya.py 268+/16-
    (the setup.py figure +142 is exact). Also `:288`'s "(0 hits; upstream v1.1.90 has 6)": dev 0 is
    right, v1.1.90 has 2 `PromptMemo` lines / 38 `prompt_memo` occurrences - 6 is not reproducible, and
    the substantive claim (the fix rides a feature dev lacks) holds.
11. INFO, the step-2 commit message (ba2e48abd) says "30 files clean": the range touches 46 files and 23
    conflicted, so 23 merged clean - the report's own lists (:74-83) enumerate exactly 23, so only the
    commit message is off.
12. INFO, `REPORT-u90-preview.md`:267-268 names `docs/SETTINGS.md` among the PR apply-check exception
    sites; per-hunk 3-way it applies clean for all 22 PRs (the SETTINGS.md conflicts belong to the
    v1.1.90 merge, not to these PRs). Over-cautious, harmless.
13. INFO, side effects that outlive the pass (both disclosed by the report, worth the manager's
    inventory): 22 `refs/remotes/origin/pr/*` refs and the v1.1.89/90 objects landed in the shared
    common dir (`/data/llm/maya/.git`, the repo's own store - plan-authorized, and it is the same store
    this worktree uses), and `rerere.enabled = true` recorded 23 fresh preimages during the trial merge.
    The worktree itself is clean at HEAD and the scratch artifacts the report promises all exist
    (`scratch/u90-preview/{hunks.py,*.hunks.txt,newpr.txt,prs/pr*.diff}` - all 22 diffs). My re-derivation
    added only unreferenced objects and files under `scratch/review-u90/`.
14. INFO, housekeeping: `scratch/card-test-lost-read.sh` from an earlier task and an empty
    `scratch/u90-preview/probe/` still sit in gitignored scratch (same note as the i3 review).

## GPU and tests

Nothing was run here beyond git plumbing and `git merge-file`: the plan names no test module, and no GPU
work was done or is possible in this worktree. The report's section 5 card list stays the manager's:
sm_61 `saguaro-glm` compile after the #1431 fix plus sm_75/sm_70/gfx1201 builds and
`tools/check_hip_compat.py`; the v1.1.89 default-flip rows (`IK2_RECENT`/`IK2_WLEND`/`IK2_KEEP_EST`) on
one-NVIDIA-GPU bus-fetch with greedy-identity and the off-elsewhere confirmations; the 714c47067
per-type kernel SASS/identity compare and benches on T4/P40/V100/gfx1201; the 9070 XT ik2 VRAM +
calibration + NUMA rows, then #1456 and #1465 with greedy identity; Windows rows compile-only; Intel Arc
and MFMA have no hardware in the fleet.

Method: read-only `git` plumbing plus `git merge-tree --write-tree` / `git merge-file` on blobs (the
trial merge was NOT replayed in the worktree), and `git grep`/`git show` on refs; all command output and
temp files under `scratch/review-u90/`. No code edited, nothing outside the worktree read or written by
me, no GPU, no sub-agents.
