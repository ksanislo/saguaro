# FIX-REPORT - the findings of `REVIEW-RESULT.md` (PR-eval-2, diff 5e5ca2ada..16c0cf627), one by one

Report-only work: the branch still touches no code, no tests, `serve/qfn_engine.py` untouched, nothing merged, no
GPU/server, no tests run (the plan names no module). Four commits: `006ab4b14` (finding 1), `3b2e6115b` (finding 2),
`f6a426d3c` (finding 3), `e41e82661` (a count in my own new text). `REPORT-*.md`/`FIX-REPORT.md` are excluded, so
each was added with `git add -f` and its message says so (finding 4's accepted practice).

## FIX-FIRST

### Major 1 - "One in-scope PR was never evaluated: #1307" - FIXED (`006ab4b14`)

Evaluated exactly as the plan's method asks, then written up:

- **fetched** `git fetch origin pull/1307/head:pr-1307` (head `bd01c1ee5`, 2026-11-27) - the 80th ref, no merge;
- **read** the diff (`scratch/prs/pr1307.diff`, 148 lines: `CMakeLists.txt`, `src/hy4/hy4_main.cpp`,
  `src/hy4/hy4_model.cu`, `src/hy4/hy4_model.hpp`) and the body (`scratch/prs/pr1307.body.md`);
- **apply-checked**: `git apply --check` FAILs (2 of its 6 hunks) - `CMakeLists.txt:1009` (our `maya-hy4` target is
  restructured at `CMakeLists.txt:832` and does not link `src/platform/memory.cpp`, which only `maya_core` at
  `CMakeLists.txt:378` has) and the include block at `src/hy4/hy4_model.cu:24` (our G3 includes sit there); per-hunk
  truth with `patch -p1 --dry-run` on HEAD copies in `scratch/tmp/1307/`: the other 4 land - `hy4_main.cpp:1970`,
  the helper at `hy4_model.cu:180`, the pin pass at `hy4_model.cu:~4901` (just before `HY4_EG_POPULATE` at :4903),
  `hy4_model.hpp:29`;
- **row + verdict added**: `REPORT-pr-eval-2.md:101`, after #1309 (the table is by PR number, so the review's
  "near the #1348/arena rows" is the same hy4 block) - **LATER**: hy4, answers exact (page residency only, and a pin
  replaces the `HY4_EG_POPULATE` background populate), opt-in and off by default
  (`--pin-experts`/`--pin-engram`, `HY4_PIN_EXPERTS`/`HY4_PIN_ENGRAM`, `HY4_PIN_REQUIRE=1`), and it is our live
  read path (the `--tp 4` CPU lane + the Engram table); it waits because dev's build needs the hand port, the author
  measured it on a 247 GB host (145 GB pinned) while ours is the RAM/memlock-tight two-socket box
  (`docs/SETTINGS.md:1140` `RLIMIT_MEMLOCK`, `:1145` locked-mapping NUMA note), and the PR's own body doubts it
  works with no test shipped. Two findings of substance recorded in the row: the pin pass lands **inside
  `if (pk.eg.modules > 0)`** (`src/hy4/hy4_model.cu:4861`), so `--pin-experts` does nothing on a pack with no Engram
  table (same placement upstream), and the engram pin skips the background populate by design;
- **counts corrected** - see finding 2;
- **trail made whole** (gitignored `scratch/prs/`): `pr1307.diff`, `pr1307.body.md`, `state.tsv` 79 -> **80** rows
  (`gh api` state/updated/head/mergeable_state), `apply.tsv` 78 -> **79** rows.

### Minor 2 - "the 66 arithmetic is off by one and is how #1307 fell through" - FIXED (`3b2e6115b`, counts also in `006ab4b14`)

- title `REPORT-pr-eval-2.md:1` and the intro `:5-8`: "the other 66" -> **67**, with the reason stated in place: of
  the 14 PRs the last pass decided only 13 are in today's open list (#1256 closed upstream), so 80 - 13 = 67, and
  the sentence says this off-by-one is how #1307 was dropped; the table now has 67 rows and the set
  `open - carried` equals the table exactly (checked);
- Method `:34-41`: the overstatements made true rather than re-worded - `state.tsv` **80 rows**; **80 refs, 80
  diffs**; bodies for the **68** whose description was read, with the 12 that have none named
  (`1243 1299 1310 1312 1316 1334 1335 1337 1345 1347 1355 1371`) and why; `apply.tsv` **79 rows** with #1335
  disclosed as the one PR never apply-checked, because dev already carries it (`2e8c27a49`) - a stated gap, not a
  claimed uniform coverage.

### Minor 3 - "bare-filename citations where the file lives elsewhere" - FIXED (`f6a426d3c`)

- `:60` (#1402): dev `glm_fast_path.cu:1300` -> dev **`src/core/glm_fast_path.cu:1300`**, as
  `scratch/prs/apply-1402.err:1` records;
- `:63` (#1395 row) and `:164` (TAKE NOW item 6): our `test_inkling2_frontend.py` -> our
  **`serve/test_inkling2_frontend.py`** (file confirmed at that path; the item was re-wrapped at the same line
  width as the rest of the report).

## Nits

### 4 - `git add -f` because `REPORT-*.md` is ignored - NO CHANGE

The review accepts it ("acceptable, noted for the record"); nothing to undo. The four fix commits are in the same
position (the report and this file are both excluded) so they too use `git add -f` on the named file - never
`git add -A` - and say so in the message.

### 5 - the `/sys/kernel/mm/transparent_hugepage/defrag` read on the AMD box - NO CHANGE

Correct as the review says: a card-side follow-up, not a path this pass touched. `:65` (#1391) already frames it as
a read-before-adding-row step, and this pass ran no card work.

## Verified-clean items - nothing done, checked still true after the fixes

Diff scope is still report-only (`git diff --stat 5e5ca2ada..HEAD` = the report + this file, no code, no test files,
`serve/qfn_engine.py` untouched, so the feature-OFF, lock/thread/stdout and generated-file checks stay vacuous);
read-only respected - no `pr-<n>` ref is merged (`git branch --merged HEAD | grep -cE '(^| )pr-[0-9]+$'` = 0, and
`git merge-base --is-ancestor pr-1307 HEAD` says no). The review's parenthetical there ("only the current branch and
`saguaro/q1-pr-take-1`") is imprecise - `--merged HEAD` lists 258 local branches whose tips dev already carries - but
its point stands and nothing needed changing; no tests run, as before; the
cited commits, the file:line spot checks and the apply-status claims are untouched by these edits, and
`scratch/prs/apply.tsv` still reads CLEAN for #1241/#1355/#1386/#1369 and FAIL for #1382/#1381/#1395/#1371.

## My own off-by-one in the new text - FIXED (`e41e82661`)

The row I wrote in `006ab4b14` said "2 of 8 hunks / the other 6"; the diff has **6** hunks (2 fail, 4 land), which
`e41e82661` corrects along with a stray word the same edit left behind. `006ab4b14`'s message keeps the wrong number
- history is not rewritten; this is the record.
