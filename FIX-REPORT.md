# D6 fix report - REVIEW-RESULT.md (verdict FIX-FIRST) findings, fixed

Scope: the fix round on `docs/FEATURES.md` / `REPORT-d6-feature-matrix.md` ordered by REVIEW-RESULT.md against
PLAN-d6-feature-matrix.md. Three content commits (one per fix section, the plan's "commit per section" convention -
see NIT 8 below) plus this report. No GPU work, nothing outside the worktree read or written, `serve/qfn_engine.py`
untouched (the diff is docs-only, so the generator owes nothing).

## Findings -> what changed

### HIGH 1 - the a4 fold-in was skipped on a false premise - FIXED (commit `28b64d9c6`)

The report was in this repo the whole time: `git reflog show saguaro/q1-a4-checklist-audit` confirms the branch was
created here 2026-12-04 12:57:08, the report committed at `2ac594512` (16:19:21) and reviewed at `7ff1ba8d3`
(16:29:37) - all before this round's first D6 commit (`576f1cf21`, 17:31:17). Changed:

- **The two "had not landed" sentences corrected** to say what actually happened: docs/FEATURES.md's Dropped-work
  intro now names the report, its commit and branch and says its gaps are items 2-9; REPORT-d6-feature-matrix.md's
  a4 bullet is rewritten as a correction citing the reflog timeline and `git show` route.
- **Matrix cells folded in from a4's code audit, each citing a4's file:lines.** The cells the review names:
  several reads in flight (GLM no, MM3 no, IK2 partial, DS4's deque added), restores (QFN yes, GLM/DS4/MM3/IK2 no -
  MM3's cell answered the park half), Park in RAM (GLM/DS4/IK2 partial, MM3 no - ParkPool is staging RAM for the
  file writes), folder caps (all five no), pictures in saves (GLM/DS4 yes, MM3 no, IK2 partial), chunk sizing
  (MM3 partial, IK2 partial). Plus every other `?` cell a4 answers for the five audited engines, so the fold-in is
  complete rather than minimal: live read rate (GLM yes, S2.7), read beside decode (GLM/MM3/IK2 yes, S2.5),
  MMQ (GLM yes, MM3/IK2 n/a, S4.2), batch decode (GLM 1-8, S4.4), conversations pipelined (GLM yes, IK2 no,
  S4.3), head split (GLM yes, MM3 no, S4.3), MTP (DS4 yes, S4.3), prompt lookup (MM3 solo-path yes, IK2's CUDA
  suffix drafter added, S4.3), elastic context (IK2 one-GPU yes, S4.1).
- **The QFN reference section gains its missing restore-thread bullet** (the review noted it never mentioned it):
  the dedicated admission-restore thread + the session preloader, with a4 S3.1's file:lines.
- **The `?` list shrank** by every entry a4 answered, with a note naming the audit and what remains unsure.
- **Dropped work**: a4's eight ranked gaps (by hurt to 100K+ agent fleets) are items 2-9 - read queue + give-way
  first, serve-thread restores, per-layer syncs, MM3's missing RAM tier + picture saves, folder caps, fixed
  chunk/budget defaults, IK2's identity, the cap of 8 - plus item 24 for a4's flagged IK2 `check_parallel` /
  `PARALLEL_FAMILIES` inconsistency. The old items renumbered 10-26 and every cross-reference updated (item 16's
  "as 7" -> "as 15", the Qwen4-vs-QFN summary's (3)/(4)/(6)/(8)/(12)/(13-15) -> (11)/(12)/(14)/(16)/(20)/(21-23)).

### HIGH 2 - the give-way row overclaimed MiniMax (PAUSE-wire commits for a BYIELD answer) - FIXED (commit `7bacf9770`)

The row is split into its two features, as the review orders:

- **"Give-way of a read - a short request overtakes a long one (BYIELD)"** now carries a4 S2.6's code answers:
  QFN yes (`SAGUARO_READ_YIELD` + engine-side `BYIELD <slot>`, generate.cpp:14202/:17570-17577, driver cuts),
  Qwen4 yes (`e4ba02106`), DS4 yes (`Model::set_yield`, ds4_main.cpp:2283-2286/:2617-2624 - a4's yes, not the
  PAUSE wire), **MM3 no** (a GEN during a long read waits for the whole `admit`, mm3_main.cpp:1854-1868), GLM no,
  IK2 no, Hy4/Ling `?`.
- **"Fair pause of a read (PAUSE)"** keeps the pause-wire citations where they belong: QFN layer pause `56755db44`,
  DS4 `7dc8bf368`, MM3 `8a9667adf` ("fair slices cut with PAUSE, not a bare STOP"), Ling `6d8409024`; Qwen4/GLM/
  Hy4/IK2 `?`.
- The `?` list follows the split: give-way answered for GLM/MM3/IK2, "fair pause" the new `?` entry for
  GLM/Qwen4/Hy4/Inkling (Ling's "give-way beyond the pause" simplified to "give-way" - its pause cell is yes).

### MEDIUM 3 - the Park-in-RAM row overclaimed MiniMax - FIXED (commit `28b64d9c6`)

MM3's cell now reads **no** with a4 S3.2's citation (no RAM-resident conversation tier; ParkPool `de65fc09e` is
staging RAM for the file writes only, budget `min(kv_host_bytes/4, ram_avail()/2)`, mm3_main.cpp:560-577 - the
commit's own message agrees). GLM and DS4 `?` -> partial (fixed env caps, off by default), Inkling yes -> partial
(on by default but a fixed `SAGUARO_IK2_KEEP_GB` budget, not free RAM). QFN's yes stands (a4 confirms).

### MEDIUM 4 - the Restores row: a4's answers, and MM3's cell answered the wrong half - FIXED (commit `28b64d9c6`)

QFN `?` -> **yes** (dedicated restore thread generate.cpp:19123-19172 + the session preloader, session_dir.cpp:
531-563) and the QFN reference section gained the matching bullet; GLM/DS4/IK2 `?` -> **no** (synchronous
`slot_load` / unpark, a4 S3.1's file:lines); MM3's "yes parks off the serve thread `02a9bf7d3`" -> **no** - the
park side is off-thread, but `slots.load` is synchronous inside `admit` (mm3_main.cpp:1707), which is what the row
asks.

### LOW 5 - four cited hashes with the wrong last character - FIXED (commit `e3ad05493`)

`abdf593ba`->`abdf593b2`, `38d3cb931`->`38d3cb932`, `6250d9160`->`6250d916a`, `0322d362c`->`0322d362e`. All four
corrected hashes re-verified with `git cat-file -e` and their subjects re-read (they match the cells); the four
typos do not resolve, as the review found.

### LOW 6 - Dropped-work item 12's prefill_plan path - FIXED (commit `e3ad05493`, item is 20 after renumbering)

Now cites `engines/qfn/include/strata/program/prefill_plan.hpp` + `engines/qfn/tests/program/prefill_plan_test.cpp`
(both verified present). The bare-filename cite at docs/FEATURES.md:48 was left as the review allows.

### NIT 7 - the MiniMax chunk-sizing cell answered a narrower question than its row - FIXED (commit `28b64d9c6`)

MM3 `yes --chunk + prefill calibration` -> **partial**: the calibration tunes, it does not size against free VRAM -
default chunk 1024 (mm3_model.hpp:29-30), `plan_memory` never sizes the chunk (mm3_model.cu:2351-2354), no
load-time free-VRAM scan (a4 S2.1). The Inkling cell on the same row got the same treatment (`--chunk auto`
exists but is not the default, a4 S2.1).

### NIT 8 - "five commits, one per plan step" vs the plan's "commit per section" - NOTED, convention kept

No change to the old report's wording (it is the historical record of that round; the review says "noted only so
the fold-in round keeps one convention"). This fix round keeps **one** convention: one commit per fix section -
`28b64d9c6` (the a4 fold-in), `7bacf9770` (the give-way split), `e3ad05493` (hashes + path), then this report.

## Consequential fixes beyond the review's bounded list

- **REPORT-d6-feature-matrix.md:78** ("Dropped work item 17"): the renumbering made this live pointer stale
  (verification debt is now item 26); it now says "(Dropped work item 17 - item 26 after the fix round's a4
  fold-in renumbering)". The historical "17 ranked gaps" line at REPORT:25 describes commit `2f288e5c0` as it was
  and was left alone.
- **Fold-in scope**: the review's bounded list names the cells of findings 1-4 and 7; the fold-in also answers the
  remaining `?` cells a4 covers for GLM/DS4/QFN/IK2/MM3 (listed under HIGH 1), because leaving a4's clear answers
  as `?` while citing a4 everywhere else would be incoherent and the `?` list would not shrink. Every added cell
  cites a4's file:lines and is listed above so a reviewer can check exactly what moved.
- **REPORT-d6's open question** ("re-estimate the Dropped work hours against the a4 audit when REPORT-a4.md
  lands") is now answered by items 2-9's estimates; the question text is historical and was left as written.

## Tests

- `python -m unittest tools.test_readme_models` - the plan's named module - re-run after the fixes: **OK (1
  test)**. Docs-only task; no other module is named or owed.

## GPU / manager

- **No GPU work was done and none is owed by this diff** - docs only, one CPU test module run. No CUDA/HIP test
  binaries, no engine runs, no `nvidia-smi`, no path outside the worktree read or written; scratch files only in
  `scratch/` (the a4 copy the review left at `scratch/a4-report.md` was used as the fold-in source, cross-checked
  against `git show saguaro/q1-a4-checklist-audit:REPORT-a4-checklist-audit.md` and the code at the cited lines).
- **GPU tests left to the manager** (none owed by this docs-only fix round): the card list is unchanged - Dropped
  work item 26 (Ling past 262144, MiniMax past 256K end to end, Hy4 pictures on T4s, Volta sm_70 confirmation,
  the Pascal twins via `tools/card_tests/p40_sweep.sh`) plus a4's own nine card tests (read-queue waits, per-layer
  sync cost, decode-during-read speed, restore stall, uneven splits, strata head split, IK2 multi-GPU, the
  saves_check-style suites, picture conversations).

## Commits

- `28b64d9c6` - the a4 fold-in (HIGH 1, MEDIUM 3, MEDIUM 4, NIT 7): cells + QFN restore bullet + `?` list +
  Dropped work items 2-9/24 + renumbering + the two "had not landed" corrections.
- `7bacf9770` - the give-way / fair-pause row split (HIGH 2) + the `?` list follow-through.
- `e3ad05493` - the four hash fixes (LOW 5) + the prefill_plan path (LOW 6).
- this report (added `-f` past the shared `FIX-REPORT.md` exclude at the shared `.git/info/exclude:43`, the house
  way).