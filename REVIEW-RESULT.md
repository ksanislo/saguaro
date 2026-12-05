# D6 review result (round 2) - docs/FEATURES.md feature matrix, after the fix round

Verdict: **MERGE-WITH-NITS**

Range reviewed: `git diff 5f32e93156617b6f1f344b53d47a4d98c3a885b2..HEAD` (HEAD `bc41a5caa`), against
`PLAN-d6-feature-matrix.md`, `REPORT-d6-feature-matrix.md` and `FIX-REPORT.md`. This is the re-review after the fix
round that answered the first REVIEW-RESULT (verdict FIX-FIRST, `9c9192e63`). The branch carries the original five D6
commits (`576f1cf21`..`07d36bdaa`), that review, the three fix-round commits (`28b64d9c6` the a4 fold-in, `7bacf9770`
the give-way split, `e3ad05493` the hashes + path) and the fix report (`bc41a5caa`). Docs-only end to end: +1113/-0
across `docs/FEATURES.md` (now 731 lines, was 667), `docs/NEW-MODEL-CHECKLIST.md` (+4), `README.md` (+1) and the three
report/review artifacts. No code, no generated file.

MERGE-WITH-NITS, not MERGE, for exactly one cosmetic citation below; not FIX-FIRST because every substantive finding
of the first review is genuinely fixed and I re-verified each against the code and against a4's own report. The
document is now an accurate parity reference and a sound work queue.

## The first review's findings, re-checked - all eight addressed

### HIGH 1 - the a4 fold-in (was skipped on a false premise) - FIXED, verified

- The two "had not landed" sentences are corrected. `docs/FEATURES.md`'s Dropped-work intro (now :590-592) names the
  report, its commit `2ac594512` and the branch, and says its ranked gaps are items 2-9; `REPORT-d6-feature-matrix.md`
  :58-64 is rewritten as a correction citing the reflog timeline and the `git show` route. No "not in `git log --all`"
  claim survives anywhere in the tree (grepped).
- The fold-in premise is true for this repo: `git reflog show saguaro/q1-a4-checklist-audit` shows the branch created
  here 12:57:08, the report committed `2ac594512` at 16:19:21 and reviewed `7ff1ba8d3` at 16:29:37 - all before the
  first D6 commit `576f1cf21` at 17:31:17 - and `git show saguaro/q1-a4-checklist-audit:REPORT-a4-checklist-audit.md`
  reads in-worktree (a copy sits at `scratch/a4-report.md`, gitignored).
- The cells a4 answers are folded in with a4's file:lines, and I re-read the code at the cited lines: the QFN restore
  thread (`engines/qfn/src/program/generate.cpp:19123-19172` - `jp->setup = std::thread(...)`, "a restore waits for
  the devices"), the session preloader (`SessionDir::preload_loop`, `session_dir.cpp:531-563`), MM3's no-give-way
  serve loop (`src/mm3/mm3_main.cpp:1854-1868` - `admit` only from `while (!waiting.empty() && idle_seq())`), DS4's
  `Model::set_yield` (`src/ds4/ds4_main.cpp:2283-2286` comment, `:2617-2624` the call, `ds4_model.cu:1263-1273` the
  engine side), ParkPool as staging RAM (`src/mm3/mm3_main.cpp:560-577` - `want = kv_host_bytes/4`, clamped to
  `ram_avail()/2`), MM3's default chunk 1024 (`src/mm3/mm3_model.hpp:29-30`), IK2's `--chunk auto`
  (`src/ik2/ik2_main.cu:11327`), the per-layer syncs (`src/mm3/mm3_model.cu:4355-4357` routing read-back,
  `src/core/glm_prefill.cu:2985` route/count sync) and GLM's `--parallel` 1-8 cap (`src/program/generate.cpp:5514-5517`).
- Cross-checked against a4's report text: the several-reads-in-flight cells (GLM `generate.cpp:2863-2868`/`:3727-3731`,
  DS4 `ds4_main.cpp:2279-2286`, MM3 `mm3_main.cpp:1628-1720`/`:1854-1868`, IK2 `ik2_main.cu:15068-15070`), the
  read-beside-decode cells (GLM `:1257-1264`/`:2863+`, MM3 `:1321-1323`/`:1752`/`:1769-1787`, IK2 `:15068-15070`) and
  the give-way answers (a4-report.md:94-126) transcribe faithfully. The QFN reference section gained the restore-thread
  bullet (:201-205); the `?` list shrank and now opens with a note naming the audit (:544-547); Dropped work gained
  a4's ranked gaps as items 2-9 plus item 24 (IK2 `check_parallel`), the old items renumbered 10-26, and the
  cross-references updated (item 16 now "as 15"; the Qwen4-vs-QFN summary's refs are (11)/(12)/(14)/(16)/(20)/(21-23),
  all landing on the right items).
- The "latent hy4 copy stays behind `MAYA_DS4_IQ_ONLY`" phrasing in the MMQ row's MiniMax cell (:430) is a4's own
  wording (a4-report.md:263), not a coder error - faithful fold-in.

### HIGH 2 - the give-way row overclaimed MiniMax - FIXED, verified

- The row is split as ordered: "Give-way of a read - a short request overtakes a long one (BYIELD)" (:425) and
  "Fair pause of a read (PAUSE)" (:426). MiniMax's give-way cell now reads **no** ("a GEN that arrives during a long
  read waits for the current `admit` ... no give-way", a4 S2.6, `mm3_main.cpp:1854-1868`); the PAUSE-wire commit
  `8a9667adf` moved to the PAUSE row where it belongs. DS4's give-way yes now cites `Model::set_yield`, not the PAUSE
  wire; QFN's BYIELD cites the real mechanism (`SAGUARO_READ_YIELD` + engine-side `BYIELD <slot>`,
  `generate.cpp:14202` "a prompt read that gave way ... (BYIELD)", `:17570-17577`, driver cuts
  `serve/qfn_engine.py:2021`/`:2100`/`:2232`). GLM/IK2 give-way no; Hy4/Ling `?`.
- The `?` list follows the split and is internally consistent: give-way is answered (not `?`) for GLM/MM3/IK2, and
  "fair pause" is the new `?` for GLM/Qwen4/Hy4/Inkling; Ling's fair pause stays yes (`6d8409024`) so it is not in
  Ling's `?` line (:571 lists give-way but not fair pause). I traced every engine's `?` line against its two cells.

### MEDIUM 3 - Park-in-RAM overclaimed MiniMax - FIXED, verified

- MM3's cell (:466) is now **no** with a4 S3.2's citation (`mm3_main.cpp:560-577`, ParkPool = staging RAM for the file
  writes, budget `min(kv_host_bytes/4, ram_avail()/2)` - the code matches). GLM and DS4 `?` -> partial (fixed env caps,
  off by default: `SAGUARO_GLM_SLOT_RAM_GB`/`SAGUARO_DS4_SLOT_RAM_GB`), Inkling yes -> partial (fixed
  `SAGUARO_IK2_KEEP_GB`, not free RAM). QFN's yes stands.

### MEDIUM 4 - the Restores row - FIXED, verified

- QFN `?` -> **yes** (dedicated restore thread `generate.cpp:19123-19172` + the session preloader, a4 S3.1) and the
  QFN reference section gained the matching bullet (:201-205). GLM/DS4/IK2 `?` -> **no** (synchronous `slot_load` /
  unpark, a4 S3.1's file:lines). MM3's "yes parks off the serve thread" -> **no**: the cell now says `slots.load` is
  synchronous inside `admit` (`mm3_main.cpp:1707`, the code shows the synchronous `slots.load(m, r.ids, bfrom, got)`)
  and separates the off-thread park side (`02a9bf7d3`, `mm3_park.hpp`) - it answers the half the row asks.

### LOW 5 - four cited hashes with the wrong last character - FIXED, verified

- `abdf593ba`->`abdf593b2`, `38d3cb931`->`38d3cb932`, `6250d9160`->`6250d916a`, `0322d362c`->`0322d362e`. All four
  corrected hashes resolve with `git cat-file -e` and their subjects match the cells (GLM unpinned CPU-lane pool, IK2
  GENI image rows, Qwen4 `--bench-batch`, Ling on AMD under Linux); all four typos no longer resolve and no longer
  appear in `docs/FEATURES.md`; each corrected hash appears exactly once.

### LOW 6 - Dropped-work item 12's prefill_plan path - FIXED, verified

- Now item 20 after renumbering, citing `engines/qfn/include/strata/program/prefill_plan.hpp` +
  `engines/qfn/tests/program/prefill_plan_test.cpp`; both files exist. The bare-filename cite at :48 was left, as the
  review allowed.

### NIT 7 - the MiniMax chunk-sizing cell - FIXED, verified

- MM3 `yes` -> **partial** (:420): default 1024 (`mm3_model.hpp:29-30`), `plan_memory` never sizes the chunk, no
  load-time free-VRAM scan (a4 S2.1). The Inkling cell on the same row got the same treatment (**partial**:
  `--chunk auto` exists but the default is a fixed 2048, `ik2_main.cu:11327`/`:12023-12050`).

### NIT 8 - "one per plan step" vs "per section" - NOTED, convention kept

- The fix round keeps one convention (one commit per fix section: `28b64d9c6`, `7bacf9770`, `e3ad05493`, then the
  report), as `FIX-REPORT.md:85-89` states. The old report's wording is left as the historical record, which the first
  review explicitly allowed.

## Findings this round

### NIT 1 (new, cosmetic) - `session_dir.cpp:127` is cited for the preloader but is the writer thread's line

- `docs/FEATURES.md:204` locates the background preloader at "`engines/qfn/src/core/session_dir.cpp:127`,
  `:531-563`". At this tree (and at a4's base `179000b4d` - the file is unchanged between them, `git diff --stat`
  empty) line 127 is `writer_ = std::thread([this] { writer_loop(); });`; the preloader thread starts at `:132`
  (`preloader_ = std::thread([this] { preload_loop(); });`, in `start_preload` at :130). a4's own report cited
  `:127`, `:132`, `:531-563` (a4-report.md:147) - it carried the correct `:132`; the fold-in kept `:127` and dropped
  `:132`.
- Impact is nil-to-tiny: the substantive locator `:531-563` (`SessionDir::preload_loop`) is correct and fully supports
  the claim, so a parity checker lands on the right code via that cite; only the secondary `:127` points at the
  adjacent writer thread. One-character fix (`:127` -> `:132`) if the next round touches the file; not worth a round
  of its own. This is the only reason the verdict is not a clean MERGE.

## Verified clean (the brief's checklist, re-run at HEAD)

- **Correctness of the diff**: docs-only, +1113/-0 across 6 files (`docs/FEATURES.md`, `docs/NEW-MODEL-CHECKLIST.md`,
  `README.md`, `REPORT-d6-feature-matrix.md`, `FIX-REPORT.md`, `REVIEW-RESULT.md`); no code path touched. Feature-OFF
  byte-identity, locks, nested acquires, threads, stdout interleaving: vacuously satisfied.
- **Generated file**: `serve/qfn_engine.py` is not in the diff, and neither is its source `engines/qfn/serve/server.py`
  nor the generator `tools/saguaro/extract_qfn_engine.py` (`git diff --name-only` over all three is empty) - no
  re-extraction owed.
- **Citations**: the ~40 a4-derived file:lines folded in this round were spot-checked at the code (restore thread,
  preloader, BYIELD, `set_yield`, ParkPool, chunk defaults, per-layer syncs, `--parallel` cap, `slots.load`) and
  cross-read against `scratch/a4-report.md`; all land. The four corrected hashes resolve; the typos are gone. a4's own
  citations were already confirmed by its review (`7ff1ba8d3`, MERGE-WITH-NITS).
- **Links**: `README.md:73` (docs nav "Features" -> `docs/FEATURES.md`) and `docs/NEW-MODEL-CHECKLIST.md:11` ("The
  feature list to compare against is [FEATURES.md]") - both as the plan's last line orders.
- **No secrets, no outside paths acted on**: the `/opt/llm` live-config path appears only as prose declaring it was not
  read (`docs/FEATURES.md:34-39`, `REPORT-d6-feature-matrix.md:52-57`); no other absolute `/data`, `/tmp` or `/opt`
  path is used as a source. The only secret-shaped strings in the added text are the config-key *name* `api_key`
  (`docs/FEATURES.md:306`, server-schema documentation, added in the original commit) and the hyphenated word
  "disk-following" - neither is a credential; a high-entropy assignment scan over all added lines is empty.
- **Tests**: the plan names one module - `python -m unittest tools.test_readme_models` - re-run here at HEAD: **OK
  (1 test)** (`test_every_family_has_a_row`). Docs-only task; no other module is named or owed, and `FEATURES.md`
  itself is not test-exercised (docs are not), which is expected.
- **Commits**: the three fix-round commits each add only their named files (no `git add -A` shapes in the stats), and
  none carries a Co-Authored-By / Claude-Session / Assisted-by / Generated-with trailer (grepped the four bodies). The
  report and this review are force-added past the shared `REVIEW-RESULT.md` / `FIX-REPORT.md` excludes, the house way.

## GPU / manager

- No GPU work was done in this review and none is owed by the diff (docs-only, one CPU test module re-run). No
  CUDA/HIP binaries, no engine, no `nvidia-smi`, nothing outside the worktree read (the a4 report came from this
  repo's own git history, as the plan's branch note allows).
- The card-side items are unchanged from the fix report: Dropped work item 26 (Ling past the trained 262144, MiniMax
  past 256K end to end, Hy4 pictures on Tesla T4s, the Volta sm_70 confirmation, the Pascal twins via
  `tools/card_tests/p40_sweep.sh`) plus a4's own nine card tests. They stay with the manager; this diff owes no card
  run.

## Bottom line

The fix round did what the first review ordered: a4 is folded in (cells, the QFN restore bullet, the shrunken `?`
list, the renumbered Dropped work with updated cross-references), the give-way row is split so MiniMax no longer
overclaims, the Park-in-RAM and Restores cells match the code audit, the four hashes and the prefill_plan path are
corrected, and the chunk-sizing cells are honest partials. The one residual is a cosmetic locator (`:127` for the
writer where `:132` is the preloader) whose substance is already carried by the correct `:531-563` cite. MERGE-WITH-NITS.