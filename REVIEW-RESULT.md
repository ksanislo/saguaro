# D6 review result - docs/FEATURES.md feature matrix (read-only review)

Verdict: **FIX-FIRST**

Range reviewed: `git diff 5f32e93156617b6f1f344b53d47a4d98c3a885b2..HEAD` (5 commits, `576f1cf21`..`07d36bdaa`,
4 files, +756, docs only: `docs/FEATURES.md` new 667 lines, `docs/NEW-MODEL-CHECKLIST.md` +4, `README.md` +1,
`REPORT-d6-feature-matrix.md` +84). Against `PLAN-d6-feature-matrix.md` and `REPORT-d6-feature-matrix.md`.

The diff itself is clean (docs-only: no code, no generated file, no locks/threads/stdout, feature-OFF behaviour
trivially byte-identical, `serve/qfn_engine.py` and `engines/qfn/serve/server.py` untouched so no re-extraction
owed). FIX-FIRST because the plan's explicit a4 fold-in step (PLAN-d6-feature-matrix.md:42-44) was skipped on a
premise this repo's own reflog disproves, and the skipped report - already reviewed (MERGE-WITH-NITS, `7ff1ba8d3`)
- contradicts two `yes` cells in the matrix and answers ~20 `?` cells. The document's whole purpose is to be the
parity reference and the work queue; it must not overclaim where a code audit says no.

## Findings

### HIGH 1 - the a4 fold-in was skipped on a false premise; the report was in this repo the whole time

- PLAN-d6-feature-matrix.md:42-44 orders it twice: "read its REPORT-a4.md when it lands and fold it in", and
  "a4's audit report ... passed review: read it at /data/llm/logs/... (**also on branch saguaro/q1-a4-checklist-audit**)
  and fold it in". The in-repo route needs no path outside the worktree.
- REPORT-d6-feature-matrix.md:58-59 and docs/FEATURES.md:584-585 claim the report "had not landed (not in the
  worktree, not in `git log --all`)". False for this repo: `git reflog show saguaro/q1-a4-checklist-audit` shows
  the branch created here 2026-12-04 12:57:08, the report committed (`2ac594512`, `REPORT-a4-checklist-audit.md`,
  430 lines) 16:19:21, the review (`7ff1ba8d3`) 16:29:37, pushed 16:35:14 - all **before** the first D6 commit
  `576f1cf21` at 17:31:17. `git log --all` from 16:19 onward lists it. It is readable in-worktree with
  `git show saguaro/q1-a4-checklist-audit:REPORT-a4-checklist-audit.md` (I did exactly that; a copy is at
  scratch/a4-report.md for whoever fixes this).
- Consequence, not pedantry: a4's code-level answers are missing from the matrix (finding 2-4 are the sharp ones;
  the rest fill `?` cells - several reads in flight GLM/MM3/Inkling a4-report.md:92-102; give-way GLM/IK2/MM3
  :117-126; restores QFN yes / GLM/DS4/IK2 no :139-154; RAM parking GLM/DS4/IK2 partial :156-169; folder caps
  all five no :171-181; pictures-in-saves MM3 no / IK2 partial :199-216; chunk sizing MM3 no :54-57), and the
  `?` list at docs/FEATURES.md:536-578 would shrink to a fraction of its size.
- Fix: fold a4 in (cells + the Dropped work ranking + the `?` list), and correct the two "had not landed"
  sentences (docs/FEATURES.md:584-585, REPORT-d6-feature-matrix.md:58-59) to say what actually happened.

### HIGH 2 - the "Give-way / fair pause" row overclaims MiniMax: it cites a PAUSE-wire commit for a BYIELD answer

- docs/FEATURES.md:420, row "**[contract]** Give-way / fair pause of a read", MiniMax cell "yes fair slices cut
  with PAUSE `8a9667adf`".
- `8a9667adf` (2026-12-02, "M1 mm3 pause") is the PAUSE control-word commit - "fair slices cut with PAUSE, not a
  bare STOP" - i.e. pause handling, not give-way. a4's S2.6 (a4-report.md:117-126) audited the code and found
  **MM3 no**: "A GEN that arrives during a long read waits for the current `admit` to finish its whole read
  (mm3_main.cpp:1854-1868); no give-way"; GLM no, IK2 no too.
- Same conflation in the row's other cells: DS4 "yes the announced pause is real `7dc8bf368`" is also the PAUSE
  wire (a4's DS4 yes comes from a different mechanism, `Model::set_yield`, ds4_main.cpp:2283-2286,
  a4-report.md:120-121); Ling "yes the announced pause is real `6d8409024`" is Ling's PAUSE wire (L2 step 1).
  The row label promises give-way; the cells answer "is there a fair pause". For a parity reference that decides
  what to port, MM3's cell must read partial/no with the two features separated (QFN's cell is the only one
  citing the real give-way: `SAGUARO_READ_YIELD` + layer pause).

### MEDIUM 3 - the "Park in RAM" row overclaims MiniMax against the code audit

- docs/FEATURES.md:460, MiniMax cell "yes ParkPool `de65fc09e`, parks off the serve thread `02a9bf7d3`".
- a4's S3.2 (a4-report.md:156-169): **MM3 no** - "There is no RAM-resident conversation tier: conversations go to
  the folder, and the park pool is staging RAM for the file writes only ... Nothing that could be kept in RAM is
  kept." `de65fc09e`'s own message agrees: ParkPool is "the parked conversations' **staging** RAM ... reused park
  after park" - a write buffer, not residency. The cell answers "is there parking machinery" where the row asks
  "displaced conversations park in RAM, budget from free RAM".
- Same row, softer: GLM `?` and DS4 `?` are partial per a4 (fixed env caps, off by default,
  a4-report.md:158-161); Inkling "yes up to four in RAM" is partial (on by default but a fixed `SAGUARO_IK2_KEEP_GB`
  budget, not free RAM, a4-report.md:165-166). QFN's yes is confirmed by a4 (generate.cpp:864, :11130-11170).

### MEDIUM 4 - the "Restores never stall the others" row: a4 has answers, and the MM3 cell needs its nuance

- docs/FEATURES.md:461. a4's S3.1 (a4-report.md:139-154): QFN **yes** with file:line (admission restore on a
  dedicated thread, generate.cpp:19123-19172, plus the session preloader) - the matrix's QFN cell is `?` and the
  QFN reference section (docs/FEATURES.md:24-401) never mentions the restore thread at all; GLM/DS4/IK2 **no**
  (synchronous `slot_load`); MM3 "no for the restore" - the matrix's "yes parks off the serve thread `02a9bf7d3`"
  is true of the *park* side only (`slots.load` is synchronous inside `admit`, mm3_main.cpp:1707), so the cell as
  written answers the wrong half of the row.

### LOW 5 - four cited hashes have the wrong last character (all four commits exist)

Each fails `git cat-file -e` as written; the intended commit is obvious from the subject, but the doc's rule is
"every `yes` must be backed by a commit ... you cite", and a cited hash that does not resolve sends the parity
checker on a wild goose chase:

- docs/FEATURES.md:422 `abdf593ba` -> `abdf593b2` ("GLM: the shared CPU-lane pool is left unpinned ...")
- docs/FEATURES.md:481 `38d3cb931` -> `38d3cb932` ("maya-ik2: pictures - the image encoder rows ... (GENI)")
- docs/FEATURES.md:496 `6250d9160` -> `6250d916a` ("Qwen4 MoE split: --bench-batch N ...")
- docs/FEATURES.md:516 `0322d362c` -> `0322d362e` ("Ling-3.2-air runs on AMD under Linux ...")

### LOW 6 - Dropped work item 12 cites a path that does not exist

- docs/FEATURES.md:634: "*Reference:* `3be55513a` (`engines/qfn/src/program/prefill_plan.hpp` + `prefill_plan_test`)".
  The header is at `engines/qfn/include/strata/program/prefill_plan.hpp`; the test at
  `engines/qfn/tests/program/prefill_plan_test.cpp`. (docs/FEATURES.md:48 cites the bare filename - fine; this is
  the same engines/qfn-layout trap the a4 review hit, `7ff1ba8d3`.)

### NIT 7 - the MiniMax chunk-sizing cell answers a narrower question than its row

- docs/FEATURES.md:415, row "Chunked reads, **auto chunk sizing**", MiniMax cell "yes `--chunk` + prefill
  calibration, SETTINGS". a4's S2.1 (a4-report.md:54-57): MM3 **no** on the auto half - default chunk 1024
  (mm3_model.hpp:29-30), `plan_memory` "never sizes the chunk", "No load-time free-VRAM chunk scan". Partial at
  best; the calibration tunes, it does not size against free VRAM.

### NIT 8 - REPORT's "five commits, one per plan step" vs the plan's "commit per section"

- PLAN-d6-feature-matrix.md:21 says "Commit per section"; the report (REPORT-d6-feature-matrix.md:3-4) says
  "five commits, one per plan step". The plan has three content sections + links + report, so both readings hold;
  noted only so the fold-in round keeps one convention.

## Verified clean (the brief's checklist)

- **Correctness of the diff itself**: docs-only, +756/-0 across 4 files; no code path touched. Feature-OFF
  byte-identity, locks, nested acquires, threads, stdout interleaving: vacuously satisfied. `serve/qfn_engine.py`
  not in the diff (generated file unchanged; `engines/qfn/serve/server.py` unchanged too, so the generator owes
  nothing) - confirmed by `git diff --stat`.
- **Citations**: ~250 commit hashes across docs/FEATURES.md walked with `git cat-file -e`; all exist except the
  four typos in finding 5. `59b716523` (docs/FEATURES.md:526) is the external llama.cpp pin, not a repo commit -
  correct as written, confirmed at docs/METAL.md:24 ("third_party/llama.cpp-59b716523"). Spot-checked commit
  subjects match their cells (`8a9667adf`, `7dc8bf368`, `6d8409024`, `de65fc09e`, `02a9bf7d3`, `70668444f`,
  `abdf593b2`, `6250d916a`, `0322d362e`, `38d3cb932`).
- **file:line citations re-read**: `tools/qfn_fit.py:85-134` (T4_ENV at :85, TOPOLOGY_ENV at :134 - the env
  classes the sources note leans on), `tools/qfn_fit.py:279` (`t4_env`), `saguaro.py:9313`
  (`write_config_qfn`), `serve/qfn_engine.py:1-4` (the header the two driver claims cite), docs/METAL.md:24.
  All land.
- **Referenced files exist**: tools/make_profile.py, tools/mtp_from_gguf.py, tools/qfn/download.json,
  serve/gpu_map.py, tools/card_tests/p40_sweep.sh, engines/qfn/serve/server.py,
  tools/saguaro/extract_qfn_engine.py, tools/qwen4/split_check.py, engines/qfn's prefill_plan.hpp /
  read_progress.hpp / layer_pause_test.cpp (under include/strata and tests/, see finding 6), docs/SPEEDS.md,
  LING.md (§8 "Not there yet", §9 "Benchmark" - the §-cites match), HY4-FLASH.md, INKLING2.md, INKLING2-MINI.md,
  AMD_SAGUARO.md, METAL.md. docs/PERF-LEDGER.md genuinely absent - docs/FEATURES.md:12's note is true.
  SETTINGS.md anchor `#qwen38-flash-next-saguaro-qfn` matches the heading at docs/SETTINGS.md:2188.
- **Links**: README.md:73 (docs nav) and docs/NEW-MODEL-CHECKLIST.md:11-14 (top paragraph, "the feature list to
  compare against") - both exactly as the plan's last line orders.
- **No secrets, no outside paths acted on**: the /opt/llm live-config path appears only as prose declaring it was
  not read (docs/FEATURES.md:34-39, REPORT-d6-feature-matrix.md:52-57); the in-tree mirror claimed there is real
  (the six env classes at tools/qfn_fit.py:85-134 + `write_config_qfn`). The deviation is stated in the doc, as
  the operator's rules require.
- **Tests**: the plan names one module - `python -m unittest tools.test_readme_models` - re-run here at HEAD:
  **OK (1 test)**. Docs-only task; no other module is named or owed.
- **Commits**: 5, each adding only its named files (no `git add -A` shapes visible in the stats), no
  Co-Authored-By / Claude-Session / Assisted-by trailers (grepped the range's bodies); the report was added with
  `-f` past the shared exclude, the house way (REVIEW-RESULT.md itself is excluded at the shared
  .git/info/exclude:42 - this review is committed the same way).

## GPU / manager

- No GPU work was done in this review and none is owed by the diff (docs-only, one CPU test module re-run). No
  CUDA/HIP binaries, no engine, no nvidia-smi, nothing outside the worktree read (the a4 report came from this
  repo's own git history, as the plan's branch note allows).
- The card-side items stay the report's list (REPORT-d6-feature-matrix.md:73-75, Dropped work item 17 at
  docs/FEATURES.md:651-656): Ling past 262144, MiniMax past 256K end to end, Hy4 pictures on T4s, Volta sm_70
  confirmation, the Pascal twins via tools/card_tests/p40_sweep.sh. a4's own nine card tests (its report's tail)
  are unaffected by this diff and stay with the manager.

## What the fix round owes (bounded)

1. Fold a4 in: the cells listed in findings 1-4 and 7 (matrix + `?` list + Dropped work ranking where a4's gaps
   land), citing a4's file:lines; correct docs/FEATURES.md:584-585 and REPORT-d6-feature-matrix.md:58-59.
2. Split the give-way row's two features (finding 2) and fix the MM3/Ling/DS4 cells to say which is present.
3. The four hash fixes (finding 5) and the prefill_plan.hpp path (finding 6).
4. Re-run `python -m unittest tools.test_readme_models`; commit per section as before.

No GPU, worktree only, scratch/ for temp (the a4 copy sits at scratch/a4-report.md, gitignored). REVIEW-RESULT.md
written only, force-added past the shared exclude, the house way.