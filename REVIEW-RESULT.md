MERGE-WITH-NITS

# Review - docs accuracy sweep part 2 (DIVERGENCE.md, the C++/engine sections)

Diff reviewed: `22a0c5500f506d25d4e49df4f2431370334f78e5..HEAD` (9376fc6d5 "DIVERGENCE: the
engine sections - drop stale file:line refs (name the functions)" + 97a54912f the report),
against PLAN-docs-sweep-2.md and REPORT-docs-sweep-2.md. Two files, +170/-32:
docs/DIVERGENCE.md (32+/32-, one file, still 821 lines) and REPORT-docs-sweep-2.md (new,
138 lines). Docs only: no code, no test, no config touched, and serve/qfn_engine.py's diff is
empty (the generated-file rule is not engaged), so feature-OFF behaviour is byte-identical by
construction and there are no locks, threads or stdout lines to audit. No GPU was run for this
review; the seven CPU-only doc-test modules the plan names were re-run here one at a time and
all pass (30 tests: api 4, settings 5, readme-models 1, docs-testing 4, new-engines 7,
models 6, tuning 3).

Step 1's sweep is correct for its scope: every dropped `file:line` ref is genuinely stale and
every kept or function-anchored ref points at the named thing (details under "Checks"). The
report's own claims - the branch merge, the step 2/3 no-change verifications, the step 4
hand-offs, the step 5 unverifiable list, the SETTINGS duplicate - all check out against the
tree. No HIGH or MEDIUM finding. One NIT (a stale ref just outside the plan's range, in a
section the commit touched) and three observations.

## Findings by severity

### NIT

1. docs/DIVERGENCE.md:808 keeps a stale code line ref: "`--bench`'s GPU-lock and hot-flag
   variables -> `SAGUARO_*` (`tools/maya_bench.py:34`)". tools/maya_bench.py:34 is
   `REPEATS = 3`; the GPU-lock / hot-flag content the sentence names (`SAGUARO_GPU_LOCKS` /
   `SAGUARO_HOT_FLAG`, `LOCK_DIRS`) is at :43-45. Pre-existing and outside the plan's step-1
   range (lines 1-590, 650-793; :808 sits in the Renamed section that starts at :769), but
   the commit's own hunk at :812-818 touches the same section's bullets four lines below, and
   the plan's Patterns-learned note says hardcoded file:line refs "all drift". One-line fix
   (drop `:34` or move it to `:43-45`) whenever the owner is in the file.

## Observations (not findings against the diff)

1. No test module exercises the changed page. None of the seven plan-named modules references
   DIVERGENCE.md (grepped tools/ and .github/workflows/; the only in-tree mentions are
   tools/saguaro/rename_rules.py:319's SKIP_NAMES and the GPU card tests
   tools/card_tests/ds4_w4a8_kl.py:24,28,314 / .sh:31, which cite the page's "1.5x bar" text
   and are the manager's card-run tools, not page coverage). The report's "all doc tests
   green" is accurate, but the change itself is verified by reading - as this review
   re-verified independently (below). Nothing to fix in the diff; noted so the manager knows
   the page's safety net is manual.
2. The 149 `ref/*.md:NNN` refs (PERF-LEDGER, ROLLBACK, live-stack-notes, reports/*) point at
   git-ignored files that are not in the repo and not present in this worktree, so they are
   unverifiable in any checkout. Consistent with the repo's design and with the prior sweep
   commit 5b9755389, which left them too; the report does not claim to have checked them.
3. Report wording, for the record: step 2 says "all 49 `--flag` rows" - the table
   (docs/SETTINGS.md:2370-2417) has 48 rows carrying 49 flags (the `--batch N` / `--slots N`
   row at :2414 carries two). The substance holds: every one of the 49 flags is a real parser
   string in engines/qfn/src.

## Checks that passed (how the diff was verified)

- Scope: `git diff --name-status 22a0c5500..HEAD` shows exactly the two files above;
  `git show 9376fc6d5 --stat` is docs/DIVERGENCE.md only, 32/32; serve/qfn_engine.py's diff
  is 0 lines. Whitespace-clean as claimed: `git diff --stat` and `git diff -w --stat` agree
  (32/32). House style matches 5b9755389 (the commit exists, same drop-line-refs/name-the-
  function pattern).
- Dropped refs (35 checked, scratch/check_refs.sh): for each old `file:line` the named symbol
  is NOT on that line any more but IS still in the file - i.e. every dropped ref was stale and
  nothing was dropped that still pointed correctly. Samples: ds4_model.cu:10384 el_take_env is
  now at :10956, el_take at :11208; hy4_model.cu:6558 hot_init now :8295, HY4_HOT_SEED read
  :6596 -> :8333; generate.cpp:12707 "INFO turbo_skip=1" now :13814; the sm75_series.hpp
  :24-37 range - sm75_series()/sm75_default() now at :27/:39 exactly as the report says.
- Kept refs (all re-checked with sed): ds4_marks.hpp:19 (kMarksMax, the RESTORE_POINTS cap),
  ds4_iq_cpu.cpp:916 (the ggml-dot check comment), ds4_store.hpp:40 (store_auto_bytes),
  native_expert.cpp:118 (SAGUARO_NO_IQ128), mm3_cpu.cpp:159 (MM3_LANE_FREE inside
  CpuLane::auto_workers), hy4_pack.hpp:192 (Engram::engram), hip_backend.cmake:96 (the
  SAGUARO_HIP_COMPAT_DIR block), CONTRIBUTING.md:29-33 (the intake rule), nv_defaults.cpp
  :36-53 (the sm_75 branch; the SAGUARO_SM75_STACK gate at :42, "ON by default since K1"
  comment :37-41). All point at what the docs say.
- Function anchors: every function name the new refs anchor on exists in the named file
  (scratch/check_funcs.sh; the one apparent miss, turbo_skip_of, is a pre-existing
  engines/qfn-relative path - the header is engines/qfn/include/strata/program/turbo_skip.hpp
  and the function engines/qfn/src/program/generate.cpp:1342; that line was not changed by
  this diff).
- Step 2 spot-check (the report's "no change needed"): all 48 Option-column rows' flags
  (49 flags) grep as quoted strings under engines/qfn/src - none invented, none missing;
  defaults match the Options struct in engines/qfn/src/program/generate.cpp (max_context 4096
  :558, vram_reserve_mib 700 :748, spec_min_p 0.0 :848, prompt_cache 6 :871, session-dir
  files/gib/days 64/64/7 :874, conversation-cache min-free 2560 :884); `--memory-limit-mib`'s
  "0: none" is the correct effective default (struct -1 -> env fallback -> 0, :3590-3600);
  `--session-saves` inside the `--session-dir-gib` row's text is correctly a setup flag
  (saguaro.py:10347+), not an engine flag.
- Step 3 spot-check: SAGUARO_REQUEST_TIMEOUT_S 300 (serve/server.py:8307), MAX_BODY_MIB 256
  (:8317), QUEUE_PING_S 2.0 (:315), PRIORITY_IDLE_S 5.0 (:426), START_RETRY_S 30 (:292),
  ENGINE_STALL_S 90 (:1380), REQUEST_QUIET_S 900 (:1394), DRAIN_S 60 (:1417), HTTP_BACKLOG 256
  (:8294), FATAL_EXIT_S 10 (serve/qfn_engine.py:70), COLLAPSE_MAX_CHARS 32000
  (serve/loop_guard.py:556), GLM_THINK_RESERVE 1024 (server.py:7233), SERVER_LOG -> the
  config's "log" (:11582-11584), model_management_setting / loop_guard_setting (:1198-1250).
  All match the report.
- Step 4/5 claims: 549053e96 "Merge docs-sweep-2" is an ancestor of HEAD (the branch note
  holds); INKLING2.md:199/:426 do use `--engine maya` while serve/server.py:11520 defines
  `choices=["mock"]` (the hand-off is real); FEATURES.md:19-21 already say the q36 driver is
  gone and "Qwen4 (the q36 runtime driver)" sits at :773 under the Historical note at :770
  (not stale, as reported); METAL.md:82-83 is the legacy migration text and :45 is about RAM
  (not stale); SETUP.md:81 (43.6 tok/s), :85-86 ("not on AMD yet"), RELEASE-CHECKS.md:62
  (1.2.15 incident), AMD_SAGUARO.md:250 and MODELS.md:146 ("AMD not tried yet") all say what
  the report quotes - genuinely hardware/host-bound, correctly left for the manager; the
  SETTINGS.md SAGUARO_UPDATE_REEXEC duplicate rows exist at :249 and :262. The coder's own
  audit trail (scratch/ref_audit.txt, scratch/t_*.log) is genuine and matches the reported
  test results.
- No secrets and no absolute paths outside the repo in either changed file (grepped the added
  lines for /opt, /data, /home, /tmp and key-like strings - none; the only path-like tokens
  are repo-relative src/... refs).
- Tests re-run here, CPU-only, one at a time: tools/test_api_doc.py 4 OK,
  tools/test_settings_doc.py 5 OK, tools/test_readme_models.py 1 OK, tools/test_docs_testing.py
  4 OK, tools/test_docs_new_engines.py 7 OK, tools/test_models_doc.py 6 OK,
  tools/test_tuning_doc.py 3 OK.

## GPU tests left to the manager (NOT run here - no GPU, per the rules)

None owed by this diff - it changes no code, so no build, engine or card test is affected.
The report's step-5 list is the manager's/owners' to confirm on hardware: the SETUP.md
measured figures (one T4 / 43.6 tok/s at :81, the P40/RX 9070 XT numbers at :11-12, :47, :50,
:74, :125, :368), Qwen4 "several conversations at once (not on AMD yet)" (SETUP.md:85-86),
the RELEASE-CHECKS.md:62 incident history, and the related AMD-bound claims (AMD_SAGUARO.md
:250/:312, MODELS.md:146). The docs hand-off (INKLING2.md:199/:426 `--engine maya`) is a part
1/3 owner task, not a card run.

No code was edited for this review and nothing but REVIEW-RESULT.md is committed; no
attribution lines. REVIEW-RESULT.md is force-added past the shared info/exclude that names
this file, the house way for the task's review.