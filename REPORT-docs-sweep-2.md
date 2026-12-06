# REPORT - docs accuracy sweep, part 2 of 3

Follows `PLAN-docs-sweep-2.md` (Ken, 12-05) and its HANDOFF. This pass worked the plan's
"Remaining (task-sized steps)" 1-5. Docs only, no code changes. No GPU was used: every test
run is CPU-only.

- **Branch:** `saguaro/q1-docs-sweep-2`. The plan named `saguaro/docs-sweep-2`; that branch's
  work is already merged into this tree (`549053e96 Merge docs-sweep-2`), so the sweep continues
  here. Nothing was pushed (see "Not pushed" below).
- **Commits:** `9376fc6d5` (step 1) plus this report. Steps 2-5 were verification only and
  changed no files.
- **Tests:** the seven CPU-only doc-test modules the plan names all pass (see "Testing").

## Step 1 - DIVERGENCE.md, the C++/engine sections (committed `9376fc6d5`)

Dropped the stale `file:line` references in the engine sections and anchored each on the
function name plus the file, the house style set by `5b9755389`. 32 lines changed, all in
`docs/DIVERGENCE.md` (32 insertions / 32 deletions, one file); the file is still 821 lines and
the diff is whitespace-clean (`git diff --stat` matches `git diff -w --stat`, so no indentation
regression). Sections touched: DS4, MM3, HY4, IK2, QFN, Dropped and Renamed. This also covers a
`sm75_series.hpp` reference whose `:24-37` line range no longer matched (the two functions now sit
at `:27` and `:39`), so the range was dropped.

The refs left in place were re-checked and are correct (e.g. `ds4_marks.hpp:19`,
`ds4_iq_cpu.cpp:916`, `ds4_store.hpp:40`, `native_expert.cpp:118`, `mm3_cpu.cpp:159`,
`hy4_pack.hpp:192`, `hip_backend.cmake:96`, `CONTRIBUTING.md:29`/`:33`, `nv_defaults.cpp:36-53`).

## Step 2 - SETTINGS.md, the QFN "Engine arguments" table (no change needed)

The one "Engine arguments" table in SETTINGS.md (the Qwen3.8-Flash-Next section, ~2364-2417) was
checked against the parser:

- **Flags:** all 49 `--flag` rows are real strings the QFN parser reads in `engines/qfn/src`
  (`grep -rn -- '"--flag"' engines/qfn/src`); none missing, none invented.
- **Defaults:** every Default column matches the `Options` struct in
  `engines/qfn/src/program/generate.cpp`. Where a row states an *effective* default rather than the
  raw struct value, it is correct: the parser stores "not given" as empty / `-1` and the row names
  what that resolves to - `--host-core` -> first, `--aux-cpus` -> off (`aux_cpus.hpp` `parse_spec`
  returns early on empty/"off"), `--session-dir-exit-s` -> auto (`generate.cpp:26021`
  `auto_budget = o.session_dir_exit_s < 0.0`), `--prefill-pipe` -> off, `--memory-limit-mib` ->
  none, and `--spec` -> the value the setup writes. `--spec`'s row ("the setup's (3 on the T4
  configs)") describes the setup-supplied value rather than the engine's `0`; it is accurate for the
  live stack and was left as written.

No edits.

## Step 3 - SETTINGS.md, the server env rows (no change needed)

Every server env row in the block (~235-269) was checked against the code that reads it
(`serve/*.py`, `saguaro.py`). All defaults are correct, including the ones whose `os.environ.get`
default is a `"0"` sentinel replaced by a fallback (`SAGUARO_REQUEST_TIMEOUT_S` -> 300 via
`s if s > 0 else 300.0`, `serve/server.py:8307`; `SAGUARO_MAX_BODY_MIB` -> 256 via
`(mib if mib > 0 else 256) << 20`, `:8317`). Spot values: ENGINE_STALL_S 90, START_RETRY_S 30,
REQUEST_QUIET_S 900, DRAIN_S 60, HTTP_BACKLOG 256, FATAL_EXIT_S 10, FAIR_SLICE_S 0, FAIR_READ_S 0,
FAIR_READ_YIELD_S 30, VIDEO_MAX_FRAMES 240, WAIT_EVENT_S 15, WAIT_SPACE_S 20, QUEUE_PING_S 2
(`QUEUE_PING_S = 2.0`, `:315`), PRIORITY_AGE_S 0, PRIORITY_IDLE_S 5 (`_env_seconds(..., 5.0)`,
`:426`), LOOP_GUARD_COLLAPSE_MAX 32000 (`COLLAPSE_MAX_CHARS`, `loop_guard.py:556`), GLM_THINK_RESERVE
1024; the booleans MODEL_MANAGEMENT on / LOAD_BY_NAME off / LOOP_GUARD on (`model_management_setting`,
`load_by_name_setting`, `loop_guard_setting`, `:1198-1248`); SERVER_LOG falls back to the config's
`"log"` (`:11582`). SUPERVISOR "auto" is `supervisor_name()`. The five rows the HANDOFF already
verified (SHUTDOWN_S, ENGINE_QUIT_S, ENGINE_WRAP_S, UPDATE_CHECK, SAVINGS_PATH) were re-confirmed.

Out of scope per the plan and left alone: the GLM/EXL3 rows (engine settings in `src/`), and the two
watchdog rows `SAGUARO_WATCHDOG_S` / `SAGUARO_DS4_WATCHDOG_S`, which are engine-side (read in
`src/ds4/ds4_main.cpp`, `src/program/generate.cpp`, `engines/qfn/...`, not `serve/`).

No edits. One observation, not a default error: `SAGUARO_UPDATE_REEXEC` is documented twice
(rows at `:249` and `:262`). Left as-is (outside the plan's default-check scope); flagged for the
owner below.

## Step 4 - stale refs outside part 2's pages (verified only, not edited)

The plan flagged three; each was checked in the current tree (line numbers had shifted slightly):

- **`docs/FEATURES.md` - NOT stale.** Lines 19-21 already state the q36 runtime driver,
  `saguaro-qfn-qwen4` and `saguaro-qwen4-metal` "are gone, CHANGELOG 1.3.2". The phrase "Qwen4 (the
  q36 runtime driver)" appears at `:773`, under the "**Historical (1.2.x):**" note at `:770`. No
  hand-off needed.
- **`docs/INKLING2.md` - STALE, hand to the part 1/3 owner.** `:199` and `:426` both give
  `python serve/server.py --engine maya --config ...`, but `serve/server.py:11520` defines
  `--engine` with `choices=["mock"]`, so `--engine maya` is rejected. These run commands are broken.
- **`docs/METAL.md` - NOT stale.** The `saguaro-qfn-qwen4` / `saguaro-qwen4-metal` references are at
  `:82-83` and are correctly described as "an earlier Qwen4 engine ... set up again on
  `build-metal/qfn/saguaro-qfn` at its next start" (legacy migration). Line 45 is about memory under
  pressure, not the engine. No hand-off needed.

No edits (the plan scopes these as hand-offs, not part-2 fixes).

## Step 5 - items that need a card or a host (cannot be verified here)

These are hardware/measurement claims, unverifiable without the relevant GPU or host. Listed for the
manager, per the plan:

- **SETUP.md measured performance figures**, e.g. `:81` "one T4 with 70 % of the experts in RAM
  writes 43.6 tokens/s"; also `:11` (Qwen on a P40 17.8 tok/s, 2x P40 28.0, 3x P100 17.9), `:12`
  (RX 9070 XT / Hy4 17.3 tok/s), `:47` (RX 9070 XT ~13 tok/s), `:50`, `:74`, `:125` (RX 9070 XT
  Maya-S 69-118 / ~5.5 tok/s), `:368` (1M on one T4 with 64 GB).
- **SETUP.md:85-86** - Qwen4 "several conversations at once (not on AMD yet)": needs an AMD card.
- **RELEASE-CHECKS.md:62** - the incident history (the 1.2.15 CUDA-12 build that broke every Pascal
  box): historical, needs the release context and the cards.
- Related "not on AMD yet" / "not checked on AMD" claims that also need AMD hardware:
  `AMD_SAGUARO.md:250` and `:312`, and `MODELS.md:146` (DeepSeek abliterated GGUFs, "AMD not tried
  yet").

## Testing

The seven CPU-only doc-test modules the plan names, run one at a time from the worktree, all pass:

| module | result |
| --- | --- |
| `tools/test_api_doc.py` | PASS |
| `tools/test_settings_doc.py` | PASS |
| `tools/test_readme_models.py` | PASS |
| `tools/test_docs_testing.py` | PASS |
| `tools/test_docs_new_engines.py` | PASS |
| `tools/test_models_doc.py` | PASS |
| `tools/test_tuning_doc.py` | PASS |

No GPU, engine, CUDA or HIP test was run: this environment has no card and the sweep is
docs-only. The hardware-dependent claims in step 5 can only be confirmed on the respective
hardware; the engine test suites and the CI workflow (`.github/workflows/tests.yml`) are where the
GPU runs live, and they stay with the manager.

## Hand-offs and other notes

- **To the part 1/3 owner:** `docs/INKLING2.md:199` and `:426` use `serve/server.py --engine maya`,
  but `--engine` now only accepts `mock` (`serve/server.py:11520`). The commands need correcting.
- **SETTINGS.md:** `SAGUARO_UPDATE_REEXEC` has two rows (`:249`, `:262`) for the same internal flag -
  a redundant duplicate, not a wrong default. Left untouched (outside this pass's scope); the owner
  may want to merge them.
- `docs/FEATURES.md` and `docs/METAL.md` were checked and are **not** stale (the plan expected them
  stale), so no hand-off is needed for those two.

## Not pushed

The plan says `git push saguaro saguaro/docs-sweep-2`. That branch's work is already merged here
(`549053e96`), and the current branch is `saguaro/q1-docs-sweep-2`, so nothing was pushed. The
commits stay local on this branch for the manager to review and push as they see fit.