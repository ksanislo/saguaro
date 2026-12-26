# Review - changelog-142

VERDICT: MERGE-WITH-NITS

Reviewed `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (3 commits, docs only:
`CHANGELOG.md`, `docs/SETTINGS.md`, `REPORT-changelog-142.md`) against `PLAN-changelog-142.md`
and `REPORT-changelog-142.md`. CPU-only; no CUDA/HIP code in the diff, so no CUDA build or HIP
check applies, and no GPU test, engine, or card probe was run. `serve/qfn_engine.py` untouched
(diff empty). No paths outside the repo, no secrets, no product-name decision (D-069 clean).

## Plan conformance

| # | Item | Status |
| --- | --- | --- |
| 1 | List merges in `git log --first-parent 9cb6cab422..HEAD`, read each branch's own commits | done (`73f1148575` CHANGELOG, `6193917854` report) - 14 merges verified independently, see below |
| 2 | CHANGELOG.md: new top `### Saguaro 1.4.2 (in work)` section, one entry per user-noticeable change, at most 3 lines, before/now, fixes first then new, developer-only material in one closing line, 1.4.1-rc2 style | done (`73f1148575`, `CHANGELOG.md:14-34`) - 5 fixes, 3 new entries, 1 closing line, all <= 3 lines |
| 3 | No speed figure without a card in the repository; an off switch named as off or left out | done (`73f1148575`) - no tok/s, %, or timing in the new section; only in-code limits (4,096 `serve/families/glimmer.py:68`, 2 fps / 600 `serve/test_glimmer_video.py:81-96`, 64 `runtime/sched/include/saguaro/sched/host_loop.hpp:81`); the nc-paths-prep entry says "Defaults are unchanged" and that the switch is "turned off at load with a log line" |
| 4 | `docs/SETTINGS*`: every new setting of these branches with its default; run the settings and docs tests in `tools/` | done (`479f51977e`, `docs/SETTINGS.md:339-343`) - `vision_exe` (setup-written, together with `mmproj`, `tools/glimmer/setup.py:303-308`; absent = text only) and `pic_cache_cap` 64 (`host_loop.hpp:81`, no config/CLI/env exposure, `host_main.cpp:1007` sets `vision_file` from `mmproj`) documented; 195 settings/docs tests re-run by me, all OK, `tools/gen_settings_doc.py --check` rc 0 |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this tree).

## Findings

### Nits (report accuracy only; no changelog or SETTINGS change needed)

- `REPORT-changelog-142.md:8-9` states each branch's commits were read from
  `git log <merge-base>..<second parent>`. As written that is empty: these merges are
  fast-forwards, so the merge-base of the merge commit and its second parent is the second
  parent itself. The correct range is the merge-base of the two parents. The resulting
  14-row table is nevertheless correct - I re-derived it with `git merge-base <first> <second>`
  and confirmed each branch's own files (e.g. `44f2c2dd2c` ds4 test-only,
  `e8bb76b691` numa test-only, nc-speed2 / nc-split docs-only).
- `REPORT-changelog-142.md:68` groups `NEMOCHONK_SHARED_SPLIT` with switches "present at
  9cb6cab422". It is not: it exists only on the unmerged `saguaro/q1-nc-split`
  (`673cfdd619`, not an ancestor of HEAD). The conclusion is unaffected - the split code was
  not merged, so no `docs/SETTINGS*` row was owed - but the reason given is wrong.

### Verified

- Step 1 mapping: all 14 first-parent merges in order, and the two post-merge fixes
  `60ca2653ba` / `54e29e77c7`, match the branch diffs. Entries checked against code, e.g.
  Ling `src/ling/ling_capture.hpp` (fallback + `broken`), locked RAM `5a8c59b692`
  (HIP-only `SAGUARO_RANGE_LOCK`), encode-stop abandon flag (`host_loop.cpp` comment at the
  `abandon` parameter, "per block"), sigterm next-piece/next-step, turn-reuse-stop,
  mmproj cache key `pic_key` (`runtime/sched/src/host_loop.cpp:96-101`, pixels + encoder
  file), nc-paths-prep `settle()` gating with log line (`models/nemochonk/model/nc_dev.cpp:508ff`).
  `docs/models/glimmer.md` staleness is a plan-scope exclusion, correctly left open in
  `REPORT-changelog-142.md:107-109`.
- Step 4: no `docs/SETTINGS*`, `config/settings.toml`, `serve/env_switches.py`, or
  `config/env_reads_allow.txt` changed in `9cb6cab422..d4bdf7d066`; per-branch env-name
  deltas are pre-existing switches only (nc-paths-prep gates/documents them, it does not
  introduce them). `docs/SETTINGS-1.4.md` / `docs/SETTINGS-TOML.md` are index pages, not
  setting tables, so `docs/SETTINGS.md` is the right and only place.
- Tests re-run by me, one at a time, CPU only: `tools.test_settings_doc` 5,
  `tools.test_gen_settings_doc` 17, `tools.test_settings_schema` 49,
  `tools.test_settings_mapping` 19, `tools.test_settings_readers` 19,
  `tools.test_settings_refusal_start` 9, `tools.test_setup_server_settings` 11,
  `tools.test_resolved_settings` 6, `tools.test_setting_measurements` 21,
  `tools.test_docs_new_engines` 7, `tools.test_docs_testing` 4, `tools.test_models_doc` 6,
  `tools.test_api_doc` 4, `tools.test_tuning_doc` 3, `tools.test_cfg7_completeness` 15 -
  195 tests, all OK. No test was changed in this diff, so none was weakened.

## GPU / card work

None owed for this job (documents only). Card checks for the merged branches remain those
listed in `REPORT-merge-142a.md` / `REPORT-merge-142b.md`, unchanged by this change.
