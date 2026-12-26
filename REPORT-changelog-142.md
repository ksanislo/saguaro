# REPORT-changelog-142

Base: `saguaro/q1-merge-142b` (d4bdf7d066). Documents only: no code, no build, no GPU test binary,
engine or card probe. Commits: `73f1148575` (CHANGELOG), `479f51977e` (SETTINGS.md), this report.

## Step 1 - merges in `git log --first-parent 9cb6cab422..HEAD`

14 merges, in first-parent order. Each branch's own commits were read from
`git log <merge-base>..<second parent>` (the branches diverged from 9cb6cab422 / f396d4532c, so
a diff against the first parent is polluted by the other branches). The non-merge first-parent
commits (REPORT-merge-142a/b, the two cleanup commits, the merge-142b review) are not branches
and became no entry.

| Merge | Branch | CHANGELOG entry |
| --- | --- | --- |
| 8c891ada42 | q1-numa-test-load-142 | none - test-only pinning of `platform_numa_test`, no production code |
| 5f9e6a4b0e | q1-gate-only-142 | closing line only - release-gate tooling (`--only` / `--skip-steps`, hold ownership), developer-facing |
| 9f00e1153c | q1-graphs-ling-capture-142 | fix 1 - Ling: failed capture runs once directly, recorded steps off for the run |
| aeb5fbd518 | q1-graphs-ds4-static-142 | none - no production code; a `ds4_elastic_pool_test` pin only |
| 72a1bd39bc | q1-locked-ram-audit-142 | fix 2 - AMD (HIP): given-back RAM stays given back |
| 5b8bdbbbb8 | q1-mmproj-reserve-142 | new 2 - picture encodings cached in host RAM (64, by pixels + encoder file) |
| 043ba402ca | q1-host-encode-stop-142 | fix 3 - cancelling a picture request ends its encode within a block; waiting rows hold up no other chats |
| 33e7d9469a | q1-host-sigterm-142 | fix 4 - stopping the model host ends a read at its next piece / an answer at its next step |
| 6b0456475c | q1-longctx-needle-words-142 | closing line only - long-context check tool wording and fresh-server retry rules |
| c788841949 | q1-turn-reuse-stop-142 | fix 5 - Qwen: stop-token / tool-call answers are remembered for the next turn |
| 4a298b5ff8 | q1-nc-speed2-review-142 | none - docs-only review, verdict fix first; the reviewed `q1-nc-speed2` code is not in this range |
| 923f0ceade | q1-nc-split-review-142 | none - docs-only review, verdict fix first; no code merged |
| 636a1b89bc | q1-nc-paths-prep-142 | new 3 - a speed path a card/build cannot run is turned off at load with a log line (defaults unchanged); inventory / card tool / settle tests in the closing line |
| 3838be174f | q1-gl-pictures-port-142 | new 1 - Glimmer reads pictures and video through the model host; default pack carries the mmproj, setup builds the reader |

The two post-merge fix commits (54e29e77c7, 60ca2653ba) are integration fixes for the
gl-pictures port (mmproj-in-default-pack expectations, `vision_exe` pin, F1 cache-cap-0 case);
they add no entry beyond new 1.

## Step 2 - CHANGELOG.md

New top section `### Saguaro 1.4.2 (in work)`, in the 1.4.1-rc2 style: fixes first, then new
things, one entry per user-noticeable change, each at most three lines, written as before/now.
What only a developer sees is one closing line (numa test, gate-only, ds4 test pin,
longctx-needle, nc-paths-prep inventory/tool, and the two fix-first reviews).

## Step 3 - speed figures and off switches

No speed figure appears in the new section. The only numbers are limits already in the code /
branch reports: 4,096 tokens per picture, 2 frames/s and 600 frames for video, 64 cache entries.
No tok/s, percentage or timing was taken from any branch report. The one switch-related entry
(nc-paths-prep) names the behaviour as "turned off at load with a log line" and states the
defaults are unchanged; no off-by-default speed path is presented as on.

## Step 4 - docs/SETTINGS* audit

Method: per-branch diffs against each merge-base, plus the final-tree diff `9cb6cab422..HEAD`.
No `docs/SETTINGS*`, `config/settings.toml`, `serve/env_switches.py` or
`config/env_reads_allow.txt` file changed in the range. New settings found:

- `vision_exe` (gl-pictures-port): top-level model-host config key, written by the setup
  together with `mmproj` when the pack carries a picture file and the reader is built.
  Default: absent (text only). Added to `docs/SETTINGS.md` after the
  `SAGUARO_HOST_WAIT_ON_SHORTFALL` row, with the `pic_cache_cap` default in the same note.
- `pic_cache_cap` (mmproj-reserve): `HostConfig` default 64, 0 disables. It has no config,
  CLI or environment exposure (`host_main.cpp` never sets it), so it is documented as an
  internal default, not a user setting. `vision_file` is set from the mmproj already.

Checked and not new (so no row added): the six `NEMOCHONK_*` settle switches
(`STEP`, `PICKS`, `MOE_READ`, `GDP_SCAN`, `READ_TC`, `MMVQ`) pre-date the range; nc-paths-prep
only gates them and its step 4 verified defaults unchanged - they are documented with their
defaults in the branch's `docs/nc-speed-paths-inventory.md`. `NEMOCHONK_MMVQ_IL`,
`NEMOCHONK_GV_STAGE`, `NEMOCHONK_SHARED_SPLIT`, `NEMOCHONK_FUSE_*` are present at 9cb6cab422
and the two reviews changed no code. `SAGUARO_KV_HOST_ARENA` pre-dates the range (off by
default); locked-ram-audit only uses its existing `ops.reg` path. `SAGUARO_DS4_GRAPHS*` is
already in `docs/SETTINGS.md`. `SAGUARO_RANGE_LOCK` / `SAGUARO_USE_HIP` are test-only compile
definitions, not settings.

## Tests run

Settings and docs tests in `tools/`, one module at a time, CPU only:

| Module | Result |
| --- | --- |
| tools.test_settings_doc | 5 OK |
| tools.test_gen_settings_doc | 17 OK |
| tools.test_settings_schema | 49 OK |
| tools.test_settings_mapping | 19 OK |
| tools.test_settings_readers | 19 OK |
| tools.test_settings_refusal_start | 9 OK |
| tools.test_setup_server_settings | 11 OK |
| tools.test_resolved_settings | 6 OK |
| tools.test_setting_measurements | 21 OK |
| tools.test_docs_new_engines | 7 OK |
| tools.test_docs_testing | 4 OK |
| tools.test_models_doc | 6 OK |
| tools.test_api_doc | 4 OK |
| tools.test_tuning_doc | 3 OK |
| tools.test_cfg7_completeness | 15 OK |

195 tests, all passing. `tools/gen_settings_doc.py --check` rc 0 (the hand-written addition
is outside the generated table, which is unchanged).

## GPU / card work

None for this job: it changed only `CHANGELOG.md`, `docs/SETTINGS.md` and this report.
The card checks owed for the merged branches themselves are unchanged and remain listed in
`REPORT-merge-142a.md` and `REPORT-merge-142b.md`; nothing here adds or discharges one.

## Open questions

- `docs/models/glimmer.md` still says "Text only for now" and lists pictures and video under
  "Not supported yet". Out of this plan's scope (docs/SETTINGS* only) - fix it there or leave it
  for the glimmer model page's next edit?
- The two reviews (nc-speed2, nc-split) are fix-first: if the manager lands those fixes and
  merges the underlying speed code, the 1.4.2 section needs a re-check before release.
- The picture-cache key is a 128-bit FNV fold, not a cryptographic hash (carried from
  mmproj-reserve-142).
- `pic_cache_cap` has no user control - is an internal-only 64-entry default intended?
- Glimmer's lazy encode start carries no place of its own (carried from merge-142b).
- Ling's `graphs_broken_` intentionally never resets (carried from graphs-ling-capture-142).
