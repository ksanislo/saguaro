# REPORT-rel-140-notes.md - the 1.4.0 release text: what changed, what was checked, what is owed

Branch `saguaro/q1-rel-140-notes`, base `saguaro/q1-int-14o` (44f97cb49). Three commits, the manager pushes:

| commit | what |
|---|---|
| 0ef813372 | step 1: CHANGELOG.md's single `### Saguaro 1.4.0` section above the beta blocks (kept below, unchanged) |
| 851500da8 | step 2: docs/UPGRADING-1.4.md + the CHANGELOG's force_config sentence corrected with it |
| 239548a1b | the UPGRADING doc's Deleted-table accuracy fixes (two cells, found by re-checking the branch's state) |

Docs only, as the plan says: CHANGELOG.md (+88 lines) and docs/UPGRADING-1.4.md (+222, new). No code, no
generated file, no serve/qfn_engine.py edit.

## 1. What changed

### CHANGELOG.md - the `### Saguaro 1.4.0` section (step 1)

Inserted above `### Saguaro 1.4.0-beta (prerelease)`; the beta section and every block below it are untouched
(`git diff` shows the insertion only). What it carries, in the plan's order:

- **What 1.4 is for a user**, five bullets: the memory runtime (the planner reports and warns, one ledger booked
  to owners, admission-and-give-way growth with heartbeats, refusals as the last resort per D-053 with 1.3.11's
  bounded refusal staying for that case, `memory_mode = "dedicated"`'s pin failure continuing shared with a loud
  line, the engine placing conversations); settings.toml (the typed schema, the old forms keep working with one
  line naming the key, `python3 tools/settings_schema.py <config.json>` as the self-check, no setting from env -
  the new keys named: `memory_mode`, `ram_cap_mib`, `vram_cap_mib`, `full_context_conversations`, `oom_priority`,
  `ignore_machine_profile`, `rank_ceiling`, the Turbo declaration, the converted env switches); over-allocation
  warns never refuses (D-041: the numbers in the load line, the Monitor's context-bar red tail and `/metrics` -
  `saguaro_overallocated`, `saguaro_overallocation_shortfall_bytes`, `saguaro_pin_failed`; `force_config`
  withdrawn; the update's per-config planner check with its three terminal offers); priority reads (opt-in
  `SAGUARO_PRIORITY_READS=1`, the model-id level path, the low-read min share `SAGUARO_PRIORITY_LOW_MIN_SHARE`
  0.25, `totals.by_priority` + the `prio=` tag); the engine and server in units (the server's modules; the P4
  split of the ~28,000-line `main()`, stated as in progress, the landed units named).
- **Upgrading from 1.3.x** (the short form; the upgrading page carries the full tables): the update's config
  migrations (tuning-table defaults dropped, the rest kept and reported, `.bak-<date>-pre-live-config`; Turbo's
  declaration; Qwen4's 0.7 -> 0.5 draft floor; the unprefixed env keys renamed); 1.3.11's 18 gone env switches;
  the six 1.3.12/13 ones still accepted through the shim; the 13 deleted names with their four pins; the old
  flags/keys keep working; rollback `./saguaro.sh --update --ref v1.3.13`.
- **Known differences**: greedy text is not byte-identical to 1.3.x on every architecture, "The cause is under
  investigation" (the plan: the manager fills the cause before rc1 - the sentence is the spot); Turbo's declared
  options per D-034 (availability + level in the config, the per-chat opt-in with chats starting off, the
  request's own `turbo` field, the config's level as the ceiling, the `saguaro_turbo` label, the mode-tagged
  caches, ERR-2 where unavailable, the 1.3.x button's note kept as the undo record).

### docs/UPGRADING-1.4.md (step 2)

The longer form, generated from the tree (the plan: "grep the P6 rename/delete lists and env_ban" - not from
memory). Sections:

- **What the update does**: the four config migrations with their exact mechanisms and `.bak` names (the
  old-name rename + the DS4_*/HY4_* move + the loud start line's wording; Qwen4's draft floor; Turbo's
  `migrate_turbo_config` with the note kept; the live-config migration's drop-if-table-default / keep-and-report
  rules with the fixtures and the gate), then the planner check (CTX-8 / D-033) with its three terminal offers
  and the over-allocated warn-and-go (D-041).
- **Renamed: old flags and config keys -> settings.toml keys** - 41 rows, parsed out of `config/settings.toml`'s
  `replaces` entries with tomllib and checked to cover exactly the schema's 41 pairs / 62 distinct old forms (no
  row missing, none invented).
- **Gone: 1.3.11's environment switches** - the 18 names (the spec-pipe family's nine + the P40 family's nine)
  -> their settings keys; the two pre-ban names that stayed env (`SAGUARO_NO_LARGEPAGES`, `SAGUARO_DENSE_F32`)
  named as unchanged.
- **Moved: 1.3.12/1.3.13's six switches** - old names still accepted through `settings_file.hpp`'s
  `legacy_env_settings` (the old-form shim), with the block-wins-and-notes-the-env-name behaviour.
- **Deleted: 13 setting names** - the four behaviour-changing ones with their pins (KDA_GRAPH to the compiled
  default with the live-profile `=0` flip stated and its T4 measurement, CPU_PIN to auto, MULTI_BOUNDARY to 32,
  SM75_Q8G_ROWS to 2) and the nine read nowhere; the `"[saguaro] NOTE: SAGUARO_X is no longer read: ..."` start
  line; the two stay-names (`SAGUARO_GLM_CPU_PIN_1S`, `SAGUARO_GLM_MULTI_BOUNDARY_READ`).
- **Withdrawn: force_config** - in beta.2's and beta.3's schema, gone before beta.4 (D-041); a config naming it
  is warned once and ignored.
- **The env ban (CFG-2)** and **Build folders** (BLD-1's Ninja migration); the rollback command with what it
  leaves behind (the migrated configs and their `.bak` copies).

## 2. How the lists were generated and checked

The plan's check: "Check every name you list exists (new) or is gone (old) in the tree." Two scripts (scratch/,
untracked - the house pattern for run prototypes; their outputs at scratch/verify_names.out and
scratch/verify_docs_tables.out):

- **scratch/verify_names.py - 164 checks, 0 failures.** The schema's counts (73 keys, 41   `replaces`, 62 old
  forms); every new key the docs name exists; the 18 gone env names have no production read left (the regex
  covers the tree's read shapes - getenv/saguaro_env/env_num/store_env/el_env_mb/q8g_env_int/q8_env/cs_env/envi
  and the os.environ forms - over every tracked text file outside docs/ and CHANGELOG.md; the test/ and tool/
  fixture files are skipped in the hit scan, and were separately confirmed read-free for all 18 with git grep;
  the only occurrences left anywhere are comments and the schema's own doc
  lines); the six shim keys exist and `legacy_env_settings` builds each name; the p6-delete-names branch's
  `DELETED_ENV_NAMES` is exactly the 13 and its `offline.py` write is gone; in THIS tree the four behaviour-
  changing reads and the nine doc rows are still there (the disclosure below); `force_config` is out of the
  schema and in `REMOVED_KEYS`; every tool/file the docs name exists; the `/metrics` names, the priority-read
  names, the Turbo keys; the `v1.3.13` tag; `saguaro.sh` hands `--update --ref` to saguaro.py; the old flags are
  still spelled where the docs imply.
- **scratch/verify_docs_tables.py - 175 checks, 0 failures.** The two docs' tables parsed back out of the
  markdown and every row checked: the 41 Renamed rows equal the schema's `replaces` pairs exactly (set equality,
  both directions); the 18 Gone rows' keys exist and their old names read nowhere; the 6 Moved rows' old names
  are `SAGUARO_` + the key's upper form and the shim handles them; the 13 Deleted rows are exactly the branch's
  `DELETED_ENV_NAMES`; the CHANGELOG section's named switches, keys, metrics and counts are all in the tree or
  the branch; the doc's links resolve.

Sources (the plan's "P6 rename/delete lists and env_ban", located in the tree and the history):
`config/settings.toml` (the `replaces` entries); `docs/SETTINGS.md`'s "gone -" and "was SAGUARO_" rows;
`engines/qfn/include/strata/core/settings_file.hpp`'s `legacy_env_settings`; `tools/migrate_env_names.py`,
`tools/migrate_live_config.py`, `tools/turbo_registry.py`'s `migrate_turbo_config`, `saguaro.py`'s `do_update`;
`tools/check_env_ban.py` + `config/env_reads_allow.txt` (the env ban); and for the deletions, the git history:
branch `saguaro/q1-p6-delete-names` (`serve/server.py`'s `DELETED_ENV_NAMES`, the removed reads, the removed
`offline.py` write, its CHANGELOG bullet at c4ba9ce34 + fc7df4840) and `DELETIONS-FOR-KEN.md` (via
`saguaro/q1-review-p6-deletions`), plus `REPORT-settings-1311-env-to-toml.md` (c23ec7748, the 22-row table).

Two claims the checking caught and corrected before the commits:

- `force_config` "never reached a release" was wrong: `git show v1.4.0-beta.2:config/settings.toml` carries it
  (also beta.3; gone at beta.4 - 2da64ba75 is an ancestor of the tag). Both docs now say beta.2/beta.3, gone
  before beta.4.
- The Deleted table's first draft claimed SAGUARO_OFFLINE's "two writes are gone" and called 32 MULTI_BOUNDARY's
  "only value it ever took". The branch keeps one write (the engine launcher's ImportError fallback) and
  DELETIONS-FOR-KEN records a measured `=8` near-miss for MULTI_BOUNDARY; both cells corrected (239548a1b).

## 3. Tests run and their results

The plan names no test module (docs-only task), so none were run. No build, no GPU: the diff is markdown; no
CUDA/HIP/C++ file is touched, so the HIP syntax check and the engine builds have nothing to compile here (the
docs-only runs' house pattern - the nc-f1 review: "this plan names no CUDA/HIP step and the diff is GPU-free").
The plan's own check is the name verification above: 164/0 + 175/0, re-run green after the last correction.

GPU/card work owed by this diff: none. The GPU work owed by the RELEASE rides the branches the notes describe
(the KDA_GRAPH card checks below) and the manager's rc1 list.

## 4. Open questions for the manager

1. **The p6-delete-names branch is NOT merged into the base - the notes' "Deleted" content needs it.** Both
   docs' thirteen-name section and the CHANGELOG's deletion bullet describe branch `saguaro/q1-p6-delete-names`
   (reviewed: p6-names-classify MERGE-WITH-NITS at 78ceac1f6; the deletion branch ran on top of it, FIX-FIRST
   applied - fc7df4840, 591ab567e, FIX-REPORT 055799995). At this base (q1-int-14o) the thirteen names are
   still read or documented - verified per name by scratch/verify_names.py (the four reads at
   src/core/glm_fast_path.cu:8654/:4171, src/program/generate.cpp:3267,
   engines/qfn/src/kernels/cuda/native_mmvq.cu:3083; the nine doc rows at docs/SETTINGS.md; SAGUARO_OFFLINE's
   writes at engines/qfn/strata_control/offline.py:60 and serve/qfn_engine.py:4788). The plan lists "P6
   deletions, SAGUARO_OFFLINE gone" as 1.4.0 content, so the notes describe the branch's state - **merge
   `saguaro/q1-p6-delete-names` (it carries `saguaro/q1-p6-names-classify` with it) before cutting rc1**, or
   strike the Deleted section from both docs. The merge base is 8136ddd99 (int-14b) and HEAD has advanced
   through int-14o, so serve/server.py and docs/SETTINGS.md may conflict - the manager's merge.
2. **The greedy byte-identity cause** - the plan: "the manager fills the cause before rc1". The CHANGELOG's
   Known-differences sentence ("The cause is under investigation.") is the spot. Tree evidence on file:
   594668d2b (beta.10 P3 exit G1: on Paul's 32 GB P40, 2 of 5 fresh loads answered greedy prompts differently
   after a memory-pressure episode; the host-PSI fix) and docs/SETTINGS.md's `sm61_dense_mmq` row (a 1.3.13
   switch, off by default on sm_61, documented "greedy answers can differ").
3. **The SAGUARO_OFFLINE fallback write** - serve/qfn_engine.py:4788 (the branch cites :4584) still writes
   `SAGUARO_OFFLINE=1` in the ImportError path. The branch's FIX-REPORT flags the instruction conflict: the run
   brief forbids hand-editing serve/qfn_engine.py and names engines/qfn/serve/server.py + the extractor, but
   neither exists in this tree (the generator left at 3b064de7d; the file's header says "This file is the
   source: edit it directly"). Keep it as the outside-tool marker or delete it - the manager's call; the notes
   do not claim either way beyond "read nowhere".
4. **The 1.4.0 heading carries no date** - the 1.3.x sections do (`### Saguaro 1.3.11 (2026-12-18)`); add the
   release date at the cut.
5. **docs/SETTINGS-TOML.md is stale about force_config** - it still lists `force_config` among "The 20 settings
   people change most" (:67) and says "force_config is config file only" (:35), after D-041 withdrew the key
   from the schema. Out of this plan's two deliverables; a follow-up the manager may want (the page also still
   describes the planner's stop as "not in the current build yet", which the 1.4 runtime has since changed).
6. **Card checks the deletion branch itself owes the release** (from its own report/CHANGELOG bullet): the
   KDA_GRAPH graphs-on-vs-live-`=0` exact check on the card host before release (the live GLM profile's `=0`
   flips the graphs ON; measured flat on T4, 14.8-16.5 tok/s both arms), and glm_pack_graph_test's reworked
   hook's A/B on a card. GPU work, the manager's.
7. **The push** - the three commits are on the local branch; the manager pushes (the plan: "Commits on the
   local branch (the manager pushes)").
8. Minor: the CHANGELOG's "about 28,000 lines" for the engine's `main()` cites docs/dev/P4-SPLIT-MAP.md (its
   ~28.1K figure at int-14b; generate.cpp is 31,036 lines at this tree with `main()` at :2776) - reword if the
   manager prefers the current figure.

## 5. Run discipline

No GPU, no engine, no nvidia-smi, no build of any kind. Relative paths only; scratch/ for every temp file and
output (scratch/verify_names.py, scratch/verify_docs_tables.py, their .out files - untracked, the house
pattern). No cd, no git stash, no pkill -f/pgrep -f, no git add -A (named paths only), no sub-agents, no
questions asked, no Co-Authored-By / Claude-Session / Assisted-by lines, no push. serve/qfn_engine.py untouched.
The report itself committed with `git add -f` past the shared info/exclude (the house pattern for REPORT files;
the exclude file itself not read or modified).