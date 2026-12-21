# REVIEW-RESULT.md - rel-140-notes review (docs-only: the 1.4.0 release text)

VERDICT: MERGE-WITH-NITS

Read-only review of `git diff 44f97cb4954dfb861b45b3327f7fd1c4ab5464ca..HEAD` (4 commits: 0ef813372 step 1,
851500da8 step 2, 239548a1b the Deleted-table accuracy fixes, 425bd8f36 the report) against
PLAN-rel-140-notes.md and REPORT-rel-140-notes.md. The diff is 3 files, +483/-0: CHANGELOG.md (+88, insertion
only), docs/UPGRADING-1.4.md (+222, new), REPORT-rel-140-notes.md (+173). No code, no test, no generated file
(serve/qfn_engine.py untouched), no C/CUDA/HIP surface.

## Findings

No correctness bug found. The docs' factual claims were re-checked independently of the coder's scripts (below);
every one that could be checked against this tree or the tags held.

N1 (nit) - CHANGELOG.md:14 `### Saguaro 1.4.0` carries no date while every 1.3.x section does
(CHANGELOG.md:249 `### Saguaro 1.3.11 (2026-12-18)` and below). The plan does not require a date and the release
is not cut; the REPORT's open question 4 says the manager adds it at the cut. Fine as it stands, flagged so it
is not forgotten.

N2 (nit, docs/dev citation drift) - CHANGELOG.md:37 "about 28,000 lines" for the engine's `main()` cites
docs/dev/P4-SPLIT-MAP.md, whose ~28.1K figure was taken at an older base. At this tree generate.cpp is 31,036
lines with `main()` at :2776, so `main()` is ~28,260 lines - "about 28,000" is still true, the citation just
points at a stale count. The REPORT's open question 8 already offers the reword; no action owed.

## Notes for the manager (not findings against the coder)

M1 (the one that matters, and the REPORT's open question 1) - **the Deleted content rides a branch that is NOT
merged into this base.** `saguaro/q1-p6-delete-names` is not an ancestor of HEAD (verified:
`git merge-base --is-ancestor` -> not merged), and in THIS tree the 13 deleted names are still live: the four
behaviour-changing reads are at src/core/glm_fast_path.cu:8654 (SAGUARO_GLM_KDA_GRAPH),
src/core/glm_fast_path.cu:4171 (SAGUARO_GLM_CPU_PIN), src/program/generate.cpp:3267 (SAGUARO_GLM_MULTI_BOUNDARY)
and engines/qfn/src/kernels/cuda/native_mmvq.cu:3083 (SAGUARO_SM75_Q8G_ROWS) - all re-verified by me at the
cited lines - and SAGUARO_OFFLINE is still written at engines/qfn/strata_control/offline.py:60 and
serve/qfn_engine.py:4788. The plan itself lists "P6 deletions, SAGUARO_OFFLINE gone" as 1.4.0 content, so
writing the Deleted section is plan-conforming, and the coder verified the 13 names against the branch's
`DELETED_ENV_NAMES` in git history (exact set match, re-verified by me) and disclosed the dependency with both
options. The fix is a manager action either way: merge `saguaro/q1-p6-delete-names` (it carries
`saguaro/q1-p6-names-classify`; the REPORT warns serve/server.py and docs/SETTINGS.md may conflict at this
base) **before cutting rc1**, or strike the Deleted section from both docs. If rc1 ships with the section and
without the branch, the release notes would name 13 deletions the code has not made.

M2 - the greedy byte-identity cause: the plan says "the manager fills the cause before rc1"; the CHANGELOG's
Known-differences sentence ("The cause is under investigation.", CHANGELOG.md:57) is the spot. Tree evidence the
REPORT files: 594668d2b and docs/SETTINGS.md's `sm61_dense_mmq` row.

M3 - docs/SETTINGS-TOML.md is stale about force_config (still listed among "the 20 settings people change most"
and "config file only", after D-041 withdrew the key) - out of this plan's two deliverables, a follow-up the
manager may want (REPORT open question 5).

M4 - GPU/card work owed by the RELEASE rides the p6-delete-names branch, not this diff (REPORT open question 6):
the KDA_GRAPH graphs-on-vs-live-`=0` exact check on a card host, and glm_pack_graph_test's reworked hook A/B on
a card. This diff owes no GPU work.

M5 - the push: 4 commits on the local branch, the manager pushes (the plan says so; the harness denies push by
design).

## What I re-ran and checked (all CPU-only, all in this worktree, outputs under scratch/)

- The plan names no test module (docs-only task) - none run, correctly (REPORT section 3).
- The coder's two checkers re-run first-hand: `python3 scratch/verify_names.py` -> 164 checks, 0 failures
  (scratch/review_verify_names.out); `python3 scratch/verify_docs_tables.py` -> 175 checks, 0 failures
  (scratch/review_verify_docs_tables.out).
- Independent re-verification (not trusting the coder's scripts), all green:
  - the Renamed table (docs/UPGRADING-1.4.md:79-121): 41 rows re-parsed and set-equal to
    `config/settings.toml`'s 41 `replaces` entries / 62 distinct old forms in BOTH directions, every new key
    present in the schema (73 keys); my own parse, 0 mismatches.
  - the 18 "Gone" env names (docs/UPGRADING-1.4.md:132-151): `git grep` over the tree outside docs/CHANGELOG -
    remaining occurrences are comments, schema doc lines and test/tool fixtures only; no production read.
  - the 6 "Moved" shim names: all six built by `legacy_env_settings` in
    engines/qfn/include/strata/core/settings_file.hpp:119 (dirty_cap_mb, qsa_beside, gdn_p40, prefill_mmq_skip,
    sm61_dense_mmq, sm61_dense_mmq_skip), and all six keys exist in the schema.
  - the 13 "Deleted" names: exact set equality with the p6 branch's `DELETED_ENV_NAMES` (git show
    saguaro/q1-p6-delete-names:serve/server.py); the two stay-names (SAGUARO_GLM_CPU_PIN_1S,
    SAGUARO_GLM_MULTI_BOUNDARY_READ) correctly excluded; the 239548a1b cell corrections are real (the doc no
    longer claims "the only value it ever took" nor "two writes are gone" - the branch keeps the
    ImportError-fallback write, which the doc's cell now mirrors).
  - force_config history: present in v1.4.0-beta.2's and beta.3's config/settings.toml, absent in
    v1.4.0-beta.4's and the current schema, and not in the schema now - both docs' "in beta.2/beta.3, gone
    before beta.4" claim holds (the coder's correction of its own first draft, confirmed).
  - rollback: tag v1.3.13 exists; saguaro.sh/saguaro.py carry `--update --ref` (saguaro.py:4342 names the
    ref path); every file the docs name exists (tools/settings_schema.py, tools/migrate_env_names.py,
    tools/migrate_live_config.py, tools/turbo_registry.py's `migrate_turbo_config`,
    tools/check_production_configs.py, tools/check_env_ban.py, config/env_reads_allow.txt,
    tests/fixtures/live_configs/, docs/dev/P4-SPLIT-MAP.md, docs/SETTINGS-1.4.md, docs/SETTINGS-TOML.md,
    docs/SETTINGS.md, README.md) and the doc links resolve.
  - the new-feature names: all schema entries say `env = false` (0 exceptions); `memory_mode`, `ram_cap_mib`,
    `vram_cap_mib`, `full_context_conversations`, `oom_priority`, `ignore_machine_profile`, `rank_ceiling`,
    `turbo` in the schema; `SAGUARO_PRIORITY_READS` / `SAGUARO_PRIORITY_LOW_MIN_SHARE` (default 0.25,
    engines/qfn/include/strata/program/priority_reads.hpp:28) and the `/metrics` names
    (`saguaro_overallocated`, `saguaro_overallocation_shortfall_bytes`, `saguaro_pin_failed`,
    `totals.by_priority`, `prio=`) all present in the tree (generate.cpp:7053ff, memory_modes.hpp,
    env_reads_allow.txt); the two pre-ban stay-names allowlisted in config/env_reads_allow.txt.
- Brief's mechanical checks: feature-OFF byte-identity N/A (no code path touched - the diff is insertion-only
  markdown; `git diff` shows zero '-' lines in CHANGELOG.md, the beta blocks below the new section are
  untouched); locks/threads/stdout interleaving N/A (no code); the generated file serve/qfn_engine.py is not in
  the diff; no test file in the diff, so no answered->refused flip and no weakened assertion; no paths outside
  the repo and no secrets in the diff (scanned).
- The HIP syntax check, run per the run brief (the plan names no build step and the diff is GPU-free, but the
  check is this run's GPU-compile confirmation and is never deferred):
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` -> rc 0, "src/ 101 of 101, engines/qfn 82 of
  82 HIP compiles clean for gfx1201" (scratch/review_hip_syntax.out). No CUDA build owed: the plan names none
  and the diff touches no GPU source (house precedent for a GPU-free docs diff). No GPU test binary, engine or
  nvidia-smi run; the card checks the release owes are M4's, on the p6 branch.

## Plan conformance

| # | PLAN item | status |
|---|---|---|
| 1 | CHANGELOG.md: a single `### Saguaro 1.4.0` section ABOVE the beta blocks (beta blocks kept, unchanged): what 1.4 is for a user (memory runtime, settings.toml, over-allocation warning instead of refusals (D-041), priority reads, the unit-split engine), then "Upgrading from 1.3.x" (every removed/renamed setting, env name, file - P6 deletions, SAGUARO_OFFLINE gone, configs the update rewrites, rollback `./saguaro.sh --update --ref v1.3.13`), and "Known differences" (greedy text not byte-identical, "under investigation"; Turbo options) | done - 0ef813372 (section, insertion-only above the untouched beta block, all five user bullets + the upgrade list + both Known-differences bullets present, CHANGELOG.md:14-98); 851500da8 corrected the force_config sentence with the tag evidence |
| 2 | docs/UPGRADING-1.4.md: the longer upgrade form with the exact old -> new name table, generated from the tree (grep the P6 rename/delete lists and env_ban), not from memory | done - 851500da8 (new, 222 lines; sources named in REPORT section 2: config/settings.toml's replaces, docs/SETTINGS.md, settings_file.hpp's legacy_env_settings, the migrate tools, check_env_ban.py + env_reads_allow.txt, and the p6 branch's DELETED_ENV_NAMES in history); 239548a1b fixed two Deleted-table cells found by re-checking |
| 3 | "Check every name you list exists (new) or is gone (old) in the tree" | done - coder's scratch/verify_names.py 164/0 and scratch/verify_docs_tables.py 175/0 re-run green by me, plus my own independent re-verification of every table and claim (above). One honest caveat, disclosed by the coder and re-confirmed by me: the 13 deleted names are gone in the p6-delete-names branch's tree, not yet in this base (M1) - a manager merge-or-strike decision, not a coder miss, since the plan itself lists the P6 deletions as 1.4.0 content |
| 4 | "Commits on the local branch (the manager pushes)" | done - 4 commits on saguaro/q1-rel-140-notes (0ef813372, 851500da8, 239548a1b, 425bd8f36), named-path adds, no push (the manager's, by design) |

No required item missing or deferred. No test changed or weakened (none in the diff).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree; docs-only diff, no
runtime/engine/spec surface. The rule ids the docs cite - CFG-2, D-041, D-053, CTX-8, D-033, BLD-1, D-034 -
were cross-checked against their in-tree citations, e.g. docs/RELEASE-CHECKS.md:84 for D-041, and match the
docs' usage).

## Run discipline

REVIEW-RESULT.md the only file written and committed (named-path `git add -f` past the shared exclude, the
house pattern); no code, docs or plan file edited; no BLOCKED.md (the verdict is not FIX-FIRST and nothing here
is blocked - M1 is a manager release-ordering decision, flagged above and in the REPORT); no GPU, no engine, no
nvidia-smi, no CUDA build; the HIP syntax check run once, rc 0; relative paths only (the two toolchain paths
only as the brief's own command arguments); scratch/ for every output (review_verify_names.out,
review_verify_docs_tables.out, review_hip_syntax.out); no cd, no git stash, no pkill -f / pgrep -f, no
sub-agents, no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; no push.