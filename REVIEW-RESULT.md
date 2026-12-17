# REVIEW-RESULT-p6-names-classify — review of 8136ddd990..HEAD against PLAN/REPORT-p6-names-classify.md

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 8136ddd99080d235aed6b12d7c31070089edbab7..HEAD` (5 commits, 4 new files: `tools/names_scan.py`
1188 lines, `tools/names_check.py` 109 lines, `config/names.csv` 2401 lines, `REPORT-p6-names-classify.md`).
No product code in the diff (`git diff --name-only` = those four files only). Read-only review; the only file
written is this one.

## Plan conformance

The PLAN names three numbered steps plus the report; it names no PLAN-UPDATE or RCA file as binding. Every item:

| # | PLAN item | status | evidence |
|---|---|---|---|
| 1 | Inventory every SAGUARO_*/MAYA_*/STRATA_* name read anywhere, file:line per read, plus the configs that set each | done (7490fb2a7a, fix a3df831709) | `tools/names_scan.py`; re-run by this review: 6432 occurrences = 3730 read sites / 2391 names, 377 writes, 0 unclassified, rc 0 — matches the REPORT. The inventory table itself lands in gitignored `scratch/names_inventory.tsv` (regenerable by the tool); the durable CSV (item 2) carries where_read file:line per site. The configs-set column exists only in the TSV (see nit 3) |
| 2 | `config/names.csv`: name, where read, default, does (one line), class in {KEEP-SETTING, TUNING, DEBUG, DEAD, BEHAVIOUR-CHANGING-DELETE}; never guess a default | done (681769d310) | header exact; 2400 rows; classes exactly the five required (recounted from the CSV: TUNING 2076, DEBUG 273, KEEP-SETTING 38, DEAD 9, BEHAVIOUR-CHANGING-DELETE 4 — matches REPORT:111-117); defaults drawn from code literals / SETTINGS.md / "unset", no guessed values; spot-checked cites land on real reads (`src/hy4/hy4_model.cu:14027`, `src/ik2/ik2_main.cu:17036`, the four BCD read sites `src/core/glm_fast_path.cu:8642,4159,4183,4384`, `src/program/generate.cpp:3267`, `engines/qfn/src/kernels/cuda/native_mmvq.cu:3061`); no invented fixture names in the CSV (grep: 0); no secret values (names/defaults/descriptions only) |
| 3 | `tools/names_check.py --check`: fails when a name the tree reads is absent from the CSV | done (97173ccf61) | check at `tools/names_check.py:71-75` (plus unclassified at :52-55, stale row :76-78, stale ledgers :79-83); re-run by this review: rc 0, "2391 names / 3730 sites / 2400 rows" — matches REPORT |
| 4 | REPORT: counts per class, the DEAD list, the BEHAVIOUR-CHANGING-DELETE list for Ken | done (b1d6ee52df) | REPORT:109-117 counts match the CSV recount; DEAD list independently re-verified: the seven "zero code occurrences" names appear in the tree only in the ledger tool and `docs/SETTINGS.md` (grep over src/ engines/ include/ tests/ serve/ tools/ models/ configs/ bench/ saguaro.py); `SAGUARO_OFFLINE`'s two writes confirmed at `engines/qfn/strata_control/offline.py:60` and `serve/qfn_engine.py:4584`, read nowhere; the 4 BCD rows each carry a DIVERGENCE.md verdict for Ken |

The plan's referenced parent item, ref/PLAN-migration.md:256 P6 item 5 ("names.csv classification of the ~2,424
names (Ken reviews behaviour-changing deletions)"), is served: 2400 names classified, the 4 behaviour-changing
deletions are listed for Ken, nothing deleted, no config touched. No test changed from answered to refused and no
assertion weakened — no test file is in the diff (the plan names no test module; REPORT:191 says the same).

## What this review ran (CPU only, one at a time)

- `python3 tools/names_scan.py` — rc 0; counts identical to the REPORT's.
- `python3 tools/names_check.py --check` — rc 0 (the plan's item-3 interface).
- Spot-checks above (sed/grep against the cited lines and the CSV).

GPU tests left to the manager: **none** — the change is pure source analysis (two scripts + one CSV); there is no
GPU component, no engine build and nothing to run on a card.

## Brief's checklist

- Correctness bugs: none found in either tool (see nits for heuristic bounds).
- Behaviour with the feature OFF unchanged: trivially satisfied — no product code in the diff; the new tools run
  offline and `names_check.py` writes nothing (`tools/names_check.py:15-17`).
- Locks / threads / stdout interleaving: n/a — single-threaded scripts, no locks, plain prints.
- Generated file: `serve/qfn_engine.py` not in the diff; the generated `serve/env_switches.py` is correctly
  excluded from the scan with its reason (`tools/names_scan.py:105-106`).
- Paths outside the repo: none — both tools read only under `ROOT` (tree, `configs/*.json`, `docs/SETTINGS.md`);
  REPORT:127-129 notes the live `/opt/llm/saguaro/configs` was not read. No secrets anywhere in the diff.
- Tests that exercise the change: the tools' own runs (above) are the exercise; see nit 5.

## Findings by severity

### Blocking

None.

### Nits

1. **REPORT's class-order claim vs the code.** REPORT:100-107 (and `tools/names_scan.py`'s docstring :71-84)
   present the suffix-based KEEP-SETTING check (`_FILE`/`_DIR`/…) as part of the KEEP-SETTING step that precedes
   DEBUG; `classify()` (`tools/names_scan.py:1121-1133`) actually checks DEBUG token segments (:1127-1128) before
   the KEEP suffixes (:1131-1132). Effect: `SAGUARO_KV_VERIFY_FILE` (config/names.csv:1665) and
   `SAGUARO_VERIFY_PROFILE` (config/names.csv:2356) are DEBUG, not KEEP-SETTING. The config-set-before-tokens
   part (`IK2_STATS` KEEP-SETTING) does match the code. Doc/report inaccuracy only; the outcomes are defensible
   (a dev-only file knob stays dev-only). Fix the prose or the order, Ken's call.
2. **Duplicate file:line in where_read.** 343 of 2400 rows list the same site twice (e.g.
   `SAGUARO_DS4_MOE_TOKEN`, config/names.csv:396 → `src/ds4/ds4_model.cu:2250` twice). Verified this is a real
   double read (two `getenv` calls on line 2250), not a scanner double-count — but it reads like one; a count or
   a dedup note would stop the next reviewer chasing it.
3. **The plan's DECISIONS.md citation does not exist as named.** PLAN:3 cites "ref/DECISIONS.md (the
   no-new-env-keys rule, settings.toml as the one surface)"; neither phrase is in `ref/DECISIONS.md` at this base
   or at HEAD (the effective rule is CFG-2, ref/SPEC-saguaro.md:251). Nothing is violated — the change adds no env
   key and changes no config — but the citation is stale.
4. **The inventory's configs column is scratch-only.** Item 1's "plus the configs that set each" lives only in
   gitignored `scratch/names_inventory.tsv`; the durable CSV has no configs column (the 13 config-set names are
   KEEP-SETTING by the rule, REPORT:124-129 lists them). Acceptable under the plan's letter (item 1's deliverable
   is the inventory, which the committed tool produces on demand), but folding the column into the CSV would make
   item 1 durable too.
5. **No committed tests for the new tools; the lint is not wired anywhere.** The REPORT's four negative tests were
   ad hoc and are not in the tree, and `tools/names_check.py` runs in no lint runner (REPORT:219-220 flags this
   as a follow-up; the plan asked for the tool only, so this is not a plan gap). Until wired, "the CSV stays
   complete" (PLAN:10) holds only when someone runs the tool.
6. **`second_arg_literal`'s backward scan is string-blind** (`tools/names_scan.py:963-973`): a `)`/`,` inside a
   preceding string on the line could misplace the call head. Bounded by design (falls back to the documented
   default or "unset"; "a wrong default is worse than none", :1074-1078), so risk is low; noted for the record.

Rules checked: CFG-3 (ref/SPEC-saguaro.md:252, recorded by D-005 in ref/DECISIONS.md) — the classification half
of the rule is what this change implements; no CFG-1/2/4..7 rule is touched (no config, tuning or behaviour change).