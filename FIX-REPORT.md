# FIX-REPORT.md - REVIEW-RESULT.md's findings, fixed (p6-delete-names)

Base: branch `saguaro/q1-p6-delete-names`, HEAD before the fixes was `d4fb8d6989`. Two fix commits sit on top of it
- `fc7df48404` (FIX-FIRST 1) and `591ab567e1` (FIX-FIRST 2). CPU only: no GPU binary run, no engine started, no
nvidia-smi load. Both fixes touch Python, docs and generated files only - no C++ - so the GPU work owed to the
manager is REVIEW-RESULT's list, unchanged (below). Each finding -> what changed or why not:

## FIX-FIRST 1 - SAGUARO_OFFLINE was not deleted -> deleted (one of its two writes is blocked; manager's call)

The plan (PLAN-p6-delete-names.md:9-10, Ken 12-17) and ref/DELETIONS-FOR-KEN.md's DEAD 9 say delete SAGUARO_OFFLINE
- its two writes and its doc rows; the branch had kept both writes and reworded the rows. Done in `fc7df48404`:

- `engines/qfn/strata_control/offline.py`: the `"SAGUARO_OFFLINE": "1"` entry is out of `OFFLINE_ENV` (and the group
  comment no longer promises a third group). The other offline env entries stay, per the plan.
- `serve/server.py`: `DELETED_ENV_NAMES` gains SAGUARO_OFFLINE (now thirteen), so a config or shell still carrying it
  is named once at load like the rest; the table's comment no longer carves it out.
- `serve/test_legacy_env_warn.py`: the two tests invert with it - `test_the_offline_marker_is_named` (the marker is
  named) and `test_the_table_is_the_thirteen`.
- `docs/SETTINGS.md`: the SAGUARO_OFFLINE table row is dropped; the 1.4 note loses its "keeps its writes" sentence.
- `docs/FEATURES.md`: the Server-env mention is dropped. `CHANGELOG.md`: the 1.4 bullet loses its "keeps its two
  writes" clause.
- `tools/names_scan.py`'s `DEAD_NAMES` note and `config/names.csv` regenerated to match.

**Blocked - `serve/qfn_engine.py:4584`'s ImportError fallback write is NOT deleted.** The task forbids hand-editing
serve/qfn_engine.py ("change engines/qfn/serve/server.py and run tools/saguaro/extract_qfn_engine.py"), and neither
that source nor the generator exists in this worktree: the generator was deleted by ancestor `3b064de7d9` ("serve/
qfn_engine.py is the source; delete Strata's dead server"), and the file's own header (serve/qfn_engine.py:2-3) now
says "This file is the source: edit it directly". So the instruction's prescribed method is impossible here and the
file's own header says the opposite of "never edit". REVIEW-RESULT flags exactly this conflict and defers it to the
manager; I left the line untouched rather than hand-edit a forbidden file or invent a generation pipeline. **The
manager should resolve which governs**: (a) permit the direct one-line edit (the file's header says it is the source),
or (b) accept the write staying. Note the write only fires if `strata_control.offline` fails to import - an abnormal
fallback - and nothing in the tree reads the name, so its staying changes no behaviour for a user who never set it.
Until then SAGUARO_OFFLINE is deleted everywhere except that one fallback write.

Verified: `python -m unittest serve.test_legacy_env_warn` 18/18 OK.

## FIX-FIRST 2 - docs/GLM-KDA-GRAPHS.md was deferred, not dropped -> dropped

The plan binds "every follow-up in the doc's 'Follow-ups' section" (PLAN-p6-delete-names.md:11); ref/DELETIONS-FOR-
KEN.md's Follow-up 5 ("Doc rows to drop with the four", :85-87) names `docs/GLM-KDA-GRAPHS.md` (KDA_GRAPH's page)
among them. The branch kept the page reworded and listed it as an open question - a deferral the review marks FIX-
FIRST. Done in `591ab567e1`: the page is dropped, and its two incoming links go with it - docs/SETTINGS.md's
`SAGUARO_GLM_DSA_FFN_GRAPH` row and docs/FEATURES.md's CUDA-graphs contract row both lose the "[scope and checks]
(GLM-KDA-GRAPHS.md)" pointer (the rows' own text stands). `config/names.csv` regenerated (the DSA_FFN_GRAPH does
text follows the SETTINGS.md row). No other reference to the page remains (grep clean).

The feature itself is unchanged - only its on/off env name was deleted in step 1, pinned to the compiled default -
and the page's still-owed v1.1.72 card checks stay owed (below). The page's content is recoverable from git history
if the manager re-reads Follow-up 5 as "the rows about the name, the page may stay reworded"; that re-read is the
manager's call, so I carried out the plan's literal text rather than defer again.

Verified: `python tools/names_scan.py --csv` rc 0.

## Nit 1 - the REPORT was committed although the plan says "untracked" -> not changed (the manager's call)

REPORT-p6-delete-names.md was committed by the coder (`d4fb8d6989`), force-added past the exclude; PLAN-p6-
delete-names.md:16 says it should be untracked. I did not unwind it: (1) this task's own directive is to commit
FIX-REPORT.md, so committing the reports follows the task's directive - the coder read it the same way and REVIEW-
RESULT acknowledges that reading ("extra work rather than a missing item, so not FIX-FIRST on its own"); (2) unwinding
`d4fb8d6989` now means a rebase across my two fix commits - a history rewrite that is neither cheap nor safe to do
unattended; (3) the "amend the exclude" option is outside my worktree (the shared info/exclude lives in the git dir,
which I must not write to). State note: the current exclude no longer names REPORT-p6-delete-names.md (`git check-
ignore` matches only FIX-REPORT.md), so the report is tracked and not ignored - a consistent state if the manager
prefers it tracked. **The manager's call**: leave it tracked, or rebase to unwind `d4fb8d6989`.

## Nit 2 - the `tools/names_scan.py  SAGUARO_X` allowlist pair -> not changed (acceptable; the fix is the manager's preference)

REVIEW-RESULT marks this "Acceptable": a pre-existing docstring false positive (names_scan.py's R2 shape line,
unchanged from the base) papered over with an allowlist pair, consistent with the two such pairs the house already
carries (tools/gen_env_switch_table.py, bench/card-1310/test_card1310.py). The cleaner fix (rewording the docstring)
is flagged "if Ken prefers" - the manager's preference, which I cannot determine unattended. It is also not the one-
liner it reads: names_scan.py carries `getenv("SAGUARO_X")` on two lines - :26 (the R2 shape) and :58 (describing
gen_env_switch_table.py's own docstring quote) - so removing the pair means rewording both while keeping :58's
description of the other tool accurate, and the house keeps the other two pairs regardless, so the gain is one pair of
three. Left as-is (the house norm). If the manager wants the cleaner fix: reword both lines to the `SAGUARO_<X>`
placeholder convention check_env_ban.py's own docstring already uses (the `<` keeps the ban tool's shape from
matching), then `python tools/check_env_ban.py --write` and review the one-pair diff.

## Nit 3 - the rest<4 guard's escape hatch is gone in both directions -> by design, no fix

REVIEW-RESULT: "Not a bug - noted so the manager sees it." The plan asked for exactly this (SAGUARO_GLM_CPU_PIN:
"auto behaviour only, the rest<4 guard stays"). With the name deleted there is no way to force the pin past the
too-few-cores guard or to refuse it - the deletion's cost, which ref/DELETIONS-FOR-KEN.md flags. No action taken.

## GPU work owed to the manager (none run here)

My fixes touched no C++ (Python + docs + generated files only), so this is REVIEW-RESULT's list, unchanged:

1. `glm_pack_graph_test` on a card with a real pack: the reworked `maya::core::kda_graph_force()` hook's A/B - 192
   full-vocabulary logit rows bit for bit on and off, snapshots/reset, the mixed-plan liveness steps (the upstream
   v1.1.72 check). FIX-FIRST 2 dropped the page that documented these checks; the test itself
   (tests/glm_pack_graph_test.cpp) is intact.
2. The plan's pre-release card check: GLM decode with graphs ON (the pinned compiled default) vs the live profile's
   `=0` on mangonel - exact either way, measured flat (14.8-16.5 tok/s both arms per the ref doc).
3. `file_expert_source_test` on a build host (the QFN cmake cannot configure in this worktree - third_party/llama.cpp
   absent, pre-existing): the cache-hint regression guard is new.
4. Full CUDA and HIP builds of the tree (the KDA_GRAPH pin's HIP arm and the CPU_PIN edits touch both backends).

## Tests run (CPU only - the plan-named modules, one at a time)

- `python -m unittest serve.test_legacy_env_warn` - 18/18 OK (after FIX-FIRST 1; includes the two inverted tests).
- `python tools/test_repeatable_switches.py` - 5/5 OK (after both fixes).
- `python tools/names_scan.py --csv` - rc 0, 0 unclassified, 2396 rows (regenerated config/names.csv for both fixes;
  the CSV's other churn is serve/server.py line shifts from the DELETED_ENV_NAMES edit).

Not run: check_env_ban / names_check / gen_env_switch_table - not plan-named test modules, and the fixes added or
removed no env read, so the allowlist and the switch table are unaffected (serve.test_legacy_env_warn's TableCurrent
test confirms env_switches.py is still what the scan gives).

## Rules checked

No GPU binary run, no engine, no nvidia-smi load (no C++ changed, so nothing to build). Worktree containment (every
path relative; the only absolute path typed is the allowed venv python). scratch/ for temp files (names_scan's
inventory). Only the plan-named test modules run, one at a time. serve/qfn_engine.py never edited (FIX-FIRST 1's
blocked write documented above for the manager). Named-path commits, no `git add -A`, no stash, no sub-agents. No
attribution lines. This report is force-added past the shared info/exclude that names FIX-REPORT.md (line 43) - the
house way, and the task directs the commit.