# REVIEW-RESULT - CI3 tools-after-u85 (`git diff f5a1fee43..HEAD`, branch `saguaro/q1-ci3-tools-after-u85`)

MERGE-WITH-NITS

Reviewed: `33380921c` (item 1), `b67a7ee05` (item 2), `73ee811c3` (item 3), `9d46ebf75` (report) against
`PLAN-ci3-tools-after-u85.md` / `REPORT-ci3-tools-after-u85.md`. The diff is four files: three code/test lines
of substance plus the report. No code was edited by this review.

## Item 1 - `resolve("inkling-2-small")` hidden again (33380921c) - correct

- The decision follows the record, not invention: `REPORT-u85-merge.md` (at `9291f66ac`) defers the entry
  in exactly the three places the report quotes - its line 6 ("the upstream Inkling-2-Small setup entry is
  1.2.6 work"), 107-109 ("the data ... is in and inert; the entry itself needs upstream's `ik2_fit`
  `model=`/`plan_gpus`/`max_gpus` tables ... 1.2.6") and 122-123 (the trap list: "`tools/maya_quants.py` now
  carries `IK2_SMALL_*` and `ik2_fit_size` while `tools/ik2_fit.py` has no `model=` parameter" - confirmed,
  `tools/ik2_fit.py` has no `model=` anywhere in its function signatures).
- The half-in path the report says it *ran* is real on this tree, traced to its line: `saguaro.py:9994` is the
  only production caller of `resolve`; base returned `('ik2', 'iq2_xxs-mix')` (measured below); `model_option`
  (`saguaro.py:10008-10017`) set `a.ik2_quant=iq2_xxs-mix`; `IK2_QUANTS` (`tools/maya_quants.py:249`) never
  names it; `ik2_entry` (`saguaro.py:9389-9394`) fails non-strata quants on the strata block with
  `"{IK2_MANIFEST} names no {Q.shown('ik2', quant)}"`, and `OTHERS` at `tools/maya_quants.py:173` renders
  exactly the report's quoted `Inkling 2 Mini · IQ2_XXS-mix` - the manifest does hold the `small` block, so the
  old failure message was the false claim the report says.
- After: `resolve` returns None (`tools/maya_quants.py:325-330`, the comment in the branch's place) and
  `--model inkling-2-small` gets the generic unknown-model line (`saguaro.py:9995-9999`), as the report's open
  question 1 states. The old test contract predates the merge: `assertIsNone(Q.resolve("inkling-2-small"))` is
  `86f351b28:tools/test_setup_ik2.py:63`, and `IK2_SMALL_IDS` is absent from that pre-merge `maya_quants.py` -
  the `resolve` branch was upstream's side, confirmed.
- Data kept for 1.2.6 and still live: `IK2_SMALL_IDS` is read by `is_ik2_mini` (`tools/maya_quants.py:91`),
  which keeps a hand-written Small config named Small and hidden-thinking - the call site is
  `serve/server.py:11294` and its `inkling-2-small` fixture (`serve/test_inkling2_frontend.py:473-478`) does
  not go through `resolve`, untouched. The hide is consistent with how the tree defers Ling
  (`serve/web/models.js:580-582`). No doc/test asks `resolve` for a small name: the docs-id test
  (`tools/test_docs_new_engines.py:26-28`) scans only `--model inkling...` in pages that never carry one
  (`docs/INKLING2.md:190` is a hand-config example, not a setup id), and it is green in the full run below.

## Item 2 - the by-hand Inkling effort is `high`, the test was stale (b67a7ee05) - correct side fixed

- The plan asked which side is right and the report shows its work; each pillar checks out:
  `serve/test_inkling2_frontend.py:509-516` pins the *name-for-name identical* hand config to
  `(temperature 1.0, top_p 1.0, high)` in the green server suite - the tree could not stay self-consistent
  with the tools test pinned to `auto`; the `MODEL_DEFAULTS` contract and the `auto`-means-the-card-names-none
  rule are the table's own words (`tools/maya_quants.py:31-39, 50-60`); the setup's own Mini config carries
  `high` (`tools/test_setup_ik2.py:486`); `model_defaults` is untouched by this branch - the disagreement was
  the merge's, cleaned into its current form by `a43f1997b`/`49e27091a`, so the fix had to land on the test.
- Measured on this tree: base `model_defaults({exe: saguaro-ik2, --model Inkling-2-Mini-UD-Q4_K_XL.gguf})`
  already returned `high` (scratch run of `f5a1fee43:tools/maya_quants.py`), so the old test line was exactly
  CI's failure 2; and both ik2 rows are the same numbers, so no config's sampling moves
  (`tools/maya_quants.py:54,60,74-76`).
- The new test line asserts the whole tuple (`tools/test_setup_ik2.py:82-85`) - strictly more pinned than the
  old `[1]`-index.

## Item 3 - `ask()` seconds rounded to nothing; `time.monotonic` + 6 digits (73ee811c3) - correct, deterministic

- The diagnosis holds and is not a weakened check: `serve()` waits for `/health` 200 before the CLI starts
  (`tools/test_quality_score.py:160-172`), the mock answers instantly, so `round(secs, 2)` (`f5a1fee43`
  version, `tools/quality_score.py:233`) legitimately produced `0.0` for millisecond rows on a fast runner -
  the flake was the *measurement*, and `assertGreater(x["seconds"], 0.0)` (`tools/test_quality_score.py:195`)
  stands unchanged.
- `time.monotonic()` (`tools/quality_score.py:230,233`) cannot go backwards on a clock step, and 6-digit
  rounding reaches 0.0 only below 0.5 us - no HTTP round trip does. `seconds` has exactly one reader in the
  tree (grep: `tools/test_quality_score.py:195`; `tools/maya_quant/zs_tasks.py`'s same-named default
  `results.jsonl` never reads the key), so nothing depends on the two-digit form.

## The review's standing checks

- **Behaviour unchanged elsewhere**: the diff changes one name's fate in `resolve` and one float's precision.
  Every other `resolve` input walks the same lines (the loop order is untouched; no earlier branch matches a
  small id), every other `ask()` field is untouched. No feature flag exists here, and non-Small paths are
  byte-identical.
- **Locks**: none introduced; `is_ik2_mini`/`model_defaults` are pure dict reads.
- **Threads / stdout interleaving**: nothing threaded changes; `quality_score.run()` is one loop printing
  complete lines with `flush=True` (`tools/quality_score.py:292-294`); `serve/server.py` is not in the diff.
- **Generated file**: `serve/qfn_engine.py` is not in the diff at all (`git diff --name-only` = the 4 files),
  so it cannot have been hand-edited on this branch; `tools/saguaro/extract_qfn_engine.py` untouched too.
- **Tests really exercise the change**: on the base file `resolve('inkling-2-small')` returned
  `('ik2', 'iq2_xxs-mix')` and `model_defaults` returned `high` against the old expectations None / `auto` -
  precisely CI's two failures; both now match HEAD (verified by scratch run, then removed).
- **Paths and secrets**: no added line introduces an absolute path or a credential; the report names only
  `/opt/llm/saguaro/.venv/bin/python` as the interpreter, as other reports in this repo do.
- **Commits**: one file per numbered commit, the report separate; no Co-Authored-By / Claude-Session /
  Assisted-by lines (grepped all four messages).

## Findings

1. **The report overstates the console format** (nit, doc). `REPORT-ci3-tools-after-u85.md:90` and commit
   `73ee811c3` say "actual runs still print `12.34 s`": `tools/quality_score.py:293` prints the raw `seconds`
   float, so with `round(…, 6)` at `:233` an actual run prints `12.345678 s` (and a 4 ms mock row prints
   `0.007231 s`). Harmless - no reader parses it (see above) - but the sentence is wrong; six digits is what
   the runs will now show. No code fix needed; if the owner wants `12.34 s` on screen, that is a `:.2f` on the
   print, not a revert of the measurement.
2. **Stale line reference repeated** (nit, doc). The report (`:36`) cites `serve/server.py:11287` for the
   hidden-thinking line; the call site is `serve/server.py:11294` on both base and HEAD. The drift predates
   this branch (`a43f1997b` wrote 11287; `maya_quants.py:83` repeats it), so this branch only inherited it.
3. **Beyond the report's title, `resolve` also stops knowing the three *file-set* ids** (`inkling-2-small-iq2_xxs-mix`,
   `-iq1_s-mix`, `-iq1s`, `tools/maya_quants.py:222-224`) since they all sit in `IK2_SMALL_IDS`. Intentional
   and consistent with deferring the whole entry - no caller of those ids survives on this tree - noted so the
   1.2.6 owner restores all six names, not just the model name.

## Test runs (this review, CPU-only, stdin `/dev/null`, `/opt/llm/saguaro/.venv/bin/python`)

| what | result |
|---|---|
| `tools.test_setup_ik2` | OK (58) |
| `test_setup_ik2.Names.test_shown_and_ids` + `.test_defaults` (the two CI names) | OK (2) |
| `tools.test_quality_score` (starts the mock server on a localhost port) | OK (14) |
| `python -m unittest discover -s tools -p "test_*.py"` | **Ran 1533, OK (skipped=84)** in 200 s |
| base-vs-HEAD probe of `resolve` / `model_defaults` (scratch, then removed) | base: `('ik2', 'iq2_xxs-mix')` + `high`; HEAD: `None` + `high` |
| `py_compile` of the three changed files | clean |

Deviation from the plan's letter: the plan's full discover says "on a CLEAN checkout (`git worktree add
scratch/ci HEAD`)". This review ran it in this worktree instead - the tree is clean at HEAD (`status`
verified), and `git worktree add` writes registration data into the *shared* gitdir outside this worktree,
which the review's path rules forbid. Same content, same result as the coder's clean run (1533, OK,
skipped=84). Logs: gitignored `scratch/review-*.log`.

## GPU, left to the manager

Nothing is owed for this diff and nothing GPU was touched here: the diff names only three Python files and a
report - no engine source, no CMake, no `serve/qfn*`; no GPU test binary was built or run, no nvidia-smi.
Standing card duties (the u85 KL/answer-risk list) remain the manager's and this branch does not enter them:
no resolve path can reach the engine, both `MODEL_DEFAULTS` ik2 rows are the same numbers, and the effort
naming only records the template's own level (report item 2, fifth bullet, confirmed against
`tools/maya_quants.py:50-60`).
