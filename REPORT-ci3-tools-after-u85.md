# CI3 - the three tools tests that went red on dev since the u85 merge

GitHub run 46623830072 (dev `f5a1fee43`): the server step is green (ci2); *Installer and tools tests*
failed 3 of 1528. All three were u85 fallout: two came in inside the merged `tools/maya_quants.py`
against the untouched `tools/test_setup_ik2.py`, one is a runner-speed assumption in
`tools/test_quality_score.py`. Base `f5a1fee43`, branch `saguaro/q1-ci3-tools-after-u85`. No GPU, no
network beyond localhost ports; `serve/qfn_engine.py` and its generator untouched; CHANGELOG not
touched (as in ci1/ci2).

## 1 - `test_setup_ik2.Names.test_shown_and_ids`: `Q.resolve("inkling-2-small")` returned a file set - it resolves again to nothing (commit `33380921c`)

**Small is not meant to be resolvable now.** REPORT-u85-merge.md (in `saguaro/q1-u85-merge`'s
history) defers it in three places: "the upstream Inkling-2-Small setup entry is 1.2.6 work";
"**Inkling-2-Small's setup entry** (plan step 2): the data ... is in and inert; the entry itself
needs upstream's `ik2_fit` `model=`/`plan_gpus`/`max_gpus` tables and their catalog fields in our
one-server `serve/models.py` - 1.2.6"; and the trap list ("`tools/maya_quants.py` now carries
`IK2_SMALL_*` and `ik2_fit_size` while `tools/ik2_fit.py` has no `model=` parameter"). The test line
`assertIsNone(Q.resolve("inkling-2-small"))` predates the merge (`86f351b28:tools/test_setup_ik2.py:63`)
and states the 1.2.5 contract; the `IK2_SMALL_IDS` branch in `resolve` is upstream's, from the side
that has the setup entry.

Half-in was not hypothetical - it was run on this tree: `--model inkling-2-small` → `resolve` →
`model_option` sets `a.model=Inkling-2-Mini, a.ik2_quant=iq2_xxs-mix`; the quant list the picker
walks (`Q.IK2_QUANTS`) never names that key, and the model step dies on
`download.json names no Inkling 2 Mini · IQ2_XXS-mix` - while download.json *does* hold the `small`
block; our `ik2_entry` (kept ours) has no Small branch. A name that resolves into a false claim is
worse than no name.

Hidden the way the tree hides the other deferred entries (the four-line Ling note in `models.js`
per nit 10; the `SHOWN_KEY` note in this file): the branch is gone from `resolve` and a note in its
place says where it belongs (1.2.6, REPORT-u85-merge.md); **all upstream data stays** - the ids,
`IK2_SMALL_FILE_IDS`, `ik2_small_key`, `ik2_fit_size`, `SHOWN_KEY`, download.json's `small`, the
profile, the kernels. The menus were already clean (`choose_ik2_quant` lists `Q.IK2_QUANTS`; the
Models page catalog is ours); `resolve` was the only door. `is_ik2_mini` keeps reading the ids, so a
hand-written Small config still names itself Small and still gets `IK2_HIDDEN_THINK`
(`serve/test_inkling2_frontend.py:475`'s `inkling-2-small` fixture untouched, checked by import).

## 2 - `test_setup_ik2.Names.test_defaults`: the by-hand Inkling config's effort is **`high`** - the test was the stale side (commit `b67a7ee05`)

The 1.2.4 rule (`dcd00ea32`, `239a21b19`): an installer-less config fell to the family row
`MODEL_DEFAULTS["ik2"]`, which said `auto` ("its card ... names no sampling ... 'auto' its
template's own effort"), while a setup-installed Mini took the `ik2-mini` row `"high"`. u85 replaced
that fallback with upstream v1.1.86's `model_key` rule (kept and cleaned in review F3 `a43f1997b`):
`model_defaults` asks `is_ik2_mini(cfg)`, whose hand-written fallback is Mini (nit 11 `49e27091a`:
"the setup offers only Mini here ... a hand-made Mini config ... must not be read as Small"). A
by-hand config naming `Inkling-2-Mini-UD-Q4_K_XL.gguf` is the offered model and reads its row:
`high`. The test never changed, so CI caught the pair disagreeing.

Which side is right - upstream's `high`:

- The two rows' comments (both versions, ours and upstream's) state the model's own level: "the
  level its template's own default, 0.9 - 'high' by name". `MODEL_DEFAULTS` is documented as
  "what a config without them runs with: ... the thinking level a request without one gets"; `auto`
  in that table means *the card names none* (the MiniMax row's own words). Inkling names one.
- The green server suite already answers `high` for the identical config:
  `serve/test_inkling2_frontend.py`'s `Defaults.CFG` is that same hand shape (exe +
  `--model Inkling-2-Mini-UD-Q4_K_XL.gguf`, no installer) and pins `(temperature 1.0, top_p 1.0,
  high)` "(its template's 0.9)" at :516. One tree, two files, opposite pins - the tools test was the
  1.2.4 leftover.
- Restoring `auto` today means editing `MODEL_DEFAULTS["ik2"]` - which after the merge is
  Inkling-2-Small's row - giving the deferred Small a level its template names none of, for 1.2.6 to
  inherit; or re-adding the installer-fallback branch review F3 deleted as "the wrong name on a path
  the Small entry will walk in 1.2.6".
- `serve/models.py`'s `own_defaults` (the Models page's switch) writes these values into any config
  "as the setup writes them", and every setup Mini config carries `reasoning_effort: "high"`
  (this file's `test_the_config_on_one_card`). A hand config of the same model now runs what the
  setup's configs run.
- Nothing about the answers moves either way: `auto` tells the Inkling template nothing and its own
  Auto **is** the 0.9 that `high` names (`18748feac`: "Auto its 0.9") - only the recorded level
  changes, not the generation.

Fix: the test's line and docstring, expectation `(temperature 1.0, top_p 1.0, high)` (the sampling
assert is now explicit too); the code stands.

## 3 - `test_quality_score.ServerRun.test_gpqa_run_scores_the_letter_and_the_ci`: `0.0 not greater than 0.0` - `ask()` rounded the measured seconds away (commit `73ee811c3`)

Not a deadline (the test's `serve()` waits for a 200 on `/health` before the CLI starts, and the CLI
gets `--timeout 30` for answers the scripted mock writes instantly) and not the mock being slow on
the runner - the opposite: it is fast. The row's `seconds` came from
`round(time.time() - t0, 2)` in `tools/quality_score.py:ask()`; against a server on the same box an
answer is milliseconds. Measured on this box against the very `serve.server --engine mock` the test
starts: **4.3-7.4 ms per request - `round(…, 2)` returned exactly `0.0` for roughly half of them on
the spot**. A slower machine (the dev box) crossed the 5 ms rounding edge and passed; the runner's
faster CPU did not, and `assertGreater(x["seconds"], 0.0)` failed with `0.0 is not greater than 0.0`
on every row.

Fix in the tool, so the check keeps its teeth: `ask()` times with `time.monotonic()` (a clock step
mid-answer cannot skew or negative a measured time) and rounds to six digits - four orders below any
loopback round trip - so a real answer can no longer read as zero. The test is unchanged: it still
demands `seconds > 0.0`, and real runs still print `12.34 s` (nothing but this test reads the number;
grep). Determinism here was also confirmed the empirical way: 7 green runs of the module (below).

## Files

| file | change |
|---|---|
| `tools/maya_quants.py` | `resolve`: the `IK2_SMALL_IDS` branch out, a 1.2.6 note in its place (item 1) |
| `tools/test_setup_ik2.py` | `test_defaults`: by-hand Mini config expects `high`, docstring says why (item 2) |
| `tools/quality_score.py` | `ask()`: `time.monotonic`, six digits - seconds cannot round to 0.0 (item 3) |

## Tests (all CPU-only, one module at a time, stdin from `/dev/null`, `/opt/llm/saguaro/.venv/bin/python`)

| what | result |
|---|---|
| before the fixes: `tools.test_setup_ik2` | reproduced: 58, FAILED (failures=2) - exactly CI's two |
| `tools.test_quality_score` + timing probe | OK locally, but probe: mock answers at 4.3-7.4 ms → `round(,2)` = `0.0` (the CI failure, reproduced by measurement) |
| `tools.test_setup_ik2` after items 1+2 | OK (58) |
| `tools.test_quality_score` after item 3 | OK (14) ×3 in the worktree, ×4 in the clean one |
| clean checkout `git worktree add scratch/ci HEAD` (=`73ee811c3`, status clean) | |
| &nbsp;&nbsp;`tools.test_setup_ik2` | OK (58) ×2 |
| &nbsp;&nbsp;`tools.test_quality_score` | OK (14) ×4 (runs 1 and 4-6) |
| &nbsp;&nbsp;`python -m unittest discover -s tools -p "test_*.py"` | **Ran 1533, OK (skipped=84)** in 206 s |
| the three CI-failing tests by name | 3 OK |

(The CI job counted 1528; this tree's discover counts 1533 - platform skips differ (84 here); the
three failing names are green either way.) The scratch/ci worktree was removed after the runs; the
logs are in gitignored `scratch/ci3-*.log`.

## GPU, left to the manager

Nothing owed by this diff: it is three Python files (setup name resolution, one test expectation,
one stopwatch) - no engine, CMake, or serve/qfn code, so no compile or ctest parity rides on it, and
no GPU was touched here (no engine binary was built or run, no nvidia-smi). The standing card
duties from the u85 night (its "changes that can alter answers" KL check list) are the manager's and
are unaffected by this branch.

## Open questions

1. **1.2.6 Small**: when the entry lands, `resolve` regains the branch (the note says so) and the
   deferred `tools/test_setup_ik2_small.py` returns with it per the u85 report; until then
   `--model inkling-2-small` gets the generic "not a model Saguaro knows" line. A dedicated
   "offered from 1.2.6" refusal was considered and not done - the model list would then advertise a
   model the setup cannot finish on this tree.
2. **Owner veto on item 2?** If the 1.2.4 behaviour (hand config → `auto`) is actually wanted, the
   change is one `MODEL_DEFAULTS` line *plus* reconciling `serve/test_inkling2_frontend.py:516`,
   which today demands `high` for the same config - this branch resolved the disagreement in
   upstream's direction on the evidence above.
3. **Old `results.jsonl` rows** keep their two-digit `seconds`; `read_done` ignores the value's
   precision, so resume across the change is fine - mixing precisions in one file is only cosmetic.
