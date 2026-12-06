# FIX-REPORT - ds4-ep-setup (REVIEW-RESULT's findings -> what changed, per fix)

Base: `saguaro/q1-ds4-ep-setup` at `847f156ca` (the review). Three fix commits, one per finding, each with its test,
plus this report. Nothing was run on a GPU: the change is Python + docs (no GPU code to build), every check
CPU-only, and every card step is the manager's (listed below). No attribution lines.

## Finding 1 (medium - FIX-FIRST): `SAGUARO_DS4_HELPER="0"` was let through, but the engine refuses EP beside any helper

**Fixed - `56ce9a371`.** The rule exempted the value `"0"` from every refusal switch (mirroring the engine's `on()`),
but the engine carries a second gate the rule did not mirror: `if (helper_id >= 0) bad += " DS4_HELPER"`
(src/ds4/ds4_model.cu:17517), and `helper_id` is set to the helper's index - `0` included - whenever
`SAGUARO_DS4_HELPER` + `SAGUARO_DS4_HELPER_GB` (+ `SAGUARO_DS4_WARM_CAP_GB`) are valid and the index is outside
`--gpus` (:16525-16618). So a re-setup of a helper-index-0 GGUF multi-GPU install (e.g. `--gpus 1,2,3` with the
helper at 0) got `SAGUARO_DS4_EP=1` + pairs written onto it and the load then refused - a regression on a
previously-working shape, and a broken start the setup itself wrote.

- **The change** (`saguaro.py`, `ds4_ep_pairs`' loop at :8591-8595): any non-empty `SAGUARO_DS4_HELPER` is now a
  refusal - its off set is `(None, "")`, dropping the `"0"` exemption for the helper alone; the shared
  `(None, "", "0")` tuple stays right for `SAGUARO_DS4_TP_GGUF_UNEVEN` and `SAGUARO_DS4_RECENT`, which the engine
  reads `0` as off for. As the review says: a non-empty `HELPER` either configures a helper (`helper_id >= 0` ->
  the engine refuses EP) or fails to load on its own (`HELPER_GB`/`WARM_CAP_GB` missing) - either way EP must not
  be written onto it. The rule's comment block says the helper's `"0"` is a GPU, not off.
- **The test joining the fix** (the review asked for the helper-index-0 shape): `test_the_helper_at_index_0`
  (tools/test_setup_ds4.py:539) - `--gpus 1,2,3` with `SAGUARO_DS4_HELPER=0` + its pool writes no EP, and the same
  cards without the helper still pair `0:1`; `test_what_the_engine_refuses` (:527) now refuses
  `SAGUARO_DS4_HELPER=0` (config before and via `--env`) and keeps the "off value `0` does not refuse" assertion
  only for the two switches the engine reads `0` as off.

## Finding 2 (low): the engine's *defaulted* `SAGUARO_DS4_RECENT` was not considered (LAND=1 on multi-GPU)

**Fixed - policed LAND, the review's first suggestion - `af0c9cc71`.** The engine refuses EP when `recent_n > 0`
(:17515), and `recent_n` defaults to 32 on a GGUF pack with `chunk > 0` (:4731) and `SAGUARO_DS4_LAND` on
(`ln_land` follows LAND at :10095; multi-GPU the one-GPU path is off at :10071, so LAND unset -> recent defaults
0). A stock setup's chunk is `kVlRows` = 8192 (:4698), so a multi-GPU GGUF config carrying `SAGUARO_DS4_LAND=1`
and no explicit RECENT got EP=1 written and was refused at the load with `DS4_RECENT (set =0)` - the same
setup-written broken start as finding 1, narrower (LAND is the one-GPU streaming knob).

- **The change**: `SAGUARO_DS4_LAND` joins `DS4_EP_REFUSALS` (saguaro.py:8578) with the shared off set
  `(None, "", "0")` - the engine's `env_tri` reads `""`/`"0"` as off (LAND off -> recent defaults 0 -> EP fine,
  and the test asserts EP is written for those). The rule's comment block names the 32 LAND defaults them to on a
  GGUF, and docs/SETTINGS.md's `SAGUARO_DS4_EP` row's refusal list now reads "refuses the helper GPU,
  `SAGUARO_DS4_RECENT` (or `SAGUARO_DS4_LAND`'s 32 on a GGUF), ..." - the setup's "carrying none of the refused
  switches" therefore covers LAND too.
- **The conservative edge, disclosed**: LAND=1 beside an explicit `SAGUARO_DS4_RECENT=0` (or `--prefill-chunk 0`)
  keeps the engine's `recent_n` at 0, so EP could load there, yet the rule still skips EP - the setup cannot see
  the chunk. Safe direction (no EP written, never a broken start), exotic shape; the alternative (mirror the
  default exactly) would need the engine's chunk arithmetic in the setup.
- **The tests**: `test_what_the_engine_refuses` refuses `SAGUARO_DS4_LAND=1` (config before and via `--env`) and
  keeps `LAND=0` writing EP. The class docstring names LAND beside the other refusals.

## Finding 3 (nit): non-string env values compare unequal to `"0"`

**Fixed - `62787e955`.** The review noted the direction was conservative (EP not written) and safe; making the
rule read the env exactly the way the engine gets it was cheap: serve/server.py's `child_env` str()s the config's
env (`env[str(k)] = str(v)`, serve/server.py:3568-3569), so a hand-edited config carrying a JSON int
(`SAGUARO_DS4_RECENT: 0`) reaches the engine as `"0"` = off, while the rule compared `0 != "0"` and refused.

- **The change** (saguaro.py:8591-8595): the loop str()s the value before the off-set comparison (`v is not None
  and str(v) not in off`), mirroring the server: an int `0` for TP_GGUF_UNEVEN/RECENT/LAND reads off (EP written,
  matching the engine), and the helper's `0` is still a GPU index (no EP). A JSON `null` still reads as absent -
  the server's `str(None)` = `"None"` quirk is not mirrored (a hand-edited config should not carry nulls; the
  null behaviour is unchanged from before the fix, and for RECENT the engine's `atof("None")` = 0 agrees with
  reading it as absent).
- **The test**: `test_a_hand_edited_config_env_value` (tools/test_setup_ds4.py:549) - JSON ints through the
  writers: `0` for the three the engine reads `0` as off writes EP, the helper's `0` and an int `32` do not.

## Observation (not a bug) - no action

The hand-carried `SAGUARO_DS4_EP=0` overwritten to `1` by a re-setup is the plan's intent ("the setup writes it"),
disclosed in REPORT-ds4-ep-setup.md and asserted by `test_setup_again_re_pairs_the_cards_chosen_now`. Unchanged.

## Files

`saguaro.py` (the rule's comment block, `DS4_EP_REFUSALS`, `ds4_ep_pairs`' loop), `tools/test_setup_ds4.py`
(`ExpertParallel`: two new cases, the refusal case extended), `docs/SETTINGS.md` (the EP row's refusal list).
Nothing else: no engine source, no serve/, no generated file (`serve/qfn_engine.py` untouched - the extract rule
not engaged).

## Tests run (CPU only, the plan's module, one at a time, TMPDIR=scratch/tmp)

- `python -m unittest tools.test_setup_ds4` after each fix:
  - after fix 1: **96 OK** (95 + the helper-index-0 case);
  - after fix 2: **96 OK** (LAND's assertions joined the existing refusal case);
  - after fix 3: **97 OK** (96 + the hand-edited int case).
- No other module was run (the plan names `tools/test_setup_ds4.py` only). `tools/test_settings_doc.py` not run:
  the one new `SAGUARO_*` name `saguaro.py` reads (`SAGUARO_DS4_LAND`) already carries its own row in
  docs/SETTINGS.md, so the name coverage the review checked by reading still holds.
- No GPU code was built (the change is Python + docs), no engine run, no nvidia-smi.

## GPU tests left to the manager (none run here)

The report's six card items stand: (1) a fresh multi-GPU GGUF setup's load past `ep_reserve`/`ep_check` (and the
two-card `0:1` shape), (2) the speed against the 12-03 figures interleaved, (3) the setup-again on mangonel's live
hand config, (4) ERNIE + EP, (5) the AMD no-EP assertion and the opt-in arm, (6) the EXL3 no-EP. Plus, per the
review's last line, finding 1's shape joins the batch:

7. A re-setup of a GGUF multi-GPU install whose helper GPU is index 0 (`--gpus 1,2,3` with `SAGUARO_DS4_HELPER=0`
   + `SAGUARO_DS4_HELPER_GB` + `SAGUARO_DS4_WARM_CAP_GB`) writes no EP, and the start loads as it did before the
   feature (a helper at index 1-3 already does - its value is not `"0"`).
8. (optional, with fix 2) A multi-GPU GGUF config carrying `SAGUARO_DS4_LAND=1` re-setups to no EP and loads
   without it - the rule's side is CPU-asserted; the card run would confirm the end.

## Disclosures

- No GPU run of any kind (no CUDA/HIP test binaries, no engine, no nvidia-smi); the cards were not touched.
- Worktree only: nothing outside it was read, listed or written; temp files and command output under `scratch/`
  (`scratch/tmp` as TMPDIR for the test runs).
- This report is force-added past the shared `info/exclude` that names `FIX-REPORT.md` (the house way, as
  REPORT-ds4-ep-setup.md was); `PLAN-ds4-ep-setup.md` stays uncommitted per the house rule for the plan file.
- No attribution lines (no Co-Authored-By, Claude-Session or Assisted-by).
- `serve/qfn_engine.py` untouched (no engine source changed; the extract rule not engaged).