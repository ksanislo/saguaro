# REVIEW-RESULT - ds4-ep-setup (second round: review of 0c4602e87..HEAD against PLAN-/REPORT-/FIX-REPORT-ds4-ep-setup.md)

Verdict: **MERGE**

The first round (847f156ca) was FIX-FIRST with three findings; all three are fixed, each with its
test, and the fixes are correct against the engine source as read here. The whole plan module passes
(97 OK, run in this review, CPU only). No new blocking finding. The remaining items are the
disclosed conservative edges (safe direction: no EP written, never a broken start) and the GPU card
batch, which stays the manager's.

## Findings

### None blocking.

### 1. (informational) The LAND policing is conservative for non-numeric / exotic shapes - disclosed, safe

`ds4_ep_pairs` refuses any non-empty, non-`"0"` `SAGUARO_DS4_LAND` (`saguaro.py:8591-8595`,
`DS4_EP_REFUSALS` at `:8578`). The engine's `env_tri` reads the value with `atoi`
(`src/ds4/ds4_model.cu:9968-9971`), so a hand-edited `LAND=abc` is off to the engine but a refusal
to the rule - the rule skips EP where the engine would accept it. Same for the disclosed edge the
FIX-REPORT already names: `LAND=1` beside an explicit `SAGUARO_DS4_RECENT=0` (or `--prefill-chunk 0`)
keeps the engine's `recent_n` at 0 (`src/ds4/ds4_model.cu:4731`) so EP could load, yet the rule
skips it. Both directions are the safe one (EP not written; the user can still opt in by hand). No
action owed; noted so the next reader knows the conservatism is deliberate.

### 2. (informational) A hand-edited JSON `null` env value reads as absent - disclosed, unchanged by the fixes

`v is not None` (`saguaro.py:8594`) treats a config carrying `"SAGUARO_DS4_HELPER": null` as
absent, while `serve/server.py:3569` str()s it to `"None"` and the engine's `on()` would read that
as on (`src/ds4/ds4_model.cu:17508-17511`). The FIX-REPORT discloses this and notes the behaviour
is unchanged from before the fixes (the old code also skipped `None`); a hand-edited config should
not carry nulls, and for `RECENT` the engine's `atof("None")` = 0 agrees with reading it as absent.
No action owed.

## What the fixes changed, verified against the engine (file:line)

- **Finding 1 fixed (`56ce9a371`)**: the rule now exempts nothing from `SAGUARO_DS4_HELPER` - its
  off set is `(None, "")` alone (`saguaro.py:8592`), so `HELPER=0` refuses. This mirrors the
  engine's separate gate `if (helper_id >= 0) bad += " DS4_HELPER"`
  (`src/ds4/ds4_model.cu:17517`), with `helper_id` set to the helper's index at `:16616` for a valid
  index-0 helper with `HELPER_GB` (+ `WARM_CAP_GB`). The shared `(None, "", "0")` tuple stays right
  for `TP_GGUF_UNEVEN` / `RECENT` / `LAND`, which the engine reads `0` as off. Test:
  `test_the_helper_at_index_0` (`tools/test_setup_ds4.py:539`) - the `--gpus 1,2,3` +
  `HELPER=0` shape writes no EP, the same cards without the helper pair `0:1`; the refusal case
  (`:527`) now refuses `HELPER=0` from the config before and via `--env`, and keeps the off-value
  assertion for the three the engine reads `0` as off.
- **Finding 2 fixed (`af0c9cc71`)**: `SAGUARO_DS4_LAND` joins `DS4_EP_REFUSALS`
  (`saguaro.py:8578`) with the shared `(None, "", "0")` off set - correct: `env_tri` reads `""` as
  unset (`src/ds4/ds4_model.cu:9968-9971`), LAND off on multi-GPU leaves `ln_land` false (`:10093-10095`,
  one-GPU path off at `:10071`), `recent_n` defaults 0 (`:4731`), EP fine. The docs EP row names the
  LAND default (`docs/SETTINGS.md:986`); `SAGUARO_DS4_LAND` carries its own row (`docs/SETTINGS.md:992`),
  so `test_settings_doc`'s name coverage still holds by reading. Tests: `test_what_the_engine_refuses`
  refuses `LAND=1` (config before and `--env`) and keeps `LAND=0` writing EP (`tools/test_setup_ds4.py:527-537`).
- **Finding 3 fixed (`62787e955`)**: the loop str()s the value before the off-set comparison
  (`saguaro.py:8594`, `str(v) not in off`), mirroring `serve/server.py:3569` (`env[str(k)] = str(v)`),
  so a hand-edited JSON int `0` for the three reads off (EP written, matching the engine) and the
  helper's `0` stays a GPU index. Test: `test_a_hand_edited_config_env_value`
  (`tools/test_setup_ds4.py:549`) through both writers.
- The round-1 observation (a hand `EP=0` overwritten to `1` by a re-setup) needs no action - the
  plan's intent ("the setup writes it"), asserted by `test_setup_again_re_pairs_the_cards_chosen_now`
  (`tools/test_setup_ds4.py:558`).

## What still checks out (re-verified on HEAD, file:line)

- The rule mirrors the engine's `ep_reserve` on the main path: the GGUF gate `quant not in DS4_EXL3`
  (`saguaro.py:8673`) matches `set_up_ds4`'s own `gguf = quant not in DS4_EXL3` (`saguaro.py:8734`);
  the engine refuses a non-GGUF pack (`src/ds4/ds4_model.cu:17516`); the refusal list at
  `saguaro.py:8578` covers `DS4_HELPER`, `DS4_TP_GGUF_UNEVEN`, `recent_n > 0` (via explicit RECENT
  and the LAND default), plus the GGUF/hip/one-card gates the rule checks itself (`:8586-8590`).
- The pairs are the cards in turn `0 .. n-1` (`saguaro.py:8596`), which is how the engine numbers
  them: the server's `CUDA_VISIBLE_DEVICES` is the config's `gpu` list in order with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` (`serve/server.py:3566`), and `ep_parse_pairs` skips a device no
  pair names (`src/ds4/ds4_ep.hpp:27-54`). Writing the chosen pairs rather than the engine default
  `0:1,2:3` (`src/ds4/ds4_model.cu:17540`) is right - the default would not fit two cards.
- AMD off is sound: the rule returns None for hip (`saguaro.py:8586`); the module warm EP forces is
  a no-op on HIP - its kernel-registration interposer is `#if !defined(MAYA_USE_HIP)`
  (`src/ds4/ds4_main.cpp:71`, `:109`) and EP=1 forces module warm (`src/ds4/ds4_main.cpp:94-104`).
- Feature OFF is unchanged: `ds4_ep_pairs` is pure and both writers add nothing when it returns None
  (`saguaro.py:8673-8678`, `saguaro.py:9032-9037`); the config-before's keys stay, none dropped
  (the report's open question 1). `rmark` touches only the reserve key and runs after the EP write.
- The refusal check reads the merged env (config before + `--env`), and `merge_env` renames a
  config-before's bare `DS4_X` to `SAGUARO_DS4_X` (`saguaro.py:5136-5137`), so the four refusal
  names are caught under either spelling; `saguaro_env` reads only the `SAGUARO_` name
  (`include/maya/platform/saguaro_env.hpp:10-12`).
- ERNIE takes the same rule with `gguf=True` (`saguaro.py:9032`); its setup forces `--tp 1`
  (`saguaro.py:9004`), the engine's own EP preconditions.
- Tests exercise the change: `ExpertParallel` (`tools/test_setup_ds4.py:455-583`, 11 cases) calls
  the rule and both writers and asserts the written env. Run here, CPU only, one module at a time,
  `TMPDIR=scratch/tmp`: whole module **97 OK** (matches FIX-REPORT's "after fix 3: 97 OK"),
  `ExpertParallel` **11 OK** (9 from round 1 + the two new fix cases).
- Docs: the `SAGUARO_DS4_EP` / `_EP_PAIRS` rows are present and well-formed
  (`docs/SETTINGS.md:986`, `:988`); the four refusal names have rows (`docs/SETTINGS.md:993`,
  `:1477`, `:1602`, `:992`); the SETUP.md DeepSeek section names the written EP and links to the
  SETTINGS.md row (`docs/SETUP.md:57-61`).
- Hygiene: the diff (`0c4602e87..HEAD`) is `saguaro.py`, `tools/test_setup_ds4.py`, `docs/SETTINGS.md`,
  `docs/SETUP.md`, `REPORT-ds4-ep-setup.md`, `FIX-REPORT.md`, `REVIEW-RESULT.md` - no engine source,
  no `serve/`, no generated file (`serve/qfn_engine.py` untouched, the extract rule not engaged);
  each fix commit carries only its intended file; no attribution lines in any of the nine commits
  (trailers scanned); no secrets or outside paths in the diff; `scratch/` is gitignored
  (`.gitignore:22`) and the worktree is clean. No GPU run of any kind (no CUDA/HIP binaries, no
  engine, no nvidia-smi) - the change is Python + docs, nothing to compile.

## Tests run (CPU only, the plan's module, one at a time)

- `python -m unittest tools.test_setup_ds4` - whole module: **97 OK**.
- `python -m unittest tools.test_setup_ds4.ExpertParallel -v` - the EP class: **11 OK**.

No other module was run (the plan names `tools/test_setup_ds4.py` only). `tools/test_settings_doc.py`
not run; its name coverage holds by reading (above). `TMPDIR=scratch/tmp`.

## GPU tests left to the manager (none run here)

The report's six card items stand (fresh multi-GPU setup load past `ep_reserve`/`ep_check`, the
two-card `0:1` shape, speed against the 12-03 figures interleaved, setup-again on mangonel's live
hand config, ERNIE + EP, the AMD no-EP and EXL3 no-EP assertions), plus the FIX-REPORT's two fix
shapes:

1. A re-setup of a GGUF multi-GPU install whose helper GPU is index 0 (`--gpus 1,2,3` with
   `SAGUARO_DS4_HELPER=0` + `HELPER_GB` + `WARM_CAP_GB`) writes no EP, and the start loads as before
   the feature.
2. (optional) A multi-GPU GGUF config carrying `SAGUARO_DS4_LAND=1` re-setups to no EP and loads
   without it - the rule's side is CPU-asserted; the card run would confirm the end.