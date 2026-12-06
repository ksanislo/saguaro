# REVIEW-RESULT - ds4-ep-setup (review of 0c4602e87..HEAD against PLAN-/REPORT-ds4-ep-setup.md)

Verdict: **FIX-FIRST**

One correctness bug in the rule's own refusal list: the setup writes `SAGUARO_DS4_EP=1` onto a
helper-index-0 config that the engine then refuses at the load. It is narrow (helper GPU at index
exactly 0, a full helper config, GGUF, multi-GPU, a re-setup) but it is a regression on a
previously-working config and it is in the feature's own stated logic (`SAGUARO_DS4_HELPER` is in
`DS4_EP_REFUSALS`), not a disclosed "left to the engine" edge. The fix is one line. Everything
else checks out: the main path is correct against the engine's `ep_reserve`, the feature-OFF path
is byte-identical, the tests exercise the change and pass (95 whole-module, 9 new), the docs rows
are present, no GPU was touched, no attribution lines, no generated file changed.

## Findings

### 1. (medium - fix before merge) `SAGUARO_DS4_HELPER="0"` is let through, but the engine refuses EP beside any helper

The rule exempts the value `"0"` from every refusal switch
(`saguaro.py:8589-8591`, `DS4_EP_REFUSALS` at `saguaro.py:8576`), mirroring the engine's `on()`
helper (`src/ds4/ds4_model.cu:17508-17511`, which reads a value as off when it is empty or `"0"`).
That is right for `SAGUARO_DS4_TP_GGUF_UNEVEN` and `SAGUARO_DS4_RECENT` (the engine reads `0` as
off for both), but wrong for `SAGUARO_DS4_HELPER`: `0` is a valid visible-GPU index there, not
"off". The engine has a second gate the rule does not mirror - `if (helper_id >= 0) bad +=
" DS4_HELPER"` (`src/ds4/ds4_model.cu:17517`) - and `helper_id` is set to the helper's index
(`0` included) whenever `SAGUARO_DS4_HELPER` + `SAGUARO_DS4_HELPER_GB` (+ `SAGUARO_DS4_WARM_CAP_GB`)
are valid and the index is outside `--gpus` (`src/ds4/ds4_model.cu:16525-16618`, set at `:16616`).

So on a multi-GPU GGUF box, a config carrying `SAGUARO_DS4_HELPER=0` + `SAGUARO_DS4_HELPER_GB`
(+ `SAGUARO_DS4_WARM_CAP_GB`) gets `SAGUARO_DS4_EP=1` + pairs written onto it
(`saguaro.py:8670-8672`, and `saguaro.py:9030-9032` for ERNIE), and the engine's `ep_reserve` then
refuses the load with its own reason (`src/ds4/ds4_model.cu:17519-17521`). Before this change the
re-setup wrote no EP and that config loaded (a helper without EP is fine); after it, the load is
refused. Reach: helper index 1-3 is correctly refused (the value is not `"0"`), so this bites only
a helper at index 0 - but that is a legal shape (e.g. `--gpus 1,2,3` with helper `0`), the failure
is a broken start the setup itself wrote, and it is latent (the manager's card items run on
mangonel's config, which need not carry a helper).

Fix: treat any non-empty `SAGUARO_DS4_HELPER` as a refusal (drop the `"0"` exemption for HELPER;
the shared `(None, "", "0")` tuple stays right for the other two). A non-empty `HELPER` either
configures a helper (`helper_id >= 0` -> the engine refuses EP) or fails to load on its own
(`HELPER_GB`/`WARM_CAP_GB` missing, `src/ds4/ds4_model.cu:16540-16578`) - either way EP must not be
written onto it. A test for the helper-index-0 shape should join the fix.

### 2. (low) the engine's *defaulted* `SAGUARO_DS4_RECENT` is not considered (LAND=1 on multi-GPU)

The rule polices only an explicit `SAGUARO_DS4_RECENT` in the env (`saguaro.py:8576`,
`saguaro.py:8589-8591`). The engine also refuses EP when `recent_n > 0`
(`src/ds4/ds4_model.cu:17515`), and `recent_n` defaults to 32 on a GGUF pack with
`SAGUARO_DS4_LAND=1` and `chunk > 0` (`src/ds4/ds4_model.cu:4731`; `ln_land` follows LAND at
`:10095`, and the one-GPU path is off on multi-GPU at `:10071`, so LAND unset -> `ln_land=false`
-> recent defaults 0). A multi-GPU GGUF config carrying `SAGUARO_DS4_LAND=1` (and no explicit
RECENT) therefore gets EP=1 written and is then refused at the load with `DS4_RECENT (set =0)`.
`docs/SETTINGS.md:993` already documents the "32 (a GGUF: with `SAGUARO_DS4_LAND`)" default.
Narrow (LAND is the one-GPU streaming knob; setting it on multi-GPU is unusual), loud and
recoverable - same family as the report's open question 3 (engine refusals left to the engine) but
not listed there. Suggest policing LAND too, or naming it beside that open question.

### 3. (nit) non-string env values compare unequal to `"0"`

`saguaro.py:8590` compares raw env values; a hand-edited config carrying a JSON int
(`SAGUARO_DS4_HELPER: 0`) is treated as a refusal by the rule (`0 != "0"`), while
`serve/server.py:3568-3569` str()s the config's env values and the engine's `on()` would read
`"0"` = off. The direction is conservative (EP not written), so it is safe; noted for completeness.

### Observation (not a bug)

A hand-carried `SAGUARO_DS4_EP=0` is overwritten to `1` by a re-setup
(`tools/test_setup_ds4.py:536-554` asserts this). That is the plan's intent ("the setup writes it")
and the report discloses it; the user's explicit opt-out is the setup's decision now.

## What checks out (verified, file:line)

- The rule mirrors the engine's `ep_reserve` on the main path. The GGUF gate `quant not in
  DS4_EXL3` (`saguaro.py:8669`) matches `set_up_ds4`'s own gguf decision (`saguaro.py:8730`). The
  pairs are the cards in turn `0 .. n-1` (`saguaro.py:8592`), which is how the engine numbers them:
  the server's `CUDA_VISIBLE_DEVICES` is the config's `gpu` list in order with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` (`serve/server.py:3562-3566`, `gpu_list` `:3484-3491`), and
  `ep_parse_pairs` resolves pair ids through the engine's devices, skipping a device no pair names
  (`src/ds4/ds4_ep.hpp:27-54`; `ep_devs` owner `-1`, `src/ds4/ds4_model.cu:17538-17561`).
- Writing the chosen pairs rather than leaning on the engine default is right: the default
  `0:1,2:3` (`src/ds4/ds4_model.cu:17540`) would not fit two cards (`di_of(2)=-1` ->
  `ep_parse_pairs` error), so the two-card case needs the explicit `0:1` (the report's rationale).
- AMD: the rule returns None for hip (`saguaro.py:8584`). The module warm EP forces is a no-op on
  HIP - its kernel-registration interposer is `#if !defined(MAYA_USE_HIP)`
  (`src/ds4/ds4_main.cpp:71`, `:109`) and EP=1 forces module warm (`src/ds4/ds4_main.cpp:94-104`) -
  so EP staying opt-in on AMD is sound. (The report's "check_hip_compat.py was green on it" is a
  historical build claim; `tools/check_hip_compat.py` exists and does not single out EP - not
  load-bearing, the AMD-off decision is conservative regardless.)
- Feature OFF is unchanged: `ds4_ep_pairs` is pure and the writers add nothing when it returns None
  (`saguaro.py:8669-8674`, `saguaro.py:9029-9034`); the config-before's keys stay and none is
  dropped (the report's open question 1).
- The refusal check reads the merged env (config before + `--env`), and `merge_env` renames a
  config-before's bare `DS4_X` to `SAGUARO_DS4_X` (`saguaro.py:5129-5142`), so a bare name is caught
  too; `saguaro_env` reads only the `SAGUARO_` name (`include/maya/platform/saguaro_env.hpp:10-12`).
- ERNIE takes the same rule with `gguf=True` (`saguaro.py:9029`); `ernie-s` is a real ERNIE quant
  (`saguaro.py:659-661`).
- `rmark` (the VRAM-reserve mark) touches only the reserve key and is applied after the EP write, so
  no EP conflict (`saguaro.py:1422-1440`, applied at `:8675-8676` / `:9035-9036`).
- Tests exercise the change and pass: `ExpertParallel` (`tools/test_setup_ds4.py:455-563`) calls the
  new `ds4_ep_pairs` and both writers and asserts the written env; the four-card / two-card / one-card
  / AMD / EXL3 / refusal / re-pair / odd-count / ERNIE shapes are all covered. Whole module 95 OK,
  `ExpertParallel` 9 OK (run here, CPU only). The report's "86 OK after step 1" is consistent
  (95 - 9).
- Docs: the `SAGUARO_DS4_EP` / `_EP_PAIRS` rows are present and well-formed
  (`docs/SETTINGS.md:986`, `:988`); the three refusal names have rows (`docs/SETTINGS.md:993`,
  `:1477`, `:1602`); the SETUP.md link anchor `#deepseek-the-pcie-lane` resolves
  (`docs/SETTINGS.md:939`). `test_settings_doc`'s name coverage holds by reading: the new literals
  are assignments / variable-key reads its regexes do not count as reads
  (`tools/test_settings_doc.py:31-38`, `:110-121`) - the report's "checked by reading, not run" is
  accurate, and the plan names only `tools/test_setup_ds4.py` to run.
- Hygiene: no GPU run; no attribution lines (scanned all four commits); each commit carries only its
  intended file; `serve/qfn_engine.py` and no generated file is touched (the diff is `saguaro.py`,
  `tools/test_setup_ds4.py`, `docs/SETTINGS.md`, `docs/SETUP.md`, `REPORT-ds4-ep-setup.md`);
  `PLAN-ds4-ep-setup.md` stays untracked per the house rule; `scratch/` is gitignored (`.gitignore:22`).

## Tests run (CPU only, the plan's module, one at a time)

- `python -m unittest tools.test_setup_ds4` - whole module: **95 OK**.
- `python -m unittest tools.test_setup_ds4.ExpertParallel -v` - the new class: **9 OK**.

No other module was run (the plan names `tools/test_setup_ds4.py` only). `TMPDIR=scratch/tmp`.

## GPU tests left to the manager

The report's six card items stand (fresh multi-GPU setup load past `ep_reserve`/`ep_check`, the
two-card `0:1` shape, speed against the 12-03 figures interleaved, setup-again on mangonel's live
hand config, ERNIE + EP, the AMD no-EP and EXL3 no-EP assertions). None was run here. Once finding 1
is fixed, add its shape to the card batch: a re-setup of a GGUF multi-GPU install whose helper GPU
is index 0 must write no EP (and a helper at index 1-3 already does).