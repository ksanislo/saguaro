# REPORT - i1-import-model-config

Plan: `PLAN-i1-import-model-config.md` (one step, from GitHub issue #3's setup note): `./saguaro.sh --setup
--import-model FOLDER` only imported and verified, then asked for a second `--setup --model ...` run - with
`--yes --no-start` in a script both exited 0, so a script could end with no config written. Now: `--model` (and
its quant) given with `--import-model` goes on and writes the config in the same run; otherwise the import ends
non-zero with the exact next command. Done, committed per step; no GPU touched (pure Python setup logic).

## What changed

**Step 1 (commit 1aa0443ec) - the behaviour** (`saguaro.py`, `docs/SETUP.md`):

- `import_label_model(label)` (next to `import_model`): a placed file's catalog label -> the `--model` value it
  names, or None. A Qwen4 file set's label goes through `tools/qwen4/models.json` (the folder names the quant:
  `Qwen4-35B-A3B/UD-Q6_K` -> `qwen4-35b-a3b-ud-q6_k`; the model's name alone would name its default quant, so
  the catalog is consulted first); a label that is a `--model` value as it is stays (a GLM download's name,
  `Qwen3.8-Flash-Next-Q8_0`, `Hy4-Flash-Maya-S`, `Inkling-2-Mini` ...); a model folder's path takes its head
  when the head resolves (`Maya-S24/vision` -> `Maya-S24`); a draft layer's label on its own
  (`Qwen3.8-Flash-Next-MTP-Lamina`) names no model.
- `import_setup_next(placed)`: prints the next command - `Next: ./saguaro.sh --setup --model <name>` where the
  found files name exactly one model, else `--model <name>` with the found labels listed - and returns 1.
- `import_model`:
  - with `a.model` (the setup's `--model`, already resolved by `model_option` before this runs): after placing,
    "The files are in place; setting up <model> in this same run." and return 0 - `main()` falls through to the
    setup, which writes the config in the same run (`--yes --no-start` -> "All set" -> 0).
  - without one: `import_setup_next` - non-zero (was: "Now run ... --setup and pick the model ..." and exit 0,
    the issue's trap).
  - the interactive decline ("Nothing was moved.") and the new guard - files on another drive with no `--copy`
    and nothing placed ("Nothing was placed: ...") - also end via `import_setup_next`: no config written means
    non-zero, whatever the reason.
- `main()`: `--import-model` no longer returns unconditionally - a non-zero code returns; 0 with `--model`
  carries on into the existing setup flow.
- `--import-model`'s `--help` text and docs/SETUP.md (the install note and the options-table row) say the same.

**Step 2 (commit 1eb67bd71) - the tests** (`tools/test_maya_import.py`, the `--import-model` module):

- `run_import` takes `model`; `run_import_out` also returns the `say` mock; the placement test names a model
  (its exit 0 is the continuation path now).
- 4 new `ImportTests`: without a model, non-zero with `--setup --model <name>` + the found labels; the next
  command names the model exactly where the files name one (`Qwen3.8-Flash-Next-Q8_0`); with a model, 0, no
  "Next:", "setting up ... in this same run"; another drive without `--copy` places nothing and ends non-zero.
- 4 `LabelModelTests`: the Qwen4 folder labels (quant, default, folderless), the model-name labels, the
  subfolder head, and the label that names no model.
- 2 `MainImportTests` through `main()` (fake catalog, `set_up`, config list; no GPU, no network):
  `--setup --import-model FOLDER --model qwen3.8-flash-next-q8_0 --yes --no-start` -> `set_up` ran with
  (`QFN`, `q8_0`), the file is in place, exit 0; the same without `--model` -> exit 1 before the setup, with
  the `Next:` line.

## Tests run and results (CPU only, one at a time)

- `tools/test_maya_import.py` - the module for the code changed: **17 OK** (the 7 baseline + 10 new).
- The plan's `tools/test_setup_*.py`, each as its own `python -m unittest tools.test_setup_<m>`:
  amd 37 OK, buildlog 6 OK, **dash 45 ran / 3 failures (pre-existing, see below)**, download 2 OK, ds4 83 OK,
  hy4 35 OK, ik2 69 OK, intel 14 OK, ling 37 OK, memlock 9 OK, mm3 31 OK, qfn 169 OK (1 skipped), qwen4 97 OK,
  server_settings 6 OK, tui 25 OK, vswhere 10 OK.
- Serve tests: none - no serve file touched.

### Pre-existing failure on the base (not from this change; proven base-side)

`tools/test_setup_dash.py`, the 3 braille tests (`test_the_dots_come_from_graphs_braille`,
`test_the_tall_form_is_two_rows_of_eight_levels`, `test_the_two_forms_are_pinned`): the base's
`setup_dash.spark_braille` draws `graphs.braille(..., area=True)` (filled, 9a3630eb9) but the tests'
expectation and the `tools/goldens/` files are at the old unfilled output. Proof it is not from this branch:
the base commit's tree (`git archive 43e74dacf` into `scratch/base`, since removed) fails the same 3 tests
(its extra failures were the archive's missing fixtures - `Mangonel`/`Snapshot` setUpClass, `Attach`, `Start`);
this branch's diff is `saguaro.py` + `docs/SETUP.md` + `tools/test_maya_import.py`, none of them dash, graphs
or goldens. The same failure is recorded base-side in REPORT-i8-kld-qwen4-arm.md. Owner's call which side
moves (regenerate the goldens with `SAGUARO_SNAPSHOT=1`, or update the tests' expectation to `area=True`).

## GPU runs left to the manager (none done here)

None owed: the change is Python setup logic - no engine built, no card touched, no `nvidia-smi` run (the tests
fake the PC checks). One optional on-box confirmation of the issue's own scenario, on a box with the model
files at hand (the tests fake `set_up`; the real config write is the setup's own tested path): the tester's
script step `./saguaro.sh --setup --import-model FOLDER --model Qwen3.8-Flash-Next-Q8_0 --yes --no-start`
writes `saguaro-qwen3.8-flash-next-q8_0.json` and exits 0, and the same without `--model` exits non-zero with
the `Next:` line.

## Open questions / observations (for the owner)

- The pre-existing dash braille golden failures above - base-side, need an owner decision.
- The next command's model name covers the labels that resolve cleanly; DS4's GGUF/EXL3 folder labels
  (`DeepSeek-V4.1-Flash-1017-GGUF/maya-s`), MM3's EXL3 dir and QFN's GSQ labels name no single `--model`
  value, so there the command is `--model <name>` with the found labels listed. Extending the mapping per
  family is possible but was left out (the message, not the flow, is what it touches).
- Two deliberate behaviour calls beyond the plan's letter, both in the "no config written -> non-zero" spirit:
  the interactive decline of the move ("Nothing was moved.") and an import that placed nothing (another drive,
  no `--copy`) now end non-zero with the next command (both exited 0 before). If the owner wants the decline
  to stay a clean 0, it is one line in `import_model`.
- `--check --import-model` still imports before the check report (the pre-existing order); unchanged.