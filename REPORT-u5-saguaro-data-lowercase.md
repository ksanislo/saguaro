# REPORT - U5: default data folder `saguaro-data` (lowercase) for new installs

Plan: `PLAN-u5-saguaro-data-lowercase.md`. Base: `saguaro/dev` (`e2ff07527`). All four steps done, one commit each,
working tree clean. No GPU was touched: every test run is CPU-only (the `test_setup_*` modules mock `check_pc`, the
downloads and the engine); no engine, no CUDA/HIP binary, no `nvidia-smi`. Temp files and command output stayed under
`scratch/` (the test modules were run with `TMPDIR=scratch/tmp` so their `tempfile` directories stay inside the
worktree). Python: `/opt/llm/saguaro/.venv/bin/python` (the system `python3` lacks `regex`, which
`tools/qwen4_dayone.py` -> `tools/strata_tokenizer.py` imports).

## What changed

The data folder beside the project (where the setup downloads by default) is now resolved in one order, in one
place: **`saguaro-data` if it exists, else `Saguaro-data`, else `Maya-data`, else `saguaro-data`** (a new install
creates it). An existing `Saguaro-data` / `Maya-data` folder is used exactly as it is - never renamed, moved,
symlinked or removed - and a config's explicit `models_dir` (or `--models-dir`) always wins and is never rewritten.
When more than one data folder exists and the setup falls back to the default, the setup now says which one it is
using and that the others are not (left as they are).

### Step 1 - one helper, used everywhere (commit `9c34e6f3a`)

- **New `tools/data_folders.py`** - the single rule: `FOLDERS = ("saguaro-data", "Saguaro-data", "Maya-data")`,
  `data_dir(root)` (the first that exists, else `saguaro-data`), `models_dir(root)` (`<data dir>/models`),
  `existing(root)` (the ones that exist, in order - for the note). It only ever stats/reads; it never writes.
- **`saguaro.py`** - `default_models_dir()` now returns `data_folders.models_dir(ROOT)` (the old body hard-coded
  `Saguaro-data`/`Maya-data`). The ~13 `models = (... if a.models_dir else ... if inst["models_dir"] else
  default_models_dir())` chains already ended in `default_models_dir()`, so they pick up the new rule unchanged.
  The `--models-dir` help text no longer says `Saguaro-data` is the default.
- **`serve/models.py`** - `models_dirs()` (the Models page's leftover scan) listed `("Saguaro-data", "Maya-data")`;
  it now iterates `data_folders.FOLDERS`, so a leftover in the new `saguaro-data/` is found too (and any of the three
  is still scanned - it lists every one that exists, not just the chosen one).
- **`tools/qwen4_dayone.py`** - its `--out` default was hard-coded `../Saguaro-data/models`; it now uses
  `data_folders.models_dir(ROOT)` (still behind `SAGUARO_MODELS_DIR`), and its help text matches.

Checked and left alone (they do **not** derive the data folder, so they follow the resolution automatically or are
unrelated): the `var/` and `sessions/` defaults are under the *model* folder (`models/<name>/var`, `d/var`), which
comes from the resolved models folder; the token-savings ledger (`serve/savings.py`) lives beside the config (or
`SAGUARO_SAVINGS_PATH`); `tools/qwen4_dayone.py`'s `DEFAULT_LLAMA` (`../llama.cpp-qwen4`) is a tool checkout, not
data. A repo-wide grep for `Saguaro-data` / `Maya-data` / `ROOT.parent` finds no other data-folder derivation.

### Step 2 - the setup says which folder it uses (commit `da1c1d9e2`)

- **New `saguaro.py models_folder(a, inst)`** - the one place the setup resolves its models folder:
  `--models-dir`, else the config's `models_dir`, else (an old config's) `data_dir`/`models`, else
  `default_models_dir()`. The 13 chains above now call it instead of repeating that logic. When it falls through to
  the default **and** more than one data folder exists, it says so.
- **New `saguaro.py data_folder_note()`** - returns the line (or `None` when at most one folder exists):
  `data folder: saguaro-data/ is used; Saguaro-data is not used (left as it is - nothing is renamed, moved or removed).`
  (pluralises for two or three folders). An explicit `--models-dir` or a config's `models_dir`/`data_dir` wins and
  prints no note.
- The stale comment above the GLM chain was updated. Nothing renames/moves/symlinks/deletes a data folder anywhere.

### Step 3 - tests (commit `29e8f0a4e`)

- **New `tools/test_setup_data_folder.py`** (14 tests) covers the plan's six cases: fresh install -> `saguaro-data`;
  only `Saguaro-data` -> used unchanged; only `Maya-data` -> used; `saguaro-data` + `Saguaro-data` -> `saguaro-data`
  **with the note** (and the other left as it is); an explicit `--models-dir` wins (no note); an existing config's
  `models_dir` (and `data_dir`) is kept on update (no note). Plus `data_folders`' own order and the three-folder note.
- **`tools/test_setup_amd.py`** - `Names.test_models_folder` (which asserted the old `Saguaro-data`-first default)
  follows the new order and now also checks `saguaro-data` wins over both.

### Step 4 - docs (commit `f47980832`)

- **`docs/SETUP.md`** - the `--models-dir` row: default is `../saguaro-data/models` (a new install creates it), and
  an earlier `../Saguaro-data` or `../Maya-data` is used as it is - never renamed or moved - while `../saguaro-data`
  is not there. (This was the only doc naming the folder; `README.md` is a minimal quick start that never named it.)
- **`CHANGELOG.md`** - a "Data folder" entry under **Saguaro 1.3.0 (unreleased)**.

## Files

Changed: `saguaro.py`, `serve/models.py`, `tools/qwen4_dayone.py`, `tools/test_setup_amd.py`, `docs/SETUP.md`,
`CHANGELOG.md`. Added: `tools/data_folders.py`, `tools/test_setup_data_folder.py`.

Commits (one per step, no attribution lines): `9c34e6f3a` (step 1), `da1c1d9e2` (step 2), `29e8f0a4e` (step 3),
`f47980832` (step 4).

## Tests run and results

Run one at a time with `TMPDIR=scratch/tmp` and the venv Python. The plan names `tools/test_setup_*.py`; every
module matching that pattern was run.

| module | result |
| --- | --- |
| `tools.test_setup_data_folder` (new) | **14 OK** |
| `tools.test_setup_amd` | **37 OK** |
| `tools.test_setup_ds4` | **83 OK** |
| `tools.test_setup_qwen4` | **78 OK** |
| `tools.test_setup_hy4` | **35 OK** |
| `tools.test_setup_ik2` | **69 OK** |
| `tools.test_setup_qfn` | **169 OK** (1 skipped) |
| `tools.test_setup_mm3` | **31 OK** |
| `tools.test_setup_ling` | **37 OK** (see open question 2) |
| `tools.test_setup_server_settings` | **6 OK** |
| `tools.test_setup_tui` | **25 OK** |
| `tools.test_setup_intel` | **14 OK** |
| `tools.test_setup_download` | **2 OK** |
| `tools.test_setup_buildlog` | **6 OK** |
| `tools.test_setup_memlock` | **9 OK** |
| `tools.test_setup_vswhere` | **10 OK** |
| `tools.test_setup_dash` | 41 OK, **4 failed** - see open question 1 (not this change) |

Manual CPU-only checks (under `scratch/`, not test modules): `data_folders` order (fresh / Maya-only /
Saguaro+Maya / all three); `models_folder` (explicit `--models-dir`, config `models_dir`, config `data_dir` each win
and print no note; the default branch resolves to `saguaro-data` and prints the note); `serve.models.models_dirs`
lists `saguaro-data` and an earlier `Saguaro-data` for the leftover scan. All as intended.

## GPU tests left to the manager

**None are relevant to this change** - data-folder resolution is pure filesystem logic, exercised entirely by the
CPU-only `test_setup_*` modules above. No engine, CUDA/HIP or `nvidia-smi` test was run, per the instruction. If the
manager wants an end-to-end confirmation, it would be a GPU run (set up a model and start the engine on a card),
which serves other work right now and was left alone.

## Open questions

1. **`tools/test_setup_dash.py` - 4 failures, not this change.** Three are `GraphModes` (braille sparkline goldens:
   `graphs.braille()` output differs from the pinned goldens - a `textual`/rendering or stale-golden issue in
   `tools/saguaro_top/`, code this change never touches). The fourth is a `Start` test that is flaky under full-suite
   load: `tools.test_setup_dash.Start` run on its own is **5 OK**, and a different `Start` test fails on each run.
   Left as they are (out of this plan's scope); worth a separate look at the dash goldens.
2. **`tools/test_setup_ling.py::test_model_step_checks_the_sha256` is timing-sensitive.** `sha256_checked` caches a
   verified file by size **and `st_mtime_ns`**; this worktree's filesystem gives the same `mtime_ns` for back-to-back
   writes (measured delta 0 ns), so the cache can wrongly hit and the test intermittently does not see the
   SystemExit. It passed on re-run. It is unrelated to the data-folder change (`ling_model_step` / `sha256_checked` /
   `VERIFIED` are untouched - only line-shifted) and would not fail on a filesystem with finer mtime granularity.
3. **`serve/test_models.py` was not run as a module.** It covers `models_dirs`/`leftovers` (the `serve/models.py`
   change), but the plan names `tools/test_setup_*.py`, so I verified `models_dirs` by hand (CPU-only, above) instead
   of running an un-named module. The manager may want to run `serve/test_models.py` to be sure.
4. **README left as it is.** It never named the data folder (a minimal quick start), so per the plan's "README / docs
   that name `Saguaro-data`" there was nothing to change there; the folder is documented in `docs/SETUP.md`. Flagging
   in case a README mention is wanted anyway.