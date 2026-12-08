# REPORT-i4-setup-find-models

Task: `PLAN-i4-setup-find-models.md` — issue #4 comment 7498378448. A 1.3.2+ re-setup did not find
models outside the new default folder (`saguaro-data/models`): the tester's `/opt/models/saguaro`,
which 1.3.1 found, so the setup offered the 51 GB download (Qwen4-35B-A3B Q8_0 ≈ 49 GB + its 2 GB
MTP drafter) until `--models-dir` was given. The plan: before offering any download, look where the
existing configs' model paths point (`installer.models_dir` / model paths in every `saguaro-*.json`)
and the previous default folders, and say where it found them. Tests: CPU, temp dirs.

Base: `saguaro/dev` (HEAD `ec20e9978`). Branch: `saguaro/q1-i4-setup-find-models`. No GPU anything:
the change is setup / path logic only; no engine, no card script, no CUDA/HIP binary was built or run.

## What changed

`saguaro.py` (two new helpers beside `models_folder`, and one wiring):

- `config_model_dirs(models)` — the folders to search for model files that are already on disk,
  beside `models` (the folder this setup resolved). It collects, in order: every `saguaro-<model>.json`
  (and the older `maya-<model>.json`) config's `installer.models_dir`, its `data_dir`'s `models/`, and
  the folders its `files_dir` / `model_dir` / `gguf_dir` / `gguf` name — then every data folder's
  `models/` beside the project (`data_folders.existing`, i.e. the earlier defaults `Saguaro-data` /
  `Maya-data`, whose `models/` `saguaro-data` shadows only while it is absent). Existing directories
  only, deduplicated, `models` itself left out (the caller has already looked there). This is the
  plan's "where the existing configs' model paths point … the previous default folders".
- `find_model_on_disk(roots, rel, names)` — the folder among `roots` that already holds the model's
  files. Each root is tried two ways: as a models folder (`root / rel`, e.g. Qwen4's
  `<model name>/<quant folder>`) and as the folder holding the files directly (`root`). None when no
  root has all of `names`.
- `qwen4_files_step` — before `qwen4_download` (the download offer), when no `--gguf-dir` was given,
  it searches `config_model_dirs(d.parent)` for the quant's files (`rel = <model name>/<quant folder>`).
  Found: `ok("…: already on disk - used from <folder> (no download)")` and the files are used in place
  — the plan's "say where it found them". Not found: the download is offered exactly as before.

The scan reads **every** config, not just the setup's previous one (`prev`), so a model recorded in
another model's config — the case `models_folder` (which reads only `prev`'s `installer`) misses when
the family switches or the recording config is not the most recent — is found.

`tools/test_setup_find_models.py` (new) — the tests below.

## Files

- `saguaro.py` — `config_model_dirs`, `find_model_on_disk`, and the `qwen4_files_step` wiring.
- `tools/test_setup_find_models.py` — new test module (CPU, temp dirs, no GPU, no network).

Commits (named paths only, no attribution lines):

- `c0abb07d2` — `saguaro.py` (the helpers + the Qwen4 wiring).
- `3514219c7` — `tools/test_setup_find_models.py` (the tests).

The PLAN file is left uncommitted, per the plan's "never commit REPORT/PLAN files" for the step
commits; this REPORT is committed separately at the end (the house way).

## Tests run and their results

Run one at a time, CPU-only, with `TMPDIR` pointed at `scratch/tmp` so every temp dir stays inside
the worktree (no `/tmp`, no path outside it). Interpreter: `/opt/llm/saguaro/.venv/bin/python`.

| module | result |
| --- | --- |
| `tools.test_setup_find_models` (new; the plan's "Tests (CPU, temp dirs)") | **13 OK** |
| `tools.test_setup_qwen4` (regression — `qwen4_files_step` was edited) | **106 OK** |
| `tools.test_setup_data_folder` (regression — the data-folder rule the search leans on) | **14 OK** |

Also `python -m py_compile saguaro.py` — clean. There is no separate linter/typechecker in this repo
(no ruff/flake8/mypy config); CI's Python gate is `unittest discover -s tools -p "test_*.py"`
(`.github/workflows/tests.yml`), which picks up the new module by its name.

What the new module covers:

- `config_model_dirs`: reads `installer.models_dir` from a `saguaro-` and from an older `maya-` config;
  reads `data_dir`'s `models/` and `files_dir`; reads a `gguf` file's folder and `gguf_dir`; picks up
  the earlier default data folders' `models/` (`Saguaro-data`, `Maya-data`) and leaves the resolved
  `models` out; dedupes and skips missing dirs.
- `find_model_on_disk`: finds files under a models folder (`root/rel`) and directly in a folder
  (`root`); a folder missing one file is not taken; the first root holding all of them wins.
- `qwen4_files_step` (issue #4's own case): the quant's files in a config-named folder outside the
  default models folder are used in place and the folder is said, with `qwen4_download` never offered;
  a model found nowhere else still offers the download.

## Open questions / follow-ups

1. **Scope — only `qwen4_files_step` is wired.** The plan's concrete case is Qwen4 (the 51 GB download
   is Qwen4-35B-A3B Q8_0 + its MTP drafter), and that is what is wired and tested. The helpers are
   general and can be wired into the other families' download paths (`model_step` for GLM-5.3-Flash,
   `ds4_model_step`, `ernie_model_step`, the MiniMax / QFN / Hy4 / Ik2 / Ling steps) the same way.
   They were left for a follow-up because: (a) the other families already read the *current* config's
   model paths (`models_folder` reads `prev`'s `installer.models_dir` / `data_dir`; `ds4_dir` reads
   `prev`'s `model_dir` and `--pack`), so the common re-setup case is already covered there; and
   (b) the other families' `model_step` tests (e.g. `tools/test_maya_models.py`'s
   `test_a_missing_shard_is_the_only_one_offered`) do not patch `maya.ROOT`, so a search that reads the
   project's sibling data folders (`config_model_dirs` → `data_folders.existing(ROOT)`) would read
   paths outside the worktree during those runs — against this task's ground rules. Wiring them wants
   those tests to patch `ROOT` first (or a `ROOT`-agnostic candidate list), which is out of this plan's
   named files.
2. **Fresh install with no config.** If no config names the model and it is not in an earlier default
   data folder (e.g. `/opt/models/saguaro` on a brand-new clone with no leftover config), nothing points
   at it, so it cannot be found without scanning the filesystem (not done — too broad). The fix relies
   on an existing config recording the path, which is the re-setup case the plan describes.
3. **Partial files.** `find_model_on_disk` checks that each file exists (`is_file`), not that it is
   whole (the published size) — matching GLM's `choose_model` (`have = all(p.exists() …)`). A partially
   downloaded file left in another folder would be used as-is. Re-checking with `file_incomplete`
   before using a found folder is a possible hardening follow-up.
4. **GLM's model question rows.** If GLM is wired later, `choose_model`'s rows still say "download
   X GB" for a model that lives elsewhere (the search would run in `model_step` just before the
   offer); showing "already downloaded, in <where>" on the row would be a nice-to-have.

## GPU tests for the manager

None owed: the change is CPU-only setup / path logic — no GPU code, engine, or card script was touched,
built or run. If an end-to-end confirmation on a card box is wanted, the manager can re-run the Qwen4
setup with the model outside `saguaro-data/models` (recorded in a config) and confirm it is found and
used with no download offered; that exercises the same CPU path this change touches, on real hardware.