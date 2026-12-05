# REPORT - U5b: rebase u5 (saguaro-data lowercase for new installs) onto 1.3.0

Plan: `PLAN-u5b-saguaro-data-rebase.md`. The branch `saguaro/q1-u5b-saguaro-data-rebase` was created from
`saguaro/dev` at `e7a94ed45` (Saguaro 1.3.0-rc4, VERSION `1.3.0-rc4`). The 5 commits of
`saguaro/q1-u5-saguaro-data-lowercase` (`9c34e6f3a..0332c209b`) are ported onto it with `git cherry-pick`,
one commit per step, working tree clean. Behaviour is exactly as u5's review passed it: new installs get
`saguaro-data`; an existing `saguaro-data` / `Saguaro-data` / `Maya-data` is used as it is (that order);
nothing is ever renamed, moved or removed; an explicit `models_dir` (or `--models-dir`) wins. No GPU was
touched: every test run is CPU-only (the `test_setup_*` modules mock `check_pc`, the downloads and the
engine); no engine, no CUDA/HIP binary, no `nvidia-smi`. Temp files and command output stayed under
`scratch/` (the test modules were run with `TMPDIR=scratch/tmp` so their `tempfile` directories stay inside
the worktree). Python: `/opt/llm/saguaro/.venv/bin/python`. `serve/qfn_engine.py` and
`engines/qfn/serve/server.py` are untouched, so no re-extraction is owed.

## What changed

The data folder beside the project (where the setup downloads by default) resolves in one order, in one
place: **`saguaro-data` if it exists, else `Saguaro-data`, else `Maya-data`, else `saguaro-data`** (a new
install creates it). An existing `Saguaro-data` / `Maya-data` folder is used exactly as it is; when more
than one data folder exists and the setup falls back to the default, it says which one it is using and that
the others are not (left as they are). A config's explicit `models_dir` (or `--models-dir`) always wins.

### The five ported commits (new hash <- u5's original)

| step | this branch | u5 original | cherry-pick |
| --- | --- | --- | --- |
| 1. the data-folder rule (`tools/data_folders.py`, `default_models_dir`, `models_dirs`, `qwen4_dayone`, `--models-dir` help) | `ab7d89680` | `9c34e6f3a` | clean |
| 2. the setup says which folder it uses (`models_folder`, `data_folder_note`, 13 call sites) | `34e414a29` | `da1c1d9e2` | one conflict, resolved (below) |
| 3. tests (`tools/test_setup_data_folder.py` new, `tools/test_setup_amd.py` follows) | `ca2854df8` | `29e8f0a4e` | clean |
| 4. docs (`docs/SETUP.md`, `CHANGELOG.md`) | `6b989dd31` | `f47980832` | auto-merged, entry re-placed (below), amended |
| 5. u5's report (`REPORT-u5-saguaro-data-lowercase.md`) | `1cb506d82` | `0332c209b` | clean |

### The two resolutions against 1.3.0's code

- **`saguaro.py`, `set_up_qwen4_metal` (step 2, the one cherry-pick conflict).** 1.3.0 grew the compiled
  Qwen4 path here since u5's base: the streaming check (`qwen4_compiled_metal_streams`), the arena sizing
  (`qwen4_compiled_metal_arena_gib` / `QWEN4_COMPILED_METAL_ARENA_MIN_GIB`), and the drafting line became
  conditional (`if not compiled: ok("drafting: ...")`) where u5's base still had it unconditional. u5's
  commit only swapped the trailing `models = (... if a.models_dir else ... else default_models_dir())`
  chain for `models = models_folder(a, inst)`. Resolved by keeping 1.3.0's compiled/streaming/arena logic
  and its conditional drafting line verbatim, and applying u5's `models_folder(a, inst)` call - the same
  resolution the plan prescribed ("the 1.3.0 setup changed around default_models_dir callers and the Qwen4
  compiled path"). All 13 `models_folder(a, inst)` call sites are in place (12 `models = ...` plus ling's
  `models_root = ...`), and no inline chain remains.
- **`CHANGELOG.md` (step 4).** The auto-merge matched the entry's context ("Based on Project Maya v1.1.90
  (as 1.2.16)." before "### Saguaro 1.2.16") and landed the "**Data folder**" block inside the **1.2.17**
  section - wrong: 1.2.17 shipped before this work. u5 had put it under "Saguaro 1.3.0 (unreleased)"; here
  1.3.0 is the current prerelease (VERSION `1.3.0-rc4`), so the block was moved into the **Saguaro 1.3.0**
  section - after the feature bullets, before "Known issues (fixed in 1.3.1)" - text unchanged, and the
  docs commit amended so the port stays one commit per step. `docs/SETUP.md`'s `--models-dir` row merged
  cleanly (that file did not change between u5's base and 1.3.0).

### Fidelity check

`git diff e7a94ed45 HEAD` (this branch's 5 commits) vs `git diff e2ff07527 0332c209b` (u5's 5 commits):
the same nine files, and the only differences are hunk offsets/context lines from 1.3.0's own changes plus
the two resolutions above - `data_folder_note` / `models_folder` / `default_models_dir` and
`tools/data_folders.py` are byte-identical to u5's. `saguaro.py`, `serve/models.py`,
`tools/data_folders.py`, `tools/qwen4_dayone.py` all compile (`py_compile`).

## Files

Changed: `saguaro.py`, `serve/models.py`, `tools/qwen4_dayone.py`, `tools/test_setup_amd.py`,
`docs/SETUP.md`, `CHANGELOG.md`. Added: `tools/data_folders.py`, `tools/test_setup_data_folder.py`,
`REPORT-u5-saguaro-data-lowercase.md` (u5's report, ported as step 5). This report added at the end.

## Tests run and results

Every module matching the plan's `tools/test_setup_*.py`, run one at a time with `TMPDIR=scratch/tmp` and
the venv Python - the same set u5 ran.

| module | result |
| --- | --- |
| `tools.test_setup_data_folder` (new) | **14 OK** |
| `tools.test_setup_amd` | **37 OK** |
| `tools.test_setup_ds4` | **83 OK** |
| `tools.test_setup_qwen4` | **91 OK** (u5's base ran 78; 1.3.0 added compiled-path tests) |
| `tools.test_setup_hy4` | **35 OK** |
| `tools.test_setup_ik2` | **69 OK** |
| `tools.test_setup_qfn` | **169 OK** (1 skipped) |
| `tools.test_setup_mm3` | **31 OK** |
| `tools.test_setup_ling` | **37 OK** (u5's timing-sensitive sha256 test passed this run) |
| `tools.test_setup_server_settings` | **6 OK** |
| `tools.test_setup_tui` | **25 OK** |
| `tools.test_setup_intel` | **14 OK** |
| `tools.test_setup_download` | **2 OK** |
| `tools.test_setup_buildlog` | **6 OK** |
| `tools.test_setup_memlock` | **9 OK** |
| `tools.test_setup_vswhere` | **10 OK** |
| `tools.test_setup_dash` | 41 OK, **4 failed** - the same four u5 documented, not this change (open question 1) |

Manual CPU-only checks (`scratch/check_data_folders.py`, under `scratch/tmp`, not a test module): fresh
install resolves to `saguaro-data`; Maya-only and Saguaro-only use that folder; with all three
`saguaro-data` wins and the older folders are untouched; the three-folder note reads exactly
`data folder: saguaro-data/ is used; Saguaro-data and Maya-data are not used (left as they are - nothing is
renamed, moved or removed).`; explicit `--models-dir`, a config's `models_dir` and a config's `data_dir`
each win and print no note; one folder existing prints no note; `serve.models.models_dirs` lists
`saguaro-data/models` for the leftover scan. All as intended.

## GPU tests left to the manager

**None are relevant to this change** - data-folder resolution is pure filesystem logic, exercised entirely
by the CPU-only `test_setup_*` modules above (u5's report says the same). No engine, CUDA/HIP or
`nvidia-smi` test was run, per the instruction.

## Push - blocked, left to the manager

`git push saguaro saguaro/q1-u5b-saguaro-data-rebase` was attempted and **refused by this run's permission
rules** (`git push*` denied), so the branch is committed locally only. The manager should push it (the
`saguaro` remote is `https://github.com/ksanislo/saguaro.git`; sibling q1 branches live there under
`saguaro/saguaro/...`, `held/` or `wip/` - pick the house prefix).

## Open questions

1. **`tools/test_setup_dash.py` - the same 4 failures u5 documented, not this change.** Three are
   `GraphModes` braille-sparkline goldens (`graphs.braille()` output differs from the pinned goldens in
   `tools/saguaro_top/` - a rendering/stale-golden issue; the series touches nothing there) and the fourth
   is the flaky `Start.test_only_maya_s_tabs_and_starting_maya_before_it_runs` (it failed the full module
   and one alone run, then passed 5 OK on re-run - u5 saw the same flakiness). Left as they are, out of
   this plan's scope; worth the separate look at the dash goldens u5's report asked for.
2. **The base moved during the run.** The branch was created from `saguaro/dev` at `e7a94ed45`
   (1.3.0-rc4), which is what the plan's "saguaro/release/1.3.0 (= saguaro/dev now)" pointed at when it
   was written; mid-run `saguaro/dev` and `saguaro/release/1.3.0` both advanced to `43e74dacf` (the
   `saguaro/mac-setup-faults` merge: pack per quant, Metal install_state, --mtp at 1M, moved-state follow).
   The port was left on its created base (the plan says to cherry-pick onto it, and the mac merge touches
   none of the lines this port changes - verified). A test merge (`git merge-tree --write-tree
   saguaro/release/1.3.0 HEAD`, git 2.47.3) comes out **clean - 0 conflicts**, with both sides intact (the
   merged `saguaro.py` carries all 13 `models_folder(a, inst)` sites and the mac merge's
   `qwen4_compiled_metal_streams` logic), so the manager can merge this branch into the current
   release/1.3.0 tip without resolving anything.
3. **`serve/test_models.py` was not run as a module** (it covers `models_dirs`/`leftovers`), because the
   plan names only `tools/test_setup_*.py` - u5's open question 3 stands; `models_dirs` was verified by
   hand above (CPU-only). The manager may want to run it.
4. **The push (above)** and, with it, whatever the manager's flow does next with the branch (merge into
   release/1.3.0 or dev, house branch prefix).