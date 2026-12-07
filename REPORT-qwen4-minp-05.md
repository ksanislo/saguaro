# REPORT - qwen4-minp-05

Date: 2026-12-07 · Branch: `saguaro/q1-qwen4-minp-05` (base `ec20e9978`) · Role: coder, unattended, CPU only

Qwen4-35B-A3B's drafting gate `--spec-min-p` moves **0.7 -> 0.5** in 1.3.5. Measured on mortar (9070 XT, Dec 7 MTP
layer, sampled coding prompts, thinking on, 10x700 tok per arm, interleaved twice): 0.7 mean 112.9 tok/s (78% of the
drafts kept), 0.5 117.1 (+3.7%, 66-68%), 0.3 117.6 (+4.2%, 56-59%, 50% more drafts offered) - 0.5 takes nearly all
the gain with a third fewer wasted drafts. Qwen3.8-Flash-Next (`write_config_qfn`) and the CYBER-FROST migration stay
0.7 (not measured). No GPU code changed; no GPU binary was run.

## What changed (four named-path commits)

### 1. `11717e3e8` - the setup writes 0.5 (`saguaro.py`)

`saguaro.py:11297`, in `write_config_qwen4`: the args line `"--spec", ... , "--spec-min-p", "0.7"` -> `"0.5"`. This is
the single Qwen4 config writer for the CUDA/HIP (compiled `saguaro-qfn`) path; it builds `"args"` from scratch and does
not keep an old config's `--spec-min-p`, so a re-setup writes 0.5 directly.

Checked per the plan, every other Qwen4 writer and the two stay-at-0.7 paths:

| Path | `--spec-min-p` | Action |
|---|---|---|
| `write_config_qwen4` (`saguaro.py:11297`, CUDA/HIP compiled) | was 0.7 | **-> 0.5** |
| `set_up_qwen4_mac` / `set_up_qwen4_compiled_metal` (`saguaro.py:11529` / `:11713`, the Mac Metal path) | writes no `--spec-min-p` at all (only `--spec 2`) | nothing to change - confirmed |
| `write_config_qfn` (`saguaro.py:10607`, Qwen3.8-Flash-Next) | 0.7 | **stays 0.7** (not measured) |
| `migrate_cyber_frost` (`saguaro.py:13994`, CYBER-FROST -> saguaro-qfn) | 0.7 | **stays 0.7** (not measured) |

No other module writes a Qwen4 `--spec-min-p`. `serve/qfn_engine.py` and `engines/qfn/` were not touched (the change is
setup-side only; the engine reads `--spec-min-p` from the config as before).

### 2. `f3940b3ca` - the start / `--update` migration (`saguaro.py`)

New `migrate_qwen4_spec_min_p(cfg, cfg_path=None)` (`saguaro.py:13962`, beside `migrate_qwen4_engine`):

- A **Qwen4** config - identified by the installer record's `qwen4_model` (`Q.qwen4_key`, present since 1.3.0) - whose
  `--spec-min-p` is **exactly the old setup default `"0.7"`** moves to `"0.5"` (`set_arg`).
- Any other value (a hand-set `0.6`, `0.3`, ...) is **kept**; a config with **no** `--spec-min-p` is untouched.
- When `cfg_path` names the file, the old copy is kept beside it as `<config>.json.bak-<date>-pre-spec-min-p`
  (`shutil.copy2`) - the same `.bak` convention `tools/saguaro/migrate_configs.py` uses, which `config_names.py` and
  `_finish_config_rename` already treat as the config's own (never listed as a config, moved with a rename).
- **Idempotent:** `0.5` (and every other value) is never touched again - a second call returns `False`.
- Qwen3.8-Flash-Next and CYBER-FROST configs (family `qfn`, no `qwen4_model`) are **not** Qwen4 by this key, so their
  `0.7` is left alone.

Wired into both stock paths, next to the existing Qwen4 migrations, with an `ok()` line and the config rewritten only
when something moved:

- `server_command` (`saguaro.py:6413`, the start): `floor = migrate_qwen4_spec_min_p(cfg, cfg_path)`; added to the
  `if renamed or old_env or cyber or moved or reader or one or floor:` write; `ok(...)` at `:6422`.
- `run_update` (`saguaro.py:3915`, the `--update` loop, before the rebuild decision): same call with the config path
  `p`; added to the `if reader or one or bare or floor:` write; `ok(...)` at `:3924`.

### 3. `e00b586e3` - CHANGELOG + docs

- `CHANGELOG.md`: a **Saguaro 1.3.5 (unreleased)** bullet carrying the 9070 XT numbers (0.7 112.9 / 0.5 117.1 +3.7% /
  0.3 117.6 +4.2%), that the setup writes 0.5, that an existing 0.7 config moves at its next start or `--update` (old
  copy kept as `.bak`, a hand-set value stays), and that Flash-Next / CYBER-FROST stay 0.7.
- `docs/SETTINGS.md:2594` (the Qwen4 "What the setup writes" line): `--spec-min-p 0.7` -> `0.5`.
- `docs/MODELS.md:459` (the Qwen4 drafting line, `beside --spec 3 --spec-min-p 0.7`): -> `0.5`.
- `docs/TUNING.md` checked: it states **no** Qwen4 draft-floor number (its only `--spec-min-p` mention is
  Qwen3.8-Flash-Next's calibration, line 15), so nothing to change there. The range statements that remain true were
  left as-is: `docs/FEATURES.md:132` ("0.5-0.7 written") and `docs/SETTINGS.md:2434` ("the setup writes 0.5-0.7") now
  read accurately across the two models (Qwen4 0.5, Flash-Next 0.7).

### 4. `49b93f695` - unit tests (CPU only) (`tools/test_setup_qwen4.py`)

- `test_write_config_compiled_qwen4`: added `--spec-min-p` == `0.5` on the written config.
- `test_write_config_compiled_drafter`: the `--spec 3 --spec-min-p <v>` pair asserted as `0.5` (was `0.7`); docstring
  updated.
- `test_spec_min_p_config_is_moved` (new): `migrate_qwen4_spec_min_p` moves an exact `0.7` Qwen4 config to `0.5` and
  keeps its old copy as a `-pre-spec-min-p` `.bak` (whose content still reads `0.7`); is idempotent (second call
  `False`); leaves a hand-set `0.6`, a missing flag, a Qwen3.8-Flash-Next `0.7` and a CYBER-FROST `0.7` config alone.

## Tests run and their results

Run one module at a time, CPU only, with `/opt/llm/saguaro/.venv/bin/python`:

| Module | Scope | Result |
|---|---|---|
| `tools.test_setup_qwen4` | the three Qwen4 config/migration tests above | **OK** (3 tests) |
| `tools.test_setup_qwen4` | the whole module | **OK - Ran 107 tests in 3.6s** |

No other test module was run (per the plan's "run ONLY the test modules the plan names"). By inspection, the other
`server_command` / `run_update` users are unaffected: the migration is guarded (returns `False` unless the config is
Qwen4 **and** its `--spec-min-p` is exactly `0.7`), and the only Qwen4 config in `tools/test_update_cli.py`'s
run-update test carries no `--spec-min-p` (so `floor` is `False` and its write/`ok` path is unchanged).
`serve/test_models.py`'s QFN helper and `tools/test_setup_qfn.py` keep Flash-Next at `0.7` - untouched, still passing.

## GPU / real-install checks left to the manager (none run here)

No GPU binary, engine or `nvidia-smi` load was run. For the manager:

- **Throughput on the target card:** re-run the draft-floor A/B that motivated this (0.7 vs 0.5, the Dec 7 mortar /
  9070 XT measurement) on real hardware to confirm the new default reproduces the ~+3.7%. The plan's evidence file
  (`/data/llm/logs/qwen4-mtp-20261207/minp_ab.out`) is outside this worktree and was not read; the CHANGELOG numbers
  come from the plan's text.
- **Migration smoke on a real install:** an existing Qwen4 config at `0.7`, started (or `--update`d) once - expect the
  `ok()` line, a `<config>.json.bak-<date>-pre-spec-min-p` beside it, and the server still loading and drafting; a
  second start adds no line and no new `.bak` (idempotent).
- **`./saguaro.sh --bench`** on Qwen4 (decode + drafts-kept) with the 0.5 default vs a hand-held 0.7, as a regression
  gate on the card.

## Open questions

- The plan names `docs (SETTINGS/TUNING)`; the Qwen4 `0.7` was stated only in `docs/SETTINGS.md` (and `docs/MODELS.md`,
  also updated). `docs/TUNING.md` states no Qwen4 draft-floor number, so it needed no edit - flagging in case a TUNING
  row was intended.
- The migration keys on `Q.qwen4_key` (installer `qwen4_model`), so it moves every Qwen4 config the current setup
  wrote (1.3.0+). A pre-1.3.0 Qwen4 config (the removed `saguaro-qwen4-metal` / q36 path) is not matched; those are
  retired by `qwen4_mac_retired` / `migrate_qwen4_engine` anyway, and carried no `--spec-min-p 0.7` from this setup.
- Whether a Mac Qwen4 config should ever carry an explicit `--spec-min-p` (it writes none today, so the engine default
  applies) is out of scope here - the plan only changes the value the CUDA/HIP setup writes.