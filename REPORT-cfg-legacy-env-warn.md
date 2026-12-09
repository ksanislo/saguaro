# REPORT-cfg-legacy-env-warn

Plan: `PLAN-cfg-legacy-env-warn.md` - warn loudly on config env keys the engines no longer read.
Branch: `saguaro/q1-cfg-legacy-env-warn` (off dev @ ec20e9978). Five commits, one per step. No GPU touched: no CUDA/HIP
binary, no engine, no nvidia-smi; everything is Python on CPU. Only relative paths inside the worktree; temp files under
`scratch/` (gitignored, removed after the smoke test).

## What changed

Since 1.3.2 (1b702f6d2 + the engines' `saguaro_env()` / `getenv("SAGUARO_...")`) the engines read only `SAGUARO_`-prefixed
switches. A config written before that (mangonel's DeepSeek hand configs: 25 / 10 keys `DS4_*`) keeps working with every
such switch silently OFF - DeepSeek's load went 43 s -> 18.6 min (`DS4_COPY_DIRECT` ignored) and its tuning was gone.

**Step 1 (6d2ce8b2c) - the table, generated from the source.**
- `tools/gen_env_switch_table.py` (new): scans `src/` and `engines/` (C/C++/CUDA sources, the vendored `third_party/`
  trees out, `//`-commented lines out) for both read shapes - `saguaro_env("X")` (include/maya/platform/saguaro_env.hpp:
  reads `SAGUARO_X`, no bare fallback) and `getenv("SAGUARO_X")` (`std::getenv` matches) - and writes
  `serve/env_switches.py`: `SWITCHES`, the frozenset of every name the engines read. 1780 switches. `--check` exits 1
  while the generated file is not what the scan gives.
- `serve/env_switches.py` (new, generated): the table. `SAGUARO_DS4_COPY_DIRECT` - the plan's example - is in it
  (src/ds4/ds4_model.cu:9669).
- `serve/test_legacy_env_warn.py` (new) `TableCurrent`: the committed file is what the scan gives; the plan's example
  and both read shapes are in the table.

**Step 2 (b6f428bef) - the warning (serve/server.py).**
- `legacy_env_names(cfg)` (serve/server.py:3572): a config's "env" keys that are NOT `SAGUARO_`-prefixed and whose
  `SAGUARO_<key>` form is a switch the engines read (`ENGINE_ENV_SWITCHES`, the step-1 table imported at serve/server.py:199).
- `legacy_env_names_note(cfg)` (serve/server.py:3586): the ONE loud start line -
  `[saguaro] config <name>: N settings use old names the engine ignores: DS4_COPY_DIRECT -> SAGUARO_DS4_COPY_DIRECT, ...
  (rename them; tools/migrate_env_names.py <config> does it, keeping a .bak)` - `<name>` is the config's `model_name`
  (its exe's stem when it has none).
- `child_env` (serve/server.py:3611-3615) prints it where the config's "env" is applied to the engine, so every start
  path that builds the engine's environment carries it.
- The old per-key `DS4_*` / `HY4_*` "is not read any more" NOTE (stderr) stays for what the line does not name - keys
  from the shell, and bare keys whose `SAGUARO_` form is gone for good - and no longer double-prints a key the config
  line covers (`covered` set, serve/server.py:3619-3620).
- Keys of neither kind (`CUDA_*`, `HIP_*`, `OMP_*`, ...) are untouched, and so are the old `MAYA_*` / `STRATA_*` names
  (tools/saguaro/migrate_configs.py's; their `SAGUARO_<key>` forms are not in the table).
- Tests (`LegacyEnvWarning`): a config with `DS4_COPY_DIRECT` warns (the value still reaches the engine's environment,
  and the per-key NOTE does not double-print); one with `SAGUARO_DS4_COPY_DIRECT` does not; keys of neither kind do
  not; all keys get ONE line with the count and every pair; a shell `DS4_GONE_FOR_GOOD` keeps its own NOTE.

**Step 3 (3580fcbcb) - the migrate tool.**
- `tools/migrate_env_names.py` (new): `python3 tools/migrate_env_names.py [--write] <config.json>...`. The top-level
  "env"'s old keys (per the step-1 table) become `SAGUARO_<key>`, values word for word, key order kept; a `SAGUARO_`
  twin already in the env keeps its value (the engines read it first) and the bare key goes away. Default prints the
  changes; `--write` rewrites, keeping `<file>.bak-<date>-pre-env-names`, then verifies old vs new by parsing both
  files (`verify`: every renamed key's value stands under its new name, a twin's keeps its own, every untouched key is
  identical, nothing outside "env" changed). Idempotent; a non-JSON file is refused loudly (exit 1, left alone).
- Tests (`MigrateRoundTrip`): the rename in memory, the twin's value kept, nothing to do, and a file round trip under
  `scratch/` (dry run writes nothing; `--write` renames and verifies; the `.bak` is the old file word for word; a
  second `--write` has nothing to do and keeps no second `.bak`).

**Step 4 (a88d5d203) - CHANGELOG.** One bullet under "Saguaro 1.3.5 (unreleased)", as the plan says (the plan's title
notes Ken's pending call on rc vs 1.3.6 - see open question 1).

## Files

| file | change |
|---|---|
| `tools/gen_env_switch_table.py` | new - the scan + writer (`--check`) |
| `serve/env_switches.py` | new, generated - 1780 switches |
| `serve/server.py` | `legacy_env_names`, `legacy_env_names_note`, the line in `child_env`, the old NOTE's skip set, the table import |
| `tools/migrate_env_names.py` | new - the JSON in/out rename + `.bak` + verify |
| `serve/test_legacy_env_warn.py` | new - `TableCurrent`, `LegacyEnvWarning`, `MigrateRoundTrip` |
| `CHANGELOG.md` | one bullet under 1.3.5 (unreleased) |

## Tests run (the plan names serve/test_*.py for the warning and the migrate round-trip; one module, run once, CPU only)

- `python -m unittest serve.test_legacy_env_warn` (`/opt/llm/saguaro/.venv/bin/python`, from the worktree root):
  **Ran 13 tests - OK** (final run at a88d5d203; also OK after step 1 and after step 3).
- `python tools/gen_env_switch_table.py --check`: exit 0 (table current at HEAD).
- `py_compile` clean on every changed `.py`.
- CLI smoke (scratch/, removed after): a fabricated Hy4 config with `HY4_HOT` / `DS4_COPY_DIRECT` / `CUDA_DEVICE_ORDER`
  / `SAGUARO_HY4_Q4X` / `MAYA_GLM_SPLIT` - dry run named exactly the two renames, `--write` renamed and verified them
  (`.bak-2026-12-09-pre-env-names` byte-identical to the old file), a second run said "nothing to do"; the repo's own
  `configs/*.json` were not touched.
- Checked by reading, not run (not plan-named): `tools/test_engine_env_names.py` (the engines' bare-read ban and
  saguaro.py's startup rewrite - untouched here); the CHANGELOG readers (`serve/test_update.py` reads only the newest
  `### Saguaro x.y.z` heading, `tools/test_docs_new_engines.py` only quant figures - neither is perturbed);
  `serve/test_inkling2_frontend.py` and `serve/test_server.py` call `child_env` - the change there is additive (a line
  only for configs with legacy keys; their fixtures carry none or `SAGUARO_*` names) and the module's own tests pass
  unchanged in shape, but they were not run per the plan's one-module rule.

## GPU tests for the manager

None required by this change: every piece is Python on CPU (a start line, a source scan, a JSON rewrite); no engine,
driver or build path changed. If the manager wants eyes on real hardware anyway: start any pre-1.3.2 config (a
`DS4_*`-keyed DeepSeek one) and confirm the one line appears once at start and the engine still loads; nothing else.

## Open questions

1. **rc vs 1.3.6** (the plan's title): the CHANGELOG bullet sits under "Saguaro 1.3.5 (unreleased)" as the plan's body
   says; if Ken's call is an rc or 1.3.6, the bullet moves with the heading - nothing else is versioned.
2. **The QFN/batch path does not print the line.** `serve/qfn_engine.py` has its own `child_env` (serve/qfn_engine.py:4281)
   that applies a config's "env" without the warning; the plan scopes the warning to serve/server.py, and
   serve/qfn_engine.py is the source since 3b064de7d deleted the generator (the task's extract_qfn_engine.py rule
   predates that), so this is left as follow-up if QFN configs need it too (a Qwen3.8-Flash-Next / Qwen4 hand config
   with bare keys would stay silent).
3. **Reads the scan cannot see**: a switch read through a computed name (e.g. `saguaro_env(k)` with a variable `k`, as
   src/hy4/hy4_lane.cpp:280 does) is not in the table, so a bare key of that family is not named by the line (the old
   per-key `DS4_*` / `HY4_*` NOTE still catches the bare shapes). The table is regenerated by re-running the tool after
   any change to an engine's reads; `TableCurrent` fails when it goes stale.
4. **The line prints at every engine start** (every `child_env` call - a crash-restart loop prints it again), by
   design: "ONE loud start line per config" is read as one line per start naming all N keys, not once per process.
   saguaro.py's start already rewrites such configs (`migrate_engine_env_names`), so in practice the line fires for
   configs started outside the setup (a hand start, a shell's `--config`), which is where the silent-OFF bites.
5. `tools/migrate_env_names.py` renames the top-level "env" only (the plan's scope); nested "env" dicts, if any config
   carries them, are tools/saguaro/migrate_configs.py's business (that tool also does the llama-swap YAML shapes and
   the `--engine maya/qfn` drop - the two tools are complementary, not overlapping).