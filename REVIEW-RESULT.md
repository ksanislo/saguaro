# U2 review result - setup parity for mangonel's models + the env drop + the one-ledger move

Verdict: **FIX-FIRST** - one bounded fix (MEDIUM 1 below: a writer the env-drop sweep missed, which crashes on the
new `--env KEY=` syntax on Mac's primary Qwen4 path); everything else in the diff is mergeable and verified.

Range reviewed: `git diff 308e333caa4199ce67945f00088e8877fac02c47..HEAD` (HEAD `85a5fa6b3`), against
`PLAN-u2-setup-parity-mangonel.md` and `REPORT-u2-setup-parity-mangonel.md`. Three commits of product change plus the
report: `4f6b7fa99` (`--env KEY=` drops the key), `b1f3206a0` (one ledger per install, `var/state/token-savings.json`,
entries keyed by model + quant, start's migration), `85a5fa6b3` (the report). +593/-47 across 9 files. No GPU was run
in this review (no CUDA/HIP binaries, no engine, no `nvidia-smi`); nothing outside the worktree was read, written or
listed; every test ran with `TMPDIR=scratch/tmp`.

## Findings by severity

### MEDIUM 1 - the env-drop sweep missed `set_up_qwen4_compiled_metal`: `--env KEY=` crashes the setup there

`saguaro.py:10791-10793` (in `set_up_qwen4_compiled_metal`, `saguaro.py:10738`) still merges its env layers with a
plain dict unpack - `**keep, **parse_env(a.env)` - the one `parse_env` consumer the commit did not convert to
`merge_env` (grepped: every other `parse_env` call site goes through `merge_env`; the only other `env.update` sites,
`saguaro.py:4677/4680` and `:12820`, build literals or merge a config's own env and take no `--env`).

`parse_env` now returns the `ENV_DROP` sentinel (`saguaro.py:4515`, `:4520-4527`) for an empty value, so the dict
unpack puts the sentinel into `env`, and `json.dumps(cfg, ...)` at `saguaro.py:10823` raises
`TypeError: Object of type object is not JSON serializable` - the setup dies with a raw traceback. Reproduced with
the code's exact shape (a throwaway script under `scratch/`, since removed): `parse_env(["SAGUARO_METAL_STREAM="])`
yields the sentinel, the merge keeps it, `json.dumps` raises. **Any** `--env KEY=` on this path crashes - even one
dropping a key that exists nowhere - and a drop aimed at a `keep` (config-before) key would not work here anyway.

Reachability is not exotic: this is Mac's primary Qwen4 path. `set_up_qwen4_metal` (`saguaro.py:10538`) requires the
compiled build (`fail(...)` at `saguaro.py:10557-10558` when `qwen4_compiled_wanted` is false) and dispatches here at
`saguaro.py:10626-10629`; only the too-small-arena case (`saguaro.py:10607-10613`) falls through to the converted
legacy metal writer (`saguaro.py:10649`). At base `--env KEY=` on this path wrote `KEY: ""` (the engine reads an empty
value as unset - harmless), so this is also a regression against base for that flag value on that path.

The report's "every env merge converted" (`REPORT-u2-setup-parity-mangonel.md:92-94`) and commit `4f6b7fa99`'s "every
write_config_* ... answers to it" miss this writer: it is not among the listed GLM/ds4/ernie/mm3/qfn/qwen4/hy4/ik2/
ling/"three metal writers" - it is the fourth metal-family writer. No test covers it: `EnvDrop`
(`tools/test_setup_qfn.py:1567`) exercises only `write_config_qfn`, and `tools/test_setup_qwen4.py`'s compiled-metal
tests (`:1105-1147`, `:1236`) pass no `--env`.

Fix (bounded): convert `saguaro.py:10791-10793` to
`env = merge_env({"SAGUARO_METAL_STREAM": ...}, {...arena...}, keep, parse_env(a.env))` - check the `ok()` line at
`saguaro.py:10794-10796`, which reads `env['SAGUARO_METAL_ARENA_GB']` (a dropped arena key would there format the
sentinel into the log line instead of crashing later) - and add an `EnvDrop`-style drop test for this writer in
`tools/test_setup_qwen4.py`. Correct the report's completeness sentence with the fix.

### LOW 2 - the start's wiring (`serve/server.py:11682-11689`) is exercised by no test; the report overclaims coverage

The production call site - `ledger_path` -> `migrate` -> `Ledger(..., entry_key(...), ...)` in the server's `main()` -
runs in no test. `serve/test_server.py` constructs `Service(...)` directly and builds `Ledger` objects itself with the
old file-name keys (`serve/test_server.py:2076`, `:2108`); grepping every test module, `migrate` is called only from
`serve/test_savings.py:299-382` (unit) and `serve/server.py:11684`. `REPORT-u2-setup-parity-mangonel.md:142`'s "serve.
test_server: 222 OK (covers the start's wiring: migrate + entry_key where the Ledger is built)" is therefore not
accurate. The wiring reads correct (argument order matches `migrate(path, config, model, quant)`,
`serve/savings.py:524`; `migrate` runs before the `Ledger` and before `saved_live(led)`, so the moved cache and switch
are what the start reads), and `migrate`/`entry_key` are well unit-tested - but the one place the feature ships is
unpinned. A test that drives the server's savings block (or extracts it into a helper) would close this; at minimum
the report line should be corrected.

### NIT 3 - `migrate` leaves the old live-prices cache behind when the new location already has one

`serve/savings.py:572-577`: `os.replace(live_old, live_new)` runs only `if not live_new.exists()`; otherwise the old
`openrouter-prices.json` stays beside the migrated ledger - neither moved nor renamed `*.migrated`. Harmless (a cache,
refetched at the next aged start; the ledger itself still migrates), but the plan's "live-prices files ... move the
same way" holds only on the no-collision path.

### NIT 4 - a ledger file reappearing at a migrated path silently replaces the earlier `.migrated`

`serve/savings.py:578`: `os.replace(old, str(old) + ".migrated")` overwrites an existing target. If a
`token-savings.json` reappears at a path already migrated (restored from backup, re-created by an older server), the
previous `.migrated` record is replaced - counts are safe (they live in the state file), only the archive copy is
lost. Rare; noting it because the plan's "keep the old file as .migrated" implies an archive that survives.

## The brief's checklist, verified at HEAD

- **Correctness of the diff** (apart from MEDIUM 1): the conversion to `merge_env` is mechanical and order-preserving
  at every converted site (`saguaro.py:4530-4541` - same insertion order as the `{**a, **b}` dicts it replaces, so the
  written JSON is byte-identical when no empty value is given); `migrate` folds per band, keeps the earliest `since`
  via the extracted `_fold_into` (`serve/savings.py:480-489` - `fold_renamed`'s own rule, now shared,
  `serve/savings.py:502`), re-keys by `entry_key` with the no-model entry belonging to the running config
  (`serve/savings.py:553`, as `fold_renamed`'s `:499`), takes prices/`live_prices` only when the new file has none,
  dedupes the old places against the state file itself (`serve/savings.py:508-521`), and `path` None ("off") migrates
  nothing (`serve/savings.py:531-532`). `_save` makes the state folder (`serve/savings.py:745`).
- **Feature-OFF unchanged**: with no `--env KEY=` the merged env is exactly the old dict merge (the `EnvDrop` no-drop
  test pins `write_config_qfn`'s, `tools/test_setup_qfn.py:1604-1625`); the GLM calibration path is equivalent because
  `CAL.apply`'s KEYS (`tools/calibrate_glm.py:85`: PCIE_SHARE/CPU_LANE/READ_CHUNKS) are disjoint from the `hip_env`
  keys, so old `tuned.update(env)` and new `merge_env(tuned, parse_env(a.env))` (`saguaro.py:4767`) agree layer by
  layer; savings' `SAGUARO_SAVINGS_PATH` and `"off"` handling is untouched (`serve/savings.py:66-70`) - the default
  location moving to `var/state/token-savings.json` is the feature itself, as the plan directs, and the chosen location
  follows the install's existing `var/` layout (`install_state`'s, per install - the plan's saguaro-beta test needs
  exactly that, `serve/test_savings.py:339-357`).
- **Locks / threads / stdout**: the `Ledger` has one non-reentrant lock (`serve/savings.py:617`); `add`, `set_price`
  and `set_live` acquire it and then call `_save`, which takes no lock - no nested acquire. `migrate` runs at the
  start, main thread, before any `Ledger` exists and before the `finish_delete` thread starts
  (`serve/server.py:11684` vs `:11690`); its one log line is `flush=True` (`serve/savings.py:566-567`), so no
  interleaving with the background price fetch (which `PriceBook` starts later, `serve/savings.py:356`'s own lock).
- **Generated file**: `serve/qfn_engine.py`, its source `engines/qfn/serve/server.py` and the generator
  `tools/saguaro/extract_qfn_engine.py` are all absent from the diff (`git diff` over the three is empty) - nothing
  owed to the extractor. The `serve/server.py` change is the main server's own source, not the generated file.
- **QFN reference (the plan's port requirement)**: both cited designs are real - `configure_batch_telemetry_env` pops
  an explicitly-off key from the inherited env (`serve/qfn_engine.py:685-691`) and the engine reads an empty value as
  unset (`engines/qfn/src/program/generate.cpp:234-237`, `v[0] == '\0'` -> mode 0). The report quotes both
  (`REPORT-u2-setup-parity-mangonel.md:98-100`), and says plainly that QFN has no state-file counterpart so the
  ledger layout is invented following the install's `var/` (`:114-117`) - as the plan's allowance requires.
- **Tests that really exercise the change**: `EnvDrop` (`tools/test_setup_qfn.py:1567-1625`: the `parse_env`/
  `merge_env` units, a `write_config_qfn` drop of a layout GENERIC key and a config-before key with the neighbours
  kept, the no-drop merge unchanged) and `OneLedgerPerInstall` (`serve/test_savings.py:265-383`) cover the plan's four
  named ledger scenarios plus the live-prices cache/switch move and the `"off"` no-op; `LedgerPath`'s default-path and
  `entry_key` tests replaced/added. The gaps are MEDIUM 1 (no test for the missed writer - which is why it was missed)
  and LOW 2 (the server call site).
- **No paths outside the repo, no secrets**: the only absolute paths in the added lines are the off-limits
  `/opt/llm/saguaro/configs/*` in the report's prose declaring it unread (`REPORT-u2-setup-parity-mangonel.md:12`,
  `:193`) and the sanctioned venv interpreter (`:16`); zero `api_key`-shaped strings in the added lines; tests use
  `tempfile` (run under `TMPDIR=scratch/tmp`).
- **Commits**: no Co-Authored-By / Assisted-by / Claude-Session / Generated-with trailers (all three bodies scanned);
  each commit stages only its named files (`4f6b7fa99`: saguaro.py, docs/SETUP.md, tools/test_setup_qfn.py;
  `b1f3206a0`: serve/savings.py, serve/server.py, serve/test_savings.py, docs/USING.md, docs/SETTINGS.md;
  `85a5fa6b3`: the report alone).
- **The report's data claims, spot-verified**: the generated configs under `scratch/u2-generated/` match the report's
  table - QFN UD-Q4: 46 env keys, `--pool-workers 19`, `--max-context 262144`, `--vram-reserve-mib 512`, no
  `--resident-budget-gib`; Q8_0: 45 env keys, `--prefill-pipe 6144`, no `--prompt-cache` (UD-Q4 has it at 64); DS4:
  `--tp 2`, ctx 262144, `--vision off`, env only `SAGUARO_DS4_SLOT_DIR`; MM3: ctx 262144, `--kv-streaming on`,
  `--dspark off`, no `--tp`, `--reserve-gb 0.5`; IK2: both card pairs write the same `saguaro-inkling-2-mini.json`
  name with `SAGUARO_IK2_ROOM_MB=1024`, `--chunk 8192 --threads 8 --max-context 131072 --drafting auto`,
  `installer.measured: true`, and the committed sample's hand extras (`CUDA_DEVICE_ORDER`, `SAGUARO_IK2_STATS`,
  `SAGUARO_IK2_SLOT_DIR`) absent as claimed; GLM Maya-L: ctx 32768, no env. Section 4's `--model` ids all resolve
  (`maya_quants.resolve`: qfn/ud-q4_k_xl, qfn/q8_0, glm/Maya-L, deepseek/None, minimax/gguf-s,
  ik2/ud-q4_k_xl) and `--ds4-quant gguf-iq2_xxs` is accepted (`saguaro.py:614`, `:12938`).

## Tests run (the plan's modules, one at a time, no GPU)

| module | result | report's claim |
|---|---|---|
| `serve.test_savings` | 49 OK | 49 OK - matches |
| `serve.test_server` | 222 OK | 222 OK - matches (but see LOW 2: it does not cover the wiring) |
| `tools.test_setup_qfn` | 173 OK, 1 skip | 173 + 1 skip - matches; the skip is the `ref/live-ud-q4.json` check (`ref/` has no such file here) |
| `tools.test_setup_qwen4` | 86 OK | 86 - matches |
| `tools.test_setup_ds4` | 83 OK | 83 - matches |
| `tools.test_setup_ik2` | 69 OK | 69 - matches |
| `tools.test_setup_mm3` | 31 OK | 31 - matches |
| `tools.test_setup_hy4` | 35 OK | 35 - matches |
| `tools.test_setup_ling` | 37 OK | 37 with the sha256 flake - the flake did not reproduce this run (the report's own A/B, 10/20 vs 13/20, documents it as timing) |
| `tools.test_setup_amd` | 37 OK | 37 - matches |
| `tools.test_setup_server_settings` | 11 OK | 11 - matches |
| `tools.test_setup_tui` / `intel` / `vswhere` / `memlock` / `buildlog` / `download` / `data_folder` | 25 / 14 / 10 / 9 / 6 / 2 / 14, all OK | all OK - matches |
| `tools.test_setup_dash` | 45 run, 3 FAILED | report says 4; the 3 are the `GraphModes` braille goldens - **verified pre-existing**: the same 3 fail at base `308e333ca` in a throwaway worktree under `scratch/` (removed after); the report's fourth (the maya-tabs `Start` test) passed at both HEAD and base this run - consistent with its documented flakiness |

## GPU / manager

- No GPU work here and none owed by the diff's code paths (the ledger is server-start logic; the generated configs are
  data; no engine code changed). The manager's list stands as the report's section 5: one start + short prompt + stop
  per generated config on the T4 box, and the ledger migration's real-data rehearsal (the `[saguaro] savings: ...
  folded into ...` line, the `*.migrated` renames, the Saved total surviving the move).
- The report's five open questions are honest and correctly scoped (the live diff needs access; DeepSeek's GSQ-RCO
  pins; the Inkling two-config naming; the ledger location - `var/` per install, flagged for the manager's call; the
  GLM Maya-L context default). None blocks the merge beyond MEDIUM 1.

## Bottom line

Both plan deliverables are real and mostly land cleanly: the ledger move implements every clause the plan names (one
state file per install in the install's own `var/`, model+quant keys, the start's migration from all three old places
with `fold_renamed`'s rule, the `*.migrated` keeps, the live-prices cache and switch, all four named tests), and the
env drop works across every converted writer with its QFN design citation verified. FIX-FIRST for one thing: the
compiled Mac Qwen4 writer (`saguaro.py:10791-10793`) was missed by the sweep and crashes the setup on the new
`--env KEY=` syntax on Mac's primary Qwen4 path - a one-line conversion plus one test, and the report's "every env
merge converted" sentence corrected with it. LOW 2 (the untested server call site and the report line that claims
otherwise) and the two nits should ride along; nothing else in the diff needs another look.