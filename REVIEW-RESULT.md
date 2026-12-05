# U2 review result (round 2) - setup parity for mangonel's models + the env drop + the one-ledger move

Verdict: **MERGE-WITH-NITS** - the diff implements every clause the plan names, the previous round's four findings
(MEDIUM 1, LOW 2, NIT 3, NIT 4) are each fixed and pinned by a test, and everything below was verified by reading the
code, spot-checking the generated configs in `scratch/u2-generated/` and running the plan-named test modules (no GPU).
One robustness NIT remains (a hand-corrupted old ledger can crash a start instead of being skipped); nothing blocks.

Range reviewed: `git diff 308e333caa4199ce67945f00088e8877fac02c47..HEAD` (HEAD `509789673`), against
`PLAN-u2-setup-parity-mangonel.md` and `REPORT-u2-setup-parity-mangonel.md`. Nine commits: the two product commits
(`4f6b7fa99` `--env KEY=` drops the key, `b1f3206a0` one ledger per install), the report (`85a5fa6b3`), round 1's
review (`13daa146d`), the four fixes (`01b1293d4` MEDIUM 1, `9d3a9f3b1` LOW 2, `8cf40bf5b` NIT 3, `87936e899` NIT 4)
and the fix-report (`509789673`). This result replaces round 1's `REVIEW-RESULT.md` at the same path (the house
convention; round 1 remains in history at `13daa146d`).

## Findings

### NIT 1 - `migrate` trusts the old ledger's shape beyond `models`; a corrupted one crashes the start

`serve/savings.py:574` - `for mk, pv in (d.get("prices") or {}).items():` raises `AttributeError` when an old
`token-savings.json` carries `"prices"` as a list or string (the `or {}` guard only catches None/empty);
`serve/savings.py:578` - `d["since"] < doc["since"]` raises `TypeError` on a mixed str/float `since`. `open_ledger`
runs in `main()` before the server binds (`serve/server.py:11686`), so either aborts the start with a traceback
instead of folding what it can and skipping the rest. Reachable only from a hand-edited or truncated old ledger (the
tool always writes a dict and float `since`; `fold_renamed`'s own `since` comparison, `serve/savings.py:483`, has the
same pre-existing pattern), and the counts are never lost - the old file is kept as `*.migrated` only after the fold
succeeds, so a crash leaves the file untouched and the start retryable. A one-line `isinstance(d.get("prices"), dict)`
guard (and the same for `since`) would make the migration total-safe; not blocking.

### Observation (not a finding against the diff) - the two pre-existing test-failure sets, re-verified

- `tools.test_setup_ling` `Steps.test_model_step_checks_the_sha256` (tools/test_setup_ling.py:308): fails on this box
  as documented (the `.maya-verified.json` size+mtime cache vs ZFS's coarse mtime ticks). My own A/B of the single
  test in a throwaway `scratch/basewt` worktree (removed after): base `308e333ca` 7/10 failures, HEAD 9/10 - both
  fail, the diff touches neither `sha256_checked` (saguaro.py:3552) nor the model step; `REPORT-u5b` already records
  it as timing-sensitive.
- `tools.test_setup_dash`: 45 ran, 4 failed - the three `GraphModes` braille goldens and
  `Start.test_only_maya_s_tabs_and_starting_maya_before_it_runs`. All four fail identically at base `308e333ca` in the
  same throwaway worktree: pre-existing, as the report and `REPORT-u5b` document.

## Verified clean (with file:line)

**Env drop (`4f6b7fa99` + `01b1293d4`).** The sentinel `ENV_DROP` (saguaro.py:4515) is marked by `parse_env` on an
empty value (saguaro.py:4526) and never escapes: `merge_env` (saguaro.py:4530-4540) resolves drops left to right and
returns a plain dict. All 15 `parse_env` sites go through `merge_env` or resolve immediately - write_config's own
layer (saguaro.py:4651, resolved at :4695), its calibration path (:4767), ds4 (:7839), ernie (:8189), mm3 (:8728),
qfn (:9669), qwen4 compiled (:10266), qwen4 metal (:10649), qwen4 compiled-metal (:10794 - round 1's MEDIUM 1, now
converted, layers in the same order, and the `ok()` line reads `env.get('SAGUARO_METAL_ARENA_GB')` at :10797 like the
sibling metal writer), qfn metal (:10989), hy4 (:11357), ik2 (:11923), ik2 metal (:12170), ling (:12467).
Feature-OFF byte-identity: `merge_env` preserves layer order and insertion order exactly as the dict unpacks it
replaces, so the written config is unchanged when no empty value is given; pinned by `EnvDrop`'s no-drop test
(tools/test_setup_qfn.py) and `test_compiled_path_env_drop`'s second half (tools/test_setup_qwen4.py:1206-1211). The
GLM calibration rewrite (old `tuned.update(env)` -> `merge_env(tuned, parse_env(a.env))`, saguaro.py:4767) is
equivalent: `CAL.apply`'s KEYS (tools/calibrate_glm.py:85 - `SAGUARO_GLM_PCIE_SHARE`, `SAGUARO_GLM_CPU_LANE`,
`SAGUARO_GLM_READ_CHUNKS`) are disjoint from the hip_env keys the old line re-applied (`SAGUARO_GLM_RESERVE_MB`,
`SAGUARO_GLM_RAM_HEADROOM_GB`, `SAGUARO_VRAM_RESERVE_SETUP_MB` (saguaro.py:1272), `SAGUARO_GLM_SPLIT`,
`SAGUARO_GLM_PARALLEL_LOAD`, `SAGUARO_GLM_PREFILL_SUB`/`_MB`, `SAGUARO_HIPBLASLT_TUNING`), so the re-application was
a no-op on the overlap and a pure `--env` application on the rest. The QFN design citations check out:
`configure_batch_telemetry_env` pops an explicitly-off key (serve/qfn_engine.py:685-691) and the engine reads an
empty value as unset (`elastic_slots_mode`, engines/qfn/src/program/generate.cpp:234-237: `v[0] == '\0'` -> off).
`--help` (saguaro.py:13013-13016) and docs/SETUP.md:319 say the drop, as the plan requires.

**One ledger per install (`b1f3206a0` + `9d3a9f3b1` + `8cf40bf5b` + `87936e899`).** Every clause of the plan's
SUPERSEDES step is implemented: ONE fixed state file per install at `<install>/var/state/token-savings.json`
(`state_path`/`STATE_DIR`, serve/savings.py:50-58 - the install's own `var/` layout, `install_state`'s docstring
(saguaro.py:9362-9366) confirming per-install separation, so production and its beta keep their own); entries keyed
by model + quant (`entry_key`, serve/savings.py:72-79 - `quant_label`'s figures carry no `|`, serve/models.py:1010-1021);
`ledger_path` answers the state file with `SAGUARO_SAVINGS_PATH` and `"off"` as before (serve/savings.py:61-69);
`migrate` (serve/savings.py:536-594) folds every old place (`old_places`: beside the running config, `configs/`, the
install root, the state file itself and repeats excluded, :508-522) with `fold_renamed`'s own rule via the extracted
`_fold_into` (:480-489, `fold_renamed` now shares it at :502), re-keys entries by `entry_key` (an entry naming no
model is the running config's, as `fold_renamed` does, :567-568), takes the page's prices and a saved `live_prices`
switch when the new file has none (:573-577), moves the `openrouter-prices.json` cache beside the new file and keeps
a colliding one as `*.migrated` (:578-585 + `_archive`, :524-533 - NIT 3), renames each old ledger through `_archive`
so an existing archive survives with a numbered suffix (:586 - NIT 4), and never folds twice (the rename removes the
source). `"off"` migrates nothing (:545-546). The start's wiring is now `savings.open_ledger`
(serve/savings.py:599-609 - `ledger_path` -> `migrate` -> `Ledger(entry_key(...))` with `live_enabled(cfg_value,
saved=saved_live(led))`, migrate before the Ledger and before `saved_live` so the moved cache and switch are what the
start reads), called from `serve/server.py:11682-11687` before the `finish_delete` thread starts (:11689), and pinned
by `OneLedgerPerInstall.test_the_starts_wiring_migrates_then_reads` (round 1's LOW 2). The plan's four named tests all
exist and pass (`OneLedgerPerInstall`: renamed config keeps its totals; two configs share one ledger; migration from
both old places with the same model summing and another keeping its key; a second install keeps its own), plus the
off/cache-move/collision/archive-survives extras. `_save` makes the state folder at the first save
(serve/savings.py:774), and the failed-save fixture is a file now so the test still fails.

**Locks, threads, stdout.** The Ledger's one non-reentrant lock (serve/savings.py:646): `add` (:762), `set_price`
(:692), `set_live` (:716), `summary` (:787), `report` (:798) and `reset` (:830) each acquire it once and call the
lock-free `_save` (:770) - no nested acquire anywhere. `PriceBook` has its own lock (serve/savings.py:356) and
`report` calls `book.refresh()` outside the Ledger's lock (:797); PriceBook never takes the Ledger's lock, so no
cross-nesting (pre-existing pattern, unchanged). `migrate` runs on the main thread inside `open_ledger` before the
Ledger exists and before any server thread, and its prints carry `flush=True` (serve/savings.py:584, :671) - no
interleaving with the server's own stdout.

**Generated files.** `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and `tools/saguaro/extract_qfn_engine.py`
are absent from the diff - nothing to re-extract: `engines/qfn/serve/server.py` carries no savings/Ledger code
(grepped), the generator extracts `serve/qfn_engine.py` FROM it (tools/saguaro/extract_qfn_engine.py:9), and the
ledger wiring lives only in the main server's own source (`serve/server.py`, which is not generated).

**Tests really exercise the change.** `EnvDrop` drives `write_config_qfn` with real drops (the layout's GENERIC key
and the config-before's own key) and asserts no sentinel in the written env; `test_compiled_path_env_drop` drives
`set_up_qwen4_metal`'s compiled dispatch with `cli_env` (the arena key the setup's own layer carries, a keep key, a
nowhere key) and checks both the drop and the no-drop merge; `OneLedgerPerInstall` drives `migrate`/`open_ledger`/
`Ledger` against real files in temp dirs, including the start's wiring itself. `serve/test_server`'s two direct
Ledger constructions (serve/test_server.py:2076, :2108) are unchanged and still pass - they do not cover the wiring,
and the report now says so (REPORT:145-147).

**No paths outside the repo, no secrets.** The product diff contains no absolute path outside the install (the
`/opt/llm/saguaro/configs` mentions are the report's prose declaring it unread, and the plan's own header) and no
key-like strings (grepped). The throwaway A/B worktree was `scratch/basewt`, created and removed inside this
worktree (`git worktree remove`).

**Commit hygiene.** No Co-Authored-By / Claude-Session / Assisted-by / Signed-off lines in any of the nine commits
(grepped); each commit stages only its own named files (per-commit `--stat` checked).

**The report's data claims, spot-checked against `scratch/u2-generated/`.** Qwen4 UD-Q4: 46 env keys, `--pool-workers
19`, `--max-context 262144`, `--vram-reserve-mib 512`, no `--resident-budget-gib`. Q8_0: 45 env keys, `--prefill-pipe
6144`, no `--prompt-cache`. DeepSeek: `--tp 2`, `--max-context 262144`, `--vision off`, `--reserve-mib 512`, env only
`SAGUARO_DS4_SLOT_DIR`. MiniMax Maya-S: `--max-context 262144`, `--kv-streaming on`, `--dspark off`, `--vision on`,
`--reserve-gb 0.5`, no `--tp`. Inkling: BOTH pairs write the same `saguaro-inkling-2-mini.json` with `--gpus 2
--chunk 8192 --threads 8 --max-context 131072 --drafting auto`, `SAGUARO_IK2_ROOM_MB=1024`, `SAGUARO_IK2_WARM`,
`installer.measured` true. GLM Maya-L: `--max-context 32768`, no `env`, gpu [0,1,2,3]. Section 4's `--model` ids all
resolve via `maya_quants.resolve` (`qwen3.8-flash-next` -> ud-q4_k_xl, `Qwen3.8-Flash-Next-Q8_0` -> q8_0, `glm-maya-l`
-> Maya-L, `MiniMax-M3.1-Flash-Maya-S` -> gguf-s, `Inkling-2-Mini-UD-Q4_K_XL` -> ud-q4_k_xl) and `--ds4-quant`
accepts `gguf-iq2_xxs` (in `saguaro.DS4_QUANTS`, saguaro.py:12938-12939); the table's "no GSQ-RCO quant" claim holds
(DS4_QUANTS carries no GSQ entry).

## Tests run (one module at a time, `TMPDIR=scratch/tmp`, no GPU)

- `serve.test_savings`: 52 OK. `serve.test_server`: 222 OK.
- `tools.test_setup_qfn`: 173 OK (1 skip - the `ref/live-ud-q4.json` check, `ref/` not in the repo).
  `tools.test_setup_qwen4`: 87 OK. `tools.test_setup_ds4`: 83 OK. `tools.test_setup_ik2`: 69 OK.
  `tools.test_setup_mm3`: 31 OK. `tools.test_setup_hy4`: 35 OK. `tools.test_setup_amd`: 37 OK.
  `tools.test_setup_server_settings`: 11 OK. `tools.test_setup_tui` / `intel` / `vswhere` / `memlock` / `buildlog` /
  `download` / `data_folder`: all OK.
- `tools.test_setup_ling`: 37, 1 failure - the pre-existing sha256/ZFS flake (see Observation; A/B'd at base).
- `tools.test_setup_dash`: 45, 4 failures - all four verified pre-existing at base `308e333ca` (see Observation).

Every count matches the report's section 3 (savings 52 after the three fix commits, server 222, qfn 173+1 skip,
qwen4 87 after MEDIUM 1's test, ds4 83, ik2 69, mm3 31, hy4 35, amd 37, server_settings 11, ling 37+1 flake,
dash 45+4).

## GPU tests owed (none were run here, by constraint; this diff touches no GPU code path)

The manager's card list stands as the report's section 5, unchanged:

- one start + a short prompt + a stop per generated config (the seven under `scratch/u2-generated/`), each against
  its real engine on the T4 box;
- the ledger migration rehearsal: a start on an install that still has a beside-the-config `token-savings.json`,
  checking the one `[saguaro] savings: ... folded into ...` log line, the `*.migrated` renames, and the Saved line's
  total surviving the move.

No engine build, no CUDA/HIP binary and no `nvidia-smi` load were run here.

## Open questions

The report's five (section 6) stand as the manager's calls - the live diff's access, DeepSeek's GSQ pins, Inkling's
two-config split, the ledger's state-file location (`var/` per install vs a shared data folder), GLM Maya-L's context
default. None blocks the merge; NIT 1 above is the only new item and it is a hardening suggestion, not a defect in
the paths the tool writes.