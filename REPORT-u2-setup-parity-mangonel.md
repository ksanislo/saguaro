# REPORT - U2: what the stock setup writes for mangonel's models vs the hand-made live configs

Branch `saguaro/q1-u2-setup-parity-mangonel`, base `308e333ca` (Saguaro 1.3.0-rc7). Two commits of product change
plus this report:

- `4f6b7fa99` - setup: `--env KEY=` (empty value) drops the key (the plan's env-removal step; cherry-pick of
  `ef4ab5a7d` resolved against 1.3.0).
- `b1f3206a0` - savings: one ledger per install, entries keyed by model + quant, with the start's migration
  (the plan's SUPERSEDES step).

No GPU was used; nothing outside the worktree was read, written or listed (the live configs at
`/opt/llm/saguaro/configs/` are therefore NOT diffed here - see Open questions 1 and 2 for what the manager owes).
The generated setup-side configs are under `scratch/u2-generated/` (git-ignored scratch; the generator is
`scratch/u2-generate.py`, re-runnable with
`TMPDIR=scratch/tmp /opt/llm/saguaro/.venv/bin/python scratch/u2-generate.py`). Their key content is summarised
per model below, so this report stands on its own.

mangonel's shape used throughout (the plan's header + `tools/test_setup_qfn.py`'s `LiveT4Parity` note):
4 x Tesla T4 (sm_75, compute-only, 15.0 GiB usable each), 2 x Xeon E5-2660 v2 (AVX1, no AVX2, 2 + 2 cores across
two sockets), 252 GB RAM. Every writer was called the way the setup's own steps call it, with the tests' patches
(`maya.ROOT` to a temp root, `mem_gb` (252, 240), `qfn_cpu_info` {sockets 2, cores 20}, `write_run_script`,
`S.UI`, `S.cpu_info` AVX1-only, stdout captured); contexts are the setup's own recommendations, computed with the
same pure functions the setup uses (`recommended_context`, `ds4_recommended_context`, `mm3_recommended_context`,
`qfn_fit.plan` / `ik2_fit.layout`'s `lay["context"]`).

## 1. Per-model table (setup side complete; live side only where a live copy is in the repo)

| model (mangonel's live config) | what the stock setup writes on this hardware | live vs setup |
|---|---|---|
| Qwen3.8-Flash-Next-UD-Q4_K_XL | `saguaro-qwen3.8-flash-next-ud-q4_k_xl.json`: 46 env keys, `--pool-workers 19`, `--max-context 262144`, `--vram-reserve-mib 512`, no `--resident-budget-gib`, YaRN 4x past 256K, `--kv int8`, `--kv-resident 32768`, `--spec 3`, MTP, vision | **equal bar the documented differences** (verified, below) |
| Qwen3.8-Flash-Next-Q8_0 | `saguaro-qwen3.8-flash-next-q8_0.json`: 6 shards, 45 env keys (its own per-quant rows), `--prefill-pipe 6144`, no `--prompt-cache`, same ctx/reserve/workers/YaRN | live copy not in the repo - diff owed (Q3); the per-quant rows came FROM the live Q8_0 ref (U6), so they should match |
| GLM-5.3-Flash-Maya-L-IQ3_S | `saguaro-l.json`: `--max-context 32768`, no `env` at all on CUDA, `--expert-cache auto`, `--prefill auto`, `--kv-streaming on`, shipped `data/expert-profile-glm.bin`, `--vram-reserve-mib 512`, sampling 1.0/0.95, effort max, gpu [0,1,2,3] | live copy not in the repo - diff owed (Q3); if the live config carries env, it is hand tuning the setup does not write (the class-env design is QFN's, measured from the two live QFN refs) |
| DeepSeek-V4.1 (live runs GSQ-RCO IQ2_XS per the CHANGELOG's 4 x T4 figures) | `saguaro-ds4.json` with the closest OFFERED quant `gguf-iq2_xxs` (UD-IQ2_XXS): `--tp 2` (the `min(2, gpus)` rule), `--max-context 262144` (`ds4_recommended_context(60, 252, ...)`), `--vision off`, `--reserve-mib 512`, env only `SAGUARO_DS4_SLOT_DIR` | the setup's table has NO GSQ-RCO quant for DeepSeek (`DS4_QUANTS`: gguf-q8/q4, the unsloth UD family, maya-xs/s/m, exl3, abliterated) - the exact live file cannot be produced without its pins (Q2) |
| MiniMax-M3.1-Flash-Maya-S | `saguaro-minimax-maya-s.json`: `--max-context 262144` (`mm3_recommended_context`), `--kv-streaming on`, `--dspark off` (until this PC's calibration), `--vision on`, `--reserve-gb 0.5`, shipped `data/expert-profile-mm3.bin`, no `--tp` (a GGUF pack layer-splits) | live copy not in the repo - diff owed (Q3); the CHANGELOG's 4 x T4 measurement (7.7 / 191 tok/s) is this quant on this box |
| Inkling-2-Mini *-gpu01 / *-gpu23 | BOTH pairs write the SAME file `saguaro-inkling-2-mini.json` (`ik2_config_path` keys a config on the GGUF file, not the card pair - `saguaro.py:11814`): `--gpus 2 --chunk 8192 --threads 8 --max-context 131072 --drafting auto`, env `SAGUARO_IK2_ROOM_MB=1024` (the T4 rule) + `SAGUARO_IK2_WARM` (shipped profile), `measured: true` | matches the committed sample `configs/Inkling-2-Mini-UD-Q4_K_XL.json` (gpu [2,3]) bar that sample's hand extras (`CUDA_DEVICE_ORDER`, `SAGUARO_IK2_STATS`, `SAGUARO_IK2_SLOT_DIR`) and the newer `--drafting auto`; the two-config split itself is hand naming (Q4) |

### UD-Q4_K_XL: the verified parity (the only model with a live copy in the repo)

`tools/test_setup_qfn.py`'s `LiveT4Parity` embeds the live config's env and args (copied from `ref/live-ud-q4.json`,
which is worktree-local and absent here). The generated config was diffed against those constants with the class's
own comparison rules:

- env == `LIVE_ENV` minus the two dead keys (`SAGUARO_BATCH_READS_OVERTAKE`, `SAGUARO_PARK_STAGING_MIB` - read
  nowhere in engine or server), with `SAGUARO_GDN_KEYHEAD=1` (the documented sm_75 opt-in; the ref's value is
  "<removed>");
- args equal bar the machine-free pairs and the four intended differences: `--max-context 262144` (the split's
  recommendation; live was raised by hand to 1048576), `--vram-reserve-mib 512` (the display rule - no display on a
  compute-only T4; live holds its setup-time 700), the paths/port/log/installer block (this machine's), and no
  `--resident-budget-gib` (252 GB: the page cache holds the experts);
- `--pool-workers 19` (2 x 10 physical cores minus the host's one - `qfn_fit`'s TOPOLOGY class).

So for UD-Q4 the setup side is complete: a fresh `--setup` on this hardware reproduces the live config's tuning,
and the only deltas are the four the class documents. `LiveT4Parity`'s own two tests pin this in CI (they run
against the embedded copy; the third, against `ref/live-ud-q4.json`, skips here because `ref/` is not in the repo).

### Q8_0's deltas from UD-Q4 are all per-quant rows of the measured class table

`tools/qfn_fit.py`: `T4_BF16_TC_SKIP` (UD-Q4 "none", Q8_0 "indexer,router,ssm", :87), `T4_SELECT_SM75`
(UD-Q4 only - "the live Q8_0 config carries no such key", :88), `SPLIT_ENV_QUANT` (UD-Q4
`SAGUARO_PARALLEL_LOAD_REGISTER=overlap`, Q8_0 `SAGUARO_BATCH_WRAP_SPILL=1` - "the Q8_0 box never ran
PARALLEL_LOAD_REGISTER ... live-ud-q4 caches prompts at 64 checkpoints, live-q8 runs the default", :124-128),
`QUANT_ARGS` (`--prompt-cache 64` UD-Q4 only, :129), `MEASURED_PREFILL_PIPE` (1536 vs 6144, :498). The generated
Q8_0 env/args differ from the generated UD-Q4 exactly on these rows (verified by diffing the two generated
configs). Both live QFN refs were ported into this table in U6, so the Q8_0 side should match its live config -
the manager's diff (Q3) is the confirmation.

### Hardware-appropriateness review (the plan's step 2, setup side)

- **T4 / sm_75:** QFN's class env is the T4 tuning itself (SM75_PERF/STACK/Q8G, ARGMAX_ROWS_SM70, SELECT_SM75 for
  UD-Q4, the split's piped-read env); Inkling's two-T4 layout is the measured one (`ik2_fit`'s T4 figures,
  `measured: true`); the other three engines take no card-class env from the setup (their T4 behaviour is the
  engine's own).
- **AVX1 (no AVX2):** `--pool-workers 19` and the NUMA keys (`SAGUARO_NUMA_PLACE=1`, `SAGUARO_NUMA_POOL=0`) are
  the multi-socket class QFN writes; the AVX1-only build path is the setup's ISA floor (`cpu_avx1_rows` /
  `note_no_avx2`, `--isa-floor auto`), not env - nothing to compare in a config. Inkling's `--threads 8` is the
  T4 layout's own.
- **4 GPUs 2+2:** QFN layer-splits across all four; DeepSeek's `--tp 2` is the `min(2, gpus)` rule (two equal
  GPUs per group); MiniMax's GGUF pack layer-splits (no `--tp` - that is EXL3's); Inkling splits per pair.
- **The display rule is consistent everywhere:** 512 MiB reserved on every compute-only T4 config (`--vram-reserve-mib 512`
  GLM/DS4/QFN, `--reserve-gb 0.5` MM3) - the same rule, each engine's own flag.

No setup writer needed a change: the generated output is already what this hardware's users should get. The gaps
are data (the missing GSQ pin, the two-config Inkling naming, the GLM context recommendation) and access (the live
diff) - listed under Open questions, not patched blind.

## 2. What changed in the product

### `4f6b7fa99` - setup: `--env KEY=` drops the key (the plan's env-removal step)

Cherry-pick of `ef4ab5a7d` (branch `saguaro/q1-u2-env-drop-old`) resolved against 1.3.0-rc7:

- `saguaro.py`: `ENV_DROP`, `parse_env` marking an empty value, `merge_env(*layers)`; every env merge converted -
  GLM (`write_config` + the calibration), ds4, ernie, mm3, qfn, qwen4 (the compiled path only), hy4, ik2 (incl.
  `set_up_ik2_metal`), ling, the four metal-family writers, and `main()`'s `--help`. (The fourth -
  `set_up_qwen4_compiled_metal`, Mac's primary Qwen4 path - was missed by the sweep and converted in the review
  round: its dict unpack leaked `parse_env`'s sentinel into `json.dumps`, so any `--env KEY=` there crashed the
  setup; pinned by `tools/test_setup_qwen4.py`'s `test_compiled_path_env_drop`.)
- Conflict resolutions: the incoming `write_config_qwen4` runtime-branch hunks were DROPPED (the runtime writer
  is gone in 1.3.0 - `0adeacc70`); `docs/SETUP.md` kept HEAD's `--allow CIDR[,CIDR]` and `--idle-unload SECONDS`
  rows and added the incoming `--env KEY=VALUE` row.
- The design is QFN's own, as the plan requires: `serve/qfn_engine.py`'s `configure_batch_telemetry_env` pops an
  explicitly-off key from the inherited environment, and the engine reads an empty value as unset
  (`engines/qfn/src/program/generate.cpp`'s `elastic_slots_mode`: `v[0] == 0` -> off).
- Tests: `tools/test_setup_qfn.py`'s `EnvDrop` (parse_env/merge_env units, a `write_config_qfn` drop, the
  no-drop merge unchanged).

### `b1f3206a0` - savings: one ledger per install (the plan's SUPERSEDES step)

The owner's split-ledger bug (mangonel's Qwen4 moved from a hand config in `configs/` to the setup's config at the
install root: the old total stayed in `configs/token-savings.json`, the new server started a fresh one) is fixed
by moving the ledger, as the plan directs:

- **One fixed state file per install:** `<install>/var/state/token-savings.json` (`serve/savings.py`'s `state_path`,
  `STATE_DIR = ("var", "state")`), shared by every config of the install. The location is the install's existing
  state layout: `install_state` (`saguaro.py:9363`) keeps each model's sessions and expert profile under
  `<install>/var/models/<name>`, and its own docstring says the model folder is shared by every install on one
  `--models-dir` while "its state is not" - so production and its beta (saguaro-beta) keep their own, as the plan's
  test requires. **QFN has no answer for a state file** (nothing in `engines/qfn` carries savings or a migration -
  grepped): per the plan's allowance this is invented, following the install's existing `var/` layout; the fold
  rule is `fold_renamed`'s, as the plan directs.
- **Entries keyed by model + quant** (`entry_key`: `"deepseek-v4.1-flash|UD-Q8_K_XL"`, the model alone without a
  quant) instead of the config's file name - a model set up twice keeps one total across renames and folders.
- **`ledger_path`** answers the state file (`SAGUARO_SAVINGS_PATH` and `"off"` as before); **`migrate(path, config,
  model, quant)`** runs at the start (wired in `serve/server.py` where the Ledger is built - the one shared server,
  every family, QFN's driver included): every `token-savings.json` in the old places (beside the running config,
  `configs/`, the install root - `old_places`) is folded in - entries re-keyed by model + quant (an entry naming no
  model is the running config's, as `fold_renamed`'s), counts summed per band and the earliest `since` kept via the
  extracted `_fold_into` (fold_renamed's own rule), the page's prices and a saved `live_prices` switch taken when
  the new file has none, the `openrouter-prices.json` cache moved beside the new file, and each old file renamed
  `*.migrated` (never folded twice).
- `_save` makes the state folder at the first save; `docs/USING.md` and `docs/SETTINGS.md` say the new location.

Tests (`serve/test_savings.py`, all four the plan names plus two more): `OneLedgerPerInstall` - a renamed config
keeps its totals; two configs share one ledger; migration from both old places (the same model in two sums, another
model's entry keeps its own key, the earliest `since` kept); a second install keeps its own; the live-prices cache
and the saved switch move and a second start is a no-op; `"off"` migrates nothing. `LedgerPath`: the default is the
state file; `entry_key`. The failed-save test's folder-that-cannot-be-made is a file now (`_save` makes folders -
the old fixture would have started succeeding).

## 3. Tests and results (one module at a time, no GPU)

Product-change modules:

- `serve.test_savings`: **49 OK** (was 42; -1 replaced default-path test, +2 `LedgerPath`, +6 `OneLedgerPerInstall`).
- `serve.test_server`: **222 OK** (it builds the Ledger directly - it does not cover the start's wiring; the review
  round's fix moved the wiring into `serve/savings.py`'s `open_ledger` and pinned it in `serve/test_savings.py`'s
  `OneLedgerPerInstall.test_the_starts_wiring_migrates_then_reads`).

Setup modules (step 1's cherry-pick, re-run after the ledger change touched nothing there):

- `tools.test_setup_qfn` 173 OK (1 skip - the `ref/live-ud-q4.json` check, `ref/` not in the repo), `qwen4` 86 OK,
  `ds4` 83 OK, `ik2` 69 OK, `mm3` 31 OK, `hy4` 35 OK, `amd` 37 OK, `server_settings` 11 OK, `tui` / `intel` /
  `vswhere` / `memlock` / `buildlog` / `download` all OK.
- `tools.test_setup_ling`: 37 with **1 pre-existing failure** - `Steps.test_model_step_checks_the_sha256`:
  `sha256_checked` (`saguaro.py:3552`) caches in `.maya-verified.json` keyed on size + mtime; this box is ZFS with
  coarse mtime ticks, so two same-size writes in one tick read as verified. Traced and A/B'd: modified `saguaro.py`
  10/20 failures vs base 13/20 - rate-identical, not from the cherry-pick. `REPORT-u5b-saguaro-data-rebase.md`
  already records the test as timing-sensitive.
- `tools.test_setup_dash`: 45 with **4 pre-existing failures** - the three `GraphModes` braille goldens
  (`test_the_dots_come_from_graphs_braille`, `test_the_tall_form_is_two_rows_of_eight_levels`,
  `test_the_two_forms_are_pinned`) and `Start.test_only_maya_s_tabs_and_starting_maya_before_it_runs`; the same
  set `REPORT-u5b-saguaro-data-rebase.md` documents.

## 4. The exact stock commands for mangonel

Models are already on disk under the models folder, so the setup finds them (no download); `--yes` skips the
questions, `--no-start` writes without starting (the plan's own invocation shape):

```sh
./saguaro.sh --setup --model qwen3.8-flash-next                      # Qwen3.8-Flash-Next UD-Q4_K_XL (its default quant)
./saguaro.sh --setup --model Qwen3.8-Flash-Next-Q8_0                 # Qwen3.8-Flash-Next Q8_0
./saguaro.sh --setup --model glm-maya-l                              # GLM-5.3-Flash Maya-L  -> saguaro-l.json
./saguaro.sh --setup --model DeepSeek-V4.1-Flash-1017 --ds4-quant gguf-iq2_xxs
                                                                     # the closest OFFERED quant to the live GSQ-RCO IQ2_XS (Q2)
./saguaro.sh --setup --model MiniMax-M3.1-Flash-Maya-S               # MiniMax-M3.1-Flash Maya-S
./saguaro.sh --setup --model Inkling-2-Mini-UD-Q4_K_XL --gpus 0,1    # Inkling, cards 0+1
./saguaro.sh --setup --model Inkling-2-Mini-UD-Q4_K_XL --gpus 2,3    # Inkling, cards 2+3 - SAME config name (Q4)
```

(`--model` ids verified against `Q.resolve`: `qwen3.8-flash-next` -> ud-q4_k_xl, `Qwen3.8-Flash-Next-Q8_0` ->
q8_0, `glm-maya-l` -> Maya-L, `MiniMax-M3.1-Flash-Maya-S` -> gguf-s, `Inkling-2-Mini-UD-Q4_K_XL` -> ud-q4_k_xl;
`--ds4-quant` accepts `gguf-iq2_xxs` - `saguaro.py:12938`.)

## 5. GPU tests owed (none were run here, by constraint)

This change touches no GPU code path (the ledger is server-start logic; the generated configs are data). What the
manager owes on the T4 box before swapping mangonel over:

- one start + a short prompt + a stop per generated config (the seven under `scratch/u2-generated/`), each against
  its real engine - the generated files are the evidence, the engines' behaviour on T4 is the run;
- with the ledger change: a start on an install that still has a beside-the-config `token-savings.json`, checking
  the one `[saguaro] savings: ... folded into ...` log line, the `*.migrated` renames, and the Saved line's total
  surviving the move (the migration's real-data rehearsal).

## 6. Open questions (the manager's calls)

1. **The live diff needs access.** `/opt/llm/saguaro/configs/*` is off-limits to this run (reading outside the
   worktree ends it), and no live copy of Q8_0, GLM Maya-L, DeepSeek, MiniMax or Inkling is in the repo. Diff each
   live config against `scratch/u2-generated/<model>/` (or paste the files here / grant a read) and confirm the
   setup side is what production should run. UD-Q4 is already verified in-repo (section 1).
2. **DeepSeek's "GSQ".** The restart note says GSQ; the CHANGELOG's 4 x T4 figures are "DeepSeek-V4.1 GSQ-RCO
   IQ2_XS 21.1 / 382". The setup's DeepSeek table has no GSQ-RCO quant - to produce the exact live file it needs
   its pins (repo, revision, sizes, sha256s) as a manifest entry (U8-style), or the file is imported by hand
   (`--gguf-dir` / the import-model path). Closest offered today: `gguf-iq2_xxs` (UD-IQ2_XXS), generated above.
3. **Inkling's two-config split.** The setup keys an Inkling config on the GGUF file (`ik2_config_path`,
   `saguaro.py:11814`) - one file, one config - so `*-gpu01` / `*-gpu23` cannot both come from a stock setup of the
   same GGUF. Options: keep those two hand-named (they match what the setup writes bar names), give card pair 0+1 a
   different GGUF (the one-T4 NVFP4-IQ3_XXS quant gets its own config name), or change the naming scheme (a design
   change beyond this plan's scope).
4. **The ledger's state-file location.** Chosen: `<install>/var/state/token-savings.json` - the install's own `var/`
   (per install, which is what the plan's saguaro-beta test needs). The plan's example wrote
   "<Saguaro-data>/state/" - if that means the shared/movable data folder (u5b), say so and it is a one-line change
   (`STATE_DIR` / `state_path`; the migration is location-agnostic). Per-install separation argues for `var/`.
5. **GLM Maya-L's context.** A fresh setup recommends 32768 for Maya-L (`recommended_context`: only Maya-XS carries
   its own recommended context). If mangonel's live Maya-L runs longer and that should be the default on a
   252 GB / 4 x T4 box, it is a `MODELS["Maya-L"]["context"]` data change - with the measurement that justifies it
   (`docs/PERF-LEDGER.md` and `AGENTS.md`, which the plan cites, do not exist in this tree).

## 7. Notes

- `scratch/basewt` (the A/B comparison worktree for the ling sha256 trace) was removed with `git worktree remove`.
- The generated configs, their stdout and the generator live under `scratch/` (git-ignored); this report carries
  their key content so nothing depends on the scratch surviving.
- Commits carry no attribution lines; `git add` named the changed files only.