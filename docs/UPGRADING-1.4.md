# Upgrading to 1.4 from 1.3.x

The long form of the upgrade list: what `./saguaro.sh --update` does to your install and your configs, every old
name and its new one, and how to roll back. The short form is the "Upgrading from 1.3.x" part of the
[1.4.0 changelog entry](../CHANGELOG.md). Read it beside
[SETTINGS-1.4.md](SETTINGS-1.4.md) (where to set what), [SETTINGS-TOML.md](SETTINGS-TOML.md) (the settings user
page) and [SETTINGS.md](SETTINGS.md) (every setting and every `SAGUARO_*` switch, generated).

Roll back at any point with:

```
./saguaro.sh --update --ref v1.3.13
```

The update moves the checkout to the ref, rebuilds the engines and migrates the configs; it never starts a server
(the supervisor restarts it), so restart the install after the update and it runs from the 1.3.13 code. The migrated
configs stay as the update left them, their `.bak` copies beside them to restore from. What a rollback costs: the
saved conversations - [Saved conversations](#saved-conversations), below.

## Saved conversations

Back up the session folder before you update. The saved conversations live in the install's session folder
(`var/models/<model>/sessions`, `--session-dir`), and a rollback to 1.3.x can leave it without them:

- **A config identity change keeps the saves that no longer match aside, not deleted.** Every save is bound to the
  model and config that wrote it. When a 1.4.0 start's identity differs - dropping `--mtp`, changing the model or
  the config, an older 1.4 build - those saves move to `<session-dir>/foreign/<identity>/` (a rename, no copy; one
  line: "N saved conversations kept aside (identity changed: ...)"), and a later start with that identity again
  moves them back and restores from them. The kept-aside area is capped by age (14 days by default) and size (the
  folder's own cap by default), oldest first ([USING.md](USING.md#saved-conversations)).
- **The Metal position fix retires the Mac's older saves.** Saves from a Mac build without the fix hold the wrong
  token positions (reply tokens were at the wrong positions with `--vision` and parallel chats, wrong since 1.3.4), so
  1.4.0 leaves them where they are - not continued, not restored, not moved to `foreign/`, not counted toward the
  folder's cap, one start line names them; the folder is safe to clear by hand (its newer saves go too). CUDA, HIP and
  their saved conversations are unchanged.
- **A rollback to 1.3.x costs the saves that do not match its identity.** 1.3.x removes at its next start the saves
  it cannot match - on the Mac that is every save 1.4.0 wrote (the position fix's epoch is part of 1.4.0's
  identity); 1.3.x has no kept-aside area, so it removes any save of another identity and never looks in
  `foreign/`. This is why the session folder's backup comes first.

## What the update does

`./saguaro.sh --update [--ref TAG|BRANCH|COMMIT]` moves the checkout to the ref (default: the latest release
tag), rebuilds the engines of every installed config whose source changed - a build that fails leaves the engine
from before in place - and migrates every installed 1.3.x model config before it reports success. The config
migrations are idempotent, keep the old copy beside the file, and verify the rewrite by parsing both files:

1. **Old setting names** (`tools/migrate_env_names.py`): an `"env"` key without the `SAGUARO_` prefix whose
   `SAGUARO_<key>` form the engines read is renamed, value unchanged (the old copy:
   `<file>.bak-<date>-pre-env-names`). The `DS4_*` / `HY4_*` keys go to `SAGUARO_DS4_*` / `SAGUARO_HY4_*` the
   same way. A config the start has not rewritten yet gets one loud start line per such config naming the tool:
   "[saguaro] config ...: N settings use old names the engine ignores: ...". Keys of neither kind (`CUDA_*`,
   `HIP_*`, `OMP_*`, ...) and the old `MAYA_*` / `STRATA_*` names stay word for word.
2. **Qwen4's draft floor** (old setups' configs): `--spec-min-p` moves 0.7 -> 0.5, measured +3.7 % with a third
   fewer wasted drafts; the old copy is kept beside it.
3. **Turbo's declaration** (`tools/turbo_registry.py`'s `migrate_turbo_config`): a model with a live Turbo level
   (the sidecar beside the config) gets `settings.turbo = {available: true, level: {...}}` written into its
   config - the config's own level where it names one. A config that already says whether Turbo is available is
   never touched again; a model with no live Turbo level is left alone. The 1.3.x page button's `"turbo"` note
   (the settings snapshot the button writes, `turbo_disable` reads it to undo) is kept untouched.
4. **The live-config migration** (`tools/migrate_live_config.py`, 1.4 P6 item 10), per `"env"` key:
   - a switch the tuning table already gives (its name is a `tuning/*.toml` row's value) is **dropped** when its
     value equals the row's default - safe because the engines inject the compiled tables themselves
     (`setenv(..., 0)`, the user's setting wins whatever it is), so the key changes nothing when it goes;
   - a switch whose value **differs** from the row's default is **kept and reported** - it is an override of a
     tested default, the operator's call;
   - an **unknown** switch is **kept and reported** - nothing is deleted on a guess;
   - a name several rows give different defaults is ambiguous: kept and reported, never dropped.

   The old copy: `<config>.bak-<date>-pre-live-config`. The four production hosts' configs and the migration's
   expected output are pinned as fixtures (`tests/fixtures/live_configs/`); the gate check is
   `tools/check_production_configs.py`.

Before the update reports success, every config's just-built engine answers the new release's planner on its
config (CTX-8 / D-033):

- **valid** - as before;
- **invalid at a terminal** (a card cannot hold its share) - show the shortfall and offer (1) write the suggested
  valid context (the config from before is kept beside it), (2) keep the config as it is - it loads, the
  over-allocated part flagged - or (3) cancel and stay;
- **invalid, unattended** (`--yes`, supervised, no tty) - stop without asking, with the checkout, the engines and
  the stamps from before back in place, the block noted for `/health` and the exit code non-zero;
- **over-allocated** (every card holds its share, the full context is short of host RAM) - warn with the numbers
  (what is short, and the context the machine holds) and go on: reported, never refused (D-041).

Nothing is silently shrunk; the service is never left down.

## Renamed: old flags and config keys -> settings.toml keys

Every row below is a `replaces` entry in `config/settings.toml` (41 keys, generated from the schema). The old
form keeps working, and a start that uses it prints **one line naming the settings key that replaces it**. The
schema is the reference; your values go in your model config's `"settings"` block; a request's own sampling
fields win over the config's defaults. Check a config before a start:

```
python3 tools/settings_schema.py <config.json>
```

It prints every unknown key, type error and range error with the key's path and its rule id, and exits 0 when
the config is clean.

| Old flag / config key | 1.4 settings key |
|---|---|
| `--context` | `max_context` |
| `--parallel`, `parallel` | `parallel` |
| `--gpu`, `--gpus`, `gpu` | `gpus` |
| `--backend`, `backend` | `backend` |
| `layer_split` | `layer_split` |
| `user_args` | `user_args` |
| `--draft` | `drafter` |
| `--drafting`, `--no-speed-calibration`, `drafting` | `drafting` |
| `mtp` | `mtp` |
| `--no-vision`, `--vision-gpu`, `vision`, `vision_off` | `vision` |
| `--session-saves` | `session_saves` |
| `--idle-unload`, `idle_unload_s` | `idle_unload_s` |
| `--slot-save-path`, `slot_save_path` | `slot_save_path` |
| `--ram-budget-gib` | `ram_budget_gib` |
| `--vram-reserve-mib` | `vram_reserve_mib` |
| `vram_elastic` | `vram_elastic` |
| `--mmap-experts` | `mmap_experts` |
| `--host`, `host` | `host` |
| `--port`, `port` | `port` |
| `--allow`, `allow` | `allow` |
| `--api-key`, `api_key` | `api_key` |
| `cors_origins` | `cors_origins` |
| `open_browser` | `open_browser` |
| `--tokenizer`, `tokenizer` | `tokenizer` |
| `--exit-on-fail` | `exit_on_fail` |
| `--mcp-config`, `mcp_servers`, `mcpServers` | `mcp_servers` |
| `mcp` | `mcp` |
| `model_management` | `model_management` |
| `load_by_name` | `load_by_name` |
| `--pin-model`, `pin_model` | `pin_model` |
| `--fit-max-tokens`, `fit_max_tokens` | `fit_max_tokens` |
| `loop_guard` | `loop_guard` |
| `priority` | `priority` |
| `priority_idle_s` | `priority_idle_s` |
| `turn_log` | `turn_log` |
| `sampling` | `sampling` |
| `reasoning_effort` | `reasoning_effort` |
| `thinking_budget`, `reasoning_budget_tokens` | `thinking_budget` |
| `aliases` | `aliases` |
| `live_prices` | `live_prices` |
| `no_peer` | `no_peer` |

Nothing was removed: every old form keeps working, and the line above is the only thing a start adds.

## Gone: 1.3.11's environment switches (now settings keys)

The 18 environment switches 1.3.11 added (the spec-pipe and P40 families) are gone in 1.4 - the env ban (rule
CFG-2): the env switch no longer works, and the settings key below carries the value in your config's
`"settings"` block instead. A config still carrying one is kept by the live-config migration (an unknown switch,
kept and reported) and ignored by the engine. The defaults and ranges are in [SETTINGS.md](SETTINGS.md)'s table.

| Old env name (gone) | 1.4 settings key |
|---|---|
| `SAGUARO_SPEC_PIPE` | `spec_pipe` |
| `SAGUARO_SPEC_PIPE_ROWS` | `spec_pipe_rows` |
| `SAGUARO_SPEC_PIPE_ROWS_LO` | `spec_pipe_rows_lo` |
| `SAGUARO_SPEC_PIPE_GATE` | `spec_pipe_gate` |
| `SAGUARO_SPEC_PIPE_GATE_LO` | `spec_pipe_gate_lo` |
| `SAGUARO_SPEC_PIPE_ADAPT` | `spec_pipe_adapt` |
| `SAGUARO_SPEC_PIPE_COPY` | `spec_pipe_copy` |
| `SAGUARO_SPEC_PIPE_COPY_ROWS` | `spec_pipe_copy_rows` |
| `SAGUARO_SPEC_PIPE_CHAIN` | `spec_pipe_chain` |
| `SAGUARO_HC_P40` | `hc_p40` (`"auto"` / `"on"` / `"off"`) |
| `SAGUARO_QKV_PACKED` | `qkv_packed` (`"auto"` / `"on"` / `"off"`) |
| `SAGUARO_P40_SHGATE` | `p40_shgate` |
| `SAGUARO_ATTN_P40` | `attn_p40` |
| `SAGUARO_P40_EXPERT` | `p40_expert` |
| `SAGUARO_ROUTER_P40` | `router_p40` (0 off, 8 eight warps, 16 the default) |
| `SAGUARO_ROUTER_P40_DRY` | `router_p40_dry` |
| `SAGUARO_SCORES_P40` | `scores_p40` |
| `SAGUARO_TOPK_P40` | `topk_p40` |

The two pre-ban names that were never part of the conversions stay environment variables, unchanged:
`SAGUARO_NO_LARGEPAGES` and `SAGUARO_DENSE_F32` (allowlisted at their engine sites).

## Moved: 1.3.12/1.3.13's environment switches (old names still accepted)

Six more switches became settings keys in 1.3.12/1.3.13, and their old env names **keep working** through the
engine's old-form shim (`engines/qfn/include/strata/core/settings_file.hpp`'s `legacy_env_settings`): a name the
settings block does not set takes the switch with 1.3's own parse, and one stderr line names every name that took
effect; a name the block also names is noted as ignored. Move to the settings key at your leisure.

| Old env name (still accepted) | 1.4 settings key |
|---|---|
| `SAGUARO_DIRTY_CAP_MB` | `dirty_cap_mb` |
| `SAGUARO_QSA_BESIDE` | `qsa_beside` |
| `SAGUARO_GDN_P40` | `gdn_p40` |
| `SAGUARO_PREFILL_MMQ_SKIP` | `prefill_mmq_skip` |
| `SAGUARO_SM61_DENSE_MMQ` | `sm61_dense_mmq` |
| `SAGUARO_SM61_DENSE_MMQ_SKIP` | `sm61_dense_mmq_skip` |

## Deleted: 13 setting names (the P6 classification's delete classes)

1.4 deletes 13 `SAGUARO_*` names. Four changed behaviour: each is pinned to what the code already did by
default, so a user who never set the name sees no change. Nine were read nowhere: their doc rows go, and nothing
else changes. A config's `"env"` or the shell still carrying a deleted name gets one start line naming it
("[saguaro] NOTE: SAGUARO_X is no longer read: ...") instead of the setting going silently nowhere.

| Deleted name (gone) | What it is pinned to |
|---|---|
| `SAGUARO_GLM_KDA_GRAPH` | GLM-5.3-Flash's decode graphs, the compiled default: on in NVIDIA builds unless `SAGUARO_GLM_DEFER_CPU` is set, off in AMD/HIP builds. The live GLM profile's `=0` is not read any more, so its graphs turn ON: measured flat on T4 (14.8-16.5 tok/s both arms, the same logits bit for bit) |
| `SAGUARO_GLM_CPU_PIN` | the CPU lane's pinning, the auto behaviour only: on Linux hosts with two NUMA nodes or more, left to the OS otherwise; the fewer-than-4-free-cores guard stays |
| `SAGUARO_GLM_MULTI_BOUNDARY` | the multi-conversation tier-boundary cadence, pinned to the literal 32 - identical to today's default; users who set it lose the knob |
| `SAGUARO_SM75_Q8G_ROWS` | the Turing Q8G kernel's rows per warp, the literal 2 (the tests' and benchmarks' force path stays) |
| `SAGUARO_ALLOWED_HOSTS` | read nowhere; the server reads no `"allowed_hosts"` key either |
| `SAGUARO_DROP_CACHE_ON_EXIT` | read nowhere; the start's cache hint names the `drop_caches` command |
| `SAGUARO_KEEP_EMPTY_TURNS` | read nowhere; an empty completed assistant turn is dropped from the next prompt |
| `SAGUARO_NO_PRESET` | read nowhere; the start applies the active saved tuning |
| `SAGUARO_OFFLINE` | read nowhere; the offline policy is the env's offline group and the URL check, not this name |
| `SAGUARO_OWNER_ATTEST_KEY` | read nowhere; no launch-attestation key env surface exists |
| `SAGUARO_REPLICA_START` | read nowhere; the config's `"replicas"` engines start together |
| `SAGUARO_REPLY_REUSE` | read nowhere; no reply-reuse env surface exists |
| `SAGUARO_TELEMETRY_KEY` | read nowhere; the server reads no `"telemetry_read_key"` either |

(`SAGUARO_GLM_CPU_PIN_1S` and `SAGUARO_GLM_MULTI_BOUNDARY_READ` are different names and stay.)

## Withdrawn: force_config

`force_config` - the way past the planner's check - is withdrawn (D-041): over-allocation is reported, never
forced. It was in the schema of 1.4.0-beta.2 and beta.3 and gone before beta.4; it is not in the 1.4.0 schema.
A config still naming it is not refused: the engine's reader warns once at load and the key is ignored, its
value not even read.

## The env ban (rule CFG-2)

No setting comes from a `SAGUARO_*` environment variable any more: every `config/settings.toml` entry says
`env = false`, and a new setting goes to the schema, never to env. The `SAGUARO_*` names the engines still read
are the older layer - their reads that predate the ban are allowlisted in `config/env_reads_allow.txt`
(generated by `tools/check_env_ban.py --write`); a new env read fails the lint. The complete table of every
`SAGUARO_*` switch - default, units, the machine it was measured on - is in [SETTINGS.md](SETTINGS.md).

## Build folders

`--update` and `--setup` migrate a build folder configured with another generator (`build-hip/`, `build/`,
`build-metal/`, `build-sycl/` with the Unix Makefiles or Visual Studio generator) to Ninja: the folder is moved
aside whole, configured fresh with Ninja, every target that lived in it is rebuilt, and the folder from before is
deleted only once all of them built - put back if one did not, so the update's rollback keeps working and a
running server's engine keeps its file (BLD-1).

---

Back to the [README](../README.md) and the [1.4.0 changelog entry](../CHANGELOG.md).