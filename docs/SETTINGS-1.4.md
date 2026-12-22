# Settings in 1.4: where to set what

This page is the 1.4 guide to Saguaro's two configuration layers: the user settings schema
(`config/settings.toml`) and the compiled tuning tables (`tuning/*.toml`). It tells you where each kind of
value lives, how an untested card gets its defaults, what the calibrate driver measures and writes, what the
start line says about the tuning row in use, and where every 1.3.x switch you may have set has gone.

Read it beside three other pages:

- [SETTINGS.md](SETTINGS.md) - the complete generated reference: every setting and every `SAGUARO_*` switch,
  with its type, default, range and the old flag or key it replaces.
- [SETTINGS-TOML.md](SETTINGS-TOML.md) - the short user page for `config/settings.toml` (where the file lives,
  the settings people change most, the over-allocation WARNING).
- [TUNING.md](TUNING.md) - the path through the tuning switches on your machine, in the order to try them.

Back to the [README](../README.md).

---

## a. What you set where

Three places take a value, and they resolve in a fixed order. The rule of thumb: **the schema is the reference,
your model config is your values, and a request's own fields win over both.**

| Layer | File | What it is | You edit it? |
|---|---|---|---|
| The schema | `config/settings.toml` | The reference: one `[settings.name]` entry per setting, with its type, default, range and a one-line doc. | No. It ships with Saguaro; it is the reference, not your run config. |
| Your values | your model config JSON (`saguaro-<model>.json`, beside `saguaro.py`) | The `"settings"` block holds the values you chose. The setup writes these; the Models page edits the same files. | Yes - this is where your values live. |
| A request | the request body | A request's own sampling fields (`temperature`, `top_p`, ...) always win over the config's `sampling` defaults. | Per request, by your client. |

The precedence, highest first:

1. A request's own sampling fields.
2. Your config's `"settings"` block (a table merges over its fields' defaults).
3. The schema's default for every key you leave out.

The old command-line flags and old config keys keep working. `--port`, `--gpu`, `--context` and the old config
keys `gpu`, `port`, `sampling` behave exactly as before; a start that uses an old form prints **one line naming
the settings key that replaces it** (see section d). A new setting goes to the schema, never to the environment
(rule CFG-2): every entry in `settings.toml` says `env = false`, and no setting there comes from a `SAGUARO_*`
environment variable.

`force_config` is withdrawn (D-041, [UPGRADING-1.4.md](UPGRADING-1.4.md)): a config naming it loads, the key ignored.

### Checking a config before a start

The schema's contract is that an unknown or invalid key in your `"settings"` block stops the load and names the
key and the rule it serves (rule CFG-1, error ERR-12). You can check a config yourself before a start:

```
python3 tools/settings_schema.py <config.json>
```

It prints every problem with the key's path and its rule id, and exits 0 when the config is clean.

---

## b. Capability classes, and how an untested card gets its defaults

Hardware that Saguaro has never measured still gets sensible defaults, because tuning is organised as a tree of
**capability classes** (rule CFG-5), not as a list of cards we happen to own.

### The class tree

`tuning/*.toml` (one file per engine family: `ds4`, `glm`, `hy4`, `ik2`, `ling`, `mm3`, `qfn`) carries the
class tree. Each `[[class]]` entry has:

- `id` - the class name (below).
- `match` - the hardware it matches (an NVIDIA `sm_*`, an AMD `gfx*`, an Apple `M*`, or a CPU feature).
- `tuning_parent` - the class it inherits **tuning values** from. A root's parent is the backend generic.
- `arch_specific` - `true` for the `a` classes whose arch-specific (`a`) kernels run only on their exact class.
- `tuning_cut` - tuning fields this class does **not** take from its parent (CFG-5's own example: `nv.c61`
  cuts `fp16`, because sm_61 runs FP16 at 1/64 rate).
- `[class.capabilities]` - the twelve capabilities, **declared per class and never inherited**.

The twelve capabilities, declared per class:

`dp4a`, `mma_f16`, `mma_i8`, `bf16`, `cp_async`, `fp8`, `wgmma_sm90a`, `tcgen05_sm100a`, `wmma_gfx11`,
`wmma_gfx12`, `mfma`, `simdgroup_mm`.

Because they are declared and never inherited, a class says exactly what its hardware can do; a value is never
silently inherited from a class that cannot use it.

### The classes

The tree is the hardware lineages. A root's parent is the backend generic (the resolve order ends there):

- **NVIDIA** (linear): `nv.c60` (sm_60) <- `nv.c61` (sm_61/62) <- `nv.c70` (sm_70/72) <- `nv.c75` (sm_75)
  <- `nv.c80` (sm_80/86/87) <- `nv.c89` (sm_89) <- `nv.c90a` (sm_90a, `arch_specific`)
  <- `nv.c100a` (sm_100a/103a, `arch_specific`) <- `nv.c120` (sm_120/121).
- **AMD**: `amd.gcn5` (gfx900/906) and `amd.cdna` (gfx908/90a/94x) are roots of their own; the RDNA lineage is
  chained `amd.rdna2` (gfx103x) <- `amd.rdna3` (gfx110x) <- `amd.rdna35` (gfx115x) <- `amd.rdna4` (gfx120x).
- **Apple**: `apple7` (M1) <- `apple8` (M2) <- `apple9` (M3/M4).
- **CPU**: `x86.avx1` <- `x86.avx2` <- `x86.avx512` <- `x86.avx512vnni`; `arm.neon` <- `arm.dotprod`
  <- `arm.i8mm`.

### How a value is resolved

When the engine needs a tuning value, it resolves it in this order (rule CFG-4), and the start line prints each
non-default value with its source:

1. a registered override (with expiry),
2. the machine profile (this box's own calibration - section c),
3. the exact-arch row,
4. the capability class,
5. the parent class(es),
6. the backend generic,
7. the global generic.

**An untested card runs through its class's defaults.** A card Saguaro has never benchmarked still matches a
capability class by its `sm_*`/`gfx*`/`M*` name, so it inherits that class's tuning and its declared
capabilities; it is never left without a table (rule PLAT-2). The `tuning_parent` link carries tuning values
only - a class may cut a field from its parent with `tuning_cut`, and `arch_specific` marks the classes whose
`a` kernels run only on their exact class.

> The class tree and the compiled tuning table are data that land in 1.4; the resolver that reads them at
> start is a later migration item. Until then the engines keep their compiled defaults, and the tables are the
> reviewed, reviewed-and-pinned source those defaults move to. See section d.

---

## c. What the calibrate driver measures and writes

One driver measures what only your PC can answer, and writes one machine profile per machine. It replaces the
old per-engine `tools/calibrate*.py` scripts (which remain as shims).

```
python3 tools/calibrate_driver.py <family> <config.json> [options]
python3 tools/calibrate_driver.py families
python3 tools/calibrate_driver.py check <profile.toml>
```

Families: `strata`, `glm`, `ds4-tp`, `draft`, `ds4`, `mm3-prefill`, `qfn` - one per old `tools/calibrate*.py`
/ `tools/qfn_calibrate.py`. Options: `--profile-dir DIR`, `--no-profile`, `--device KEY`, `--device-name NAME`,
`--driver-major N`, `--date YYYY-MM-DD`.

### What it measures

The driver measures what only your PC can answer - the PCIe share, the draft floor, the CPU worker count, the
prompt-pipeline rate, the GPU grouping, the prompt chunk, the matrix-product library - depending on the engine.
A setting is kept only when it beats the engine's own by over 3%; the result goes into the config, and a setup
again keeps it. (The per-engine measurement paths are described in [TUNING.md](TUNING.md) section 1.)

### What it writes

One file per machine: `var/tuning/<device-key>.toml` (rule CFG-6; `var/` is git-ignored). The load reads it
beside the compiled tuning table, and **the box's own measurement wins over the compiled exact-arch row**
(decision D-024). Its shape:

```toml
device = "..."
made_by = { tool = "saguaro calibrate 1.3.10", date = "...", build_stamp = "...", tuning_abi = "..." }

[[row]]
family = "..."
quant  = "..."
values = { ... }
evidence = { ... }
```

### The guardrails

A machine profile is held to the same exactness as a compiled row:

- **Exact tuning fields only** (D-024, ARCH 4.2): a row may name tuning fields - tiles, rows, threads, pipeline
  depth, worker count, and the engine's own split/IO settings. A row naming anything else - a lossy key, or a
  non-tuning field such as MM3's GEMM backend, which can round - is rejected with one log line and the rest of
  the profile still applies.
- **Evidence per entry**: every value carries the evidence it was measured with.
- **Validity by tuning ABI** (S-16): a profile is used when its `tuning_abi` and its `driver_major` match this
  tree's; a mismatch is ignored with one line until you re-calibrate (CFG-6's lifecycle).

`python3 tools/calibrate_driver.py check <profile.toml>` runs the same guardrails over a profile without
applying it.

---

## d. How to read the start line that says which tuning row was picked

**In this tree, no start line prints a picked tuning row or class yet.** The compiled tuning table
(`include/saguaro/config/tuning_table_generated.hpp`, generated by `tools/gen_tuning_table.py`) and the machine
profile (`var/tuning/<device-key>.toml`) are both in the tree as reviewed data, but nothing reads them yet: the
resolver that resolves a value through the class tree (section b) and the kernel registry are later migration
items, and `tools/gen_tuning_table.py` deliberately mints no tuning ABI today. When the resolver lands, the
start will print each non-default value with its source (CFG-4); until then, read these lines instead:

- **The load table** - the one load print, once per start (OBS-4): the engine's ledger report rides the INFO
  lines the driver already parses (`mem_ledger.say_load_table`, `serve/server.py`). This is the line that says
  what the engine loaded and how it was budgeted.
- **The deprecation note** - a start that uses an old flag or config key prints one line naming the settings key
  that replaces it (`settings_schema.deprecation_note`, `serve/server.py` / `saguaro.py`). This is the line that
  tells you an old form you still use has a new home.
- **The GLM env-tuning report** - the GLM engine prints its env tuning settings at start
  (`include/maya/platform/env_report.hpp`: `GLM_PREFETCH_N`, `GLM_AHEAD`, `GLM_DISK_SKIP_FROM`,
  `GLM_PREFILL_SUB`).
- **Arch defaults** - the engine applies its arch defaults from the detected card
  (`strata::core::apply_arch_defaults`, `engines/qfn/src/program/generate.cpp`).

The row-pick line itself is listed under "names not found" below.

---

## e. Migration: where your 1.3.x switch went

Two layers, and they do not mix.

### The `SAGUARO_*` environment switches stay environment variables - except two converted families

The `SAGUARO_*` names are the engine's own older layer. Since 1.3.2 the engines read settings by their
`SAGUARO_*` names only, in two read shapes (`saguaro_env("X")` and `std::getenv("SAGUARO_X")`). Most are not
moved into `settings.toml`: their 1.4 home is still the environment (or a config's `"env"` block). Two families
moved: 1.3.11's 22 reads (settings-1311-env-to-toml - the spec-pipe and P40 families; their old env names are
gone) and 1.3.12/1.3.13's six reads (env-reads-1313-settings - `dirty_cap_mb`, `qsa_beside`, `gdn_p40`,
`prefill_mmq_skip`, `sm61_dense_mmq`, `sm61_dense_mmq_skip`; their old env names are still accepted, through
the engine's reader old-form shim - a name the config's `"settings"` block does not set keeps working, with one
notice line). The complete table of every switch - with its default, units and the machine it was measured on -
is in [SETTINGS.md](SETTINGS.md). The `SAGUARO_*` reads that predate the ban are allowlisted in
`config/env_reads_allow.txt` (generated by `tools/check_env_ban.py --write`); a new read fails the lint, and a
new setting goes to the schema, never to env.

If your config's `"env"` block carries an old, non-`SAGUARO_`-prefixed name the engines no longer read, rename
it:

```
python3 tools/migrate_env_names.py [--write] <config.json>...
```

It rewrites each file's `"env"` keys to the `SAGUARO_<key>` form the engines read (values unchanged), keeping
the old copy as `<file>.bak-<date>-pre-env-names`. The server prints one loud start line per such config naming
this tool.

### Old flags and old config keys -> their `settings.toml` key

Every row below is a `replaces` entry in `config/settings.toml`: the old form keeps working, and a start that
uses it prints one line naming the settings key on the right.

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

Nothing was removed: every old form keeps working, and the line above is the only thing a start adds.

---

## Names not found in the code

These names the plan asks about could not be found in this tree, and are listed here rather than invented:

- **The start line that prints the picked tuning row / class.** No code in this tree prints a picked tuning row
  or capability class. The compiled tuning table and the machine profile are both present as data but nothing
  reads them yet; the resolver and the kernel registry are later migration items (ref/PLAN-migration.md P6
  items 3 and 6). When they land, the start will print each non-default value with its source (CFG-4). Until
  then, section d lists the lines that do exist.
- **The tuning ABI value.** `tools/gen_tuning_table.py` deliberately mints no `tuning_abi` today (the kernel
  registry and the resolver do not exist), so `current_tuning_abi` in `tools/calibrate_driver/profile.py` reads
  the generated header for the constant but mints nothing; a profile's `tuning_abi` is therefore not yet
  comparable across trees.

---

*Generated for 1.4. Every name above was checked against the code; the two that could not be found are listed
above. Back to the [README](../README.md).*