# settings.toml: the user page

`config/settings.toml` is the list of every setting Saguaro takes. This page tells you where the file lives, how your
values are read, the settings people change most, how to find any other one, and what the over-allocation WARNING
means. The full table of every setting is generated from the schema and lives at the end of [SETTINGS.md](SETTINGS.md).

## Where the file lives

The schema ships with Saguaro at `config/settings.toml`, in the `config/` folder of your install. You do not edit it.
It is the reference: one `[settings.name]` entry per setting, with its type, default, range and a one-line doc. Your own
values go in your model config JSON, in its `"settings"` block. The setup writes these configs as
`saguaro-<model>.json` beside `saguaro.py`, in the Saguaro folder. The Models page edits the same files. The repo's
`configs/` folder holds sample configs, not your run configs. An unknown or invalid key in your `"settings"` block
stops the load and names the key and the rule it serves: that is the schema's contract (rule CFG-1, error ERR-12), and
the stop is the caller's (P3). The start does not run the check yet. Today the enforcement point is the self-check: you
can check a config yourself before a start:

```
python3 tools/settings_schema.py <config.json>
```

It prints every problem with the key's path and exits 0 when the config is clean.

## Precedence: the schema, your config, and env

- The schema decides the default of every key you leave out. An absent setting resolves to its schema default.
- Your config's `"settings"` block decides every value you set. A table merges over its fields' defaults.
- A request's own sampling fields always win over the config's `sampling` defaults.
- The command line's old flags keep working. The old flags (`--port`, `--gpu`, `--context`) and the old config keys
  (`gpu`, `port`, `sampling`) work exactly as before. A start that uses an old form prints one line naming the settings
  key that replaces it.
- No setting in `settings.toml` comes from a `SAGUARO_*` environment variable. Every entry says `env = false`. The
  `SAGUARO_*` names are the engine's own older layer, documented in [SETTINGS.md](SETTINGS.md). A new setting goes to the
  schema, never to env.
- `force_config` is withdrawn (D-041): a config still naming it loads, the key is ignored with one warning.

## The settings people change most

- `max_context`: the context length in tokens. A request that fits is answered. Default 32768; the setup picks a per
  family value when you leave it out.
- `parallel`: how many requests are answered at once, 1 to 32. The family caps it: GLM-5.3-Flash, DeepSeek-V4.1-Flash
  and MiniMax-M3.1-Flash at most 8; Qwen3.8-Flash-Next up to 32.
- `gpus`: the GPUs the model runs on, as nvidia-smi (CUDA) or the KFD topology (HIP) numbers them. Several split the
  layers across them. Default `[0]`.
- `host`: where the server listens. `127.0.0.1` is this PC only; `0.0.0.0` also your network, so set `api_key` too.
- `port`: the dashboard's and the API's port. Default 8080.
- `api_key`: the key the API and the dashboard require. Empty means no key.
- `allow`: the networks that may connect, for example `192.168.40.0/22`. Empty means every client.
- `ram_budget_gib`: how many GB of RAM the model holds. The rest is read from the SSD. `"auto"` asks the setup's RAM
  question.
- `vram_reserve_mib`: the VRAM left free on each GPU for the driver and the desktop. `"auto"` is the setup's per-card
  rule.
- `idle_unload_s`: unload the model after this many seconds without requests. The next request loads it again. `0` never
  unloads.
- `session_saves`: when saved conversations reach the disk: `on`, `evict` or `off`.
- `drafting`: whether the drafter runs: `auto`, `measure`, `on` or `off`.
- `reasoning_effort`: the thinking level a request runs at when it names none. A named effort, or DeepSeek's budget 1 to
  100. `"auto"` is the model's own.
- `thinking_budget`: cut a conversation's thinking at this many tokens. `"model"` is the model's own budget; `0` is no
  limit.
- `sampling`: the defaults for the sampling fields a request leaves out, so a plain client gets configured sampling
  instead of greedy.
- `open_browser`: `false` and a start never opens the browser.
- `turn_log`: `true` records every turn as one JSON line beside the engine log; a string is that path.
- `aliases`: other names this model answers to.
- `loop_guard`: the loop guard, on unless `false`.

## How to find any other setting

- The full table is generated from the schema and lives at the end of [SETTINGS.md](SETTINGS.md): every key with its
  type, default, range, the old flag or key it replaces, the rule and a one-line doc.
- The schema itself is one `[settings.name]` entry per key at `config/settings.toml`: type, default, `min`/`max` or
  `choices`, `doc` and `replaces`.
- The validator names any key you got wrong: `python3 tools/settings_schema.py <config.json>` prints every unknown key,
  type error and range error with the key's path and its rule id.
- A start that uses an old flag or key prints one line naming the settings key that replaces it.

## The over-allocation WARNING

Over-allocating means asking for more memory than the box has: a long context, many parallel conversations, a big model
on a small card. The promise is a WARNING, never a silent refusal. Two guards work in the current build: the self-check
above, and the start's `RAM is tight` line below. The rest of this section is the schema's contract (rules CTX-3, CTX-7,
CTX-1, CTX-2, ERR-8, ERR-12); its runtime lands with the migration. The release gate prints a skip line naming the two
missing pieces until then.

- The CTX-3 planner checks, at setup and at load, that the guarantee physically exists in the machine's VRAM and RAM.
  A config that fails is reported with the numbers - need vs have per device and host, the largest term - and the
  load goes on: a WARNING, never a refusal. It also gives a suggested valid config: a lower context, fewer
  guaranteed conversations, or both. The planner is not in the current build yet; the warning is owed when it lands.
- There is no way past the check: `force_config` is withdrawn (D-041, [UPGRADING-1.4.md](UPGRADING-1.4.md)).
  Over-allocation is reported, never forced; a config still naming the key loads with one warning and the key ignored.
- While running, memory pressure never refuses a request. The model gives memory back in a fixed order, and a request
  waits with heartbeats. The one size refusal is ContextTooLong, when a prompt plus one token is past `max_context`,
  and that one exists today. The never-refuse rule (ERR-8) is the contract: the current engine still answers a VRAM or
  RAM exhaustion with a 503 "try it again", and removing that path is an owed migration item.
- A start can also say `RAM is tight` when the experts leave little RAM for the rest of the PC. It suggests closing
  programs or a smaller quant. It is a warning, not a refusal, and it works today.