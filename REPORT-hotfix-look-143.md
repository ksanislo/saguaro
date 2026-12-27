# REPORT-hotfix-look-143 - an independent read of what 1.4.2 changed

Review only, as the plan says: no code changed, nothing built, no engine run, CPU only. Base read:
`git diff c0df1c3fa5..HEAD` (saguaro.py, serve/model_host.py, tools/maya_quants.py, tools/test_host_start.py,
CHANGELOG.md) plus the code around it (serve/server.py, serve/admin.py, serve/models.py, serve/host_copies.py,
app/model_host/host_main.cpp, app/model_host/host_plan.hpp, tools/glimmer/setup.py, tools/nemochonk/setup.py).
Three small CPU probes ran (scratch/, git-ignored): `check_seen_devices.py`, `check_models_page.py`,
`check_copies.py`; their outputs are quoted under the findings. No HIP or CUDA check is needed: the branch
changes no code (the report is the only file), so no file has a HIP or CUDA part.

## Findings

### F1 (high) - the updater's plan check refuses the very 1.4.1 configs 1.4.2 exists to fix

A 1.4.1 setup wrote the machine's own card numbers into "devices" (saguaro.py at c0df1c3fa5:17041,17086:
`devices=devices`), so on a non-first card the config reads `"gpu": [1], "devices": [1]`. 1.4.2 fixed the
start by remapping in Python (serve/model_host.py:47-53 `seen_devices`, used at serve/model_host.py:65), but
the fix lives only in the serve path. The engine's own `--plan` reads the config FILE directly
(app/model_host/host_main.cpp:316-318, `settings_seed`: "devices" as written, no remap), and the plan check
runs the engine with the config's cards in the environment (saguaro.py:4874-4890 `plan_engine_env` ->
`child_env`: CUDA_VISIBLE_DEVICES="1" for `"gpu": [1]`). Card 1 is then invisible (the process sees one
card, numbered 0), so the planner answers `{"valid": false, ...}` with the "card 1 is not visible to this
process" lines (app/model_host/host_main.cpp:783-795, app/model_host/host_plan.hpp:238-258
`invisible_cards`) - not an over-allocation verdict (`plan_only_overallocated`, saguaro.py:4843-4849, needs
"overallocated": true), so `do_update`'s CTX-8 check (saguaro.py:5598-5633) STOPS the update on that config:
unattended (a supervisor, --yes, no tty) it restores the checkout and engines and exits 1 with an
update_blocked note - every time.

- Input that shows it: a 1.4.1 install of Muse Glimmer or NemoChonk set up on card 1 (`"gpu": [1],
  "devices": [1]`), then `./saguaro.sh --update`. The engine build succeeds, then
  "update_blocked: ...: the new release's planner says the config does not fit ... unattended - the update
  stopped before switching". The user can never reach 1.4.2's fix by updating - the fix is in the release
  they cannot install. (At a terminal, choice 2 "keep" does let the update through - the serve path then
  remaps and the model loads - but choice 1 writes `--max-context` into a new "args" key
  (saguaro.py:5052) and leaves "devices" stale, so the NEXT update blocks again.)
- How bad: high. It defeats the release's own stated purpose (CHANGELOG: "If you were hit by this: update
  and start Saguaro again") for exactly the installs it names, and it does so silently under a supervisor.
- Proposed fix: normalise the config the way the start does before asking the planner. Cheapest in
  saguaro.py: in `plan_verdict` (or `do_update`'s call), when `Q.is_model_host(cfg)` and
  `serve.model_host.seen_devices(cfg)` differs from `cfg["devices"]`, pass the remapped numbers on the plan
  command line (`--devices 0,...` - the engine's argv wins over the config's keys, host_main.cpp:217-224)
  or write the remapped "devices" into the config (what `--setup` now does). Doing it in the engine
  (`settings_seed` applying the same rule) would fix every caller at once but is a GPU-code change.
  A test: `plan_verdict`-level with a fake engine, plus (manager) a real `saguaro-model --plan` on a
  `"gpu": [1], "devices": [1]` config with CUDA_VISIBLE_DEVICES=1.

### F2 (high) - the Models page calls both models broken and refuses to switch to them

serve/models.py reads the old engines' "args" for everything the page shows and checks: `pack_of`
(serve/models.py:226-229, `--glm-pack`/`--pack` from args), `missing` (serve/models.py:1119-1141),
`describe` (serve/models.py:1163+), `_settings_of` (serve/models.py:521+: context from `--max-context`,
parallel from args). A model-host config has none of those keys - its files are top-level ("pack",
"max_context", "parallel"; tools/glimmer/setup.py:279-299, tools/nemochonk/setup.py:328-352). So:

- `models.missing(cfg)` returns "its engine or pack is not set" for every Glimmer/NemoChonk config
  (verified: scratch/check_models_page.py prints `missing: its engine or pack is not set`), so
  `describe` marks the model `"ok": false` with that text, `folder`/`size` are None, and the Models
  page's Switch refuses it: serve/admin.py:276-277 `raise ValueError(f"{p.name} cannot start: {why} - run
  the setup again to repair it")`. A user with two models cannot switch to Glimmer or NemoChonk from the
  page, and the page tells them the install is broken.
- The page's "settings" show the wrong current values (probe: context 32768 and parallel 1 for a config
  that runs 262144 and 2), and saving Engine settings writes `--max-context` into a new "args" key
  (`_apply`, serve/models.py:672+; probe: `apply -> args: ['--max-context', '131072'] | max_context:
  262144`) - see F3 for what that does.

- Input: any install with the model set up; open the Models page (or POST the switch). 
- How bad: high for the page's flows (list, Switch, Engine settings); the models themselves run fine from
  ./saguaro.sh.
- Proposed fix: teach `pack_of`/`missing`/`model_file_of`/`_settings_of`/`_apply` the model host (top-level
  "pack"/"mtp_pack"/"max_context"/"parallel"/"devices"; `maya_quants.is_model_host` already exists for
  exactly this), or give host families their own minimal page branch (no drafter/kv choices, context and
  GPUs only). A test: `describe`/`missing`/switch on a written host config belongs in tools/test_host_start.py.

### F3 (medium) - the Context slider (and Engine settings save) silently does nothing on these models and pollutes the config

serve/admin.py:93-120 `_save_context` writes `--max-context N` into `cfg["args"]` - creating an "args" key
in a model-host config the host never reads (serve/model_host.py:56-88 `host_args` takes its flags from
top-level keys) - and never touches `cfg["max_context"]`. The reload itself is a no-op reported as
success: `admin._restart_with` (serve/admin.py:52-63) restarts only when the engine has `set_context`;
`ModelHostEngine` has none (serve/model_host.py - no such method), so it takes the mock-engine branch
(sleep, set `svc.engine.max_context = n` in memory only). Verified: scratch/check_models_page.py -
`_save_context -> args: ['--max-context', '131072'] | max_context: 262144`.

After a restart the config carries both: "args": ["--max-context", 131072] and "max_context": 262144. The
engine loads 262144 (host_args), while saguaro.py's start display now reads the args value first
(saguaro.py:8313, new in 1.4.2) and the page shows 131072 - the screen lies about the running context.
The same write happens through the Models page's Engine settings (F2) and through the updater's invalid-plan
choice 1 (saguaro.py:5052).

- Input: set up Glimmer, start it, move the dashboard's Context size. It answers 202, says the model runs
  with the new context; nothing changed; the config now carries an "args" key.
- How bad: medium - a silent wrong answer to a user action, plus config pollution that makes F1's block
  worse (choice 1's write never fixes "devices").
- Proposed fix: for a model-host config write `cfg["max_context"]` (not args), and either give
  `ModelHostEngine` a `set_context` that restarts with the new `--max-context` (the host re-reads its own
  config keys at start) or refuse the slider for host families with one plain line ("the context is set at
  setup; ./saguaro.sh --setup"). `_save_context` should also not create "args" for a host config.

### F4 (medium-low) - a card override at a start (`--gpu`/`--gpus`) over a stale 1.4.1 config asks for a card the process cannot see

serve/server.py:13273-13274 replaces `cfg["gpu"]` with the flag's value (an int for one digit, else the
string), and saguaro.py:8305-8306 passes `--gpu` through at a start. `seen_devices` (serve/model_host.py:47-53)
only remaps when `devices == gpu`; after the override they differ, so the stale "devices" goes to the engine
as written. Probe (scratch/check_seen_devices.py): `{"gpu": 0, "devices": [1]}` -> `--devices 1` while
child_env sets CUDA_VISIBLE_DEVICES="0" - the engine's serve path then ends at its `invisible_cards` check
(app/model_host/host_main.cpp:837-838) with "card 1 is not visible to this process: CUDA_VISIBLE_DEVICES=0
hides it". Same shape for a hand-written scalar `"gpu": 1` with `"devices": [1]` (probe: `--devices 1`).

- Input: a 1.4.1 config on card 1 (`"gpu": [1], "devices": [1]`), started as `./saguaro.sh --gpus 0`
  (or the run script with "$@"). The load fails naming card 1 - the card the user just told it not to use.
- How bad: medium-low (an override plus a not-yet-repaired config; the plain start works). The same
  non-remap applies to hand-written scalar/string "devices" and to duplicates (`"gpu": [1, 1],
  "devices": [1, 1]` -> `--devices 1,1`, both invisible).
- Proposed fix: when "gpu" is overridden at a start (or whenever `devices != gpu` and every entry of
  "devices" is a machine number in "gpu"), renumber "devices" positionally into the new "gpu" - or drop
  "devices" and let the host's probe number the visible cards.

### F5 (low) - "copies" validates against the raw "devices"

serve/host_copies.py:89 `copy_configs` reads `cfg.get("devices")` as written and checks the "copies"
groups against it (and indexes it for "numa", host_copies.py:107). On a 1.4.1-style config the machine
numbers fail that check with a confusing refusal. Probe (scratch/check_copies.py):
`"gpu": [1], "devices": [1], "copies": [[0]]` -> `ValueError: "copies" names card 0, which is not one of
"devices" [1]`; `"gpu": [0, 2], "devices": [0, 2], "copies": [[0], [1]]` -> the same kind of error for
card 1. The per-copy rewrite itself (host_copies.py:100-110) is correct - it renumbers from 0 per group -
and a 1.4.2 config (`"devices": [0, 1]`) passes.

- Input: a hand-written "copies" on a config whose "devices" still carries 1.4.1's machine numbers.
- How bad: low - "copies" is new, no setup writes it, and the error names the keys involved.
- Proposed fix: run `seen_devices` over the config before the validation (one call at host_copies.py:89).

### F6 (low, note) - numa and p2p are not touched by the remap

`seen_devices` renumbers only "devices"; "numa" (physical NUMA nodes - correct as it is) and "p2p" (pairs
the engine reads as its own numbers, serve/model_host.py:68-73) pass through untouched. Neither the 1.4.1
nor the 1.4.2 setup writes either key (tools/glimmer/setup.py:279-299, tools/nemochonk/setup.py:328-352),
so nothing shipped is affected; a hand-written "p2p" in machine numbers would have been wrong in 1.4.1
too (the engine has always numbered the visible cards from 0). Noted so the manager knows it was looked
at, on AMD as well: the remap is backend-agnostic and child_env writes HIP_VISIBLE_DEVICES the same way
(serve/server.py:4084-4088), so AMD behaves identically.

## What was checked and found right

- The 1.4.2 start fix itself (saguaro.py:8232-8257, 8313, 8354-8356): the pack comes from `cfg["pack"]`,
  the drafter (`mtp_pack`) and every shard are named when missing, the tokenizer check skips "gguf", the
  context display falls back to `cfg["max_context"]`, and the loading text is the host's. Both families
  start through `server_command` (tools/test_host_start.py covers exactly this, and its four tests are
  sound: written config starts, missing files named, `--parallel` kept as the top-level key with no "args"
  created, and the card remap at the `host_args` level).
- Every way the plan lists, traced: `./saguaro.sh` with and without `--config` (saguaro.sh execs
  saguaro.py; `start` -> `server_command`), the run scripts (write_run_script, saguaro.py:6997-7012, just
  `saguaro.py --config ... --port ...`), a restart after an update or a port move (UPDATE_EXIT/RESTART_EXIT
  -> saguaro.py starts again -> `server_command`), and serve/server.py directly (engine_kind "host",
  serve/server.py:31-44, 13445-13455: ModelHostEngine or HostCopies, built from `host_args`). Of these,
  only the two page flows (F2, F3) and the updater (F1) still read or write the old engines' "args"; the
  start paths themselves are clean.
- `seen_devices` on every shape the setups write: 1.4.2's `"gpu": [1], "devices": [0]` and 1.4.1's
  `"gpu": [1], "devices": [1]`, pairs `[2, 3]`, `[0, 2]`, `[0, 1]`, absent "devices", differing order,
  copies inside - all remap or pass through correctly (scratch/check_seen_devices.py, all "ok"). No config
  that worked on 1.4.1 gets other cards: a working 1.4.1 config's "devices" were 0..n-1 ascending, where
  `max(devs) < len(devs)` keeps the function from touching them; only the non-first-card configs (broken
  on 1.4.1) are remapped, to exactly the visible numbering.
- The engine honours the remap at a load: the config's keys are defaults and the argv wins
  (app/model_host/host_main.cpp:217-224, 296-318), and `host_args` puts the remapped `--devices` on the
  command line (serve/model_host.py:65-67), so the serve path's `invisible_cards` check
  (host_main.cpp:837-838) sees the renumbered list.
- `check_parallel` skips a host config (saguaro.py:2816-2819) and `--parallel` at a start is kept as the
  config's key (saguaro.py:8214-8219); the calibration/profile helpers (`add_profile`,
  `needs_speed_calibration`, `needs_prefill_calibration`, `stale_tuning`) are inert for the glimmer and
  mistral5 families (they read "args" and find nothing).
- tools/maya_quants.py's `is_model_host`/`host_family`/`family_of` recognise the configs by the "engine"
  key or the exe name, and the two `is_model_host` copies (tools/maya_quants.py:501-504 and
  serve/model_host.py:42-44) agree.
- serve/server.py's host branch reads no "args": the tokenizer ("gguf" -> gguf_tokenizer_dir,
  serve/server.py:13300-13305), the sampling defaults, the stops and the engine pick are all top-level-key
  driven.

## What the test does not cover that a user would hit (plan question 4)

1. The Models page on these configs: `describe`/`missing`/Switch (F2) and the context/Engine-settings
   writes (F3) - nothing in tools/test_host_start.py touches serve/models.py or serve/admin.py.
2. The updater's plan check on a 1.4.1 config (F1) - needs the engine binary; listed for the manager below.
3. A `--gpu`/`--gpus` override at a start over a stale config (F4), and scalar/string "devices" - the test
   only covers list-shaped configs the 1.4.2 setup writes.
4. `copy_configs` on machine-numbered "devices" (F5).
5. The "gguf" tokenizer path (`gguf_tokenizer_dir`, serve/server.py:13300) and a real second start of the
   written config through serve/server.py - the test stops at `server_command`'s command line.
6. Re-setup over a 1.4.1 config (the write path rebuilds "devices" from the PC's cards, which is right,
   but no test pins that a 1.4.1 config is repaired by `--setup` - the one repair F1 does not do).

## GPU tests left to the manager (none run here, per the rules)

1. `saguaro-model --plan --settings-file <1.4.1-style config with "gpu": [1], "devices": [1]> --json` with
   CUDA_VISIBLE_DEVICES=1 (F1's engine half): expect `{"valid": false, ...}` and the "card 1 is not
   visible" lines today; after the fix, expect the plan to answer for the remapped card.
2. `./saguaro.sh --update` on a 1.4.1 install set up on card 1 and on cards 2,3 (F1 end to end), attended
   and unattended.
3. A real start of Muse Glimmer and NemoChonk on card 1, and on 2,3 (the serve path's remap and the
   engine's load), on CUDA and on HIP (gfx1201), and with `--gpus 0` over a stale config (F4).
4. The Models page Switch to either model after the F2 fix, and the Context slider after the F3 fix.

## Open questions

- F1's fix location: normalise in saguaro.py's `plan_verdict` (Python, no GPU rebuild) or in the engine's
  `settings_seed` (fixes every `--plan` caller, needs a GPU-code build)? The plan's rule is to port from
  QFN; QFN's engine reads its config the same argv-wins way, so the Python-side normalise is the smaller
  change and I would take it - but it is the manager's call.
- Whether the Models page should offer Glimmer/NemoChonk settings at all in this release (F2/F3's
  "refuse with one plain line" is the conservative half of the fix).
- Nothing was blocked: no missing tool, file or access stopped any step of the plan.

## Changed files, tests run

- Changed: only this report (REPORT-hotfix-look-143.md). No code, no build, no config touched.
- Probes run (CPU only, under scratch/, git-ignored): scratch/check_seen_devices.py (16 cases, all as
  analysed except the two documented non-remaps), scratch/check_models_page.py (missing/describe/
  _save_context/apply on a written host config - F2/F3 confirmed), scratch/check_copies.py (F5 confirmed).
- No test module was run: the plan names none (it is a review, "no build"), and tools/test_host_start.py's
  four tests were read and judged sound rather than re-run.