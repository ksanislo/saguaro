# REPORT - update-skip-sidecars

Task: PLAN-update-skip-sidecars.md - `--update` treated the server's `<config>.conv-sessions.json` as a config ->
`KeyError: 'exe'`, exit 1 (the Mac's rc6 update, 12-09). Base: saguaro/release/1.3.5 (v1.3.5-rc6, 4795aed28).
Branch: saguaro/q1-update-skip-sidecars. CPU-only run; no GPU command of any kind (no engine, no CUDA/HIP binary,
no nvidia-smi). Interpreter for every python run: /opt/llm/saguaro/.venv/bin/python (the worktree has no .venv of
its own). Temp work under scratch/ (gitignored): scratch/sidecar-check (the smoke folder), scratch/prefix-check
(the pre-fix config_names.py from git history, for the repro).

Setup note: the worktree's branch sat at ec20e9978 (1.3.4-dev, an ancestor of the plan's base); it was
fast-forwarded to 4795aed28 before any work (pointer move only, nothing to commit). The PLAN file stays
uncommitted, the house way; this report is force-added past the shared info/exclude that names it (line 935),
also the house way.

## The bug and its root cause

The 1.3.5 server keeps its conversation labels beside the run config: serve/server.py's `conv_sessions_path`
(serve/server.py:12495) writes `<config minus .json>.conv-sessions.json` on every labelled conversation. That name
matches the `saguaro-*.json` globs everywhere, and `tools/config_names.py`'s name rules knew no suffix for it
(SIDECAR_SUFFIXES held only `.shared-settings.json` / `.turbo.json`), so every lister of an install's configs took
it for a config. `--update`'s scan (saguaro.py's `configs()` -> `CN.list_configs(ROOT)`, plus `--configs-dir`)
listed it; `do_update` read it (`read_json` succeeds - it is valid JSON), and `refresh_engine`'s `cfg["exe"]`
(saguaro.py:3762) raised `KeyError: 'exe'` - caught at saguaro.py:4184 as "the update hit a bug", the config
counted as failed: "[!] saguaro-qwen4-35b-a3b-ud-iq3_xxs-metal.conv-sessions.json: the update hit a bug
(KeyError: 'exe')", "4/5 configs current", exit 1 - on every install whose server saved a conversation label, on
every later update. The sidecar is usually the NEWEST json in the folder (the server writes it after the config),
so the same shape broke every "newest config" picker (`ls -t saguaro-*.json | head -1`).

Reproduced against the pre-fix code (scratch/prefix-check, the config_names.py from git history): the old
`list_configs` returned `['saguaro-maya-m.conv-sessions.json', 'saguaro-maya-m.json', 'saguaro-stray.json']` for a
folder with a config, its sidecar and a content-decoy, and the old `is_config_name` said True for the sidecar.

## The fix (step 1, commit 25a3f254f)

ONE function - `tools/config_names.py`'s `list_configs`, the configs' name family's one listing function - now
keeps the files beside a config out, twice over:

- by name: `SIDECAR_SUFFIXES` gains `.conv-sessions.json`, so `is_config_name` (serve/server.py's `_model_path`
  page-name check, saguaro.py's `migrate_config_names` rename) and `list_configs` both leave it out;
- by content: `_is_config_content` - a json that carries neither the engine ("exe") nor its arguments ("args") is
  no config whatever its name says. The `.bak-*` / `.prev` / `.shadowed` / `.tmp` old copies never match the
  `*.json` globs in the first place and are named in the module docstring; the content rule is the catch-all for
  any other json (a sidecar of a name not known here, a stray file) - the plan's "anything without exe/args".

Every caller that lists an install's configs goes through it (or, for the shells, mirrors its name rules):

- saguaro.py `configs()` (the update's scan, the re-setup's "keeps what the config before says", --bench's list)
  and `do_update --configs-dir`, serve/models.py `config_paths` (the Models page, and `model_api.find_config`
  through it), serve/server.py `_model_path` - already call `list_configs` / `is_config_name`; fixed transitively.
  Their docstrings now name the conversation-labels sidecar and the content rule.
- tools/release_gate.py `_config_pick` (the monitor/page steps' CFG block): was `ls -t "$BETA"/saguaro-*.json |
  grep -v bench | head -1` - could take the sidecar (the newest file). It now lists with the install's own
  tools/config_names.py through `"$BETA"/.venv/bin/python` (the page step's browser-gate idiom, :443), newest by
  mtime; tools/test_release_gate.py's two pinned assertions pin the new block (updated in the same commit).
- tools/card_tests/stall_gate_run.py's newest-config pick: was `ROOT.glob("saguaro-*.json")` sorted by mtime -
  now `config_names.list_configs(ROOT)`, newest by mtime (the module is on the path; the script runs from the
  repo root on the card box).
- The four card-test shells that take the newest config - ik2_kv_start.sh, ds4_w4a8_kl.sh, park.sh,
  park_beside.sh - gained the same `grep -v` filter for the four known non-config names (a shell cannot import
  the module; the filter mirrors config_names' name rules, an inline comment says so). `bash -n` on all four.

Left as they are, on purpose:

- the two `is_install_tree` checks (tools/card_tests/p40_sweep.sh:218, tools/card_tests/p40_repeatability.py:236):
  they ask whether a folder IS an install (to refuse `--out` inside one) - a sidecar beside saguaro.py is evidence
  that one is, and refusing there is the safe direction; switching them to the config list would weaken the
  refusal in the edge case (config deleted, sidecar left).
- the supervisor (the plan's list): no in-repo glob site - llama-swap / systemd name their configs explicitly and
  `config_names.resolve()` covers a path given as the old family name; there is nothing to switch.
- tools/saguaro/smoke_profiles.py reads ref-configs/*.json - llama-swap's own profiles, not run configs.
- saguaro.py `_finish_config_rename` (:987): see open questions (the rename does not carry the sidecar along).

## The unit test (step 2, commit 7348c76f9)

tools/test_config_names.py (the plan's unit test, in the module that tests the configs' name family):
`Listing.test_the_sidecars_and_old_copies_beside_a_config_are_no_configs` - a folder holding the config, its
conversation-labels sidecar (the 12-09 file, touched newest as after a chat), the `.json.bak-*` backup, the
`.json.prev` / `.shared-settings.json` / `.turbo.json` copies, `saguaro-bench.json`, and a json named like a
config that carries no engine (the content rule's catch-all): `models.config_paths`, saguaro.py's `configs()` and
`CN.list_configs` all return the config alone, and `model_api.find_config` finds it under the old display name.
`test_is_config_name` gains the sidecar's name in its not-a-config loop.

## Tests run and their results (all CPU-only, one module at a time)

- `tools.test_config_names` (the plan's unit-test module): **23 tests OK** (the 22 before, plus the new one).
- the new test alone: **1 OK**.
- repro against the pre-fix config_names.py (scratch/prefix-check): the old code lists the sidecar and the stray
  json as configs - the new test catches the reported bug (above).
- `tools.test_release_gate`: **67 tests OK** - run because step 1 changed the two strings it pins (the CFG block);
  leaving them stale would have been a known-red test. (The plan names the config-names unit test; this is the
  module the step-1 edit invalidates, disclosed here.)
- `py_compile`: tools/config_names.py, saguaro.py, serve/models.py, tools/release_gate.py,
  tools/test_release_gate.py, tools/card_tests/stall_gate_run.py - all OK.
- `bash -n`: ik2_kv_start.sh, ds4_w4a8_kl.sh, park.sh, park_beside.sh - all OK.
- smoke (scratch/sidecar-check): the generated CFG one-liner picks the newest real config in a folder holding the
  whole sidecar family, and prints empty where there is no config (the step then says "not set up").

## The manager's GPU / on-host list (nothing here ran them)

This change touches no GPU code and builds nothing. What only the manager can run:

1. The reporter's scenario: on the Mac install that has
   `saguaro-qwen4-35b-a3b-ud-iq3_xxs-metal.conv-sessions.json`, `./saguaro.sh --update` against a ref that CARRIES
   this fix (1.3.6 on) - expect "N/N configs current", exit 0. (Updating to a ref without the fix - e.g.
   `--ref v1.3.5-rc6` - still hits the bug: `do_update` re-execs the target ref's own saguaro.py.)
2. The card-test scripts step 1 edited, once each on a card box with an install that has a sidecar:
   stall_gate_run.py (the newest-config pick), park.sh, park_beside.sh, ik2_kv_start.sh, ds4_w4a8_kl.sh - they
   should pick the real config, not the sidecar.
3. The release gate's monitor/page steps on a gate host (they start the install's server and load a model): the
   CFG block now runs the install's own `.venv/bin/python` (the gate's other steps already do).

## Open questions

1. The 1.2.2 rename migration does not carry `.conv-sessions.json` along with a renamed config
   (saguaro.py `_finish_config_rename`'s sidecar tuple, :987, does not list it): an install on the old name whose
   server already saved labels loses them once when the rename runs. Harmless by the sidecar's own contract (the
   server treats a missing sidecar as no labels; "a convenience for the next start, never a state a request
   depends on") and outside the plan's scope (the plan is the listing); left as it is - say the word and it is a
   one-string addition to that tuple, with a Migration test.
2. tools/test_update_cli.py's install fixtures carry no sidecar: the reported bug is covered at the
   `list_configs` contract (the plan's unit test), not end-to-end through `do_update`. Adding a sidecar to the
   update fixture (and asserting the update still ends "1/1 configs current") is a natural follow-up.
3. The release_gate CFG pick now needs `$BETA/.venv/bin/python`: on an install without a .venv the pick comes back
   empty and the step says "the beta install is not set up" (the old `ls -t` worked without one). The gate's other
   steps require a set-up install anyway (served_smoke / restart_saves call `.venv/bin/python` directly).
4. The four card-test shells mirror the suffix list in `grep -v` (a shell cannot import config_names): a future
   sidecar suffix must be added there too; each site's comment points at tools/config_names.py's name rules.
5. `is_config_name` stays name-only by design (the page-name check and the rename need a cheap name rule); the
   content rule lives in `list_configs` only. A page request naming `<config>.conv-sessions.json` is now refused
   by `_model_path` (correct - it is not a config), and `migrate_config_names` leaves such a file under its old
   name instead of renaming it (correct - it belongs to the config, and the rename's sidecar set does not carry
   it; see open question 1).