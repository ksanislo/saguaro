# REPORT-host-config-143 - the web app, the updater and the tools on the two shared-host models' configs

Muse Glimmer and NemoChonk run on the model host (saguaro-model). Their configs have no `args`: context, answers at once,
cards and files are keys of their own. Several places read or wrote them as the older engines' argument lists.
Base: v1.4.2 + the review (93367efb0d). CPU only: no card run, no server on a live port.

## What was wrong, what is fixed

| | before | now |
|---|---|---|
| F2 Models page, `/models/load`, load by name | both "its engine or pack is not set", switch refused | listed as good (pack with every shard, drafter, tokenizer checked), switched to; Delete, size and folder are right too |
| F3 Context slider | engine started again with the old context, an `args` list written that nobody reads | the new context reaches the engine (with "copies": every copy) and is written to `max_context` |
| F3 Engine settings | GLM's settings (expert cache, images, ...), written to `args` | the host's own: context, answers at once, drafting on / off, cards, extra environment. A stray `args` from 1.4.2 is removed at the next save, and 1.4.2's wrong "as set up" record is ignored |
| F1 plan check | asked for the machine's card numbers | `--plan --devices` as the start numbers them; the suggested context goes to `max_context` |
| F1 engine | Glimmer aborted (exit 134) on a card it cannot see | one line, `saguaro-model: card N is not visible ...`, exit 1, no JSON |
| F4 `--gpu` / `--gpus` over a 1.4.1 config | asked for a card the process cannot see | `devices` follow the cards; `numa` / `p2p` follow while known for every card, else they are dropped and measured again |
| F5 "copies" | checked against the raw `devices` | against the engine's numbers |
| F6 numa / p2p | note only | not touched by the renumbering (they are by place already) |

Found on the way and fixed: `--parallel` at a start was checked
against another engine's rule; `--report` showed no pack and "?" as the context; `--bench` failed with "the tokenizer is missing (gguf)"
(now says plainly that it does not measure these models); the calibration started for them; Turbo said nothing useful;
a NemoChonk config without the setup's record was taken for GLM.

**NemoChonk's plan on a 1.4.1 config** (`"gpu": [1], "devices": [1]`): the engine does not abort. It answers `"valid": false`
with exit code 0, so an update WOULD have been stopped ("the config does not fit"). Shown with the CPU build and pretend cards
(`test_the_real_plan`: invalid before, valid now). Glimmer's CPU build answers the same; only its CUDA / HIP build aborts.

**The abort**: `~Member()` in models/glimmer/glm_model.cpp selects its card, which throws in a destructor. Two changes: the host
asks for the cards before `describe()`, on the plan and on the serve path, and the destructor no longer lets the error out.
Behaviour change: `--plan` on an invisible card was exit 0 with `valid: false`, now exit 1 without a verdict. The updater reads
that as "cannot answer" and goes on; the start then names the card. `test_an_invisible_card_is_named_not_short` was changed for it.

## The one helper

tools/config_values.py: `context_of / set_context`, `parallel_of / set_parallel`, `gpu_list / set_gpus / seen_devices`,
`host_pack / host_files / host_missing`, for both kinds of config. The copies of these rules in models.py, server.py, model_host.py,
saguaro.py and draft_measure.py are gone. For the older engines the results are the same, with one exception: ram_growth.py
and the gate's derived long-context config now also see `--parallel` in the args (GLM, DS4), where they took 1.

## Every reader of args, --max-context, --parallel, gpu, devices

**saguaro.py**
- Fixed: plan_verdict, offer_invalid_plan, config_context_parallel, parallel_of, calibrate_config, speed_calibration, server_command,
  report, gguf_model_names, bench, main (`--parallel`).
- Right (read only `gpu`, or their own key): config_gpus, keep_config_gpus, gpu_facts, plan_engine_env, rebuild_engine_target,
  refresh_engine (looked at, not touched: start-stamp-143), refresh_metal_inputs, check_parallel, plan_only_overallocated,
  set_up_glimmer / set_up_nemochonk and their write_config_*.
- Not reachable for the host: hardware_key, needs_speed_calibration, speed_calibration_ds4, calibrate_ds4_config, drafter_file,
  qfn_hardware_calibration, keep_drafting (behind the calibration); bench_model_name, bench_config_text, _bench_held (behind --bench);
  graft_qwen4_models, vision_*, tp_keepable, add_profile, follow_moved_state, session_saves_mode, migrate_* (by family); every
  ds4 / ernie / mm3 / qfn / qwen4 / hy4 / ik2 / ling setup and config writer.

**serve/**
- Fixed: models.py (model_file_of, home_of, trained_context_of, choices, _settings_of, _apply, command, missing, describe, _commit,
  turbo_*, runs_from, delete_plan), admin.py (_restart_with, _save_context), server.py main (`--gpu`, model folder, trained
  context), host_copies.py (copy_configs, set_context), model_host.py (set_context), web/models.js.
- Right: model_host.host_args, host_copies.cards_here, server.child_env, ordered_gpus / hip_visible, telemetry, metrics.
- Not reachable: server.py engine_args, LineEngine.set_context, vision_plan, ik2_lt_store, hy4_hot_file, start_qfn,
  _ask_plan_cards (the host's driver has no such call), all of qfn_engine.py. "args" in frontend, mcp, model_api and the encodings
  are tool calls, not configs.

**tools/**
- Fixed: ram_growth, mem_vs_ctx (run_config), release_gate (derive_longctx_config), copies_plan, qwen4/long_ctx_check,
  qwen4/prepare_long_session, card_tests/cardrun (test_config, raise_context, the state-folder check), card_tests/draft_measure
  (its own copy of the rule removed), maya_quants (family_of), test_cfg7_completeness (the list of config keys the code reads).
- Right: card_hold, config_names, gate/run (gpu_count), maya_nightly.config_gpus, migrate_live_config, maya_bench.parallel_places,
  mem_vs_ctx.gpu_cards, release_gate's shell steps (they read `parallel`), glimmer/setup, nemochonk/setup, card_tests/draft_measure.
- gate_plan_precheck: the host has no `--facts`; the config is reported "unchecked", as before.
- Not reachable (one older engine's own test or tuner): calibrate_driver/*, ds4/*, hy4/*, ik2/*, ik2_check, mm3/*, qfn/*, the rest of
  qwen4/*, maya_quant/*, maya_golden, glm_turns, ram_budget, accuracy/vs_llamacpp, ci/t1, card_tests: burst_edit_ab, dflash_vs_mtp,
  dspark1214_arms, elastic_start (its context goes through cardrun), host_grow_edge, p40_repeatability, pcie_fast_link_ab,
  rc2_window, read_turns_stream, room_refusal, save_restore, spec_pipe_exact, stall_gate_run.

## Tests

New: tools/test_host_config.py (27 tests, on the configs both setups really write) and one page test in serve/test_new_engines_ui.py.
On the base 25 of the 27 fail, and so does the page test; the two that pass there are guards (a save of the context alone,
`--vram-reserve-mib` leaves the config alone). `test_an_invisible_card_is_named_not_short` fails on the engine from before, passes on the new one.

| set | base | this branch |
|---|---|---|
| serve/ | 2873 run, 1 failed, 89 skipped | 2874 run, 0 failed, 89 skipped |
| tools/ | 5222 run, 5 failed, 95 skipped | 5249 run, 4 of the same 5 failed, nothing else |

- serve/, base: `test_gpu_work_ended_by_macos_is_named` failed on the busy machine; alone it passes.
- tools/, the four left, none from this work: the table line for GLM_TP_FUSE (card_tests/rc2_window/switches.json) is out of date; two tests need a
  tree outside /tmp (they pass in this worktree); test_repo_tidy finds the tracked task files (REPORT-*, REVIEW-RESULT.md: drop them at the merge).
- The fifth (test_cfg7_completeness) failed since 1.4.2 (`mtp_pack`, `pack`) and is right again.
- How the tools/ set was run: whole on 7706bb3c7c, where it showed two of my own slips in texts of saguaro.py; then again on 380216baa5, one process per
  test file. There four files failed only because of that way of running (Ctrl-C ignored in the background, a shared tree) and pass alone.
  The serve/ set ran on 7706bb3c7c; after it came the C++ change and those texts in saguaro.py.
- With the CPU engines set: serve.test_model_host + tools.test_host_config, 81 run, 0 failed, 2 skipped. ctest: 11 of 11
  (host loop, pictures, devices, place, e2e, fake cards; Glimmer's place, fake host, graphs; both fixture sets).
- HIP syntax check of the two changed C++ files (ROCm 7.1 headers): clean. The check needs its --rocm folder; the 673-file sweep was not run.

## Not proven here, needs a real machine

1. Tesla P40, Glimmer and NemoChonk with `"gpu": [1], "devices": [1]`: `./saguaro.sh --update` must print a real verdict (no "cannot answer
   the plan check", no exit 134) and end well. The same on cards 2,3 of a four-card machine, and once on AMD.
2. The CUDA and the HIP build: `CUDA_VISIBLE_DEVICES=1 saguaro-model --plan --json --settings-file <config> --devices 1` must print the one line and
   exit 1. No CPU test reaches the destructor's half of the fix (the CPU build selects no card). No CUDA build was made here.
3. `./saguaro.sh --gpus 0` over a 1.4.1 config of card 1: loads on card 0.
4. Models page: switch Qwen -> Glimmer -> NemoChonk -> Qwen; Context slider on both; answers at once and Drafting off / on, each after a restart.

## Left as it is

- A config with "copies" is still planned as one engine over all its cards; tools/copies_plan.py plans it copy by copy.
- "copies" with another number of cards: the page refuses and says why; a start with `--gpu` drops "copies" and says so.
- `"gpu": [1], "devices": [0]` and a config that names one card twice are left as written.
