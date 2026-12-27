# hunt-setup-143 — setup, update, configs, plans

Base: `saguaro/q1-merge-142d`, hunt tip `f637beddfd`. CPU only: no engine with a real model, no server on a used port, no GPU runs. Scope read: `git diff v1.4.2...f637beddfd -- saguaro.sh setup.py saguaro.py tools/ families/` (32 files, +2190/−222), plus the code around each change. No `BLOCKED.md` was needed.

## Proved findings, worst first

### 1. `--update` never rebuilt Glimmer's `vision-glimmer` reader — fixed
- **What a user would see:** after an update that changed the picture reader's source, Glimmer's engine rebuilt but `vision-glimmer` stayed stale; pictures kept running the old reader.
- **Where:** `saguaro.py:4400` (`refresh_vision`) and `saguaro.py:5296` (`do_update`, reader backup at `saguaro.py:5525`). Both only looked at a config's `"vision"` dict; a Glimmer config names the reader as top-level `"vision_exe"` + `"mmproj"` (`tools/glimmer/setup.py:303-308`).
- **How to show it:** `tools.test_update_cli.VisionRefresh.test_a_glimmer_vision_exe_whose_stamp_is_stale_is_compiled_again` — failed before the fix (`0 != 1` compiles), passes after.
- **New in 1.4.3** (the Glimmer pictures port). **Fixed** in `3c5d7f5931` (`refresh_vision` gains a `glimmer` kind; `do_update` backs up `GLIMMER_VSTAMP` and rolls back like other readers), plus the cfg7 pin in `f51b559eba`.

### 2. `compile_vision_glimmer` did not migrate a non-Ninja build folder — fixed
- **What a user would see:** `--setup`/`--update` died in `ninja_defs()` on a `build-vision-glimmer` created by another generator, with a message falsely claiming `--setup`/`--update` migrates it. The other two readers migrate their folders.
- **Where:** `saguaro.py:12693` (`compile_vision_glimmer`); migration now at `saguaro.py:12702`, `12739`, `12742`, `12744`.
- **How to show it:** `tools.test_update_cli.VisionReaderFolderMigrates.test_the_glimmer_reader_migrates_the_same_way` and `.test_a_failed_glimmer_build_puts_the_folder_back` — both raised `SystemExit: 1` before the fix, pass after.
- **New in 1.4.3.** **Fixed** in `56a89828cb` (mirrors `compile_vision`/`compile_vision_qfn`).

### 3. `tools/qfn/speed.py` left a config's `--batch=N` next to the pinned `--batch 1` — fixed
- **What a user would see:** a sweep config carrying `--batch=4` (the `=` form) reached the engine alongside the pinned `--batch 1`, so the sweep's batch was not pinned. House configs use the separate form, so this is tool-only. The new separate-form stripper introduced it.
- **Where:** `tools/qfn/speed.py:27` (`engine_cmd`); fix at `tools/qfn/speed.py:39`.
- **How to show it:** `tools.test_speed_kl_fake_engine.SpeedFakeEngine.test_engine_cmd_drops_a_batch_equals_form_too` — failed before the fix, passes after.
- **New in 1.4.3.** **Fixed** in `eb002222c6` (test filter corrected in `9c8244315f`).

## Unproven (reading only, not counted)

- `tools/release_gate.py:322` (`_hold_take_script`), `:330` (`_hold_owned`), call at `:2894`: the take-hold script checks-then-touches, so two concurrent runs can both print "created" and the second run's `rm` can unhold the first's hold. A TOCTOU race; no deterministic failing test was run.
- `serve/model_host.py` `seen_devices()`: a scalar `devices` would be misread, but no shipped config writes one.
- `plan_only_overallocated()`: empty `devices` is treated as all-ok (pre-existing, outside the diff's core).
- `set_up_glimmer()` builds the vision reader even for text-only packs; `compile_vision_glimmer()` writes its stamp even when the exe is missing (same pattern as the other readers).
- `tools/card_tests/rc2_window/loads.py` `verify_evidence()`: forward-only 12-line window — a future marker growing past it fails safe (both sides load). All five shipped cites resolve.
- `tools/release_gate.py` partial-merge (`--only`/`latest_by_host`) and `tools/old_compiler_check.py` disk-full handling looked conservative/sound on reading.

## Tests run (one module at a time, venv Python)

- `tools.test_update_cli` — 88 OK (includes `VisionRefresh` 7 OK and `VisionReaderFolderMigrates` 8 OK).
- `tools.test_release_gate` — 236 OK.
- `tools.test_old_compiler_check` — 27 OK.
- `tools.test_speed_kl_fake_engine` + `tools.test_setup_glimmer` + `tools.glimmer.test_setup_pictures` — 49 OK.
- `tools.qwen4.test_long_ctx_check` — 48 OK.
- `tools.card_tests.test_nc_paths` — 15 OK.
- `tools.test_setup_menus` — 17 OK; `tools.test_cfg7_completeness` — 15 OK.

## Builds and owed GPU tests

- No HIP `-fsyntax-only` or CUDA build was run. `tools/glimmer/vision/glimmer_vision.cpp` is host-only (no HIP/CUDA part), and the hunt fixes are Python-only; `compile_vision_glimmer`'s real CUDA/HIP configure is exercised only on a card host.
- Owed to the manager (GPU/card): a real `--update` rebuild of `vision-glimmer` after a source change; migration of a non-Ninja `build-vision-glimmer` on CUDA and HIP hosts; a `speed.py` sweep with a `--batch=N` config against a real engine; card runs of the `release_gate` hold and `rc2_window` steps.
