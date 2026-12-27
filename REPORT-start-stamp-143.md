# REPORT-start-stamp-143

Base: `saguaro/q1-rel-142` (v1.4.2). CPU only: no card run, no engine build. All work in this worktree; nothing outside it read or written except `/opt/llm/saguaro/.venv/bin/python` for Python (and `/data/llm/toolchains/rocm-7.1-syntax` was not needed — no HIP file changed).

## What changed

### Step 1 — one truth at start (`d2cf38cf86`)
- `refresh_engine()` (`saguaro.py`) now decides on `engine_stamp_verdict()` — the same per-target `build/<target>.stamp` verdict `--update` uses — instead of the shared `MAYA-BUILD.json` (`src` + `targets`). A `current` verdict starts without a build however stale the shared record looks (the 2026-12-26 symptom); a `rebuild` verdict runs the existing `MAYA-BUILD.json`-based build branches (missing compiler / missing sources still stop with the same #805 refusal); `unknown` falls back to the old shared-record logic, including the M1 "not one of this version's builds" answer.
- The build branches were factored into `_rebuild_engine_from_meta()`, preserving every backend (cuda, hip, intel, metal, `maya-metal`/`saguaro-qfn` targets) and the Mac's own-stamp `saguaro-ik2-metal` path.
- Picture readers at start: non-Metal backends now call `refresh_vision(..., build_missing=True)` via `refresh_start_vision()` when the engine is current or the shared record is current; a reader that cannot be built stops the start. Metal keeps `refresh_metal_inputs()`. `refresh_vision()` computes staleness before the missing-llama check, so a stale reader with gone sources returns `False` instead of silently passing (see Step 3).

### Step 2 — never start an engine that does not match the source (`d2cf38cf86`)
- `tools/build_stamp.py:verdict()`: a record whose `target` names another engine is `rebuild` (a stamp of another target copied beside this binary), and a stamp computed with other options is not current.
- `engine_stamp_verdict()`: a `current` stamp over a binary that is missing (`engine_outputs_missing`) or far older than its stamp file (new `stamp_binary_stale()`: stamp mtime > binary mtime + 3600 s — a build writes its stamp seconds after linking) is `rebuild`.
- `ik2_metal_current()` applies the same older-than-its-stamp rejection to the Mac engine.

### Step 3 — `--update` leaves nothing for the next start (`60d33d8103`, `3254f1b633`)
- `do_update()` already used `engine_stamp_verdict()` (now hardened) and rebuilds on `rebuild` / missing outputs / stale objects, and names failed and unchecked configs. The one gap fixed: a stale picture reader whose llama.cpp source is gone now makes `refresh_vision()` return `False`, so the update fails naming that config instead of leaving the next start to build it.
- Fix found by the test run: `do_update()` moves a running engine aside (`.update-running`) before the verdict; `engine_stamp_verdict(cfg, aside=...)` now treats the aside as the binary, so an up-to-date running engine moves back instead of rebuilding. (The stale-reader fix itself landed with Step 1's `refresh_vision` change; this commit adds its test.)
- A reader that was never built here is still left to the setup (as before); `refresh_vision`'s missing-reader early return is unchanged for `--update`.

### Step 4 — one line at a build start (`d2cf38cf86`)
- `say_building_soon()` prints, at the beginning of any start that really must build (engine or ik2-metal): "Building the engine first (a few minutes) - a supervisor with a short start time limit will stop this start before the model loads: run --update first, then start." Setup compiles do not print it.

### Step 5 — gate stock starts (`cc5ae616c8`)
- New `stock-start` step, first model step (right after `update`), on every non-win host: a fresh `./saguaro.sh --config "$CFG" --port <gate port>` — never an already-up server, never `serve/server.py` directly — waited for on `/health`, one chat, stopped. The win host gets the `saguaro.py` form, skipping without a card as its other model steps do.
- On hosts with a second card (`HOSTS["mangonel"]["cards"] = 4`; new `host_has_second_card()`), the step also starts a copy of the config with `"gpu": [1]` on card 1. `stock-start` joins `MODEL_STEPS`, so production is cleared around it like the other model steps.

## Files
- `saguaro.py` — `refresh_engine`, `_rebuild_engine_from_meta`, `say_building_soon`, `refresh_start_vision`, `refresh_vision`, `engine_stamp_verdict` (+ `aside`), `stamp_binary_stale`, `ik2_metal_current`, `do_update` (passes `aside`).
- `tools/build_stamp.py` — `verdict()` target-mismatch.
- `tools/release_gate.py` — `stock-start` / `stock-start_win`, `host_has_second_card`, `MODEL_STEPS`, `HOSTS` card count, steps order, docstring.
- Tests: new `tools/test_start_stamp.py` (10 tests); updated `tools/test_build_stamp.py`, `tools/test_maya_hip.py`, `tools/test_maya_refresh_targets.py`, `tools/test_setup_qwen4.py`, `tools/test_update_cli.py`, `tools/test_release_gate.py`.

## Tests run (CPU only, one module at a time, all passing)
- `tools.test_start_stamp` — 10 OK (current despite stale shared record; no stamp / missing binary / binary older than stamp / other target's stamp / moved source / other options → rebuild; unknown fallback; vision refresh on current start; ik2-metal stale binary).
- `tools.test_build_stamp` — 41 OK; `tools.test_maya_refresh_targets` — 3 OK; `tools.test_update_check` — 12 OK; `tools.test_shared_build_clean` — 14 OK.
- `tools.test_maya_hip` — 67 OK; `tools.test_maya_metal` — 28 OK; `tools.test_setup_qwen4` — 131 OK; `tools.test_update_cli` — 86 OK (after the aside fix; before it, `test_a_running_engine_that_is_up_to_date_moves_back` failed — the regression this caught); `tools.test_release_gate` — 224 OK (including `bash -n` syntax checks of generated scripts).
- No HIP or CUDA file changed (no `.cu`/`.cpp`/`.hpp`/CMake), so the HIP `-fsyntax-only` check and CUDA build were not needed. No GPU test was run or attempted.

## GPU tests left for the manager (not run here)
- Real start after `--update` on a card (the original symptom: no rebuild on the next start).
- A start that must build (missing/stale per-target stamp) on each backend: cuda, hip, intel, metal — including the supervisor one-line warning.
- Picture-reader rebuild at a start on a non-Metal backend, and a stale reader with missing llama sources.
- `stock-start` on mangonel (card 0 and card 1), mortar, paul, mac, win (with a GPU).

## Open questions
- `engine_outputs_missing` is checked inside `engine_stamp_verdict` and again in `do_update`; the duplication is harmless but could be consolidated.
- The "binary older than its stamp" rule uses a 3600 s grace against the stamp *file's* mtime. A build interrupted between link and stamp write, then resumed, would not trip it; a stamp file copied with preserved mtimes could. If real installs hit either, prefer recording a build timestamp in the stamp record.
- `stock-start` on the win host uses `saguaro.py` (there is no `saguaro.sh` on Windows), matching its `monitor`/`page` steps. The other win model steps still launch `tools/qwen4/*.py` directly; converting them to stock starts is a larger change left out.
- The gate's second-card start always uses card 1 with the picked config's other settings unchanged; a config that needs multiple cards or a different `layer_split` for a single card may need its own adjustment.
