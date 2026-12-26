# FIX-REPORT: start-stamp-143 review fixes

Base: `b420e1e66a` (Review: start-stamp-143). CPU only: no card run, no engine build, no GPU test binary,
no CUDA/HIP build (no `.cu`/`.cpp`/`.hpp`/CMake file changed — Python and generated-shell only). Work stayed
in this worktree; scratch/test temp files under `scratch/` as the tests do.

## Findings

### High — `stock-start` on a multi-card host never starts the picked config on card 0 — fixed (`9ad7d82783`)

`tools/release_gate.py:_step_stock_start` now runs two full start/chat/stop cycles on a host with a second
card: the picked config first, as picked, then the `gpu: [1]` copy (`stock-start-second-card.json`) made
after the first cycle's stop, with `rc` accumulating across both cycles. Single-card hosts still run exactly
one cycle. `tools/test_release_gate.py` now asserts both starts on mangonel (two `setsid` starts, two chats,
four `kill -- -"$started"`, first-cycle echo before the second-card copy before the second-cycle echo) and
exactly one start on mortar. The docstring was corrected to match ("two full start/chat/stop cycles, the
first never replaced by the second").

### Medium — engine-rebuild start does not refresh the picture reader — fixed (`7b58acd9fc`)

`refresh_engine()` in `saguaro.py` now calls `refresh_start_vision(cfg)` after a successful
`_rebuild_engine_from_meta()` on both rebuild exits: the `rebuild` verdict (`saguaro.py:3927`) and the
`unknown` shared-record fallback (`saguaro.py:3943`), matching the `current` and shared-record-current paths.
A failed build still stops inside `_rebuild_engine_from_meta()` before the refresh. For Metal,
`refresh_start_vision` returns early as before (`refresh_metal_inputs` already ran), so no Metal behaviour
changed. Two tests in `tools/test_start_stamp.py` pin both rebuild paths calling the refresh.

### Low — `_port_free()` runs with `$PORT` unset on the stock-start timeout path — fixed (`9ad7d82783`)

`PORT={a.port}` is now assigned immediately after `_config_pick(a)`, before the first start block (and before
any `_port_free()`), instead of in the chat block. Tests assert `PORT=8091` precedes the first `setsid` start
and the first `lsof -ti ":$PORT"` expansion, on both multi-card and single-card hosts.

### Low — no supervisor line when a start builds only the picture reader — fixed (`00f31b126d`)

`refresh_vision()` takes a new `at_start` flag, passed only by `refresh_start_vision()`; when a build really
happens at a start it prints `say_building_soon("picture reader")` ("Building the picture reader first
(a few minutes) - a supervisor … run --update first, then start.") before compiling, instead of only the
"compiling what changed" line. `--update` (no flag) prints no supervisor line. `say_building_soon()` now
takes `what="engine"` by default, so the engine/ik2-metal wording is unchanged. Tests pin both: a vision-only
build at a start prints the supervisor line; a vision build via `--update` does not. Metal's reader path
(`refresh_metal_inputs`) was left as the review scoped it — it does not go through `refresh_vision`.

No other nits were listed in the review; the "Checked, no finding" items were not changed.

## Tests run (CPU only, one module at a time, all passing)

- `tools.test_start_stamp` — 14 OK (was 10; +2 rebuild-refresh, +2 vision supervisor line)
- `tools.test_build_stamp` — 41 OK
- `tools.test_maya_refresh_targets` — 3 OK
- `tools.test_update_check` — 12 OK; `tools.test_shared_build_clean` — 14 OK (run separately)
- `tools.test_maya_hip` — 67 OK; `tools.test_maya_metal` — 28 OK
- `tools.test_setup_qwen4` — 131 OK; `tools.test_update_cli` — 86 OK
- `tools.test_release_gate` — 224 OK (including the `bash -n` checks of generated steps)

## GPU tests left for the manager (not run here)

- Real start after `--update` on a card (the original symptom: no rebuild on the next start).
- A start that must build (missing/stale per-target stamp) on each backend: cuda, hip, intel, metal —
  including the supervisor one-line warning.
- Picture-reader rebuild at a start on a non-Metal backend, including a rebuild-after-engine-rebuild start
  and a stale reader with missing llama sources.
- `stock-start` on mangonel (card 0 and card 1), mortar, paul, mac, win (with a GPU).
