# Review: start-stamp-143 (re-review after fix commits 9ad7d82783, 7b58acd9fc, 00f31b126d, c8c6959fe2)

VERDICT: MERGE

## Prior FIX-FIRST findings — all fixed

### High — `stock-start` on a multi-card host never started the picked config on card 0 — fixed

`tools/release_gate.py:1402-1415` (`_step_stock_start`) now runs two full start/chat/stop cycles on a
multi-card host: the picked config first, as picked, then the `gpu: [1]` copy made after the first cycle's
stop, with `rc` accumulating. Single-card hosts still run one cycle. `tools/test_release_gate.py:261-275`
asserts two `setsid` starts, two chats, four kills, and first-cycle echo before the second-card copy before
the second-cycle echo. Verified by re-running `tools.test_release_gate` (224 OK, including `bash -n`).

### Medium — engine-rebuild start did not refresh the picture reader — fixed

`refresh_engine()` in `saguaro.py:3926-3927` (rebuild verdict) and `saguaro.py:3942-3943` (unknown
shared-record fallback) now call `refresh_start_vision(cfg)` after `_rebuild_engine_from_meta()`. The
build helpers fail with `fail()` (which exits) on a failed build, so the refresh only runs on success.
Metal is unchanged (`refresh_start_vision` returns early; `refresh_metal_inputs` already ran at
`saguaro.py:3915-3916`). Pinned by the two new tests in `tools/test_start_stamp.py` (rebuild and unknown
fallback).

### Low — `_port_free()` ran with `$PORT` unset on the timeout path — fixed

`PORT={a.port}` is now assigned at `tools/release_gate.py:1405-1406`, immediately after `_config_pick(a)`
and before any start block; tests assert it precedes the first `setsid` start and the first
`lsof -ti ":$PORT"` expansion on both host kinds.

### Low — no supervisor line when a start built only the picture reader — fixed

`refresh_vision()` takes `at_start` (`saguaro.py:4448`), passed only by `refresh_start_vision()`
(`saguaro.py:3961`); when a build really happens at a start it prints
`say_building_soon("picture reader")` (`saguaro.py:4483-4484`) before compiling, after the missing-llama
check, so no line prints when no build happens. `--update` passes no flag and prints none. Pinned by two
new `tools/test_start_stamp.py` tests.

## Findings

None. No correctness bug, lock, thread, or stdout-interleaving issue; no feature-OFF path exists in this
change (no toggle was added, so the byte-identical-off requirement does not arise).

## Plan conformance

| Item | Status |
|---|---|
| 1. One truth at start (per-target verdict, all back ends incl. picture readers) | done (`d2cf38cf86`, reader refresh on rebuild paths fixed in `7b58acd9fc`) — `refresh_engine` decides on `engine_stamp_verdict` (`saguaro.py:3917-3928`), `current` skips the build however stale `MAYA-BUILD.json` looks, `rebuild`/`unknown` go through `_rebuild_engine_from_meta` (`saguaro.py:3966-4014`) preserving cuda/hip/intel/metal and the absent-compiler/absent-source refusals; non-Metal starts refresh the reader via `refresh_start_vision` |
| 2. Never start a mismatched engine; test each wrong-stamp way | done (`d2cf38cf86`) — other-target record (`tools/build_stamp.py:190-191`), absent binary / binary older than its stamp (`saguaro.py:4053-4061`, `stamp_binary_stale` at `saguaro.py:4066-4075`), other options, moved source, ik2-metal stale binary (`saguaro.py:16129-16136`); each covered in `tools/test_start_stamp.py` |
| 3. `--update` leaves nothing to build; names configs it cannot build | done (`60d33d8103`, `3254f1b633`) — `do_update` uses the hardened verdict with the aside treated as the binary (`saguaro.py:5590`); a stale reader with gone llama sources now returns `False` from `refresh_vision` (`saguaro.py:4479-4482`) so the config is named as failed (`saguaro.py:5624-5625`); never-built readers still left to setup |
| 4. Build start says so in one line incl. supervisor limit | done (`d2cf38cf86`, vision-only build fixed in `00f31b126d`) — `say_building_soon()` (`saguaro.py:3946-3951`) at every engine/ik2-metal build and at vision-only builds at a start |
| 5. Gate: stock `./saguaro.sh` start, one config on a non-first card where two exist | done (`cc5ae616c8`, card-0 cycle restored in `9ad7d82783`) — `stock-start` is the first model step after `update` (`tools/release_gate.py:565`), fresh `./saguaro.sh --config "$CFG" --port <gate port>` waited on `/health` with one chat and stopped (`tools/release_gate.py:1354-1415`); on multi-card hosts both card 0 and `gpu: [1]` run; win form uses `saguaro.py` and skips without a card |
| Tests for all of it + existing update/setup/stamp/gate tests | done — all modules below re-run and pass; no assertion weakened (the `test_maya_hip`/`test_maya_refresh_targets` updates adapt fixtures to the per-target stamp the new code requires; `test_build_stamp.py:199` adds the binary a current verdict now needs) |

Rules checked: D-069 (brief); SPEC-saguaro.md is absent from this worktree, so no SPEC rule ids could be checked beyond the VER-6 review-lint format used here.

## Checked, no finding

- No `serve/qfn_engine.py` change (absent from the diff); no GPU/CUDA/HIP source changed (no
  `.cu`/`.cpp`/`.hpp`/`CMakeLists.txt` in the diff), so no CUDA build or HIP `-fsyntax-only` check
  applies — none was run, and no GPU test binary or engine was run. No locks, threads, or stdout
  interleaving changed; no paths outside the repo and no secrets in the diff (the `/opt/rocm` fallback
  and `/tmp` test fixtures are pre-existing lines).
- D-069: the second-card decision uses the `HOSTS` card count (`tools/release_gate.py:1348-1351`), not a
  card product name.
- The push step, if any, is satisfied by local commits per the brief (manager pushes finished branches).

## Tests run (CPU only, one module at a time, all passing)

- `tools.test_start_stamp` — 14 OK
- `tools.test_build_stamp` — 41 OK
- `tools.test_maya_refresh_targets` — 3 OK
- `tools.test_update_check` — 12 OK; `tools.test_shared_build_clean` — 14 OK (run separately)
- `tools.test_maya_hip` — 67 OK; `tools.test_maya_metal` — 28 OK
- `tools.test_setup_qwen4` — 131 OK; `tools.test_update_cli` — 86 OK
- `tools.test_release_gate` — 224 OK

## GPU tests left for the manager (not run here)

- Real start after `--update` on a card (the original symptom: no rebuild on the next start).
- A start that must build (missing/stale per-target stamp) on each backend: cuda, hip, intel, metal —
  including the supervisor one-line warning.
- Picture-reader rebuild at a start on a non-Metal backend, including a rebuild-after-engine-rebuild start
  and a stale reader with missing llama sources.
- `stock-start` on mangonel (card 0 and card 1), mortar, paul, mac, win (with a GPU).
