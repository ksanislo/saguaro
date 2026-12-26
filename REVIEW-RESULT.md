# Review: start-stamp-143

VERDICT: FIX-FIRST

## Findings

### High — `stock-start` on a multi-card host never starts the picked config on card 0

`tools/release_gate.py:1362-1366` (`_step_stock_start`): when `host_has_second_card(host)` is true, the generated
script rewrites the picked config to `gpu: [1]` and reassigns `CFG` before the single start block at
`tools/release_gate.py:1409-1411`. There is only one start, so on mangonel the gate exercises card 1 only — the
docstring (`tools/release_gate.py:1357-1359`: "also … started on card 1 as well") and
`REPORT-start-stamp-143.md:27` claim both. The card-0 stock start that every other host gets is lost exactly on the
host the second-card run was added for. The new test `tools/test_release_gate.py:257-263` only asserts the
`gpu=[1]` string is present, not that two starts run. Fix: run the picked config first, then the card-1 copy (two
start/chat/stop cycles, or loop), and assert both starts in the test.

### Medium — engine-rebuild start does not refresh the picture reader

`saguaro.py:3924-3927` returns immediately after `_rebuild_engine_from_meta()` on a `rebuild` verdict, without
`refresh_start_vision()` (the `current` path at `saguaro.py:3918-3920` and the shared-record-current path at
`saguaro.py:3938-3940` do refresh it). A start that rebuilds the engine but leaves a stale/missing reader can
therefore start on a reader from another source, contrary to `refresh_start_vision`'s own contract
(`saguaro.py:3952-3961`). Pre-existing behaviour, but plan item 1 names the picture readers as part of "all back
ends". Refresh the reader after a successful engine rebuild (or state why the engine rebuild covers it).

### Low — `_port_free()` runs with `$PORT` unset on the stock-start timeout path

`tools/release_gate.py:1384-1390`: the timeout branch calls `_port_free()`, which expands `$PORT`
(`tools/release_gate.py:1284`), but `PORT={a.port}` is only assigned later, in the chat block
(`tools/release_gate.py:1392`). On timeout the port-free check is a no-op (`lsof -ti ":"`). Set `PORT` before the
start block (as `_server_up`, `tools/release_gate.py:1247`, does).

### Low — no supervisor line when a start builds only the picture reader

Plan item 4's one line (`say_building_soon`, `saguaro.py:3944-3949`) is printed for engine and ik2-metal builds,
but a vision-only build via `refresh_start_vision` / `refresh_vision` (`saguaro.py:4480`) prints only its own
"compiling what changed" line. Harmless, but the supervisor warning does not cover every build a start can do.

## Checked, no finding

- Per-target verdict at start (`saguaro.py:3917-3941`): `current` skips the build however stale the shared
  `MAYA-BUILD.json` looks; `rebuild` goes through the preserved `_rebuild_engine_from_meta` branches (hip / intel /
  metal / CUDA, missing-compiler and missing-source `#805` refusals intact at `saguaro.py:3969-4012`); `unknown`
  falls back to the shared record including the M1 answer (`saguaro.py:3928-3941`). Metal's GLM target is safe:
  `select_build_backend("metal")` names the program `maya-metal` (`saguaro.py:1085`), which
  `tools/build_stamp.py:67` maps to the `maya-metal.stamp` that `compile_engine_metal` writes
  (`saguaro.py:3814`).
- Stamp hardening: other-target record (`tools/build_stamp.py:190-191`), missing binary / binary older than its
  stamp (`saguaro.py:4054-4061`, `saguaro.py:4068-4075`), and the same staleness rule for ik2-metal
  (`saguaro.py:16127-16136`); `do_update`'s aside is treated as the binary (`saguaro.py:5585`).
- `--update`: stale reader with missing llama sources now returns `False` from `refresh_vision`
  (`saguaro.py:4475-4479`), so `do_update` names the config (`saguaro.py:5619-5620`); a never-built reader is
  still left to setup when `build_missing` is false (`saguaro.py:4459`).
- No `serve/qfn_engine.py` change (it is absent from the diff, as required); no paths outside the repo and no
  secrets in the diff; no locks, threads, or stdout interleaving changed; no weakened assertion — the
  `test_maya_hip.py` / `test_maya_refresh_targets.py` updates adapt the fixtures to the per-target stamp the new
  code correctly requires, and `test_build_stamp.py:199` adds the binary a current verdict now needs.
- D-069: the second-card decision uses the `HOSTS` card count (`tools/release_gate.py:1351`), not a card product
  name. No GPU / CUDA / HIP file changed (no `.cu`/`.cpp`/`.hpp`/CMake in the diff), so no CUDA build or HIP
  `-fsyntax-only` check applies; none was run, and no GPU test binary was run.

## Plan conformance

| Item | Status |
|---|---|
| 1. One truth at start (per-target verdict, all back ends incl. picture readers) | done (`d2cf38cf86`) — see Medium finding on the rebuild path |
| 2. Never start a mismatched engine; test each wrong-stamp way | done (`d2cf38cf86`) |
| 3. `--update` leaves nothing to build; names configs it cannot build | done (`60d33d8103`, `3254f1b633`) |
| 4. Build start says so in one line incl. supervisor limit | done (`d2cf38cf86`) — see Low finding (vision-only build) |
| 5. Gate: stock `./saguaro.sh` start, one config on a non-first card where two exist | missing — second-card start replaces, not follows, the card-0 start (see High finding) |
| Tests for all of it + existing update/setup/stamp/gate tests | done — all modules below pass |

Rules checked: D-069 (brief); SPEC-saguaro.md is absent from this worktree, so no SPEC rule ids could be checked beyond the VER-6 review-lint format used here.

## Tests run (CPU only, one module at a time)

- `tools.test_start_stamp` — 10 OK
- `tools.test_build_stamp` — 41 OK
- `tools.test_maya_refresh_targets` — 3 OK
- `tools.test_update_check` + `tools.test_shared_build_clean` — 26 OK (run together; both pass)
- `tools.test_maya_hip` — 67 OK
- `tools.test_maya_metal` — 28 OK
- `tools.test_setup_qwen4` — 131 OK
- `tools.test_update_cli` — 86 OK
- `tools.test_release_gate` — 224 OK

GPU tests left for the manager (as listed in `REPORT-start-stamp-143.md:41-45`): real start after `--update` on a
card; build-needing starts on cuda/hip/intel/metal; picture-reader rebuild at a start; `stock-start` on mangonel
(card 0 and card 1), mortar, paul, mac, win.
