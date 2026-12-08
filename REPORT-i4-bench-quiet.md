# REPORT-i4-bench-quiet

Plan: `PLAN-i4-bench-quiet.md` - issue #4 comment 7498378448 (Bg983HjPD992, 2x P40, 1.3.4): `--bench`'s
quiet check is strict - another process holding 148 MiB on GPU 0 (an image server) makes it refuse the run.
The plan: a size threshold (e.g. under 1 GiB and under 5% util = note it and go on), a `--bench-anyway`
flag, and the report says what was there. Tests: CPU. Base: saguaro/dev (`ec20e9978`).

No GPU was touched: no CUDA/HIP binaries, no engine, no `nvidia-smi` / `rocm-smi` run. Everything below is
CPU-only tests on fakes. `serve/qfn_engine.py` was not touched (the generated file needs no regeneration:
no engine source changed).

## What changed

### `tools/maya_bench.py` (the speed-test standard's quiet check)

- New constants `SMALL_MIB = 1024` and `SMALL_UTIL_PCT = 5` (the plan's example numbers, named).
- New `small_holder(mib, util)`: a compute app holding under `SMALL_MIB` MiB on a card under
  `SMALL_UTIL_PCT` % busy is a note, not a refusal. A figure that is missing (no per-app memory figure, no
  util reading for the card) is no claim of small: strict there, as ever.
- New `quiet_notes(noted)`: one report line per noted holder, e.g.
  `GPU 0 also held by pid 4242 python3 - under 1024 MiB and the card under 5% busy: noted, not refused`.
- `gpus_busy_nvidia` now answers `(busy, noted)` - both `[(index, why)]` - instead of one list. The split is
  per compute-app row (named or `[Not Found]`, Linux and Windows alike, so the container wording of issues
  #1/#3 keeps working). The card-level readings are unchanged and still refuse: 20%+ busy, and on Windows
  more than `DESKTOP_MIB` in use by other programs.
- `machine_quiet` / `wait_quiet` take an optional `notes` list the caller keeps; each check sets it to that
  check's notes (`notes[:] = ...`), so a wait loop ends with the machine as it found it at the last look.
  Their return values are unchanged (the reasons; `[]` = quiet).
- New `anyway_asked(flag)`: `--bench-anyway` or `SAGUARO_BENCH_ANYWAY=1` - the run goes on whatever the
  machine holds.

### `saguaro.py` (`bench()` and the CLI)

- `bench(..., anyway: bool = False)`.
- The quiet gate: with `anyway`, one `machine_quiet` look (no waiting for a quiet machine), its findings
  warned on the console (`not quiet, going on anyway: ...`); without it, `wait_quiet` and the refusal are
  exactly as before. Noted small holders are said either way (`noted, not refused: ...`).
- The report says what was there: `saguaro-bench.txt` gains the noted-holder lines and - with `--bench-anyway`
  - `not quiet, run anyway (--bench-anyway): <finding>` lines. They join the file after the smoke / compare
  rebuild, so every `--bench` writes them (and the console echo of the report shows them too).
- CLI: `--bench-anyway` (argparse help; the `%%` renders as `5%`), carried to `bench()` through the same
  `more` dict as `--bench-lock-ok`.
- Unchanged on purpose: the "Saguaro is running (port ...)" refusal ahead of the gate (the install's own
  server holds the memory the benchmark needs), and `take_locks` (a lock another run holds still stops the
  run unless `--bench-lock-ok` - `--bench-anyway` is about the machine's load, not about two benches).

### `docs/SETUP.md`, `CHANGELOG.md`

- The `--bench` row now names `--bench-anyway` / `SAGUARO_BENCH_ANYWAY=1` and the small-holder note;
  CHANGELOG's "Saguaro 1.3.5 (unreleased)" carries the entry.

### `tools/test_bench.py`

- The quiet-check tests follow the `(busy, noted)` answer (the issue #1/#3 container wording tests are
  unchanged inside it).
- `test_busy_gpus_linux_stays_strict` becomes `test_busy_gpus_linux_notes_small_holders`: the threshold and
  its strict edges (1024 MiB is not under it, 5% is not under it, a missing figure is strict, the card's own
  45% still refuses).
- New `test_the_shared_boxes_image_server_is_noted_not_refused`: issue #4's own 148 MiB holder through
  `gpus_busy_nvidia` -> `quiet_notes` -> `machine_quiet` -> `wait_quiet` (quiet, with the note).
- New `test_bench_anyway` (flag and env var); `test_busy_gpus_windows_desktop` gains the small-holder pin
  (a 500 MiB image server on an idle Windows card is noted; the 5120 MiB job still refuses).

## Side effect worth knowing

`tools/maya_nightly.py`'s `busy_reasons` calls `machine_quiet` (no `notes`) and so inherits the threshold:
a nightly on a box with a small idle holder no longer reports BUSY for it. Its list return is unchanged, so
nothing else moved. `tools/test_nightly.py` passes unchanged.

## Tests run (CPU only, one module at a time)

| module | result | when |
| --- | --- | --- |
| `tools.test_bench` | 75 OK | after step 1, after the `saguaro.py` wiring, and at the final HEAD |
| `tools.test_maya_hip` | 65 OK | after the wiring (its `run_bench` drives `maya.bench` end-to-end against a mocked engine; `wait_quiet` patched to `[]`, the quiet path unchanged) |
| `tools.test_nightly` | 18 OK | after the wiring (`busy_reasons` -> `machine_quiet` is backward compatible) |
| `scratch/check_bench_anyway.py` (not committed) | 3/3 pass | end-to-end `maya.bench` against a mocked engine: (1) `anyway=True` on a not-quiet machine - runs on, `saguaro-bench.txt` carries the finding and the note; (2) `SAGUARO_BENCH_ANYWAY=1` alone - same; (3) without either - the refusal stands, unchanged words |
| `py_compile` `saguaro.py`, `tools/maya_bench.py`, `tools/test_bench.py` | clean | after each edit round |

## Commits (named paths, no attribution lines)

- `7b1069449` i4-bench-quiet 1 - `tools/maya_bench.py`, `tools/test_bench.py`
- `83a3b8b70` i4-bench-quiet 2 - `saguaro.py`
- `a7b044623` i4-bench-quiet 3 - `docs/SETUP.md`, `CHANGELOG.md`
- `e0a44f68b` i4-bench-quiet 4 - `tools/test_bench.py`
- `f119a1e57` i4-bench-quiet 5 - `saguaro.py` (the anyway look passes `lock_ok` through, as the waiting path does)
- this report, force-added past the shared `info/exclude` that names it (the house way); the PLAN stays uncommitted.

## GPU tests left to the manager (none run here)

1. On the reporter's box (2x P40, image server idling on GPU 0): `./saguaro.sh --bench` - expect the run to
   go on and `saguaro-bench.txt` to carry
   `GPU 0 also held by pid <n> <name> - under 1024 MiB and the card under 5% busy: noted, not refused`.
2. The same box with a real job on the card (over 1 GiB, or 5%+ busy): expect the refusal, unchanged, and no
   note line.
3. `./saguaro.sh --bench --bench-anyway` beside a real job: expect the run to start (the engine may OOM -
   that is the user's explicit choice) with the `not quiet, run anyway (--bench-anyway): ...` lines in the
   report.
4. Reality check on the parser against the live driver: the mocks use the documented nvidia-smi CSV shapes
   (`--query-compute-apps=...used_memory` figures, `utilization.gpu` readings); a real `nvidia-smi` output
   on the P40 box should be compared once (e.g. a `[Not Found]` row's MiB spelling) to confirm the
   `small_holder` figures arrive as plain numbers there.
5. `tools/card_tests/p40_sweep.sh` once more on the P40s, to confirm the sweep's own quiet gates are
   undisturbed by the threshold.

## Open questions

1. **The threshold numbers.** 1024 MiB / 5% are the plan's examples, now named constants
   (`SMALL_MIB`, `SMALL_UTIL_PCT`). The reporter's holder is 148 MiB; on a 24 GB P40 a 1 GiB idle holder is
   ~4% of VRAM. If the manager prefers other numbers (or per-backend ones), both are one-line changes.
2. **A holder that wakes up mid-run.** The check samples once: under 5% at that instant. A process that is
   idle at check time and busy during the run is no longer refused at the start (it was, strictly). The
   report says what was there at check time; a mid-run re-check would be new machinery - out of this plan's
   scope, and `--bench`'s medians carry a noise floor anyway.
3. **The note is text-report-only.** `saguaro-bench.json` (schema 1) and the result line's note field do
   not carry it. Easy to add if a script should read it; left out to keep the JSON schema stable.
4. **Issue #4's other complaints are out of this plan's scope** and were not touched: the `HOME: unbound
   variable` stop under `systemd-run` (line 179 of the reporter's script) and the fresh-install disk gate
   assuming 20 GB a run.
5. **`--bench-anyway` and the port check.** The "Saguaro is running (port N)" refusal ahead of the gate
   still refuses even with `--bench-anyway` (the install's own server holds the memory the benchmark
   needs; stopping it is the documented remedy). If the manager wants `--bench-anyway` to bypass that too,
   it is a one-line move - but it would let a bench start beside the live server it would collide with.