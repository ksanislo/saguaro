# REPORT-chat-restore-direct-145: a saved chat comes back without existing twice in RAM

Branch `saguaro/q1-chat-restore-direct-145`, base `a13b49abf2` (tip of `saguaro/q1-int-145-prep`). No card of any
kind was used: no GPU test binary, no engine start, no `nvidia-smi`/`rocm-smi` load. Every build, test and log is
under `./scratch/`; relative paths only; no `cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents;
nothing pushed. The switch is off by default and stays off until a card run measures it (ref/RULES.md).

The measured failure this fixes (PLAN, 1.4.4-rc1 gate, Paul's P40, 32 GB RAM): a 329,611-token chat after a
restart put the whole 5.0 GB file into `Record::parked` and then wanted the 3.39 GB `kv_q8` place beside it -
8.4 GB against 7.8 GB of room - so "no memory for part kv_q8", ERR-2 after 120 s, every retry the same. While the
chat grew it fitted: it existed once. The restore is what made it exist twice.

## What changed

`Store` now reads a saved chat straight back into its places instead of parking the whole file in RAM beside them.
The loop thread takes every region first (memory first: `take_places`); the store's reader threads then read each
part's file bytes directly into those places through at most 64 MiB of staging (`fill_piece`), on the same reader
threads `fetch` already uses. A pinned in-place host part lands in its host tier, a card part in its region, piece
by piece - never a whole part when the room is short. A shortage before the read leaves the record on its file; a
read that fails, or whose bytes do not match, gives the place back (`service`). The file is no longer held in
`parked` while the places fill, so the chat exists once.

Files: `runtime/conv/src/store.cpp`, `runtime/conv/include/saguaro/conv/store.hpp`,
`runtime/conv/include/saguaro/conv/session_io.hpp` (`Fetch::direct`), `runtime/sched/src/host_loop.cpp` (the
host-loop side: `open`/`open_with_root` hold a queued fetch; `hold`'s stuck path is the D-060 read-again),
`app/model_host/host_main.cpp` (the switch), `docs/SETTINGS.md` (the hand-written row), and the two tests below.

## Steps - one commit per step (2+3+4 merged, and why)

- `db827d056d` step 1 - the test that shows it (`qfn_store_test.cpp`) + `StoreConfig::restore_direct`. Red until
  the mechanism lands: with the switch on and one copy fitting but two not, the restart's `make_resident` failed.
- `2076758064` steps 2-4 - the mechanism (`store.cpp`, `session_io.hpp`, the `store.hpp` declarations).
- `31b49a0e0e` step 5 - the D-060 read-again (`host_loop.cpp`) + its test (`host_loop_test.cpp`).
- `777b4497f6` step 6 - the shared switch (`host_main.cpp`) + the `docs/SETTINGS.md` row.

Steps 2, 3 and 4 landed as one commit, not three. An intermediate where only the pinned in-place host parts went
direct would leave a record whose `views` and `parked` disagree - the card parts still parked, the host parts not -
a state `settle()` or `save()` could half-write. The mechanism is one read path; splitting it would commit a
half-direct store that no test covers and no run would want. Step 4's checks (the file's identity, checksums,
`older` saves, a `rollback` below the end, a cancelled request while the read runs, two chats coming back at once)
are the step 1 test and hold unchanged - they are in `db827d056d` and pass against the mechanism.

## The ctest set (run one at a time, CPU only)

- `qfn_store_test` - OK. The new section drives a store whose `host_free`/`keep_bytes` let one copy fit and two
  not: save, reopen, `make_resident`. Off, it fails there; on, the chat comes back byte-identical within the bound
  (G4 round-trips every part), in place and across two chats at once, and the kept checks (identity, a checksummed
  byte flipped, `older`, rollback below the end, a cancel mid-read) hold.
- `host_loop_test` - OK. The step 5 case: a parked chat with no room ends with the error and `memory_ends` counts
  it without the switch; with it the row is read again from its prompt, generates the same tokens (`toy_greedy`),
  reuses no parked copy, and the record stays on its file.
- `store_test` - ok. `store_stress_test` - ok (the suite's budget met; seed/ fork count varies with timing, rc 0).
  These are the old path's regressions: `read_commit`'s bits loop was rewritten, so the append format, `older`,
  checksums and the crash/copy-fail mix are re-proven against it.

## Before/after peak RAM (from the test)

The test prints `one copy 72831040 B, the chat holds 78172288 B, the bound 97715360 B` - one copy of the chat is
69.5 MiB; with the switch on the chat holds 74.6 MiB in RAM (about one copy of itself plus region overhead), and
the bound is 93.2 MiB, set so one copy fits and two do not (2 x 74.6 = 149 MiB > 93.2). Off, the same tight store's
`make_resident` fails: the file would be parked whole (69.5 MiB) beside the places filling (~74.6 MiB) - the two
copies the bound refuses. On, the file is read into the places and never parked beside them, so the peak is the
places alone. At the plan's scale that is the difference between the 3.39 GB places and 8.4 GB.

## Gates

- HIP (`tools/hip_syntax_check.py`): the static scan (the beta.11 `strata_exec` class) is clean; the one-time
  configure wrote a 758-entry database. Rather than the 668-file sweep (left to the manager), the two changed
  headers were reached through the database's own include graph: 7 compile entries (5 distinct files - `store.cpp`,
  `session_io.cpp`, `host_loop.cpp`, `engine_server.cpp`, `host_main.cpp`) reach them, and all 7 are
  `-fsyntax-only` clean for gfx1201. The headers carry no entry of their own (a header is checked through every TU
  reaching it); the changed test programs are absent from the database (`MAYA_BUILD_TESTS=OFF`), so they have no
  HIP part. `engine_server.cpp` reaches the headers through `engine_server.hpp` -> `host_loop.hpp`; no engine or
  host-family source includes the conv headers or either bridge.
- CUDA (`nvcc 13.1`, `-DCMAKE_CUDA_ARCHITECTURES=75`, `-DMAYA_GGML_DIR` the toolchain pin, tests off, `nice -n 10`
  `-j 6`): `saguaro-model` built rc 0 (162 targets), compiling all four changed sources into `saguaro_host` and
  linking. The one warning from a changed file is `store.cpp` `points_fit`'s unused parameter - pre-existing at the
  base (`store.cpp:1441`, a function this diff does not touch; the line moved to 1533 by the added lines). The only
  other warnings are in files not touched (`src/core/weights.cpp`, `models/nemochonk/moe/moe_cpu_lane.cpp`).
- RULES env-switch procedure (12-28): the read sits in `app/`, which `check_env_ban`'s C++ scan (`src/`,
  `engines/`) does not cover - as `SAGUARO_HOST_RECENT_S` and `SAGUARO_HOST_WINDOW_GROWS`' reads do not - so
  `config/env_reads_allow.txt` carries no entry for it (none of its 2357 lines is an `app/` read).
  `gen_env_switch_table.py` run leaves `serve/env_switches.py` unchanged (`--check` rc 0). `docs/SETTINGS.md`'s
  hand-written SAGUARO_* table - the one the generated settings.toml section leaves to hand - gains the row beside
  the other host switches; `gen_settings_doc --check` rc 0. Checks: `check_env_ban.py` rc 1 on its one pre-existing
  site (`tools/gate/small_ram.py:677`, present at the base, not this branch's); `serve.test_legacy_env_warn` 18 OK
  and `tools.test_settings_doc` 5 OK under the venv python.

## What a card run must show (left to the manager)

- P40: the same 329,611-token chat after a restart, `SAGUARO_RESTORE_DIRECT=1` - it comes back where it ended with
  ERR-2 today, and the restore's peak RAM is the places, not places + the whole file.
- mortar: a 1M chat, time to first word not worse than the parked path (the direct read trades a whole-file park
  for piecewise file reads; first word must not regress).
- The full HIP sweep (668 files) and the full CUDA builds, which integration runs once.
- The switch is off until those measure it; turning it on is a one-line env change, no family name in the code.

## Notes and open questions

- `read_file`'s direct path is guarded: a part goes direct only when it is not per-cell, or its file runs equal its
  region runs. A host-only non-pinned per-cell part with `blocks > 1` writes its region's raw prefix, which
  `fill_piece` would misread, so those still stage as before. A card run under real memory pressure is where a
  per-cell part of that shape, if one exists, would show.
- The 64 MiB staging (`kStage`) is the plan's figure, not a measured optimum; a card run could price a smaller or
  larger piece.
- The region overhead in the test (holds 74.6 MiB against a 69.5 MiB copy, ~5 MiB) is `cells_for`' padding; it is
  the same overhead the grown chat pays, not new.
- This report is committed named-path `-f` past the shared git-dir exclude, the standing pattern: it stays in this
  branch's own history and the manager's merge drops it (ref/RULES.md: report files are not committed into the
  branch's tree). `tools/test_repo_tidy.py` will flag the tracked report at this tip, as it did the prior
  integration's; that is the disclosed house pattern, not a new red.
