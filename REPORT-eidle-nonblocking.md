# REPORT - eidle-nonblocking (1.3.5): the elastic-idle save off the batch thread

Plan: `PLAN-eidle-nonblocking.md` (1.3.4 regression on mangonel: qe1's `SAGUARO_ELASTIC_IDLE_FAST_S` 2 s default
evicted idle agent slots in their tool-call gaps, and every eviction wrote the whole conversation straight from
the GPU to disk ON THE BATCH LOOP - 417 parks, 355 >= 3 s, 529 direct-to-disk writes, max 37.5 s; a 6.8 s
all-card stall). Base: saguaro/dev (`ec20e9978`). No GPU was run; the build is a CPU compile only.

## What changed

### Step 1 - `SAGUARO_ELASTIC_IDLE_FAST_S` defaults to 0 (commit `3ea2f2c4b`)

- `engines/qfn/src/program/generate.cpp`: `elastic_idle_fast_seconds()` now delegates to the new pure
  `strata::program::idle_fast_seconds()` (unset -> 0.0, was 2.0); comments updated. Setup wrote nothing for the
  key before and writes nothing now (`tools/qfn_fit.py`'s GENERIC_ENV carries only `ELASTIC_IDLE` / `_S`).
- `engines/qfn/include/strata/program/idle_reclaim.hpp`: the value parsing as a pure function
  (`idle_fast_seconds(const char*)`: unset/<=0 -> 0, >0 -> the seconds); header comment updated.
- `docs/SETTINGS.md`: the row's default is now `0 (off)` with the regression's story beside it.
- `CHANGELOG.md`: an 1.3.5 (unreleased) entry (committed with step 2).

### Step 2 - the elastic-idle save no longer blocks the batch (commit `e00fd2e0d`)

- `engines/qfn/include/strata/program/eidle_park.hpp` (new): the pure room decision
  (`eidle_room(available, allocation, floor)` - unknown RAM counts as no room), the form of the plan's
  "no pinned room: keep the slot rather than stall".
- `engines/qfn/src/program/generate.cpp`: `park_body` gains an `eidle` mode (`persist_slot` passes it from
  `eidle_tick`; the main sessions' parks are unchanged):
  - every refusal KEEPS the slot (`false`; the idle tick retries after another idle stretch) instead of
    `spill()` -> `sdir->write_now()` (the direct-to-disk write on the batch thread): conversation cache off,
    cache budget, RAM admission (`eidle_room`), a capture that cannot be priced, a `put` that refuses,
    `bad_alloc`, and the Mac's 16th-of-RAM path.
  - the RAM floor's refusal AFTER the capture hands the host image to the session folder's BACKGROUND writer
    (`sdir->write`, its queue, written after its delay - the existing bg path that writes 1.5 GB without
    stalling) and lets the slot's VRAM go back; with no session folder the capture is dropped and the slot kept.
  - the success path is unchanged: capture to host, `conversations.put`, `sdir->write` behind - already
    background. The VRAM give-back below the capture was already after the device copy and stays so.
- `serve/qfn_engine.py`: the `direct` save's wording - "straight from the GPU (no RAM to park it)" ->
  "(its RAM copy was not kept)": the direct writes were budget refusals, not a RAM shortage, and since this
  change the elastic-idle path never writes direct at all. NOTE: this file is edited directly - it is the
  source since `3b064de7d` deleted `engines/qfn/serve/server.py` and `tools/saguaro/extract_qfn_engine.py`
  (the task rule's generator predates that deletion; neither path exists in this tree).

### Step 3 - the decisions' CPU unit tests (commit `ab3d82223`)

- `engines/qfn/src/program/eidle_park_test.cpp` (new): fast off by default (`idle_fast_seconds(nullptr) == 0`,
  with `idle_reclaim` deciding the timer alone from it) and no-room -> keep (`eidle_room`'s edges: unknown RAM,
  under the floor, exactly the room over, a byte over; the engine's keep-on-refusal mapping).
- `engines/qfn/CMakeLists.txt`: registered as ctest's `eidle_park_test` beside `idle_reclaim_test`.
- `scratch/eidle/run.sh` (gitignored - `scratch/` is, so it rides in the worktree, not a commit): the manager's
  card script - 12 agent-like conversations (short turns, random 3-20 s pauses), then the engine log's contract:
  no `parked in` >= 1000 ms, no `sess_why=direct`, the max completion-completion gap (all-slot stall proxy),
  and tokens/s for the 1.3.3 comparison. `CFG=... ./scratch/eidle/run.sh`.

### Step 4 - build (no source change; nothing to commit)

`nice -n 19 python3 tools/build.py scratch/build-eidle` (CUDA sm_75, new dir): rc 0, 18 min 10 s,
`scratch/build-eidle/qfn/saguaro-qfn` built. The compilers' log (`build-engine.log`, gitignored) shows one
warning in `generate.cpp` - unused variable `w` at the pipelined timing line, pre-existing in the base
(`ec20e9978`), not from this change.

## Tests run (CPU only, one at a time, as the plan names)

| test | how | result |
| --- | --- | --- |
| `idle_reclaim_test` (existing module - its header's default changed) | `g++ -std=c++20 -Iengines/qfn/include` -> `scratch/idle_reclaim_test` | all passed |
| `eidle_park_test` (new - fast off by default; no room -> keep) | same, -> `scratch/eidle_park_test` | all passed |
| `generate.cpp` syntax | `g++ -std=c++20 -fsyntax-only` before the full build | clean |
| full engine build | `tools/build.py scratch/build-eidle` (nice -n 19) | rc 0, one pre-existing warning |
| `scratch/eidle/run.sh` | `bash -n` + the three embedded python blocks compiled | clean (never RUN - it is a GPU script, the manager's) |

The ctest targets were not run through ctest (the build configures `MAYA_BUILD_TESTS=OFF`); the two decision
tests are header-only and were built and run directly with g++ - the same sources CMake registers.

Not run (the plan does not name them; read instead of run): `tools/test_settings_doc.py` (it checks names, not
default values - the row keeps its name), `tools/test_repeatable_switches.py` (its FAST_S note is about the
repeatable mode's forced-off, unchanged), `serve/test_park_budget.py` (uses `session_event_text` but pins no
`direct` wording - grepped).

## GPU tests left to the manager

1. `scratch/eidle/run.sh` - the plan's card run: 12 slots x agent-like turns, the `parked in` < 1 s gate, zero
   direct saves, the all-slot gap and rows/s vs a 1.3.3 run of the same script.
2. The existing card suites (`tools/card_tests/`, e.g. `p40_sweep.sh`) against a 1.3.5 build - not run here.
3. A production-shaped soak with `SAGUARO_ELASTIC_IDLE_FAST_S` explicitly ON (the key still works when set; only
   its default moved) to confirm step 2's keep/writer-handoff paths under real pressure.

## Open questions

1. **The capture itself is still on the batch thread** (the plan's "chunks between batch windows / side stream"
   option was not built): the drain + whole-device sync + `conversation_snapshot_save` discipline is the one
   every park already uses, bounded by the in-flight windows and the PCIe copy - not by a disk write any more
   (the 37.5 s stalls were the write). If the card run still shows `parked in` >= 1 s from the copy alone on
   multi-GB conversations, the chunked/side-stream capture is the next step; `persist_slot`'s `light` mode
   (narrow sync scope) is the existing mechanism it would build on.
2. **`ram_reclaim`'s park** (`generate.cpp` ~21352, "it gives its pinned RAM to another conversation") still
   calls `persist_slot(ram=true)` WITHOUT the eidle mode - a budget refusal there still spills direct. The plan
   scoped the fix to the elastic-idle path; say the word and the same flag extends to it.
3. **Elastic idle with the conversation cache OFF** (and `--session-dir` on) now keeps the slot instead of
   direct-writing: previously it wrote straight from the GPU. If that shape should still park (capture +
   `sdir->write` without the cache), it is a small extension of the eidle mode's first branch.
4. The startup line (`generate.cpp` ~20792) still says the slot parks "(RAM, --session-dir)"; with the cache off
   it now keeps instead - the line could gain a "(kept when the cache is off)" note.
5. `eidle_room` duplicates `conversation_memory_admit`'s arithmetic on purpose (pure, testable); if the latter
   ever grows a term (swap movement, NUMA), the eidle branch must follow.