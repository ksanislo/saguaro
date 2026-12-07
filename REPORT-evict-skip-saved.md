# REPORT - evict-skip-saved (1.3.5, TOP PRIORITY)

Task: `PLAN-evict-skip-saved.md` (Ken 12-07). Role: coder. Base: `saguaro/dev` (branch
`saguaro/q1-evict-skip-saved`). No GPU was run; the GPU code was built, CPU-only tests were run, and the GPU
runs are left to the manager (listed below).

## The problem (from the plan, proven by the live gdb capture)

A 17.8 s all-slot stall on mangonel production (`cap-114909`) was the MAIN thread in
`main -> eidle_tick -> persist_slot -> park/spill -> SessionDir::write_now -> session_file_write -> write()`
(O_DIRECT, D state `__iomap_dio_rw`), while the SessionDir writer thread fsync()ed a 2.1 GB turn save. The
eviction ("saving slot 8's conversation (115242 tokens) before it gives its VRAM back
(SAGUARO_ELASTIC_IDLE)") rewrote 1.48 GB in 16.2 s - but that conversation was ALREADY on disk at exactly
115,242 tokens (turn save 11:44:05). Today 419 of 423 elastic-idle eviction saves were of conversations
already turn-saved at the same length.

## What changed

Before `persist_slot` writes for an eviction / slot overwrite / park-to-disk (`turn == false`), ask the
SessionDir whether the newest saved copy of this conversation already holds exactly the slot's current state;
if yes, skip the write entirely and free the VRAM. Two new SessionDir methods and one check in `persist_slot`:

1. `SessionDir::already_saved(track, ids, imgs, cvec)` - true when the folder's file that `track` names (or,
   when the track has no path yet, any file of the folder) holds exactly these token ids, this steering mode,
   and no more. The conversation is already saved at this state, so the write is skipped and the VRAM freed.
   Logs `saguaro batch: slot N's conversation already saved at T tokens: no write (<why>)`.

2. `SessionDir::turn_in_flight(track)` - true when a turn save for `track` is still queued in the writer
   (`turn_jobs_`). The write is skipped and the in-flight save is let finish, so only a conversation that
   changed since its last save is written. Logs
   `saguaro batch: slot N's conversation turn save in flight: no write (<why>)`.

3. `persist_slot` (generate.cpp) - after the existing `slot_persist_wanted` gate and before any device sync or
   capture, when `!turn && sdir` and the slot's `TurnHold` track is present and not broken: if
   `already_saved(...)` then return true (skip, VRAM freed by the caller); else if `turn_in_flight(...)` then
   return true (skip, let the queued save land). Only a conversation that changed since its last save reaches
   the write. The check is inside `persist_slot`, so every path that shares it (elastic-idle eviction, slot
   overwrite by an admission, a fast-lane read taking it, RAM reclaim giving its pinned RAM back, a prompt read
   giving way) gets the decision.

The plan's "same check for the exit save and the solo park paths if they share persist_slot" was checked and
needs no second copy of the decision:

- The **exit save** already skips already-saved slots with its own `on_disk()` check (generate.cpp:26740,
  `track && !broken && tokens == ids.size() && dirty == INT64_MAX && ids == ids`) before it ever calls
  `persist_slot` for a slot; the slots it does hand to `persist_slot` are exactly those NOT already on disk,
  and it calls it with `turn == true` (a delta turn save), which this check does not touch.
- The **solo (main-session) park** does not go through `persist_slot` (that lambda is batch-slot-specific: it
  indexes `bs[b]` / `turn_slot[b]`), so the plan's "if they share persist_slot" condition does not hold for it.

## Files changed

- `engines/qfn/include/strata/core/session_dir.hpp` - declare `already_saved` and `turn_in_flight`.
- `engines/qfn/src/core/session_dir.cpp` - implement both (each takes the folder lock; `already_saved` compares
  the indexed `SessionPeek`'s live ids / imgs / cvec, `turn_in_flight` scans `turn_jobs_` for the track).
- `engines/qfn/src/program/generate.cpp` - the skip check in `persist_slot` (one block, ~19 lines).
- `engines/qfn/src/core/session_dir_test.cpp` - CPU unit tests for the decision (see below).

Not committed (in git-ignored `scratch/`): `scratch/evict-skip/run.sh` - the card check for the manager. It is
a working file under `scratch/` (which `.gitignore` excludes), so it is not in a commit; it lives in this
worktree at `scratch/evict-skip/run.sh` for the manager to run on a card.

## Tests run and their results (all CPU-only, no GPU)

Built into new dirs with `nice -n 19` (`scratch/build-qfn-tests` for the CPU tests, `scratch/build-qfn-cuda`
for the engine object). Run one at a time, the modules the plan names:

- `session_dir_test` - **186 checks passed** (was 184 before this task; +2 from the new in-flight cases). The
  new `evict-skip-saved` block covers the plan's decision table:
  - same length / same ids -> `already_saved` true (skip);
  - longer (conversation grew) -> false (write);
  - shorter (rewound) -> false (write);
  - different identity (different ids) -> false (write);
  - different steering mode (cvec) -> false (write);
  - `turn_in_flight` false with no job queued and for a null track; true for a track whose turn job is still
    queued (tested against a folder that is never opened, so no writer thread runs and the job stays queued
    deterministically - the destructor joins no thread), false for a different track's job.
- `turn_save_test` - **97 checks passed** (unchanged; confirms the turn-save path still works with the new
  methods present).
- `generate.cpp.o` recompiled clean into the CUDA build dir (`nice -n 19`, exit 0). The only warning is the
  pre-existing unused-variable `w` at generate.cpp:17535, outside the edited range (the edit is at ~17631).

## GPU tests left to the manager (none run here)

- The card check `scratch/evict-skip/run.sh <engine-log>`: run the engine with agent-like `--batch` slots and
  `SAGUARO_ELASTIC_IDLE=1 SAGUARO_ELASTIC_IDLE_S=300` and `--session-dir`, drive agent-like traffic so slots go
  idle past 300 s and the elastic-idle eviction fires, then check the engine log for:
  - `no write` lines (the skip decision fired - expect many, matching the 419/423 of conversations already
    turn-saved);
  - `wrote (directly` lines for UNCHANGED conversations (expect none - this is the 1.48 GB rewrite that caused
    the stall);
  - the max all-slot gap (the stall proxy; expect the 17.8 s class of stall to be gone).
- A real-card eviction run confirming the VRAM is still freed when the write is skipped (the check returns
  true, so `eidle_tick` proceeds to give the VRAM back and print `BIDLE`).

## Open questions / notes

1. `already_saved` compares the indexed file's live ids / imgs / steering mode, not the full checkpoint chain.
   For the eviction case this is sufficient: the conversation is idle (being evicted), so no new checkpoints
   are taken after its last turn save, and the turn save wrote the file with the conversation's checkpoints -
   the file's copy is complete for a restore. If a conversation could ever gain checkpoints while idle, the
   decision would need to compare the deepest checkpoint too (`SessionPeek::deepest` carries its ids).
2. `turn_in_flight` sees only jobs still in the writer's queue. A turn save that has already been popped and is
   mid-write is not detected, so a `persist_slot` landing in that narrow window would still write (redundant
   with the in-flight save, but safe). The dominant stall case - the turn save already LANDED - is covered by
   `already_saved`, which reads the folder index.
3. Skipping while a turn save is queued follows the plan's "or skip and let it finish". The conversation's only
   pending copy is then that queued turn save; if it were to fail, the track is marked broken and (the plan's
   trade) the redundant rewrite that caused the stall is not made. This is the intended behaviour.
4. The card script is in git-ignored `scratch/`; it is not committed. If the manager wants it under version
   control it would have to be force-added past `scratch/` in `.gitignore` (not done here, to keep the house
   convention that `scratch/` stays out of the tree).

## Commits (named paths, no attribution lines)

- `cabc81bca` evict-skip-saved: the fix - `SessionDir::already_saved` / `turn_in_flight` and the skip check in
  `persist_slot` (`session_dir.hpp`, `session_dir.cpp`, `generate.cpp`).
- `796432d27` evict-skip-saved: the CPU unit tests (`session_dir_test.cpp`).

The PLAN and this REPORT are not part of the work commits; per the house way this report is committed
force-added past the shared info/exclude that names report files, and the PLAN is left uncommitted.