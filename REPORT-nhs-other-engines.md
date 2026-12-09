# REPORT-nhs-other-engines

PLAN-nhs-other-engines: the no-hard-stalls rule (Ken 12-07: nothing in normal serving may freeze every conversation
for seconds - `REPORT-no-hard-stalls.md`, commit bd2ca4ebf) applied to every src/ engine.  Base `saguaro/dev`
(ec20e9978), branch `saguaro/q1-nhs-other-engines`.  Eight numbered-step commits (the detector's policy and state,
the six engines' wiring, the fix) plus this report.  **No GPU was run here** - no engine was started, no card
touched; every engine was verified by compiling only, and every card test is listed for the manager at the end
(`scratch/nhs-other-engines/run.sh`).  Worktree rule observed: nothing outside the worktree was read, listed or
written (the QFN reference was read as `git show` from this repo's branches: `saguaro/q1-no-hard-stalls`'s tree -
its `engines/qfn` stall_watch.hpp, generate.cpp and `tools/card_tests/stall_gate*.py` - and bd2ca4ebf's report).

---

## Step 1 - the audit: every blocking operation on each engine's serve loop

The no-hard-stalls audit established the shape of these trees: the src/ engines are NOT QFN - no batch-slot window
loop (verified there: none of src/ds4, src/ik2, src/mm3, src/hy4, src/ling, src/program has them), they decode with `--parallel N` (GLM 1-8, DS4, IK2, MM3, Ling) or solo
(Hy4), and they share two helpers: `include/maya/program/bg_writer.hpp` (the file WRITE off the serve thread) and
`include/maya/program/restore.hpp` (the file READ off the serve thread - GLM, DS4, IK2, MM3; Ling's serving reads
are RAM snapshots, its disk load is startup-only, so it needs none).  The working notes are `scratch/nhs-other-engines/AUDIT.md`
(scratch/ is gitignored; the ranking below is its conclusion).

What every engine ALREADY has (verified in this tree, per engine - the three QFN patterns are largely landed here
by bl10-bl16 + S7):

- **GLM** (`maya`): writes off-thread (SlotWriterQ, `SAGUARO_GLM_SLOT_FAST` on by default), reads off-thread
  (restore.hpp), skip-saved via the `snap_in_slot` flag + `pause_snapshot`'s held check + `slot_prefix`'s
  existing-prefix check.
- **DS4** (`maya-ds4`): BgWriter (`SAGUARO_DS4_SLOT_BG`), restore.hpp, skip-saved via the model's `slot_held`
  ("it is already set aside", ds4_model.cu:12161 - a redundant re-save costs no capture).
- **MM3** (`maya-mm3`): ParkQueue (S7 - capture AND write off-thread), restore.hpp, skip-saved via `would_save`.
- **IK2** (`saguaro-ik2`): BgWriter (bl12, `SAGUARO_IK2_SLOT_BG`), restore.hpp (conv_read_async), skip-saved via
  `Conv::dirty` ("its file is already it: no write") + `slot_persist_wanted`'s gate.
- **Ling** (`saguaro-ling`): BgWriter (bl14) for push_snap's write, skip-saved via the identical-snapshot compare.
- **Hy4** (`maya-hy4`, solo): BgWriter (bl13, `SAGUARO_HY4_SLOT_BG_GB` 8 GiB), skip-saved via `would_save`.

The blocking operations that remain on each serve loop (the audit's full list, per engine, with line numbers in
AUDIT.md): the device-to-host CAPTURE at every save/set-aside (GLM G1/G3/G4/G5, DS4 D1/D5, IK2 K1, Ling L1, Hy4 H1;
MM3's park worker is the exception - its capture is off-thread too); the H2D copy at every load (G2, D2, M3, K2,
L2, H2); the synchronous-write fallbacks when a background submit is refused or off (DS4 slot_submit, IK2
write_conv, Ling save_restore_disk + the .lingrp restore-point write, Hy4 over bg_gb, MM3's inline park, GLM
SLOT_FAST=0); the per-card serial steps (DS4 D3 elastic backing, IK2 K3 expert swaps, GLM G6 elastic growth);
Hy4 H2's DISK READ on the serve thread (its `SlotStore::load` fopens and `state_load`s the conversation file
inline - restore.hpp does not cover Hy4); and GLM's skip-saved flag going stale (step 8 - fixed here).

---

## Steps 2-7 - the detector, wired into all six engines (commits 46d944c87, fe7acae7e, cc4a956f1, dbbaf574f, d9244b5d2, 239aa75f6)

**The policy and state (step 1's commit 507a5be94):** `include/maya/program/stall_watch.hpp` - QFN's pure policy
(`stall_warn_ms`: `SAGUARO_STALL_WARN_MS`, unset 1500 ms, 0 or below off; `stall_due`: the one-line-per-stall
decision) plus the `BatchStallWatch`/`BatchStallPhase` pair.  QFN keeps those two in its generate.cpp; here all
six engines need them, so the header owns them like bg_writer.hpp and restore.hpp do.  The src/ engines have no
batch-window loop, so the gap is measured from the LAST TOKEN EMITTED for a running request (`window_done` at each
engine's per-token emit) and "decoding" is the engine's own busy flag: GLM `maya::core::progress().busy` (solo's
BusyScope and multi's StepScope both hold it), DS4 `g_busy`, IK2/Ling `g_wd_busy`, MM3 "a request is
running" (any_of over serve_multi's runs) / a `serving` flag (solo), Hy4 a `serving` flag (set once a GEN is
parsed, cleared between requests - an idle engine stalling says nothing).  The said line is QFN's wording on
purpose - `saguaro batch: stall <N> ms: <the step>` - so one tool (the integration branch's release-gate stall
check, `tools/card_tests/stall_gate.py` on saguaro/q1-no-hard-stalls) parses it out of every engine's log.  Exact
and cheap (a couple of clock reads per operation): it never changes a token.  Each engine says the detector is on
once at startup (`stall_watch_startup`).

**The markers** (every audited blocking operation, per engine - the detector names the step that held the loop):

| Engine | Markers (phase names as they will be read out of a log) |
|---|---|
| GLM | `slot_put` "a conversation set aside (the state copied out of the cards)"; `slot_take` "a conversation taken back from a slot"; `ctx_reserve` "an elastic context's room reserved"; `reader_finish` "a prompt read's finish (its thread joined)"; `idle_trim` "an idle context's memory given back"; `save_profile`; VLEND/VRECLAIM "the vision encoder's lend"/"reclaim".  `window_done` at `on_token` (solo) and `gen_token` (multi, every pipelined token routed through it). |
| DS4 | `slot_put` (set aside); `slot_take` (taken back + a writing slot's claim); `prefix_keep` (the shared start's whole-read capture); multi `el_room` "elastic backing's room reserved (the cards' gives)"; `el_idle_trim`; `read_turn` "a prompt read's piece (the chunks between the yields)".  `window_done` at the two T emits. |
| MM3 | both serve paths: the park's inline fallback (the pool's copy is off-thread - S7); `await_cache` "a cache's parked copy waited for"; `load` "a conversation read back into its cache" (its own read's wait + the H2D); serve_multi's read loop "a prompt read's chunk".  `window_done` at both T emits. |
| IK2 | `park_active` (set aside - the capture + the trim's write); `slot_to_conv` (the multi overwrite's save - `save_now`'s write is synchronous by design, bl15); `unpark` (the take-back); the multi admission split so the attribution is exact - "a saved conversation's read waited for" (conv_read_async's wait; the read itself is off-thread) vs "a conversation read back into its cache" (the H2D); the read's "a prompt read's pass".  `window_done` at the three T emits.  The between-requests hot swaps carry no marker (they run only with `g_par == 1` and nothing decoding). |
| Ling | `push_snap` (set aside - the capture; the disk write is BgWriter's, a refused submit's synchronous write rides inside the scope); the four `restore_kda_snapshot` sites "a conversation read back into its cache"; `read_turn`'s "a prompt read's segment"; VLEND/VRECLAIM.  `window_done` at the two T emits. |
| Hy4 | `slots.save` (set aside - the `state_save` D2H capture; the write is BgWriter's up to bg_gb); `slots.load` "a conversation read back into its cache" (the wait for the slot's write + the fopen/`state_load`/H2D); the post-request `m.idle()` "the engine's idle step (the experts' swaps)".  `window_done` at the T emit.  The exit save carries no marker (the engine is ending). |

---

## Step 8 - the fix: GLM's skip-saved guard made exact (commit c9fda617f)

The plan's "fix the top items the QFN way (evict-skip-saved, eidle-nonblocking, slot-takeover-stall patterns)":
the audit found the three patterns largely landed in these trees (above), so the fix step took the one item that
is exact, contained and CPU-safe - and it is a real bug, not just an approximation.

**The bug:** GLM's skip-saved guard is `snap_in_slot` - a state-level flag ("the model's snapshot is one of the
slots, unchanged since") that `slot_drop` never maintained.  Drop the slot that HOLDS the snapshot and the flag
goes stale: every later `slot_put` (the early return at generate.cpp:1781) and the exit's save (:5771's
`!snap_in_slot`) then skip a conversation no slot keeps any more.  The reachable path: `slot_reap` dropping a
slot whose background write FAILED (:1693) - one failed write and the conversation is silently never saved again,
lost at restart.  The window spans the rest of the conversation: every flag-clearing site is a prompt boundary
(snapshot_save points, takes, pauses, the roundtrip test), none periodic.

**The fix (QFN's own way):** the skip decided by CONTENTS, not by a flag that outlives what it describes - QFN's
`already_saved` compares the folder's contents each time.  `slot_drop` now recomputes `snap_in_slot` after every
erase, exactly: the snapshot is in a slot when a slot holds its tokens AND its pictures' hash exactly (the same
comparison the supersede loop above `slot_put` already uses, made exact).  Robust to the shapes the flag alone
cannot see: an anchor or prefix slot duplicating the tokens (the recompute finds the other holder), the
take-failure path's drop (:1939), every cap/room drop.  Rare path (drops are), so the comparison is cheap beside
a save.  The other five engines need no such fix: their guards are content-based already (DS4's `slot_held` is
cleared by the model at every state change; MM3's `would_save` compares token lists; IK2's `Conv::dirty`; Ling's
identical-snapshot compare; Hy4's `would_save`).

**Why the rest of the top items are NOT fixed here** (the ranking; the detector now measures each of them on the
cards, and the reference report ranked its own residue "listed, not fixed here" the same way):

1. **The D2H capture at save/park on the serve thread** (every engine but MM3's park worker).  The fix's shape is
   QFN's background-capture follow-up - the conversation HELD against an admission mid-capture - and that hold
   protocol is QFN's open question 4, "not designed yet".  Designing it here, unmeasured and untestable on a card,
   would be the opposite of the house rule (measure first; the detector is the measuring).
2. **Hy4's slot-takeover gap: its load's DISK READ on the serve thread** (restore.hpp covers GLM/DS4/IK2/MM3;
   Ling needs none).  Porting restore.hpp to Hy4 means restructuring its admission, and the audit found three
   hazards: the only overlap window (the displacement capture before the load) has a trim race (`save()`'s trim
   could drop the slot the read targets - today `load` only sees post-trim slots); the `was_writing` case cannot
   overlap at all (the file must be complete before it is read); and the error/durability semantics (read fail ->
   drop the slot, sliding-window -> return 0) cannot be exercised without a card.  The detector now names and
   times it ("a conversation read back into its cache"), so the card run measures it before anyone restructures.
3. **The H2D copy at load** - by design in both trees (QFN keeps it; restore.hpp's own comment says the copy into
   the model stays on the serve thread).  Not a defect.
4. **The synchronous-write fallbacks** (bg refusal / pool full / switch off - DS4, IK2, Ling + the .lingrp write,
   Hy4 over bg_gb, MM3's inline park, GLM SLOT_FAST=0).  Each is a durability choice: making a refused submit
   "keep and retry later" instead of writing in line changes what survives a crash between the refusal and the
   retry.  A policy call the manager should make with the detector's measured rates in hand.
5. **The per-card serial steps** (DS4's elastic backing gives, IK2's between-request expert swaps, GLM's elastic
   growth).  Engine internals; the detector names them when they spike.

---

## Files changed

Committed (named-path, no attribution lines):

- `include/maya/program/stall_watch.hpp` (new - step 1: the policy + `BatchStallWatch`/`BatchStallPhase`/
  `stall_watch_startup`)
- `tests/stall_watch_test.cpp` (new - step 1: the CPU test) + `CMakeLists.txt` (the `stall_watch_test` entry,
  beside `bg_writer_test`)
- `docs/SETTINGS.md` (step 1: the `SAGUARO_STALL_WARN_MS` row beside `SAGUARO_WATCHDOG_S`) +
  `tools/test_settings_doc.py` (step 1: the `ENGINE_CHECKED` entry)
- `src/program/generate.cpp` (step 2: GLM's wiring - the watch, the 9 markers, the 2 `window_done` resets, the
  startup line; step 8: the `slot_drop` recompute)
- `src/ds4/ds4_main.cpp` (step 3: DS4's wiring - 6 markers, 2 resets, startup before READY)
- `src/mm3/mm3_main.cpp` (step 4: MM3's wiring - both serve paths, 4 markers, 2 resets, startups)
- `src/ik2/ik2_main.cu` (step 5: IK2's wiring - 6 markers incl. the admission split, 3 resets, startup after READY)
- `src/ling/ling_main.cu` (step 6: Ling's wiring - 4 marker groups, 2 resets, startup after READY)
- `src/hy4/hy4_main.cpp` (step 7: Hy4's wiring - 3 markers, the `serving` flag, 1 reset, startup after READY)
- `REPORT-nhs-other-engines.md` (this file, `git add -f` past the shared exclude, as bd2ca4ebf did)

Not committed (scratch/ is gitignored, by design): `scratch/nhs-other-engines/AUDIT.md` (the working audit notes)
and `scratch/nhs-other-engines/run.sh` (the manager's card run, below).

---

## Tests run and their results (all CPU-only, one at a time, no engine started)

- `tests/stall_watch_test.cpp` at CI's own flags (`c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread
  -Iinclude`): compiles clean, passes; the CMake entry configures (`MAYA_BUILD_TESTS=ON`, no CUDA) and ctest runs
  it green (step 1); re-run at HEAD after step 8: passes (the expected `saguaro batch: stall 2005 ms: ...` line
  in its output is the test's own check firing).
- `tools/test_settings_doc.py`: 5 tests OK at HEAD (the `SAGUARO_STALL_WARN_MS` row and its `ENGINE_CHECKED`
  entry guard green through steps 2-8).
- Per-engine compile checks, no GPU: GLM/DS4/MM3/Hy4 `g++ -std=c++20 -fsyntax-only` with the CUDA 13.1 includes
  and `-DMAYA_VERSION='"0.1.27"'` as the build defines it - rc 0; GLM with `-Wall -Wextra` shows only the three
  pre-existing `-Wmissing-field-initializers` warnings (same as the base file, none on the new lines), DS4/MM3/Hy4
  show no warnings at all.  IK2/Ling `nvcc -std=c++20 -c -arch=sm_75` with each engine's own include dirs and
  defines - rc 0, no error or warning in the edited ranges.  Re-checked after step 8: same result.
- `bash -n scratch/nhs-other-engines/run.sh`: syntax ok.

---

## GPU tests left to the manager (none run here)

`scratch/nhs-other-engines/run.sh` (executable; header documents everything) drives all six engines through the
line protocol on real cards: per engine, phase 1 (solo: GEN A, GEN B displaces it - the set-aside capture +
background write, GEN A+8 continues saved A - the read-back/take-back, QUIT) and phase 2 (`--parallel 2`: two
concurrent GENs with rid=, the multi loop's admission and elastic give-backs, then the read-back).  Per engine the
slot folder is fresh and the slot minimum lowered to 8 tokens so 32-token conversations park on one card.  PASS
per engine per phase: the detector's startup line in stderr once; ZERO `saguaro batch: stall <N> ms:` lines (a
line names the step that held the loop - send it with the logs, it is the audit's ranking coming back measured);
3 DONEs and no ERRs; set-aside and read-back notes present (WARN-only where an engine's gate skips them - GLM's
slots need a fast model).  `PACK_<ENGINE>` per engine (unset skips it), `BIN_<ENGINE>` to point at a build.

Two targeted checks the script does not automate:

1. **Step 8's fix, on a card:** make one slot's background write fail mid-run (fill the slot folder's filesystem,
   or `chmod a-w` the folder after a save is queued) and confirm the engine says "a conversation's background
   write failed - it is no longer kept", then that the NEXT set-aside of that conversation saves it again (before
   step 8 it would skip - the stale flag - and the exit save with it).
2. **The detector firing:** `SAGUARO_STALL_WARN_MS=50` under load makes the bar low enough that a real
   capture/load says a line; the line's `<step>` must name one of the markers in the table above.

---

## Open questions

1. **The hold protocol** (rank 1's fix): holding a conversation against admission mid-capture is QFN's open
   question 4, still undesigned.  The detector's measured stall names per engine on the cards are the input that
   should decide whether to design it now and for which engines.
2. **Hy4's admission restructure** (rank 2): after the card run measures "a conversation read back into its
   cache", decide whether the trim race is worth solving (e.g. pinning the chosen slot against `save()`'s trim)
   to port restore.hpp to Hy4.
3. **The sync-fallback policy** (rank 4): keep-the-slot-and-retry vs write-in-line on a refused background submit,
   per engine - a durability call the manager should make with measured refusal rates.
4. **The gate tool:** the line wording is QFN's on purpose, so `tools/card_tests/stall_gate.py` (on
   saguaro/q1-no-hard-stalls) should parse src/ engines' logs unchanged - worth confirming when that branch lands
   next to this one.