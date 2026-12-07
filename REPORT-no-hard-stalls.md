# REPORT-no-hard-stalls

PLAN-no-hard-stalls (Ken 12-07): nothing in normal serving may HARD-STALL the whole batch (every slot decoding
nothing for seconds).  Base `saguaro/dev` (ec20e9978), branch `saguaro/q1-no-hard-stalls`.  Three numbered-step
commits (detector, release gate, fix) plus this report.  No GPU was run here - the cards serve other work; every
card test is listed for the manager at the end.

Worktree rule observed: nothing outside the worktree was read, listed or written.  **Consequence for step 1:** the
plan points the audit at the production logs (`/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log` on mangonel,
Paul's via ssh, and `/data/llm/logs/stall-watch/stall-20261207-114232.log`) - all outside the worktree, so none were
read.  The audit below is from the engine source and the plan's own measured figures (the 6-37 s elastic-idle parks,
the 417/355 mangonel counts, the 2-3.5 s slot copies, the 4-5 s re-admissions, the CASE 12-07 6.2 s gap).  Where a
figure is the plan's rather than re-measured here, it is marked.

---

## Step 1 - AUDIT: every operation reachable from the batch serve loop

The serve loop is `main()`'s `for (;;)` (engines/qfn/src/program/generate.cpp, ~:21390).  With slots decoding and no
stdin line pending, one pass runs, in order: `eidle_tick` -> `park_tick` -> `turn_tick` -> `kv_verify_tick` ->
`pump(true)`/`batch_step()` (the batch window).  A BGEN line takes the admission path (`adm_take` -> `adm_run` ->
`adm_prepare` -> `adm_read`).  Any of these holding the serve thread stops every slot's window - the hard stall.

Each operation below: **runs beside decoding?** / **worst case** / **how to bound it**.  Ranked by measured stall
seconds per day (the plan's figures where marked; the detector added in step 2 now measures the rest on the cards).

| # | Operation (generate.cpp) | Beside decoding? | Worst case | Make it |
|---|---|---|---|---|
| 1 | **Elastic-idle eviction** `eidle_tick` -> `persist_slot` -> `park_body` -> `spill_from`/`write_now` (:21207, :17711, :12068, :11839) | yes - a slot idle `SAGUARO_ELASTIC_IDLE_S` (120/300 s) parks while others decode; `eidle_tick` drains the pipeline first | **6-37 s a park** (plan); mangonel 12-07: 417 parks, 355 >= 3 s (plan) | **Covered by eidle-nonblocking** (fast timer default 0, branch 3ea2f2c4b). The TIMER path still parks synchronously on the serve thread - the nonblocking park (capture+write off-thread) is the remaining work |
| 2 | **Turn capture** `turn_tick` -> `persist_slot(light)` -> `turn_capture` -> `session_log_capture` + `conversation_checkpoint_save` (:21173, :11920, session_log.cpp:510) | yes - runs between every pair of decode windows for any idle slot whose turn finished | running state ~237 MB (1560 ms observed, TurnHold comment) + the K/V delta D2H; **CASE 12-07: the 6.2 s gap, prime suspect** | `SAGUARO_TURN_SAVE_QUIET` (step 4) defers it to a quiet batch; the full fix is a background capture (below) |
| 3 | **Slot takeover** - a finished read / a disk restore moving into a batch slot: `adm_prepare`'s `slot_fit`/`slot_admit_fit` (host K/V grown in serial steps), `copy_slot_into`/`copy_to_slot`/`direct_slot_copy` (:18826, :15588, :16252, :16150, :15084) | yes - an admission beside decoding slots | **2-3.5 s a takeover** (plan: solo->slot copy, per-card elastic gives one card at a time) | **Covered by slot-takeover-stall** (branch exists, EMPTY - no commits on it yet; the plan treats it as this item's owner) |
| 4 | **Restart / reload burst** - every agent returns and each re-admission blocks the batch in turn (the same `adm_prepare` fit/copy as #3, N times) | yes - the burst arrives while the batch is up | **4-5 s a re-admission x N agents** (plan) | not covered by either branch; the fix is #3's (incremental/background grow) plus a server-side stagger (serve/qfn_engine.py) |
| 5 | **park_tick pressure path** `park_tick` -> `relieve_ram_floor` (device_sync + unpin) / `pk::release` write (:20948) | yes - every pass with no line pending; the give-way runs only on a quiet card, under RAM pressure | pressure-dependent; the device_sync waits for queued device work | already stepped/bounded per tick (gb_lim.step_bytes); the device_sync is the cost - a background relief is the follow-up |
| 6 | **elastic_idle / slot_grow_or_end / slot_fit inside `batch_step`** (:16365, :16108, :15588) - the settle + grow a window's slots need, before the window runs | between windows (the card is quiet, but the serve thread is held) | usually small; spikes at a host-copy growth step boundary (`ehost_step`) and a VMM map/unmap | incremental grow (a step a window) is the follow-up; the detector names it when it spikes |
| 7 | **Admission lend/refill** `adm_read`'s `lend` + `refill`/`lazy_land` (expert-cache loan, D2H/H2D of expert slots) (:19019, :17902, :13142) | yes - a prompt read's loan | the loan + refill of a lent expert set | `SAGUARO_SHORT_READS` already lands the copies lazily (`lazy_land` polls, does not wait); the `refill` wait is the cost |

Also on the serve thread but bounded / debug-only: `kv_verify_tick` (SAGUARO_KV_VERIFY, off by default),
`vlen_tick`/`vlen_consume` (VLEND/VRECLAIM - stepped, ~1 s cadence), `xcache_verify` (debug), the stdin reader's
`in_mu` hand-off (brief), the checkpoint pool's `mu_` (brief).  Device syncs, `cudaMalloc`/`cudaFree`/VMM
map/unmap and file I/O are reached through the operations above (none is called directly on the serve thread outside
them).

**CASE 12-07 11:42:32** (the 6.2 s all-card-idle gap): "every card idle" argues against a running window (a window
would keep the cards busy), so the loop was held host-side between windows.  The two candidates the gap sits between
are #2 (the turn capture of the 966-token turn finished at 11:42:28, its slot idle+cached and capturable the moment
the admission's `adm_active` guard lifts) and #6 (a host-copy growth / slot grow for slot 13's first 197K window).
The detector's phase markers now name which - that is the point of step 2.  Reproduce on the card harness with a
~200K conversation rejoining a busy batch (listed for the manager).

---

## Step 2 - the stall detector (commit af9b45138)

Cheap, always on, exact (a couple of clock reads per operation; it never changes a token).

- **Policy (pure, unit-tested):** `engines/qfn/include/strata/program/stall_watch.hpp` - `stall_warn_ms()` (the
  SAGUARO_STALL_WARN_MS bar, default 1500 ms, `0` = off) and `stall_due()` (the one-line-per-stall decision).
  Test: `engines/qfn/src/program/stall_watch_test.cpp` (a CMake entry, `stall_watch_test`).
- **Wiring (generate.cpp):** `BatchStallWatch` (the state: the bar, the last window's completion, the one-line latch,
  the decoding predicate) and `BatchStallPhase` (the scope guard).  Each audited operation - the 22 phase markers
  listed in the commit message - is wrapped; on its way out the guard says
  `saguaro batch: stall <N> ms: <the step>` when the gap since the last batch window passed the bar while slots were
  decoding.  The first operation whose exit leaves the gap over the bar is the one that held it.  The gap resets at
  the three batch-window completions (`batch_step`'s window; `pump`'s two group ends); the decoding predicate is
  wired once the slots and the pipeline groups exist.
- **Docs:** `docs/SETTINGS.md` carries the `SAGUARO_STALL_WARN_MS` row; `tools/test_settings_doc.py` checks it.

## Step 3 - the release-gate check (commit 8f58079b1)

- **Analysis (pure, unit-tested):** `tools/card_tests/stall_gate.py` - parses the detector's
  `saguaro batch: stall <N> ms: <step>` lines out of an engine log and PASS/FAILs against the 2 s gate, the report
  carrying every detector line whatever the verdict.  Test: `tools/card_tests/test_stall_gate.py` (11 checks).
- **Card run (the GPU half, the manager runs it):** `tools/card_tests/stall_gate_run.py` + the thin
  `tools/card_tests/stall_gate.sh` - a test copy of the config (own log/session/port, `SAGUARO_TEST_EXE` for the
  candidate), the agent-like workload (8-16 slots, 3-120 s pauses, a ~90K read, one restart mid-run), the detector
  armed below the gate, ending with stall_gate's verdict.  Workload timings are configurable (SLOTS/TURNS/BIG_TOKENS/
  RESTART_AT); the verdict is the detector's, not the script's.

## Step 4 - the fix (commit 52e18260a)

The top item not already covered by eidle-nonblocking (#1) or slot-takeover-stall (#3): the **turn capture** (#2,
CASE 12-07's prime suspect).

- **`SAGUARO_TURN_SAVE_QUIET`** (default OFF): with it on, `turn_tick` captures a finished turn only at a quiet batch
  (no slot decoding, no group in flight), so the capture never sits between two decode windows.  The tokens are the
  same (the capture is only deferred; the conversation stays in its slot's RAM either way).
- **Why default OFF, not ON:** the plan's bar is "default ON only when exact".  The tokens are exact, but the fix
  trades crash safety under sustained load (a turn whose batch never quiets stays unsaved until it does) - a
  trade-off that needs the manager's card measurement, so it does not meet the "exact" bar on its own.  It is the one
  switch here whose benefit is measured (the detector names the stall it removes) and whose cost is a policy call.
- **The follow-up this clears the way for:** the background capture - hand the device-to-host copies to the session
  folder's writer thread (the shape `maya/program/restore.hpp` already uses for the other engines' restores).  It
  needs the slot held against an admission mid-capture and a card run to verify, so it is not here.
- **Docs:** `docs/SETTINGS.md` carries the row; `tools/test_settings_doc.py` checks it.

---

## What GLM/DS4/MM3/IK2/Ling/Hy4 do with the same operations (note only, fix later)

The src/ engines are a different tree from QFN (engines/qfn) and do NOT have QFN's batch-slot window loop - no BGEN /
`run_slot_rows` / batch windows (verified: none of src/ds4, src/ik2, src/mm3, src/hy4, src/ling, src/program has them).
They decode in parallel with `--parallel N` (GLM 1-8; DS4/IK2 likewise) and hold conversations in SLOTS that are
saved/restored on a switch (`slot_save`/`slot_load`, Hy4's `SlotStore::save`, Ling's `push_snap`).  So QFN's stall
shapes #1/#2/#6 (elastic-idle eviction, the turn capture between windows, the in-loop slot grow) do not exist there in
that form.

They share two helpers, and the shared-header comment is the answer to this plan item:

- **`include/maya/program/bg_writer.hpp`** - "one shared background save writer for the src/ engines (DS4, IK2, Hy4,
  Ling; MM3/GLM later): a saved conversation goes to disk on a writer thread's queue, never on the serve thread."  Its
  header states the problem in QFN's own terms: "Today every engine but QFN writes a saved conversation to disk ON THE
  SERVE THREAD ... QFN is the reference: its writer is ... SessionDir."  The engines adopt it in bl11-bl14; MM3/GLM
  are "later".
- **`include/maya/program/restore.hpp`** - "a saved conversation's disk read off the serve thread, for every engine
  (GLM, DeepSeek, Inkling, MiniMax).  One implementation ... QFN's design, ported."  The request that wants a
  conversation waits for its own read and nothing else does; the copy into the model stays on the serve thread.

**The shared residue:** both helpers move the FILE I/O (the write, the read) off the serve thread; the device-to-host
CAPTURE (the GPU->host copy of the conversation state at park/save) stays on the serve thread in both trees - the
same stall shape as QFN's `turn_capture`.  The src/ engines' capture is smaller (a slot's state) and their file write
is already off-thread, so their remaining stall is smaller than QFN's was; the background-capture follow-up (step 4's)
applies to both trees.  Listed, not fixed here (the plan says "fix later").

---

## Files changed

Committed (named-path, no attribution lines):

- `engines/qfn/include/strata/program/stall_watch.hpp` (new - step 2, the pure policy)
- `engines/qfn/src/program/stall_watch_test.cpp` (new - step 2, its CPU test)
- `engines/qfn/src/program/generate.cpp` (step 2: the include, `BatchStallWatch`/`BatchStallPhase`, the `stall_watch`
  instance, the decoding predicate, the three `window_done` resets, the 22 phase markers; step 4: `turn_save_quiet`
  + the `turn_tick` quiet check)
- `engines/qfn/CMakeLists.txt` (step 2: the `stall_watch_test` entry)
- `docs/SETTINGS.md` (step 2: `SAGUARO_STALL_WARN_MS`; step 4: `SAGUARO_TURN_SAVE_QUIET`)
- `tools/test_settings_doc.py` (steps 2+4: the two checked-list entries)
- `tools/card_tests/stall_gate.py` (new - step 3, the pure analysis)
- `tools/card_tests/test_stall_gate.py` (new - step 3, its CPU test)
- `tools/card_tests/stall_gate_run.py` (new - step 3, the card run)
- `tools/card_tests/stall_gate.sh` (new - step 3, the thin wrapper)

Not committed (per the plan's rule, and the worktree's info/exclude names them): this REPORT and PLAN-no-hard-stalls.md.
Build output under `scratch/` (gitignored): `scratch/build-no-hard-stalls/` (the engine), the test binaries, the
commit-split backups.

## Tests run and their results (all CPU-only, one at a time, `CUDA_VISIBLE_DEVICES=` empty)

- `stall_watch_test` (step 2): `g++ -std=c++20` build + run - **all passed** (the bar's parsing, the one-line-per-stall
  decision, the off case).
- `tools/card_tests/test_stall_gate.py` (step 3): **Ran 11 tests ... OK** (the parse, the verdict's exclusivity at the
  bar, the worst-gap naming, the report).
- `tools/test_settings_doc.py` (steps 2+4, the docs guard): **Ran 5 tests ... OK** (both new rows documented and
  checked).
- **Build (GPU code compiled, not run):** `tools/build.py scratch/build-no-hard-stalls` (CUDA sm_75, `nice -n 19`),
  then `ninja strata` for the step-2 state and the final state - **0 errors**, `saguaro-qfn` linked (108 MB,
  `scratch/build-no-hard-stalls/qfn/saguaro-qfn`).  The one structural mistake made and fixed en route: the
  `BatchStallWatch`/`BatchStallPhase` definitions first landed inside `measure_pool_affinity` (the `using Clock`
  anchor matched a second occurrence); they are at file scope (generate.cpp:515) and the function is restored
  byte-identical to the base.

No engine was started, no server, no card touched.

## GPU tests left to the manager (none run here)

1. **The detector on the cards:** start a `--batch` server (any rig), drive a busy batch with an idle slot whose turn
   finishes, and confirm `saguaro batch: stall <N> ms: <step>` names the holding operation when a gap passes
   SAGUARO_STALL_WARN_MS; confirm `SAGUARO_STALL_WARN_MS=0` silences it.
2. **CASE 12-07 reproduction:** a ~200K conversation rejoining a busy batch (the plan's shape; the gate's
   `--big-tokens 200000`), and read which phase marker the 6 s gap carries (#2 turn capture vs #6 slot grow).
3. **The release gate:** `SAGUARO_TEST_EXE=scratch/build-no-hard-stalls/qfn/saguaro-qfn ./tools/card_tests/stall_gate.sh`
   - the agent-like run; it FAILS if any all-slot gap exceeds 2 s and prints the detector's lines.  Tune SLOTS/TURNS/
   BIG_TOKENS/RESTART_AT to the rig.
4. **SAGUARO_TURN_SAVE_QUIET A/B:** the stall gate with the switch off (today's between-windows turn capture) and on
   (deferred to a quiet batch) - the stall it removes against the crash-safety window it widens; this is the
   measurement that decides its default.
5. **Greedy identity:** the detector is logging-only and `SAGUARO_TURN_SAVE_QUIET` only defers a save - confirm the
   tokens are byte-identical with each switch on vs off (the plan's "exact" bar), on a card.
6. The elastic-idle TIMER-path nonblocking park and the slot-takeover/incremental-grow fixes (#1's remainder, #3/#4)
   are the sibling branches' / follow-up's card work, not this branch's.

## Open questions

1. **The production logs were not read** (outside the worktree).  The audit's ranking uses the plan's figures; the
   detector now measures the real per-operation stall seconds on the cards - the manager's first gate run will replace
   the plan's numbers with measured ones and may reorder #1-#7.
2. **slot-takeover-stall is an empty branch.**  The plan treats #3 as covered by it, but it carries no commits on
   ec20e9978.  If that branch stays empty, #3/#4 (the takeover and the restart burst) are uncovered and become this
   line's next work - the incremental/background grow is the shape.
3. **SAGUARO_TURN_SAVE_QUIET's default** awaits the manager's A/B (open question 4 above): it is exact in tokens but
   trades crash safety under sustained load, so it does not meet "default ON only when exact" on its own.
4. **The background capture** (step 4's follow-up, and the src/ engines' residue) needs the slot held against an
   admission mid-capture; the hold protocol is not designed here.
5. **The detector names the operation that was running when the gap crossed the bar**, not necessarily the longest one
   in a multi-operation gap; for a gap made of several sub-bar operations it names the last.  Adequate for the
   single-blocker stalls the plan describes; a per-operation max-time tracker would refine it if the cards show
   multi-operation gaps.