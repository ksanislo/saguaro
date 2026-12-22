# REPORT-batch-slots-regrow - the slots the load could not place are owed, not dropped: the book, the engine's half, the driver's half

Base: saguaro/q1-int-14o @ 44f97cb49 (VERSION 1.4.0-beta.10). Branch saguaro/q1-batch-slots-regrow, four
commits: f44f02b20 (the book), 27baa2df8 (its gpu::fake test), f7fb9dae9 (the engine's half), ded0a1695
(the driver's half). This report + its commit close the plan.

## The incident (the plan's first line, verbatim from ref/prod-1slot-20261220.log)

mangonel production, 12-20 13:05 PST, v1.3.13. The engine loaded while a test engine held most of
CUDA0..CUDA3:

    saguaro generate: WARNING: --batch 16: slot 10's session does not fit on CUDA0 (0.02 GiB each, 0.02 GiB free); 10 slots
    saguaro generate: WARNING: --batch 16: elastic slot 1 has no budget left on CUDA0; 1 slot
    saguaro generate: --batch: 1 slot sessions on CUDA0 (0.02 GiB each); 0.00 GiB free
    saguaro generate: --batch: 1 slot sessions on CUDA1 (0.02 GiB each); 0.44 GiB free
    saguaro generate: --batch: 1 slot sessions on CUDA2 (0.02 GiB each); 13.80 GiB free
    saguaro generate: --batch: 1 slot sessions on CUDA3 (0.01 GiB each); 13.67 GiB free

The fit is one number for every stage (the load's `fit`, min'd across the cards by the budget's refusal),
so all four cards ran 1 slot. When the other process ended and the memory came back - minutes later -
the engine stayed at 1 slot for 47 minutes: 8 agents queued behind one answer (Ken: "1 running, 7
queued"). The load said the shortfall once and never looked again. D-041/D-044 were never violated (the
requests were not refused, the engine did not stop) - what was missing is the retry, and this is it.

## Where QFN has no design (the plan's ask, answered first)

The plan says to read how 1.4's memory runtime and the QFN slot-session code allocate, "port QFN's own
design, say where it has none." The honest answer: **QFN has no late-placement design to port.** The
slot-session code (generate.cpp's --batch region) places once, at load, and the WARNING lines above are
the whole of its shortfall handling - there is no retry, no debt, no re-check anywhere in engines/qfn or
the runtime, before or after this branch. What the fix reuses instead:

- **the memory runtime's free events** (runtime/mem): the PressureMonitor posts a CLEAR PressureRequest
  (want == 0) when a foreign process leaves the card, and the engine's foreign_pressure_step drains it
  into Broker::regrow() (K/V first, then experts - D-008). That clear is the event the book listens to:
  the next attempt is due at once. This is exactly the incident's shape - the test engine ending is a
  CLEAR.
- **the gives that post no event** (the engine's own SAGUARO_ELASTIC_SLOTS_GIVE filling the slot budget
  back, the elastic-idle cache handing chunks back, a dedicated-mode run with no pressure monitor at
  all, a clear the drain missed) are covered by the plan's periodic fallback: while short, an attempt is
  due every retry_s (10 s), driven from the park tick's ~1 Hz pace.
- **the park tick** (PLAN-no-hard-stalls): the serve loop's quiet point, already running foreign_host_tick
  and the elastic-idle ticks at ~1 Hz - the book's step() rides it, after foreign_host_tick so it runs
  with or without the conversation cache.

## The four commits

### 1. f44f02b20 - the book: engines/qfn/src/program/slot_regrow.hpp

`strata::program::SlotRegrow` - pure bookkeeping with injected hooks, the grow_path.hpp / pause_path.hpp
rule (the decision a CPU test can drive whole; the device work is the engine's). `note_load(wanted,
placed)` books the debt only when the batch is on (placed >= 1) and the memory left slots owed - a load
that placed none is the engine's refusal/warning territory, not a regrow. `note_freed()` is the memory
runtime's free event (the pressure CLEAR). `step(now_s)` is the serve loop's drive: one attempt when due,
**at most one slot session per call** (the plan's one-at-a-time rule); a failure keeps the debt, backs
off retry_s and warns once per episode; a success logs the plan's line verbatim -
`--batch: slot N placed late: M of W` - and the next owed slot is due at the next step, so a card that
freed in bulk fills slot by slot without ever taking more than one session at a time. The hooks: `place`
(the engine's placement; -1 = the memory is not there, the debt stands), `log_line`, `warn`. Never
refuses, never stops (D-041/D-044).

### 2. 27baa2df8 - the test: engines/qfn/tests/core/slot_regrow_test.cpp (the plan's own test)

gpu::fake, the plan's shapes: "a card that starts short and frees later -> all slots placed, a request
served on a late slot; no change when everything fits at load." The fake card carries the placement -
the load and the book's place hook both carve with the fake's `malloc_device`, and the foreign grab
counts against the card with the engine's own bytes (gpu_fake.cpp's live_device_bytes) - so "the card
starts short" and "the card frees later" are the card's own figures, not a mock's:

- **scenario A, the incident replay**: 64 MiB card, a foreign process holding 56, --batch 16 places 4 at
  load (the 5th carve refuses - the incident's shape). The debt books 12. The first attempt while short
  fails and warns once ("4 of 16"); the retry backs off 10 s and the quiet between attempts does not warn
  again. The foreign process ends: `release_vram` + `note_freed` (the CLEAR) makes the next attempt due
  at once - not at the retry_s. The 12 owed slots then go in **one per step**, each logged with the plan's
  verbatim line ("--batch: slot 4 placed late: 5 of 16" ... "--batch: slot 15 placed late: 16 of 16"),
  the engine's slot table growing with each. The driver's room gate (the busy vector's shape: the 4 load
  slots hold the running requests) serves the waiting request on **the first late slot** - the plan's
  last ask. The book then attempts nothing more, and the card's free figure follows (64 - 16x2 MiB).
- **scenario B, the periodic fallback**: the memory frees with NO event at all (the give path / dedicated
  mode / a missed clear) - no note_freed - and the 10 s retry carries all 12 slots in.
- **scenario C, no change when everything fits**: 16 of 16 placed at load -> no debt, no attempt, no
  line, no warning; and a load that placed no slot (--batch off) books nothing either.

30 checks, 0 fails; `ctest -R ^slot_regrow_test$` rc 0. CPU only: no GPU, no CUDA, no engine (the
slot_fit_pair_test pattern).

### 3. f7fb9dae9 - the engine's half: generate.cpp + verify.cpp

**generate.cpp** - the book wired into the serve loop, four pieces:

- **the debt** (the --batch region): `batch_wanted0` saves what --batch asked for; `window_clamped` marks
  the slots_in_windows clamp's shortfall. The clamp is the window's rows-per-group limit, NOT the
  memory's - the clamped slots are not owed - so a clamped load books nothing, and neither does a
  grouped load (the group arithmetic - gmem/grp_of, the window's rows per group - is built for the
  load's slot count and a late slot would break it; the debt stands unbooked there, an open question
  below). Where the serve state exists (before foreign_pressure_step), `note_load(batch_wanted0,
  o.batch)` books the memory's debt - the fit before the clamp, and only when at least one slot placed.
- **the place hook**: the slot's sessions carved one per stage exactly as the load loop does (carve +
  session_init + zero + the elastic budget's real physical chunks + the first cells' fit + the host
  K/V's first cells pinned), then the verifier's slot lists re-init'd, then the MTP drafter loaded and
  bound with its residual rows, then the engine's tables grown by the one slot (bs / slot_used /
  slot_skip_live / turn_slot / slot_text here; the late hook's admission, idle and KV-print vectors
  there), then the plan's line and the driver's carrier (`INFO batch_slots=N`). A failed attempt leaves
  the engine exactly as it was - the partial carves freed whole, because the retry runs every retry_s and
  a stranded carve per attempt would be a leak; the budget chunks a failed attempt added stay in the
  budget's free pool (reusable by the give path and the later attempts, bounded by the owed count - there
  is no un-add; see open questions). `idle_vram` needs no resize: its accessors are bounds-checked and a
  slot never seen answers to its own t0 - right for a slot born now.
- **the gate** (`regrow_ok`): the grow resizes the admission vectors the reads' threads index. The gate
  is the engine's own "a read is beside the slots" predicate (slot_waits' shape: adm_reading /
  adm_queued / adm_paused / adm_stop_of) - and the serve thread launches the reads, so a clean gate
  means none can start until the grow is done. A resize never races a read; when a read is running, the
  book retries at its own pace.
- **the drive**: the pressure clear (foreign_pressure_step's want == 0 branch, beside
  Broker::regrow()) feeds `note_freed()`; the park tick runs `step(park_clock())` at the loop's own ~1 Hz
  pace, after foreign_host_tick so it runs with or without the conversation cache.

**verify.cpp** - `init_slots` becomes re-callable. The late placement re-inits the verifier with the
grown session list; the logit bias the admission set for the slots already there (the host figures, their
generations, the applied-rows counters) is now PRESERVED across the re-call, so a request mid-decode with
a bias keeps it (the next window's upload - sample_rows, dev == nullptr after the re-size - re-uploads
the kept figure) and the slot's end line still says its rows. The re-call runs between windows on the
serve thread (the book's pace): no window of this verifier is in flight, and a pipelined stage's odd
windows read their own buffers. (The commit staging and the batch arena are re-allocated as at the first
init; the old arena's bytes are not freed - the re-inits are bounded by the owed count; see open
questions.)

### 4. ded0a1695 - the driver's half: serve/qfn_engine.py + serve/server.py

**qfn_engine.py** - `StrataEngine._grow_slots(n)`: the slot tables (slot_q / slot_busy / slot_held /
slot_live / slot_conv) grow IN PLACE with the engine's batch - the pump's captures hold these very lists,
a rebinding would orphan them - and the room waiters wake onto the new slot under slot_cv: a request that
waited for room can now be placed there, the engine's BPLACE answering it. Both INFO paths ride it:
`_pump_dispatch`'s post-READY INFO branch (the standalone driver) grows when `INFO batch_slots=N`
outgrows `self.batch`.

**server.py** - the shared server's `_VlenLines` swallows the INFO lines before the dispatch sees them
(it folds them into the engine's facts and returns), so it gains the `grow_cb` the engine's
`_slots_grow` rides (wired in `QfnEngine._pump`): the shared server's driver grows the same way. The
engine never refused or stopped over the shortfall (D-041/D-044); the driver's answer to a grown batch is
one line - "the engine placed a late batch slot (4 -> 5); a request waiting for room can use it" - and
the waiters wake.

(Brief note: the task brief names `engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py`;
neither exists in this tree - `serve/qfn_engine.py` IS the driver's source (its header says "edit it
directly") and `serve/server.py` is the shared server, so those are the two files edited.)

## Checks run, and their results (CPU-only; no card touched)

1. **slot_regrow_test** (the plan's test): 30 checks, 0 fails; `ctest -R ^slot_regrow_test$` rc 0. Built
   and run against the CUDA-13.1 configure with the cards hidden (CUDA_VISIBLE_DEVICES=), TMPDIR under
   scratch/.
2. **HIP syntax check** (the mandatory gate): `tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
   -j 16` - "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201" (scratch/logs/hip-check.log).
3. **CUDA build** (compile only, never run - no card here): the setup's own configure line (tools/build.py
   --print) with -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc (13.1.115), sm_75,
   -DMAYA_BUILD_TESTS=ON, ggml at the pin - 232/232 targets, `qfn/saguaro-qfn` linked (117,769,304
    bytes), **0 errors**. The 7 warnings are the pre-existing set int-14o recorded (layer.cpp x5,
    conversation_file.cpp x2); none is introduced by this branch.  (Review nit, fixed here: "none is in
    a file this branch touched" was imprecise - force-recompiling the branch's own translation units
    surfaces three unused-variable warnings in verify.cpp - 1478, 1485, 4229 - all three byte-identical
    in base 44f97cb49: pre-existing, not new, but in a touched file.)
4. **Serve tests** (the driver's half): py_compile clean on both edited files, and the modules covering
   the changed paths pass one at a time against the venv python with the cards hidden -
   test_engine_stopped / test_line_pause / test_park_budget (28), test_batch_admit_fallback (14),
   test_context_panel (47), test_cut_tail (3), test_lone_in_main (14), test_delete_qe_refusals (13):
   119 tests, all OK. The FULL serve suite (`unittest discover -s serve`) does not complete in this
   environment right now: it stalls at a deterministic point (the log stops growing mid-run), and the
   same stall - the same log tail, the same point, no growth for 35+ minutes - was observed on the
   unmodified saguaro/q1-int-14r branch's concurrent run (a different worktree, none of this branch's
   changes), so it is pre-existing and environmental (the box is carrying several concurrent builds and
   suites), not this branch's. The stalled run was stopped; the focused subset above is this branch's
   serve evidence, and the gpu::fake test - the plan's own - is item 1.

## GPU / card checks left to the manager (this run has no card)

1. **The late budget add against an open expert cache**: `qsa_slot_budget_add` takes real physical VMM
   chunks from the driver's free pool (layer.cpp:2094 - `vmm_chunk_new` per granule). At load the budget
   is taken from free VRAM before the cache opens; late, the cache is open - if the memory is genuinely
   gone, the add is partial and `session_slot_fit` fails and the book retries (the designed behaviour);
   the card check is that a slot DOES place once the memory frees (the incident's shape, end to end).
2. **init_slots re-init under a live serve**: the bias preservation (verify.cpp) and the re-init between
   windows (no window of this verifier in flight) on a real batch with conversations mid-decode, a
   logit_bias request among them - its bias must survive the grow and its end line must still say its
   rows.
3. **The gate under continuous load**: placement defers while an admission read is beside the slots.
   Under a queue that never empties (the incident's 8 agents), confirm the 10 s retry finds clean
   windows and the owed slots actually go in - and that the placed-late lines appear.
4. **The MTP drafter's late bind**: prepare_rounds / reserve_prefill for a late slot while the main
   windows run (the load does them before any window; the book does them between).
5. **The driver's room wait**: 8 agents queued behind 1 slot -> the late placement -> a waiting request
   served on the late slot (the driver's tables grown in place, the waiters woken) - the standalone and
   the shared server's paths (the _VlenLines fold).

## Open questions

1. **Grouped mode books no debt.** The group arithmetic (gmem/grp_of, the window's rows per group) is
   built for the load's slot count; a late slot would break it. The incident was ungrouped (--batch 16,
   one group); grouped late placement would need the group setup re-entrant - larger than this plan. If
   the manager wants it, it is a follow-up.
2. **The window clamp's shortfall is not owed.** When --batch outgrows kVerifyMaxT, slots_in_windows
   clamps the working set (the window's rows-per-group limit); those clamped slots stay unplaced by
   design - they are the window's limit, not the memory's. The debt is the memory's only.
3. **The warn-once policy.** One warning per episode (the next failure after a success warns again). The
   47-minute incident had zero lines after load; now there is at least one warning per short episode plus
   a placed-late line per slot. If the manager wants a repeating reminder for a long shortfall (say every
   5 minutes), it is one field in the book.
4. **Failed attempts leave their budget chunks behind.** A failed placement's `qsa_slot_budget_add`
   chunks stay in the budget's free pool (there is no un-add API): reusable by the give path and the
   later attempts, bounded by the owed count - harmless, said here because it is not nothing.
5. **init_slots re-init re-allocates the commit staging and the batch arena** without freeing the old
   arena (verify.cpp): bounded by the owed count's re-inits (a few hundred KB each on the incident's
   shape), a deliberate non-fix for a one-shot-per-slot operation.  (Superseded by the FIX-FIRST pass:
   the re-call now frees the OLD staging - the pinned host mapping included - and the OLD arena, and
   drops the batch graphs captured against them; FIX-REPORT.md, finding 1.)
6. **idle_vram is not grown** (bounds-checked accessors, t0 fallback - correct for a slot born now). If
   the eviction ranking ever needs a late slot's idle history, IdleVram (evict_conversations.hpp) needs a
   grow method.