# REPORT - slot-takeover-stall (12-07)

The plan: PLAN-slot-takeover-stall.md - mangonel's all-card stalls, second cause (after the eviction
stalls were switched off): when a long prompt read finishes and moves into a --batch slot, the batch
decodes nothing for ~4 s (stall-20261207-113658.log), and after a reload every returning agent costs
the batch ~4-5 s (stall-20261207-113723.log). Base: saguaro/dev. No GPU runs were made (the cards
serve other work); everything below was verified by compiling and by CPU-only tests.

## What the investigation found (the plan's "find which of these steps run on the batch thread")

The handoff of a finished read into its --batch slot runs entirely on the serve thread, inside the
request handler, between two pump passes - and the pump is the only thing that launches the batch
windows. While the handler is in the handoff, no window is launched or collected for ANY slot: that
is the stall. The handoff's stretches, in the order they run (generate.cpp, the `admit_slot >= 0`
block):

1. `persist_slot` - the slot's old conversation saved (usually quick: written behind).
2. `copy_to_slot` -> `slot_admit_fit` -> `slot_fit` -> `session_slot_fit`:
   - the slot's pinned host copies grown in steps - the log's ~14 x "KV streaming: the host copy
     backs N cells now (7.70 -> 8.64 GiB pinned, 74-175 ms each)". (Some of those lines are the read's
     own solo ahead-fits on the reader thread - not a stall; the slot's and the other slots' one-step
     backings are the handoff's.)
   - `session_slot_fit` short on the VRAM ring -> `give(k)` per card, one card at a time, 0.3-0.6 s
     each (~1.5-2 s for four) - the 11:40 log's "elastic slots: CUDA%d's expert cache gives N MiB"
     lines. Each give device-syncs its card (waiting for whatever was in flight), evicts/moves
     experts, unmaps VMM chunks into the slot budget, uploads the residency table.
   - the other decoding slots backed a step ahead (`slot_fit(j, p + 2 + eslot_step)`), plus
     `elastic_idle` per card.
3. `copy_to_slot`'s copy itself: per stage, checkpoint save + K/V save into host images, then
   restores into the slot's sessions, with a whole-device sync between parts - "slot 4 takes 97054
   tokens (copied in 2109.7 ms)".
4. The slot's BSlot setup, the drafter's first proposal, the BADM line.

For the returning agents (11:40) the same handoff is preceded by (1) the conversation restored from
disk into the SOLO session and the tail read (the request's own work - see open question 1) and
(2)+(3) above. `SAGUARO_SLOT_GRID`'s grid checkpoints are host-side copies inside the setup (step 4) -
not a stall of their own.

## What changed (5 commits, all behind SAGUARO_SLOT_TAKEOVER, default OFF)

The plan's rule: "Exact (same tokens). Switch default ON only if exact; else OFF." Exactness needs
the card (no GPU runs here), so every behaviour change sits behind the switch, default OFF, until the
manager's card run passes. With the switch off, every path is the old code.

- **5715bb30e - steps 1-2**: the "slot %d takes" line now breaks "copied in" into persist / fit+copy
  / setup (nothing parses the line; the log can say which phase the gap was). And
  `SAGUARO_SLOT_TAKEOVER=1` grows the admit slot's pinned host copies in the background while the
  read runs (`SlotPregrow`, started before the cuts, target = the handoff's own fit target): the
  slice keeps each `g_host_mu` hold short so the read's own fits are not kept waiting; the thread is
  joined before anything else fits the slot (the handoff, a BYIELD give-way into the same slot) and
  on every way out of the request (RAII). The slot is this request's alone meanwhile (elastic_idle,
  ram_reclaim and the admissions' drop loops all skip `admit_slot`).
- **4f536abec - step 3 (plan item (a))**: `give`'s body split from its apply into `give_body` +
  `give`; `give_parallel`, called from `slot_admit_fit` for the admitted slot: every card short of
  budget chunks gives its cache's room at once, one thread per card, after ONE `apply_pending` on the
  serve thread and before the join the serve thread issues the collected prefetches (the expert source
  recycles its buffers - one thread at a time). What the bodies share is per card only (their cache,
  VMM range, residency rows, budget - the budget table is mutex-guarded). An over-give self-corrects
  (the settle takes the surplus back); an under-give costs nothing (the serial `slot_fit` that follows
  gives what is still short, as today). The debug give-guard keeps the serial path.
- **181074b7c - step 4 (plan item (b)'s copy half and (c))**: the handoff splits at the host images.
  The SAVE half stays on the serve thread (`takeover_save`: drain the groups in flight, the fit -
  pre-grown copies, parallel gives - then the solo sessions' running states and K/V into the job's
  images, under the same per-stage syncs the drained device makes free). The RESTORE half rides one
  worker thread per budget slot (`takeover_tick`, every pass of the serve loop and at its end): the
  images into the slot's sessions, the residency refreshes waited for per device on the worker's own
  copy streams (the serial path's per-stage device syncs did this wait whole-device), under a
  `ConvSyncScope` with the empty list - the worker's syncs wait on its copy streams only; other
  slots' windows are exactly what it must not wait for, and they keep launching while it works. The
  slot is marked `reading` meanwhile, so no window pads it (its group holds, as a slot-admit read's
  does without SAGUARO_PIPED_MTP), no settle, park, reclaim or turn save fits it, and a BGEN for it
  is refused until it lands. It joins when its restore lands: the drafter's first proposal, active,
  its BADM (deferred to the landing; the server's control reader tolerates the lines in between), and
  the landing's line carries the whole handoff's time. The queue is the burst's budget (item (c)):
  take-ins run `SAGUARO_SLOT_TAKEOVER_BUDGET` (default 1) at a time, each restore overlapping the
  windows instead of serialising the batch; the idle waits wake on a landing (the worker notifies),
  and the plain next-line wait becomes a takeover-aware one while a BADM is owed, so the engine never
  blocks with an answer pending. At the loop's end every take-in lands before the exit save sees the
  slots; a destructor guard joins any worker on the early-exit paths. A failed restore answers BADM 0
  and leaves the slot as it was found, as the serial path's failed copy does.
- **5a466dae1 - step 5**: the takeover's pure policy leaves generate.cpp for
  `strata/program/slot_takeover.hpp` (budget parsing, the queue's room, the grow's target = the
  handoff's own fit target) with `tests/program/slot_takeover_test.cpp`; `host_pressure_test.cpp`
  gains the arm pinning the plan's RAM-pressure question (below).
- **523f878fd - step 6**: `SAGUARO_SLOT_TAKEOVER_QUEUE` (default 4) caps the queue - a queued job
  holds its saved images (GiB-scale at 90K+ tokens) until its restore lands, so past the cap a
  handoff runs the serial copy instead of queueing (the burst's pinned memory stays bounded at cap +
  budget images).

## The RAM pressure question (the plan's "check the rule")

The rule (strata/core/host_pressure.hpp, unchanged): pressure = PSI memory "some avg10" > 10 OR
MemAvailable < 2 GiB OR pswpin RISING (one page between two 1 Hz samples counts). On a box with
146 GB free, MemAvailable cannot be the trigger - so the log's stage 1/2 lines were PSI or pswpin,
and the engine's own stage lines name which (each says "memory stalls some avg10 X", "N GiB
available" or "swap-in +N pages" - the manager's log has the answer). Page-cache churn from the
engine's saves: session saves write O_DIRECT when the filesystem takes it (conversation_file.cpp -
"no page cache"), so they churn the page cache only on a filesystem that refuses O_DIRECT (buffered
fallback); other workloads' churn can still raise PSI (writeback/reclaim stalls count as memory
stalls) with MemAvailable high. Two further findings:

- `host_available_memory` takes min(MemAvailable, the cgroup's own headroom) - inside a capped
  cgroup (container/systemd slice) the ENGINE'S limit decides, not the host's 146 GB. Worth checking
  on mangonel (`memory.max` / `memory.current` of the engine's group).
- The pswpin rule is the most sensitive term: any swap-in at all keeps `pressure_now` true, the
  ladder climbs one stage per second and never calms (30 s of NO pressure backs off one) - on a box
  serving other work, background swap-in can hold the stage at 1+ indefinitely. Stage 1 holds the
  conversation cache's growth (no new parks, no retained K/V) -> more conversations restore from disk
  -> the returning-agent path (the 11:40 stall) gets longer. A false alarm on a roomy box thus
  feeds the stall this plan fixes. The rule is shipped policy (PLAN-bl31) with its own test; it was
  NOT changed - the new host_pressure_test arm pins what can and cannot fire on a 146 GiB box, and
  the sensitivity is flagged for the manager as a policy question.

## Files

- engines/qfn/src/program/generate.cpp (the handoff, the pregrow, give_parallel, the takeover
  worker + tick + guard, the loop's beats, the BGEN reading-slot check)
- engines/qfn/include/strata/program/slot_takeover.hpp (new: the pure policy)
- engines/qfn/tests/program/slot_takeover_test.cpp (new)
- engines/qfn/CMakeLists.txt (the test's entry)
- engines/qfn/src/core/host_pressure_test.cpp (the 146 GiB arm)
- scratch/slot-takeover/run.sh (new, NOT committed: scratch/ is gitignored and tools/test_repo_tidy.py
  keeps task files out of the tree - the house rule; the manager runs it from the worktree)

## Tests run (CPU-only, one at a time) and their results

- `slot_takeover_test` (new; built scratch/build-tests, CUDA off): **all passed** - the budget's
  floor and atoi's rule, the queue's room, the cap's floor, the grow's target equal to the handoff's
  fit target across step boundaries and capped at the context.
- `host_pressure_test` (extended; same build): **89 checks passed** - including the new arm: 146 GiB
  available + calm PSI + flat swap = no pressure (stage 0 held); PSI 10.5 over the bar = pressure
  (stage 1); one swapped-in page = pressure.
- generate.cpp recompiled with the build's own flags after every step (scratch/build, CUDA on,
  sm_75): exit 0 each time, the one pre-existing unused-variable warning (the batch timing line,
  outside the edited ranges), none in the edited ranges.
- Not run (per the run rule, the plan names no test modules): the other engine CPU tests; no GPU
  binary, no engine run, no nvidia-smi.

## The card script (scratch/slot-takeover/run.sh, for the manager)

Per round (before = SAGUARO_SLOT_TAKEOVER=0, after = 1): a test copy of the card config on its port
with its own engine log and session folder (cardrun's surgery; the config is only read), DECODE long
streaming requests (default 8, capped at the config's --batch minus one), a watcher sampling the
engine log's BT lines every 100 ms (and timestamping the handoff's own lines), then the ~90K-token
request in (the server admits it to the free slot). The report: the largest flat span of the BT count
across the request (the window gap), the handoff's phase numbers from the log, the rows the decode
slots produced, and PASS (after: the request answered and the gap under GAP_MS, default 1000 ms).
`CFG=... ./scratch/slot-takeover/run.sh` (ROUNDS=both by default; TOKENS/DECODE/GAP_MS/PORT/
SAGUARO_TEST_EXE overridable).

## GPU tests left to the manager (none run here)

1. Build saguaro-qfn with the change (full build + link; here only generate.cpp's object was
   compiled) and run scratch/slot-takeover/run.sh before/after - the plan's measurement (a 90K read
   beside 8 decoding slots, max gap between batch windows, before/after).
2. Exactness (the plan's "same tokens"): the same requests answered with SAGUARO_SLOT_TAKEOVER=0 vs
   1 - token-for-token (greedy), including a layer-split (4-stage) config and a --batch-mtp config
   (the drafter's first proposal now rides the landing).
3. The 11:40 shape: a restart, then a burst of returning conversations - every BADM lands, the slots
   decode, the batch is not serialised; with SAGUARO_SLOT_TAKEOVER_BUDGET/QUEUE raised, the queue's
   memory stays sane (the images are GiB-scale per waiter).
4. The interactions the switch turns on: a BYIELD giving way into the admit slot mid-read (the
   pregrow stops, the copy is the serial one); a BSTOP during a take-in (the slot ends at its first
   window after landing - the restore is not cancelled); QUIT during a take-in (the teardown lands
   it); a failed restore (BADM 0 - the worker's restore is under a try/catch so an exception lands
   BADM 0 too, never std::terminate; hard to trigger, reviewed not run).
5. The RAM pressure lines on mangonel: which signal the stage lines name (PSI / available / swap-in),
   and the engine's cgroup limit if it runs containerised.
6. Only when 1-2 pass: flip SAGUARO_SLOT_TAKEOVER's default ON (the plan's rule).

## Open questions

1. **Plan item (b) is only half done.** "A conversation restored from disk for a batch slot goes
   straight into that slot (no solo restore + copy)": the copy half is done (it no longer serialises
   the batch - it rides a worker). The RESTORE half needs the whole request (restore + tail read +
   first token) to run in the slot's session - the read path is solo-session-centric (staging loan,
   checkpoints, the doorbell wiring all assume the main sessions). The way there is routing returning
   conversations through the SAGUARO_SLOT_ADMIT read path (which already reads beside the slots into
   the slot's sessions); that is a follow-up of its own, not a tweak. Until then a returning agent's
   disk restore + tail read still run on the serve thread (the batch decodes through a CONCURRENT
   read, but not through the restore itself).
2. **The other slots' one-step backings** inside `slot_admit_fit` ("the slots decoding beside it are
   backed a step ahead now") still run inline at the handoff - small per slot, but with many decoding
   slots they add up. The pregrow could cover them too (their targets move as they decode); left out
   of v1 - the card script's phase numbers will say whether they matter.
3. **The pregrow's prefix-mode cost**: on a box whose cards refuse pieces mode (the host copies grow
   as one registered prefix), a background grow re-registers the prefix with its own device sync -
   correct (the read's own ahead-fits do the same beside the windows) but it waits for in-flight
   windows. Mangonel's cards are expected to be pieces mode; the log's mode line says which.
4. **draft_first at landing** uses `ver.final_R_all()` at landing time (the serial path calls it at
   handoff): other slots' windows may have moved the verifier's state since, so the MTP proposal can
   differ - the answer's tokens do not (speculative verification is exact), but draft acceptance
   rates may differ slightly on the first window. Worth an eye in the card run's exactness check.
5. **The pswpin sensitivity** (above): one swapped-in page per second holds the pressure stage up on
   a busy box; whether the rule should need a minimum rise or a sustained one is a policy question
   for the manager (the rule itself was left untouched).
6. The switch stays OFF by default until the card run passes (the plan's rule). If the card run shows
   the after-round gap still big, the phase numbers in the log (persist / fit+save / setup, the
   landing's total) say where it went.