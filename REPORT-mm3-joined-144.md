# REPORT-mm3-joined-144.md

mm3-pictures-144 and mm3-dspark-144 were written and reviewed one after the other, but not with several chats.
This branch read both with the host's loop and answered the plan's five questions (PLAN-mm3-joined-144.md),
fixed what was wrong, and wrote unit 8 behind a switch.  Five commits, one per step:

- `519ff72caa` step 1 - the taps' order: the feed's event (`feed_ev`), and the one-thread premise pinned on CPU
- `c320ee056b` step 2 - the ring's answer, pinned by `test_ring_moves`
- `4f0c16ae0f` step 3 - the booking's answer, pinned by `test_booked_once`
- `5c071a42c5` step 4 - unit 8: `SAGUARO_MM3_DEV_LOGITS`, off until measured, pinned by `test_dev_logits`
- `3114b18577` step 5 - `docs/design/MM3-ON-HOST.md`: every unit's state and ONE ordered card-test list

Nothing ran on a card and no engine was started; `saguaro-mm3` stays the default engine and its program is
untouched.  The CPU build and tests, and the CUDA + HIP compile of the changed files, ran (below).

## The five answers

### 1. Can a neighbour chat's step, a prompt read beside, or the vision tower's lender run between the bind and the feed?

No - the three interrupters cannot run between a bind and its feed, because they are not on the thread that
binds and feeds:

- Every engine call is on the host loop's one thread: `HostLoop::run` drives `step()` (runtime/sched/src/
  host_loop.cpp:339, :369), the mm3 seat runs one lane (`Model::lanes()` defaults to 1, include/saguaro/model/
  model.hpp:603; `begin()` defaults to `decode`, :612), and the seat's rows go one after the other in
  `Mm3Model::decode` (models/mm3/mm3_runtime.cpp:243-249 the drafter path, :256-262 the batched path).  A
  neighbour's step, a read beside and a park are all the loop's own work - they happen between calls, never
  inside one.
- The vision tower's lender is the one thread beside - the encoder thread - and it touches only the experts'
  staging slots (`lend_slots` / `drop_slots`, src/mm3/mm3_model.cu:3760, wired at :2805-2806): never the taps,
  never the draft, never a ring.
- The waits that order the window, named: the all-device sync at the end of every forward (mm3_model.cu:4951-
  4954); the draft's stream IS the head's Dev stream (`draftm->load(pk, hd.id, hd.s, hd.blas, ...)` :2743, its
  cuBLAS bound to `d.s` :2338), so consecutive feeds are FIFO on the head's stream; a ring repoint is safe for
  kernels in flight (src/mm3/mm3_dspark.cu:386-387 - they keep the ring they were enqueued with); and
  `settle()` - the host's sync point before the ring moves - returns once the head's stream is done
  (`Model::settle_draft`, mm3_model.cu:5782-5787; the loop's `before_move` hook host_loop.cpp:183, the store's
  calls runtime/conv/src/store.cpp:959, :1660).

But the question's premise - "the taps are written on the head card's stream" - is only half true, and the half
that is not was a real race: the taps buffer is one engine-wide allocation on the head (mm3_model.cu:2761), and
while a tap layer ON the head writes them on the head's stream (the D2D at :4870, FIFO against the feed), a tap
layer OFF the head writes them on ITS OWN device's stream (`copy_peer`, :4871).  Forward N enqueues its feed and
returns; forward N+1's off-head tap-layer write can start while forward N's feed still reads the taps on the
head's stream - no wait ordered that, and every multi-row decode step with a tap layer off the head was exposed.
The rows path (`forward_rows`) writes the taps too while skipping the feed entirely (`draftm && !rows`), so it
was exposed as well.

The fix is the event `hop()` already uses across devices (mm3_model.cu:4586-4591): `feed_ev` (member :1208-
1211, created at the draft's load :2756-2760) is recorded on the head's stream after every feed attempt -
succeeded or not, a failed `context()` may have enqueued taps reads before failing (:4967-4971) - and waited on
at the top of the next forward on every tap device's stream (:4814-4822), so the rows this forward's tap layers
write cannot start before the feed that reads them.  Destroyed with the engine (:1360).

The test: the plan asks for a test that fails without the fix, and here is the honest state - the fix is inside
`src/mm3`, which has no CPU build path (the same class of gap the dspark review recorded for the tap-copy
ordering it left open), so no CPU test can fail without it.  What IS pinned on CPU is the premise the answer
rests on: the toy family now records the thread of every prefill, decode, read and propose
(`app/model_host/tests/toy_family.cpp`'s `note_thread`, handed out as `call_threads_of`), and
`host_pictures_test`'s `engine_threads_case` (app/model_host/tests/host_pictures_test.cpp:1342) runs a picture
chat - its encode held on the encoder thread - beside two draft-decoding chats and fails if any engine call did
not come from one thread.  The event ordering itself is the card run (the doc's card list, step 4: two cards,
`--parallel 2` with drafts - a tap layer off the head is what the race needs).

### 2. A chat parked, restored or rolled back (rewind = 0) with drafts on: is the draft ring rebuilt, and are drafts off until it is?

The ring is never rebuilt - every move carries it whole - so there is no rebuild window and no need to switch
drafts off for one:

- park copies the fixed part whole to the parked bytes (store.cpp's `part_to_host`, sized `fixed_bytes` at :235,
  called at :1676); `make_resident` fills it back whole (`fill_views` over `r.parked`, :1722).
- The reply-start checkpoint keeps every fixed part's bytes (`checkpoint` -> `each_fixed`, :1479) and
  `restore_checkpoint` copies them back over the part (:1576); `keep_undo` (:1613) and `go_back` (:1628) do the
  same for the device fault's way back.
- `rewind()` is 0 for this family, so the only rollbacks are to the checkpoint or an earlier point - all of
  which carry the ring whole.  A rolled-back chat's ring is exactly what it was at that point; the draft's
  context is then re-fed from the next forward's taps as usual.
- The host's own gating is what keeps drafts honest, and it is unchanged: a propose only ever runs for a
  resident chat in the decode phase, after open and read (host_loop.cpp's `begin_group`); the seat binds the
  conversation's ring per request (`Mm3Drafter::propose` -> `bind_draft_ring`, mm3_runtime.cpp:79) and re-checks
  the part's size and card per request (:69-77); a chat that is not resident is not drafted for, and one that
  comes back finds its ring as it left it.

Nothing was wrong to fix.  Pinned on CPU by `mm3_spec_test`'s `test_ring_moves` (models/mm3/tests/
mm3_spec_test.cpp:604): on the runtime's own store over a dspark pack, every byte of the ring part after park +
`make_resident`, after `checkpoint` + `restore_checkpoint` (fed back to the checkpoint's tokens), and after
`keep_undo` + `go_back` (fed back to the undo's position).  The dspark report's "rewind = 0 ... rebuilds the
draft state" gap is thereby answered: the ring is read back whole, not rebuilt; `rewind` 0 stands until a
measured card says the ring's 64-token slack could serve a few positions back.

### 3. The plan: the ring, the DSpark pack, the tower's room and the expert pool each booked once?

Yes - each exactly once, drafting on and off, pictures on and off:

- The ring is one fixed state part (`dspark_ring`, declared once by `describe`, models/mm3/mm3_spec.hpp:317-
  332), and `card_demand` books it once per conversation at its fixed bytes plus the allocation's rounding
  (`fixed_bytes * R + alloc_slack(full) * R`, app/model_host/host_plan.hpp:172 - for a fixed part `full` is the
  part's `fixed_bytes`).
- The DSpark pack's own device bytes (its MXFP8 matrices and its taps) are booked once on the head card's work
  (mm3_spec.hpp:276's `draft_plan_bytes` + `draft_taps_bytes` into `work_bytes`, consumed by card_demand's
  device line, host_plan.hpp:120); `external_ring` keeps the ring out of those figures (src/mm3/
  mm3_draft_ring.hpp:82), so the two never overlap.
- The tower's room is the demand's single `vision_loan_bytes` figure (host_plan.hpp:188, `s.vision->peak_bytes`
  once), which the planner counts into the FIRST card's must exactly once (runtime/mem/include/saguaro/mem/
  planner.hpp:466, `d == 0`) - not the head's, and not per conversation.
- The expert pool is the demand's single `expert_ram_bytes` figure (host_plan.hpp:129, the family's
  placement's), taken against the host RAM once by the planner's grant.

Nothing was wrong to fix.  Pinned by `mm3_spec_test`'s `test_booked_once` (mm3_spec_test.cpp:669) over the four
combinations (drafting on/off x the tower present/dropped): the head card's must delta of drafting on against
off equals the ring's hand-counted bytes (`draft_ring_fill`'s, test_dspark's count) at 2 conversations with its
rounding plus the draft's device bytes counted from the pack's keys - and the same delta with the tower present,
so the draft's booking does not depend on it; the loan equals the spec's `peak_bytes` with drafting on AND off
and is 0 without a tower; `mem::plan`'s card 0 must grows by exactly the loan kept against dropped while the
head's must stands; the expert RAM figure is the same positive figure in all five demands.  Each check fails if
any item is booked twice or not at all.  (The first run caught my own wrong claim - the loan with drafting off
is booked too, the tower being independent of the draft; the test was corrected, not the code.)

### 4. Unit 8: the logits stay on the head's card in the host's window and its device picker takes them

Written behind `SAGUARO_MM3_DEV_LOGITS`, OFF until measured - models/hy4's unit 2 (`SAGUARO_HY4_DEV_LOGITS`
since hy4-rows-144), the same shape (commit `5c071a42c5`):

- The switch: `dev_logits_on()` (models/mm3/mm3_spec.hpp:205-208; only `1` turns it on, as hy4's).  `describe()`
  then names the head card - the last stage's, where the head's rows and the draft are - as the placement's
  `logits_dev` with the note saying so (mm3_spec.hpp:309-313); off or at any other value it stays -1, the
  window in host memory and the picks on the host, as every unit before had it.
- The host's side needed no change - it was already wired to that declaration: `host_main.cpp:1275` takes
  `head_dev` from the placement's `logits_dev` on a device seat; `host_loop.cpp:204` allocates the window on
  `head_dev` and :985/:1937 set its `where` to `kDevice` with it; the device picker runs on `head_dev` unless
  `--pick host` (host_main.cpp:1306 - note: step 4's commit message misattributes this line to host_loop.cpp;
  it is host_main.cpp).
- The family's side: `window()` takes `kDevice` as well as `kHost` and says which it is (a unified window is
  still refused by name; mm3_runtime.cpp:329-337, `dev` at :334); prefill and decode pass it to the engine
  (mm3_runtime.cpp:215, :249, :262); `bind()` says the switch's load line as hy4's does (:164-166).
- The engine's side: `Model::forward` / `Model::forward_rows` take `logits_dev` (src/mm3/mm3_model.hpp:182,
  :218-219; default false - every other caller untouched), `chunk_`'s head copy stays card to card
  (`cudaMemcpyDeviceToDevice` on the head's stream, both the fast head's GEMV path and the `kHeadRows`-blocked
  path; mm3_model.cu:4928-4947), ordered before the call returns by the all-device sync below it (:4951-4954).
  Host memory keeps the pinned staging buffer, the sync and the host's memcpy, byte for byte as before.  The
  tensor-parallel path refuses the switch by name (mm3_model.cu:5813-5817; its copies go to the host, as hy4's
  does), and the family refuses tensor parallel anyway.
- The declaration is pinned by `test_dev_logits` (mm3_spec_test.cpp:763): -1 by default, at `0` and unset; the
  head card at `1` with drafting on AND off; the note by name; off again where unset.  Fail-without-change,
  demonstrated: with the declaration's assignment disabled (`if (false && ...)`), rebuilt and run, the test
  fails 3 of its checks (mm3_spec_test.cpp:786, :787, :795 - 248 checks, 3 failed); restored, 248 checks,
  0 failed.
- No env registration was needed and none was made: `models/` is outside `check_env_ban`'s scanned trees (the
  hy4 precedent - `SAGUARO_HY4_DEV_LOGITS` is registered nowhere either), and `names_check --check` flags the
  new name exactly as it flags hy4's and the 21 other pre-existing ones (below).

The card-to-card copy and the picker's run are the card's side: the doc's card list, step 2.

### 5. MM3-ON-HOST.md

Rewritten (commit `3114b18577`): the state of every unit (1-5 and 8 written, not run on a card; 6, 7, 9 left,
in order), the logits line and unit 5's known checks brought up to what this branch established, a unit 8
section, and ONE ordered list of the card test steps - smallest machine first, with commands and expected
results (the machine, pack, profile and fallback are the dspark report's: mangonel 4x T4, cards held first,
`/opt/llm/models/MiniMax-M3.1-Flash-Maya-S/pack`, the one-card 8192 fallback).  None of the commands was run -
the branch had no card.

## Proven

- `mm3_spec_test`: 248 checks, 0 failed - twice: the CPU build (`scratch/build-cpu`) and the engine-linked CUDA
  build (`scratch/build-cuda`, nvcc 13.1, sm_75, `SAGUARO_HOST_MM3=ON`).  This branch adds `test_ring_moves`
  (step 2), `test_booked_once` (step 3) and `test_dev_logits` (step 4): 206 -> 240 -> 248 checks.
- `host_pictures_test`: OK - `engine_threads_case` passes on both the host and the device seat (the new case;
  the toy family's thread recording changes nothing else).
- `host_loop_test`: OK (exit 0, 0 FAIL) - run after the toy family's change, before the later steps (which do
  not touch it).
- CUDA build: `mm3_engine`, `maya-mm3` (saguaro-mm3) and `saguaro-model` (`SAGUARO_HOST_MM3=ON`, the registered
  family) all build clean - only the pre-existing `mm3_os.hpp` volatile warning and the other files' pre-existing
  ones.
- HIP: `-fsyntax-only` clean for gfx1201 (ROCm clang, through the check's own configure) on the two changed
  compile units with a HIP part - `src/mm3/mm3_model.cu` and `models/mm3/mm3_runtime.cpp` (the tool's configure,
  the changed files only: `scratch/hip_changed.py`).  The changed headers are covered transitively through them;
  `mm3_spec_test.cpp` is CPU-only and has no HIP part.
- Lints: `check_env_ban` - 3201 reads, all in the allowlist; `stdout_lint` ok; `hex_escape_lint` OK;
  `raw_alloc`, `product_name`, `err_lint` clean.  `names_check --check` fails as it does at the base: 23 names
  the tree reads and the CSV lacks - qfn's, serve's, hy4's (including the pre-existing `SAGUARO_HY4_DEV_LOGITS`)
  and the new `SAGUARO_MM3_DEV_LOGITS`, flagged exactly as its hy4 counterpart.  Teaching the scanner the new
  name means re-running `names_scan --csv`, which would sweep the 22 pre-existing ones too - a dedicated pass
  owns that, not this branch.
- Fail-without-change: `test_dev_logits` (demonstrated above).  `test_ring_moves` and `test_booked_once` pin
  behaviour that was already correct (steps 2 and 3 found nothing to fix): they fail if a move drops a ring byte
  or if any item is booked twice or not at all.

## Not proven (needs a card)

- Any answer, speed or memory figure on a card; nothing was run and no engine was started.
- The taps' order fix under concurrent rows (the doc's card list, step 4) - the race it closes is only reachable
  with a tap layer off the head and two or more cards.
- The logits window on the card and the device picker's run (step 2), the vision lender's race (step 3), the
  whole-join premise under real load (step 5), and the dspark report's own gates (step 1).

## Known gaps

- **Step 1's engine fix has no CPU fail-without-change proof.** `src/mm3` has no CPU build path, so no CPU test
  can fail without the event ordering; `engine_threads_case` pins the premise (the engine is driven by one
  thread), not the fix.  The dspark review recorded the same class of gap for the tap-copy ordering it left
  open; this branch closes the ordering and leaves the proof to the card run.
- **Step 4's commit message misattributes one line**: the picker wiring is host_main.cpp:1306, not
  host_loop.cpp:1306 as the message says.  The code and this report carry the right reference.
- **`rewind` = 0 stands**: the ring is carried whole by every move (proven above), but whether the ring's
  64-token slack could serve a few positions back is unmeasured.
- **The vision lender's race (unit 4) is unchanged**: `lend_slots` mutates the expert / staging slot table while
  an encode can run beside decoding rows; `SAGUARO_MM3_VISION_LEND=1` is the card run's test switch (the doc's
  card list, step 3).
- **`engine_threads_case` pins the toy family's calls**, not a real engine's: a future multi-lane host (unit 6)
  would need to revisit what "one thread drives the engine" means (the mm3 seat is one lane today).
- **`config/names.csv` lacks the new switch**, as it lacks hy4's and 21 other pre-existing names (above).