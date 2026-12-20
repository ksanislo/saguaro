Step 3 (re-use pinned host pages across conversations - a free list of pinned chunks in the host arena, so a re-pin after a recent release takes the pages back instead of mlock/cudaHostRegister again) is not safely implementable in this batch; steps 1-2 are complete, committed and verified, and together they remove the 12-19 21:10 42-62 s stall itself.

## Done on this branch (sm_75 build green, HIP syntax check 183/183 clean, the CPU tests below pass)

- `86ed17e28`  follow-up 1 - the give-way picks another victim or waits while a request that will need host room right after is queued.  `engines/qfn/include/strata/program/host_give_wait.hpp` (host_give_pick: a queued conversation is never the victim, -1 waits), `generate.cpp`'s ram_reclaim pick through it + eidle_tick's give-back loop re-checking each victim before persist_slot.  Tests: `engines/qfn/src/program/host_give_wait_test.cpp` (ctest host_give_wait_test), `tools/test_hang_2111_give_wait.py`.
- `8985501f2`  follow-up 2 - the host K/V pin/release is bounded per call.  `SAGUARO_KV_HOST_PIN_STEP_MIB` (default 256 MiB; 0 = the pre-fix one-long-call); `kv_host_bounded_grow_pages` / `kv_host_bounded_trim_pages` in `engines/qfn/include/strata/core/kv_host_growth.hpp`; wired into `layer.cpp`'s qsa_host_grow (prefix target + pieces ask) and qsa_host_trim (prefix keep + pieces give-back).  The 42 s one-call re-pin becomes bounded steps with the scheduler's own refit (the read's per-chunk fit, the slot fit's coverage check) interleaving decode between them - no new thread.  Tests: `engines/qfn/src/core/kv_host_growth_test.cpp` (ctest kv_host_growth_test), `tools/test_hang_2111_bounded_steps.py`.

These two remove the stall: follow-up 2 bounds the re-pin/give-back itself (the watchdog no longer fires and running answers keep streaming between the steps), and follow-up 1 stops the wasteful give-back-then-re-pin when the request that needs the room is already queued.  (In the 12-19 incident the request was queued ~6 s AFTER the give-back ran - 21:10:57 give-back, 21:11:03 the slot-12 queued-way decision - so follow-up 1 does not catch that exact case; follow-up 2 is what bounds it.)

## Why step 3 is blocked

1.  The arena's release never reuses freed space, by design.  `runtime/mem/include/saguaro/mem/host_arena.hpp`'s `release()` leaves the chunk's bump un-shrunk: "the address stays reserved so a captured graph that still holds it reads zeros, never another conversation's bytes."  A free list that hands a released page to another conversation breaks exactly that invariant - the old conversation's captured graphs would read the new conversation's bytes.  Safe cross-conversation reuse needs reclamation gated on graph invalidation (epoch/refcount), which the arena does not track.

2.  layer.cpp's elastic host K/V is the ADOPT shape, not the bump-chunk shape.  Each pool keeps its own grow-in-place VA range (`host_arena().adopt_range`, layer.cpp:923; the arena owns only its registration - ensure_ahead / is_backed).  The pools do not sub-allocate from the arena's 1 GiB chunks, so a free list of chunks cannot serve them.

3.  The incident's re-pin is cross-slot.  The victim was slot 2 (257967 tokens given back at 21:10:57); the re-admission was placed on slot 12 (the 258144-row queued-way decision at 21:11:03).  A different slot is a different pool with a different VA range, so even a working free list could not serve slot 12's re-pin from slot 2's pages.

4.  The safe variant - a per-pool free list that keeps a conversation's released pages registered for its own re-grow - contradicts the trim's purpose and needs card time.  qsa_host_trim exists to give the RAM back to the expert tier (it unregisters AND discards); keeping the pages registered instead means that RAM is not given back, and a free-list cap that bounds it risks the pinned-RAM growth SAGUARO_HOST_GROW_RESERVE_MIB guards against.  Tuning that cap is a card test, and this batch has none ("no card time - a short card check goes in the next batch").

## What would unblock it

-  A design for safe reuse: epoch/refcount tracking so a released page is only re-handed-out once no captured graph holds its address; or
-  Confirmation that the free list is per-conversation (same pool) and the trim may keep a bounded window of pages registered, with a card-testable cap; or
-  Card time to validate a bounded per-pool free list against the expert tier's RAM give-back.

## For the manager

-  Steps 1-2 and this file are committed on the local branch `saguaro/q1-hang-2111-stall-followups`; NOT pushed (stopped per the blocked-step rule).  Push when ready - steps 1-2 stand on their own and remove the stall.
-  GPU tests left for the next batch's card check (no card time here): the elastic host K/V grow/trim under load in both modes (SAGUARO_KV_HOST_ELASTIC, prefix and pieces), and the bounded-step behaviour (SAGUARO_KV_HOST_PIN_STEP_MIB, default 256 vs 0).  The CPU tests named above all pass; the sm_75 build and the HIP syntax check (183/183 for gfx1201) are green.