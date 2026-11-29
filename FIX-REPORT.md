# P125x fix report (review f61d10d44, FIX-FIRST): finding -> what changed or why not

Branch saguaro/q1-p125x-resume-keep at REVIEW-RESULT.md's "P125x review - FIX-FIRST". One FIX-FIRST
finding and six nits; four nits taken, two left with reasons. Each fix is its own commit; no file was
handed to a sub-agent and serve/qfn_engine.py was only ever produced by tools/saguaro/extract_qfn_engine.py.

## 1. FIX-FIRST - a refused park spilled a paused read's file with half-written cells as complete - FIXED (acad11587, engines/qfn/src/program/generate.cpp only)

The finding as written: park_body attaches the pause to the image and MOVES the rows into it
(generate.cpp:11531-11548), then clears the live record (drop_read_pause at 11547) BEFORE put (11550);
if the RAM park is refused - `put` says no when `n > budget_ - held` (conversation_cache.hpp:536) or
make_room cannot free enough (its 432-455 / evict_oldest 463-477, where P125x made the OTHER paused parks
immovable, widening this very refusal) - the `if (!stored) spill()` ran with `read_pause.pos < 0` already,
spill_current's guard (11288) passed, and spill_from filed `live` THROUGH the paused chunk with
`SessionDir::write_now`, which carries no pause guard (write()'s backstop, session_dir.cpp:140, is not on
that path, and a fresh capture never carries a pause field) - a file that looks complete while its cells
above the pause hold only the layers below it, untrustable by the trust cap because a disk image never
says it is paused.

Fix exactly as the review words it: `if (!stored && !parked_paused) spill();` (generate.cpp:11564), with
a comment naming the reason. The read's rows left with the refused image either way (put only moves the
image into the cache on success), so skipping the spill leaves the honest UNSAVED the policy promises:
the next request re-reads, exactly like the drop_unsaved releases. The other spill in that park - the
RAM-floor path at 11525 - sits BEFORE the clear, where spill_current's own guard still holds, and was
left alone.

Why `!parked_paused` and not a pre-clear "was paused" flag: the record at 11532 can only be armed while
`sp` holds the rows (the DONE keep needs `sp.pause_rows_bytes() > 0`, 23876; the restore arms only when
give_pause took the rows back, 20969-20978; drop_read_pause is the only clear of both), so the guarded
`if (!pause_rows.empty())` cannot see a paused record with empty rows - `parked_paused` is exactly
"this park cleared a live pause".

Test: none added, per the review's own note - park_policy_test.cpp tests the header alone and
test_priority's fakes never reach the C++ park. CARD NOTE for the manager's lost_read.sh run: the
refusal path needs the parked pause (~550 MiB of rows) to exceed the budget a pool-shrink left - the
mortar shape that produced this round's refusals - and its observable is the invariant, not a printed
line: a lost_read PASS whose "continued: M" figures never exceed their "paused at P" positions and whose
final pass reuses the whole prompt says nothing was filed mid-pause; a FAIL whose REUSED figure exceeds
the last pause's position after a RAM-pressure release is this spill.

## 2. LOW (carried) - an abandoned paused park pins RAM to the hard floor at the default SAGUARO_PARK_IDLE_S = 0 - NOT CHANGED

No fix is asked and none is cheap and local: the only knobs are the default (generate.cpp:10938) or a
new pause-only idle rule. The default applies to EVERY parked conversation, not just paused ones -
raising it silently changes the release policy of the whole cache (an active conversation's parked
prefix could start leaving after N idle seconds on boxes that never asked for it), and the last time a
pause story changed this default (P125j's 0) the manager round reverted it. With make_room/evict holding
the park (the review agrees that hold is wanted - it is step 2's own hole-1e fix) the severe floor frees
it, which is the documented last resort; the idle exit is a documented option, not the only door.
Default policy is the manager's call (a SAGUARO_PARK_IDLE_S set in the card config already exercises the
idle pass) - left for that decision rather than decided inside a fix round.

## 3. LOW - "never evicted" over-claimed (drop_superseded still removes a genuinely superseded paused entry) - FIXED as the wording (fe2b6d1a3, report only)

Behaviour left exactly as the review grades it ("genuinely superseded ... defensible"): the new park
holds everything the removed one did plus more. The invariant sentence in REPORT-p125x-resume-keep.md
step 2 now reads what the code does: NEVER on disk, never written, and NEVER evicted by
make_room/evict_oldest nor released by park::release - with drop_superseded's genuine-supersede case
named beside it and kept in the open questions, as both rounds asked.

## 4. LOW - the batch driver's `reused` is one attribute shared by all slots - NOT CHANGED

Same shape as the pre-existing `self.progress` the review itself names: the QFN protocol's RESUME line
carries no slot id on the solo-GEN leg and the server's continued line (serve/server.py:6006-6016) reads
the driver attribute without knowing which slot served the request, so a per-slot figure needs a protocol
plumbing (slot-tag the RESUME, key `reused` per slot, route it to the waiting request's own read) across
generate.cpp's batch printf, the _control reader and the Service line - not a cheap nit, with zero
observable effect at the batch_slots=1 the card and both TheResumeLine cases use. The corruption risk
here is a wrong DISPLAYED figure beside slot interleaving; the engine's own reuse (the thing step 2
protects) is per-request in the engine and untouched. Left as an open plumbing item.

## 5. LOW - kill -0 succeeds for the dead-but-unreaped child, so the instant bail could still spin - FIXED (9f780abf7, tools/card_tests/lost_read.sh only)

Added a `low_running` helper - kill -0 plus the ps state, a Z child has ended the read too, with no ps
answer it believes kill -0 as before - and the three LOW_PID bails (the position wait and both new
instant bails) use it, so a returned-but-unreaped low request fails its wait at once instead of spinning
toward the 90 s give-up. bash -n clean.

## 6. DOC - report citations drifted against the merged tree - FIXED (fe2b6d1a3, REPORT-p125x-resume-keep.md only)

Every cited line re-grepped at the final tree of this round (which is where the review's own numbers
must move again after the fix commit's +5 at generate.cpp:11559): captures 21574-21578 / 21919-21948,
DONE keep 23876-23905, park block 11531-11548 with the guard at 11551, adopt 20969-20995, go_on clamp
21167-21195, RESUME print 21227, periodic checkpoints 12012-12045, park_tick 19121-19207;
session_dir's same-head clause 196 (was 191 - the pre-fix file), entries_of 19-29, release()'s
write_drop branch with its refusal at 52-58, plan()'s drop pass 154-160, SavedConversation's comment
180-190, make_room/evict_oldest 432-477; serve/server.py's own line driver at 2249-2251 solo / 2488-2491
route / property 1944-1960 (was ":1523+"), continued line 6006-6016 with resume_note at 6238, engines
solo RESUME 3050 (was 3039-3041), _control 1955-2036 generated into qfn_engine.py 1510-1591, per-request
reset 1885 (was 1874). Passages that describe the PRE-fix hole say pre-fix instead of citing a line the
fix no longer has.

## 7. DOC (carried) - report prose cites outside-repo paths - FIXED in this round's prose (fe2b6d1a3; this file)

REPORT-p125x-resume-keep.md's build/test section now names "the pinned ggml checkout (third_party/
llama.cpp at 3cf03257f, outside this repo)" and "the install's venv interpreter" instead of the /data
and /opt paths; this fix report likewise carries no absolute out-of-repo path. The old FIX-REPORT.md
line the review cited is gone with this file's replacement (its content stands in git history). No
secrets anywhere, as the review verified; the card scripts' /opt .venv DEFAULT line is the pre-existing
convention the review excuses, so it stays.

## 8. DOC - serve/server.py:420 stale comment + the carried P124v2 stale-stage_ms nit - FIXED (2987b4dc9, serve/server.py only)

(1) The SAGUARO_PRIORITY_IDLE_S comment still said a batch slot's read is NEVER cut (keeps_stopped_read
and not batch) - the range's own P125m gate cut that claim: the comment now states the shipped rule
(a --batch read is cut while the engine pauses it, pauses_batch_read; an engine without the pause still
runs its cut read on). (2) The stale-stage_ms nit: _read_span_s subtracts stat.read_hb's stage_ms, and
this tree's merges never took the P124v2 round-3 fix - the read_hb clears at _read_start and the restart
branch live on c10ddb6a3, which is NOT an ancestor of this branch (verified with git merge-base), so a
PREVIOUS read's last beat shrank a new read's span and gated the stall check with an old beat. Both
clears restored at both sites (under status_lock like their neighbours), comments kept short and named
for the round. engines/qfn/serve/server.py untouched; extract_qfn_engine.py run and it reproduces
serve/qfn_engine.py byte-identical (sha256 7f4587be, same as the review's, tree left clean).

## What ran here

- serve.test_priority (the plan's module, ALONE, once after all code edits): 83 tests OK in 115.2 s.
- engines/qfn/src/program/generate.cpp: g++ -fsyntax-only with scratch/build-p125x-card's own
  DEFINES/INCLUDES/FLAGS: RC 0, one warning, pre-existing (unused variable, far from the change).
- serve/server.py: py_compile OK; engines/qfn/serve/server.py untouched, the extractor reproduces
  serve/qfn_engine.py byte-identically (7f4587be unchanged).
- tools/card_tests/lost_read.sh: bash -n OK; the low_running shape was reasoned through (kill -0 true +
  state Z -> bail; no ps -> kill -0's verdict), no card run.
- park_policy_test.cpp NOT built or run (the plan names only serve.test_priority; the C++ change is the
  one park-path line above, syntax-checked). No builds, no servers, no GPUs.

Commits: acad11587 (1), 9f780abf7 (5), 2987b4dc9 (8), fe2b6d1a3 (3/6/7), this file (the report).
