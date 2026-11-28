# P125x review - MERGE-WITH-NITS

MERGE-WITH-NITS. The P125x fix (a parked paused read never counts as on-disk, never written,
never evicted; the batch control reader parses RESUME) is correct, gated so the feature-OFF
paths are untouched, lock- and thread-clean, and its tests really exercise it; the nits below
are LOW/doc-level, none blocking.

Scope: `git diff 463c09b26..HEAD`. The base predates the two merge tips the plan names
(77b98a439 P125j, 75b11fefd P125k), so the net diff also carries their branches' already-reviewed
P125m/P124v2/P125e work (verdicts recorded in those log commits). Reviewed in depth: the P125x
steps 512d8ce08 / a6dd3a7ec / 05f114e5a / f377052d2 / 5c972d2e2 and the merges' resolution of the
pause chain (arm, capture, keep, park, release, adopt, resume).

## What verifies

- Generated file: `tools/saguaro/extract_qfn_engine.py` re-run reproduces `serve/qfn_engine.py`
  byte-identically (sha256 7f4587be... before == after, tree clean); the WIP commit 05f114e5a
  carries source + regen together, the same 11-line hunk in both. No hand-edit.
- OFF path: every new branch is gated on a pause that only exists when SAGUARO_LAYER_PAUSE armed
  it - prefill.cpp:3000-3001 (`lp_on` needs the hook AND `layer_pause_wanted()`), park's
  `read_pause.pos >= 0` (generate.cpp:11532), `SavedConversation::paused()`
  (conversation_cache.hpp:189). With the feature off: park_policy.hpp:156/165 conditions reduce
  to the old ones, park_release.hpp:24-25 keeps the old short-circuit (and the old
  null-image-into-saved() shape), conversation_cache.hpp:438/469, session_dir.cpp:140 are dead,
  and the PauseArm hook (generate.cpp:21561-21565) is armed but never consulted. Byte-identical.
- Locks/threads: the diff adds no mutex, lock_guard, thread or atomic (diff-scan empty). Cache has
  no lock by design and everything new runs on the serve-loop thread (park_tick generate.cpp:19116,
  entries_of/release park_release.hpp:19/42); `SessionDir::mu_` is taken only inside
  saved()/write()/claim() with no nesting; `image->paused()` reads immutable parked fields.
- Stdout: the RESUME branch (engines/qfn/serve/server.py:2001-2011, qfn_engine.py:1564+) prints
  nothing and yields nothing - line cadence through `_control` is unchanged; the engine's
  RESUME printf (generate.cpp:21222) is a whole-line printf from the serve-loop thread, as before.
  `reused` (qfn_engine.py) has exactly one consumer, the continued line
  (serve/server.py:6000-6009), gated by `resume_note` (set at :6232 from the cut's pos) - the
  value an ordinary request now also carries is inert.
- Invariant coverage: entries_of (park_release.hpp:22-26) reads the SHARED image's `paused()`, so
  the same-head clause (session_dir.cpp:184-191) can no longer call a paused park on-disk beside
  the stale leg-1 file; plan() skips it in the drop pass (:156) and the write_drop pass (:165-175,
  hard floor only, unsaved) and in the idle pass (:187-192, unsaved); release() refuses its write
  (:52-57); SessionDir::write refuses outright (session_dir.cpp:140); make_room/evict_oldest hold
  it (conversation_cache.hpp:437-439, 468-470). Claim on the card shape: run 2 adopts the paused
  image (generate.cpp:20964-20974), lands at the chunk end (70,400 = pause_pos+tokens) and go_on
  re-enters the newest chunk (21161-21172) - reuse 70,400, not the stale 42,240.
- Tests really exercise it: park_policy_test.cpp:157-186 - the stale (on_disk+paused) entry is
  neither droppable under ordinary pressure nor written at idle, and leaves unsaved at the hard
  floor - fails without the plan() changes; test_priority.py:1543-1564 drives the REAL
  `_qfn_engine_class` driver (batch_slots=1 -> generate -> generate_batched -> _control,
  qfn_engine.py:2522-2531/1872) against a fake engine whose RESUME precedes its first PP - fails
  without the _control branch (the per-request reset, qfn_engine.py:1872-ish/1187, leaves 0).
- Run here (one at a time, no GPU, no servers): `serve.test_priority` - 83 tests OK (122.6 s),
  incl. the new batch RESUME case and IdleGraceDefault (grace back at 5, serve/server.py:420).
  `park_policy_test.cpp` compiled clean standalone (g++ -std=c++20) - not run: the plan names
  only serve.test_priority.
- No secrets (diff-scan: only api_key-DROPPING lines in card scripts); code writes stay in-repo
  (card scripts default to `scratch/...`); the two absolute paths in the diff are report prose
  (nit 4).

## Findings (severity)

1. LOW - a parked paused read that is never resumed holds its RAM until the hard floor with the
   defaults. evict_oldest/make_room hold it (conversation_cache.hpp:438/469) and plan() releases
   it only `hard` (park_policy.hpp:166-174) or past the idle limit (:187-191) - but
   SAGUARO_PARK_IDLE_S defaults to 0, so an abandoned cut read's park (client gone; "resumes
   within seconds" then false) is evictable by nothing. Consequence: once budget/pool fills with
   such parks, make_room returns false and the physical-RAM gate refuses new parks
   (generate.cpp:11422-11427, 11466-11472 -> spill, no corruption), and park_tick re-plans every
   second against an unreachable `need`. Accepted trade per the report ("stays under
   budget/pressure/pool-full"); worth a SETTINGS.md sentence or an idle bound on paused parks.
2. LOW - the commit-message/doc claim "never evicted" is broader than the code:
   ConversationCache::drop() (conversation_cache.hpp:341-348) and drop_superseded() (:504-520)
   still remove a paused entry - the first is what the severe/idle unsaved release needs, the
   second is the report's open question 2. Traced the reachable paths: same-conversation matches
   TAKE the entry (20550-20555) rather than supersede it, and borrows deeper than pause_pos are
   refused (20531-20540), so drop_superseded's exposure is a lost (re-readable) read, never a
   half-written one - consistent with leaving it, but park_policy.hpp:18-21 should say "never
   evicted for another snapshot" (make_room/evict) rather than reading absolute.
3. LOW (carried, not P125x) - the P124v2 round-3 nit ships in this diff's merged tip:
   serve/server.py:4644 `_read_span_s` subtracts `stat.read_hb`'s stage_ms, and the read-restart
   branch (:4828-4838) never clears `read_hb` (set only at :4734), so the first beats of a
   retried/sliced read under-subtract by the previous leg's staging (rate slightly high for a
   second). Recorded green-with-nits at 5c9551527; one-line clear at 4830 would close it.
4. NIT - stale parenthetical: serve/server.py:420 says "a batch slot's read is never cut
   (Service._sliced: keeps_stopped_read and not batch)", but _sliced since P125m also cuts a
   batch engine's GEN-lane read via `pauses_batch_read` (serve/server.py:6056-6058, and the
   QfnEngine docstring at 10039-10044 says so). The grace-5 decision itself stands (slot reads
   are indeed never cut; the engine arms only where it captures, generate.cpp:21561-21565);
   wording only.
5. NIT - REPORT-p125x-resume-keep.md:117-120 quotes outside-repo paths (build's GGML dir, the
   venv interpreter) in prose; same wording nit raised in earlier rounds - harmless, but the
   report is the natural place to say "on the manager's box" instead.

## Not re-litigated

P125k's narrowed waits (conversation_copy.hpp:303-324, conversation_snapshot.cpp:404-448,
conversation_state.cpp:47-57) and the P124v2/P125e hunks are the branches' reviewed states as
resolved by the manager's merges; the merge-resolution spots that matter to P125x (keep
23871-23901, park 11528-11551, adopt 20956-20989, borrow 20531-20540, resume 21161-21189, arm
21559-21575, concurrent leg 21912-21946, resume H2D order prefill.cpp:3249-3259 with the
stream-sync the BLOCKER round demanded) were re-checked line by line here and are coherent.
The end-to-end proof stays what the plan says: lost_read.sh on mortar (manager's step).
