# P125x review (round 3) - MERGE-WITH-NITS

MERGE-WITH-NITS. The round's FIX-FIRST is fixed exactly as written and verifies at HEAD, the two
restored nits are right, the step-2 invariant and the step-3 RESUME branch still hold, the OFF path
is dead-branch-for-dead-branch unchanged, the range adds no locks, threads or stdout writers,
serve/qfn_engine.py re-generates byte-identically, and the plan's module passes (83 OK, run alone
here). Nothing blocks a merge; what remains is one pre-existing readout fix this branch never took
(a merge reminder, not a diff fault), two carried LOWs with stated reasons, and one stale report
citation.

Scope: `git diff 463c09b26..HEAD` - the manager-resolved merges (77b98a439 P125j, 75b11fefd P125k)
plus the P125x steps and the two review rounds; this round re-verified the five fix commits
(acad11587, 9f780abf7, 2987b4dc9, fe2b6d1a3, c80a1a63b) against the previous findings and re-checked
the whole pause chain at HEAD (arm, capture, keep, park, refuse, adopt, resume, release).

## The round's fixes - verified

1. FIX-FIRST (f61d10d44 #1) FIXED as acad11587. `if (!stored && !parked_paused) spill();`
   (generate.cpp:11564): a park REFUSED for a paused read spills nothing - the spill's own guard
   (spill_current, generate.cpp:11285-11288) is blind after `drop_read_pause()` clears the record at
   11547 (before `put` at 11550), and `write_now` carries no pause backstop (only `SessionDir::write`
   does, session_dir.cpp:140), so the refused park would have filed `live` THROUGH the paused chunk
   as a complete file. `parked_paused` (generate.cpp:11531) is set only at 11541, where non-empty
   rows moved into the image, and the record implies non-empty rows: the DONE keep arms only with
   `sp.pause_rows_bytes() > 0` (23876), the restore arms only after a successful `give_pause`
   (20972-20978, which refuses empty rows, prefill.cpp:1968-1976), and every clear takes both
   together (`drop_read_pause` = record + `sp.clear_pause()`, generate.cpp:10884). So
   `parked_paused` is exactly "this park cleared a live pause" - the guard cannot skip a non-paused
   park, and the RAM-floor spill at 11525 (which precedes the clear, guard still live) was rightly
   left alone. The loss then matches the policy's word: the rows leave with the refused image and
   nothing readable is pretended. No committed test can reach the C++ park (park_policy_test is the
   header, test_priority's fakes never park) - the FIX-REPORT's card note (a continued-M figure
   above its paused-P position after a release is this spill) is the right substitute.
2. LOW 5 FIXED as 9f780abf7. `low_running` (lost_read.sh:184-189): kill -0 plus the ps state - a Z
   child ends the read, no ps answer falls back to kill -0's verdict - used by all three LOW_PID
   bails (position wait :203, pause wait :210, resume wait :217); LOW_PID is set at :196 before the
   cuts, so every use sees it. `bash -n` clean.
3. LOW 8 FIXED as 2987b4dc9. The :420 comment now states the shipped P125m rule (a --batch read is
   cut only while its engine pauses it). The two `stat.read_hb = None` clears - _read_start
   (serve/server.py:4702, inside the `with self.status_lock:` opened at 4699) and the restart branch
   (4836, inside _note_read's `with self.status_lock:`) - match c10ddb6a3's round-3 nit minus its
   belt cross-reference; `git merge-base --is-ancestor c10ddb6a3 HEAD` says rc=1 (merge-base is
   5c9551527, round 3), confirming the claim that this branch never took it. The clears are safe
   with this tree's round-2 _note_hb belt (4750-4765), which keys on `read_pos` alone, and
   _note_hb re-installs read_hb on the first beat (4737); _read_span_s reads it through
   `(getattr(stat, "read_hb", None) or {})` (4644), so None is handled.
4. LOWs 3/6/7 FIXED as fe2b6d1a3 (report only): the invariant sentence now names
   make_room/evict_oldest/park::release and states drop_superseded's genuine-supersede beside it
   (matches conversation_cache.hpp:504-520 - reached from put at 537 - as coded), and the citation
   set re-grepped here lands almost everywhere (see the one nit below). The FIX-REPORT's
   NOT-CHANGED reasons for the idle default (a whole-cache policy, manager-reverted once inside a
   round) and the shared batch `reused` (a protocol-plumbing item, zero effect at batch_slots=1)
   are both fair.

## Findings

1. LOW (pre-existing, NOT introduced here; merge reminder) - only item (3) of c10ddb6a3 came over;
   its items (1)-(2), the P124v2 round-4 FIX-FIRST readout fix, are absent from this branch while
   sitting on saguaro/main: _note_read's restart branch is still the bare `elif n_read <
   stat.read_pos:` (serve/server.py:4831, no whole-cut step belt) and _own_read_rate still divides
   `st.read_eng_n` rather than the cumulative `n_own` (4669, 4677). The card-rc2 shape (an RHB beat
   sharing a cut boundary, then the whole-cut PP step landing below read_pos: the recorded 9,881
   tok/s and ~2,393 mean against the true ~1,580) is display-only and reproducible here. The merge
   must also resolve the same clear line against main's copy (main's comment names the belt). The
   manager's call, like the idle default - not this diff's debt.
2. DOC - REPORT-p125x-resume-keep.md:37 still cites `SessionDir::saved` as session_dir.cpp:179-193;
   the function is 184-200 (179-182 is the tail of wait_write_locked). fe2b6d1a3 claimed every
   drifted citation re-grepped; this one survived. Every other spot-checked ref lands: 6238,
   2249-2251, 2488-2491, 1944-1960, qfn_engine.py 1510-1591/1885, _control 1955-2036,
   conversation_cache 180-190/432-477, plan 154-194, entries_of 19-29, release refusal 52-58,
   prefill 1948-1978, generate 21574-21578/21919-21948/23876-23905/11531-11551/20969-20995/
   21167-21195/21227/12012-12045/19121-19207/11179-11181.
3. LOW (carried, accepted) - an abandoned paused park pins its RAM to the severe floor at the
   default SAGUARO_PARK_IDLE_S = 0 (generate.cpp:10938; park_tick gates on it at 19157) with
   make_room/evict_oldest holding it (conversation_cache.hpp:438, 469) - parking OTHER
   conversations then refuses beside it (536). Documented and the manager's default-policy call.
4. LOW (carried, accepted) - the batch driver's `reused` is one attribute for all slots: written by
   whichever read's RESUME the control reader sees (engines/qfn/serve/server.py:2001-2011), reset
   per request (serve/qfn_engine.py:1885), read blindly by the continued line (serve/server.py:6007)
   - a wrong DISPLAYED figure is possible at batch_slots>1 concurrent reads (card and tests are 1);
   the engine's real reuse is per-request inside the engine. Same shape as the pre-existing
   `self.progress`.

## What verifies

- Generated file: tools/saguaro/extract_qfn_engine.py re-run here reproduces serve/qfn_engine.py
  byte-identically (sha256 7f4587be, same as the fix report's, tree clean after); the RESUME branch
  is the same hunk in source (engines/qfn/serve/server.py:2001-2011) and output (1556-1566). No
  hand-edit.
- Step-2 invariant at HEAD, end to end: a paused image is never on disk (entries_of reads the
  image, park_release.hpp:23-25 - `dir->saved` is never consulted), never dropped or write_dropped
  (park_policy.hpp:156, 165-175), leaves only unsaved at the hard floor (170-171) or idle (191), is
  never written by a release (park_release.hpp:56) or by SessionDir::write (session_dir.cpp:140,
  the backstop), never evicted by make_room/evict_oldest (conversation_cache.hpp:438/469), never by
  the park path (generate.cpp:11551) nor by a refused park (11564, this round); drop_superseded
  remains the named, genuinely-superseded exception. The file format cannot carry a pause
  (conversation_file.hpp parses none), so no disk image can ever pose as one, and the trust cap
  (20969-20995) covers adoption.
- OFF path: `pause_` is armed only under `lp_on` (prefill.cpp:3000-3001: stop_between_layers set and
  SAGUARO_LAYER_PAUSE not 0; single site 5546-5575), so with the feature off every new branch is a
  dead false (paused() = pause_pos >= 0 && rows, conversation_cache.hpp:189; parked_paused set only
  from a record only the DONE keep/restore arm). The step-3 parse is feature-independent but the
  continued line is gated by `resume_note` (serve/server.py:6006-6016, numberless fallback 6016);
  this round's two read_hb clears change Monitor readout bookkeeping only (the nit they answer).
- Locks/threads/stdout: the entire range adds NO mutex/lock_guard/unique_lock/std::thread/
  std::atomic in code (the only textual hit is report prose). park_body/park_tick/entries_of/
  release run on the serve-loop thread; the cache is lock-free by design; SessionDir::mu_ is never
  nested (saved() 186, write() 142, claim() 153). The RESUME branch neither prints nor yields
  (engines/qfn/serve/server.py:2001-2011): the control-reader cadence is unchanged; the engine
  prints RESUME as one whole line and flushes before its first PP (generate.cpp:21227-21229), so
  the continued line's first-item read is race-free. The read_hb clears sit inside status_lock
  (serve/server.py:4699/4794).
- Tests real: serve/test_priority's TheResumeLine batch case drives the REAL _qfn_engine_class
  driver at a fake batch_slots=1 engine and asserts reused == 42240 at the first heartbeat - red
  without the _control branch; park_policy_test.cpp's 8 new checks pin each new policy branch
  (stay under budget/pressure/pool-full, unsaved only at the hard floor, stale-file droppability
  refused, idle unsaved with and without a folder). lost_read.sh's per-cut bar (fc02445be, reviewed
  last round) names the plan's lost shape.
- No secrets, no out-of-repo writes: every api_key line in the diff DROPS the key from test copies
  (`cfg.pop("api_key", None)`); the new card scripts keep the base convention's /opt venv DEFAULT;
  this round's report prose carries no absolute out-of-repo paths.

## What ran here

- serve.test_priority (the plan's module, alone, once): 83 tests OK in 112.9 s,
  /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority.
- tools/saguaro/extract_qfn_engine.py (byte-identical regen, tree left clean);
  py_compile serve/server.py serve/qfn_engine.py serve/test_priority.py; bash -n
  tools/card_tests/lost_read.sh; `git merge-base --is-ancestor c10ddb6a3 HEAD` (rc 1).
- park_policy_test NOT built or run and no C++ compile attempted (the plan names only
  serve.test_priority; generate.cpp is byte-unchanged since acad11587's own -fsyntax-only RC 0 -
  the only later commits touching code are serve/server.py and the card script, both checked).
  No builds, no servers, no GPUs.
