# P125x - report: a low read paused a SECOND time must keep what it read since the first resume

Branch: saguaro/q1-p125x-resume-keep (off test/p125-jk, the P125j + P125k merge tips).

## Step 1 - the trace: where a resumed read's second pause loses its progress

The card run (ref/lost-read-engine-mortar-20261128.log, ref/card-summary.txt). The engine keeps a layer pause
(1.2.4/1.2.5, P125j/P125m) as a record in the prompt path (`Prefill::pause_`, prefill.cpp:1948-1978) plus, once
the cancelled request ends, as the serve-side record `read_pause` with the conversation.

1. Where the FIRST pause's checkpoint/rows are kept:
   - The failed piece's run captures the pause (engines/qfn/src/program/generate.cpp:21574-21578 inline leg,
     21919-21948 concurrent-reader leg): lp_pos = sp.paused_chunk(), lp_layer, lp_tokens, lp_chunk.
   - The DONE keep branch (generate.cpp:23876-23905) keeps the conversation THROUGH the paused chunk
     (live = cur[0 .. lp_pos + lp_tokens)), arms `read_pause{pos, layer, tokens, ids}` and leaves the rows in
     `sp` (550 MiB). Card line: "cancelled request keeps its conversation: the read paused at chunk 0, layer 7
     (of token 28160): 550 MiB of chunk rows stay with it, 42240 tokens live" (log 13:08:07.949).
   - The switch parks that conversation WITH the pause: park_body moves the record and `sp.take_pause_rows`
     into the RAM image (generate.cpp:11531-11548) and deliberately does NOT write the session file for it
     (generate.cpp:11551 `if (stored && sdir && !parked_paused) sdir->write(...)`; SavedConversation's comment,
     engines/qfn/include/strata/core/conversation_cache.hpp:180-190: "one carrying a pause is never written to
     the session dir (the file could not hold it)"). The live-side guards agree: turn_capture
     (generate.cpp:11179-11181) and spill_current (11285-11288) never save a paused conversation.
   - The resume re-arms it: the restore adopts `incoming->paused()` back into `sp` (generate.cpp:20969-20995)
     and go_on starts the read INSIDE the paused chunk at the kept layer (21167-21195, RESUME prints `resume`
     at 21227 - the whole paused chunk counts as reused). A periodic checkpoint of the read lives at every
     COMPLETED chunk end below the pause (12012-12045), and the deepest one is the file's checkpoint.

2. Why the SECOND pause's progress is not kept (mortar, out of RAM - the park budget releases every park
   within a second or two of it landing):
   a. PARK 2 is fine: at 13:08:32.435 "the parked conversation keeps a prompt read paused at token 56320,
      layer 5 (550 MiB of chunk rows)", "parked 70400 tokens". The RAM image is right.
 b. The RAM-pressure release is what loses it. park_tick (generate.cpp:19121-19207) builds its entries
    with park::entries_of (engines/qfn/include/strata/core/park_release.hpp:19-29, pre-fix wording; step 2
    makes its `on_disk` refuse a paused image):
    `on_disk = i.on_disk || dir->saved(cache.shared_serial(i.serial)) == Saved::yes`.
      SessionDir::saved (engines/qfn/src/core/session_dir.cpp:179-193) answers YES for the 70,400-token paused
      image because the folder still holds the STALE 42,240-token file of the same conversation - written at
      13:08:11.478 from PAUSE 1's image through the other hole below - and that file's deepest checkpoint
    (28,160) equals the parked image's deepest checkpoint, so the `same_head(deepest, e.peek.deepest)`
    clause (session_dir.cpp:196) fires. A file that cannot carry the pause is then taken as "the entry's
    session file ... is written" and park::plan (park_policy.hpp:154-160, pre-fix) returns Do::drop: the RAM image -
      the 28,160 tokens read after the first pause, the pause record and the rows - is dropped UNWRITTEN.
      Card line: 13:08:33.327 "dropped 70400 tokens (pressure ...), on disk: yes; parked=0".
   c. The next request therefore adopts the stale file: 13:08:35.803 "reading a 42,240-token conversation
      back from disk", "restored 42240 tokens (live)" - the reuse source IS still the first pause's. Run 3
      reads 42,240 -> 80,193 all over again (DONE "42240 reused + 37953 of 37958 read in 28761 ms",
      ~16 s lost) and pauses a third time.
 d. Same shape, second hole (pause 1 -> run 2): with no file at all yet, entries_of says on_disk=no, the
    plan picks Do::write_drop and park::release (park_release.hpp, `release`'s write_drop branch, pre-fix;
    step 2 refuses it at 52-58) calls dir->write(image) ON THE PAUSED IMAGE itself - the write guard only
    lived in the park path (generate.cpp:11551), not in the release path. The writer (conversation_file.hpp)
    has no pause fields, so the 42,240-token file written at 13:08:11.478 silently DROPS the pause record +
    rows and persists the half-written cells [28,160, 42,240) (layers below 7 only) as if complete; run 2
    restores it "live" and reads from 42,240.
       The reuse figure looked right (the keep had counted the paused chunk into live), the chunk's upper
       layers were never read, and the trust cap the parked-adopt path applies (generate.cpp:20969-20995,
       21167-21195) could not apply - a disk image never says it is paused.
    e. The same `saved()` mis-claim makes a PARKED-PAUSED image evictable the ordinary way too:
       ConversationCache::evict_oldest / make_room (conversation_cache.hpp:432-477, pre-fix: since P125x
       both hold a paused entry too) protect pinned and guarded
       entries only; a parked paused read leaves for any incoming snapshot, and plan's write_drop pass would
       hand the same un-writable image to the writer again.

 3. The server's "the low prompt read continued: 0 of 80,198 tokens reused" line (serve/server.py:6006-6016,
    resume_note set at 6238) reads `engine.reused` off the QFN driver. serve/server.py's OWN line-engine driver
    parses RESUME (serve/server.py: solo 2249-2251, per-request route 2488-2491, the `reused` property
    1944-1960; pinned by test_priority TheResumeLine), and the QFN driver's
    SOLO generator parses it (engines/qfn/serve/server.py:3050), but the QFN BATCH driver's control-line
    reader `_control` (engines/qfn/serve/server.py:1955-2036, generated into serve/qfn_engine.py:1510-1591)
    had no RESUME branch: under --batch - the card's shape, and even the batch engine's alone-on-idle GEN leg
    runs through _control - engine.reused stays 0 from the per-request reset (qfn_engine.py:1885),
   `isinstance(kept, int) and 0 <= kept` passes, and the line prints the engine's REAL "RESUME 42240" as
    "0 of 80,198 tokens reused" after every resume (log 13:08:16.851, :36.031, 13:09:08.579). The test's FAIL
    reads exactly that figure (tools/card_tests/lost_read.sh REUSED parsing).

## Step 2 - the fix: a parked paused read survives every release (commits a6dd3a7ec + acad11587, engine)

One invariant, enforced where each path could break it: an image carrying a pause (SavedConversation::paused(),
rows non-empty) is NEVER on disk, never written, and never evicted by make_room/evict_oldest nor released by
park::release - and it leaves only UNSAVED, where nothing readable is pretended. (drop_superseded, reached from
put, still removes one when the same conversation parks again from a fresh full read - genuinely superseded, the
open question below.)

- park_policy.hpp: Entry carries `paused`. plan(): pass 1 (drop droppable on-disk) and the write_drop pass both
  skip a paused entry - the stale-file mis-claim of 1b cannot fire because entries_of no longer asks the folder
  (below); a paused entry leaves only under the HARD floor (Why::severe: the host below the hard line, where
  pinned live context outranks the parked - the P124x order) or via the idle pass, and then as Do::drop_unsaved.
  Ordinary pressure, budget and pool-full keep it: its request resumes within seconds.
- park_release.hpp entries_of: `paused = image && image->paused()` from the SHARED image (not the peek);
  `on_disk = !paused && (i.on_disk || dir->saved(...) == yes)` - the same-head clause (session_dir.cpp:196) can
  no longer call a paused image droppable beside the stale file of its first leg (hole 1b).
  release(): the write_drop branch never queues `dir->write(image)` for a paused image (hole 1d: the file format
  has no pause, the write persisted half-read cells as complete).
- session_dir.cpp SessionDir::write: refuses an image with paused() outright - the invariant's backstop for any
  future caller; nothing else can turn a paused park into a misleading file.
- conversation_cache.hpp: make_room and evict_oldest hold a paused entry like a pinned prefix (hole 1e: the
  parking side - dropping it for an incoming snapshot lost the same reads). drop()/drop_superseded stay
  unchanged: the hard floor's drop_unsaved and a genuinely superseded conversation still work.
- generate.cpp park refusal (acad11587, review FIX-FIRST 1): when conversations.put REFUSES the paused image
  (budget shrunk under its rows' bytes, make_room false with the other paused parks now immovable), the
  !stored spill is skipped for it too (`if (!stored && !parked_paused) spill();`, generate.cpp:11564) - the
  park cleared the pause at 11547 so spill_current's guard could no longer see it, and spill_from's
  write_now - write()'s pause backstop is not on that path - would have filed `live` THROUGH the paused
  chunk as a complete conversation. The rows left with the refused image either way; the loss stays UNSAVED.

What a pause keeps is then the same at the 2nd, 3rd and nth pause (the DONE keep 23876-23905 and the park
capture 11531-11551 already carry record + rows with the conversation): everything read up to that pause - the
rows of ITS paused chunk and the checkpoints below - and the resume re-arms the NEWEST pause (20969-20995) and
goes on inside ITS chunk (21167-21195). Run 2 of the card shape reuses 70,400 (the whole parked read, the
paused chunk counted as reused), not the first pause's 42,240.

## Step 3 - the fix: the continued line says the engine's figure (commits 05f114e5a + f377052d2, server)

engines/qfn/serve/server.py _control (the BATCH control-line reader) gained the RESUME branch the solo generator
has (3050): `self.reused = int(line.split()[1])`. serve/qfn_engine.py regenerated with
tools/saguaro/extract_qfn_engine.py (152 definitions; nothing else changed). The engine prints RESUME before its
first PP line, so serve/server.py's line (6006-6016, P124b) now reports what the engine really reused on the
resumed call at the line's exact moment - its first item, where it reads engine.reused (with step 2, the card's
run 2 says 70,400 of 80,198 where it once said 0).

Test (serve/test_priority.py, TheResumeLine.test_the_batch_solo_driver_keeps_its_resume_figure): the real qfn
driver class against a fake batch engine (INFO batch_slots=1, READY, GEN -> RESUME 42240 + PP + T + DONE
reused=42240): at the first heartbeat - the exact moment the server logs the line - engine.reused is the
engine's own 42240, and it holds through DONE.

## Build and tests run

- Build: tools/qfn/build.sh scratch/build-p125x (NEW dir), CUDA sm_75, QFN_GGML_DIR set to the pinned ggml
  checkout (third_party/llama.cpp at 3cf03257f, outside this repo): QFN BUILD OK f377052d2, 182/182.
- serve.test_priority (the plan's module, run once, no GPU, no servers): the install's venv interpreter,
  -m unittest serve.test_priority - 83 tests OK (111.9 s), after all edits
  including the new test.
- park_policy_test (the header's unit test, also built into scratch/build-p125x by ninja): 73 checks passed
  (8 new P125x ones: paused stays under budget/pressure/pool-full; unsaved only at the hard floor; the stale
  file never makes it droppable; idle leaves unsaved, never written). Host g++ build first, then the sm_75
  build's binary - both pass.
- serve/test_priority.TheResumeLine: 3 tests OK (solo, multi and the new batch driver keep their own figure).

## Open questions

- The session file still cannot carry a pause (the format has no pause fields); the fix keeps paused images in
  RAM-only instead of extending the format. A park that must leave at the hard floor or on idle loses the read
  as it did before - now honestly unsaved (its cells never pose as complete).
- drop_superseded can still remove a paused entry when the same conversation is parked again from a fresh full
  read; that reads as genuinely superseded (the new park holds everything), so it was left alone.
- The card test itself (lost_read.sh on mortar, the manager's step) is the end-to-end proof of step 2: the
  unit tests pin the policy, not a 20-minute three-cut read.
