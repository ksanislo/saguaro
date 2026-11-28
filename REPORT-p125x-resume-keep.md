# P125x - report: a low read paused a SECOND time must keep what it read since the first resume

Branch: saguaro/q1-p125x-resume-keep (off test/p125-jk, the P125j + P125k merge tips).

## Step 1 - the trace: where a resumed read's second pause loses its progress

The card run (ref/lost-read-engine-mortar-20261128.log, ref/card-summary.txt). The engine keeps a layer pause
(1.2.4/1.2.5, P125j/P125m) as a record in the prompt path (`Prefill::pause_`, prefill.cpp:1948-1978) plus, once
the cancelled request ends, as the serve-side record `read_pause` with the conversation.

1. Where the FIRST pause's checkpoint/rows are kept:
   - The failed piece's run captures the pause (engines/qfn/src/program/generate.cpp:21568-21573 inline leg,
     21913-21944 concurrent-reader leg): lp_pos = sp.paused_chunk(), lp_layer, lp_tokens, lp_chunk.
   - The DONE keep branch (generate.cpp:23871-23901) keeps the conversation THROUGH the paused chunk
     (live = cur[0 .. lp_pos + lp_tokens)), arms `read_pause{pos, layer, tokens, ids}` and leaves the rows in
     `sp` (550 MiB). Card line: "cancelled request keeps its conversation: the read paused at chunk 0, layer 7
     (of token 28160): 550 MiB of chunk rows stay with it, 42240 tokens live" (log 13:08:07.949).
   - The switch parks that conversation WITH the pause: park_body moves the record and `sp.take_pause_rows`
     into the RAM image (generate.cpp:11527-11548) and deliberately does NOT write the session file for it
     (generate.cpp:11549 `if (stored && sdir && !parked_paused) sdir->write(...)`; SavedConversation's comment,
     engines/qfn/include/strata/core/conversation_cache.hpp:181-190: "one carrying a pause is never written to
     the session dir (the file could not hold it)"). The live-side guards agree: turn_capture
     (generate.cpp:11179-11181) and spill_current (11285-11288) never save a paused conversation.
   - The resume re-arms it: the restore adopts `incoming->paused()` back into `sp` (generate.cpp:20956-20975)
     and go_on starts the read INSIDE the paused chunk at the kept layer (21161-21189, RESUME prints `resume`
     at 21219 - the whole paused chunk counts as reused). A periodic checkpoint of the read lives at every
     COMPLETED chunk end below the pause (12007-12040), and the deepest one is the file's checkpoint.

2. Why the SECOND pause's progress is not kept (mortar, out of RAM - the park budget releases every park
   within a second or two of it landing):
   a. PARK 2 is fine: at 13:08:32.435 "the parked conversation keeps a prompt read paused at token 56320,
      layer 5 (550 MiB of chunk rows)", "parked 70400 tokens". The RAM image is right.
   b. The RAM-pressure release is what loses it. park_tick (generate.cpp:19117-19204) builds its entries
      with park::entries_of (engines/qfn/include/strata/core/park_release.hpp:15-23):
      `on_disk = i.on_disk || dir->saved(cache.shared_serial(i.serial)) == Saved::yes`.
      SessionDir::saved (engines/qfn/src/core/session_dir.cpp:179-193) answers YES for the 70,400-token paused
      image because the folder still holds the STALE 42,240-token file of the same conversation - written at
      13:08:11.478 from PAUSE 1's image through the other hole below - and that file's deepest checkpoint
      (28,160) equals the parked image's deepest checkpoint, so the `same_head(deepest, e.peek.deepest)`
      clause (session_dir.cpp:191) fires. A file that cannot carry the pause is then taken as "the entry's
      session file ... is written" and park::plan (park_policy.hpp:149-155) returns Do::drop: the RAM image -
      the 28,160 tokens read after the first pause, the pause record and the rows - is dropped UNWRITTEN.
      Card line: 13:08:33.327 "dropped 70400 tokens (pressure ...), on disk: yes; parked=0".
   c. The next request therefore adopts the stale file: 13:08:35.803 "reading a 42,240-token conversation
      back from disk", "restored 42240 tokens (live)" - the reuse source IS still the first pause's. Run 3
      reads 42,240 -> 80,193 all over again (DONE "42240 reused + 37953 of 37958 read in 28761 ms",
      ~16 s lost) and pauses a third time.
   d. Same shape, second hole (pause 1 -> run 2): with no file at all yet, entries_of says on_disk=no, the
      plan picks Do::write_drop and park::release (park_release.hpp:46-49) calls dir->write(image) ON THE
      PAUSED IMAGE itself - the write guard only lives in the park path (generate.cpp:11549), not in the
      release path. The writer (conversation_file.hpp) has no pause fields, so the 42,240-token file written
      at 13:08:11.478 silently DROPS the pause record + rows and persists the half-written cells
      [28,160, 42,240) (layers below 7 only) as if complete; run 2 restores it "live" and reads from 42,240.
      The reuse figure looked right (the keep had counted the paused chunk into live), the chunk's upper
      layers were never read, and the trust cap the parked-adopt path applies (generate.cpp:20960-20985,
      21161-21189) could not apply - a disk image never says it is paused.
   e. The same `saved()` mis-claim makes a PARKED-PAUSED image evictable the ordinary way too:
      ConversationCache::evict_oldest / make_room (conversation_cache.hpp:433-466) protect pinned and guarded
      entries only; a parked paused read leaves for any incoming snapshot, and plan's write_drop pass would
      hand the same un-writable image to the writer again.

3. The server's "the low prompt read continued: 0 of 80,198 tokens reused" line (serve/server.py:6000-6009,
   resume_note set at 6232) reads `engine.reused` off the QFN driver. serve/server.py's OWN line-engine driver
   parses RESUME    (serve/server.py:1523+ driver, pinned by test_priority TheResumeLine), and the QFN driver's
   SOLO generator parses it (engines/qfn/serve/server.py:3039-3041), but the QFN BATCH driver's control-line
   reader `_control` (engines/qfn/serve/server.py:1955-2050, generated into serve/qfn_engine.py:1513-1584)
   has no RESUME branch: under --batch - the card's shape, and even the batch engine's alone-on-idle GEN leg
   runs through _control - engine.reused stays 0 from the per-request reset (qfn_engine.py:1874),
   `isinstance(kept, int) and 0 <= kept` passes, and the line prints the engine's REAL "RESUME 42240" as
   "0 of 80,198 tokens reused" after every resume (log 13:08:16.851, :36.031, 13:09:08.579). The test's FAIL
   reads exactly that figure (tools/card_tests/lost_read.sh REUSED parsing).
