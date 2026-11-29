# P125x card test (mortar, ref/card-mortar-c2) FIX-FIRST -> what changed

## Finding: lost_read.sh FAILs "no 'prompt read paused' line for cut 1" - FIXED as fc02445be (tools/card_tests/lost_read.sh only)

What the review asked first: did the first cut pause the read at all, or does the engine print a different line?

Answer from the logs: the first cut found no read in flight to pause, and the wording did not change.
- engine.log 19:37:19.348 (start): "session dir: 2 conversation file(s), 2199 MiB in scratch/lost-read/sessions" -
  the run began on a NON-empty session folder although the script rm -rf's it. 2 files / 2199 MiB is exactly the
  previous attempt's exit state (ref/lost-read-engine-mortar-20261128.log 13:09:10.867: "2 file(s), 2199 MiB on
  disk at exit"; the same exit-save this very run did itself at 19:39:16 after it FAILed). The engine child holds
  no port (it talks over stdio pipes), so the script's port_pids/cleanup cannot see or stop it, and its
  shutdown-grace save recreates the folder after the next attempt's rm -rf.
- The seeded L prompt is identical per attempt, so the request matched the leftover conversation: 19:37:22.872
  "reading an 80,237-token conversation back from disk", 19:37:23.004 "switched to a 70,400-token conversation
  from disk", 19:37:36.855 "prompt 80198 tokens = 70400 reused + 9798 read in 13754 ms, 1 generated" - the whole
  read took 13.7 s. maxpos only sees "reading the prompt: N of" lines; a reused prefix left the fallback
  "... 80,198 tokens" form until the last token (serve/server.py:5728-5730), so cut 1 fired at position 80,197 -
  after the read had ENDED (first token ~19:37:36.4). The short request then paused the ANSWER: 19:37:36.586
  "a low answer paused at 1 tokens" - a different line, correctly not counted by the test. No 'prompt read
  paused' line could ever exist: nothing was reading.
- The engine side owed nothing. serve/server.py:6189 still prints "prompt read paused at N of M prompt tokens"
  (git diff 463c09b26..HEAD touches that print only to ADD the P125j chunk/layer suffix; the substring the test
  greps is unchanged) - the test's strict pattern needed no match-fix. And the run itself shows the P125x keep
  holding: after the answer pause, park and the RAM-pressure storm, the last pass logged 19:37:56.740
  "prompt 80199 tokens = 80198 reused + 1 read in 887 ms" - nothing read was lost.
- The review's note "the engine's prompt lines show later resumes reusing 70400 then 80198 tokens": those are
  this contaminated run's FIRST pass (70400 from the stale file, not from a pause) and its post-answer resume
  (80198 - correct); neither is a mid-read pause figure.

## What changed in the test (fc02445be)

1. A per-run session folder: SESSIONS="$DIR/sessions.$$-<UTC clock>". A previous attempt's engine can now only
   repopulate its own deleted path, never this run's - the fresh-read guarantee the test's header already promised.
2. The run refuses a stale start: after readiness, if the server reported a non-empty folder
   ("sessions: [1-9]... saved conversations, ... on disk" - a clean start says 0), it FAILs with the named cause
   instead of running a meaningless shape.
3. The pause/continue waits bail at once when the low request has already returned ("the low read ended before it
   paused (cut i): it was not in flight when the short request ran") instead of burning 90 s and reporting the
   symptom with no cause.
4. The whole test's bar, asserted per cut (review: "each resume reuses everything read before its pause"): the
   positions of the "prompt read paused at P of N" lines are parsed (PAUSED_AT) and every resume's figure must
   satisfy "prompt read continued: M" >= P - the plan's lost shape (pause at 56,320, resume at 42,240) now FAILs
   by name ("the read lost what it read before the pause") instead of hiding behind "M growing". The PASS line
   and the per-phase echo report the pause positions alongside the reuse figures.
5. The header doc records the contamination story and the new bar.

Not changed: engine, serve/server.py, engines/qfn/serve/server.py, serve/qfn_engine.py - the finding was the
test's own fresh-run assumption; no extractor run owed. No separate nits were listed in this review round.

## Verification

- bash -n tools/card_tests/lost_read.sh OK; the parse + bar pipelines replayed (scratch/reuse_bar_sim.sh): the
  fixed card shape (pauses 28,160/56,320/70,400 -> reused 42,240/70,400/80,193) passes, the old
  paused-56,320-resumed-42,240 resume is caught, and "a low answer paused at 1 tokens" is still no pause match;
  the start-check greps the 2- and 1-conversation lines and not the clean "0 saved conversations" one.
- Build (the review's standing gate): tools/qfn/build.sh scratch/build-p125x-card - NEW dir, CUDA sm_75,
  QFN_GGML_DIR the pinned 3cf03257f - "QFN BUILD OK fc02445be".
- serve.test_priority: 83 tests OK (/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority, the plan's
  module, run once alone). No servers started here, no GPUs touched.
- Manager: re-run lost_read.sh on mortar (CFG as before). Expect "reused per resume: M1 M2 M3 (pauses at
  P1 P2 P3)" with every M >= its P and the total cost one read; if a stale folder ever survives again the run
  says so at readiness instead of FAILing at cut 1.
