# P2 - DeepSeek-V4.1 / ERNIE: a real mid-answer pause (Saguaro 1.2.7)

The a2 parity re-audit's gap 1 (ref/REPORT-a2-parity-127.md:40-43): saguaro-ds4 - DeepSeek-V4.1 AND ERNIE-5.5-Flash,
one engine - was one of the last engines whose fair slices and priority cuts ended an answer with a plain STOP
(ds4_main.cpp's READY at :795-800 said only `stop [multi=n] [keepread]`). READY now says `pause` too, the engine
takes PAUSE / PAUSE keep (and the multi forms `PAUSE <rid>` / `PAUSE <rid> keep`) the way hy4_main.cpp:448 and
ling_main.cu:628-636 do, and the slot keep / restore points stand exactly where they were.

## What changed, and how the pause works

**src/ds4/ds4_serve_wire.hpp** (new) - the control lines as one pure classification (`classify_control_line`,
namespace `maya::ds4::wire`, zero CUDA), the shape of src/ling/ling_serve_wire.hpp plus the per-rid forms serve/
server.py's `pause()` writes when READY said `multi=` (`PAUSE <rid>`, `PAUSE <rid> keep`, mirroring `STOP <rid>`).
The stdin reader in ds4_main.cpp and the new CPU test read this one rule. The `STOP <text>` line keeps the reader's
old atoll rule (stops rid 0), so the existing wire is byte-for-byte unchanged.

**src/ds4/ds4_main.cpp**

- `Lines` (the stdin reader): a PAUSE line arms the very stop flags a STOP arms - `stop` / `stop_all` / `stop_rids`
  for the bare and per-rid forms - and additionally its own `pause_req` / `pause_keep` / `pause_all` / `pause_rids`
  (hy4's `pause_req` / `pause_keep`, the multi's per-rid list mirroring `stop_rids`; `forget(rid)` clears both).
  So the cut lands at the same places - the prompt run's stop checks (solo's `stop_now`, --parallel's
  `in.stopped(rid)`, the bg reader's run cancel) and the decode's per-round check - that is "the next token
  boundary": the step loop ends there and the state stays with it. On this engine a STOP already keeps the state:
  the stopped read stands at its deepest keep point / restore point and says it as its DONE's reused (the P124k
  keepread machinery, `read_stop_landing`, untouched), a stopped answer leaves the conversation at the token it
  wrote (the decode's cancel clears nothing; the slot keep sets it aside for the next prompt), and DS4's slot keep /
  restore points / marks are unchanged. `keep` (GLM's first-slice form) needs nothing else: the default
  `SAGUARO_DS4_SLOT_KEEP` setting the displaced conversation aside already is that ask - hy4_main.cpp:425-431's
  and ling_serve_wire.hpp's same conclusion.
- READY (:825-840): `READY <ctx> stop pause [keepread]` solo, `READY <ctx> stop pause multi=<n> [keepread]`
  beside --parallel. serve/server.py picks the word per engine from the READY capabilities - `"pause" in f[2:]`
  → `can_pause` (:1724), `keepread` → `keeps_stopped_read` (:1738-1740) - no name list (its engine_kind fallbacks
  :1741/:1778/:1801 are only for binaries predating the words; nothing names ds4). The server then sends
  `PAUSE` / `PAUSE keep` (:2746), tagged `PAUSE <rid> [keep]` when the engine said `multi=` (:2744), instead of
  STOP, and its read ticks and preemptions (:6601-6696) pause DS4 reads and answers where before they could only
  cut answers with STOP and had to let reads run to their end.
- The words ride the existing `SAGUARO_DS4_KEEP_READ` switch together: with it off, READY says neither `pause` nor
  `keepread` and the engine behaves exactly as before this change (reads are not cut at all; answers are cut with
  STOP, which keeps what it always kept). Decision made here: a `pause` said while the read's keep is off would
  promise continued reads the engine rewinds away - the G9 review's MEDIUM for ik2 (serve/server.py:1783-1794
  says the server reads that pair as "no kept read"); the ik2 fix needed a server-side rule, this gate keeps DS4
  out of that shape without touching server.py at all. No word lies.
- The pause says where it stands, on stderr after the cut (the hy4/ling pattern): the read's stop path adds
  "paused at N of M prompt tokens: the conversation is kept there" (or "...the read goes back" on the back-to-base
  fallback) beside its existing stopped-keep line; a solo answer cut by a pause says "paused at N answer tokens:
  the state is kept there"; the multi one adds its rid ("request R paused at N answer tokens..."). Plain STOP cuts
  print exactly the old lines.
- Usage/ERR lines learned the word ("STOP, PAUSE, QUIT", "(GEN, GENI, STOP, PAUSE and QUIT)", the --parallel line
  gained "PAUSE <rid>"); the file's protocol header comment describes the wire.

**serve/ - untouched.** server.py already reads the words (checked as the plan asked); serve/qfn_engine.py is not
in the diff and no engines/qfn file changed, so no extract_qfn_engine.py run is owed and the file stays
generator-owned.

**CHANGELOG.md** - one line under Saguaro 1.2.7 (unreleased - draft).

**ref/REPORT-a2-parity-127.md** - the parity re-audit copied in first, as the plan asked. The source path
/data/llm/saguaro-q1-a2-parity-127/ is off-limits from this worktree (the copy attempt was refused), so it was
re-extracted from this repo's git history at ea56ad97d, where the a2 run committed it - the same way a2 itself
copied a1 (737d44876). Added with -f past the shared ref/ exclude, the house way for REPORT-*.md.

## Files

- new: src/ds4/ds4_serve_wire.hpp, tests/ds4_serve_wire_test.cpp
- changed: src/ds4/ds4_main.cpp, CMakeLists.txt (one ctest entry beside ds4_marks_test),
  serve/test_new_engines_ui.py (new Ds4PauseWords class + docstring), serve/test_priority.py (one docstring clause
  on Ds4Read: the shipped engine says `pause` now, the fake stands for a pre-P2 binary or KEEP_READ=0), CHANGELOG.md,
  ref/REPORT-a2-parity-127.md
- commits: 7f9fec5d6 (ref copy) → 7dc8bf368 (engine + wire header) → d21624cd2 (tests) → 15af043ad (changelog)

## Tests run (all CPU, one at a time; nothing GPU was built, run, or loaded)

This box has g++ 14, cmake/ctest and Python but no CUDA/HIP toolchain, so the engine binary itself could not be
compiled here - the changed block was proven on the host as far as it reaches:

- `tests/ds4_serve_wire_test.cpp` - built on the tests.yml g++ line (`g++ -std=c++20 -O2 -Wall -Wextra -Werror`):
  **ALL ds4_serve_wire_test PASSED** (control-line table incl. the per-rid forms, ordinary lines stay ordinary).
- `scratch/p2-lines-check.cpp` - the edited `Lines` struct extracted VERBATIM from ds4_main.cpp and compiled
  against stubs (`-Wall -Wextra -Werror -pthread`): compiles clean (rc 0) - this box's stand-in for the engine build.
- `tests/ds4_marks_test.cpp` - same g++ line: **ds4_marks_test: ok** (the keep points / restore points the pause
  stands on, unchanged and green).
- `serve.test_new_engines_ui` (the serve suite part covering the READY words): **Ran 43 tests, OK** (was 41; the
  new `Ds4PauseWords` starts a stand-in process through the real `StrataEngine` start loop and pins that
  `stop pause keepread` / `stop pause multi=4 keepread` drive can_pause + keeps_stopped_read + multi, that the
  word-less and keepread-only lines behave per the words, and that the engine's READY/usage/note strings and the
  wire header's forms are the ones read here).
- `serve.test_priority`: **Ran 101 tests, OK** - the DS4-shaped STOP-cut fakes (old word set / KEEP_READ=0) still
  pass untouched.
- `serve.test_fair`: **Ran 14 tests, OK**.

## Left to the manager (GPU - not run here per the standing rule)

- Build saguaro-ds4 (CUDA; HIP - the ERNIE engine builds for gfx1201) and run the new ctest entry
  `ds4_serve_wire_test` inside the normal suite; the standing ds4 ctests unchanged.
- DeepSeek-V4.1 card smoke with the server: two conversations, one fair slice / priority preemption mid-answer -
  expect the log's `pause` line ("paused at N answer tokens"), the continuation to go on from the token written
  (reuse>0 on the continuation's read, one completion at the client), and the `PAUSE` line in the engine log;
  one fair read cut (SAGUARO_FAIR_READ_S) - expect "paused at N of M prompt tokens" and the DONE's reused = N.
- Same rows with `--parallel` (READY `stop pause multi=n keepread`): a `PAUSE <rid>` cut of one request's read and
  answer while another decodes, continuation reused, the other request unaffected.
- ERNIE-5.5-Flash: the same pause rows (same engine) and, since the audit keeps asking, its still-never-run AMD-host
  row (an RX card check beside the standing GPU list).
- `SAGUARO_DS4_KEEP_READ=0` smoke: READY says no `pause`/`keepread`, the slices never cut its reads, answers cut
  with STOP as before.

## Open questions

1. `pause` rides the `SAGUARO_DS4_KEEP_READ` switch here (no word without the read's keep, no server change). The
   alternative - say `pause` always and give server.py an engine_kind=ds4 block reading the `pause`-without-`keepread`
   pair as ik2's G9 fix does - would let a KEEP_READ=0 run pause-cut its answers with PAUSE (answers keep either
   way) at the cost of a second word-rule in the driver. Chosen: no server change; flag it if the fleet ever wants
   the ik2 shape.
2. A solo answer cut mid-round leaves the state at the verified end of the last round, which can sit past the last
   written token (a stopped run inside accepted drafts, the pre-existing note at ds4_main.cpp:2222-2223); the next
   prompt shares up to there and reads the diverging few tokens again. Hy4/ling keep exactly at the written token
   because their decode feeds every token it wrote. Behavior is identical to a STOP's today (unchanged); if the
   card's continuation re-reads visibly, rolling back the un-written accepted drafts at a cancel is the lever.
3. `PAUSE keep` carries no engine-side action on DS4/hy4 (the slot keep is the set-aside). If the server ever sends
   `keep` expecting an immediate set-aside on a slot-admit engine, the flag is stored (`pause_keep`) and ready -
   nothing consumes it today, as in hy4.
4. MiniMax-M3.1 is the remaining engine with `stop keepread` only and no pause (audit gap §2) - this plan named
   DS4/ERNIE only; nothing here wires mm3.
