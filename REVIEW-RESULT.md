# Review - P2 DS4/ERNIE mid-answer pause (ae090f7e9..84d7f70e2)

**MERGE-WITH-NITS** - the engine change is correct, the OFF paths are byte-identical, no lock/thread/
stdout hazard, the generator-owned files stay untouched; the nits are all in the prose (one unannounced
CHANGELOG reword + two overstated claims), none blocks the merge.

Scope reviewed: `git diff ae090f7e9d684cf8df2b2885bc105d434ecba73b..HEAD` (9 files, commits 7f9fec5d6,
7dc8bf368, d21624cd2, 15af043ad, 84d7f70e2) against PLAN-p2-ds4-pause.md and REPORT-p2-ds4-pause.md.

## What was verified (with evidence)

- **The wire rule is one pure function, host-testable**: src/ds4/ds4_serve_wire.hpp:33-48 - ling_serve_wire.hpp's
  shape plus the per-rid forms. `STOP`/`STOP <text>` keep the reader's exact old rule (header:34-36 vs the old
  ds4_main.cpp `atoll(l.c_str() + 5)`) - the existing wire is unchanged; `PAUSE`, `PAUSE keep`, `PAUSE <rid>`,
  `PAUSE <rid> keep` map exactly to what serve/server.py's `pause()` writes (:2741-2746, `keep` only on a
  request's first slice); junk (`PAUSE x`, `PAUSE 12  keep`, `PAUSE keep keep`, `PAUSE -3`) stays an ordinary
  line -> the loop answers ERR as before. The reader calls it before taking the lock (src/ds4/ds4_main.cpp:238).
- **PAUSE arms the same cut as STOP, at the token boundary**: ds4_main.cpp:247-256 sets the very stop flags a
  STOP arms (plus its own pause flags) under `mu`; the solo read's stop checks (prompt_piece's stop_now,
  :2106), the solo decode's round check (:2150, checked before writing the next token), the multi's per-rid
  read/decode checks (:2622, :2962) and the bg reader (read_turn -> prompt_piece, :3292) all already watched
  those flags - no new cut point, no new cancel path. `forget()` clears both lists (:203-207) and the server
  never reuses a rid (serve/server.py:1687 `itertools.count(1)`), so a late line hits nothing.
- **The state is the STOP's state, unchanged**: the read's keep machinery (`read_stop_landing`, keep points,
  restore points) and the slot keep are not in the diff; the pause notes print the same numbers the DONE lines
  carry - read-keep note `keep` == DONE's reused (ds4_main.cpp:1985-1990), fallback `back ? from : 0` == that
  DONE's reused (:2002-2008), solo answer `produced` == DONE's (:2219-2220/:2236), multi `a.produced` == DONE's
  (:2581-2583/:2574).
- **Feature OFF byte-identical**: with `SAGUARO_DS4_KEEP_READ=0` (the static default is on, ds4_main.cpp:818-821)
  `pause_word`/`keep_word` are empty and the READY printfs (:838, :840) emit the exact pre-P2 bytes
  (`READY <ctx> stop` / `READY <ctx> stop multi=n`); serve/server.py then takes `can_pause=False` (:1724) and
  `keeps_stopped_read=False` (:1727,1738-1742), so its read ticks (:6601-6603, :6627-6632) never cut DS4 reads
  and its slices cut answers with STOP as before. The ik2 I3 rule (:1783-1784) and the mm3/hy4 name fallbacks
  (:1741, :1801) name no ds4 - the words alone drive the driver, exactly as the plan required.
- **No word lies**: `pause` is said only together with `keepread` (both ride `keep_read`, :827/:836), so the
  server never reads the DS4 pair as the ik2 G9 shape (pause-without-keepread); REPORT open question 1's gate
  choice holds, and no serve/server.py change was owed (it already reads the words at :1724/:1738).
- **Locks/threads/stdout**: one mutex; `stopped()`/`paused()`/`forget()` acquire it exactly once and only from
  threads that never hold it (stdin reader :239, engine-loop read_turn/round_turn, DS4_READER bg thread);
  nothing acquires it while held - no nested acquire of the non-reentrant lock. Ordering to the decode side is
  safe by seq_cst: `pause_req`/`pause_all` are stored before `stop`/`stop_all` (:248-253), so a round that
  sees the cut sees the pause flag with it. No new threads; **zero new stdout writes** - every new line is
  stderr; the DONE/ERR line formats and orders are unchanged.
- **Generated file**: serve/qfn_engine.py and engines/qfn/serve/server.py are not in the diff, no engines/qfn
  file changed -> no extract_qfn_engine.py run owed; the file stays generator-owned, as the report claims.
- **ref/ copy honest**: ref/REPORT-a2-parity-127.md is byte-identical to the a2 run's committed blob
  (`git show ea56ad97d:REPORT-a2-parity-127.md`, verified with diff); added with -f past the shared exclude.
- **No secrets, no out-of-repo access**: the only absolute paths in the diff are prose in REPORT/audit text;
  the new test's `tempfile.mkdtemp()` (serve/test_new_engines_ui.py:585) is this file's house style since the
  base (pre-existing at ae090f7e9 :439/:490).
- **Commits match the report's Files list** (7f9fec5d6 ref copy; 7dc8bf368 engine+header; d21624cd2 tests;
  15af043ad changelog; 84d7f70e2 report) - no stray file in any commit.

## Tests run (CPU only, one at a time; nothing GPU built, run or loaded)

- rebuilt + ran `tests/ds4_serve_wire_test.cpp` (c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror, the
  tests.yml line): **ALL ds4_serve_wire_test PASSED** (builds clean under -Werror).
- rebuilt + ran `tests/ds4_marks_test.cpp` (same line): **ds4_marks_test: ok**.
- `python -m unittest serve.test_new_engines_ui`: **Ran 43, OK** (the new Ds4PauseWords drives the real
  StrataEngine start loop over stand-in READY word sets - the pause/keepread/multi/kill-switch readings).
- `python -m unittest serve.test_priority`: **Ran 101, OK** (the old-word-set Ds4Read fakes, untouched).
- `python -m unittest serve.test_fair`: **Ran 14, OK**.
All match the coder's REPORT numbers. Left to the manager (GPU) - the REPORT:92-105 list is the right one and
is complete: the CUDA+HIP builds with the new `ds4_serve_wire_test` ctest entry (CMakeLists.txt:251-255,
correctly inside MAYA_BUILD_TESTS beside ds4_marks_test), the DeepSeek + ERNIE mid-answer and mid-read pause
smokes solo and --parallel (reuse>0 continuations, the stderr pause lines), ERNIE's owed AMD-host row, and
the SAGUARO_DS4_KEEP_READ=0 smoke.

## Findings

**HIGH / MEDIUM: none.**

- **LOW 1 - unannounced CHANGELOG edit**: commit 15af043ad also reworded the *unrelated* landed entry
  "Ling-3.2-air on Pascal" (CHANGELOG.md:35) - dropped "`saguaro-ling` builds for sm_61 -" from it. Harmless
  grammar-wise, but the report says the changelog commit is "one line under Saguaro 1.2.7" (:56); say so or
  restore the phrase.
- **LOW 2 - "the last engine" overstates** (CHANGELOG.md:39-40): MiniMax-M3.1 still says `stop keepread` with
  no pause and is still cut with plain STOP (ref/REPORT-a2-parity-127.md:57-58 "still no `pause` word";
  REPORT-p2-ds4-pause.md:122-123 keeps it open). The plan's "one of the last engines" is the true wording.
- **LOW 3 - the report's before-picture overstates** (REPORT-p2-ds4-pause.md:36-37, "before ... had to let
  reads run to their end"): with the `keepread` word DS4 has said since P124k, `keeps_stopped_read` was
  already True (serve/server.py:1727,1739-1740) and the R122 read-tick preemption already cut its solo reads
  with STOP (:6627-6643). What P2 really adds is the fair READ slice (:6601-6609, the only pre-P2 path gated
  on `can_pause`) and PAUSE where those paths wrote STOP. Code is unaffected; the sentence mis-describes it.
- **LOW 4 - engine-side wiring is string-pinned, not host-executed**: the reader's PAUSE branch
  (ds4_main.cpp:247-256), the flags and the notes have no CPU test that runs them - the coder's box has no
  CUDA toolchain, so ds4_main.cpp itself was never compiled here (the verbatim-`Lines` stub compile is in
  scratch/, uncommitted). The header rule is unit-tested and serve/test_new_engines_ui.py:592-617 pins the
  exact source strings (the house way, as LingPauseWords does); the real cuts are the manager's card rows.
  Accepted, listed here so the card list gets its weight.
- **INFO**: `pause_keep` is stored and cleared but never consumed (ds4_main.cpp:188,248,2083-2085) - exactly
  hy4_main.cpp:431/:449's dead flag, documented at REPORT open question 3. The usage/ERR lines name PAUSE even
  when READY says it not (ds4_main.cpp:844, :2079, :3482): the engine does accept a hand-typed PAUSE then -
  behaving as a STOP with the honest "the read goes back" note (:2002-2005) - and the server never sends it
  without the word, so no promise is broken; only stdout ERR text differs with the switch off.
- **INFO**: `PAUSE keep` on this engine is a no-op-by-design (the default `SAGUARO_DS4_SLOT_KEEP` set-aside
  already is the ask, ds4_serve_wire.hpp:13-16) - consistent with hy4/ling, and the report says so.
