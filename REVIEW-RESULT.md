# M1 review (local agent, read-only) - MiniMax-M3.1 mid-answer pause - MERGE-WITH-NITS

Reviewed `git diff ae090f7e9d684cf8df2b2885bc105d434ecba73b..HEAD` (0b7c966a7..a721b27d7) against
PLAN-m1-mm3-pause.md and REPORT-m1-mm3-pause.md. No blockers: the wire is one pure rule the reader calls,
the cut rides the STOP's own flags, the pause flags only say which word ended the request, and the whole
change is the shape of p2's ds4_serve_wire.hpp (7dc8bf368, read in git history) plus Ling's WRAP. Four
LOW/INFO findings below, none owed before merge; all are house-consistent (hy4/ds4 ship the same shape)
and two are already the report's open questions.

## What re-verified here (all CPU, one at a time, no GPU, nothing outside the worktree)

- `tests/mm3_serve_wire_test.cpp` on the CI line `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror` ->
  **ALL PASSED**; through the build system too: `cmake -B scratch/cm -DMAYA_BUILD_TESTS=ON` rc=0,
  `cmake --build --target mm3_serve_wire_test`, `ctest -R ^mm3_serve_wire_test$` -> **1/1 Passed**
  (entry sits in the always-CPU `MAYA_BUILD_TESTS` block at CMakeLists.txt:251-256, next to
  ds4_marks_test, no CUDA/HIP guard; build tree removed after, logs kept in scratch/).
- `serve.test_new_engines_ui` (`/opt/llm/saguaro/.venv/bin/python -m unittest`) -> **43 OK**, matching
  the report. The   Mm3PauseWords stand-in drives the real `StrataEngine` start loop
  (serve/test_new_engines_ui.py:576-656), so the READY words the engine prints are read by the real
  parser - and the engine's own line was checked at the source: `serve/server.py:1723-1725` takes
  can_pause from `"pause" in f[2:]` and multi from `multi=`, and its `stop()`/`pause()` write exactly
  `STOP`, `STOP <rid>`, `PAUSE`, `PAUSE keep`, `PAUSE <rid>`, `PAUSE <rid> keep` (server.py:2457, 2628,
  2697, 2744-2746) - every one parses in src/mm3/mm3_serve_wire.hpp:30-48; WRAP (:2570) still arms only
  the wrap flag, and the engine's WRAP handling is unchanged (mm3_main.cpp:278-281).
- The committed `Lines` struct compiles and routes the words: scratch/lines_body.inc is byte-identical
  to src/mm3/mm3_main.cpp:210-318 except the one comment line above the struct, and
  `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread scratch/mm3_pause_lines_check.cpp` ->
  **PASSED** (STOP / PAUSE / PAUSE keep / PAUSE <rid> [keep] / WRAP / junk to the right flags).
- `ref/REPORT-a2-parity-127.md` is byte-identical to `git show ea56ad97d:REPORT-a2-parity-127.md` (cmp);
  its section 2 is the gap this branch closes.
- `py_compile` clean on both touched serve tests (test_priority.py NOT run - not a plan module; the
  two plan-named modules were run, one at a time).
- **serve/qfn_engine.py and serve/server.py are not in the diff at all** - generated file stays
  generator-owned, no extract run owed; no name list was added (server.py:1724/1741 as the report says).
- Generated-file / hygiene: no out-of-repo reads or writes (the only `/opt`, `/data` mentions added are
  prose in the report), no secrets; no Co-Authored-By / Claude-Session / Assisted-by trailers on the
  five commits; report claims (43 OK, ref byte-identical, pause_keep unread on hy4/ds4 too - checked at
  hy4_main.cpp:431/449/1039 and ds4_main.cpp:188/248/2085 at 7dc8bf368) all hold.
- **Feature OFF / old wire**: with no PAUSE line ever sent, `classify_control_line` reproduces the old
  reader exactly (`STOP`->stop.store, `STOP <tail>`->atoi-equivalent push with the same >=0 rule,
  `WRAP`->wrap, everything else queues and answers ERR as before, mm3_main.cpp:266-302 vs the base
  blob); READY/usage/ERR strings are the feature's own words; the old binary keeps its old READY and
  the engine_kind=mm3 keepread fallback stands untouched (server.py:1741). No GPU toolchain exists here
  (no nvcc/hipcc), so the engine build stays the manager's, exactly as the report says.
- **Locks / threads / stdout**: one non-reentrant `std::mutex` (mm3_main.cpp:211); every new `pauses`
  touch is under it (reader push :285-296, `paused` :235-236, `forget` :239-241) and no method holding
  it calls another that takes it - `show()` calls stopped() -> paused() -> finish() -> forget() strictly
  sequentially (:1466-1469, :1430), `admit` the same (:1772, :1807, :1813), the reader's locked scopes
  call nothing else. No new threads; the reader thread writes no stdout; notes are stderr only, all
  stdout writes stay on the main thread with the existing flushes - no new interleaving surface.

## Findings (by severity; none blocking)

1. LOW - the multi read-pause note counts the sequence's whole conversation, not this prompt
   (src/mm3/mm3_main.cpp:1807-1811): it prints `S.state.size()` inside "paused at %zu of %zu **prompt
   tokens**", but state = the shared prefix `bfrom2` plus the tokens read, so a continuation prompt's
   note can say N > M. Solo (:1033-1036, `state.size()` vs `r.ids.size()`) shares it, and both mirror
   hy4_main.cpp:1149-1151 byte-for-byte, so it is the house shape - and REPORT open question 2 already
   states the one-line fix (`state.size() - from`). Stderr only, never on the wire; manager's call.
2. LOW - the only behaviour delta on the old wire is a pathological one: `STOP <rid>`'s number moved
   from `atoi` (base blob, clamps to INT_MAX and pushed) to `atoll` + `(int)` cast
   (src/mm3/mm3_serve_wire.hpp:38, src/mm3/mm3_main.cpp:273), which truncates and can go negative and
   is then dropped (:274). A rid above INT_MAX is unreachable from the driver (its rids are an
   `itertools.count(1)`, serve/server.py:1687), and p2's ds4 header has the identical shape
   (7dc8bf368) - noted, not owed.
3. LOW - `pause_keep` is stored and reset but never read (mm3_main.cpp:223, 283, 890, 1452-1453,
   1689-1690). Deliberate: it mirrors ds4 p2 (ds4_main.cpp:188/248/2085) and hy4 (hy4_main.cpp:431/449/
   1039), where the slot keep already is the `keep` ask; REPORT open question 1 keeps it honest. Fine
   to merge as the wire's truth; if it is ever dropped, drop it in all three together.
4. INFO - stale-`pauses` window: a `PAUSE <rid>` arriving after its request's `finish()`/`forget()`
   (:1430) leaves the rid in `pauses` until the 256-cap evicts it, so a far-future request that reuses
   the rid could get a plain STOP's cancel noted as "paused" (mm3_main.cpp:233-237) - a stderr label
   only, the cut itself comes from `stops`, whose identical staleness predates this branch, and the
   new `in.forget(r.rid)` for a stopped-while-waiting request (:1645) actually closes one such hole.
   No action; the driver's rids are monotonically increasing (server.py:1687).

## Left to the manager (GPU / not this plan's named modules) - as in the REPORT, verified plausible

- The engine build itself: `maya-mm3`/`saguaro-mm3` on CUDA and the HIP pass (no nvcc/hipcc on this
  box - `which` finds neither), then the mm3 ctests (mm3_kv_test, mm3_kernels_test, ...).
- `serve.test_priority.py` (edited here - fixtures/pins follow the new READY lines, py_compile clean -
  but not plan-named, so not run; its Mm3 rows pin exactly what Mm3PauseWords just exercised live).
- Card smokes solo and --parallel: fair-slice/priority pause mid-answer -> DONE `cancel` + the stderr
  `paused at N answer tokens` note + follow-up continuing with reused > 0 from the written token;
  mid-read cut -> DONE's reused says how far, re-send reads only the rest; `PAUSE keep` first slice;
  `PAUSE <rid>` cutting one of N; WRAP still closing thinking; KV streaming (`SAGUARO_MM3_KV_*`) and
  `SAGUARO_MM3_SLOT_DIR` saves + park landing through a pause; a pre-pause binary via the fallbacks.

Writes REVIEW-RESULT.md only, force-added past the shared exclude, the house way. No GPU, nothing
outside the worktree.
