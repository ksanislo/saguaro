# M1 - MiniMax-M3.1: a real mid-answer pause (Saguaro 1.2.7-dev, branch saguaro/q1-m1-mm3-pause, base ae090f7e9)

The a2 parity audit's section 2 gap 1: saguaro-mm3 was the last engine (besides DeepSeek, whose p2 change rides its
own branch `saguaro/q1-p2-ds4-pause` - read in git history and reused here as the shape, not merged) whose fair
slices and priority preemptions ended an answer with a plain STOP: READY said `stop keepread` only
(mm3_main.cpp:813/1275). PAUSE / PAUSE keep are real now, in the DS4/Hy4/Ling way: the cut lands at the next token
boundary, the state stays with what the request read or wrote, and READY says `pause` - solo and multi - so
serve/server.py sends PAUSE from the word. No GPU was touched (no nvcc/hipcc on this box, no nvidia-smi, no engine
run); nothing outside the worktree was read, listed or written - `ref/REPORT-a2-parity-127.md` came from this repo's
git history at ea56ad97d, not from the other worktree.

## What changed - commit by commit

1. `0b7c966a7` - `ref/REPORT-a2-parity-127.md`: the map, re-extracted with `git show` (the other worktree is
   off-limits from here) and `git add -f` past the shared `ref/` exclude, the house way.
2. `8a9667adf` - the engine. **`src/mm3/mm3_serve_wire.hpp` (new)**: one pure host-testable rule for the control
   lines - STOP / STOP <rid> / PAUSE / PAUSE keep / PAUSE <rid> / PAUSE <rid> keep / WRAP - ds4_serve_wire.hpp's
   rid shape with ling_serve_wire.hpp's WRAP added; ordinary lines (GEN, GENI, QUIT, junk) stay ordinary and go to
   the queue so the loop answers ERR as before. **`src/mm3/mm3_main.cpp`**: the stdin reader calls it; a PAUSE arms
   the cut through the very flags a STOP arms (solo's `stop`, --parallel's per-rid `stops` list - the read's chunk
   gate, the pipelined read's progress callback and the decode's token checks already watch those), bare or tagged;
   `pause_req`/`pause_keep`/`pause_all`/`pauses` only say the pause - not a plain cut - ended the request, and the
   note of where it stands goes to stderr: solo "paused at N of M prompt tokens: the conversation is kept there" /
   "paused at N answer tokens: the state is kept there", multi the same named by its rid (`request <rid> paused
   ...`). The state itself is the P124j keep a STOP always gave: a cut read's tokens stand in the conversation (its
   cancel DONE says how far as its reused), a cut answer stands at the token it wrote (its tokens are in the state;
   the next prompt shares up to there), so a continuation goes on from where the pause stopped. READY: `stop pause
   keepread` solo (`serve()`), `stop pause multi=<n> keepread` (`serve_multi()`); the keep has no switch on this
   engine, so the words always ride together and none can lie. usage/ERR lines learned the word; `forget()` clears
   the new pauses list too; a stopped-while-waiting request now forgets its rid whole; `sweep()` and admit's
   empty-run reset clear the pause flags beside the stop flag as before. **KV streaming and saved conversations are
   untouched**: `kv_resident`/`kv_bytes_token` INFO, the `SAGUARO_MM3_SLOT_DIR` saves, the S7 park worker and the
   QUIT-time save keep their exact paths (`PAUSE keep` is GLM's set-the-prompt-aside ask, which the slot keep
   already is - the flag rides with no further action, exactly as on hy4 and as ds4's p2). **serve/server.py was
   not changed**: `can_pause` comes from `"pause" in f[2:]` (:1724), solo as multi, and the rid tag the server adds
   beside `multi=` is what the wire parses; its `engine_kind == "mm3"` keepread rule (:1741) stays as the
   old-binary fallback - no name list added. CHANGELOG: the 1.2.7 bullet.
3. `244d5b919` - the CPU proofs. **`tests/mm3_serve_wire_test.cpp` (new)** with its **CMakeLists.txt** ctest entry
   next to `ds4_marks_test` (the ds4_serve_wire_test shape, in the always-CPU `MAYA_BUILD_TESTS` block): the
   control-line table, WRAP standing alone (it arms nothing), ordinary lines staying ordinary, the wire's edges
   (doubled space, glued words, empty tail, lowercase). **`serve/test_new_engines_ui.py`**: `Mm3PauseWords` next to
   `LingPauseWords` - a stand-in process speaks mm3's start lines and the real StrataEngine start loop reads each
   READY word set: solo words give can_pause + keeps_stopped_read + multi 0; `multi=4` keeps them and tags;
   `stop keepread` (a P124j-era binary) keeps the read without the pause; a wordless line stands on the
   engine_kind=mm3 fallback - and the engine's READY/usage/ERR/note strings, the wire header's forms and the
   KV-streaming / slot-dir lines it rides beside are pinned so drift says so here. **`serve/test_priority.py`**:
   its READY-words fixtures now say mm3's shipped shapes (`stop pause keepread`, `stop pause multi=2 keepread` -
   can_pause True from the word), the source pins follow the new READY lines and pin the wire header's call too,
   and the ReadsPreempt mm3 comment now says the UnreportingRead fake stands for a binary predating the word.
4. `e6b780546` - style: the added lines kept to the file's ~120 columns; no behavior touched.

## Files

New: `src/mm3/mm3_serve_wire.hpp`, `tests/mm3_serve_wire_test.cpp`, `ref/REPORT-a2-parity-127.md`, this report.
Changed: `src/mm3/mm3_main.cpp`, `CMakeLists.txt`, `serve/test_new_engines_ui.py`, `serve/test_priority.py`,
`CHANGELOG.md`. Scratch (not in git): `scratch/lines_body.inc` + `scratch/mm3_pause_lines_check.cpp` (+ binaries),
`scratch/cm-configure.log`, `scratch/cm-build.log`.

## What ran - all CPU, one at a time

- `mm3_serve_wire_test`: `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror` -> **ALL PASSED**; and through the
  build system too: `cmake -B scratch/cm -DMAYA_BUILD_TESTS=ON` configured clean (rc=0, no CUDA/HIP on this box -
  the entry lives in the always-CPU test block), `cmake --build --target mm3_serve_wire_test` compiled, `ctest -R
  ^mm3_serve_wire_test$` -> **1/1 Passed** (the build tree was removed after, the logs kept).
- `serve.test_new_engines_ui` (`/opt/llm/saguaro/.venv/bin/python -m unittest`): **43 OK (was 41)** - the two new
  Mm3PauseWords tests; re-ran after the style commit, still OK.
- The edited `Lines` struct compiled **verbatim** against stubs (`scratch/mm3_pause_lines_check.cpp`, -Wall
  -Wextra -Werror -pthread) and drives STOP / PAUSE keep / PAUSE <rid> keep / WRAP / junk-lines to the right flags
  -> **ALL PASSED** (p2's box-check shape, since mm3_main.cpp itself needs CUDA headers).
- `py_compile` clean: `serve/test_priority.py`, `serve/test_new_engines_ui.py`.

### Not run here, left to the manager (GPU / not this plan's named modules)

- The engine build itself: `maya-mm3`/`saguaro-mm3` on CUDA **and** the HIP pass (no nvcc/hipcc on this box - "build
  GPU code" could only mean the CPU-side proofs here); then the mm3 ctests (mm3_kv_test, mm3_kernels_test, ...).
- `serve.test_priority.py` (its module was not named by the plan; the parts this change touches are the fixtures
  and pins updated above - the driver behavior they pin is the same one Mm3PauseWords just exercised).
- Card smokes, solo and --parallel: a long answer cut by a fair slice / priority pause -> DONE `cancel`, the stderr
  `paused at N answer tokens` note, and the follow-up prompt continuing with `reused > 0` from the written token;
  a long read cut mid-chunk -> the DONE's reused says how far and the re-send reads only the rest; `PAUSE keep`'s
  first slice; beside `--parallel` the `PAUSE <rid>` cuts ONE request while the others read and answer on (reads
  and answers); WRAP still closes thinking; KV streaming (`SAGUARO_MM3_KV_*`) and saved conversations
  (`SAGUARO_MM3_SLOT_DIR`) ride through a pause unchanged (park/save still land); a pre-pause binary still behaves
  as before via the fallbacks.

## Open questions

1. `pause_keep` is stored and reset but never read - on this engine `PAUSE keep` has no action beyond the slot
   keep, as on hy4 and as ds4's p2 deliberately made it. Keep it as the wire's truth for a future per-request
   set-aside, or drop it from all three engines together?
2. The multi read-pause note prints `S.state.size()` (the conversation held by the sequence, its earlier turns
   included) against the prompt's length, mirroring hy4's solo note. If the wanted figure is "tokens of THIS
   prompt", the note (solo's too) should print `state.size() - from`; say the word and it is a one-line change.
3. If p2 (`saguaro/q1-p2-ds4-pause`) merges after this, `test_priority.py` meets its `Ds4Read` docstring clause a
   few lines from these edits, and CHANGELOG 1.2.7 grows the DS4 and MiniMax bullets side by side - textually
   close, expected to merge clean; worth a glance whoever merges second.
4. The a2 shared/server gap "the exe-name keepread fallbacks ... delete one release after the word engines ship"
   (serve/server.py:1741): with mm3 now saying BOTH words, its fallback is one step closer to deletable - left
   exactly as is here, since old binaries are still in the field and the plan said not to touch server.py.
