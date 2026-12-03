# FIX-REPORT.md - REVIEW-RESULT.md (verdict FIX-FIRST, second pass) worked through, one commit per finding

Round reviewed: `9032fa041..9bc318bd8` (the L9 feature, the F1-F8 fix round, and the second review itself).
This report answers that review's findings, RF1..RF4; the first round's report (F1..F8, every one of them
verified worked by that review) stands at commit `7fede5b1b`. The fixes here: `c1ae221a1` (RF1), `3c09608a4`
(RF2), `9adaece4d` (the card script's RF1 check). No GPU was touched anywhere (no CUDA/HIP binaries, no engine,
no card): the CPU g++ CI line, the plan's Python modules one at a time, the host-only `ServeLines` smoke, and
`bash -n`. Nothing outside this worktree was read or written; `serve/qfn_engine.py`, `serve/server.py` and
`engines/qfn/serve/server.py` were not touched, so the generator was not run and none is owed.

## Findings -> what changed (or why not)

### RF1 (high) - FIXED, commit `c1ae221a1`
`admit` now sets `a.cur_pos = a.reused` right after the base is decided (after the live-reuse / restore-point /
clean if-else, before the picture encode and the cut grid - exactly where the review's fix line says). One
statement plus a comment: `cur_pos` was written only at `:1441` after a piece committed and read only by the
first `read_turn` (`:1386` skip-to-cut, `:1389` segment length, `:1397` prefill pointer+pos0, `:1401` the PP
abs count), and every one of those reads was already written to expect a base-relative position; with the act
starting at 0 the first piece re-fed `ids[0..reused)` through a KDA state the admit had just stood at the base
(`restore_kda_snapshot`, or a live slot already there), so the state ended as f(prefix+prompt) and `finish_act`
stored that into the shared restore points via `push_snap`. The companion symptom dies with the same line:
`done_abs = cur_pos + done_rel` starts at `reused`, so `tot_new = done_abs - reused` never wraps and the reused
read's PP rate/`new_read=` print truth from the first line. `reused == 0` gives `cur_pos == 0` - the exact old
behavior - so a fresh conversation, the whole solo path (its own local `cur_pos` at `:2118`) and `--parallel 1`
are unchanged, as the review established. CPU-invisible by construction (the loop needs the model): the unit
test cannot reach it, the extracted-`ServeLines` smoke does not cover the loop's lambdas, and no `nvcc`/`hipcc`
exists on this box (`command -v nvcc hipcc` -> rc 1, re-confirmed). The line-by-line check plus the card
section below are the verification available here; the CUDA compile stays the manager's gate (RF4).

### RF2 (low) - FIXED, commit `3c09608a4`
`rid_known_locked`'s unread-`q` half matches the rid as a TOKEN now: after a `" rid=<n>"` hit the next character
must be a non-digit (a space or the line's end), and the scan keeps looking at later occurrences otherwise
(" rid=5" inside a queued " rid=50" no longer answers for 5, and a line that carries both names still answers
for either). The dead-name retention F2 set out to end closes at its last hole; `rid_of_line`'s position-based
parse was fine and is unchanged. The host-only `ServeLines` smoke (`scratch/serve_lines.inc` re-extracted
verbatim from the edited file, `scratch/test_serve_lines.cpp` extended with the case table: rid 5 against a
queued rid=50 says UNKNOWN; a real rid=5 matches mid-line and at the line's end, GEN and GENI alike) compiles
clean under the CI `-Wall -Wextra -Werror` line and runs rc 0 - so this change, unlike RF1's, is CPU-verified
here beyond the line check. `ling_main.cu` itself stays the manager's compile gate.

### RF3 (note) - NO CHANGE, nothing to take
The stop-loss window between a GEN leaving `q` and its rid being marked is real, documented where it lives (the
`pending_rids` comment block in `src/ling/ling_main.cu`, and FIX-REPORT F2 at `7fede5b1b`), and the review
takes it as written: a stop landing in those few instructions behaves like an engine not honouring it, which
`serve/server.py:2701`'s bounded drain absorbs. Named in the review precisely so nobody mistakes it for an
oversight; widening the marked window would mean moving the mark before the pop, which reopens the dropped-stop
race F2 closed. Left as is.

### RF4 (note) - NOTED, environment, nothing to fix here
Still no `nvcc` nor `hipcc` in this session (`command -v` rc 1, third round running). What CPU covered this
round: the CI `c++ -std=c++20 ... -Werror -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp` line re-run
(ALL PASSED - unchanged inputs, re-run because `ling_main.cu` is not in it and the run is cheap), the
`ServeLines` smoke re-extracted and extended (this is what now covers the RF2 edit at compile level), the
plan's Python modules, and `bash -n` on the card script. The CUDA compiles of `ling_main.cu` / `ling_model.cu`
remain the manager's gate (item 1 below).

### Found while extending the card script (commit `9adaece4d`)
Section 10's two `read` lines indexed the wrong fields (the review re-read the script and, understandably, did
not recompute them): PP's `reused` is the 7th field, the read took the 6th (the rate - a `%.1f` that also makes
the `-ge` comparison throw an arithmetic error), and DONE's `reused` is the 10th, the read took the 9th
(`d_off`). Both now index the right field; the extraction and the new checks were validated against synthetic
PP/DONE lines in bash (no model).

## The RF1 card check (commit `9adaece4d`)

Added as section 11 of `scratch/card-test-l9-ling-parallel.sh`, the review's manager item 2 scripted: one
`--parallel 2` session over a coproc, `--restore-dir ''`, drafting off (temperature 0 by default): turn 1 of a
chat, then *its own next turn* (turn 1's prompt + its actual answer + a suffix) as rid 2, and every rid-2 PP
line must satisfy `new_read == done_abs - reused` with `done_abs >= reused` (pre-fix the first line reads
`done_abs < reused` and the wrapped `new_read` is a ~2^64 number the arithmetic check catches); `reused >= 1`
must hold (else the check compared a fresh read); then the same two-turn prompt is answered by a solo engine
and rid 2's tokens must equal it. The pre-fix build answers both turns, so only the text comparison (plus the
PP invariant) sees the double-feed. `bash -n` clean; NEVER run here (loads a model on a card).

## CPU runs done here (one module at a time, no GPU, no server started)

| run | result |
|---|---|
| `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp` (CI line) + `scratch/ling_unit_test` | **ALL ling_unit_test PASSED** |
| same flags on `scratch/test_serve_lines.cpp` (the re-extracted `ServeLines` + RF2 case table), then run | compiles clean, **smoke rc 0** |
| `tools.test_ling_fit` | **OK** (13) |
| `tools.test_setup_ling` | **OK** (35) |
| `serve.test_priority` | **OK** (101) |
| `serve.test_server` | **OK** (217, 58.8s) |
| `serve.test_multi` | **OK** |
| `serve.test_fair` | **OK** (14) |
| `serve.test_lost_read` | **OK** (3) |
| `bash -n scratch/card-test-l9-ling-parallel.sh` + synthetic PP/DONE field checks | clean / checks behave |

No Python file changed in this range, so no py_compile row; the modules above are the plan's list, re-run whole
because the one touched C++ file is shared by none of them and the review's table is the baseline. The
`serve/server.py` wire is unchanged, so the wire-pinned tests re-run green by fact.

## Left to the manager (GPU)

1. Item 1 stands in full and is now the compile gate for THIS round's edit too: CUDA build + HIP build + full
   `ctest` (`ling_main.cu` carries both fixes; nothing here could compile it).
2. `scratch/card-test-l9-ling-parallel.sh` sections 1-11 - **11 is the RF1 fix check** (reused-turn answer
   parity vs solo on the same two-turn chat, the `new_read == done_abs - reused` invariant, `reused > 0`), and
   section 10's field reads are corrected so its F1 verdict means what it says. The through-the-server pass,
   the memory shapes and the YaRN / pictures / STOP-mid-round edges as listed by the REPORT and both reviews.
3. The fix round's six card watches stand (bare-STOP exit rc 0, QUIT-with-queue three DONEs, late `STOP 999`
   inertness, pictures-then-text on one conversation, one-shot `--parallel 2` refusal, SIGINT rc).
4. RF2's watch, now that the nit is taken: a `STOP 5` that lands while a GEN with `rid=50` sits unread in the
   reader's queue must stay inert (no armed name; the engine answers rid 50 normally). The window is a few
   instructions wide and needs both a free moment and a busy loop to hit deliberately - it is NOT scripted in
   the card file; a manual feed with a large rid-50 prompt and a `STOP 5` typed during its read is the way.

## Files this run wrote or committed

Committed code: `src/ling/ling_main.cu` (RF1 `c1ae221a1`, RF2 `3c09608a4`), `scratch/card-test-l9-ling-parallel.sh`
(section 11 + section 10 field fixes, `9adaece4d`, tracked with `-f` as before). Written here: this report (the
house way for this file across rounds; the first round's text is at `7fede5b1b`). Scratch (untracked):
`scratch/serve_lines.inc` re-extracted, `scratch/test_serve_lines.cpp` extended, `scratch/ling_unit_test`,
`scratch/test_serve_lines` rebuilt. Nothing else changed; no GPU touched; no path outside the worktree read or
written.
