# FIX-REPORT.md - REVIEW-RESULT.md (verdict FIX-FIRST) worked through, one commit per finding

Range reviewed: `9032fa041..8429fb4b5`. The fixes: `8429fb4b5..HEAD` (7 commits). No GPU was touched anywhere
(no CUDA/HIP binaries, no engine, no card): the CPU g++ CI line, the plan's Python modules one at a time, and a
host-only compile of the extracted `ServeLines` struct. Nothing outside this worktree was read or written;
`serve/qfn_engine.py`, `serve/server.py` and `engines/qfn/serve/server.py` were not touched, so the generator was
not run and none is owed.

## Findings -> what changed (or why not)

### F1 (high) - FIXED, commit `246ced555`
The conversation pick and the set-aside decision moved to a new pure header, `src/ling/ling_conv_pick.hpp`
(`ling_serve_wire.hpp`'s precedent): `pick_conv(slots, ids, pics)` takes slot *views* (`{busy, &tokens, &pics,
used}`, no copies) and returns `Choice{slot, reuse}` - the deepest strict prefix (pictures matching via
`ling_restore.hpp`'s one rule, ties to the first slot) answers `reuse = true`; the empty and the LRU passes answer
`false`; all-busy answers `slot = -1`. `admit` gates the clear on `!pk.reuse` (the old guard fired for a pass-1
pick because a prefix pick is idle-and-non-empty by construction), so `cv.tokens` stand until the reuse test and
`a.reused = cv.tokens.size()` finally happens, and the set-aside log line prints only for a real set-aside - its
text now names the tokens ("`conversation %d (%zu tokens of its last chat) set aside for rid %lld`"), no longer a
`request -1` that cannot exist. The empty pick's clear-on-empty and the LRU's set-aside are unchanged behavior;
nothing outside `--parallel > 1` is reached (the multi block still `return`s before the solo loop).

### F2 (medium) - FIXED, commit `ca47aed02`
Took the review's primary suggestion - the reader drops a `STOP <rid>` / `PAUSE <rid>` whose rid names nobody -
but the naive "match `cut_flags` only" form would have thrown away stops for GEN lines still *queued* (the
server's silence-path STOP, `serve/server.py:2628`, and the early-consumer one at :2697 land while the GEN can
still sit in the reader's `q` or in the engine's `waiting`; `admit`'s after-arm check at the old :1653 is what
catches those). So "exists" is all three halves: live (`cut_flags`), queued-by-the-loop (new `pending_rids`:
`mark_pending` when a GEN line is taken from `q` and stays marked while it sits in `waiting`, `unmark_pending`
once its admit has run - arm or refuse - and by the QUIT/bare-STOP drain), or still-unread in `q` (the reader
scans its own queue for the line's `" rid=<n>"`). Under the same mutex the reader already holds, so admit's
after-arm check keeps working for queued requests. What remains is the hair-thin window between a line leaving
`q` and its mark: a stop lost there behaves exactly like an engine not honouring a STOP, which
`serve/server.py:2701` already drains bounded - documented in the struct comment. Growth is now bounded by the
engine's live + queued requests (`serve/server.py` numbers rids from 1 with `itertools.count` and carries the
counter across engine restarts, :1687/:2059, so a stale name also can never re-arm a later request - moot now
too). The reader still writes no output.

### F3 (medium) - FIXED, commit `0c490c765`
`QUIT` now answers every queued GEN line before the loop breaks: at the loop's top, `quit_seen` drains `waiting`
through `refuse_queued` - `ERR <rid> the engine is shutting down` + `DONE <rid> 0 <ntok> 0.0 0.0 cancel 0 0 0 0 0`
(exactly `refuse`'s pair), bad-syntax lines get admit's bad-syntax pair, a rid-less line the `ERR 0` it gives -
each caller's drain at `serve/server.py:2694-2717` now finds its DONE instead of timing out. Pending rid marks
are released with the lines. A GEN that still arrives after the QUIT lands on `stop_all` and is admitted-cut, so
it gets its own DONE too. Live requests' paths and solo are untouched.

### F4 (low) - FIXED, commit `48789f398`
`model.set_images(std::move(mimgs))` moved out of `if (!a.cli_pics.empty())` - the bound conversation's picture
list is now replaced for every request, empty included, exactly as solo's `:1991` does; a text turn landing on a
conversation whose earlier turn carried pictures no longer leaves those rows standing. Checked the two paths this
could disturb: `restore_kda_snapshot` clears `images_` itself (`ling_model.cu:6493`), and the encode loop filters
`q.start >= reused` exactly as solo's does, so no restore or reuse base loses anything the solo path keeps. The
vision-failure path still ends the request before the replace, as solo's `continue` does.

### F5 (low) - FIXED, commit `fa643f34c`
Refused, not clamped: `--parallel N` without `--serve` now prints
`saguaro ling: --parallel N answers N conversations at once in --serve; ...` + the usage and exits 2 (the same
wrong-argument code the parse errors use), before anything loads - a one-shot run can no longer allocate the
extra conversations' buffers, rings, graph sets and KV spans for conversation 0. The usage line already said
`(--serve: ...)`; docs/LING.md describes `--parallel` as a serve option already, so no doc changed. `saguaro.py`
only ever writes the flag into the serve args.

### F6 (low) - FIXED (took the review's "consider"), commit `386fb7b4f`
The multi loop ends after a bare STOP the way QUIT does: `ServeLines::closing()` (`multi && stop_all`, read under
the mutex) and `next()`'s wake predicate gained `!(multi && stop_all)`, so a bare STOP that lands while the loop
idles ends it too; the loop's drain+break check reads `quit_seen || in.closing()` - queued GENs get F3's refusal
drain, the live ones are already cut by `arm_cut_locked(0)` and write their DONEs on the turns in between, and
the loop returns rc 0 once `acts` is empty. Solo cannot reach any of it (never sets `stop_all`; the predicate
reads `multi`). This closes the REPORT's "the sticky stop_all" open question - the alternative (clearing
`stop_all` and serving on) would have redefined the bare form's meaning for a writer the server never is.

### F7 (low) - NOTED, nothing to fix here
Still no `nvcc` (nor `hipcc`) in this session's PATH - confirmed with `command -v`. No GPU build was possible or
attempted; that leaves the manager's item 1 (CUDA build, HIP build, full `ctest`) as the compile gate for the
TUs this run touched, `ling_main.cu` included. Two things were done instead, both CPU-only: the CI
`c++ -std=c++20 ... -Werror` line was re-run for `tests/ling_unit_test.cpp` (compiles the new header through the
test), and the CUDA-free `ServeLines` struct was extracted verbatim into `scratch/serve_lines.inc` with stubs and
compiled clean under the same `-Wall -Wextra -Werror` flags plus a small runtime smoke
(`scratch/test_serve_lines.cpp`). The rest of the multi loop (lambdas over `Act`/`ConvSlot`/`model`) has no
compile check short of nvcc - line-by-line reviewed, and the pure rules it calls now live in tested headers.

### F8 (low) - FIXED with F1, commit `246ced555`
The picking rule and the set-aside decision moved to `ling_conv_pick.hpp` and `tests/ling_unit_test.cpp` gained
`test_conv_pick_rule`, pinning the table the review says would have caught F1 without a card: all-busy -> -1
(no reuse); deepest strict prefix wins and the choice says REUSE; equal-depth tie -> first slot; a state equal
to the whole prompt is no reuse (its slot gets set aside); pictures that disagree over the kept part split chats
(match wins, mismatch falls to LRU with reuse off); a prefix match beats the LRU pick; an empty idle slot beats
a full one and is not a reuse; all-full picks the least-recently-used with busy slots skipped. The keep rule per
rid stays a one-line read of the wire flags (`arm_cut_locked` / `stopped` / `paused`, already string-pinned in
`test_serve_wire_control_lines`) - moving it too would mean plumbing the Act state into a header for one lookup,
which is not a cheap test win; the card section below covers its behavior on a real engine.

### The review's three card-script notes (commit `7189075f3`)
- **bash >= 4.4**: a version gate at the top (`BASH_VERSINFO`), so the empty-`V`-array expansion and the coproc
  fail loudly instead of mysteriously.
- **the no-op grep at :48**: removed.
- **the fairness check at :77**: left for the manager, as the review itself framed it - the check compares
  rid 2's last token line against rid 1's *last* `PP 1` line, and whether to re-key it on the first line (or on
  both: `first < T2 < last`) is a judgement about what the smoke should accept, not a typo this run can decide.

### The review's suggested card addition (commit `7189075f3`)
Added as section 10 of `scratch/card-test-l9-ling-parallel.sh`: one `--parallel 2` session over a coproc, turn 1
of a chat (rid 1), then *its own next turn* - turn 1's prompt + turn 1's actual answer + a suffix - as rid 2,
with `--restore-dir ''` so restore points are out of the game; rid 2's `PP` and `DONE` must report `reused > 0`
and stderr must not say a conversation was set aside. With F1 unfixed this fails on both counts (the old log
line, reused 0 from the pick); with it fixed the live conversation answers. `bash -n` clean; never run here.

## CPU runs done here (one module at a time, no GPU, no server started)

| run | result |
|---|---|
| `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp` (CI line) + `scratch/ling_unit_test` | **ALL ling_unit_test PASSED** (new `test_conv_pick_rule` included) |
| same flags on `scratch/test_serve_lines.cpp` (the extracted `ServeLines`, stubbed stdin + `g_sig_quit`) | compiles clean, smoke OK |
| `tools.test_ling_fit` | **13 OK** |
| `tools.test_setup_ling` | **35 OK** |
| `serve.test_priority` | **101 OK** |
| `serve.test_server` | **217 OK** |
| `serve.test_multi` | **OK** |
| `serve.test_fair` | **14 OK** |
| `serve.test_lost_read` | **3 OK** |

No Python file changed in this range, so the py_compile row is empty by fact, and `tools.test_maya_parallel` /
the doc tests were not re-run (their inputs - `saguaro.py`, `serve/models.py`, the docs - were not touched).

## Left to the manager (GPU)

1. The REPORT's full list stands: CUDA build + HIP build + full `ctest`, then
   `scratch/card-test-l9-ling-parallel.sh` sections 1-10 (10 is new: live-slot reuse, the F1 check), the
   through-the-server pass, the memory shapes, and the YaRN / pictures / STOP-mid-round edges.
2. New this run, worth an explicit look on the card:
   - **bare STOP now ends the engine** (F6): a `--parallel` session fed `GEN ... STOP` with no QUIT exits rc 0
     after writing the DONEs (and the server's stop path, which writes bare STOP then kills, is unaffected);
   - **QUIT with a queue**: `--parallel 2`, three GENs, QUIT while one is still queued - three DONEs must appear
     at once (F3), the server's close() drain stays quiet;
   - **late control lines**: a `STOP 999` naming nothing and a `PAUSE <rid>` after a request's DONE change
     nothing and leave nothing behind (F2);
   - **plain GEN after a pictures turn** on the same conversation (F4): the text turn must answer normally - and
     its PP `reused` must still be right when the conversation's token prefix matches;
   - `--parallel 2 --serve` versus one-shot `--parallel 2` (F5): the one-shot must refuse with rc 2 before
     loading;
   - the F6/F3 interplay with SIGINT: a signal quit still returns its old rc, unchanged.
3. `nvcc`-compile `ling_main.cu` (which now also compiles the new `ling_conv_pick.hpp` through it) - the unit
   test TU carrying the same header is already CI-covered; this box has no CUDA toolkit and none was run.

## Files this run wrote or committed

Committed code: `src/ling/ling_conv_pick.hpp` (new), `src/ling/ling_main.cu`, `tests/ling_unit_test.cpp`,
`scratch/card-test-l9-ling-parallel.sh` (tracked with `-f`, as before). Written here: this report; scratch:
`scratch/serve_lines.inc`, `scratch/test_serve_lines.cpp`, `scratch/ling_unit_test`, `scratch/test_serve_lines`,
`scratch/unit_fix.txt`. Nothing else changed; no GPU touched; no path outside the worktree read or written.
