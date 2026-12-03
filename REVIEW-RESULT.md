# REVIEW-RESULT.md - L9 (maya-ling `--parallel`) reviewed against PLAN-l9-ling-parallel.md / PLAN-l9.md / REPORT-l9-ling-parallel.md

Range: `git diff 9032fa041ab95c275affe33ec9bb2142b52f870b..HEAD` (23 files, +2583/-135) - the L9 feature
commits **and** the F1-F8 fix round that the previous review of this range (verdict FIX-FIRST, kept at
commit 8429fb4b5) asked for. This document replaces that file as the current review; findings F1..F8 below
are its numbering, kept so FIX-REPORT.md stays readable.

## Verdict: FIX-FIRST

The previous round's blocking bug (F1) is fixed and pinned, and its seven notes were all worked through
(verified line by line below; the CPU suite is green here). But the round did not catch a second bug in the
same admit path, present since the loop's first commit and now *reachable by exactly the reuse that F1
enabled*: the multi loop's first read piece starts from token 0 instead of the request's `reused` base, so
any admitted request with `reused > 0` feeds its already-processed prefix a second time through the
recurrent KDA state. A chat's next turn - the headline case - answers from a corrupted state, and
`finish_act` then snapshots that corrupted state into the shared restore points. Nothing off the
`--parallel` path is touched; the fix is one line plus a card check.

## Findings

### RF1 (high) - the multi read's start position is never moved to the reused base: reuse corrupts the KDA state
`src/ling/ling_main.cu:1208` creates each request with `size_t reused = 0, cur_pos = 0, cut_i = 0;`.
`admit` sets the base - live-slot reuse at :1703 (`a.reused = cv.tokens.size()`), restore-point reuse at
:1727, clean at :1732 - and then builds the cut grid against `reused0` (:1774-1785), but **never assigns
`a.cur_pos`**; grep shows `a.cur_pos` written only at :1441 (`a.cur_pos = seg_end`) and read at
:1386/:1389/:1397/:1401. So the first `read_turn` (:1383-1411) runs
`model.prefill(a.r.ids.data() + a.cur_pos, seg_end - a.cur_pos, (int) a.cur_pos, ...)` with `a.cur_pos == 0`
even though `a.reused > 0`.

Why that is wrong, not merely wasteful: `prefill` never resets the KDA state for its `pos0`
(`src/ling/ling_model.cu:4608` - it only advances it by the `n` tokens it is handed, `kv_conv_advance` at
:4614), and the engine's contract is that the caller stands the state at `pos0` first - solo does exactly
that: `cur_pos = reused` at :2106 and the matching prefill at :2113, clean reads preceded by
`model.reset()` (:2055, and `reset()` zeroes every KDA `state`/`conv_state` at :2487-2498), restored reads
preceded by `restore_kda_snapshot` (:2037). The multi admit does the same preparation
(`restore_kda_snapshot` at :1709; live reuse means the bound slot's state is already at its `cv.tokens`
length), and then re-feeds `ids[0 .. reused)` through it: the delta-rule state ends as
f(prefix + prompt) instead of f(prompt). The MLA rows are re-written with identical tokens (harmless), but
the answer samples off the wrong state; and `finish_act` -> `push_snap(cv.tokens, ...)` (:1301) stores that
state against the correct token list, so a later restore of the snapshot inherits the corruption. Every
path that admits with `reused > 0` takes it: the F1 live-slot reuse (:1703), the shared restore points
(:1727 - disk restore dirs are ON by default, :2689), and a `PAUSE <rid> keep` conversation standing at its
keep point being re-bound (:1329 -> next admit's :1700). A fresh conversation (`reused == 0`) is correct.
With the feature off nothing changes: the solo loop keeps its own `cur_pos = reused` (:2106) and `--parallel
1` never enters the block (:1194).

Visible companion symptom on the same path: the PP progress computes
`tot_new = done_abs - a.reused` at :1402 with `done_abs = a.cur_pos + done_rel` starting at 0, so while
`done_rel < reused` the `size_t` difference wraps and the line's rate and `new_read=` fields print garbage.

Fix: set `a.cur_pos = a.reused;` in `admit` right after the base is decided (before the cut grid at :1774) -
which is also what :1386 (`while (a.cut_i < ... && a.cuts[cut_i] <= a.cur_pos)`) and the `seg_n <= 0` guard
at :1390 are written to expect. This is CPU-invisible by construction (the loop needs the model) and the
card script as written would not catch it either - section 10 checks `reused > 0` and the no-set-aside line,
section 6 greps `reused>0` on the resumed read, and the parity check (section 3) uses fresh prompts where
`reused == 0`; none compares a *reused* turn's answer against the same chat run solo. See the manager list.

History note: this predates the fix round (`a.cur_pos` was never assigned in f1d5c0d81 either) and the
previous review of this same range missed it; F1 hid it from nobody, since the restore-point reuse at
:1727 already reached it.

### RF2 (low) - `rid_known_locked` matches the rid token by substring
`src/ling/ling_main.cu:648-651`: the still-unread-`q` half of F2's existence test is
`l.find(" rid=" + std::to_string(rid))`, and `" rid=5"` is a substring of a queued `" rid=50"`. A late
`STOP 5` (request 5 already released) therefore survives in `stop_rids` while a GEN with `rid=50` happens
to sit unread in the reader's queue - the exact dead-name retention F2 set out to end (benign beyond that:
the server's rids never repeat - `serve/server.py` `itertools.count` carried across restarts, :1687/:2059 -
so a stale name can arm nothing). The parse in `rid_of_line` (:1801-1806) is position-based and fine. Cheap
fix: after the find, require the next character to be a non-digit (line end or space).

### RF3 (note, accepted) - the documented stop-loss window
The F2 race it documents (:627-630, FIX-REPORT F2) is real as described: a GEN line popped at :1886 /
:1933 (`next_now`/`next`, :765-785) is only marked pending at :1868-1869, and `unmark_pending` runs after
the admit's arm (:1873, :1926) - a `STOP <rid>` landing inside those few instructions is dropped like an
unhonoured stop, which `serve/server.py:2701`'s bounded drain absorbs. Fine as taken; naming it here so
the window's existence is not mistaken for an oversight.

### RF4 (note) - the GPU TUs could not be compile-checked here either
`command -v nvcc hipcc` is empty in this session (rc=1), as in both previous rounds: the CUDA compiles of
`ling_main.cu` / `ling_model.cu` remain the manager's gate (REPORT item 1). What CPU *did* cover here: the
CI `c++ -std=c++20 ... -Werror -pthread -Isrc/ling -Isrc/ds4` line (`.github/workflows/tests.yml:66`)
compiles `ling_conv_pick.hpp` and `ling_elastic.hpp` through the unit test and passes; `serve/` and `tools/`
modules below are green; `serve/test_new_engines_ui.py`'s `deepest_prefix_snap == 4` source pin matches the
current file (:1322, :1705, :2030, :2182).

## The previous round's findings - all verified worked

- **F1 - fixed** (`246ced555`): the pick is the pure `ling::pick::pick_conv` (`src/ling/ling_conv_pick.hpp:37-54`:
  deepest strict prefix with pictures agreeing - `ling_restore.hpp`'s rule - ties to the first slot; else
  empty; else LRU; all-busy -1), and `admit` gates the set-aside on `!pk.reuse`
  (`src/ling/ling_main.cu:1663-1677`), so the reuse test at :1700-1703 sees the tokens. The pass-1
  prefix test, the strictness (`size >= ids.size()` excluded) and the tie rule all match solo's
  `can_reuse_live` (:2023-2026). RF1 above is the bug that then *does* happen on this path.
- **F8 - fixed**: `test_conv_pick_rule` pins the whole table (all-busy, deepest-wins-as-reuse, tie, whole
  prompt, pictures split, prefix-beats-LRU, empty-beats-full, LRU-skipping-busy); run here, PASS.
- **F2 - fixed** (`ca47aed02`): `pending_rids` + the `q` scan make the reader's existence question three-part
  (`:631-653`), the reader drops a line naming nobody (`:715-733`) and still writes no output; the
  arm-then-check sequence at `in.arm` (:632-635) + `:1691-1694` is race-free (reader pushes to the lists and
  arms under one lock acquisition; either order arms the cut). `forget` (:666-671) precedes `erase_done`
  (:1788-1797) and the reader dereferences cut pointers only under the mutex, so no stale-Act write is
  possible. Remaining nits: RF2 and RF3.
- **F3 - fixed** (`0c490c765`): `quit_seen`/`closing()` drains `waiting` through `refuse_queued` at
  :1892-1900 (:1811-1837), the ERR+DONE pair matches `refuse`'s field-for-field, bad-syntax and rid-less
  lines get the same answers admit gives, pending marks are released (:1833-1834); a post-QUIT GEN is
  admitted-cut via `stop_all` and writes its own DONE (:1693 reads `stop_all` through `stopped`).
- **F4 - fixed** (`48789f398`): `model.set_images(std::move(mimgs))` is now unconditional at :1770 (after
  the vision-failure early return), empty included, mirroring solo's :2087; the `q.start >= reused` filter
  (:1741) matches solo's (:2066), and `restore_kda_snapshot` clearing `images_` makes the order safe.
- **F5 - fixed** (`fa643f34c`): `--parallel` without `--serve` is refused before anything loads
  (:2663-2670, rc 2 + usage); the usage line (:2508) already said serve-only.
- **F6 - fixed** (`386fb7b4f`): `closing()` (:760-763) and the `next()` wake predicate (:768) end an idle
  multi loop on a bare STOP, the busy loop takes the same drain+break shape as QUIT (:1892-1900), solo
  never sets `multi`/`stop_all`. Checked the server side: the bare writer (`serve/server.py:2751`, called
  from the restart path :4269 and shutdown :11609) is always followed by `close()`/`restart()`, which
  tolerate an engine that has already exited (`OSError` guards, `poll` loop, `restart()` kills the dead pid);
  no request-serving path writes the bare form while a multi engine keeps serving.
- **F7 - unchanged environment**: see RF4. The extracted-`ServeLines` smoke (`scratch/serve_lines.inc`) does
  not cover the loop's lambdas either; the loop body is line-checked here as the only remaining review.

## Checks that came out clean (this round, current HEAD)

- **Feature off unchanged.** `Options::parallel` defaults 1 (`src/ling/ling_model.hpp:106-108`); `conv_init`
  returns at once (`src/ling/ling_model.cu:2523-2524`); `conv_bind` is a no-op below two conversations
  (:2567-2568); `reserve_span_multi(..., 1)` is pinned equal to `reserve_span` (`test_elastic_kv_reservation_per_conversation`,
  re-run here); `kv_backed` is a one-entry vector indexed by `bound_conv_ == 0`, `kv_back_gpu`/`kv_unback_gpu`
  filter on `rg.conv == bound_conv_` (:403, :470) and every solo region is conv 0; graphs are `gsets[0]`
  (one set assigned for solo, `ling_model.cu` Model ctor); `kv_rpc`/`el_tmp` are inert at n_conv 1. The
  reader's solo branch is byte-identical to 9032fa041 (Stop/Pause stores, no lists); `next()` only gains
  `!(multi && stop_all)`, which solo never triggers; the multi block sits behind `if (nconv > 1)` (:1194)
  and returns. The one deliberate OFF-path output change is `new_read=`/`read_ms=` on the two solo PP lines
  (:2122, :2217) - plan step 4 - behind unchanged positional fields, source-pinned by
  `serve/test_server.py` `MayaOwnReadFields` (217 OK here).
- **Locks.** One non-reentrant `std::mutex` (`ling_main.cu:604`); every multi accessor is a leaf
  (`arm/mark_pending/unmark_pending/rid_known_locked/stopped/paused/forget/stop_all_and_arm/closing/next/next_now`
  :632-785); the only lock-assuming helper is private, `arm_cut_locked` (:681-688), called only from reader
  scopes already holding the lock; nothing acquires the mutex twice.
- **Threads / stdout.** The reader thread (:701-754) performs no output; every T/PP/DONE/ERR/STAT printf and
  fflush is on the loop thread, one line at a time - a request's lines cannot interleave with another's.
- **The wire.** `multi=` parse, `GEN rid=`, `<rid>`-tagged lines, per-rid STOP/PAUSE against
  `serve/server.py` (:1725, :1925-1959, :2575+, :2628, :2660-2680, :2694-2717, :2736-2758) - as mapped by
  the previous round and re-checked at the fix sites; `serve/test_multi` (15), `serve/test_fair` (14),
  `serve.test_lost_read` (3) pass. DONE's ten post-rid fields match `_parse_done`; the cancel pair printed by
  refuse/quit paths keeps the same shape.
- **Per-conversation model state.** `conv_bind` parks/picks rope level+delta, `conv_hi_`/`conv_mrope_`, the
  drafter's `mtp_tokens_`/`mtp_done_`/prompt-hidden ring/pictures by move, repoints KDA buffers, MLA rows at
  `el_kv + s * kv_rpc` and the drafter pair at `kv_drafter_reg + s * kv_rpc` (spans concatenate in
  conversation order, pinned by the elastic unit test), re-applies the rope level after a stream sync; the
  hidden ring needs no cursor (it is indexed by `pos % kRing`, `ling_model.cu:6096`). The three refusals
  (no elastic KV, `--tp`, layer split) run before any allocation.
- **Planner / setup / page.** `max_parallel` bounds the caches to a third of the single plan's pool budget
  with a 0.5 GiB floor, 1 off the one-GPU shape (`tools/ling_fit.py`); `ling_parallel` is called with the
  same effective inputs from `set_up_ling` and `write_config_ling`, and only `--serve` configs get the flag;
  the page mirrors the ik2 rule and refuses >1 across GPUs. `tools.test_ling_fit` (13) /
  `tools.test_setup_ling` (35) pass.
- **Generated file.** `serve/server.py`, `engines/qfn/serve/server.py` and `serve/qfn_engine.py` are not in
  the range at all; re-running the generator (its only input,
  `tools/saguaro/extract_qfn_engine.py:10`) inside a scratch tree reproduced `serve/qfn_engine.py` with a
  zero-line diff - nothing hand-edited, no re-extract owed.
- **Paths and secrets.** Out-of-tree paths in the diff are only prose (PLAN-l9.md's worktree names, the
  restored `ref/` report, the card script's own temp folder); `--api-key` appears only as a known-flag name
  (`tools/test_ling_fit.py`). No key material.
- **Card script** (never run here): `bash -n` clean; the bash >= 4.4 gate and the removed no-op grep are
  in; section 10 does the live-slot-reuse check F1 asked for (but see RF1 for what it must additionally
  compare).

## CPU runs done here (one module at a time, no GPU, no server started)

| run | result |
|---|---|
| `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp` (the CI line) + `scratch/ling_unit_test` | **ALL ling_unit_test PASSED** (incl. `test_conv_pick_rule`, `test_elastic_kv_reservation_per_conversation`) |
| `tools.test_ling_fit` | **13 OK** |
| `tools.test_setup_ling` | **35 OK** |
| `serve.test_priority` | **101 OK** |
| `serve.test_server` | **217 OK** |
| `serve.test_multi` | **OK** |
| `serve.test_fair` | **14 OK** |
| `serve.test_lost_read` | **3 OK** |
| `py_compile` of the seven touched Python files | clean |
| generator re-run in a scratch tree | `serve/qfn_engine.py` byte-identical |
| `bash -n scratch/card-test-l9-ling-parallel.sh` | clean |

Not run here: `nvcc`/`hipcc` (absent - RF4), and the plan-step-9-external modules the previous round ran
(`tools.test_maya_parallel`, `serve.test_models`, `serve.test_new_engines_ui`, the four doc tests) - their
inputs are unchanged since that run; only the plan's list was run this round.

## GPU tests left to the manager (nothing here touched a card)

1. The REPORT's list stands in full: CUDA build + HIP build + full `ctest` (RF4: this box could not
   compile any CUDA TU, `ling_main.cu`/`ling_model.cu` included); `scratch/card-test-l9-ling-parallel.sh`
   sections 1-10; the through-the-server pass (setup answers-at-once line, two concurrent POSTs, monitor
   figures, PAUSE fair slices, watchdog); the memory shapes; the YaRN / pictures / STOP-mid-round edges.
2. For RF1 (blocking until fixed, then as the fix's check): one `--parallel 2` session, no restore dir -
   ask chat A a question, let it answer, then send its own next turn (prompt + its answer + suffix) and
   compare the *answer text* against the same two-turn chat run solo (`--parallel` absent). With the bug
   both turns answer but the reused turn's text diverges (KDA double-feed); after the fix it must match at
   `temperature 0`, `reused > 0`, and the reused read's PP lines must show `new_read` starting near 0, never
   a wrapped huge value.
3. The fix round's six card watches (FIX-REPORT "Left to the manager" 2): bare-STOP exit rc 0, QUIT-with-queue
   three DONEs, late `STOP 999` inertness, pictures-then-text on one conversation, one-shot `--parallel 2`
   refusal, SIGINT rc - plus RF2's `STOP 5`-while-`rid=50`-queued retention if the token-match nit is taken.

## Files this review read or wrote

Read: the range's diff, PLAN-l9-ling-parallel.md / PLAN-l9.md / REPORT-l9-ling-parallel.md / FIX-REPORT.md,
the previous REVIEW-RESULT.md (at 8429fb4b5), the changed sources, tests and docs, `serve/server.py`'s
multi path, the generator, the card script (never run). Written: this file (overwriting the previous
review, the house way for this file). Scratch (untracked): `scratch/ling_unit_test`,
`scratch/unit_run.log`, `scratch/review_model.diff`, `scratch/review_wire.diff`, `scratch/review_tests.diff`,
`scratch/review_py.diff`, `scratch/gentree/**` (the generator reproduction). No other file changed or
committed, no GPU touched, no path outside the worktree read or written.
