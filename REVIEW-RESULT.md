# REVIEW-RESULT.md - L9 (maya-ling `--parallel`) reviewed against PLAN-l9-ling-parallel.md / PLAN-l9.md / REPORT-l9-ling-parallel.md

Range: `git diff 9032fa041ab95c275affe33ec9bb2142b52f870b..HEAD` (23 files, +2621/-135) - the L9 feature
commits **and** both fix rounds the two earlier reviews of this range asked for (the F1-F8 round at
`246ced555`..`386fb7b4f`, the RF1-RF2 round at `c1ae221a1`/`3c09608a4`). This document replaces the
round-two `REVIEW-RESULT.md` as the current review; it re-verifies both rounds' fixes against the live
code and looks for anything they missed. CPU only - no CUDA/HIP TU was compiled (no `nvcc`/`hipcc` here,
`command -v` rc=1, as in both prior rounds: RF4 stands) and no GPU was touched.

## Verdict: MERGE-WITH-NITS

Both blocking bugs that the two earlier reviews found in the same `admit` path are now fixed and the
conversation-pick rule is pinned by a unit test, so the headline reuse case is correct; the CPU suite the
plan names is green here (13/35/101/217/15/14/3 OK + the CI `ling_unit_test`), the feature-off path is
byte-identical to `9032fa041` apart from the plan-mandated `new_read=`/`read_ms=` on the solo PP lines,
`serve/qfn_engine.py` re-generates byte-identical from the untouched `engines/qfn/serve/server.py`, and the
diff carries no path outside the repo and no key material. I found no new functional bug. The merge is
gated on the manager's two things this box cannot do - the CUDA/HIP compile (the coder ran `nvcc` 13.1;
this box has no compiler for the `.cu` TUs) and the reused-turn answer-parity card check - plus three low
notes below.

## Findings (this pass)

### N1 (low, cosmetic, latent) - a bare `PAUSE` leaves `pause_all` stuck for the engine's life
`src/ling/ling_main.cu:737` - in the reader's multi Pause branch a bare `PAUSE` (rid 0) sets `pause_all =
true; pause_all_keep = hit.keep` and `arm_cut_locked(0)` arms every live cut. Nothing ever clears
`pause_all`: `forget()` (`:672-677`) only drops the per-rid lists, and unlike a bare `STOP` (whose `stop_all`
ends the engine via `closing()` at `:766-768` / the loop's close shape at `:1904-1912`), a bare `PAUSE`
leaves the loop running with `pause_all` permanently set. Every later `in.paused(rid, ...)` then short-circuits
true at `:666` (`if (pause_all) { ... return true; }`), so `finish_act`'s stderr note (`:1311-1314`) and
`cancel_read`'s two stderr notes (`:1350-1356`) print "ling pause: ..." for requests that were only **STOP**ped.

Impact is confined to stderr: the kept-vs-clean decision in `cancel_read` keys off
`deepest_prefix_snap` (`:1328`), **not** `in.paused`, exactly as solo's read-cancel does (`:2194`), and a cut
answer's conversation is kept for STOP and PAUSE alike in both paths (`finish_act` `:1300-1318` vs solo
`:2485-2502`) - so the wire output (T/PP/DONE) and the conversation state are unaffected. Solo is not
exposed: its loop resets `in.pause`/`in.pause_keep` at the top of every request (`:1979-1982`); the multi
loop has no such reset because it drives the keep through per-rid maps instead.

Reachability: `serve/server.py`'s `pause()` (`serve/server.py:2736-2749`) writes `PAUSE <rid>` while the
request's thread-local `rid` is set (`:2583`, cleared `:2722`) and only writes the bare form when that rid is
None - which does not happen mid-generation - so a served `--parallel` Ling never receives a bare PAUSE. It
is therefore latent (manual/third-party writer, or the manager feeding one by hand). Cheap fix: clear
`pause_all`/`pause_all_keep` when the armed requests are done, or have the loop stop trusting a `pause_all`
that predates the current request; do not widen `stop_all`'s handling (RF3's accepted window).

### N2 (nit, coverage) - the loop-body rid logic has no committed CPU test
`ling::wire::classify_control_line` (the rid control forms), `ling::pick::pick_conv` and
`ling::elastic::reserve_span_multi` are all pinned by `tests/ling_unit_test.cpp`
(`test_serve_wire_control_lines`, `test_conv_pick_rule`, `test_elastic_kv_reservation_per_conversation`,
run here, PASS). The rid *existence* question the reader asks - `ServeLines::rid_known_locked`
(`src/ling/ling_main.cu:644-658`, whose token-boundary RF2 fix at `:653-656` reads correct), `rid_of_line`
(`:1813-1818`) and the pending/forget sequence (`:1881-1885`, `:1933-1938`) - live inside the `.cu` TU the
CPU unit test does not compile, so they are exercised only by the throwaway `scratch/` smoke the fix round
described (untracked, not in any build). Same class as the prior RF4 note. The behaviour is simple and reads
correct; a host-testable extract (as `ling_serve_wire.hpp`/`ling_conv_pick.hpp` already are) would close it.

### N3 (note, environment) - the CUDA TUs are not compile-checkable on this box
`command -v nvcc hipcc` is empty (rc=1), as in both prior rounds. `src/ling/ling_main.cu` and
`src/ling/ling_model.cu` are therefore reviewed by reading only; the `nvcc -c` compiles the REPORT lists are
unverified here and stay the manager's hard gate. What CPU *did* cover: the CI
`c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4` line
(`.github/workflows/tests.yml:66`) compiles `ling_conv_pick.hpp`, `ling_elastic.hpp`, `ling_serve_wire.hpp`
through the unit test and passes; the eight `serve/`/`tools/` modules below are green.

## The two earlier reviews' findings - re-verified worked against the live code

- **RF1 (the prior round's blocking bug) - FIXED** (`c1ae221a1`). `admit` now sets `a.cur_pos = a.reused`
  at `src/ling/ling_main.cu:1746`, placed after the base is decided on every branch (live reuse
  `:1709`, restore point `:1733`, clean `:1738`) and before the cut grid is built against
  `reused0 = a.reused` (`:1786-1797`). `read_turn` (`:1389-1466`) is the only reader of `a.cur_pos`, first
  called from the loop at `:1926` long after `admit` returned, so it is never read before it is set: the
  first `model.prefill(a.r.ids.data() + a.cur_pos, seg_n, (int) a.cur_pos, ...)` at `:1402-1403` starts at
  the reused base, pos0 = reused, standing the KDA state where the live reuse/restore/`reset()` left it -
  solo's contract (`cur_pos = reused` at `:2118`, prefill `:2125`). An act that fails before
  `read_turn` (restore/vision fault) is released via `release_conv` (`:1720/1730/1773`) and never read, so
  no path reads a stale `cur_pos`. The companion PP symptom is gone with it: `done_abs = a.cur_pos +
  done_rel` (`:1407`) starts at `reused`, so `tot_new = done_abs - a.reused` (`:1408`) cannot wrap while
  `done_rel < reused`. With the feature off: `reused == 0` gives `cur_pos == 0` (the old behaviour) and
  `--parallel 1` never enters the block (`:1200`).
- **F1 / F8 - still fixed.** The pick is the pure `ling::pick::pick_conv`
  (`src/ling/ling_conv_pick.hpp:37-54`: deepest strict prefix with pictures agreeing, else empty, else LRU,
  all-busy -1) and `admit` gates the set-aside on `!pk.reuse` (`src/ling/ling_main.cu:1676-1683`), so the
  live-reuse test at `:1706-1708` sees a pass-1 slot's tokens. `std::equal(cv.tokens, r.ids.begin())` is
  in-bounds because pass 1 skips `size >= ids.size()` (`ling_conv_pick.hpp:43`). `test_conv_pick_rule`
  pins the whole table; run here, PASS.
- **RF2 - FIXED** (`3c09608a4`). `rid_known_locked` (`:644-658`) now matches `" rid=<n>"` only when the next
  character is a non-digit or the line end (`:653-656`), so ` rid=5` no longer answers for a queued ` rid=50`;
  the scan keeps looking at later occurrences otherwise. The `q` it walks holds only non-control lines
  (control words are consumed by the reader at `:720-750`, never pushed), and it is read under the same `mu`
  the loop pops `q` under - no race.
- **F2 - still fixed.** Three-part existence (`cut_flags` / `pending_rids` / the `q` scan), late names
  dropped where they land (`:727`, `:738`), `pending_rids` marked on queue-entry (`:1881`) and unmarked
  after the admit's arm (`:1885`, `:1938`); reader writes no output.
- **F3 - still fixed.** `refuse_queued`/`drain_waiting_refused` (`:1823-1849`) answer every queued GEN with
  the ERR+DONE-cancel pair `refuse` gives at the top of the loop under `quit_seen || closing()`
  (`:1904-1912`); a post-QUIT GEN is admitted-cut (`:1699` reads `stop_all`) and writes its own DONE.
- **F4 - still fixed.** `model.set_images(std::move(mimgs))` is unconditional at `:1782` after the vision
  early-return, `q.start >= a.reused` filter at `:1753`, mirroring solo's `:2099`.
- **F5 - still fixed.** `--parallel` without `--serve` refused before any load (`:2672-2680`); the usage line
  `:2520` already calls it serve-only.
- **F6 - still fixed.** `closing()` (`:766-768`) + `next()`'s extra predicate (`:774`) + the busy loop's
  drain+break (`:1904-1912`) end an idle or busy multi loop on a bare STOP; solo never sets `multi`/`stop_all`
  (the reader's solo branch stays `stop.store(true)` at `:730`).

## Checks that came out clean (this round, current HEAD)

- **Feature off byte-identical.** `conv_count()` returns 1 for `parallel <= 1` (`src/ling/ling_model.hpp:221`);
  `conv_init` returns at once (`src/ling/ling_model.cu:2523-2524`); `conv_bind` returns for
  `convs_.size() < 2` (`:277`); solo builds `gsets`/`convs_`/`kv_backed` as one-entry sets
  (`src/ling/ling_model.cu:186-189`, `:378`) so index 0 is today's field; every `kv_backed`/graph
  reference is now vector- or `GraphSet`-indexed (grep: no bare `gp.kv_backed`/`gp.graph_exec`/
  `gp.graph_ready` left); the reader's solo branch and `next()` match `9032fa041` apart from
  `!(multi && stop_all)`; the multi block sits behind `if (nconv > 1)` (`:1200`) and `return rc` (`:1949`).
  The one deliberate OFF-path output change is `new_read=`/`read_ms=` appended to the two solo PP lines
  (`:2129`, `:2229`) - plan step 4, behind unchanged positional fields, pinned by
  `serve/test_server.py` `MayaOwnReadFields` (217 OK here).
- **Locks.** One non-reentrant `std::mutex` (`src/ling/ling_main.cu:605`); the only lock-assuming helper is
  the private `arm_cut_locked` (`:687-694`), called only from the reader's `std::lock_guard` scopes
  (`:722`, `:736`) already holding `mu`; `rid_known_locked` (`:644`) likewise runs only under that lock. No
  method acquires `mu` twice; `arm/mark_pending/unmark_pending/stopped/paused/forget/stop_all_and_arm/
  closing/next/next_now` are each a single `lock_guard` leaf called from the loop thread.
- **cut_flags lifetime.** `in.arm(r.rid, &a.cut)` (`:1696`) stores the address of a `std::unique_ptr<Act>`'s
  member (stable across `acts` vector moves); `release_conv` -> `forget` erases the entry (`:1297`, `:676`)
  under the lock before `erase_done` ever destroys the Act, and the reader dereferences a cut pointer only
  inside a `lock_guard` (`stop_all_and_arm` `:683`, `arm_cut_locked` `:689/693`), so no dangling read.
- **Threads / stdout.** The reader thread (`:708-759`) performs no `printf`/`fflush`; every T/PP/DONE/ERR/
  STAT print is on the loop thread, so one request's lines cannot interleave with another's. The multi loop
  runs one act at a time (interleaved, not kernel-batched - REPORT open question), so the shared
  `h_logits`/`h_wlogits` and the device logits buffer are never consumed across a `conv_bind` switch
  (the final read piece samples under the same bind it prefilled, `:1464`/`:1386`).
- **The wire.** READY built `READY <ctx> stop pause[ multi=<n>][ keepread]` (`:1110-1115`); solo's string
  matches `9032fa041` exactly. `GEN rid=` parse (`:196-197` in `parse_serve_gen`), `<rid>`-tagged T/PP/DONE/
  ERR, multi DONE = solo's 10 post-`rid` fields (`:1308-1309`) and every cancel/refuse DONE keeps the same
  11-token shape. `serve/test_multi` (15), `serve/test_fair` (14), `serve.test_lost_read` (3) pass.
- **Per-conversation model state.** `conv_bind` (`src/ling/ling_model.cu:276-330`) parks/picks rope
  level+delta, `conv_hi_`/`conv_mrope_`, the drafter's `mtp_*` and prompt-hidden ring and the pictures by
  move, repoints the KDA state/conv_state (`state_c[s]`/`conv_state_c[s]`), the MLA rows at `el_kv +
  s * kv_rpc` and the drafter pair at `kv_drafter_reg + s * kv_rpc` (both equal `base(s) + ...` because the
  spans concatenate in conversation order - pinned by `test_elastic_kv_reservation_per_conversation`),
  then re-applies the rope level after a stream sync. `kv_reserve_gpu` (`:344-378`) computes
  `ElasticRegion.conv = kv_reg.size() / kv_rpc` correctly across conversations; backing
  (`kv_back_gpu`/`kv_unback_gpu` `:388-483`) and the advance/restore roll-back (`:650`, `:6465`) index
  `kv_backed[bound_conv_]` and filter `rg.conv == bound_conv_`. The three refusals (`--parallel` >1 without
  elastic KV / with `--tp` / over a layer split) run at load before allocation (`src/ling/ling_model.cu:171-181`).
- **Planner / setup / page.** `max_parallel` bounds the caches to a third of the single plan's pool budget
  with a 0.5 GiB floor, 1 off the one-GPU shape (`tools/ling_fit.py:93-112`); its `room` derives from
  `per_gpu[0].free_before_pool_gib` (`tools/ling_fit.py:204`/`224`) which does **not** depend on the experts
  size, so `ling_parallel`'s two call sites - `set_up_ling` passes `gguf_gib` (`saguaro.py:10734`),
  `write_config_ling` passes none (`saguaro.py:10613-10615`) - compute the same `room` and cannot disagree.
  `serve/models.py` `apply` refuses `parallel > 1` across GPUs (`serve/models.py:60-63`) mirroring the
  engine's refusal; `ling` left `ONE_AT_A_TIME` and `LING_KEYS` grew `parallel`.
- **Generated file.** `serve/server.py`, `engines/qfn/serve/server.py` and `serve/qfn_engine.py` are not in
  the range at all; re-running the generator (`tools/saguaro/extract_qfn_engine.py`) in a scratch copy-tree
  reproduced `serve/qfn_engine.py` with a zero-line diff (153 definitions, `diff` empty). Nothing
  hand-edited, no re-extract owed.
- **Paths and secrets.** Out-of-tree strings in the diff are only prose (PLAN-l9.md / the restored `ref/`
  report naming off-limits worktrees, the round-two FIX-REPORT). `--api-key`/`api_key` appears only as a
  known flag name (`saguaro.py`, `serve/models.py`). The card script's `RD=$(mktemp -d /tmp/...)` and
  `$MODEL`/`EXE` (relative `build/saguaro-ling`) are the manager's own scratch on their card - never run
  here; `bash -n` clean.

## CPU runs done here (one module at a time, no GPU, no server started)

| run | result |
|---|---|
| CI `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp` + run | **ALL ling_unit_test PASSED** (incl. `test_serve_wire_control_lines`, `test_conv_pick_rule`, `test_elastic_kv_reservation_per_conversation`) |
| `tools/test_ling_fit.py` | **13 OK** |
| `tools/test_setup_ling.py` | **35 OK** |
| `python -m unittest serve.test_priority` | **101 OK** (~2 min - priority idle/grace timers; direct `python serve/test_priority.py` is not the entrypoint the module's docstring names) |
| `python -m unittest serve.test_server` | **217 OK** (incl. `MayaOwnReadFields`) |
| `python -m unittest serve.test_multi` | **15 OK** |
| `python -m unittest serve.test_fair` | **14 OK** |
| `python -m unittest serve.test_lost_read` | **3 OK** |
| `py_compile` of `saguaro.py serve/models.py tools/ling_fit.py serve/server.py serve/qfn_engine.py engines/qfn/serve/server.py` | clean |
| generator re-run in a scratch copy-tree | `serve/qfn_engine.py` byte-identical |
| `bash -n scratch/card-test-l9-ling-parallel.sh` | clean |

Not run here: `nvcc`/`hipcc` (absent - N3), and the plan-step-9-external modules the earlier rounds ran
(`tools.test_maya_parallel`, `serve.test_models`, `serve.test_new_engines_ui`, the four doc tests) - not on
PLAN-l9.md step 9's list, inputs unchanged since those rounds.

## GPU work left to the manager (nothing here touched a card)

1. The REPORT's list stands: CUDA build + HIP build + full `ctest` - **this is the merge gate for
   `ling_main.cu` / `ling_model.cu`** (N3: no compiler here for the `.cu` TUs).
2. `scratch/card-test-l9-ling-parallel.sh` sections 1-11 - in particular **section 11 (RF1's check)**: one
   `--parallel 2` session, no restore dir, a chat's own next turn answered at `temperature 0` must equal the
   same two-turn chat read solo, `reused > 0`, and every reused-read PP line must satisfy
   `new_read = done_abs - reused` with `done_abs >= reused` (a wrapped ~2^64 `new_read` would mean RF1
   regressed); section 6's `PAUSE <rid> keep` resumed read reporting `reused>0`; the three refusals; QUIT
   draining every DONE. Plus the fix round's six watches (bare-STOP exit rc 0, QUIT-with-queue DONEs, late
   `STOP 999` inertness, pictures-then-text on one conversation, one-shot `--parallel 2` refusal, SIGINT rc).
3. Through the server: `--setup --model ling-3.2-air --parallel 2` (the gate's answers-at-once line + the
   flag in the config), two concurrent chats, the monitor's parallel figure, fair-slice `PAUSE <rid>` cutting
   reads, `new_read=` driving the read-rate rows, no watchdog false positives, no `END`/exit-3.
4. The edge paths no CPU test reaches: YaRN crossing `ctx_train` with two conversations (per-conversation
   re-rotation on bind), `SAGUARO_LING_READ_PIECE` tuned small, a STOP landing mid-drafter-round, 8
   conversations and the elastic give-way under an over-committed grow (the RouteError ERR failing only its
   request), and RF1's KDA-continuation parity being measured (not just `reused>0`).
5. For N1, if the manager wants it exercised: send a bare `PAUSE` (not `PAUSE <rid>`) to a `--parallel 2`
   engine, then a normal `STOP <other-rid>` - observe the spurious "ling pause:" stderr line; confirm the
   wire lines are unaffected; optional trivial clear (see N1).

## Files this review read or wrote

Read: the range's diff, PLAN-l9-ling-parallel.md / PLAN-l9.md / REPORT-l9-ling-parallel.md / FIX-REPORT.md /
ref/REPORT-a2-parity-127.md, the previous REVIEW-RESULT.md, the changed sources/tests/docs,
`src/ling/{ling_main.cu,ling_model.cu,ling_model.hpp,ling_serve_wire.hpp,ling_elastic.hpp,ling_conv_pick.hpp}`,
`tests/ling_unit_test.cpp`, `serve/{server.py,models.py}`, `tools/ling_fit.py`, `saguaro.py`, the generator,
the card script (never run). Written: this file (overwriting the round-two review, the house way). Scratch
(untracked, under `./scratch/`): `review_*.diff`, `ling_unit_test`, `gentree/**` (the generator
reproduction), `unit_run.log`. No other tracked file changed or committed, no GPU touched, no path outside
the worktree read or written.
