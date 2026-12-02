# REVIEW-RESULT.md - L9 (maya-ling `--parallel`) reviewed against PLAN-l9-ling-parallel.md / PLAN-l9.md / REPORT-l9-ling-parallel.md

Range: `git diff 9032fa041ab95c275affe33ec9bb2142b52f870b..HEAD` (8 commits, 20 files, +1994/-134).

## Verdict: FIX-FIRST

One bug (F1) makes the headline behaviour of the plan - "a GEN binds the idle conversation whose state its
prompt reuses the most" (PLAN-l9.md step 5) - never happen, and prints a false log line while doing it. It is a
three-line fix, is confined to `--parallel > 1` (nothing with the feature off is touched), and does not corrupt
state: the request still answers, only its reuse is lost. Everything else below is a nit that can ride along or
follow. Nothing in the diff touches another repo, a secret, or `serve/qfn_engine.py`.

## Findings

### F1 (high) - the conversation pick is thrown away: per-conversation live reuse is dead
`src/ling/ling_main.cu:1569-1581` - `pick_conv`'s first pass returns the idle conversation whose `tokens` are the
longest prefix of the new prompt (that is the whole point of the per-conversation spans, and the comment at
:1570-1571 says the *caller* only sets aside the conversation picked as LRU). `admit` then runs, at
`src/ling/ling_main.cu:1632`, an unconditional guard for that set-aside:

```cpp
if (cv.rid < 0 && !cv.tokens.empty()) {   // :1632  fires for the prefix match too
```

A slot returned by pass 1 is by construction idle (`cv.rid < 0`) and non-empty, so the guard clears
`cv.tokens`/`cv.pics` (:1637-1638) and the reuse test at :1662-1665 (`a.reused = cv.tokens.size()`) can never be
taken. Consequences with `--parallel N`:

* a chat's next turn that lands back on its own conversation re-reads its prompt from scratch (from a restore
  point at best; with `max_snaps == 0` and no `--restore-dir`, from zero, after `model.reset()` at :1693);
* `DONE <rid>`'s `reused` field and the PP `reused` column report 0 in exactly the case they exist for;
* every admit onto a non-empty conversation logs `ling parallel: conversation S (request -1's, ...)`
  (`src/ling/ling_main.cu:1635-1636` - `cv.rid` is always -1 here, since `pick_conv` only ever returns idle
  slots: the line names a request that does not exist, and during the manager's card pass it will read as if the
  engine threw a live conversation away).

Fix: make the set-aside depend on *why* the slot was picked, e.g. have `pick_conv` return the pass it chose
(`-pick-1` for a prefix match, or a `bool reused` out-parameter) and gate :1632 on it; or re-test the prefix
condition (`cv.tokens` is still intact at that point) before clearing. F8 is the test that would have caught it.

### F2 (medium) - `stop_rids` / `pause_rids` entries of a finished request are never dropped
`src/ling/ling_main.cu:689` (`stop_rids.push_back(hit.rid)`) / `:700` (`pause_rids[hit.rid]`), `:637-642`
(`forget` is the only remover, called from `release_conv` at :1246-1250 when a request ends). A `STOP <rid>` /
`PAUSE <rid>` that lands *after* its request was released (`serve/server.py:2695-2700` writes exactly such a
late STOP when a consumer stops early) stays in the lists for the engine's life: a slow unbounded growth, and
`admit`'s check at :1653-1655 would arm the cut of a later request that happens to reuse the rid. Cheap fix:
have the reader drop rid lines it cannot match to a live `cut_flags` entry (it already looks that up in
`arm_cut_locked`, :652-658) instead of queueing them, or expire them in `forget`.

### F3 (medium) - QUIT drops queued requests without their DONE lines
`src/ling/ling_main.cu:1765-1766` (QUIT arms every *live* cut), `:1806` (the loop ends when `acts` is empty).
GEN lines sitting in `waiting` (the queue filled at :1785 when no conversation was free) are never admitted and
never answered, yet `serve/server.py:2694-2717` drains each caller's queue for `DRAIN_S` waiting for that
`DONE <rid>`, and only then says "the engine did not say it had ended". A QUIT should answer every queued line
with the refusal pair it already has (`ERR <rid> ... / DONE <rid> 0 ... cancel`, as `refuse` does at :1606-1611)
before the loop breaks.

### F4 (low) - `set_images` is skipped for plain GENs in the multi loop (solo does not skip)
`src/ling/ling_main.cu:1723-1728` calls `model.set_images(...)` only inside `if (!a.cli_pics.empty())`; solo calls
it for every request (`src/ling/ling_main.cu:1991`), so solo's image list is replaced per turn. A text turn
landing on a conversation whose earlier turn carried pictures therefore keeps those pictures in the bound state
(`src/ling/ling_model.cu:6230-6231`). Harmless today - a stale `im.start` stands below the read position, so its
rows clip out at `src/ling/ling_model.cu:4851-4864`, and the mrope table it triggers (`:4677`) degenerates to the
diagonal positions the same conversation already uses because `rope_delta_ != 0` (`:4711-4718`) - but it is a
path solo does not take. Call `set_images` unconditionally (empty vector when the request has no pictures).

### F5 (low) - `--parallel` is accepted outside `--serve`
`src/ling/ling_main.cu:2516` parses it for every mode; a one-shot run then allocates the extra conversations'
KDA state/conv-history buffers, drafter hidden rings, graph sets and KV spans (`src/ling/ling_model.cu:2523-2556`,
`:343-378`) and uses conversation 0 only. Refuse it (or clamp to 1) when `--serve` is absent; the usage line at
:2412 already says it is a serve option.

### F6 (low) - a bare `STOP` in multi leaves a live-but-deaf engine
`src/ling/ling_main.cu:644-649` sets `stop_all` permanently; every later request is cancelled the moment it is
admitted (:1653-1655), yet the loop keeps serving lines forever. The report lists this as a taken decision (the
server writes bare forms only on stop/restart paths, `serve/server.py`), which is fair for the server, but a
manual or third-party bare STOP now needs a restart. Consider ending the multi loop (rc 0) once every request has
written its DONE after a bare STOP - the same close shape QUIT already has.

### F7 (low) - the report's CUDA compile claims are not reproducible on this box
No `nvcc` in this session's PATH (nor a login shell's), so the four `nvcc` TU compiles the REPORT table claims
could not be re-run here. The coder's artifacts back it (`scratch/ling_model.o`, `scratch/ling_main.o`, 12-02
14:27/14:28, i.e. after the step-3/4-5 commits), and the manager's GPU list item 1 (CUDA build, HIP build, full
ctest) is the real gate. Recorded so nobody reads this review as a compile re-verification.

### F8 (low) - the multi loop's rules are pinned by strings, not by behaviour
The two host-testable rules are properly unit-tested (`tests/ling_unit_test.cpp:916-951` the rid forms,
`:1059-1106` the per-conversation spans, both re-run here), and the Python side pins the built READY/PP strings
(`serve/test_server.py:1657-1663`, `serve/test_new_engines_ui.py:500-505`). But conversation picking, the keep
rule per rid and the QUIT drain live inline in `ling_main.cu` and are only reachable with a card, which is how
F1 survived a green CPU suite. `ling_serve_wire.hpp` is the precedent: move `pick_conv`'s rule (and the
set-aside decision of F1) into a small pure header and pin it in `tests/ling_unit_test.cpp`.

## Checks that came out clean

- **Feature off (`--parallel` absent) unchanged.** `Options::parallel` defaults to 1
  (`src/ling/ling_model.hpp:106-108`); `conv_init` returns at once (`src/ling/ling_model.cu:2523-2524`), `conv_bind`
  never runs and returns at once below two conversations (`:2567-2568`), `reserve_span_multi(..., 1)` is
  byte-identical to `reserve_span` (pinned by `tests/ling_unit_test.cpp:1063-1068`), `kv_backed` is a one-entry
  vector (`src/ling/ling_model.hpp:381`) indexed by `bound_conv_ == 0`, the graphs are `gsets[0]` with the old
  fields, and the multi block is behind `if (nconv > 1)` (`src/ling/ling_main.cu:1152`) which `return`s, so the
  solo loop below is the one that ran before. The READY word is built as a string and prints the same bytes
  (`src/ling/ling_main.cu:1062-1066`), and the solo stderr banner's added `%s` is empty. `ServeLines`' solo branch
  is untouched and still lock-free (`:685-707`). The one deliberate output change on the OFF path is the
  `new_read=` / `read_ms=` pair appended to the two solo PP lines (`:2026-2027`, `:2121-2123`) - that is plan item
  4 (PLAN-l9.md step 4), it rides behind the unchanged positional fields, and `serve/server.py:2120-2136`
  (`_pp_read_fields`) ignores anything without `=`.
- **Locks.** One non-reentrant `std::mutex` in `ServeLines` (`src/ling/ling_main.cu:603`). Every multi field is
  reached under it (`arm/stopped/paused/forget/stop_all_and_arm`, :621-649); the only helper that assumes the lock
  is private and is called exactly twice, both inside a `lock_guard` scope (:687-690, :698-701); no call path
  acquires it twice. `cut_flags` lifetime is safe: `forget(rid)` (:637) removes the `Act::cut` pointer under the
  lock before `erase_done()` (:1749-1758) can free the `Act`.
- **Threads and stdout.** The reader thread (:673-721) does no output at all; every `printf`/`fflush` of T/PP/
  DONE/STAT/ERR is on the loop's own thread, so a request's lines cannot interleave with another's, and each
  line is flushed before the next.
- **The wire matches what the server sends and reads.** `multi=` parse `serve/server.py:1725`; per-request
  routing `serve/server.py:1925-1959` (`T/LP/PP/DONE/ERR <rid>`, STAT handled centrally); multi PP field order
  `serve/server.py:2660-2680` against `src/ling/ling_main.cu:1363-1367`; DONE's ten fields after the rid against
  `_parse_done` (`serve/server.py:2138-2145`) - `d_acc`/`d_off` land in `drafts_accepted`/`drafts_offered` in the
  same order solo prints them (`src/ling/ling_main.cu:2386-2387` vs `:1260-1261`); `GEN ... rid=<id>` sent at
  `serve/server.py:2590`, parsed at `src/ling/ling_main.cu:821-822`. Ling says no `RESUME` line in solo or multi,
  so its PP `reused` field remains the base the server uses - unchanged.
- **Generated file.** `serve/qfn_engine.py`, `serve/server.py` and `engines/qfn/serve/server.py` are not in the
  range at all; the generator's only input is `engines/qfn/serve/server.py`
  (`tools/saguaro/extract_qfn_engine.py:10`), and re-running it into `scratch/qfn_engine.gen.py` reproduces
  `serve/qfn_engine.py` with a zero-line diff - nothing was hand-edited and no re-extract is owed.
- **Per-conversation model state.** `kv_back_gpu`/`kv_unback_gpu` filter by `rg.conv == bound_conv_`
  (`src/ling/ling_model.cu:403`, `:470`) and both index `kv_backed[bound_conv_]` only where `elastic_kv_` is on
  (the vector is sized in `kv_reserve_gpu`, `:378`; the two `kv_backed` reads in `kv_conv_advance` :650 and
  `restore_kda_snapshot` :6465 sit inside `if (elastic_kv_)`). `reset()` (:2487-2516) touches only the bound
  conversation's `state`/`conv_state` and the host-side fields, so setting one conversation aside cannot unback
  another's rows. `conv_bind` parks/picks the rope level, `conv_hi_`, `conv_mrope_`, the drafter's history and
  ring, and the pictures by move, repoints the MLA rows to `el_kv + s * kv_rpc`, and re-applies the rope level
  after a stream sync (:2592-2620); the extra conversations' buffers are sized exactly as the load sizes
  conversation 0's (`:2526-2528` vs `:831-836`, equal because `--parallel` refuses `--tp`, so `tp_h`/`tp_di` are
  the full widths, `:1166-1177`), and `ling_fit.py`'s `KDA_STATE_GIB` matches the same two expressions
  (`tools/ling_fit.py:54`). `--parallel > 1` refuses no-elastic, `--tp` and a layer split before any of it is
  allocated (`src/ling/ling_model.cu:1275-1284`).
- **Planner and setup.** `max_parallel`'s budget is literally `plan()`'s pool budget (`tools/ling_fit.py:313` vs
  `:207`), and it returns 1 off the one-GPU shape or when the trunk does not fit; the page mirrors the ik2 rule
  (bounds 1..8, refuses >1 on a multi-GPU config, `serve/models.py:706-710` vs the ik2 branch at :751-752) - the
  memory bound lives in the setup only, consistent with ik2. `ling_parallel` (`saguaro.py:10519-10537`) is called
  with the same effective inputs from `set_up_ling` (:10734) and `write_config_ling` (:10613-10616):
  `free_before_pool_gib` does not depend on `gguf_gib`/quant (`tools/ling_fit.py:197-204`), so the setup's number
  and the written flag cannot disagree.
- **Docs.** `docs/LING.md:82-89`/`:119-122`, `docs/MODELS.md:39`/`:267-272` and the 1.2.8 CHANGELOG entry match
  the code (one GPU, interleaved not batched, `SAGUARO_LING_READ_PIECE` 4096, the three refusals) and the numbers
  the tests pin (`tools/test_ling_fit.py:188-208`: 8 at 8K/32K, 5 at 131K, 3 f16 / 4 q8 at 262K, 1 on 8 GB at
  131K).
- **Paths and secrets.** The only out-of-tree paths in the diff are prose in `PLAN-l9.md:12-13` and the restored
  `ref/REPORT-a2-parity-127.md:1` naming the worktrees the run was forbidden to read (and did not read); the one
  `/tmp` use is the manager's card script's own temp folder (`scratch/card-test-l9-ling-parallel.sh:21`). No key
  material anywhere (`--api-key` appears only as a known-flag *name*, `tools/test_ling_fit.py:91`).
- **The card script** (never run here) is `bash -n` clean and checks the right things; three small notes for the
  manager: `V=(${MMPROJ:+--mmproj "$MMPROJ"})` + `"${V[@]}"` under `set -u` needs bash >= 4.4; the fairness check
  at :77 compares the short answer against the *last* `PP 1` line, so it passes trivially if the long read
  finished first; the grep at :48 is a no-op.

## CPU runs done here (one module at a time, no GPU, no server started)

| run | result |
|---|---|
| `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp` (the CI line, `.github/workflows/tests.yml:66`) + `scratch/ling_unit_test` | **ALL ling_unit_test PASSED** (the rid-form section and `test_elastic_kv_reservation_per_conversation` included) |
| `tools.test_ling_fit` | **13 OK** |
| `tools.test_setup_ling` | **35 OK** |
| `tools.test_maya_parallel` (PARALLEL_FAMILIES gained `ling`) | **11 OK** |
| `serve.test_server` | **217 OK** |
| `serve.test_priority` | **101 OK** |
| `serve.test_multi` | **OK** |
| `serve.test_fair` | **14 OK** |
| `serve.test_lost_read` | **3 OK** |
| `serve.test_new_engines_ui` (a module this diff changes) | **OK** |
| `serve.test_models` (`serve/models.py` is changed here) | **64 OK** |
| `tools.test_models_doc`, `tools.test_settings_doc`, `tools.test_api_doc`, `tools.test_docs_new_engines` (this diff changes the docs) | **OK** |
| `py_compile` of `saguaro.py`, `serve/models.py`, `tools/ling_fit.py` and the four changed test modules | clean |
| `tools/saguaro/extract_qfn_engine.py` re-run into `scratch/` | byte-identical to `serve/qfn_engine.py` |

Not run here: `nvcc` (absent from this session's PATH - see F7), `tools/check_pre75.py` /
`tools/check_hip_compat.py` (named by the REPORT, not by PLAN-l9.md step 9's list), and every GPU item in
REPORT-l9-ling-parallel.md's manager list - which stands, with one addition for the card pass: after F1 is
fixed, `scratch/card-test-l9-ling-parallel.sh` should gain a section that sends the *same* chat twice over one
`--parallel 2` session and expects the second read's `PP`/`DONE` to report `reused > 0` without a
`--restore-dir` (that is the live-slot reuse F1 breaks, and the only thing that would have caught it on a card).

## Files this review read or wrote

Read: the range's diff, the plan/report pair, `ref/REPORT-a2-parity-127.md`, the changed sources and tests,
`serve/server.py`'s multi path, the generator. Written: this file. Scratch: `scratch/review/*.diff`,
`scratch/review/unit_run.log`, `scratch/ling_unit_test`, `scratch/qfn_engine.gen.py`, `scratch/pyc_*.pyc`. No
other file changed, nothing committed but this report, no GPU touched, no path outside the worktree read or
written.
