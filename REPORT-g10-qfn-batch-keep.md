# G10 - QFN: a stopped batch-slot read keeps what it read (Saguaro 1.2.5)

Audit row: `ref/REPORT-a1-engine-parity.md` section 7, gap "QFN: S" - "a stopped batch-slot read is dropped, not
kept - 'a read that failed keeps none' (serve/server.py:10197-10200)". Done: a batch slot's read stopped by priority
keeps its read part the way the solo read does (#1620), the resume reuses it, and the shared server's read preemption
now cuts QFN **batch** reads too - gated on an engine that actually keeps them.

## What changed

### Step 1 - the engine (commit 3aaf14378, `engines/qfn/src/program/generate.cpp`)

* `keep_stopped_read(b, req, resume, kept, grid, msg, turn)` (generate.cpp:17355): the stopped read's committed
  position stays the slot's cached conversation - `sl.ids` = the part read, `sl.cached = true`, its checkpoints at or
  below it settle through `slot_grid_settle` (the message/turn checkpoint included), `cvec`/`img` booked, the slot's
  turn-save reset (PLAN-p124a2: the file's next write is whole). Refuses (returns 0, the old drop happens): nothing
  read, a picture request, a #879-tainted slot, a decoding slot. Never more than `n-1` (the last prompt token is the
  first row, as a finished read).
* The four cancel paths that had "keeps none" now keep and say so with `BRA <slot> 0 cancel kept=<n>`
  (`bra_kept`, generate.cpp:17406):
  - the held-read drop `cy_drop_stopped` (generate.cpp:17420) - nothing in flight by the hold's own rule (withdrawn
    pieces rewound `j.at`), keep at `j.at`;
  - the paused-read BSTOP at the top of `adm_read` (generate.cpp:17617) - drains the pipeline and syncs the stages
    first (P124q: handed-on chunks may still stand), keep at `j.at`;
  - the mid-read cancel in `adm_read` (generate.cpp:17942) - same drain+sync, keep at `j.at` (the position of the
    last COMPLETED run: the stopped run's chunks are re-read, never claimed);
  - the MULTI `finish()` cancel (generate.cpp:18752) - `inflight == 0` there, so `max(resume, done_at)` is what the
    pieces committed; the read's stage-part checkpoints assemble the way the success path does
    (`adm_keep_checkpoints`, generate.cpp:17378).
  The two *before-it-started* cancels (generate.cpp:18487, 19269) keep nothing (nothing was read; the slot's older
  cached conversation is untouched, as the pre-cancel queue never wrote it).
* The fast lane (`fl_verdict` `end_read`) still drops its part - documented at generate.cpp:15681: a lane read is at
  most `SAGUARO_FAST_LANE_MAX` tokens (far below what the server's read preemption waits to cut) and its rows are
  mid-window, not a position the slot's sessions can be claimed at.
* Reuse on the resume BGEN needs no new machinery: `adm_prepare` already resumes from `sl.cached` + `sl.ids`
  (generate.cpp:17576 `j.resume = sl.ids.size()` and the checkpoint scan below it) - that is the BYIELD-partial
  mechanism, and a kept stopped read now feeds it.

### Step 2 - the driver and the server (commit 978917f01)

* `engines/qfn/serve/server.py` (regenerated `serve/qfn_engine.py` with `tools/saguaro/extract_qfn_engine.py` -
  re-run confirms it in sync, 153 definitions):
  - the batch INFO line says `slot_keepread=1` (the engine side, generate.cpp:13331); the driver reads it into
    `self.slot_keepread` (server.py:1376);
  - `_admission_wait` parses `BRA <slot> 0 cancel kept=<n>` into `adm["kept"]` (server.py:2862) and
    `generate_batched` books `slot_held[slot] = prompt[:kept]` (server.py:2635) - so the next `pick_slot` of the
    same prompt returns that slot;
  - a read cut while the generator closes (the priority-preemption path): the `queued` finally now passes the
    prompt as `_release_slot_when_done`'s `stream` and waits up to 2 s synchronously (`sync_s`) for the BRA 0 when
    the request was cancelled - so the resumed call (which comes as soon as the FIFO place is given back) finds the
    slot free AND booked; `wait()` books `held[slot] = stream[:kept]` from the kept= field (server.py:2153,2188).
    A slow BRA 0 still falls back to the background wait (the request is then merely re-read from 0, never broken);
  - a BGEN into a slot booked with a prefix sets `self.reused = held_start` (server.py:2561): the continue line of
    `Service._sliced` (P124b) carries the real figure at the resumed read's first heartbeat.
* `serve/server.py`:
  - `Service._sliced`'s read-preemption condition (serve/server.py:6180) now allows a batch read when the engine
    declares `keeps_stopped_batch_read` - replacing the old `not engine.batch` bar;
  - `QfnEngine.keeps_stopped_batch_read` (serve/server.py:10210) - a property over the driver's `slot_keepread`:
    True only on a G10 engine, so an older `saguaro-qfn` binary's batch reads still run to their end;
  - the QfnEngine class docstring and comment (serve/server.py:10187) rewritten: "a read that failed keeps none"
    is gone.
  Wire compatibility: `kept=<n>` is an appended key=value field on the BRA 0 line - a server that does not know it
  reads the old positional fields unchanged (the protocol note's rule, generate.cpp:8640), and a driver that does
  know it against an old engine sees no field and behaves as before.

### Step 3 - tests (commit b1fb55539)

* `serve/test_priority.py`: the batch engine with `keeps_stopped_batch_read` is now cut mid-read, continues from
  what the slot kept (every chunk read exactly once, one extra engine call, the reused figure on the continue
  line); a batch engine **without** the word still runs its read to the end; the QfnEngine property test reads the
  flag off `slot_keepread`. Module/class docstrings updated.
* `engines/qfn/serve/test_slot_admit.py`: the fake engine speaks G10 (`slot_keepread=1` INFO, `BRA 0 cancel
  kept=<n>`, the kept part continues on the slot's next BGEN with `reused=<kept>`); a new driver test cancels a
  6,500-token read mid-flight over HTTP-free `generate_batched` and asserts the slot booked `prompt[:kept]`, the
  continued read's `reused == kept` and the whole reply came exactly once. Also fixed a stale expectation in
  `test_control_line_bq` (the BADM line's third field - "ram" - landed earlier and the test was never updated; it
  fails identically on this branch's base).

## Files touched

    engines/qfn/src/program/generate.cpp        (keep_stopped_read + the four BRA/BSTOP sites + INFO word)
    engines/qfn/serve/server.py                 (kept= parsing, slot booking, sync cut-wait, reused note, slot_keepread)
    serve/qfn_engine.py                         (regenerated, never hand-edited)
    serve/server.py                             (_sliced condition, QfnEngine property + comments)
    serve/test_priority.py                      (batch-cut tests, property test, docstrings)
    engines/qfn/serve/test_slot_admit.py        (G10 fake + driver continuation test)

## What ran / results

* Build (the plan's way): CUDA **sm_75**, new dir `scratch/build-sm75` -
  `cmake -S engines/qfn -B scratch/build-sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_BUILD_TESTS=ON` + `ninja`: **537/537 targets clean**, `saguaro-qfn`
  links. No servers started, no model loaded.
* Engine unit tests: `ctest --test-dir scratch/build-sm75` - **180 tests: 173 pass, 7 fail** (a few of the passes
  self-report "skipped" here - ggml without the trellis types, arch gates).  All 7 failures are environmental and
  none is a batch/read test: `gdn_rec_parity`/`ple_parity`/`pf_wmma_parity`/
  `resident_plan_parity` (kernel-parity tests needing a free GPU - `cudaMalloc: out of memory`),
  `platform_memory_test` (container `ulimit -l` is 8 MiB, its mlock case cannot run), `pool_tasks_test`/
  `pool_cores_test` (the container's CPU topology is not what the placement asserts).  Note: the parity tests this
  machine cannot satisfy did open a CUDA context of their own (the one way a GPU was touched - no server, no
  model, no request ran; no engine was started). The tests covering the code
  this task touched - `slot_grid_test`, `read_progress_test`, `conv_cache_test`, `message_boundary_test`,
  `vlen_pause_test`, `vlen_preempt_test`, `slot_idle_test`, `slot_persist_test`, `batch_groups_test`,
  `split_ring_test`, `draft_kv_plan_test` - all pass.
* Engine serve tests (via `tools/run_qfn_serve_tests.py`, one module at a time): `test_slot_admit` **8/8 OK** (run
  3x for flakiness), `test_slot_alloc` **OK**. `test_parallel` and `test_engine_stats` cannot even import
  (`ModuleNotFoundError: strata_cli`) - **pre-existing on this branch's base** (verified on a clean `git archive`
  of HEAD), left as found.
* `python -m unittest serve.test_priority` - **81/81 OK**; `python -m unittest serve.test_server` - **186/186 OK**.
* `tools/saguaro/extract_qfn_engine.py` re-run: no diff, `serve/qfn_engine.py` is exactly the driver's closure.
* **HIP syntax check: could not run here.** This PC has no ROCm (`/opt/rocm` absent, no `hipcc`/HIP clang;
  `cmake -DSTRATA_ENABLE_HIP=ON` stops at `find_package(hip REQUIRED)`; `tools/hip_syntax_check.py` needs a ROCm
  clang and covers `src/`, not `engines/qfn`). Mitigation: `generate.cpp` is one host `.cpp` compiled identically
  on both backends - every API the keep uses (`pipe_drain`, `sync_stages`-style `OnDevice` + `device_sync`,
  `slot_grid_settle`, `ckpt_pool`) is already used in the same function bodies on the HIP path, and a host
  `g++ -fsyntax-only` of the file is clean. Needs one run on a ROCm PC (below).

## What a card test must check (T4, `--batch`, `SAGUARO_SLOT_ADMIT=1`)

1. **A LOW read is now cut in batch and loses nothing**: start a ~100K-token LOW prompt read while another slot
   decodes, send a HIGH request behind it; the log must show `priority: a low prompt read paused at N of T prompt
   tokens`, the engine `slot <b>: its admission was cancelled during the read (... keeps N read: G10)`,
   `BRA <b> 0 cancel kept=N`; when the low one resumes: `priority: the low prompt read continued: N of T tokens
   reused` and its BRA line `reused=` = N (never 0). Wall test: the resumed read's tokens/second and the total
   read time must match "the kept part was not read again".
2. **Old-school admissions (no SLOT_ADMIT) unchanged**: the same race must still end DONE cancel with the
   `cancelled request keeps its conversation: N tokens live` line (#1620) and the resume's PP `new_read` starting
   at N - this feature must not have regressed the path that already kept its read.
3. **Kept part is LRU-able, never stale**: after the cut, keep the slot waiting (the resumed request delayed or
   gone), run other conversations through the slots, then resume: the read either continues (reused>0, exact
   output) or re-reads from 0 with the **same tokens in, same answer out** - never a wrong-token continuation
   (watch the `pre(sl.ids)` match: a kept read must never resume under a *different* prompt).
4. **Cancel shapes**: (a) BSTOP while the read is queued (before it starts) - BRA 0 with no `kept=`, the slot
   keeps its *older* conversation (a next BGEN of that one continues there); (b) cancel a MULTI read
   (`SAGUARO_SLOT_ADMIT_MULTI=1`, and with `SAGUARO_READ_YIELD=1` so the held path runs); (c) cancel during a
   fast-lane read (`SAGUARO_FAST_LANE=1`, a short prompt with a cut forced) - must keep dropping with a plain
   `BRA 0 cancel` and a clean re-read; (d) a cut read whose conversation has a picture (`BGENI`) - no kept=.
5. **YaRN/elastic contexts**: cut a >262,144-token read (SAGUARO_YARN_ELASTIC) and resume: the continued read runs
   at the slot's level (`from = the session's rope_level`), its BRA `reused=` = kept; same with
   `SAGUARO_ELASTIC_SLOTS` (a slot whose fit had to start over must report reused=0, not a stale kept).
6. **Reclaim/eviction**: after a kept cut, park pressure (`--conversation-cache-*`, `SAGUARO_ELASTIC_IDLE`) must
   be able to take the kept slot away (it is an ordinary cached slot, protected only while `partial`); the resume
   then re-reads from 0 and the answer stays exact.
7. **Server side**: an older `saguaro-qfn` binary (no `slot_keepread=1` INFO) + the new server: batch reads are
   never cut (the old `not engine.batch` behavior holds). And on `serve/web` the Monitor's read row for the cut
   read should show the continue figures (the P124b line), with `stage_ms` still floored at 0.
8. **HIP**: `engines/qfn` with `-DSTRATA_ENABLE_HIP=ON` (gfx1100/gfx1201) - the syntax check this PC cannot do.

## Open questions

1. The engine's `pipe_drain()` before a kept cancel (the two `adm_read` sites) pumps other slots' windows through
   the drain - on a card, confirm it never waits long behind a running window (the refusal path has the same
   shape since P124q, so the risk is inherited, not new).
2. A kept read holds `sl.checks` at full weight (checkpoint GDN state ~118 MB each with the grid on): the slot is
   now a bigger cache holder than BYIELD's partial (which keeps the same kind of chain); `SAGUARO_SLOT_GRID`
   thinning applies. A RAM-accounting card check of "many chats cut at once" would say if a cap is wanted.
3. The fast lane keeps nothing (documented): if a card run ever shows lane reads being cut (it should not - the
   preemption cuts far longer reads), the lane would need a window-committed keep point.
4. `tools/run_qfn_serve_tests.py`'s `strata_cli` gap (test_parallel / test_engine_stats) is pre-existing on this
   base and left untouched; someone should either vendor `strata_cli` or skip those two modules.
5. The 7 environmental ctest failures: worth one ctest run on a bare-metal T4 PC to confirm they pass there
   (all are GPU-free-RAM or CPU-topology assertions this container cannot satisfy).
