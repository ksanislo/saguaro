# FIX-REPORT - G10 review round 2 (REVIEW-RESULT.md: "FIX-FIRST: reconcile with dev")

Branch `saguaro/q1-g10-qfn-batch-keep`, fixes on top of `87ad4d207` (the round-1 fix report, kept in history).
One finding, FIX-FIRST 1; it is handled by the merge commit `2b1a62977`.

| # | finding | what changed (commit) |
|---|---------|------------------------|
| 1 | FIX-FIRST - dev (`saguaro/qfn-first`) gained P125x (+ P125j layer pause / P125k park sync, P125y) since this branch started: a stopped read's keep and the server's read-preemption code moved; `git merge saguaro/qfn-first` conflicts in `engines/qfn/src/program/generate.cpp` (1 hunk), `serve/server.py` (3), `serve/test_priority.py` (1). Reconcile: a batch slot's read stopped by priority keeps its read part exactly as dev's solo/pause keep does (one mechanism, dev's P125x layer-pause rows included), the server's preemption code dev's shape plus this branch's batch keep; both branches' tests pass (serve/test_priority.py whole); build QFN for CUDA sm_75 in a NEW dir under scratch/ | **Fixed** (2b1a62977). Details below. |

## Finding 1 - the merge and the reconciliation

**The merge.** `git merge saguaro/qfn-first` (merge base `a065bb515`) brought in P125j/P125k/P125m/P125x/P125y,
the G2/G5 keepread-word work, the Network settings, the README/CHANGELOG moves. The five conflict hunks resolved:

* `generate.cpp` (1 hunk, the INFO batch line): **both words now said** - `slot_admit=1 slot_keepread=1`
  (G10, rides with slot_admit) and `layer_pause=1` (dev's P125m, while `Prefill::layer_pause_wanted()`);
  the comment tells the story as one: the old-school admission's read is kept by the LAYER PAUSE (cut on
  `layer_pause=1`), the slot-admit machine's read by the SLOT KEEP (cut on `slot_keepread=1`).
* `serve/server.py` (3 hunks): the preemption is **dev's shape plus this branch's batch keep** -
  `keeps_stopped_read and (not batch or pauses_batch_read or keeps_stopped_batch_read)` (6257-6262); dev's
  pause-line naming (`inside chunk c at layer l`, from DONE's `paused_layer/paused_chunk/paused_at`) came
  over unchanged and stays; `QfnEngine` keeps **both** properties - dev's `pauses_batch_read` (INFO
  `layer_pause=1`) and G10's `keeps_stopped_batch_read` (driver `slot_keepread`) - and the class docstring /
  `keeps_stopped_read` comment were rewritten into one coherent story (dev's "a batch SLOT's cancelled read
  is still dropped ... the preemption does not see them anyway" is gone: it is true only of an engine that
  says neither word).
* `serve/test_priority.py` (1 hunk, the module docstring): merged - QFN's batch keep described as one
  mechanism per leg (pause keep on the old-school leg, slot keep on the slot-admit leg, neither cut when
  neither word), plus dev's G5 hy4 text.

**One mechanism, dev's P125x layer-pause rows included.** In the merged engine a stopped batch read is kept
by exactly one mechanism, decided by the leg that runs it, and the two legs are disjoint by construction:

* **old-school batch leg** (no `SAGUARO_SLOT_ADMIT`: `generate.cpp:20294` routes such a BGEN into the main
  request loop, whose concurrent reader runs `read_part`): dev's P125j/P125m pause keep, untouched by the
  merge - the STOP arms `sp.stop_between_layers` only around the capturing run (P125j round-4 rule), the run
  ends at a LAYER boundary, the DONE keep branch (`lp_pos >= 0 && sp.pause_rows_bytes() > 0`) keeps the
  conversation live through the paused chunk, and the rows ride with it everywhere dev put them: the live
  `read_pause` record, the park image (`park_body` moves record+rows in, `Do::write`/release refuse, the
  P125x refused-park spill guard), the adopt re-arm (`sp.give_pause`), the in-chunk resume
  (`lp_from`/`layer_pause::ordinals`, prefill.cpp). G10 touched none of this.
* **slot-admit leg** (`SAGUARO_SLOT_ADMIT=1`: the BGEN is read by `adm_read`, answered with BQ/BRA/BDONE -
  it never reaches the main loop's DONE keep branch): G10's `keep_stopped_read` - the part read stays in the
  slot at a checkpoint-restored position, `BRA 0 cancel kept=<n>`, the driver books the slot, the next BGEN
  continues. The slot-admit reader never arms `stop_between_layers` (dev's round-4 rule: a reader without a
  capture must not end mid-chunk), so dev's pause state can neither leak into it nor double-keep it; and
  dev's P125x prefill changes are lp-gated (`l_from == LB` unless a pause was adopted), so the slot reads
  run the identical prefill code as before the merge.

Arming the layer pause on the slot-admit reader instead (one mechanism literally everywhere) is NOT done and
is not a merge reconciliation: the pause rows live in the single Prefill and attach to the MAIN session's
parked image; a slot's keep would need per-slot row storage and a mid-chunk admission resume - a new engine
feature on top of P125m, unverifiable here (it is exactly the card's ground), and it would contradict this
branch's own driver test (`test_slot_admit`: kept= at a token boundary, `reused=kept` on the next BGEN).
The review's bar - the batch slot's read keeps its read part, one mechanism per stopped read, dev's rows
included, the server's gate dev's shape plus this branch's keep - holds as merged; the card tests below
cover both legs.

**Driver** (`engines/qfn/serve/server.py`, regenerated `serve/qfn_engine.py` - re-run confirms in sync, 153
definitions): dev's two additions auto-merged beside G10's and do not clash - DONE's `paused_layer/
paused_chunk/paused_at` fields feed dev's pause line (the slot-admit leg answers BRA, so it stays the plain
"paused at N of M" line), and `_control`'s RESUME branch (P125x) carries the old-school leg's reused figure
while G10's `kept=`/`reused=` handling carries the slot leg's.

**Cheap nits taken with the merge** (same commit): `serve/server.py:420`'s `SAGUARO_PRIORITY_IDLE_S` comment
still said a batch read is cut "only with pauses_batch_read" - now names both words; `test_priority.py`'s
`QfnBatchRead` docstring said the server "may cut batch reads only with it" - now notes G10's word too.

## What ran

* `serve/test_priority.py` whole, one module at a time: **86/86 OK** (run twice - before and after the
  comment nits). Both branches' batch-cut tests are in and green: dev's
  `test_a_qfn_batch_read_pauses_between_layers_and_continues_at_the_pause` +
  `test_a_batch_read_of_an_engine_without_the_layer_pause_is_never_cut`, G10's
  `test_a_batch_read_is_cut_and_continues_from_where_it_kept` +
  `test_a_batch_read_on_an_engine_without_the_word_runs_to_its_end` + the property test (both properties).
* `serve.test_server`: **197/197 OK** (dev's Network tests included).
* `tools/run_qfn_serve_tests.py test_slot_admit`: **8/8 OK** (the G10 driver continuation test against the
  merged driver).
* Build (the review's way): CUDA **sm_75**, NEW dir `scratch/build-sm75-merge`
  (`cmake -S engines/qfn -B scratch/build-sm75-merge -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
  -DSTRATA_BUILD_TESTS=ON` + `ninja`): **541/541 targets clean**, `saguaro-qfn` links. No servers started,
  no model loaded.
* Engine unit tests, one at a time (`ctest -R` in the new dir): `slot_grid_test`, `read_progress_test`,
  `message_boundary_test`, `vlen_pause_test`, `vlen_preempt_test`, `slot_idle_test`, `slot_persist_test`,
  `batch_groups_test`, `split_ring_test`, `draft_kv_plan_test`, `conv_cache_test` and dev's new
  `layer_pause_test`, `batch_reads_test` - **13/13 pass**.
* Full `ctest` in the new dir: first run 11 failed, `--rerun-failed` 7 - all environmental and the same set
  the round-1 REPORT lists (gdn_rec/pf_wmma/resident_plan/ple parity: CUDA out of memory; platform_memory:
  container `ulimit -l`; pool_tasks/pool_cores: CPU topology / no AVX512); the 4 extra first-run failures
  (`qsa_slots_parity`, `qsa_slots_parity_lanecell`, `qsa_merge_daily_parity_default`,
  `qsa_select_bench_sm75`) passed on the rerun - GPU contention with the other parity kernels, not code.
  As before: those parity tests open a CUDA context of their own (no server, no model, no request).
* HIP syntax check: still not runnable here (no ROCm on this PC) - unchanged obligation, the merge adds no
  new unmapped cuda/hip name in the touched files (dev's P125y review verified its own mappings).

## What the card must check (both legs, on top of REPORT-g10 card tests 1-8)

1. **Old-school batch (`--batch`, no `SAGUARO_SLOT_ADMIT`)**: dev's P125m shape unchanged by this merge -
   the cut line names the layer ("inside chunk c at layer l"), the resume goes on INSIDE the paused chunk,
   `SAGUARO_LAYER_PAUSE=0` (no word) must run the read on.
2. **Slot-admit batch (`SAGUARO_SLOT_ADMIT=1`)**: REPORT card test 1's shape (BRA `kept=`, resume
   `reused=`=kept) - and with `layer_pause=1` also said, the engine must still keep by the SLOT keep (no
   `paused_layer` on the BRA path, no half-written chunk trusted).
3. **Neither word** (older binary, or `SAGUARO_LAYER_PAUSE=0` without slot_admit): batch reads never cut.
4. A parked conversation that came back with a paused read (P125x rows) beside slot-kept slots: the
   never-write / never-borrow-past-the-pause invariants still hold while slots hold kept reads.
