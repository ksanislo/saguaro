# FIX-REPORT - relief-reader-fence-142 (re-review fixes)

Review: ./REVIEW-RESULT.md (re-review after e4071e2a7b, f59be41806, c21e049463, afd4585d37).
Every FIX-FIRST finding and both cheap nits fixed; one commit per fix (983a8b4bea, 88882b25d7,
0f452e7e98, f98e555e0f), then this report. CPU only: no GPU, no engine, no nvidia-smi.
This report supersedes the previous round's FIX-REPORT (afd4585d37), whose findings 1-5 all
stood as fixed in this review and are not re-opened here.

## Findings

1. **High / FIX-FIRST - two async-fill reader classes still unfenced**
   (`engines/qfn/src/core/expert_source.cpp:6126` `expert_hit_run`, `engines/qfn/src/program/generate.cpp:9463`
   K/V evict/refill). Both latched a blob and issued `cudaMemcpyAsync` with no Mark/AsyncHold, so a
   relief flipping the offset between latch and issue waited for nothing and discarded under the
   pending DMA - the fault 1 shape the earlier fixes closed for foresight/adaptive/peer/remote.

   - `expert_hit_run` (983a8b4bea): an `AsyncHold` (`d.src->mark_reads_async()`) is acquired
     BEFORE `d.src->blob()` and `fill_slot`. On a failed/null latch the hold drops with the local.
     On success a fresh `cudaEvent_t` is recorded on the stream right after the fill and the
     (epoch, event) pair is parked in `ExpertDispatch::hit_fill_holds`
     (`engines/qfn/include/saguaro_qfn/core/expert_source.hpp`); `release_landed_hit_fills()`
     polls the pending list at every `expert_hit_run` entry and releases a hold only once its
     event queries `cudaSuccess` (on a non-NotReady stream error it drains the stream first, as
     ForesightSwap's filler does). If event create/record fails, the stream is synchronised and
     the hold released immediately instead - the copy has landed either way. A non-file source
     returns an unheld hold, which is never parked (no epoch-0 release against another holder).
   - K/V evict/refill `kvg_trim` (88882b25d7): one `AsyncHold` per refill, acquired via
     `srcp->mark_reads_async()` BEFORE `srcp->blob_stable(l, e)`; all holds drop only after the
     existing `device_sync()` (the sync release the review asked for). On sync failure a second
     best-effort `device_sync()` drain is attempted before the holds drop at return. A null
     `blob_stable` leaves its (copy-free) hold in the vector until the sync - conservative.
   - Not changed: the relief handler's `device_sync` refusal at
     `engines/qfn/src/program/generate.cpp:7171` (still `cudaErrorNotReady`-only) - it is no
     longer load-bearing for these two paths; the holds are. No other `blob_stable` call site
     was touched: the review named only these two async classes, and the rest are synchronous
     CPU reads or already-marked paths.

2. **Nit - CPU tests only drove manual `mark_reads()`, not `copy_blob()`**
   (`engines/qfn/tests/core/relief_fence_test.cpp:145,200`). Changed (0f452e7e98): added
   `test_copy_blob_storm()` - a reader runs 200 `FileExpertSource::copy_blob()` calls while a
   relief thread trims (`relieve_ram_floor`) and restores (`restore_resident`) beside it; every
   destination is compared byte-for-byte against the synthetic `experts.bin`. A mark-ordering
   regression in the production `copy_blob` (e.g. latch-before-mark) can now discard under a
   memcpy and fail here, instead of only by inspection.

3. **Nit - overflow Mark release dereferences `ts_`**
   (`engines/qfn/include/saguaro_qfn/core/reader_fence.hpp:109`). Documented, not "guarded"
   (f98e555e0f): an overflow Mark's release decrements the issuing thread's
   `ThreadState::overflow_depth` (thread_local storage), so it MUST be released before its
   issuing thread exits; moving it across threads is fine, outliving its thread is not. Slot
   Marks never dereference `ts_` (they touch only the fence's slot table). A runtime guard
   would itself have to dereference the (possibly destroyed) `ThreadState`, so documentation
   is the honest fix; a heap-allocated `ThreadState` was rejected as disproportionate churn
   for an unexercised path. No behaviour change.

## Checks run (CPU only, one module at a time)

- `ctest -R '^relief_fence_test$'` (scratch/ci_build, gpu::fake): PASS (0.66 s) - includes
  the new `copy_blob` storm; the fake's events always query success, so the hit-fill poll is
  exercised only for compile/safety here, not for DMA timing.
- `relief_fence_test` under ThreadSanitizer (scratch/review-tsan): PASS (6.96 s).
- HIP (hipcc -fsyntax-only, gfx1201, configure once via `tools/hip_syntax_check.py`'s
  `prepare`/`run_configure`, changed TUs only - no 668-file sweep): `expert_source.cpp` OK,
  `generate.cpp` OK. Files with no HIP part need no HIP check: `reader_fence.hpp` (covered
  through both TUs above) and `relief_fence_test.cpp` (CPU fake test).
- CUDA: no `.cu` file was touched. The changed `.cpp`/`.hpp` files are host-compiled;
  `expert_source.cpp` was rebuilt in the fake build above and both TUs passed the HIP
  syntax check. `scratch/cuda_build` builds the separate legacy `src/` tree, which this
  branch's `engines/qfn/` change does not touch, so no CUDA target rebuild applies.
- No other test modules run: the plan names only the relief fence CPU tests for this branch
  (the prior round's `granule_arena_test`/`granule_arena_lock_test`, Python switch tests,
  `names_check.py` and `check_env_ban.py` were re-run by the reviewer and are untouched by
  these four commits).

## For the manager (GPU/card run, not run here)

- Give-way under decode + prefill + card reads with the new holders: relief returns bytes,
  trimmed experts read from the files, take-back restores, no zeroed/wrong weights, no
  PROT_NONE death - now including `expert_hit_run` fills and K/V evict/refill fills in
  flight (the review's residual item, now fenced).
- Fence cost on the hot path and give-up behaviour with a reader slower than the 250 ms cap,
  including the per-fill event create/record/destroy in `expert_hit_run` (admit-only, not
  per hit).
- Faults 2/3 unreachable by construction on a live path; confirm the honest figures do not
  misreport.
