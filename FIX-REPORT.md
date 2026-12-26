# FIX-REPORT - relief-reader-fence-142 (review fixes)

Review: ./REVIEW-RESULT.md. Every FIX-FIRST finding and both cheap nits fixed; one commit per fix
(e4071e2a7b, f59be41806, c21e049463), then this report. CPU only: no GPU, no engine, no nvidia-smi.
Files with no HIP part (Python/config/test files) need no HIP check; every changed .cpp/.hpp was
syntax-checked with hipcc -fsyntax-only (gfx1201, configure once, changed TUs only - no 668-file sweep).

## Findings

1. **High - copy_blob marked after latching** (`engines/qfn/src/core/expert_source.cpp:3409-3415`)
   - Changed: the mark now precedes `resident_blob(index)` (commit e4071e2a7b), per
     reader_fence.hpp's publish-before-latch protocol. The batch pre-check in `copy_blobs` only
     compares the pointer for null and re-latches through the fixed `copy_blob`.
   - The storm test still drives `blob()` directly, not `copy_blob()` - noted, not changed (the
     protocol fix is what closes the race; a copy_blob storm case would duplicate it).

2. **High - step 1 inventory incomplete; unmarked long-lived holders** (finding 2 / conformance item 1)
   - Changed (commit f59be41806): added `ReaderFence::AsyncHold` - an epoch-tagged,
     thread-independent hold acquired before the latch and released once the device copy lands;
     `wait_quiet` now waits on holds started before the epoch. `ExpertSource::mark_reads_async()`
     is the virtual the `FileExpertSource` override rides. Marked:
     - ForesightSwap (`engines/qfn/src/core/expert_source.cpp:7429`): hold acquired before
       `blob()`, owned by the Slot, released when the slot's event is seen landed (take / reuse
       scan), on copy failure after a stream drain, or at teardown after the streams sync.
     - Adaptive tier (`engines/qfn/src/program/generate.cpp:13752`): hold acquired before
       `resident_blob()`, owned by the ASwap, released when the home's event lands in `a_ready`
       (plus safety-net releases at round commit / next pick).
     - PeerExperts open/adapt (`engines/qfn/src/core/peer_experts.cpp:229,374`): holds released
       at the refill-stream sync (open) or in `apply_pending` once the refill event lands (adapt);
       `close()` drains the stream and drops pending holds.
     - RemoteExperts open (`engines/qfn/src/core/remote_experts.cpp:197,205`): blocking fills and
       verify held by an RAII hold across latch + fill.
   - Not changed (documented, not proven): the relief handler's device sync
     (`engines/qfn/src/program/generate.cpp:7171`) still refuses only on `cudaErrorNotReady`, and
     other async fills that were not in the findings (`expert_hit_run`'s blob->fill_slot in
     engines/qfn/src/core/expert_source.cpp:6126, evict fills) still rely on it. They were not
     marked: their release site is a later stream event the caller owns, and marking only the
     issue window would not fence the DMA. Listed under "For the manager" below.
   - REPORT-relief-reader-fence-142.md step 1 corrected accordingly.

3. **Medium - `relief_gaveup_said_` plain bool raced in phase 2**
   - Changed (commit e4071e2a7b): now `std::atomic<bool>`, claimed with `exchange()` on give-up
     and stored false on success. Phase 2 still runs without `complement_mu_`, as before.

4. **Nit - Mark::release() cleared the destroying thread's nesting**
   - Changed (commit c21e049463): nesting is read off the slot's depth (overflow: the issuing
     thread's overflow count, reached through the Mark's stored ThreadState pointer), so a Mark
     moved across threads clears the issuing thread's state. No behaviour change for same-thread
     use (the prefill call sites).

5. **Nit - wait_quiet overflow counter epoch-blind**
   - Changed (commit c21e049463): comment added - any non-zero overflow counter is busy
     regardless of epoch; post-flip overflow readers needlessly stall the wait, conservatively
     and correctly (the counter carries no epoch).

## Checks run (CPU only, one module at a time)

- `relief_fence_test` (scratch/ci_build, gpu::fake): PASS (0.53 s).
- `relief_fence_test` under ThreadSanitizer (scratch/review-tsan): PASS (2.72 s).
- `granule_arena_test` / `granule_arena_lock_test`: PASS.
- `tools.test_repeatable_switches` 5 OK; `serve.test_legacy_env_warn` 18 OK;
  `tools/names_check.py --check` OK; `tools/check_env_ban.py` OK (3167 reads).
- HIP (hipcc -fsyntax-only, gfx1201, changed TUs only): expert_source.cpp, peer_experts.cpp,
  remote_experts.cpp, generate.cpp - all OK.
- CUDA: no .cu file was touched by these fixes (mm3_model.cu / glm_model.cu / hy4_model.cu are
  unchanged since the reviewer's CUDA 13.1 build); the changed .cpp files are host-compiled
  (expert_source.cpp rebuilt via relief_fence_test; the other three parsed by the HIP check).
  No CUDA target build was run for these commits.

## For the manager (GPU/card run, not run here)

- Give-way under decode + prefill + card reads with the new holders: relief returns bytes,
  trimmed experts read from files, take-back restores, no zeroed/wrong weights, no PROT_NONE
  death (fault 1), including with the foresight swap space on and the adaptive tier swapping.
- Fence cost on the hot path and give-up behaviour with a reader slower than 250 ms.
- Faults 2/3 unreachable by construction on a live path; confirm honest figures do not misreport.
- Residual (finding 2, not marked): `expert_hit_run`'s async fill and evict fills still rely on
  the relief handler's device sync refusing only on `cudaErrorNotReady`; confirm on the card run
  that no relief discards under an in-flight fill from those paths, or fence them the same way.
