# REVIEW-RESULT - relief-reader-fence-142 (re-review after fix commits 983a8b4bea, 88882b25d7, 0f452e7e98, f98e555e0f)

MERGE-WITH-NITS

Rules checked: VER-6, D-069 (plans/arch-next/SPEC-saguaro.md is not present in this worktree; no SPEC rule ids beyond VER-6/D-069 were touched, and no card product-name decision appears in the diff - the product names in the touched files are pre-existing comments, unchanged by this diff)

## Plan conformance

| Item | Status |
|---|---|
| 1. List every reader of these blobs, with file:line and how long it can hold a pointer | done for the CPU lane, foresight, adaptive, peer/remote and the two previously-unfenced async classes (REPORT step 1 as corrected; FIX-REPORT). Residual nit: five more async latch sites are still not named in the inventory - see Nit 1. |
| 2. Real fence replacing the sleep; next-to-nothing reader cost; give-up + log + retry | done (8037c46908, e4071e2a7b, f59be41806, 983a8b4bea, 88882b25d7). Per-thread slot + epoch load + two stores, no shared lock on the hot path; wait_quiet caps at 250 ms, logs once per streak, trims stay trimmed. |
| 3. Remove SAGUARO_KV_RELIEF_GRACE_MS if nothing needs it (schema + docs) | done (8037c46908). Only comment mentions remain (expert_source.cpp:3772, relief_fence_test.cpp:6,10). RULES 7 switch disclosure stands as in the REPORT (correctness fix, no switch of its own) - accepted, not a plan item. |
| 4. CPU tests: held reader (fails with old sleep at 0), many readers/reliefs under TSan, never-ending reader | done (9e09aa3308, c37bb0fa2e, 0f452e7e98). relief_fence_test now also drives copy_blob() through a relief storm. Negative control remains coder-claimed (scratch negctl predates the fix commits). |
| 5. Faults 2 and 3: correct the figures and the messages | done (5d77a32de3). granule_arena back_/unback_ return bool, release() counts only really-given-back bytes; mm3 "(range lock?)" and kvh_unregister/kvh_release_conv count only real give-backs. |

## Previous FIX-FIRST findings - disposition

1. expert_hit_run unfenced - FIXED. AsyncHold acquired before d.src->blob() (expert_source.cpp:6154), parked in hit_fill_holds with a fresh event after fill_slot (expert_source.cpp:6167), released only when the event queries success (or after a stream drain on a stream error) by release_landed_hit_fills (expert_source.cpp:6100-6117), polled at entry (expert_source.cpp:6125). A failed/null latch drops the hold with the local. No double-release: parked holds are detached and removed from the vector on release.
2. K/V evict/refill unfenced - FIXED. One AsyncHold per refill before blob_stable (generate.cpp:9467), holds drop only after device_sync() (generate.cpp:9482), with a second best-effort drain before the drop on sync failure (generate.cpp:9479-9480).
3. Tests only drove manual marks, not copy_blob - FIXED (0f452e7e98): test_copy_blob_storm runs 200 copy_blob() calls against trim/restore reliefs, byte-compared.
4. Overflow Mark release dereferences ts_ - FIXED by documentation (f98e555e0f): release before the issuing thread exits. Slot Marks never dereference it.

## Findings

### Medium / nit

1. **Inventory still incomplete (plan step 1).** FIX-REPORT:36 says "the rest are synchronous CPU reads or already-marked paths", but these async latch sites are neither named in the REPORT nor fenced: generate.cpp:13515 and :29992 (cp_src stored, issued later by copy_blobs on adapt_stream), generate.cpp:14931, :19526 and :29424 (fill_slot_queued), evict_experts.cpp:273 (cudaMemcpyAsync), remote_expert_opt.cu:197 (fill_slot then stream sync). I sampled them and each syncs before returning on the serve thread (sync_queued at generate.cpp:14943/19535/29431; cudaStreamSynchronize at remote_expert_opt.cu:202; plumbing_.synced() at evict_experts.cpp:280; adapt_ev/apply_pending discipline for the two cp_src batches), so the latch-to-issue window cannot interleave with a serve-thread relief and the DMA is landed before any later relief - safe by serialisation, not by fence. Name them in the inventory with that argument instead of the blanket "synchronous" claim; fencing them with AsyncHold would remove the dependence on it.
2. **hit_fill_holds are only polled at expert_hit_run entry** (expert_source.cpp:6125). If no further hit run is called, a parked hold is never released and every later relief waits out its 250 ms cap and gives up (not a correctness bug). The d.failed early return (expert_source.cpp:6123) also skips the poll. A periodic poll or a destructor drain would close it.
3. **ThreadState destructor retires the slot unconditionally** (reader_fence.hpp:246-248). If a slot Mark outlived its issuing thread (only overflow Marks are documented as must-not-outlive), the slot could be reissued while depth is still 1; the next entrant would see depth != 0, return an empty Mark, and proceed unmarked. No current call site moves a Mark across threads (the async lambda destroys its Mark inside itself), so this is latent - document it alongside the overflow rule, or guard the retire on depth == 0.

### Low / nits

4. PeerExperts::adapt drops the hold when ck(cudaMemcpyAsync) fails (peer_experts.cpp:386-388) and leaves pending_ holds unreleased if the event record at :394 fails; both assume a failed issue means no DMA, which is the usual CUDA contract, but the assumption is unstated. A failed event record leaves the holds until the next apply_pending.
5. kvg_trim drops refill_holds after a second device_sync() that also fails (generate.cpp:9479-9480) - best-effort, disclosed in the FIX-REPORT, but a DMA still in flight at that point is unfenced.

## Checks run by this reviewer (CPU only, one at a time; no GPU, engine, or nvidia-smi)

- ctest relief_fence_test (scratch/ci_build, gpu::fake): PASS (0.63 s). TSan build (scratch/review-tsan): PASS (6.18 s).
- CUDA (nvcc 13.1, scratch/cuda_build, SAGUARO_QFN=OFF legacy tree): rebuilt the only changed .cu object, CMakeFiles/maya-mm3.dir/src/mm3/mm3_model.cu.o, forced and fresh - rc 0, pre-existing mm3_os.hpp:156 volatile compound-assign warnings only. The engines/qfn changes are .cpp/.hpp host code (not CUDA-compiled in that tree); they are covered by the HIP syntax check below and by the fake CPU build above.
- HIP: configured once via tools/hip_syntax_check.py prepare/run_configure (gfx1201), then -fsyntax-only via entry_command on the changed TUs only, no full sweep: engines/qfn/src/core/expert_source.cpp, peer_experts.cpp, remote_experts.cpp, remote_expert_opt.cu, engines/qfn/src/prefill/prefill.cpp, engines/qfn/src/program/generate.cpp, src/mm3/mm3_model.cu, src/core/glm_model.cu, src/hy4/hy4_model.cu - all rc 0. Files with no HIP part need no HIP check: reader_fence.hpp (covered through expert_source.cpp/prefill.cpp/generate.cpp), the CPU test, the Python/config files.
- serve/qfn_engine.py untouched (no generated-file issue). No secrets, no out-of-repo paths, no nested non-reentrant lock acquisition (phase 2 still runs without complement_mu_; slot mutex only on a thread's first enter()). Behaviour with the feature OFF is unchanged: there is no feature switch - the fence replaces the sleep by design, disclosed in REPORT step 3; step-5 changes alter only return values/messages on failure paths.

## For the manager (GPU/card run, not run here)

- Give-way under decode + prefill + card reads with the new holders: relief returns bytes, trimmed experts read from the files, take-back restores, no zeroed/wrong weights, no PROT_NONE death - including expert_hit_run and K/V evict/refill fills in flight.
- Fence cost on the hot path and give-up behaviour with a reader slower than the 250 ms cap, including the per-fill event create/record/destroy in expert_hit_run.
- Faults 2/3 are unreachable by construction on a live path; only confirm the honest figures do not misreport.
