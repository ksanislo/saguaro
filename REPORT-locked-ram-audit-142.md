# locked-ram-audit-142 - RAM given back stays given back, everywhere
Audit (step 1): registered RAM given back but left mapped - engines/, runtime/mem, models/ (Glimmer, NemoChonk), granule arena, expert RAM tiers.
AFFECTED include/saguaro/core/granule_arena.hpp:205-213 - unback_ MADV_DONTNEED after Pinner::unpin in release(); fixed: lock PROT_NONE in unback_, back_ opens before pinning.
AFFECTED src/mm3/mm3_model.cu:986-992 - kvh_unregister madvise after cudaHostUnregister on a MAP_NORESERVE mmap slab, re-registered on regrow; fixed: lock in kvh_unregister, open in kvh_register.
AFFECTED engines/qfn/src/core/expert_source.cpp:3762-3764 - phase-2 madvise after the give-way unregister (give(0) covers the registered prefix); fixed: discard_range, plus commit_range in re_register_prefix and in restore_resident before the copy.
AFFECTED engines/qfn/src/core/layer.cpp:1444 - ops.reg registered adopted ranges HostPool's discard_range may have locked; fixed: commit_range first (step 3, SAGUARO_KV_HOST_ARENA=1).
NOT runtime/mem/include/saguaro/mem/host_arena.hpp:115-130 - destructor unregisters then ops_.free is numa_unmap (unmapped); adopted-range cycles unregister then register with no discard between.
NOT engines/qfn/src/core/layer.cpp HostPool - already discard_range/commit_range (engines/qfn/include/saguaro_qfn/platform/address_range.hpp), commit 9cb6cab422.
NOT models/glimmer glm_mem.cu pinned_alloc/pinned_free and glm_kv_tier.hpp - cudaHostAlloc/cudaFreeHost (unmapped on free); GlmKvTier is not wired into src/.
NOT models/nemochonk nc_dev.cpp:89-96 - cudaHostAlloc/cudaFreeHost; nc_state.cpp reserve_host/release_host are mmap/munmap with no registration.
NOT engines/qfn/src/core/pinned.cu:785-807 - PinnedArena destructor unregisters then release/munmap; expert_source.cpp:7114 ArenaExpertSource::release madvises a never-registered file map_.
NOT src/core/expert_source.cpp:560-594, src/ds4, src/hy4 (non-granule), src/ik2, src/ling, numa_place.cpp:79-87, generate.cpp:465-469 - unregister then munmap/free, or unregister only, no MADV_DONTNEED of a kept mapping.
Fix (step 2): Linux HIP only (SAGUARO_RANGE_LOCK / MAYA_USE_HIP); CUDA code unchanged - the mm3 additions are guarded out in CUDA builds.
Step 3: SAGUARO_KV_HOST_ARENA=1 - layer.cpp's ops.reg opens a locked adopted range before registering it.
Step 4: tools/card_tests/host_lock_probe.cpp unchanged - all three sites use the same unregister + MADV_DONTNEED mechanism the probe already covers (mprotect PROT_NONE).
CPU tests: granule_arena_test 50 checks pass; new granule_arena_lock_test (SAGUARO_USE_HIP) 55 checks pass, including released granule reads PROT_NONE and re-ensure opens it.
Negative control: the lock test compiled against the HEAD header with SAGUARO_RANGE_LOCK=1 fails: "a released granule is locked PROT_NONE".
HIP check: tools/hip_syntax_check.py configure once, -fsyntax-only on changed translation units only (no 668-file sweep): mm3_model.cu, layer.cpp, expert_source.cpp - all OK.
CUDA check: the maya-mm3 object builds with CUDA 13.1 (arch 80;90, sm_70 dropped by 13.1), rc=0.
Result: four affected sites fixed in 5a8c59b692; no GPU/card run, no engine run, per plan.
