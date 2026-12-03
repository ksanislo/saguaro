# X3 FIX-REPORT - QFN conversation-restore speed (review 9a5e8ec93 -> fixes 5636d45ac..4050114a6)

Branch `saguaro/q1-x3-qfn-restore-speed`, per REVIEW-RESULT.md / PLAN-x3-qfn-restore-speed.md.
Six findings fixed, one commit each; two nits need no code (why below). No GPU touched: CPU-only
builds and test runs, every GPU measurement left to the manager (list at the end). File sits on the
FIX-REPORT.md ignore line in the shared exclude; committed with -f as the house way.

## Finding -> fix

1. **FIX-FIRST, Metal no longer links (MEDIUM) - FIXED** `5636d45ac`.
   `engines/qfn/metal/CMakeLists.txt`: `SAGUARO_METAL_HOST_SOURCES` gains `${S}/core/park_numa.cpp`
   (the NUMA line, next to numa.cpp/numa_cpus.cpp; the trailing comment extended to say why).
   generate.cpp calls `park_numa_enable` / `park_numa_on` unconditionally and the Metal `strata`
   target compiles that file; its deps (numa.cpp, numa_cpus.cpp) were already in the same list, and
   park_numa.cpp is `__linux__`-guarded, so on macOS it defines the two symbols and stays off.
   Not testable here (metal/ refuses non-APPLE, no macOS toolchain); `park_numa.cpp` itself passes
   `-fsyntax-only` on this box and park_numa_test links and runs it (12 checks).

2. **FIX-FIRST, `<cstdlib>` dropped from conversation_buffer.hpp (MEDIUM) - FIXED** `1732c4c11`.
   Include restored (alphabetical, where the base had it). The header's own `std::getenv`/`std::atoll`
   calls are untouched; a TU of the header alone passes `-fsyntax-only`.

3. **LOW, numa_bind rounded the page-alignment END down - FIXED** `d668b691c`.
   Took the review's first option: the END rounds UP now (`(p + bytes + page - 1) / page * page`),
   which is exactly the kernel's own length rounding - for the page-aligned bases the SAGUARO_NUMA_PLACE
   callers pass (layer.cpp:627/808) a bound range means what it meant before this branch, and the
   EINVAL fix (unaligned allocator bases) stands. The comment tells the story. Probe
   (scratch/bind_probe.cpp, CPU, this box): page-aligned base with a non-multiple span -> 0, 16-byte
   aligned base -> 0 (was EINVAL pre-branch), sub-page range -> refused. platform_numa_test green.

4. **LOW, memcpy_jobs_pooled catch-all could clear P.jobs under the running workers - FIXED** `4050114a6`.
   Took the review's second option: the catch releases the pool (`jobs.clear(); busy = false`) only when
   `finished == active` - every worker has reported, or the throw is the intended one from the worker-creation
   loop before any batch woke. Mid-batch (throwing wait/beat, OOM-class) the pool stays claimed: a second
   caller would otherwise take it and overwrite the vector under the first batch's memcpys; later copies
   fall to the fresh-thread path, which never corrupts a running batch. `finished`/`active` are read under
   P.mu, which every path into the catch still holds. conversation_host_copy_test 15 checks after the change.

5. **NIT, copy_pool_threads() read workers.size() without the lock - FIXED** `6c22a2add`.
   `std::lock_guard(P.mu)` in the accessor. Only call site is the test at a quiescent point, so no
   deadlock path; conversation_host_copy_test 15 checks.

6. **NIT, MPOL_MF_MOVE hardcoded as 2ul - FIXED** `174bf90d6`. `numa.cpp` uses the constant from the
   `<linux/mempolicy.h>` it already includes. platform_numa_test green.

7. **NIT, throwing emplace_back in memcpy_jobs_on_threads (pre-existing) - NO CHANGE, by design.**
   The review itself records this as moved verbatim with the stated intent (the spawned path stays the
   11-19 worker as-is; only the pool got throw handling). Fixing it would rewrite the old worker the
   off-path is supposed to byte-match; left.

8. **NIT, commit labels skip 5 - NO CHANGE.** A numbering artifact in history already made; amending
   or reordering published commits to relabel six commits is worse than the cosmetic gap. Noted here so
   the sequence reads: steps 1,2,3,4, SETTINGS/DIVERGENCE rode step 4, 6 = report, then this fix pass.

## CPU runs (fresh configure scratch/build-fix, -DSAGUARO_BUILD_CONVERSATION_TESTS=ON, one module at a time)

conversation_host_copy_test 15 · park_numa_test 12 (2 nodes) · conversation_cache_test 4841 ·
conversation_split_failure_test (8/12/16 failure cases) · conversation_file_test 241 ·
conversation_memory_test 45 · park_policy_test 76 · platform_numa_test ok · numa_cpus_test ok ·
park_copy_bench target builds (not run). All at the final tree.
`tools/check_hip_compat.py` + `tools/test_hip_compat.py` (5 tests): OK.
`-fsyntax-only` clean (stub CUDA headers, scratch/cuda_stub): conversation_snapshot.cpp (CUDA shape and
`-DSAGUARO_GPU_METAL`), generate.cpp, park_numa.cpp, and the conversation_buffer.hpp header alone.
numa_pool_test / pool_affinity_test (named in the REPORT's list) are not targets of this CPU-only
configure - they sit behind SAGUARO_BUILD_TESTS / SAGUARO_NATIVE_EXPERTS and their sources are
untouched by the branch and by this fix pass; the review's re-run list matches the scope above.

## GPU tests for the manager (unchanged, the REPORT's/REVIEW's list endorsed)

1. `SAGUARO_RESTORE_BATCH=1` A/B on the live box: same parked conversation, compare `sess_ms` on
   `sess_event=restored`; expect `sess_copy_batched=13` and `batched 13 layers` in the split note;
   tokens bit-identical.
2. `SAGUARO_PARK_NUMA=1` A/B: park->restore cycles on a pinned serve thread; compare restore `sess_ms`
   and parked-byte locality; `sess_blocks=` rides the parked line.
3. Both together, then `SAGUARO_PARK_FAST=0` (off path must match the pre-change logs exactly).
4. Conversation checkpoint save/restore A/B unchanged; watch which node the copy pool's workers inherit
   under `SAGUARO_NUMA_PLACE` pinning.
Plus the one thing no Linux box can check: **the Metal build itself** (`strata`/saguaro-qfn must link
now that park_numa.cpp joins the host source list; finding 1 was only statically provable here).
