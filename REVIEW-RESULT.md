# X3 review (local agent) — QFN conversation-restore speed

FIX-FIRST — the default-off CUDA path is sound and every named CPU test passes here, but the diff
breaks the Metal build in two ways, both one-line fixes (findings 1-2).

Scope: `git diff 9370bb0478a443ae99b4dad8af96a8d151a03b10..HEAD` (17 files, +1077/-53), against
PLAN-x3-qfn-restore-speed.md and REPORT-x3-qfn-restore-speed.md. No code edited; no GPU touched.

## Findings by severity

1. **MEDIUM — the Metal engine no longer links: `park_numa.cpp` is in no Metal source list.**
   `generate.cpp` calls `strata::core::park_numa_enable` (engines/qfn/src/program/generate.cpp:5835)
   and `strata::core::park_numa_on` (engines/qfn/src/program/generate.cpp:11752, the parked-INFO
   block — not inside any `#if`) **unconditionally**, and the Metal backend compiles this very file
   into its `strata` executable (engines/qfn/metal/CMakeLists.txt:127). Both symbols are defined only
   in `src/core/park_numa.cpp`, which the diff adds only to the CUDA/HIP `strata_core`
   (engines/qfn/CMakeLists.txt:453) and to the CPU test target (:161). The Metal host source list
   (engines/qfn/metal/CMakeLists.txt:92-105) gained nothing — its NUMA line (:102) still lists only
   `numa.cpp numa_cpus.cpp`. The Metal link fails with undefined references. Fix: add
   `${S}/core/park_numa.cpp` to `SAGUARO_METAL_HOST_SOURCES` (park_numa.cpp itself is Linux-guarded
   and would simply stay off there). The plan allows it: "Metal untouched unless stated" — as merged,
   Metal is not just stated, it is broken. Not testable on this box (no macOS toolchain); the static
   reference is provable.

2. **MEDIUM — `conversation_buffer.hpp` uses `std::getenv`/`std::atoll` but this diff removed its
   `<cstdlib>`.** The include was dropped (diff hunk: `-#include <cstdlib>`,
   engines/qfn/include/strata/core/conversation_buffer.hpp:5-15) while `parked_block_pool_cap()`
   still calls `std::getenv`/`std::atoll` (conversation_buffer.hpp:26-27; the base had
   `<cstdlib>` at its line 8). It compiles here only because libstdc++ transitively leaks the
   declaration (verified: a TU that includes only this header passes `g++ -fsyntax-only`) — a
   toolchain without that leak (clang/libc++ — exactly the Metal host's toolchain, finding 1) can
   fail to compile the pool header every engine target includes. Fix: restore `#include <cstdlib>`;
   it is unrelated to this feature either way.

3. **LOW — `numa_bind`'s page-alignment also rounds the END down, changing existing behaviour for
   page-aligned-but-not-page-multiple ranges.** engines/qfn/src/platform/numa.cpp:131 rounds the end
   inward; the kernel's mbind previously rounded the length up (it only rejects an unaligned
   start). Existing callers `layer.cpp:627/808` (SAGUARO_NUMA_PLACE, off-feature path) pass
   page-aligned bases with spans that need not be page multiples: their last partial page now keeps
   the old policy where before it was bound. Likely nil impact (the spans are MiB-sized), but it is
   a silent semantic change beyond the stated EINVAL fix. Either round the end up (the kernel
   accepts it once the start is aligned) or say so in the comment.

4. **LOW — `memcpy_jobs_pooled`'s catch-all can clear the jobs list under the running workers.**
   engines/qfn/include/strata/core/host_copy.hpp:148-152: the `try` covers everything after
   `P.busy = true`, so an exception thrown after `P.work.notify_all()` (a throwing `wait_for` or
   `progress_beat` — OOM-class only) runs `P.jobs.clear(); P.busy = false;` while pool workers may
   still be reading `P.jobs` in `pool_worker_body`, and a second caller can then take the pool and
   overwrite the vector mid-copy — UB. The intended catch point (a thread this process cannot
   create) is the worker-creation loop only; wrap that, or clear only when `finished == active`.
   Unreachable in practice; the pool logic itself was otherwise checked line by line and is sound
   (generation/active/finished all under one mutex, `busy` checked and set under the same lock, no
   missed wakeups — predicate waits, notify under lock; no worker can read a stale `P.jobs` because
   `jobs.clear()` happens-after every worker's `++finished`).

5. **NIT — `copy_pool_threads()` reads `workers.size()` with no lock**
   (host_copy.hpp:91): a data race if ever called while a caller grows the pool. Test-only use at a
   quiescent point today (conversation_host_copy_test.cpp:118-125).

6. **NIT — `MPOL_MF_MOVE` is hardcoded as `2ul`** (numa.cpp:137) although the file includes
   `<linux/mempolicy.h>` at line 14 — use the constant.

7. **NIT — pre-existing, not introduced:** a throwing `emplace_back` in `memcpy_jobs_on_threads`
   (host_copy.hpp:34-43) leaves joinable threads in a `vector<thread>` whose destructor terminates —
   the 11-19 worker moved verbatim; the pool path got the throw handling, the spawned path was left
   as it was, which is the stated intent.

8. **NIT — commit labels skip 5** (steps 1,2,3,4,6): the SETTINGS/DIVERGENCE rows rode the step-4
   commit and step 6 is the report. Cosmetic.

## Checked clean (brief criteria)

- **Feature OFF is unchanged**: the per-part restore loop is untouched (conversation_snapshot.cpp:491-499,
  :529-537); `transfer_jobs`/`host_copy_threaded` with `batched=false` reach the verbatim
  `memcpy_jobs_on_threads`; the pool and the INFO fields are behind `restore_batch()` /
  `park_numa_on()`; the off-format printf branches are byte-identical to the old lines
  (generate.cpp:11746-11759, :21944-21948); `snapshot_split_note` appends only when `batched > 0`
  (conversation_copy.hpp:227-228); pool take/give with null hooks reproduce the old LIFO
  (conversation_buffer.hpp:71-97; park_numa_test pins `pc == pb`).
- **Locks**: `ParkedBlockPool::mu` is never acquired recursively; the only nesting is P.mu →
  this_node's private static mutex (park_numa.cpp:1147-1149, conversation_buffer.hpp:75-76) and no
  path takes them the other way; `bind_local` runs without P.mu; the CopyThreadPool uses one mutex
  with no second lock inside.
- **Threads/stdout**: every INFO line is a single `printf` + `fflush`; the two new startup/first-use
  notes are single `fprintf(stderr)` lines (conversation_copy.hpp:193-194, generate.cpp:5836);
  pool workers only run `memcpy` + the shared beat counter, matching the spawned worker's #2049
  beat shape; the second concurrent caller takes fresh threads instead of queueing (tested).
- **Generated file**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are not in the diff and
  need no change (the engine reads the two env vars itself); no extract owed. `check_hip_compat.py`
  + `test_hip_compat.py` re-run here: OK. Batch path is `#if !defined(SAGUARO_GPU_METAL)`-guarded,
  so HIP compiles it and Metal does not — and `conversation_snapshot_batched_calls` is defined
  outside the guard (conversation_snapshot.cpp:310), so a Metal generate.cpp would resolve it.
- **Tests really exercise the change**: `conversation_host_copy_test` runs the shipped
  `host_copy.hpp` (both wake shapes, beats, thread counts, concurrency, empty list, pool
  grow/reuse/fallback-under-contention, the five-parts gather through `ConversationBuffer`);
  `park_numa_test` runs the shipped pool + hooks (gate, off-LIFO, fresh bind, tags, local-first,
  counter pairing).
- **No paths outside the repo, no secrets** in the diff; `scratch/` (bench runs, probes, this
  review's logs) is gitignored and uncommitted.

## CPU runs here (fresh configure `scratch/build-rev`, `-DSAGUARO_BUILD_CONVERSATION_TESTS=ON`, one module at a time)

conversation_host_copy_test 15 ✓ · park_numa_test 12 (2 nodes) ✓ · conversation_cache_test 4841 ✓ ·
conversation_split_failure_test ✓ · conversation_file_test 241 ✓ · conversation_memory_test 45 ✓ ·
park_policy_test 76 ✓ · `park_copy_bench` target builds ✓ (not run) · `-fsyntax-only`
CUDA-stub clean on `conversation_snapshot.cpp` (CUDA and `-DSAGUARO_GPU_METAL`) and on
`generate.cpp` ✓ · `tools/check_hip_compat.py` + `tools/test_hip_compat.py` OK. All match the
REPORT's numbers.

## GPU tests for the manager (the REPORT's list, endorsed)

1. `SAGUARO_RESTORE_BATCH=1` A/B on the live box: same parked conversation, compare
   `sess_ms` on `sess_event=restored`; expect `sess_copy_batched=13` and `batched 13 layers` in
   the split note; tokens bit-identical.
2. `SAGUARO_PARK_NUMA=1` A/B: park→restore cycles on a pinned serve thread; compare restore
   `sess_ms` and parked-byte locality; `sess_blocks=` rides the parked line.
3. Both together, then `SAGUARO_PARK_FAST=0` (off path must match the pre-change logs exactly).
4. Conversation checkpoint save/restore A/B unchanged; also watch which node the pool's workers
   inherit under `SAGUARO_NUMA_PLACE` pinning (the REPORT's caveat).
