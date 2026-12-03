# X3: QFN conversation-restore copy speed - report

Branch `saguaro/q1-x3-qfn-restore-speed`, per PLAN-x3-qfn-restore-speed.md. Two opt-in switches, default off,
off path untouched; a host micro-benchmark; CPU-only verification. All GPU measurements are the manager's.

## What the restore was doing

The 12-02 live log restored ~2.5 GB parked conversations at 1.2-2.8 GB/s, with the restore's split note saying
`26 threaded / 39 single memcpy`. Reading the path:

- `conversation_kv_restore[_prefix]` (engines/qfn/src/core/conversation_snapshot.cpp) issues ONE transfer_jobs
  call per K/V part: 13 layers x 5 parts = 65 calls per restore.
- Each threaded call (`host_copy_threaded` -> per-call `std::thread` spawn/join, `SAGUARO_SNAPSHOT_COPY_THREADS`)
  syncs its own private stream; calls under the 4 MiB `park_fast` threshold (`SAGUARO_PARK_FAST`, default on) run
  as a single runtime memcpy. The k_scale/v_scale parts (~2 MiB) and the pooled index parts (~256 KiB) are under
  it: 39 single-part calls per restore, `26 x ~8` thread spawns/joins, 26 stream syncs.
- NUMA: parked bytes keep whatever node the parking thread first touched them on; the parked-block pool
  (`SAGUARO_PARK_POOL_MIB`) hands them to whoever parks/reads next, across sockets, and pages never follow the
  reader. The live box is a 2-socket Xeon; the target pool and the serve thread are pinned by
  `SAGUARO_NUMA_PLACE` (QFN entry 16) - the parked host bytes were the other half.

## What changed (commits 36f3ce6e2..277896ab3)

1. **`SAGUARO_RESTORE_BATCH=1`** (off; CUDA side, Metal untouched): each layer's five K/V parts go into ONE
   job list on a persistent `CopyThreadPool` (leaked, threads never re-spawned; busy pool falls back to the old
   fresh-thread path) instead of five calls; sub-threshold parts ride the threads with the big parts. INFO
   `sess_event=restored` gains `sess_copy_batched=<n>` (absent off); the split note gains `batched <n> layers`.
   Same bytes, same order, same waits.
2. **`SAGUARO_PARK_NUMA=1`** (off; Linux multi-node only, single-node boxes say so at startup and ignore it):
   a fresh parked 16 MiB segment gets its placement set (mbind PREFERRED + MPOL_MF_MOVE) to the parking thread's
   node before its first touch; the pool tags each block with its pages' node and a take prefers a same-node
   block for the taker. Placement only - resident bytes never move per-restore. INFO `sess_event=parked` gains
   `sess_blocks=<takes>/<local>/<binds>` (absent off).
   Supporting fix: `numa_bind` now page-aligns its range (the kernel returns EINVAL otherwise - this was silently
   failing for any non-page-aligned pointer) and takes a `move` flag.

Files: engines/qfn/src/core/conversation_snapshot.cpp, src/core/conversation_copy.hpp, include/strata/core/host_copy.hpp,
include/strata/core/conversation_buffer.hpp, include/strata/core/park_numa.hpp + src/core/park_numa.cpp (new),
src/platform/numa.cpp + include/strata/platform/numa.hpp, src/program/generate.cpp, engines/qfn/CMakeLists.txt,
bench/micro/park_copy_bench.cpp (new, off-engine reproducer), src/core/conversation_host_copy_test.cpp (extended),
src/core/park_numa_test.cpp (new), docs/SETTINGS.md, docs/DIVERGENCE.md (QFN entries 17-18).

## Tests run (CPU only)

Dev box: Debian, g++ 14.2, cmake 3.31.6, 2 NUMA nodes, DDR4 - NOT the live card box.
Build: `cmake -S engines/qfn -B scratch/build-cpu -DSAGUARO_BUILD_CONVERSATION_TESTS=ON`.

- conversation_host_copy_test 15 passed, conversation_cache_test 4841, conversation_split_failure_test,
  conversation_file_test 241, conversation_memory_test 45, park_policy_test 76, park_numa_test 12 (2 nodes),
  platform_numa_test, numa_cpus_test, numa_pool_test, pool_affinity_test: all pass.
- park_numa_test run 5x: no flakes after making the pool fixtures deterministic (an untouched block's node probe
  reports the default node, not the bound one - the test touches first).
- CUDA-side compile (no nvcc here): `g++ -fsyntax-only -std=c++20 -DSTRATA_VERSION='"0.0.0-stub"'
  -Iengines/qfn/include -Iscratch/cuda_stub` clean on conversation_snapshot.cpp and generate.cpp.
- `tools/check_hip_compat.py` + `tools/test_hip_compat.py`: OK (no new CUDA names in engine code).

## Off-card numbers (park_copy_bench, dev box; scratch/bench/*.txt)

Shape like the live restore: 13 layers x (k,v 96 MiB + k_scale,v_scale 2 MiB + pooled 256 KiB) = 2.49 GB, 65 parts.

| scenario | GB/s |
|---|---|
| cold, per-part (the 65-call path) | 2.0 - 5.4 |
| warm, per-part | 3.4 - 5.4 |
| one call per restore (single thread) | 0.9 - 2.8 |
| batched per layer, fresh threads | 4.6 - 8.2 |
| batched per layer, on the copy pool | 7.0 - 9.2 |
| batched all 65 parts, one call | up to 10.6 |
| first-touch penalty (untouched pages) | ~30-40 % |

Thread sweep saturates at 8-12 threads for this shape. These are DDR4 dual-socket host numbers: they show the
mechanism (spawns, sub-threshold parts, page placement) but the card's H2D rates are the manager's to measure.

## GPU tests for the manager

1. `SAGUARO_RESTORE_BATCH` A/B on the live box: restore the same parked conversation with the switch unset and
   `=1`; compare `sess_ms` on `sess_event=restored` and the `threaded/single` split note; expect
   `sess_copy_batched=13` and `batched 13 layers`. Same tokens out (bit-identical).
2. `SAGUARO_PARK_NUMA=1` A/B: park -> restore cycles with conversations on a pinned serve thread; compare restore
   `sess_ms` and `numastat`-style parked-byte locality; the parked INFO line carries `sess_blocks=` counters.
3. Both together, then with `SAGUARO_PARK_FAST=0` to see the switches' interaction (off path must match
   pre-change logs exactly).
4. Conversation checkpoint A/B unchanged (serve conversation_save/restore through test_monitor flows).

## Open questions / caveats

- docs/PERF-LEDGER.md and logs/strata/FUTURE-IMPROVEMENTS.md do not exist in this worktree, so the ledger entry
  the plan's conventions expect could not be made; the numbers live here and in scratch/bench/ (gitignored) until
  the card numbers arrive.
- The dev box is not the live box (E5-2660 v2, 2 sockets, DDR3/DDR4 differences, card H2D path untested here).
- `SAGUARO_RESTORE_BATCH` inherits the copy-pool threads' affinity from whoever first built the pool (the first
  restore's thread); on the live box with `SAGUARO_NUMA_PLACE` pinning, check which node that pins them to.
- `sess_copy_batched`/`sess_blocks` are new INFO fields: the serve monitor parses key=value tokens, so extra
  fields are safe, but a strict field-list parser anywhere downstream should be checked on the card pass.
