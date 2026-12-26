# REPORT-numa-test-load-142
Changed: platform_numa_test's live check now pins the touching thread to the
target node's allowed CPUs (numa_allowed_cpus_by_node) before first touch,
verifies the affinity mask, and restores the original mask after each node.
No check removed or weakened, no retry/wait added; all exact checks stay.
Cause: an unpinned thread under load runs on the other node and NUMA balancing
moves hot pages mid-memset, so got[node] read 61/64 MiB (history, int-141b).
Files: engines/qfn/src/platform/numa_test.cpp; engines/qfn/CMakeLists.txt
(platform_numa_test now links src/platform/numa_cpus.cpp). No production code.
Tests (CPU only, one at a time): CMake build of platform_numa_test rc 0;
ctest platform_numa_test passed (0.14 s); direct build passed alone and
under taskset -c 0 (pin skipped for the hidden node, check still passes).
Load run: 30/30 passed beside 2 x nproc (40) busy loops, 30/30 with 64 MiB
on each of nodes 0 and 1; load loops stopped afterwards. Unchanged baseline
here passed 30/30 under the same load, so the historic failure did not
reproduce on mangonel in 42 runs; the fix removes its mechanism.
Neighbours: numa_cpus_test ok; gpu_numa_test ok (pinned to node 1, mask restored).
No HIP part (CPU-only .cpp test) and no CUDA target touched: no HIP/CUDA check.
GPU tests left to the manager: none new; full ctest / card runs unchanged.
Open questions: none; if the 61/64 MiB split recurs, capture which pages moved and whether balancing was enabled.
