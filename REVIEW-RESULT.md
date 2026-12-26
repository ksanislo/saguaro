# Review: numa-test-load-142

MERGE-WITH-NITS

Diff reviewed: `9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (2 commits: `e8bb76b691`, `c39191d923`). Only `engines/qfn/src/platform/numa_test.cpp`, `engines/qfn/CMakeLists.txt`, and `REPORT-numa-test-load-142.md` changed.

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Find the assertion depending on timing / thread placement / page placement | done (`e8bb76b691`: pin before first touch, `engines/qfn/src/platform/numa_test.cpp:61-72`) |
| 2 | Test the code, not the load: no waits added, no checks removed | done (`e8bb76b691`: all pre-existing CHECKs retained; exact `got[node] == bytes` at `numa_test.cpp:98`; no sleep/retry) |
| 3 | Run 30 times beside 2 x nproc busy loops, stop them, write the count in the report | done (`c39191d923`, REPORT lines 13-14: 30/30); re-verified by reviewer: fixed 30/30 under 40 loops |
| 4 | CPU tests that fail without the change | done: reviewer-built baseline from `9cb6cab422` failed 1 of 30 under the same 40-loop load (`got[node] == bytes`, node 1 read 63 MiB); fixed build passed 30/30 |
| 5 | Finish with `REPORT-numa-test-load-142.md` (20 lines) | done (`c39191d923`: exactly 20 lines) |

## Findings

No blockers.

### Nits

- N1: `engines/qfn/src/platform/numa_test.cpp:73-75` — `cpu_set_t now` is read by `CPU_COUNT` even if `sched_getaffinity` fails, because `CHECK` is non-fatal. Initialise with `CPU_ZERO` or guard the readback. Unreachable in practice with the given size, but undefined on that failure path.
- N2: `engines/qfn/src/platform/numa_test.cpp:71-72` — `pinned = true` is set even when `pin_this_thread` fails, so the restore at `:88`/`:101` runs needlessly (harmless, but the flag should record success). Likewise, if `have_orig` is false (`:66`) a successful pin is never restored; harmless here as the process exits after the loop, but the restore condition hides that.
- N3: `REPORT-numa-test-load-142.md:14-16` — the claim that the unchanged baseline passed 30/30 under the same load and the historic failure did not reproduce is not reproducible as stated: the reviewer's baseline run failed 1 of 30 (node 1, 63 MiB). Correct the report wording at merge; the fix itself is unaffected.
- N4: Neighbour claims in `REPORT-numa-test-load-142.md:17` (`numa_cpus_test`, `gpu_numa_test`) were not re-run: the plan names only `platform_numa_test`, and only that module was run, one at a time.

## Checks run by the reviewer (CPU only, no GPU)

- Build: CPU-only CMake configure (`SAGUARO_ENABLE_CUDA=OFF`, `SAGUARO_ENABLE_HIP=OFF`), `platform_numa_test` built with `-j6`, rc 0 (`engines/qfn/CMakeLists.txt:2520` now links the pre-existing `src/platform/numa_cpus.cpp`).
- `platform_numa_test`: pass alone, pass under `taskset -c 0` (pin correctly skipped for the hidden node, checks still pass), 30/30 under 2 x nproc (40) busy loops, loops stopped afterwards.
- Baseline (base-commit sources built under `scratch/` only): 29/30 under the same load — the failure the pin removes.
- CUDA/HIP: no check needed, not deferred. The diff touches no `.cu`/`.cuh`/HIP code and no CUDA target; the only changed target is the CPU-only `platform_numa_test`. The CPU-only `.cpp` files have no HIP part.
- Feature OFF / production behaviour: no production code changed (test + its CMake line only), so production paths are byte-identical. `serve/qfn_engine.py` untouched.
- Locks/threads/stdout: single-threaded test, no locks added; `CHECK` writes to stderr and `printf` to stdout as before.
- No card-product-name decision (D-069 clean); no new absolute paths or secrets (the `/sys` reads are in pre-existing `engines/qfn/src/platform/numa_cpus.cpp`).
- GPU work left to the manager: none new. Full `ctest` / card runs unchanged.

Rules checked: none touched (SPEC-saguaro.md absent from this worktree; D-069 checked — no card-product decision).
