# REPORT-pool-tests-under-load - pool_tasks_test's timeout and pool_cores_test's order check on the 2-socket E5-2660 v2 box

Base: int-14i (7dba61084). Both failures diagnosed on the box itself (2x Xeon E5-2660 v2, 2 NUMA nodes, HT, 40
logical CPUs, no AVX-2), CPU only. No change to pool.cpp: neither failure is a bug in it.

## What changed

| file | commit | change |
|---|---|---|
| engines/qfn/src/kernels/cpu/pool_cores_test.cpp | 5faeac777 | the default-placement check verified exact core order; with the automatic NUMA split on it now verifies the property it means - every worker core is one of the topology's worker cores (order stays checked when the split is off) |
| engines/qfn/src/kernels/cpu/pool_tasks_test.cpp | 08248e736 | the one-node fake-machine check compared the fake pool against the real host's default pool; the reference is now the pool with the split off (SAGUARO_NUMA_POOL=0), which is what "the split code changes nothing on a one-node machine" means on a 2-node host |
| engines/qfn/CMakeLists.txt | 409a30975 | pool_tasks_test's ctest TIMEOUT 180 -> 1800, with the measurement and the no-hang evidence in the comment (the dc7ed6c39 pattern: a timeout sized for the hardware it runs on) |

## Diagnosis 1: pool_tasks_test's 180 s timeout - slow work, not a hang

What it waits on (read, as the plan asks): the host thread spins in `ExpertPool::wait_parked` (parked_count == n_)
and `ExpertPool::wait_done` (done >= n), pool.cpp:1163-1209; the workers compute rows in `drain` or park on
`epoch_`. Both host waits are bounded by the pool's own stall detector: 60 s without progress aborts the process
with a diagnostic (pool.cpp:1173-1180 and 1200-1207, kStall = 60 s, pool.hpp:302, issue #29).

Evidence it is work and not a hang:

1. The test runs to its end. Measured wall times: 731 s at loadavg ~25 and 955 s at loadavg ~50-64 (both pre-fix:
   they reached the end of the test and returned 1 at the one-node check below, after the full n = 1 / 7 / 513
   loop), and after the fixes 814 s at loadavg ~52 with rc 0 - the full test including the stage-pool section,
   which no 180 s run ever reached. A hang does not complete.
2. The 60 s stall detector never fired in any of those runs - nor in any of the five verification runs. A real
   pool deadlock (the issue #29 kind) aborts loudly within 60 s; nothing aborted.
3. Sampled stacks (gdb, three samples 25 s apart, at loadavg ~50-64): the worker threads are inside
   `ggml_vec_dot_q4_0_q8_0` under `native_gu_rows` / `native_down_rows` under `drain` - computing - and the host is
   inside `wait_done` under `run_phase`. Legitimate wait with a working worker, not a deadlock.
4. The time scales with load the way compute-bound work does: 731 s -> 955 s (1.31x) from loadavg ~25 to ~50-64.
   (The plan's "low and high load": the box's own load from the other agents spanned 19-64 across the measurement
   window; no load of my own was added, the box serves other work.)

Why it is slow on this box: the CPU has no AVX-2 (Ivy Bridge-EP). The expert-row dispatch (native_expert.cpp:291-418)
reaches iq512 only on AVX-512, iq256 only on AVX-2, and iq128 covers only the IQ types (18/21/22, iq_avx1.cpp:496);
Q4_0 - the test's default format - is none of those, so its gate/up and down rows fall through to ggml-cpu's
generic vec_dot (native_expert.cpp:406-418), which runs at roughly 2 GMAC/s a core here.

Where the time goes (timestamped run): the n = kMaxSplitMulti+1 = 513-expert section is ~94% of it (its main loop
~452 s plus its split section ~453 s at loadavg ~50-64): 513 experts x up to MAXT=64 tokens (~11.8k tokens) per
run, run ~120 times across the pool configurations. The n=1 section takes ~1 s, n=7 ~45 s, the Linux and fake-sysfs
sections ~5 s. On a machine where the Q4_0 kernels vectorise (AVX-2 or better) the same test fits 180 s; on this one
it needs 12-16 min.

The fix and why it is not hiding a hang: the ctest timeout is not this test's hang guard - the pool's 60 s stall
detector is, and it aborts loudly. The 180 s bound only ever measured legitimate work against a machine the test was
not sized for. 1800 s covers the measured worst (955 s at loadavg ~50-64; the plan's window reaches 80) with ~2x
margin. The alternative - shrinking the test's workload to fit 180 s - was considered and rejected: the 513-expert
section's floor is ~2 min at any token width, and every reduction that fits 180 s drops real coverage (the
wide-token experts at the kMaxSplitMulti batching boundary, or pool configurations from the 28-configuration
matrix). That is a coverage decision for the manager; noted under open questions.

## Diagnosis 2: pool_cores_test's topology-order failure - a test assumption, not a pool.cpp bug

The failure: "default: the workers sit on the topology's cores, in its order" - the pool placed its 2 workers on
logical processors 1 and 10 while `detect_cpu_topology(true)` lists 1 and 2 first.

The cause: on this 2-node box, with nothing set, the 0.2.2 automatic NUMA pool switches on ("NUMA pool on: 2 NUMA
nodes found", pick_numa_pool -> Auto, numa_pool.hpp) and `interleave_cores` (pool.cpp:791-807) reorders the worker
cores round-robin over the NUMA nodes, so any worker count below the core count spans the nodes evenly. That is the
documented contract: pool.hpp:241 - worker_cores() "SAGUARO_NUMA_SPLIT reorders them: interleave_packages"
(interleave_packages, pool_plan.hpp:336). The pool's ordering is correct; the test's exact-order check assumed a
machine the split never reorders (one socket / one node).

The fix verifies the property the test means: with the split on (pool.numa_slices() > 0) every worker core must be
one of the topology's worker cores - the placement is still the topology's, one per physical core, the host's left
out (those two checks are order-independent and unchanged); with the split off the exact order is still checked.
On a one-node host the branch taken is exactly the old check.

The same class of assumption in pool_tasks_test (found by running the test to completion once the timeout stopped
killing it): "a one-node fake machine changed the pool's workers or cores" - the fake one-node machine's default
pool was compared against the real host's default pool, which on this box runs the automatic split ("default pool
under the split: 18 workers on 2 socket(s)", cores interleaved). The reference is now the pool with the split off
(SAGUARO_NUMA_POOL=0) - on a one-node host that is Unchanged and silent, so the check is exactly the old one there;
on a 2-node host it checks what the comment says: the split code changes nothing on a one-node machine.

## Tests run and results (all CPU-only, on the box, at its normal load)

- pool_cores_test 5x in a row (loadavg ~41): 5/5 rc 0, "pool_cores_test: OK".
- pool_tasks_test 5x in a row (loadavg 24-52 across the runs): 5/5 rc 0 - 731 s, 660 s, 896 s, 750 s, 674 s;
  every run "760 bitwise comparisons passed, 192 of them in NUMA-split mode (0 with modes 0-4 interleaved)" (the
  interleaved section needs AVX-512 VBMI and skips on this box). The worst run (896 s) is well inside the new
  1800 s bound.
- pool_tasks_test end-to-end verify run after the fixes (loadavg ~52): rc 0, 814 s, "760 bitwise comparisons
  passed, 192 of them in NUMA-split mode" - including the stage-pool section (two pools, 200 iterations each) that
  no run under the 180 s timeout ever reached.
- qfn ctest (the full suite, -j4, loadavg ~43 at the start): 146/146 - 100% tests passed, 0 failed, 4 skipped
  (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2 - the suite's own skip returns),
  total 652.90 s. pool_tasks_test passed inside the suite in 647.58 s (under -j4 contention, inside the new
  1800 s bound); pool_cores_test, pool_test, pool_plan_test, pool_affinity_test, pool_stress, numa_pool_test,
  numa_cpus_test, gpu_numa_test all passed. Before the fixes this suite could not pass: pool_tasks_test was killed
  by its 180 s timeout mid-n=513 and pool_cores_test failed its order check.
- Pre-fix baselines on this box (this run's scratch): pool_cores_test rc 1 (the order failure above);
  pool_tasks_test rc 1 at 731 s (the one-node failure, after the full n loop - the 180 s ctest runs never got this
  far, they were killed mid-n=513).

## GPU tests owed to the manager

None run here - no CUDA/HIP binary, no engine, no nvidia-smi; the build is CPU-only (configured without CUDA; the
agent has no nvcc on PATH). gpu_numa_test (the policy-only NUMA test) passed in the ctest; the GPU-side expert
tests are not registered in this CPU-only configure, so none could run. The card-side owed list is unchanged from
the base: whatever the manager runs on the cards.

## Open questions

1. The timeout raise vs a smaller workload: 1800 s makes the test pass as written on slow CPUs. If the manager
   would rather keep 180 s, the test's n=513 section needs its token width or the configuration matrix cut - a
   coverage decision, not made here.
2. platform_numa_test is the known load-flaky NUMA test on this box (REPORT-p4-unit-1: passed under -j4, failed
   alone); the plan does not name it. It passed in this run's ctest (-j4, loadavg ~43) and was not separately run.
3. The modes 0-4 interleaved section of pool_tasks_test needs AVX-512 VBMI and skips on this box (printed); its
   coverage is owed to a VBMI machine, as before.

## House rules

CPU only; no GPU/engine/nvidia-smi. Only the plan's named test modules were run (the two tests, the qfn ctest),
one at a time. No path outside the worktree read, listed or written; scratch/ for temp files and logs. Committed
after each step; named-path adds, no git add -A; no attribution trailers; no sub-agents; no questions asked.