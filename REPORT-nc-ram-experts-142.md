# REPORT-nc-ram-experts-142

Base: `saguaro/q1-merge-142a` (HEAD cb7477162d). CPU only: no GPU test binary, engine,
or nvidia-smi was run. Steps 1-2 are in models/nemochonk/ref/ram-experts-trace-142.md
(3d45a842e7); step 3 is 9134af73d6.

## What changed

Step 3 only - the lane's expert work is row-split, QFN's `run_split`
(engines/qfn/include/saguaro_qfn/kernels/cpu/pool.hpp:252-256, "rows of every expert across all
threads (bitwise the same as run)") ported to NemoChonk's lane:

- models/nemochonk/model/nc_model.cpp:1789-1812 - `lane_threads()` now reads
  `NEMOCHONK_LANE_THREADS` once (test / A-B knob, >= 1); new `lane_split_on()` reads
  `NEMOCHONK_LANE_SPLIT` once and prints one log line when on. `NEMOCHONK_LANE_THREADS` also
  changes the whole-expert (split-off) arm when set, so the off-by-default path is unchanged
  only when that variable is unset.
- models/nemochonk/model/nc_model.cpp:1906-2021 - when the switch is on and the expert types
  are lane rows types, `moe_start`'s `work()` claims (expert, pick-group, 256-row chunk)
  instead of whole experts: an up phase over the ffn rows, a `std::barrier`, then a down
  phase over the latent rows. Up outputs go to a work-local `upbuf` (T x k x ffn floats,
  freed when `work()` returns; no card buffer). The file-tier `stage` stays worker-local
  (one expert's bytes cached per worker). The whole-expert arm, the non-rows `lane_pick`
  arm, and the `NEMOCHONK_LANE_POOL` dispatch are unchanged. `moe_lane_pool.hpp` untouched.
- models/nemochonk/CMakeLists.txt:459-474 - four ctest entries on the fake-model test:
  split (default workers), split with 1 worker, split with 2 workers, split on the pool.
- models/nemochonk/ref/ram-experts-trace-142.md - step 1-2 trace (committed separately).

Bit-identical: rows are independent, each row accumulates in block order inside
`lane::up_tier`/`down_tier` (moe/moe_cpu_lane.cpp:177-191, moe_lane_kern.inc), and every
output element is written by exactly one chunk. The only new rounding risk is none: no
reordering, no shared accumulator. Verified by the tests below.

## Tests run (CPU only, `nice -n 10`, build in scratch/build, CUDA/HIP off)

- `nemochonk_lane_pool_test`, `nemochonk_moe_cpu_lane_test` - passed (moe_cpu_lane:
  row windows, all tiers, bit-for-bit vs the core).
- `nemochonk_model_place_fake_test` (837 checks, 0 failed) - the baseline arm, plus the
  four split entries above (default / 1 / 2 / pooled workers): all passed. The residency
  section of the test runs all-VRAM, 8-VRAM + RAM tier, all in RAM (`vram_experts=0`,
  `ram_experts` default -1: 48 of 48 experts in RAM, `lane_ram > 0`, `lane_file == 0`),
  warm profile, give-way to file tier, and 4-card layer split - so 1, 2 and many threads,
  no experts in RAM, all in RAM, and file-tier misses all produce the single-card logits
  bit for bit under the split.
- Scratch micro-benchmark (scratch/lane_timing.cpp, not committed): one IQ2_XXS expert
  768->4096->768, whole-expert claim vs row-split claim, outputs memcmp-identical in all
  three runs. One measurement, `nice -n 10`, this PC (20 CPUs by affinity): 1 worker,
  1 pick: whole 10.9 ms vs split 11.4 ms (split's overhead, no parallelism to use);
  10 workers, 1 pick: whole 15.4 ms vs split 4.1 ms; 10 workers, 8 picks: whole 126.1 ms
  vs split 39.3 ms. The whole-expert arm is single-threaded for one expert, which is the
  P40's one-thread-at-100% shape.

No HIP or CUDA check: the change touches only host C++ (nc_model.cpp, CMakeLists.txt);
no `.cu`/`.hip`/`.cuh` file changed, so no HIP `-fsyntax-only` and no CUDA target apply.
The full `hip_syntax_check.py` sweep was not run (integration's job, per ref/RULES.md:4).

## Step 5: the rest, in order (estimates)

1. Turn `NEMOCHONK_LANE_SPLIT` on by default only after a card A/B (P40 step ~312 ms,
   gfx1201): expect the lane share (est. ~1/3 of a P40 step at 4,246 RAM experts) to fall
   toward 1/8 of its single-expert time; reads are PCIe-bound and should move little.
2. Vector IQ/K-quant lane rows (QFN engines/qfn/src iq256/kq kernels; moe_cpu_lane.cpp:182
   is still scalar qrow_dot for every Q8_K-activation type - the largest single win left,
   est. 2-4x the lane on UD-IQ2_XXS, the P40 file).
3. Consume `NcPlacement::lane` (nc_place.hpp:567) and bind lane workers to the NUMA node
   that holds the RAM tier (run_main.cpp never sets `cpus_per_node`); first-touch the RAM
   tier on the lane's nodes instead of the bind thread (nc_experts.cpp:372-378).
4. Pool the workers by default (`NEMOCHONK_LANE_POOL`) once split is measured, and size
   them by physical cores on the host's socket (QFN pool_plan.hpp), not
   `hardware_concurrency()/2`.
5. Prompt reads: parallelise `stream_in`'s single copy thread (nc_model.cpp:1984) over the
   pinned-ring halves, and lower `kStreamMinRows` past the cap's reach; est. PCIe-bound,
   up to ~2x the copy phase on wide hosts.
6. Revisit `moe_front`/`moe_back` on the CPU backend (nc_ops_cpu.cpp:264, 334 - single
   thread) only if a CPU-only host is a target; on card builds these are GPU launches.

## What still needs a card (manager)

- A/B `NEMOCHONK_LANE_SPLIT=1` vs off on the P40 (UD-IQ2_XXS, 4,246 experts in RAM):
  decode step ms and a 2,000-token read; confirm logits unchanged on the first steps.
- Same A/B on the RX 9070 XT (gfx1201), single card, then two chats.
- With the pool on (`NEMOCHONK_LANE_POOL=1`) + split, same two measurements; the pool's
  2 ms spin vs the step's gaps.
- `NEMOCHONK_LANE_THREADS` sweep (1, 2, 4, all) on the P40 host to find its physical-core
  count's knee before step 5.4 hard-codes a plan.
