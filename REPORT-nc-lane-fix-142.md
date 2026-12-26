# REPORT-nc-lane-fix-142

All five points of ref/SECOND-LOOKS-142F.md section 1 fixed, one commit each. CPU only: no card run, no
model start (ref/RULES.md). Base: saguaro/q1-nc-lane-vector-142 (5c01fdd70a). Branch:
saguaro/q1-nc-lane-fix-142. Nothing blocked.

## What changed

1. **The bound, at production widths** (35085190ee, `models/nemochonk/tests/moe_cpu_lane_test.cpp` only).
   Double-precision references added - `wblock256_double`, `kquant_double`, `iq4xs_double`, `double_ref`
   (the double sum and the sum of |terms|) - and `vs_double`, which checks both the scalar row and the
   `tier()` row against **2e-5 x sum|terms|** at the widths the model really uses: up 768 -> 4096, down
   4096 -> 768 (chained: the down input is the `expert_up` output with the 16.0 clamp), and 1024 -> 1024;
   every Q8_K type (12), five seeds, nt=2.
   Which side is nearer to the truth (measured, probe `scratch/bound_probe.cpp`): on this AVX1 machine the
   **vector row is worse** than the scalar for the wblock256-family types at in <= 1024 (worst 4.1e-6 vs
   3.2e-7 of sum|terms|); at in 4096 they are comparable (both <= 3.8e-7). There is no lane-level sum-order
   fix available: the QFN kernels already accumulate in eight float lanes with an hsum
   (engines/qfn/src/kernels/cpu/native_expert.cpp), and their row stride is tied to the contraction - a
   two-halves call would need the weight rows repacked. Decision: keep the accumulation order as it is, and
   bound against the double sum at 2e-5 x sum|terms| (5x the worst measured vector deviation), replacing the
   old 2e-3-of-the-result bound, which said nothing about the terms.
   Result: **6098 checks, 0 failed**, 8.7 s.

2. **NEMOCHONK_LANE_VECTOR off until its KL check passes** (0ccfaf663a, `moe_cpu_lane.cpp` / `.hpp`,
   `CMakeLists.txt`). `vector_on()`: unset / empty / 0 -> the scalar rows, nothing printed; on -> exactly one
   log line. The exact KL command is written verbatim at `moe_cpu_lane.cpp:259-269`. ctest's
   `nemochonk_moe_cpu_lane_test` now sets `ENVIRONMENT "NEMOCHONK_LANE_VECTOR=1"`, so the vector rows are
   exercised by the test suite while the shipped default stays off.
   Verified: unset run passes 6098 checks with no log line; `=1` prints the one line.

3. **A split worker that fails before the barrier: no hang, no terminate** (c664a49265). New
   `models/nemochonk/moe/moe_lane_split.hpp`: `split_dispatch` does its allocations inside the try, arrives
   on the barrier on every path, always joins the threads it spawned, and records the first failure so it
   reaches the caller with the pool and without; `alloc_fails(worker_id)` is the test hook. The split arm of
   `nc_model.cpp` now calls it. New `models/nemochonk/tests/lane_split_test.cpp` (target
   `nemochonk_lane_split_test`): allocation failure in one worker, both dispatch ways, with a 10 s
   watchdog - **24 checks ok**.
   Sabotage check (a scratch copy that skips the barrier arrival when `!ready`): the test fails with
   `FAIL: spawned, one allocation fails hung (10 s watchdog)`, rc=1 - it catches the defect it guards.

4. **The upbuf comment** (f09bc1906f, `nc_model.cpp`): it now states the size as `T * top_k * fexp` floats -
   8 MiB a 64-row step at top_k 8, 4096 wide, 10 MiB at top_k 10 (the allocation was already right; only
   the comment said 1 MiB and omitted top_k).

5. **The two lazy-init nits** (df5c3b7acf, `nc_model.cpp`): `lane_split_on()` / `lane_pool_on()` read the
   env and log once under `std::call_once` (concurrent first use by two models' step threads can no longer
   race on the write or double-log), and the first `lane_pool_` creation is guarded by a static mutex, so
   even a concurrent first dispatch creates the pool once.

## Tests run (CPU, one at a time, `scratch/build`)

- `nemochonk_moe_cpu_lane_test` - 6098 checks, 0 failed (direct run, and via ctest, 13.88 s)
- `nemochonk_lane_split_test` - 24 checks ok, plus the sabotage check above
- `nemochonk_model_place_fake_test` - pass (13.7 s); the five `..._split*` variants - all pass

## GPU code: compiled, not run (no card here)

- CUDA (sm_75, `/usr/local/cuda-13.1/bin/nvcc`, -j6, nice -n 10, `scratch/build-cuda`): `nemochonk_moe`,
  `nemochonk_model`, `nemochonk_moe_cpu_lane_test`, `nemochonk_lane_split_test` - all rc=0
  (`scratch/build_cuda_*.log`).
- HIP: `tools/hip_syntax_check.py` configured once (`scratch/hip-syntax`, 678 entries in
  `compile_commands.json`); its full sweep was stopped and the branch-changed files were run with
  `-fsyntax-only` and their recorded commands: `moe_cpu_lane.cpp` ok (10 s), `nc_model.cpp` ok (19 s).
  The changed headers (`moe_cpu_lane.hpp`, `moe_lane_split.hpp`) have no HIP part of their own - they are
  covered through those two translation units. The two test files and `CMakeLists.txt` are not in the HIP
  build (`MAYA_BUILD_TESTS=OFF`) - no HIP part.

## What the card run must show (left to the manager)

1. **The KL check** (command verbatim at `moe_cpu_lane.cpp:259-269`): three `nemochonk_model_run` runs -
   `NEMOCHONK_LANE_VECTOR=0` -> `scratch/kl_ref.bin`, `=1` -> `scratch/kl_vec.bin`, `=0` again ->
   `scratch/kl_floor.bin` - with `--devices 0 --vram-experts 0 --ram-experts -1`, a prompt under 64 tokens
   (so the read goes through the lane, not the stream stage) and `--decode 48`; then
   `tools/card_tests/p100_kl.py --ref scratch/kl_ref.bin --test scratch/kl_vec.bin --floor
   scratch/kl_floor.bin`. It must show the vector row's KL against the reference within 1.5x the floor's KL
   (p100_kl's verdict): the vector rows' deviation from the scalar row is at the noise level of a repeated
   identical run. Only when that passes may the default flip (RULES: off until measured).
2. **P40 speed**: re-measure the 304 -> 162 ms a step claim on the card host together with the KL runs.
3. **AVX2 / AVX-512**: re-measure the bound's constant there - this PC is AVX1 only (Xeon E5-2660 v2), and
   those tiers run different kernels. If a worst deviation exceeds 2e-5 x sum|terms|, raise the constant and
   re-run the lane test.

## Open questions

None blocking. The 2e-5 constant is a measured margin on AVX1, pending the AVX2 / AVX-512 re-measurement
above; the split / pool switches stay off until a card measures them (as before this branch).