# FIX-REPORT - nc-ram-experts-142

Review: REVIEW-RESULT.md (FIX-FIRST). Base for the fixes: a580e036d0.

## Findings

### High - no all-in-RAM split case (plan item 4)

Fixed in 65708785e7. Added a `res_run` in
models/nemochonk/tests/model_place_fake_test.cpp with `vram_experts = 0`
and the default `ram_experts = -1`, asserting `lane_ram > 0`,
`lane_file == 0`, `resident(0) == 0` and `in_ram()` equals the total
expert count (48 in the fixture). The residency section runs under
every ctest arm, so the case now runs under the split default, 1-worker,
2-worker and pooled arms as well as the baseline. REPORT-nc-ram-experts-142.md
corrected to state the mix and the 837-check count instead of the
untested claim.

### Medium - allocations before the try in `split_worker` can skip the barrier

Fixed in 9111c287e5 (models/nemochonk/model/nc_model.cpp). The worker
now allocates inside an outer try; each phase (up, down-quant, down) has
its own try/catch recording the first error, and the outer catch arrives
at any barrier not yet arrived at before returning, so a `bad_alloc`
(and any other pre-phase exception) cannot wedge the pooled or spawned
arms. Phase-completion flags are set before each `arrive_and_wait`.

### Medium - `act_quant` re-run for every 256-row chunk

Fixed in 9111c287e5, by hoisting rather than only recording the cost.
The up activation is quantised once per lane pick before dispatch into
shared `up_ac` / `up_ad`; after the first barrier a distributed
down-quant phase quantises each pick's up row exactly once into shared
`dn_ac` / `dn_ad` (a second `std::barrier` separates it from the down
chunks, as in QFN's `run_split` shape: up rows, intermediate quantisation,
down rows). Up and down chunk loops now read the shared quantisation.
Quantisation is deterministic, so the logits stay bit-identical; the
fake tests below confirm it.

### Low / nits

- `upbuf` comment ("1 MiB a 64-row step"): fixed in 9111c287e5 to
  "10 MiB a 64-row step at 4096 wide" (64 x 10 x 4096 floats).
- `g_lane_split` unsynchronised first read: fixed in f5bd22a2b2.
  `lane_split_on()` and the same-pattern `lane_pool_on()` now use
  function-local statics, whose initialisation is thread-safe; the env
  is still read once and the log line still prints once.
- QFN `run_split` citation `pool.hpp:5527`: fixed in 65708785e7
  (REPORT) and f5bd22a2b2 (models/nemochonk/model/nc_model.cpp and
  models/nemochonk/ref/ram-experts-trace-142.md) to the declaration at
  `engines/qfn/include/saguaro_qfn/kernels/cpu/pool.hpp:252-256`. The
  trace's `moe_start` line was also corrected to nc_model.cpp:1854.
  Other pre-step-3 line numbers in the trace were left: the review
  called them stale but traceable and listed no finding for them.
- `NEMOCHONK_LANE_THREADS` also changes the whole-expert arm: stated
  in REPORT-nc-ram-experts-142.md in 65708785e7 - the split-off path is
  unchanged only when the variable is unset.
- Scratch timing: no committed timing harness added. The original
  REPORT already labels the measurement as a scratch-only micro-benchmark
  with counts and the `nice -n 10` setting; the review's FIX-FIRST fix
  was the all-in-RAM case plus the corrected claim, both done above.

## Tests run (CPU only, `nice -n 10`, scratch/build, CUDA/HIP off)

No GPU was used: no CUDA/HIP test binary, engine, or `nvidia-smi` run.

- `nemochonk_moe_cpu_lane_test`: 3986 checks, 0 failed.
- `nemochonk_lane_pool_test`: 81 checks ok.
- `nemochonk_model_place_fake_test` and the `_split`, `_split_1`,
  `_split_2`, `_split_pooled` arms: 837 checks, 0 failed each. The
  all-in-RAM run reports 48 in the RAM tier, `lane_ram > 0`,
  `lane_file == 0` under every arm.

HIP / CUDA: no check. The branch changes only host C++
(models/nemochonk/model/nc_model.cpp, tests/model_place_fake_test.cpp),
CMakeLists.txt and docs; no `.cu` / `.hip` / `.cuh` file changed, so
there is no HIP `-fsyntax-only` file set and no CUDA target. The
host compilation of `nc_model.cpp` was exercised by the fake-test
build above. The full `hip_syntax_check.py` sweep was not run.

## GPU tests for the manager (not run here)

From REPORT-nc-ram-experts-142.md:73-81 and REVIEW-RESULT.md:106-112:

- A/B `NEMOCHONK_LANE_SPLIT=1` vs off on the P40 (UD-IQ2_XXS, 4,246
  experts in RAM): decode-step ms and a 2,000-token read; confirm
  logits unchanged on the first steps.
- Same A/B on the RX 9070 XT (gfx1201), single card then two chats.
- Same with `NEMOCHONK_LANE_POOL=1` + split.
- `NEMOCHONK_LANE_THREADS` sweep (1, 2, 4, all) on the P40 host.
