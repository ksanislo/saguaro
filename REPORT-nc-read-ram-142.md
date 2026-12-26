# REPORT-nc-read-ram-142

Base: `saguaro/q1-nc-lane-vector-142` (5c01fdd70a). CPU only: no GPU test binary, engine, or
nvidia-smi was run; no card was loaded. Steps 1-2 are in
models/nemochonk/ref/read-ram-142.md (af79901b95).

## What changed

**Steps 1-2 (analysis, `models/nemochonk/ref/read-ram-142.md`)**

- A read is 512-token passes (`read_pass()`, nc_model.cpp:2542-2551, capped at
  `kPickRows` whenever a layer is not fully resident), and `stream_in` streams a layer's
  distinct non-resident experts only when their count is at most `kStreamCap` = 64
  (nc_place.hpp:1082; nc_model.cpp:2062) - all-or-nothing. On the P40 (~30 % of picks
  non-resident, ~150-500 distinct misses a layer at 5,120 picks) essentially every MoE layer
  falls to the CPU lane: PCIe carries 0 expert bytes and the read is scalar-lane-bound
  (~91 s a chunk vs a ~0.57 s PCIe floor for IQ2_XXS at 12 GB/s; 364 s for 1,941 tokens).
- The same expert crosses again every chunk: the two-turn stage buffer is overwritten and the
  VRAM pool is refilled only at a quiet point, bounded at 64 swaps (`refill()`,
  nc_experts.cpp:423-460). Distinct experts saturate by ~150 tokens, so a larger chunk
  amortises the per-layer load but does not reduce distinct counts.
- Copies overlap only the layer's own mixer; `moe_finish` joins the copy thread before
  `moe_experts` (nc_model.cpp:2123, 2155), and the single copy thread serialises
  `host_rows` -> pinned `memcpy` -> `h2d_async`, syncing every 8 experts.
- QFN (the reference): streams *all* non-resident experts at T >= 1024 in a fixed order
  through a 384-1024-slot ring with a separate issuer thread running ahead of the consumer
  (engines/qfn/src/prefill/prefill.cpp:231, 280-377, 4122-4176, 4205-4252), auto chunks up
  to 8,192, and a measured CPU share for staged chunks below 1024 (prefill.cpp:238-267,
  5097-5178). NC ports the staged-walk shape but not the stream-all, issuer, or share.

**Steps 3-4 (code, 38acb51a51) - one change: partial streaming**

`NEMOCHONK_STREAM_PARTIAL` (off by default; one log line when on, nc_model.cpp:
`stream_partial_on()`), gated on `!ops::moe_read_ready()` (the grouped read takes a full
table; a partial layer keeps the lane-only decision there):

- `stream_in` (nc_model.cpp:2050): past the cap it now streams the first `cap` distinct
  misses in first-seen order and leaves the rest null in the table; `j.streamed` names the
  streamed experts, `j.any_lane` stays true, and the stage grows to the streamed count only.
  The copy thread moved from `j.lane` to a new `j.stream` handle (both joined in
  `moe_finish` and in `pass()`'s `Join`).
- The lane's `by_e` grouping skips streamed experts (nc_model.cpp:1897), so each pick is
  computed by exactly one side.
- `moe_finish` partial branch (nc_model.cpp:2153): `moe_put_slots` first, then
  `moe_experts` over the read's tables - every expert kernel skips null-tab experts
  (nc_ops_cpu.cpp:301, moe/moe_gpu.cu:718, tile_kernel `if (!wb) return`), so the two
  writes are disjoint and the numbers are bit-identical.
- Counting: `ExpertStats::stream_copies` / `stream_partial` via `NcExperts::note_stream`
  (nc_experts.hpp), incremented from `moe_start`'s thread.
- Tests: `models/nemochonk/tests/model_place_fake_test.cpp` - a 160-token read (one pass,
  T >= 64) with 8 VRAM experts and `stream_cap = 4`; a new ctest arm
  `nemochonk_model_place_fake_test_stream_partial` (`NEMOCHONK_STREAM_PARTIAL=1`) and the
  default arm both assert the all-VRAM long-read logits bit for bit, and the copy counts
  (on: `stream_copies > 0`, `stream_partial > 0`, lane still ran; off: both counts 0).

## Tests run (CPU only, `nice -n 10`, at most 6 jobs)

Build: `cmake -S . -B scratch/build -DMAYA_BUILD_TESTS=ON -DMAYA_ENABLE_CUDA=OFF
-MAYA_ENABLE_HIP=OFF -DCMAKE_BUILD_TYPE=Release`, target `nemochonk_model_place_fake_test`
(CUDA/HIP off; the fake-card build).

- `ctest -R '^nemochonk_model_place_fake_test$'` - passed (818 checks, 0 failed with the
  switch on in a direct run; 817, 0 failed off).
- `ctest -R '^nemochonk_model_place_fake_test_stream_partial$'` - passed.
- `ctest -R '^nemochonk_model_place_fake_test_split_1$'` - passed (lane-split arm over the
  same residency mixes).
- CUDA: `cmake -S . -B scratch/build-cuda -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DMAYA_BUILD_TESTS=OFF`, target `nemochonk_model` (the only target the change touches)
  - built clean, including `nc_model.cpp` and `nc_ops_gpu.cu`.
- HIP: no check - the change touches no `.cu`/`.hip`/`.cuh` file (host C++ only:
  `nc_model.cpp/.hpp`, `nc_experts.hpp`, the test, `CMakeLists.txt`); the full
  `hip_syntax_check.py` sweep stays with the integration (ref/RULES.md:4).

## Step 5: the rest, in order (estimates)

1. **Stream all non-resident experts (QFN's stream-all) with an issuer thread running ahead
   of the consumer.** The real fix for reads: copies run during every layer's attention, not
   just the MoE mixer, and the cap cliff disappears. PCIe floor ~2-3 s per 2,000-token read
   (IQ2_XXS) vs ~364 s today on the P40 - est. 30-100x on RAM-heavy reads, bounded by GPU
   compute. Needs a byte-budgeted ring booked against the VRAM cache (QFN's `ring_bytes`,
   prefill.cpp:329-357) instead of the separate two-turn stage, plus null-safe handling in
   `moe_read_finish`'s `rd::run` (moe/moe_read.cu:308) or a streamed-only grouped path.
2. **Promote streamed experts into the VRAM pool during the read** (refill-on-read, not only
   at `quiet()`), hottest first, bounded a chunk. Removes repeat PCIe crossings of hot
   experts across chunks; est. 10-30 % of read time once (1) lands, less before.
3. **Parallelise `stream_in`'s single copy thread** over the pinned-ring halves (QFN's
   `Stager`, prefill.cpp:614). Matters when `host_rows` hits the file tier (`pread`,
   nc_experts.cpp:398-399) or the pinned `memcpy` is the limit; est. up to 2x the copy
   phase on wide hosts, ~0 where the bus is saturated.
4. **Let partial streaming run under `moe_read_ready`** once `rd::run` skips null-tab
   experts (same fix as (1)'s grouped path). Until then a card with `MOE_READ` settled on
   takes the old all-or-nothing decision; est. same gain as the switch on the non-read path.
5. **Larger `read_pass` (1,024-2,048) once (1) exists** - scratch is already planned at
   `max_chunk`, and distinct counts saturate by ~150 tokens, so a bigger chunk amortises
   the per-layer load; est. 5-15 % on long reads. Do not do this before (1): with the cap
   it only lengthens the lane-bound passes.
6. **Vector IQ/K-quant lane rows** (QFN iq256/kq kernels; the lane still runs scalar
   `qrow_dot` for every Q8_K-activation type, moe/moe_cpu_lane.cpp:182-191) and lane
   thread sizing by physical cores (QFN `pool_plan.hpp`) - decode and short reads remain
   lane-bound; est. 2-4x the lane (carried from REPORT-nc-ram-experts-142's step 5).

## What still needs a card (manager)

- A/B `NEMOCHONK_STREAM_PARTIAL=1` vs off on the P40 (UD-IQ2_XXS, 4,246 experts in RAM):
  a 2,000-token read's wall time and `stream_copies` / `stream_partial` counts; confirm
  logits unchanged on the first steps. Expect the streamed 64 experts a layer (~12 % of
  picks) off the scalar lane for ~9 ms of PCIe a layer - a few % of a read at first, the
  proof the split is safe before (1).
- Same A/B on the RX 9070 XT (gfx1201), single card, then two chats; and with
  `NEMOCHONK_LANE_SPLIT=1` combined.
- `NEMOCHONK_MOE_READ` settled on/off on both cards: confirm the partial arm stays off
  where `moe_read_ready` is true (log / counts) until step 4 of the list above lands.

## Open questions

- Should the streamed subset be first-seen (current, deterministic) or hottest by
  `NcExperts::use_`? First-seen biases to early tokens' experts; hottest needs a heat
  accessor on `NcExperts` and changes which experts stream as the profile warms. Decide
  after the P40 A/B.
- `kStreamCap` = 64 was invented (nc_place.hpp:1076-1083). With partial streaming the cap
  is now a throughput knob, not a cliff - the card A/B should sweep the per-card
  `stream_width` around 64/128 before any default moves.
