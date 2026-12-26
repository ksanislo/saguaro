# Fix report — nc-read-ram-142

Against `REVIEW-RESULT.md` (diff `5c01fdd70afaad2246f61ed565cf73f5cacaefe7..HEAD`,
review commit `8a24fb1c82`). One FIX-FIRST finding; no nits were listed in the review.

## Findings

### FIX-FIRST 1 — Data race on `MoeJob::err` when partial streaming runs

Fixed (`d960d23ec0`).

`models/nemochonk/model/nc_model.cpp`:
- `MoeJob` (`:110-113`): the single `std::exception_ptr err` became two slots,
  `lane_err` (written only by the lane work) and `stream_err` (written only by the
  stream thread). Both are reset in `moe_start` (`:1880`).
- Lane work catch (`:2069`): writes `j.lane_err`.
- `stream_in` (`:2123`): the stream thread captures `&j.stream_err`.
- `moe_finish` (`:2161-2162`): joins both threads first, then rethrows `lane_err`
  if set, else `stream_err`. Each exception is now preserved without a concurrent
  write, and the rethrow order is deterministic.

No other code used `j.err` (grep-checked); the behaviour when only one side
throws is unchanged, and the OFF path is unchanged apart from which slot a
failure lands in.

### Nits

None listed in the review; nothing to fix.

## Verification (CPU only, no GPU)

- `cmake --build scratch/build --target nemochonk_model_place_fake_test -j6` — clean.
- `ctest -R '^nemochonk_model_place_fake_test$'` — passed.
- `ctest -R '^nemochonk_model_place_fake_test_stream_partial$'` — passed.
- `ctest -R '^nemochonk_model_place_fake_test_split_1$'` — passed.
- CUDA: `scratch/build-cuda` (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  `MAYA_ENABLE_CUDA=ON`), `nc_model.cpp.o` deleted and rebuilt,
  `cmake --build scratch/build-cuda --target nemochonk_model -j6` — clean.
- HIP: no changed file has a HIP part (only `nc_model.cpp`, a host `.cpp`; no
  `.cu`/`.hip`/`.cuh` touched), so no HIP syntax check applies.

## GPU work left for the manager (not run here)

Unchanged by this fix; still the A/B runs listed in `REPORT-nc-read-ram-142.md:103-113`:
`NEMOCHONK_STREAM_PARTIAL=1` vs off on the P40 and the RX 9070 XT (gfx1201) —
read wall time, `stream_copies`/`stream_partial`, logits unchanged; also with
`NEMOCHONK_LANE_SPLIT=1` and `NEMOCHONK_MOE_READ` on/off.
