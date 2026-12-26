# host-encode-stop-142 report
- Step 1 (9fcc49344c): `abandon` flag threaded through `vision::Tower::encode`, `pixtral::Tower`,
  `NcTower`, `HostLoop::encode_loop`, toy and Glimmer synthetic towers; checked per block/picture, so
  a cancel ends the encode, frees the row and removes the `.sve` answer file.
- Step 2 (cccb6e020a): `HostLoop::pic_waiting()` excludes encode-waiting rows from the `runs` count in
  `hold()`, so they no longer reset the stuck clock or hold up other chats.
- Step 3 (11005183c6): `pixtral.cpp` splits matmul rows, norms, rope, attention jobs and elementwise
  ranges across `threads` (0 = `hardware_concurrency() / 2`, the lane count); per-element order kept.
- Tests: `nemochonk_vision_test` 216 checks ok (abandon preset/mid-encode, 1 vs 4 vs default threads
  bit-identical on merge 1/2, f32 and bf16); `host_pictures_test` OK (cancel without gate release, next
  picture completes, no `.sve` left; gate-held encode plus short text row ends via `memory_ends`);
  `nemochonk_vision_seat_test` passed via ctest (fixtures); `glm_vision_test` 232 checks ok.
- Step 1/2/3 tests were verified to fail on the pre-change code (step 2 by reverting `hold()` only).
- GPU tests left for the manager: none were run (CPU only); `pixtral.cu` and HIP/CUDA sources untouched,
  so no HIP syntax check or CUDA build was needed.
- Open questions: none blocking; the abandon stop is within one block, not instant, by design.
- Files: `include/saguaro/model/model.hpp`, `runtime/sched/{include/saguaro/sched/host_loop.hpp,src/host_loop.cpp}`,
  `models/nemochonk/vision/pixtral.{hpp,cpp}`, `models/nemochonk/model/nc_vision.{hpp,cpp}`,
  `models/glimmer/vision/glm_vision.{hpp,cpp}`, `app/model_host/tests/{host_pictures_test.cpp,toy_family.*}`,
  `models/nemochonk/tests/vision_test.cpp`.
- Commits: 9fcc49344c, cccb6e020a, 11005183c6 on `saguaro/q1-host-encode-stop-142`.
