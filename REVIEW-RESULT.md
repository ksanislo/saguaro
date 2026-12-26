MERGE-WITH-NITS

Review of `git diff f396d4532c2611f0bb9b10e2fb04e86094830ccb..HEAD` (9fcc49344c, cccb6e020a, 11005183c6, report 134565dbde) against PLAN-host-encode-stop-142.md and REPORT-host-encode-stop-142.md.

## Plan conformance

| Item | Status |
|---|---|
| 1. Stop / closed connection ends the encode within a second or two (abandon flag checked per block); row and temp file freed | done (9fcc49344c) |
| 2. A row waiting for its encode does not count as running for the give-way and does not hold up other chats | done (cccb6e020a) |
| 3. Encoder uses several threads (count the host already uses for CPU experts); same output as one thread | done (11005183c6) |
| CPU tests for each, failing without the change; 1 thread vs N threads identical output | done (vision_test.cpp, host_pictures_test.cpp) |
| Do not touch the card-room plan nor caching of encodings | done - neither touched |
| Finish with REPORT-host-encode-stop-142.md (20 lines) | done, with nit - report is 21 lines |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree; no SPEC rule ids apply to the changed code)

## Findings (nits)

- `runtime/sched/src/host_loop.cpp:549-554` - `pic_waiting()` rows still enter the `held` list when they are also `hold.waiting` (e.g. `ensure_cells` short at host_loop.cpp:684 while an encode is in flight), so `stuck_victim` (host_loop.cpp:574) could still end such a row on the stuck clock. The plan's stated requirement - not counting as running - is met; the held-victim path is pre-existing and untested for this combination. Worth a follow-up test, not a blocker.
- `models/nemochonk/vision/pixtral.cpp:284-287` - abandon is checked only at block boundaries, and the mid-encode test asserts < 5000 ms (models/nemochonk/tests/vision_test.cpp:1153), looser than the plan's "within a second or two". A very large single block could exceed that; not demonstrated with real weights here.
- `models/glimmer/vision/glm_vision.cpp:343-431` - abandon is checked per layer / per picture, but no new test exercises it (glm_vision_test still passes with the default nullptr). Low risk: the answer file is written only at the end (line 430), so an abandoned encode leaves no usable file, and encode_loop removes it (runtime/sched/src/host_loop.cpp:865-869).
- `models/nemochonk/vision/pixtral.cpp:45-62` - `parallel_for` has no try/catch around `std::thread` creation; a spawn failure would terminate via unjoined threads. No evidence it occurs; all splits are disjoint rows/ranges, so no data races found.
- REPORT-host-encode-stop-142.md is 21 lines, not the plan's 20.

## Verified

- Feature-off / no-abandon path: `abandon == nullptr` preserves prior behaviour; pixtral's default thread count is `hardware_concurrency() / 2` (pixtral.cpp:66-70), matching `lane_threads()` (models/nemochonk/model/nc_model.cpp:1789-1792). NcTower passes through the flag (models/nemochonk/model/nc_vision.cpp:22-72) and removes partial files.
- Locks/threads: `encode_loop` takes `enc_mu_` only to dequeue, then calls the tower unlocked (runtime/sched/src/host_loop.cpp:849-878); no nested acquire of a non-reentrant lock found. Attention scores are per-chunk scratch now (pixtral.cpp:313), not shared.
- Generated file: `serve/qfn_engine.py` untouched; no file outside the repo and no secrets in the diff. No card-product-name decision added (D-069).
- CUDA / HIP: no `.cu`, `.hip` or `.cuh` source changed (`pixtral.cu` untouched), so no CUDA build and no HIP syntax check were needed; none were run. GPU tests left for the manager: none - the changed code is CPU-only and the seat test runs on fixtures.
- Tests rebuilt and run one at a time (CPU only, host_pictures_test's device seat is `gpu::fake`): `nemochonk_vision_test` ok (216 checks); `host_pictures_test` OK; `glm_vision_test` 232 checks, 0 failed; `nemochonk_vision_seat_test` passed via ctest.
