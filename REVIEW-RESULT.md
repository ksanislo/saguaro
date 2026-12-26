FIX-FIRST

# Review — nc-read-ram-142 (diff 5c01fdd70afaad2246f61ed565cf73f5cacaefe7..HEAD)

Rules checked: D-069; SPEC-saguaro.md is not present in this worktree, so no other SPEC rule ids are citable here.

## Plan conformance

| # | Item | Status |
|---|------|--------|
| 1 | Per-chunk PCIe trace: which bytes cross, repeats, waits, bus vs actual | done (af79901b95) — `models/nemochonk/ref/read-ram-142.md:10-80` |
| 2 | QFN comparison (staging, chunk size, copy/compute overlap, CPU share) | done (af79901b95) — `models/nemochonk/ref/read-ram-142.md:82-106` |
| 3 | ONE change, behind a switch, OFF until measured | done (38acb51a51) — `NEMOCHONK_STREAM_PARTIAL`, default off, `models/nemochonk/model/nc_model.cpp:1818-1830` |
| 4 | Fake-card tests: same logits bit for bit; copy counts before/after | done (38acb51a51) — `models/nemochonk/tests/model_place_fake_test.cpp:463-513`, new ctest arm `nemochonk_model_place_fake_test_stream_partial` |
| 5 | The rest as an ordered list with estimates | done (c886f55178) — `REPORT-nc-read-ram-142.md:75-101` |
| — | Finish with REPORT-nc-read-ram-142.md | done (c886f55178) |

No required item missing or deferred by the coder; the GPU A/B items in the report are manager card runs, which the brief reserves to the manager.

## Findings

### FIX-FIRST

1. **Data race on `MoeJob::err` when partial streaming runs.** `moe_start` now falls through to the lane after a partial `stream_in` (`models/nemochonk/model/nc_model.cpp:1904-1906`), so the stream thread and the lane work run concurrently — the stream thread writes `*err` on failure (`nc_model.cpp:2148`), the lane work writes `j.err` in its catch (`nc_model.cpp:2065-2066`), both unguarded, with `j.err` a plain `std::exception_ptr` (`nc_model.cpp:110`). If both throw, the writes race (UB, possible lost exception). Before this change a successful `stream_in` returned early, so only one thread ever wrote `j.err`. Fix with a separate error slot per thread (joined in `moe_finish`, `nc_model.cpp:2156-2158`) or a mutex, then re-run the fake-card arms.

### Checked, no finding

- **Correctness of the split.** `stream_in` streams only the first `cap` distinct misses and leaves the rest null in the table (`nc_model.cpp:2087-2111`); `host_tab` is null for non-resident experts (`models/nemochonk/model/nc_experts.cpp:145-159`). The lane skips streamed experts (`nc_model.cpp:1920`); `moe_finish`'s partial branch uploads lane slots then runs `moe_experts` over the stream table (`nc_model.cpp:2187-2194`), and every expert kernel skips null tables — CPU `nc_ops_cpu.cpp:301`, GPU `moe/moe_gpu.cu:718`, tile/row kernels `:842, :1098, :1182, :1286`. Each pick is written by exactly one side.
- **OFF unchanged.** With the env unset, `partial_ok` is false and `n_stream == order.size()` (`nc_model.cpp:2087-2089`); the only difference is the thread handle name (`j.stream` vs `j.lane`, both joined in `moe_finish` and the `pass()` `Join` guard, `nc_model.cpp:2330-2336`). `moe_read_ready` layers keep the lane-only decision (`nc_model.cpp:1902-1905`).
- **Locks / interleaving.** `host_rows` is already thread-safe for concurrent lane/stream callers (lookup under `mu_`, `nc_experts.cpp:386-396`); `note_stream` runs only on the calling thread. One cached stderr line when the switch is on (`nc_model.cpp:1826`).
- **Generated files / secrets / paths / D-069.** `serve/qfn_engine.py` untouched; no secrets; no paths outside the repo in the diff. Card product names appear only in analysis/report prose, never in a dispatch decision.
- **Tests.** The new arm asserts bit-for-bit logits against the all-VRAM base and the copy counts (`stream_copies > 0`, `stream_partial > 0`, `lane_ram > 0` on; both counts 0 off) — it really exercises the partial path, not just the shared harness.

## Verification run (this worktree, CPU only, no GPU)

- `cmake --build scratch/build --target nemochonk_model_place_fake_test -j6` — clean.
- `ctest -R '^nemochonk_model_place_fake_test$'` — passed.
- `ctest -R '^nemochonk_model_place_fake_test_stream_partial$'` — passed.
- `ctest -R '^nemochonk_model_place_fake_test_split_1$'` — passed.
- CUDA build of the only touched target: `scratch/build-cuda` (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `MAYA_ENABLE_CUDA=ON`, arch 75), `nc_model.cpp.o` deleted and rebuilt, `cmake --build scratch/build-cuda --target nemochonk_model -j6` — clean.
- HIP: no changed file has a HIP part (diff is `.cpp`/`.hpp`/`.txt`/reports only; no `.cu`/`.hip`/`.cuh`), so no HIP syntax check applies.

## GPU work left for the manager (no GPU used here)

- A/B `NEMOCHONK_STREAM_PARTIAL=1` vs off on the P40 and RX 9070 XT (gfx1201): read wall time, `stream_copies`/`stream_partial`, logits unchanged; also with `NEMOCHONK_LANE_SPLIT=1` and `NEMOCHONK_MOE_READ` on/off — as listed in `REPORT-nc-read-ram-142.md:103-113`.
