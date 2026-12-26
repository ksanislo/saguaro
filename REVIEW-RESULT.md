MERGE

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
| — | Fix the prior FIX-FIRST (`j.err` race in partial streaming) | done (d960d23ec0) — see below |

No required item missing or deferred by the coder; the GPU A/B items in the report are manager card runs, which the brief reserves to the manager.

## Findings

None.

### Prior FIX-FIRST verified fixed

- The single `MoeJob::err` is now two slots, `lane_err` / `stream_err`
  (`models/nemochonk/model/nc_model.cpp:112`), reset together in `moe_start`
  (`nc_model.cpp:1880`). The lane work writes only `j.lane_err` (`nc_model.cpp:2069`);
  the stream thread captures `&j.stream_err` (`nc_model.cpp:2123`) and writes only
  through it (`nc_model.cpp:2151`). `moe_finish` joins both threads before
  rethrowing either (`nc_model.cpp:2159-2162`), and the `pass()` `Join` guard
  joins both on a mixer throw (`nc_model.cpp:2334-2339`). No other `j.err` use
  remains (grep-checked). With only one side throwing the behaviour is unchanged;
  with both throwing, both exceptions are preserved and the rethrow order is
  deterministic.

### Checked, no finding

- **Correctness of the split.** `stream_in` streams only the first `cap` distinct
  misses and leaves the rest null in the table (`nc_model.cpp:2090-2092`,
  `2125-2146`); the lane skips streamed experts (`nc_model.cpp:1923`);
  `moe_finish`'s partial branch uploads lane slots then runs `moe_experts` over the
  stream table (`nc_model.cpp:2191-2198`), and the expert kernels skip null-tab
  experts, so each pick is written by exactly one side. Partial streaming is gated
  on `!ops::moe_read_ready(...)` (`nc_model.cpp:1907-1908`), which is a pure
  function of the switch, `T` and `L.grouped` (`models/nemochonk/model/nc_ops_gpu.cu:1084-1086`),
  so the `moe_read_ready` branch at `nc_model.cpp:2173` cannot capture a partial
  layer.
- **OFF unchanged.** With the env unset, `partial_ok` is false and
  `n_stream == order.size()` (`nc_model.cpp:2090-2092`); the only differences are
  the thread handle name (`j.stream` vs `j.lane`, both joined in `moe_finish` and
  the `pass()` guard) and which error slot a failure lands in.
- **Concurrency.** `host_rows` reads the RAM tier under `mu_` (`models/nemochonk/model/nc_experts.cpp:386-396`)
  and uses a caller-local `stage`, so concurrent lane/stream callers are safe;
  `note_stream` runs only on the `moe_start` caller thread (`nc_model.cpp:2124`).
  One cached stderr line when the switch is on (`nc_model.cpp:1826`).
- **Generated files / secrets / paths / D-069.** `serve/qfn_engine.py` untouched;
  no secrets; no paths outside the repo in the diff; no new product-name lines in
  the diff, and no dispatch decision keyed on a card's product name.

## Verification run (this worktree, CPU only, no GPU)

- CPU: rebuilt `nemochonk_model_place_fake_test` from current HEAD (deleted
  `nc_model.cpp.o`, relinked clean), then, one at a time:
  - `ctest -R '^nemochonk_model_place_fake_test$'` — passed.
  - `ctest -R '^nemochonk_model_place_fake_test_stream_partial$'` — passed.
  - `ctest -R '^nemochonk_model_place_fake_test_split_1$'` — passed.
- CUDA: rebuilt the only target the change touches, `nemochonk_model`, in
  `scratch/build-cuda` (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  `MAYA_ENABLE_CUDA=ON`, arch 75), deleting `nc_model.cpp.o` first — clean.
- HIP: no changed file has a HIP part (diff is `.cpp`/`.hpp`/`.txt`/reports only;
  no `.cu`/`.hip`/`.cuh`), so no HIP syntax check applies.
- `python3 tools/review_lint.py REVIEW-RESULT.md` — OK (run after writing).

## GPU work left for the manager (no GPU used here)

- A/B `NEMOCHONK_STREAM_PARTIAL=1` vs off on the P40 and RX 9070 XT (gfx1201):
  read wall time, `stream_copies`/`stream_partial`, logits unchanged; also with
  `NEMOCHONK_LANE_SPLIT=1` and `NEMOCHONK_MOE_READ` on/off — as listed in
  `REPORT-nc-read-ram-142.md:103-113`.
