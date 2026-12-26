# REPORT-merge-142a

Base: `saguaro/q1-int-141l` (ancestor of HEAD; merge-bases 9cb6cab4 / f396d453 for the
seven branches). All seven were uncontained; merged in plan order, `git merge --no-ff`,
one merge commit each, no push. No branch was skipped; no merge was aborted. CPU only:
no GPU test binary, engine, or nvidia-smi was run.

## Per-branch outcome

- `saguaro/q1-numa-test-load-142` — merged cleanly (8c891ada42). Test-only, CPU-only
  `.cpp`: no HIP part and no CUDA target touched, so no HIP/CUDA check.
  `platform_numa_test` built (engines/qfn, CPU only) and passed; neighbours
  `numa_cpus_test` and `gpu_numa_test` also passed.
- `saguaro/q1-gate-only-142` — merged (5f9e6a4b0e) with one conflict: `REVIEW-RESULT.md`
  add/add. Resolved by keeping the incoming (gate-only) review; the file was deleted in
  the cleanup commit anyway, so no code intent was lost. Python-only, no HIP/CUDA part.
  `tools.test_release_gate` 235 OK; `tools.test_p3_exit` 96 OK;
  `tools/nemochonk/nc_cards.py` `py_compile` OK.
- `saguaro/q1-graphs-ling-capture-142` — merged (9f00e1153c) with one conflict:
  `REVIEW-RESULT.md` add/add, resolved as above. CPU test
  `tests/ling_capture_test.cpp` passed (direct build and in the CUDA build);
  CUDA build of `saguaro-ling` + `ling_capture_test` rc 0 (CUDA 13.1, arch 75);
  HIP: configured once via `tools/hip_syntax_check.py` (rocm-7.1-syntax,
  llama.cpp-3cf03257, gfx1201; 673 entries) and ran `-fsyntax-only` only for the one
  changed HIP file, `src/ling/ling_model.cu` — rc 0 (warnings only). Full 668-file
  sweep not run (integration's job).
- `saguaro/q1-graphs-ds4-static-142` — merged (aeb5fbd518) with one conflict:
  `REVIEW-RESULT.md` add/add, resolved as above. No production code changed and the
  only code file is a CPU-only `gpu::fake` test, so no HIP/CUDA check applies.
  `ds4_elastic_pool_test`: 124 checks OK.
- `saguaro/q1-locked-ram-audit-142` — merged cleanly (72a1bd39bc).
  `granule_arena_test` 50 checks pass; `granule_arena_lock_test` (SAGUARO_USE_HIP)
  55 checks pass. HIP `-fsyntax-only` from the configured `compile_commands.json`,
  changed translation units only: `src/mm3/mm3_model.cu`,
  `engines/qfn/src/core/layer.cpp`, `engines/qfn/src/core/expert_source.cpp` — all rc 0.
  CUDA: `maya-mm3` target builds rc 0 (arch 75).
- `saguaro/q1-mmproj-reserve-142` — merged (5b8bdbbbb8) with one conflict:
  `REVIEW-RESULT.md` add/add, resolved as above; the host files auto-merged.
  Host-only files, no HIP/CUDA part. `host_pictures_test` passed;
  `host_place_test` passed (ctest -R also ran the nemochonk/glimmer fixture deps).
- `saguaro/q1-host-encode-stop-142` — merged (043ba402ca) with real conflicts in
  `runtime/sched/src/host_loop.cpp` and `app/model_host/tests/host_pictures_test.cpp`
  (plus `REVIEW-RESULT.md` add/add, resolved as above). Both intents kept:
  `encode_cached` now threads `&job->abandoned` into `tower_->encode`, and
  `encode_loop` keeps the cache-or-direct call with the abandon flag; the test `Rig`
  signature was unified to `..., chunk, pic_cache_cap, vision_file, retry_ms,
  stuck_ms` (Gate-wrapped memory kept), and the one call site that passed
  `retry_ms`/`stuck_ms` positionally was updated to pass the cache defaults first.
  Tests: `host_pictures_test` passed; `nemochonk_vision_test` 216 checks ok;
  `glm_vision_test` 232 checks, 0 failed; `nemochonk_vision_seat_test` passed.
  No `.cu`/`.hip`/`.cuh` file changed: no HIP/CUDA check.

## Final verification (merged tree)

- serve/ Python tests, in 6 alphabetical parts (156 modules, one part at a time):
  2873 tests, 2769 passed, 89 skipped, 15 failed — all 15 in `serve.test_stop`
  (12 failures + 3 errors; 21 tests alone: same 12+3, 1 skipped). No merged branch
  touched `serve/`; the identical set fails on a `git archive` of base
  `saguaro/q1-int-141l` run the same way, so these are pre-existing/environment,
  not merge regressions. (The initial whole-suite `discover` run timed out before
  its summary and was superseded by the parted runs.)
- tools/ Python tests, `tools/run_tests.py -j 1` (serial, 261 modules):
  5240 tests, 5144 ok, 94 skipped, 2 failed. One failure,
  `test_the_shipped_switch_tables_claims_all_hold_in_the_tree` (GLM_TP_FUSE line
  drift in `models/glimmer/glm_model.cpp`), reproduces identically on base — no
  merged branch touched that file. The other, `test_no_task_files_tracked`, failed
  only because the merged branches' root `REPORT-*.md`/`REVIEW*.md`/`FIX-REPORT.md`
  were still present; after the cleanup commit (fd48d6ccbe, 9 files deleted) that
  test passes on re-run.
- CPU ctest set (`scratch/build-cpu`, CUDA/HIP off, MAYA_BUILD_TESTS=ON, all
  targets plus the CPU-only EXCLUDE_FROM_ALL test targets built): 237/237 passed.
  No base comparison needed — no failures to explain.

## What still needs a card (manager)

- gate-only: `--only soak` on a card host; a pre-existing `/tmp/<host>.hold`
  surviving a live step; the full gate after the change.
- graphs-ling-capture: capture-failure injection (step completes uncaptured, next
  step not stuck in capture, graphs stay off); normal decode and window captures
  still instantiate and replay, logits bit-identical to the uncaptured run.
- graphs-ds4-static: `SAGUARO_DS4_GRAPHS=1` decode vs `DS4_GRAPHS_MAX_WIN`
  same-state check; `DS4_GRAPHS_DEBUG=1` + `DS4_ELASTIC_TAKE=1` long decode;
  `DS4_GRAPHS_FUSE` disarm check.
- locked-ram-audit: card confirmation that given-back ranges stay given back on
  HIP (the `tools/card_tests/host_lock_probe.cpp` mechanism all three sites use).
- mmproj-reserve: real mmproj run still reserves its loan on the card; CPU towers
  see the same rows through the cache; a real-tower multi-picture filtered-blob run.
- numa-test-load: none new. host-encode-stop: none new (CPU-only; `pixtral.cu`
  untouched).

## Open questions

Carried from the branch reports: if the 61/64 MiB NUMA split recurs, capture which
pages moved and whether balancing was enabled; `--only` + `--skip-steps` both
present (skip applied after only; a `--skip-steps` run is also recorded partial);
ling's ik2 capture gap (five sites) was listed, not fixed, and `graphs_broken_`
intentionally does not reset; a future un-`Dyn`'d by-value struct embedding a
moving pointer would pass ds4 `graphs_refill` silently; the picture-cache key is a
128-bit FNV fold, not a cryptographic hash; `pic_waiting()` rows can still enter
the held/stuck-victim path when also `hold.waiting`, and the abandon stop is
within one block, not instant, by design.
