# REPORT-merge-142b

Base: `saguaro/q1-merge-142a` (cb7477162d, HEAD before this run; merge-bases 9cb6cab422 /
f396d4532c for the nine branches). Merged in plan order with `git merge --no-ff`, one merge
commit each, no push. CPU only: no GPU test binary, engine, or nvidia-smi was run. HIP was
compile-only (`-fsyntax-only` through `compile_commands.json`); CUDA builds were compile-only
too (nvcc 13.1, sm_75, at most 6 jobs).

## Skipped (plan step 1)

- `saguaro/q1-pick-check-edge-142` — skipped. No `REVIEW-RESULT.md` at the tip: the original
  review was FIX-FIRST and the branch's `FIX-REPORT.md` fixes F1/F5/F6, but no re-review
  verdict exists, so it does not say MERGE or MERGE-WITH-NITS.
- `saguaro/q1-copies-safe-142` — skipped. No `REVIEW-RESULT.md` at all, so it does not say
  MERGE or MERGE-WITH-NITS.

## Per-branch outcome

- `saguaro/q1-host-sigterm-142` — merged cleanly (33e7d9469a). `host_loop_test` built
  (CPU) and passed; CUDA `saguaro_host` + `nemochonk_model` rc 0; HIP `-fsyntax-only`:
  `models/nemochonk/model/nc_model.cpp`, `runtime/sched/src/host_loop.cpp` OK.
- `saguaro/q1-longctx-needle-words-142` — merged (6b0456475c) with one conflict:
  `REVIEW-RESULT.md` add/add, resolved by keeping the incoming review (deleted in the
  cleanup commit anyway). Python-only, no HIP/CUDA part. `tools.qwen4.test_long_ctx_check`
  48 OK; `tools.nemochonk.test_nc_cards` 51 OK.
- `saguaro/q1-turn-reuse-stop-142` — merged (c788841949), `REVIEW-RESULT.md` add/add
  resolved as above. Python-only, no HIP/CUDA part. `serve.test_qfn_turn_reuse_stop` 9 OK;
  `serve.test_qfn_turn_reuse` 28 OK; `serve.test_qfn_finish_slot` 2 OK; `py_compile` OK.
- `saguaro/q1-nc-speed2-review-142` — merged (4a298b5ff8), `REVIEW-RESULT.md` add/add
  resolved as above. Docs-only; the plan forbade builds and named no tests, so none ran.
- `saguaro/q1-nc-split-review-142` — merged (923f0ceade), `REVIEW-RESULT.md` add/add
  resolved as above. Docs-only; no build or test.
- `saguaro/q1-nc-paths-prep-142` — merged (636a1b89bc), `REVIEW-RESULT.md` add/add
  resolved as above. No default changed (review item 4; unset arms preserved, gate keyed on
  capability, never product name). `nemochonk_nc_dev_settle_test` 45 checks pass;
  `tools/card_tests/test_nc_paths.py` 15 OK; CUDA `nemochonk_model` rc 0; HIP
  `-fsyntax-only`: `models/nemochonk/model/nc_dev.cpp` OK. The other changed files have no
  HIP part (docs, Python, CMake registration, CPU test).
- `saguaro/q1-gl-pictures-port-142` — merged (3838be174f) with real conflicts. Both intents
  kept: `host_pictures_test.cpp` now carries mmproj-reserve's cache cases and this port's
  park/restore + F1 cases, with the `Rig` signature unified (`..., pic_cache_cap,
  vision_file, retry_ms, stuck_ms, custom`) and the F1 call site passing the cache defaults
  first; `REVIEW-RESULT.md`/`FIX-REPORT.md` add/add resolved by keeping the incoming
  (port) records. Two merge fixes were needed, since the port predated them: (a)
  `GlimmerTower::encode` gained the `abandon` parameter host-encode-stop-142 added to
  `Tower::encode` (checked before the ENC write and after the program's reply returns,
  since the blocking readline cannot be interrupted without killing the program — the
  caller still removes `out` on abandon); (b) the F1 loop test runs with
  `pic_cache_cap=0`, because `encode_cached` rewrites the blob to a miss file and the
  fake's `<blob>.hold` would never hold — same CHECKs, both seats. Tests: `glm_tower_test`
  47/0, `host_pictures_test` both seats OK, `host_loop_test` OK, `host_place_test` 260/0,
  `glm_vision_test` 232/0, `glimmer_model_test` 137/0, `nemochonk_vision_seat_test` via
  ctest OK; Python `serve.test_glimmer_pictures` 15, `test_glimmer_video` 17,
  `test_nemochonk_pictures` 20, `test_glimmer_encoding` 36, `test_glimmer_vision` 7,
  `tools.glimmer.test_setup_pictures` 9, `serve.test_server` 253/253; ctest
  `host_e2e_py` and `host_fake_cards_py` pass. CPU build of the touched targets rc 0;
  CUDA `glimmer_vision saguaro_host glimmer_model saguaro-model` rc 0; HIP
  `-fsyntax-only` (final configure, 676 entries): `host_main.cpp`, `glm_model.cpp`,
  `glm_proc.cpp`, `glm_tower.cpp`, `glm_vision.cpp`, `host_loop.cpp`, `nc_model.cpp`,
  `nc_dev.cpp` all OK.
- Merge fix (54e29e77c7): the gl-pictures catalog change (mmproj in the default pack)
  left stale expectations in `tools/test_setup_glimmer.py` / `test_setup_menus.py`
  (updated to the intentional mmproj-in-default-pack state, counts preserved), the new
  `vision_exe` config key needed a pin in `tools/test_cfg7_completeness.py`, and
  `models/glimmer/tests/glm_model_test.cpp` used `far` as an identifier
  (renamed `past`). Re-ran: 82 tests OK; `glimmer_model_test` 137/0.

## Final verification (merged tree)

- serve/ Python tests, 6 alphabetical parts (159 modules, one part at a time): 2914 tests,
  2899 passed, 89 skipped, 15 failed — all 15 in `serve.test_stop` (12 failures + 3
  errors), the same set as in merge-142a. No merged branch touched `serve/test_stop.py`.
- tools/ Python tests, `tools/run_tests.py -j 1` (serial): 5269 tests, 5159 ok, 94
  skipped, 16 failed. After the merge fix above, 14 of those were fixed; the remaining 2
  are pre-existing on base `saguaro/q1-merge-142a`: `test_the_shipped_switch_tables_
  claims_all_hold_in_the_tree` (GLM_TP_FUSE line drift in `models/glimmer/glm_model.cpp`,
  also reported in 142a) and `test_every_model_over_its_own_folder` glimmer subtests
  (verified failing identically on a clean base worktree). `test_no_task_files_tracked`
  passed after the cleanup commit except for the two merge REPORTs themselves
  (`REPORT-merge-142a.md` kept, as in 142a, plus this one) — the tidy test flags merge
  reports by design.
- CPU ctest set (`scratch/build-cpu`, CUDA/HIP off, MAYA_BUILD_TESTS=ON, all targets plus
  the CPU-only EXCLUDE_FROM_ALL test targets built): 239/239 passed (142a had 237).

## What still needs a card (manager)

One list, from every branch report here and from REPORT-merge-142a:

- host-sigterm: NemoChonk on P40 / a fast card — SIGTERM mid-read ends at the next pass
  and keeps the passes done; Glimmer beside reads.
- longctx-needle-words: a live long-ctx gate run with a genuine needle miss (print/save +
  live + fresh-server retries, refusal/lost-context line on a real model); confirm the
  ctx-file item's live-only retry is intended.
- turn-reuse-stop: real engine — stop-token and tool-call answers, next turn's
  `turn_reuse.hits` / `reused` (held stream, not just history), first-token time at long
  context; client disconnect mid-answer frees the slot with nothing remembered;
  `_bdone_after_eos` 2 s under load.
- nc-speed2-review: fix F1/F2/F4 first (switch + log line on the draft-width rule, pin
  `NEMOCHONK_MMVQ_IL`/`FUSE_QUANT` off in the stage bench and device test, named KL
  check); then `speed_ab --stage` on 4xT4 / 2xT4 / P40 (sm_61) / RX 9070 XT (HIP),
  `moe_read_device_test` on all three classes, 1.4.0 soak KL stage 2 vs 1, `draft_width_test`
  (CPU), HIP syntax check of `moe_gpu.cu` (gfx1201) and an sm_61 compile.
- nc-split-review: fix F16 (F16 shexp crash) and the residency-off booking first, add
  Q8_0 + pool-bytes + KL tests; then the off/on/on/off `speed_ab` KL/ms run on 2xT4 and
  4xT4 (read neutral), and any HIP-pair run if ever claimed.
- nc-paths-prep: `tools/card_tests/nc_paths.py` per card (4xT4, 2xT4, P40, RX 9070 XT) —
  step/read/KL per arm to decide defaults (stay off until measured); check for stray
  `cannot run it` lines; full HIP sweep and the nemochonk device tests
  (`nemochonk_mm_native_route_device_test`, `nemochonk_moe_read_device_test`,
  `nemochonk_mm_gemv_parity_device_test`).
- gl-pictures-port: park/CPU order on RX 9070 XT and one T4; measured `kVisionLoanEstimate`
  replacement; F32 accumulation KL on T4 and 9070 XT; rows against the real mmproj;
  `vision-glimmer` `--setup` build on a setup machine; two chats + saved picture chat on
  the real model; multi-card `pic_place`/`head_dev` mapping; `HostServerTest` with the
  card hold released; Windows build.
- From merge-142a (carried): gate-only `--only soak` on a card host, pre-existing
  `/tmp/<host>.hold` surviving a live step, full gate after the change; graphs-ling
  capture-failure injection and bit-identical replay; graphs-ds4-static
  `SAGUARO_DS4_GRAPHS=1` / debug / `DS4_GRAPHS_FUSE` disarm; locked-ram-audit HIP
  give-backs; mmproj-reserve real mmproj run and multi-picture filtered-blob run.

## Open questions

Carried from the branch reports, plus merge decisions made here:

- host-sigterm: client cancels (bstop) still wait for the current prefill chunk; only
  `quit()` raises the stop flag, as the plan scoped.
- longctx-needle-words: none blocking; the plant, verdicts and save format are unchanged.
- turn-reuse-stop: answers ending on a client stop string or loop-guard stop are still
  not remembered (plan did not ask); `_bdone_after_eos` only fires for EOS 248044/248046.
- nc-speed2-review: switch on the draft-width rule vs a manager ruling that a policy
  refinement is exempt (F1); who pins `MMVQ_IL` off in the stage bench (F2); whether the
  `w_row % 4` guard stays when stage 2 goes default-on.
- nc-split-review: fix F16 and residency-off booking first; add Q8_0/pool-bytes/KL tests;
  re-verify the claimed off/on/on/off card KL/ms before any default-on.
- nc-paths-prep: `MOE_READ` on sm_61/HIP is build-gated only — quote the engine log /
  `moe_read_ready` state with any result; `STEP=2` capture may fall back to eager;
  `MMVQ_IL` tables are design defaults, not card-measured.
- gl-pictures-port: the lazy encode start carries no place of its own (encode runs at
  the tower's current `want_gpu_`, default CPU); the place counts a new chat's record
  from `open()` on; sm_61 cannot compile under CUDA 13.1.
- Merge decisions: pick-check-edge and copies-safe skipped for lack of a MERGE /
  MERGE-WITH-NITS verdict (see Skipped); GlimmerTower's `abandon` check is at the
  writeline/readline boundaries only — a held program's reply still blocks until it
  answers; the F1 test's `pic_cache_cap=0` bypasses `encode_cached` for the hold.
- From merge-142a: if the 61/64 MiB NUMA split recurs, capture which pages moved and
  whether balancing was enabled; `--only` + `--skip-steps` both present (skip applied
  after only; a `--skip-steps` run is also recorded partial); ling's ik2 capture gap
  (five sites) was listed, not fixed; a future un-`Dyn`'d by-value struct embedding a
  moving pointer would pass ds4 `graphs_refill` silently; the picture-cache key is a
  128-bit FNV fold, not a cryptographic hash.
