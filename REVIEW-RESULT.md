# REVIEW-RESULT-pictures-fix-143

VERDICT: MERGE-WITH-NITS

Diff reviewed: `git diff b3ab99b709db73bc9c14d9db7960be909267a6eb..HEAD` (7 commits: 6 fixes + the report),
against PLAN-pictures-fix-143.md and REPORT-pictures-fix-143.md. Read-only review; no code edited, nothing committed
except this file's place in the tree by the harness. No GPU touched: no CUDA/HIP test binaries, no engine, no
nvidia-smi load.

## Plan conformance

PLAN-pictures-fix-143.md is a one-line pointer to `plans/q1/bughunt-143/REPORT-bughunt-143.md`, which is absent from
this worktree and from git history (`git log --all` finds no such file), so the required items are taken from
REPORT-pictures-fix-143.md's table, which enumerates the bughunt findings fixed here (finding 2, QFN, is stated
out of scope). Every item below is verified in the diff and by the tests re-run here.

| PLAN item (bughunt finding) | Status |
|---|---|
| 1. Use-after-free: parked chats found by Record::id on restore; gone / in-a-file / leaving / another row's skipped | done - 64caf80b8f; `restore_pics` re-looks each id up in `store_.records()` and skips non-host-tier, `leaving`, `out`, or busy-non-own records (runtime/sched/src/host_loop.cpp:1359-1373); host_pictures_test passes (incl. the dropped-while-parked case) |
| 3. Wrong card: one card, `HostConfig::vision_dev` = first of `--devices`; its free memory and the chats' bytes there; only that card visible to the vision program | done - 989d083446; `hc.vision_dev = a.devices[0]` (app/model_host/host_main.cpp:1082), `mem_info`/`device_bytes(*p, dev)` on that card (runtime/sched/src/host_loop.cpp:1276-1293), `one_card_env` + `set_device` (models/glimmer/vision/glm_proc.cpp:35-49, glm_tower.cpp:98); host_pictures_test two-card case and glm_tower_test env cases pass |
| 4. Two at once: card/CPU and parked chats belong to the job; one encode at a time, placed at start; failed card encode retries on CPU; asking chat not parked while its own text is being read | done - d9a66a5fd4; `pic_queue_`/`pic_running_` + `pic_turn` (runtime/sched/src/host_loop.cpp:1113-1136), `run_tower` CPU retry (runtime/sched/src/host_loop.cpp:1083-1092), `own = reading_.row != &r` exclusion (runtime/sched/src/host_loop.cpp:1288); host_pictures_test place-each / retry / not-parked-while-reading cases pass |
| 5. Weights stay: place asks loan + mmproj bytes (nothing while the program already runs there); program ends before parked chats come back, else `pic_idle_s` (10 s) after the last encode | done - bb722d21cd; `all = running_gpu_ ? 0 : f.loan + weights_` (models/glimmer/vision/glm_tower.cpp:58), `release()` before `landed()` when parked, idle `wait_for(pic_idle_s)` release (runtime/sched/src/host_loop.cpp:1146-1150, 1170-1173); glm_tower_test place cases and host_pictures_test release-parked / release-idle pass |
| 6. Cache: at most 512 MiB (`kPicCacheBytes`), oldest out, booked as host memory in both demands | done - 761b8195dc; `pic_cache_held_` byte accounting (runtime/sched/src/host_loop.cpp:1068-1077), `kPicCacheBytes` added to `overhead_host_bytes` in both `demand_of` (app/model_host/host_main.cpp:456) and `card_demand` (app/model_host/host_plan.hpp:175); host_pictures_test byte-limit cases and host_place_test booking check pass |
| 7. Smaller: `alive()` reaps the child; cancel / host stop ends a running encode; a file that cannot be written whole is removed; log count has a test | done - 71d1dfb6fd; `waitpid(WNOHANG)` in `alive()` (models/glimmer/vision/glm_proc.cpp:367-374), `readline` poll/abandon + `stop(now)` (models/glimmer/vision/glm_proc.cpp:280-313, 335-365), `written()` close-check + remove (runtime/sched/src/host_loop.cpp:419-425), destructor abandons `pic_running_` (runtime/sched/src/host_loop.cpp:486); glm_tower_test idle-death / abandon cases, host_pictures_test stop / disk-full / log-count cases pass |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not carried by this tree; D-069 and the
review brief's checks were applied directly - no card product-name decision in any changed line).

## Verification run here (CPU only, no GPU touched)

- CPU build `build-pic` (RelWithDebInfo): `host_pictures_test` OK, `glm_tower_test` 76 checks 0 failed,
  `host_place_test` 300 checks 0 failed, `host_loop_test` OK, `host_devices_test` rc 0,
  `scheduler_replay_test` OK (50), `store_test` ok, `restore_test` ok, `host_signals_test` 23 passed,
  `host_ram_test` 34 passed, `scheduler_test` OK (162), `glm_vision_test` 232 checks 0 failed,
  `glm_fake_host_test` 226 checks 0 failed, `glm_draft_loop_test` OK (120),
  `nemochonk_vision_test` ok (216), `nemochonk_vision_seat_test` 30 checks 0 failed,
  `glimmer_model_test` 137 checks 0 failed. The two fixture sets and `serve/test_model_host.py` were not re-run
  (the former are untouched by this diff's code paths; the latter starts servers, per the coder's report).
- Python: `python -m unittest tools.glimmer.test_setup_pictures` 9 OK; `serve.test_picture_dirs` +
  `serve.test_glimmer_encoding` 42 OK - as reported. `tools/test_cfg7_completeness.py` not re-run: the one
  failure is on another branch's pins (279b44a03e, branch 142d), not this diff.
- CUDA build of the changed targets: configured `scratch/cuda-build` with
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120 -DMAYA_BUILD_TESTS=ON`
  (-j 6). `saguaro_host` (host_main.cpp, host_loop.cpp, store.cpp), `glimmer_vision` (glm_tower.cpp,
  glm_proc.cpp, glm_vision.cpp), `host_pictures_test`, `glm_tower_test` and `fake_vision_reader` all build green.
  No changed file is a `.cu`/`.cuh` and no CUDA/HIP TU includes any changed header (checked by grep), so these are
  the only CUDA-configured targets the change touches. `host_place_test`'s own TU could not be reached under CUDA
  because its link dependency `nemochonk_moe_read` fails ptxas on `mma with block scale` / `.kind::mxf4` under
  both sm_120 and sm_120a - that file is untouched by this branch (not in the diff) and the failure is
  pre-existing arch handling, not a regression here; the TU itself builds green in the CPU build and its 300
  checks pass. Build only; no GPU code run.
- HIP: `tools/hip_syntax_check.py` configured once (`--rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`); its full 680-entry sweep was stopped after
  configure, as instructed. `-fsyntax-only` on the five changed `.cpp` files present in that configure's
  `compile_commands.json` (runtime/conv/src/store.cpp, runtime/sched/src/host_loop.cpp,
  app/model_host/host_main.cpp, models/glimmer/vision/glm_tower.cpp, models/glimmer/vision/glm_proc.cpp):
  all rc 0. The other changed files are headers (covered through those five TUs: host_plan.hpp via host_main,
  glm_place.hpp via glm_tower, store.hpp/host_loop.hpp/img1.hpp via host_loop/store) or plain CXX test code
  (host_pictures_test.cpp, host_place_test.cpp, glm_tower_test.cpp, fake_vision_reader.cpp, toy_family.*) with
  no HIP part - no HIP check needed for them, stated as required.

## Findings

No correctness bugs found. Checks from the brief: feature-OFF paths are unchanged (the `pic_cache_cap == 0`
path still short-circuits on `tower_`, `pic_place` returns early with no tower and the job runs on the CPU
fallback; `vision_dev == -1` makes `device_bytes`/`mem_info` return 0 and the place CPU-only, as before);
no nested acquire of a non-reentrant lock (`release()`/`stop_locked` take `mu_` once, `landed()` takes `mu_`
alone, `set_gpu` stays lock-free); no stdout-interleaving change (all new lines are `fprintf(stderr)`, as the
existing ones); the generated file `serve/qfn_engine.py` is not in the diff; no paths outside the repo and no
secrets in any changed line. The `own` flag in pic_place (runtime/sched/src/host_loop.cpp:1288) reads inverted
in name - it is true when the asking row may be parked, i.e. when it is not the row currently being read -
but the effect is correct, and `pic_turn` runs before `read_rows` so a still-unlanded `reading_.row` is
honoured. The one-encode-at-a-time order is real: `pic_turn` only hands a job to the encoder thread when
`pic_running_` is clear, and `pic_running_` is cleared only after `encode_loop` has called `release()`
(landed after it), so the previous job's room goes back before the next place is chosen.

Nits (none blocks merge):

1. `host_place_test` under CUDA is blocked by the pre-existing `nemochonk_moe_read.cu` ptxas failure above,
   not by this branch. Worth a separate look at that file's arch guard (the CUDA CI's native-arch build may hit
   it too); do not hold this branch for it.
2. PLAN-pictures-fix-143.md is a one-line pointer to a bughunt report absent from the tree and history, so
   plan conformance above is judged against REPORT-pictures-fix-143.md's table rather than the original plan.
   The manager may want the bughunt report carried into the branch for the record.
3. `one_card_env` (models/glimmer/vision/glm_proc.cpp:30) returns the whole visible list when `dev` is past
   the end of the list, so the child would see every card. Unreachable while `vision_dev` is a position in the
   visible list (`a.devices[0]`, 0..n-1, as the glm_tower_test cases pin), but a single-entry result would be
   safer than the whole list if that ever changed.
4. `encode_loop` sets `loaded = tower_ != nullptr` after every job, including an all-cache-hit job that ran no
   encode (runtime/sched/src/host_loop.cpp:1169), so a cache hit delays the idle release by one `pic_idle_s`.
   Harmless (the program is simply kept a little longer).
5. `restore_pics`'s "another row's" skip rests on the `busy` flag (runtime/sched/src/host_loop.cpp:1368);
   a record taken by another row but not yet marked busy would be made resident here - the same harmless,
   idempotent outcome the old pointer-based restore had, and `open()` sets `busy` before any read.

## Card tests owed (manager's job, not run here)

As listed in REPORT-pictures-fix-143.md:43-50 - Glimmer with its mmproj on one card and on a two-card layer
split: loan + mmproj peak check, 10 s / 15 s release timing, two simultaneous pictures plus a cancelled long
video, and the vision program visible on the first `--devices` card only. Also the CUDA `host_place_test`
link under the manager's native arch (nit 1), and the HIP full sweep the integration runs once.
