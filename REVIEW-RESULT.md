MERGE-WITH-NITS

Read-only review of `git diff cb7477162d7f8b39ad58bb5280c0c967d64b3317..HEAD` (9 merge parents verified
in order, plus merge-fix 54e29e77c7 and cleanup 3f9fbc2d7c) against PLAN-merge-142b.md and
REPORT-merge-142b.md. CPU/compile only, one test at a time, no GPU test binary, engine, or
nvidia-smi/rocm-smi load. Logs and build dirs under scratch/.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this tree, verified by ls;
ref/RULES.md holds - all new host log lines are on stderr, e.g. runtime/sched/src/host_loop.cpp:1229,1279).

## Plan conformance

| Item | Status |
|---|---|
| 1. Merge in plan order, one `--no-ff` commit each; skip a branch already contained or whose REVIEW-RESULT.md does not say MERGE / MERGE-WITH-NITS; conflicts keep both intents | done - 33e7d9469a, 6b0456475c, c788841949, 4a298b5ff8, 923f0ceade, 636a1b89bc, 3838be174f (merge parents checked); pick-check-edge-142 and copies-safe-142 skipped - verified at their tips: no REVIEW-RESULT.md (pick-check-edge has only FIX-REPORT.md ceb01a7e01, copies-safe only REPORT 7573e5af8e); the other seven tips all say MERGE or MERGE-WITH-NITS |
| 2. After each merge build what it touches (CPU targets) and run the tests its report names; a test that passed before and fails now is fixed in the merge, not the test | done - merge-fix 54e29e77c7 (mmproj-in-default-pack expectations, vision_exe cfg7 pin, `far` rename) and 60ca2653ba (F1 cache-cap-0 seat); re-run below |
| 3. Unmeasured switches stay off, whatever a branch says | done - models/nemochonk/model/nc_dev.cpp:496-512: unset (-1) defaults on only when every named card is CUDA sm_75 (`measured_cards`, nc_dev.hpp:74-79), explicit requests a build/card cannot run are forced off with one stderr line; nc-speed2/split branches are docs-only (verified: only docs/research/NC-SPEED2-REVIEW-142.md and NC-SPLIT-REVIEW-142.md vs their merge-base) and change no switch |
| 4. At the end the Python tests of serve/ and tools/ in parts and the CPU ctest set, compared with the base; remove the branches' REPORT/REVIEW files from the root in one last commit; no push | done - cleanup commit 3f9fbc2d7c removes the 10 branch REPORT/REVIEW/FIX files (root now has only REPORT-merge-142a.md and REPORT-merge-142b.md); no push step taken (local commits only, the manager's job). The coder's full counts (serve 2914/15 failed all in test_stop, tools 5269/16 failed, ctest 239/239) were not re-run wholesale by me; I re-ran every branch-named module below, all passing |
| 5. Finish with REPORT-merge-142b.md: a line per branch, test counts, one list of every card check still owed | done - REPORT-merge-142b.md: per-branch lines, Skipped section, test counts, and one card-check list including the merge-142a carry-over |

## Checks re-run by me

Python (one module at a time): tools.qwen4.test_long_ctx_check 48 OK; tools.nemochonk.test_nc_cards
51 OK; serve.test_qfn_turn_reuse_stop 9 OK; serve.test_qfn_turn_reuse 28 OK;
serve.test_qfn_finish_slot 2 OK; tools.card_tests.test_nc_paths 15 OK;
serve.test_glimmer_pictures 15 OK; serve.test_glimmer_video 17 OK;
serve.test_nemochonk_pictures 20 OK; serve.test_glimmer_encoding 36 OK;
serve.test_glimmer_vision 7 OK; tools.glimmer.test_setup_pictures 9 OK;
tools.test_setup_glimmer + test_setup_menus + test_cfg7_completeness 66 OK.

CPU C++ (scratch/build-cpu, rebuilt/verified current): host_loop_test OK;
glm_tower_test 47/0; host_pictures_test OK (both seats);
nemochonk_nc_dev_settle_test 45 checks pass; glm_vision_test 232/0;
glimmer_model_test 137/0; host_place_test 260/0;
nemochonk_vision_seat_test 30/0; ctest host_e2e_py passed (4.4 s) and
host_fake_cards_py passed (129 s, slow but green).

CUDA (scratch/build-cuda, nvcc 13.1, sm_75, -j6): cleaned and rebuilt the changed
objects - models/glimmer/vision/glm_tower.cpp, glm_proc.cpp, models/glimmer/glm_model.cpp,
models/nemochonk/model/nc_dev.cpp, nc_model.cpp, runtime/sched/src/host_loop.cpp,
app/model_host/host_main.cpp - saguaro_host, glimmer_model, nemochonk_model, glimmer_vision
libraries and saguaro-model linked, rc 0. Not re-run by me: the separate
tools/glimmer/vision (glimmer-vision) project, which needs the pinned llama.cpp checkout
that is not present in this worktree (third_party/llama.cpp absent); the coder reports it
built - the manager's setup-machine build is already in the card list.

HIP: configured once via tools/hip_syntax_check.py's own prepare/run_configure
(--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
--arch gfx1201, 676-entry compile_commands.json) and ran -fsyntax-only only for the changed
files that have an entry in that configure, one at a time: app/model_host/host_main.cpp,
models/glimmer/glm_model.cpp, models/glimmer/vision/glm_proc.cpp, glm_tower.cpp,
models/nemochonk/model/nc_dev.cpp, nc_model.cpp, runtime/sched/src/host_loop.cpp - all rc 0.
The full 676-file sweep was not run (integration runs it once, per instructions).
No HIP entry exists for tools/glimmer/vision/glimmer_vision.cpp (separate project) or for
any *_test.cpp (the HIP configure sets MAYA_BUILD_TESTS=OFF) - those files' HIP surface is
covered transitively through the production files above. No CUDA/HIP test binary was run.

## Findings

High - none.

Medium - none.

Low / nits

- N1 (disclosed, pre-existing in the port, not a merge regression): the lazy encode start in
  runtime/sched/src/host_loop.cpp:798 (`if (!r.pic) pic_start(r);` when the state serves less)
  does not re-run pic_place, so the encode runs at the tower's last set_gpu() value
  (models/glimmer/vision/glm_tower.hpp:102, want_gpu_ persists) with no park for this row.
  Bounded: a GPU encode without room fails the encode, it does not corrupt state; the report
  already lists it as an open question. Worth a pic_place call in the lazy path in a future branch.
- N2 (disclosed): the F1 loop test runs with pic_cache_cap=0 (60ca2653ba) so the fake's
  `<blob>.hold` applies; same CHECKs, both seats, but the cache path itself is not exercised by
  that one case. Acceptable - the cache cases are covered by host_pictures_test's other cases.
- N3: vision-glimmer (tools/glimmer/vision/glimmer_vision.cpp) was not rebuilt by me for the
  reason above (no llama.cpp checkout in the worktree). Not a code finding; already on the
  manager's list as the `--setup` build.

## Other checks

- Feature-OFF paths: nc_dev settle with no devs decides nothing (nc_dev.cpp:480-484); unset
  speed switches default off on any non-sm_75 or mixed set; Glimmer walk() keeps its pre-change
  decode path when pics is empty (models/glimmer/glm_model.cpp:1315, default arguments); no-mmproj
  Glimmer gets no tower (glm_model.cpp:1325-1332); qfn_engine `_remember_turn` (serve/qfn_engine.py:2727)
  returns early on cancel or absent `_turn`, and the finally path runs only when phase == "slot"
  (BDONE branch sets phase "none" first), so no double-remember.
- Locks/threads/stdout: GlimmerTower::set_gpu is a lock-free atomic store (glm_tower.cpp:64-71),
  called from the loop thread; encode holds mu_ only on the encoder thread. No nested acquire
  found; all new host log lines go to stderr.
- Generated file: serve/qfn_engine.py was edited directly (29 insertions, 16 deletions), which is
  correct - its generator is gone since 12-05 (task instruction). The change is a pure refactor
  of the BDONE-site remember into _remember_turn plus the EOS finally call.
- Tests: no weakened assertion found. Removed assertions are the intentional
  mmproj-in-default-pack expectation updates in tools/test_setup_glimmer.py / test_setup_menus.py
  (merge-fix 54e29e77c7) and the old vault-code expectations replaced by needle tests in
  tools/qwen4/test_long_ctx_check.py; counts preserved.
- D-069: clean - the nc-paths gate keys on capability (cuda/hip, arch number, moe_read_lib),
  never a product name; the only product-name mentions are in docs/reports carried as card checks.
- No out-of-repo paths in code (the two /opt/llm/saguaro/.venv/bin/python lines added are
  docstring run instructions in the house style already used by ~20 card-test files), no secrets.
- Card checks still owed: as listed in REPORT-merge-142b.md (host-sigterm, longctx, turn-reuse,
  nc-speed2 F1/F2/F4 first, nc-split F16 first, nc-paths per-card, gl-pictures, merge-142a carry).
  I ran none of them (no GPU work) and list them here unchanged.

## Verdict

MERGE-WITH-NITS - the merge is faithful to its plan and the named checks pass; the nits above
are disclosed, bounded, and none blocks the merge.
