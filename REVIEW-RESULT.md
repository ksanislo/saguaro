MERGE-WITH-NITS

Review of `git diff 9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (159f8e996e, 84b8faf0f3, 07fe78d92d).

## Plan conformance

| Plan item | Status |
|---|---|
| 1. Stop ends a prompt read at its next piece/chunk end, keeps what was read as a cancelled read, saves chats, ends | done (159f8e996e) |
| 2. Same for a stop while several chats write; no second signal path | done (84b8faf0f3) |
| CPU tests that fail without the change | done (159f8e996e, 84b8faf0f3) |
| Finish with REPORT-host-sigterm-142.md (20 lines) | done (07fe78d92d, 20 lines) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree; VER-6 format followed)

## Verification run by reviewer

- `host_loop_test` built and run (host + fake-device seats): OK, rc=0.
- HIP `-fsyntax-only` (gfx1201, syntax toolchain, via tools/hip_syntax_check.py configure) on the changed HIP/C++ units only: `models/nemochonk/model/nc_model.cpp` OK, `runtime/sched/src/host_loop.cpp` OK.
- CUDA build of the changed targets only (`saguaro_host`, `nemochonk_model`, nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=80`): rc=0. sm61/sm70 are rejected by nvcc 13.1, so 80 was used for the compile check; no GPU was loaded.
- GPU tests left to the manager (as in the report): NemoChonk SIGTERM mid-read on a real card, Glimmer beside reads.

## Findings

No correctness bugs found. Feature-off behaviour is unchanged: `stop_` is false until `quit()`, `NcModel::prefill` only adds a flag load per pass (models/nemochonk/model/nc_model.cpp:2477), and `read_ended` uses `reading_.n` when `!stopped` (runtime/sched/src/host_loop.cpp:725). The single watcher path is untouched (app/model_host/stop_signals.hpp:29-41, app/model_host/host_main.cpp:1031-1036); `quit()` only sets the atomic before taking `mu_` (runtime/sched/src/host_loop.cpp:163-170), so no nested-lock issue. `serve/qfn_engine.py` untouched. No outside-repo paths or secrets in the diff.

Nits:

- `HostLoop::~HostLoop` (runtime/sched/src/host_loop.cpp:116-126) does not clear the model's `stop_flag_` pointer set in the constructor (runtime/sched/src/host_loop.cpp:60). Harmless today (the loop outlives use in host_main and in the tests, and a new loop re-points it), but a model reused after its loop would hold a dangling pointer.
- `NcModel::prefill`'s early stopped return (models/nemochonk/model/nc_model.cpp:2477-2478) skips the trailing `stepped_` event wait; the wait is deferred to the next pass's `event_host_wait`, and the quit path exits anyway. Safe, but worth a comment if a non-quit caller ever uses the flag.
- `quit_cases`' first case (app/model_host/tests/host_loop_test.cpp, SlowModel) does not exercise the stop flag (SlowModel ignores it; it covers the pre-existing chunk-end cancel). The stop-flag path is really exercised by `quit_between_pieces_case`, which also proves reuse of the kept piece (`reused == 7`).

## Deferred / disclosed by coder, accepted

- Client cancels (bstop) still wait for the current prefill chunk; only `quit()` raises the flag. The plan's scope is the SIGTERM/quit signal, and this is disclosed in REPORT-host-sigterm-142.md:19-20.
- Other families (GLM, DS4, QFN) ignore the flag and end at call end, per the interface contract (include/saguaro/model/model.hpp:480-483); only NemoChonk's multi-pass prefill needed the check.
