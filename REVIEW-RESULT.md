# Review - shared-openings-gl-142

VERDICT: MERGE-WITH-NITS

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree; D-069 checked from REVIEW-BRIEF.md - no card-product-name decision in the code; the only product-name mention is the REPORT's note that the CUDA build used sm_75, build-arch only)

Reviewed `git diff 9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (353003b0a5, d327437a65, fee314be94) against PLAN-shared-openings-gl-142.md and REPORT-shared-openings-gl-142.md.

## Findings

- Medium - `Row::root_tried` broadens the OFF path, not just named cuts. runtime/sched/src/host_loop.cpp:633,649-653: on any `mount_root` failure the row now sets `root_tried`, clears `root_at` and reads anew; the old `short_of_memory()` hold-and-retry at the same place is gone for system roots too. Answers are unchanged (host_loop_test OK, including wait_shortfall_cases), but the OFF behaviour is not byte-identical: a short mount of the ordinary system opening no longer waits for memory, it re-reads. Correctness is preserved and the plan's "too little memory for the copy (then read as today)" is met for named cuts; consider gating the no-retry on a named cut (`cfg_.root_doc && r.req.root_doc >= 0`) to restore the hold for system roots.
- Low - the named-cut picture rule is untested. runtime/sched/src/host_loop.cpp:499 reuses the existing "a shared opening holds no picture" rule for a named cut, and root_cut's other guards are pinned in app/model_host/tests/host_loop_test.cpp:1490-1498, but no case mounts (or refuses) a cut at/after a picture start, as docs/research/SHARED-OPENINGS.md section 6 names. Low risk - the rule is shared, not new - but the case is worth one fake-model test.
- Low - the feature is inert end to end until a resolver names the cut. serve/model_host.py:501-503 only forwards a `_root_doc` that nothing in this branch sets (no server-side resolver, as the REPORT's open questions and docs/research/SHARED-OPENINGS.md section 6 follow-ups state). This is outside the plan's "model host only, smallest step", and the setting stays off by default, so it is not a plan miss; the card test needs that driver.
- Low - the too-little-memory test relies on a magic allocation budget. app/model_host/tests/host_loop_test.cpp:1599-1600 (`alloc_budget = 4`, with a comment spelling out the allocation order) passes on both seats today but is brittle to any change in record creation. A Gate fault that refuses only the mount's growth would pin the same behaviour more directly.
- Info - CUDA build architecture. The REPORT's sm_75 build (nvcc 13.1 rejects compute_61) is a build-arch choice, not a runtime decision by card name; no code in the diff reads a card's product name.

No other findings: `root_cut` (runtime/conv/include/saguaro/conv/root.hpp:35-42) enforces past-leading-run, before-last-turn-boundary and `>= min_root`; `HostLoop::open` (runtime/sched/src/host_loop.cpp:493-499) falls back to `root_scan` on any failure and the picture rule still applies; `Store::find_root`/`mount_root`/`save_root` are untouched, so a mounted root is copied into the new record's own regions only. OFF default is held in all three places (runtime/sched/include/saguaro/sched/host_loop.hpp:72, app/model_host/host_main.cpp:109, serve/model_host.py:81). No generated file was touched (serve/qfn_engine.py, wire codec unchanged), no locks/threads added, no paths outside the repo, no secrets. No test assertion was weakened - the only test diffs are a `submit()` parameter and added cases.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Same answer with and without sharing (same rows; rounding only as today's shared system prompt) | done (353003b0a5, d327437a65) - toy_greedy parity asserted for every root_doc case, host and device seats |
| 2 | Sharer never changes or frees the other's memory; ending, saving and giving memory back tested in both orders | done (d327437a65) - donor gone first, sharer gone first, saved-then-restart, parking cases in root_doc_cases |
| 3 | Behind a setting, OFF until measured on a card (settings schema and docs) | done (353003b0a5) - `--root-doc` / config `"root_doc"` / `--settings-file` `"root_doc"`, off by default, pinned in tools/test_cfg7_completeness.py:314; docs/models/glimmer.md "Shared openings" |
| 4 | CPU tests with the fake model: same opening, differs in last token, third chat, first chat gone or saved meanwhile, too little memory for the copy (then read as today) | done (d327437a65) - all five cases in root_doc_cases, run on both seats |
| 5 | Name the card test: time to first answer for 4 chats with the same 20K document, before and after | done (fee314be94) - named in REPORT-shared-openings-gl-142.md "Step 5" and docs/models/glimmer.md; not run (CPU-only plan) |
| - | Finish with REPORT-shared-openings-gl-142.md: what changed (file:line), tests with counts, what still needs a card | done (fee314be94) |

## Verification run by the reviewer (CPU only, one module at a time)

- `cmake --build scratch/build-cpu --target host_loop_test -j 6` (forced recompile of runtime/sched/src/host_loop.cpp and app/model_host/tests/host_loop_test.cpp): rc 0. `scratch/build-cpu/host_loop_test`: OK.
- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_model_host.HostArgsTest serve.test_model_host.OlderHostTest`: 3 tests OK.
- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_cfg7_completeness`: 15 tests OK.
- CUDA: `cmake --build scratch/build-cuda --target saguaro_host -j 6` with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `-DCMAKE_CUDA_ARCHITECTURES=75` (forced recompile of runtime/sched/src/host_loop.cpp, runtime/serve/src/engine_server.cpp, app/model_host/host_main.cpp): rc 0. No GPU code was run. (One pre-existing unused-function warning in runtime/serve/src/engine_server.cpp:51, untouched by this branch.)
- HIP: no check needed. No changed file is `.cu`/`.hip` and none includes CUDA/HIP headers or device code; `saguaro_host`'s TUs are plain CXX even under HIP (CMakeLists.txt:3686-3690; the only HIP source is engines/qfn/src/kernels/cuda/sampler.cu). The 668-file HIP sweep was not run.

## Left to the manager (GPU)

- `shared-openings-gl-142` card test: Glimmer, greedy, one card, four chats each beginning with the same 20,000-token document and a different short question, once with `--root-doc` off and once on (same pack, rows, chunk, sampling). Measure time to first answer for the second, third and fourth chats and the tokens read; pass is later chats reading only their questions with answers identical to the off run. Needs a driver that sets `_root_doc` first.
