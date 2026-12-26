MERGE-WITH-NITS

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree; D-069 checked - no product-name decision added)

## Plan conformance

| Plan item | Status |
|---|---|
| 1. Audit every error exit between capture begin and end in ling, file:line, which leave the stream capturing and what the next step does | done (8d6b52e837, REPORT-graphs-ling-capture-142.md:2-4; verified against base f396d453: BeginCapture src/ling/ling_model.cu:3936, EndCapture :3938, Instantiate :3939, Launch :3942, window :6262-6268) |
| 2. Fix as the engine that already handles this does, end capture / drop half graph / rerun uncaptured / go on; CPU fake test that fails without the fix; check glm, hy4, ik2, mm3, fix there only if same few lines else list | done (8d6b52e837: src/ling/ling_capture.hpp, src/ling/ling_model.cu:3960-3975 and :6291-6306, tests/ling_capture_test.cpp; glm/mm3/hy4 checked, ik2 five sites listed at REPORT:17) |
| Finish with REPORT-graphs-ling-capture-142.md, 20 lines, verdict first | done (f942b8f346, 20 lines) |

## Verification run by reviewer

- CPU test, one at a time: `c++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc/ling tests/ling_capture_test.cpp` and ran it - ALL ling_capture_test PASSED (success, body-throws, end-fails, instantiate-fails, begin-fails, direct-throws).
- CUDA build, changed targets only, -j 6: forced rebuild of src/ling/ling_model.cu into scratch/cuda-build with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`, targets saguaro-ling and ling_capture_test - exit 0, no warnings/errors.
- HIP: configured once via tools/hip_syntax_check.py functions (--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201), then -fsyntax-only from compile_commands.json for the only changed HIP file, src/ling/ling_model.cu - exit 0. Full sweep not run. src/ling/ling_capture.hpp and src/ling/ling_model.hpp are covered through that compile; tests/ling_capture_test.cpp, CMakeLists.txt and the workflow have no HIP part.
- No GPU use: no GPU test binaries, engine, or nvidia-smi run.

## Findings

### Nits

- src/ling/ling_model.cu:3960-3975 - graph_ok is computed once before the GPU loop, so after a capture failure on gi 0 sets graphs_broken_, a later GPU in the same step still attempts a capture (then falls back). Harmless (broken is set, later steps go direct) but the second attempt is wasted work; recomputing graph_ok per GPU would avoid it.
- src/ling/ling_model.cu:3972 and :6303 - a CK(cudaGraphLaunch) failure after a successful capture still throws with graph_ready true, so the next step retries launch only. Pre-existing behaviour, not a capture-mode leak, and the report states it (REPORT:3); leaving it is acceptable.
- src/ling/ling_capture.hpp:29 - the State values passed in from the caller are ignored by capture_or_fallback (it uses locals). Harmless on first capture, where gs.graph/gs.graph_exec are null, but the unused input is slightly misleading.
- REPORT-graphs-ling-capture-142.md:5-6 - the reference pattern is cited by file:line range (mm3 src/mm3/mm3_model.cu:4517-4532, glm src/core/glm_layer_graphs.hpp:85-88) but not quoted verbatim, as plan item 2 asked. The fix does follow the pattern (verified: EndCapture always, half graph destroyed, body(false) rerun, graph_on/graphs disabled); documentation nit only.

### Checked, no finding

- Correctness: helper always calls end_capture after a successful begin (src/ling/ling_capture.hpp:41), destroys a half graph on body/end/instantiate failure, clears the error, sets broken and runs the fallback once; a fallback throw propagates only after capture is closed. CaptureOps (src/ling/ling_model.cu:59-79) returns bool and never throws, so CK cannot strand a capture. Instantiate failure destroys both graph and any exec (src/ling/ling_capture.hpp:53-56).
- Feature OFF unchanged: the graph_ok=false path, the pos==0 path and the replay path are byte-for-byte the old sequences; a successful capture is begin/body/end/instantiate/launch in the old order. graphs_broken_ only adds a gate in step() and step_window() (src/ling/ling_model.cu:3945, :6279).
- Locks/threads/stdout: no locks, threads or output added; capture runs in the existing single-threaded step loop.
- Generated file: serve/qfn_engine.py untouched.
- Other engines: glm safe (src/core/glm_layer_graphs.hpp:85-88, src/core/glm_dflash.cu:1661-1700), mm3 safe (src/mm3/mm3_model.cu:4517-4532), hy4 has no BeginCapture/EndCapture; ik2 gap correctly listed, not fixed (src/ik2/ik2_main.cu:7686, 8595, 9032, 10049; src/ik2/ik2_draft.cu:1120).
- No paths outside the repo and no secrets in code changes (only the toolchain paths already named in the plan's HIP command appear, in REPORT:15).
- GPU tests (capture-failure injection and bit-identical replay) remain for the manager, as the plan is CPU-only.
