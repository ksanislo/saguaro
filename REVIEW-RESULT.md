MERGE-WITH-NITS

Review of `git diff f0959635efeb1d864c56d20c3069cdae64cb9e9d..HEAD` (9a672370dc, 34888cee48)
against PLAN-gl-deep-read-143.md and REPORT-gl-deep-read-143.md.

Rules checked: D-069, VER-6 (no SPEC file in this worktree; D-069 checked from REVIEW-BRIEF.md)

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Cost model as a function of depth, fit to measured points, unavoidable arithmetic | done - REPORT-gl-deep-read-143.md:8-45 (fit `1.64 ms + 10.3 ns x depth`, intercept/slope split, KV-bytes and host-tier analysis) |
| 2 | How QFN does the same; what can / cannot be ported | done - REPORT-gl-deep-read-143.md:63-74 |
| 3 | Best three changes by expected gain at 100K/200K/380K, effort, risk, answer-preserving | done - REPORT-gl-deep-read-143.md:76-96 (ring copy, P2P read_sum, both pairs; other levers named with reasons not built) |
| 4 | Best answer-preserving change behind an OFF switch, CPU tests, CUDA build of touched targets, HIP syntax check | done - 9a672370dc: `GLM_READ_RING_COPY` / `GLM_READ_TIMING` OFF by default, `glm_read_host_test` (257 checks), CUDA + HIP re-run by this review (below) |
| 5 | Exact card test: commands, depths, pass criteria; per-chunk timing line behind existing switch | done - REPORT-gl-deep-read-143.md:139-151 (100K/200K/380K, bit-identical + timing criteria); timing line added at `models/glimmer/glm_model.cpp:2735` (`GLM_READ_TIMING`, OFF; there was no prior read timing switch, as the report states) |

No required item is missing or deferred. Push is the manager's job; local commits satisfy the branch.

## Findings

### No correctness bugs found

- Ring-copy layout is right: side records are linear from `pos0` (`glm_read_side_dst`, `models/glimmer/kernels/glm_read.hpp:41-45`) and the ring takes `pos % capacity` (`glm_read_ring_dst`, `models/glimmer/kernels/glm_read.hpp:36-40`), both at the same `fmt.ring` stride computed in `read_attention` (`models/glimmer/glm_model.cpp:2426`). `glm_ring_copy_segments` (`models/glimmer/kernels/glm_read.hpp:95-103`) produces the one/two runs for a wrap, refuses `m > capacity`, and the caller falls back to the original `glm_read_append` on refusal (`models/glimmer/glm_model.cpp:2457-2459`). The copy is enqueued on the same stream `s` after `glm_read_attn` and before the KV event, so ordering against the old append is unchanged.
- OFF behaviour is unchanged: `ring_copy_` defaults to false and is only set in `build_read_buffers()` (`models/glimmer/glm_model.cpp:1501`); with the switch off the original `glm_read_append` into the ring runs verbatim (`models/glimmer/glm_model.cpp:2460-2462`). The timing line prints only when `GLM_READ_TIMING=1`, from `read_end` after workers join (`models/glimmer/glm_model.cpp:2730-2736`) - no lock nesting, no concurrent stdout interleaving.
- Switch predicate `v[0] == '1'` matches the pre-existing `GLM_TP_FUSE` convention (`models/glimmer/glm_model.cpp:286`).
- No generated file touched (`serve/qfn_engine.py` absent from the diff); no paths outside the repo, no secrets, no new decision by card product name (D-069: the only T4 mentions are pre-existing comments at `models/glimmer/glm_model.cpp:89,92`).

### Nits (non-blocking)

1. `models/glimmer/tests/glm_read_host_test.cpp:99-101` - the ring-view check verifies only the first byte of each copied record. The slot-for-slot copy loop above it (`models/glimmer/tests/glm_read_host_test.cpp:67-78`) checks full strides, so coverage is adequate, but the view check could assert the whole stride cheaply.
2. `models/glimmer/kernels/glm_read.hpp:107` - `glm_read_timing_on` accepts any value starting with `1` (`"10"`, `"1x"`). Consistent with the existing `GLM_TP_FUSE` pattern, so not a defect; note only.
3. The device `d2d_async` copy path itself is compile-checked only; its bit-identical claim rests on the deterministic quantiser, and the card test in the report (step 2, bit-identical first tokens/logits) is the real proof. This is plan-sanctioned: the plan is CPU-only and the manager runs the cards. The timing line, the fallback, and the segment math are all exercised on CPU.

## Verification run by this review (no GPU)

- CPU configure `scratch/review-cpu` (`-DMAYA_ENABLE_CUDA=OFF -DMAYA_BUILD_TESTS=ON`): `glimmer_model` and `glm_read_host_test` built clean; `glm_read_host_test` - 257 checks passed.
- CUDA configure `scratch/review-cuda` (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON`): `glimmer_model` and `glm_read_host_test` built with `-j 6` - `glm_model.cpp` and `kernels/glm_read.cu` compiled; `glm_read_host_test` - 257 checks passed.
- HIP: configured once via `tools/hip_syntax_check.py`'s own configure functions (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`), then `-fsyntax-only` from `compile_commands.json` for the changed files with a HIP part: `models/glimmer/glm_model.cpp` and `models/glimmer/kernels/glm_read.cu` (which includes the changed `glm_read.hpp`) - both pass. `tests/glm_read_host_test.cpp` has no HIP entry (HIP configure builds no tests) and needs no HIP check; `CMakeLists.txt` is build-system only.
- No GPU runs: no CUDA/HIP test binaries, no engine, no `nvidia-smi`. Card test left to the manager exactly as the report names it.
