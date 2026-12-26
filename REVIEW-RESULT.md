VERDICT: MERGE-WITH-NITS

Review of `git diff 057406de07a7ef09f4601e0b441f429724892943..HEAD` against PLAN-gl-grow-fail-141.md and REPORT-gl-grow-fail-141.md. No code edited. Ran myself: CPU build + `ctest -R '^glm_grow_fail_test$'` (1/1, OK 264 checks), a free-first revert of the two new headers built in scratch (test fails 28 of 263), the full HIP syntax check, and a CUDA sm_75 build of `glimmer_model` + `glm_grow_fail_test` (exit 0, test OK 264). GPU tests were not run.

## Findings

### Correct (verified by reading and by test)

- `models/glimmer/glm_devbuf.hpp:19-25` — `DevBufT::ensure` allocates the new buffer before freeing the old one, so a throw leaves `p`/`bytes` (and contents) untouched. The allocators throw on refusal (`models/glimmer/glm_mem.hpp:21-22`, `glm_mem_cpu.cpp:16-20`, `glm_mem.cu:46-50`), and `dev_free`/`pinned_free` do not throw. This covers the `step_logits` place (`models/glimmer/glm_model.cpp:2200`) and every `Work` buffer.
- `models/glimmer/glm_work.hpp:146-157` — `WorkT::owned` re-points `p[b]` as each buffer grows and advances `cap` only after every `ensure` and `step_in.ensure` succeed, so a mid-growth throw keeps the old cap with every `p[]` on a live base and the next call retries. `WorkT::host` (`glm_work.hpp:122-128`) does the same alloc-before-free for the pinned `pos`.
- `models/glimmer/glm_model.cpp:2194` — `ensure_lanes` now bumps `ws_gen` before `grow()` and `step_logits.ensure()`. `ws_gen` is compared by equality at `models/glimmer/glm_model.cpp:2069,2087`, so a throw at either allocation now leaves every prepared stage stale instead of replaying it against a freed base. The double bump with `grow()` at `glm_model.cpp:1107` is harmless.
- `models/nemochonk` no-change claim verified: `models/nemochonk/model/nc_dev.cpp:315-320` (`Buf::grow` allocates and copies before move-assign), `models/nemochonk/model/nc_state.cpp:347-352` (`PartArena::ensure` likewise), `models/nemochonk/model/nc_ops_gpu.cu:112-115` (`act_grow` assigns a freshly built `dev::Buf`).
- Behaviour with the feature off: no switch is involved; on the success path the same buffers at the same sizes are produced, only the alloc/free order inside `ensure`/`host` differs, so output is unchanged. No locks, threads, or stdout lines were touched; `serve/qfn_engine.py` is not in the diff; no out-of-repo paths or secrets; no card-name decisions added (D-069 clean).

### NIT

- `models/glimmer/glm_devbuf.hpp:21-23`, `models/glimmer/glm_work.hpp:124-126` — alloc-before-free means the old and new buffers coexist during growth, so peak workspace memory during a grow is old + new rather than max(old, new). This is the standard exception-safe pattern and the plan's directed fix; a growth that now fails on a tight card fails safely (old cap kept, retry). Acceptable trade-off, noted for the record.
- `models/glimmer/tests/glm_grow_fail_test.cpp` — covers `DevBufT::ensure`, `WorkT::owned` (second-buffer failure and `step_in` failure), and `WorkT::host` directly, and was shown to fail without the fix (28 of 263, reproduced from the committed headers reverted in scratch). It does not cover the `ensure_lanes` `ws_gen` reorder (`models/glimmer/glm_model.cpp:2194`), which needs the graph/stage machinery and is verified by reading instead.
- `models/glimmer/glm_work.hpp:153-156` — `owned` advances `cap` before `host(m)` (unchanged from base). If the pinned allocation throws, `cap` is at the new size while `pos_cap` is old; the next `owned(m)` call skips the ensure loop and retries `host(m)`, and no step runs between the throw and the retry because `grow()` is the first thing in `launch_step`/`decode_walk`. Safe and pre-existing; left alone.
- `models/glimmer/glm_model.cpp:1008-1013` — `build_comms` clears its flag vectors before allocating; the report's open question is accurate (`comm_cap` is unchanged on a throw, so the next `grow()` rebuilds it). Out of the plan's `grow()`/`ensure_lanes()` scope; acceptable.
- The coder's report does not list a CUDA build; the reviewer ran it instead (sm_75, clean — see Plan conformance). The sm_61 half cannot run on this host (CUDA 13.1 only); see BLOCKED.md.

## Plan conformance

| Item | Status |
| --- | --- |
| PLAN item 1: show by reading (file:line) what the next step does after a failed growth | done (REPORT cause section, `27c3619f51`/`7551135449`) |
| PLAN item 2: fix — failed growth keeps old buffers and old cap; a recorded step never points at a freed buffer | done (`27c3619f51`: `glm_devbuf.hpp`, `glm_work.hpp`, `glm_model.cpp:2194`) |
| PLAN item 3: same check in models/nemochonk by reading; fix only if the fault is there | done — read, fault absent, no change (REPORT, verified by reviewer) |
| PLAN item 4: CPU test with a failing allocator for each place, failing without the fix | done (`3d6c4bf486`: `glm_grow_fail_test.cpp`); reviewer reproduced 28 of 263 failing on free-first headers and OK (264) with the fix |
| PLAN item 5: REPORT-gl-grow-fail-141.md, short: cause, fix, test, suites run with counts | done (`7551135449`) |
| ref/RULES.md: no card run, no model start | done (CPU + syntax checks only; GPU confirmation stated in REPORT for the manager) |
| ref/RULES.md: HIP syntax check | done (coder + reviewer rerun: app 2/2, engines/qfn 270/270, ggml 56/56, models/ 44/44, runtime/ 20/20, scratch 6/6, src/ 193/193, tests/ 75/75, tools/ 2/2 — clean for gfx1201) |
| ref/RULES.md: build for CUDA sm_75 | done by reviewer: `scratch/build-cuda` with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES="75"`, `glimmer_model` + `glm_grow_fail_test`, exit 0 |
| ref/RULES.md: build for CUDA sm_61 | BLOCKED (see BLOCKED.md: CUDA 13.1's nvcc rejects compute_61; CUDA 12.x is not on this host) |
| ref/RULES.md: CPU tests on fake cards | done (`glm_grow_fail_test`, CPU only, injected failing allocator) |
| ref/RULES.md: commit per piece, report short, no push | done (three commits, no push) |

Rules checked: none touched
