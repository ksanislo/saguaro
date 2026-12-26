# REPORT-gl-grow-fail-141 - a failed growth leaves a usable state

## Cause (what the next step did, by reading)

- `DevBuf::ensure` (old `models/glimmer/glm_model.cpp:117-124`) freed the old buffer
  before allocating the new one. On refusal `dev_alloc` throws, leaving `p == nullptr`
  and `bytes == 0` with the old cap still recorded.
- `Work::owned` (old `glm_model.cpp:247-255`) set `p[b] = own[b].p` only after the
  whole `ensure` loop, and set `cap` only at the end. A throw mid-loop therefore
  left already-grown buffers freed while `p[]` still pointed at their old bases, and
  `cap` at the old size. The next step's `launch_step` / `decode_walk` calls
  `grow()` again, but a step that read `w.p[]` / `w.f()` between the throw and the
  retry (e.g. the `begin_step` fallback at old `glm_model.cpp:2431-2441`) used
  dangling pointers.
- `ensure_lanes` (old `glm_model.cpp:2345-2352`) ran `step_logits.ensure(...)`
  before `++ws_gen`. If `ensure` threw after freeing `step_logits`, `ws_gen` was
  unchanged, so a prepared stage (which captures `step_logits.f()` in
  `run_segment`'s head segment, old `glm_model.cpp:2128,2167`) could still be
  replayed over the freed base, and a direct `launch_step` used `step_logits.f()`
  == nullptr / `step_logits.p` in its `copy_cards_async` (old `:2403`).
- `grow()` itself was already fixed in HEAD (`057406de07`): `ws_gen` is bumped
  before any allocation there. `Work::host` had the same free-first pattern for
  the pinned `pos` buffer.

## Fix

- `models/glimmer/glm_devbuf.hpp` (new): `DevBufT<Alloc>` allocates the new
  buffer first and frees the old one only on success; a throw keeps the old
  pointer, bytes and contents. Production alias `DevBuf = DevBufT<GlmDevAlloc>`.
- `models/glimmer/glm_work.hpp` (new): `Work` / `Dims` / `buf_bytes` / `StagedAt`
  moved here as `WorkT<Dev, Pin>`. `owned()` re-points `p[b]` as each buffer
  grows and advances `cap` only once every buffer and `step_in` hold the new
  size; `host()` allocates the new `pos` before freeing the old one.
- `models/glimmer/glm_model.cpp`: includes the two headers, old definitions
  removed; `ensure_lanes()` now bumps `ws_gen` before `grow()` /
  `step_logits.ensure()`, so a throw leaves every prepared stage stale.
- `models/nemochonk`: no change. The same fault is not there:
  `dev::Buf::grow` (`model/nc_dev.cpp:315-320`) allocates the new `Buf` and
  copies before move-assigning over the old one;
  `PartArena::ensure`'s VRAM growth (`model/nc_state.cpp:347-352`) likewise
  allocates and copies before replacing `dev_[i]` / the view;
  `act_grow` (`model/nc_ops_gpu.cu:112-115`) assigns from a freshly
  constructed `dev::Buf`. A refusal in any of them leaves the old buffer in place.

## Test

- `models/glimmer/tests/glm_grow_fail_test.cpp` (registered in
  `models/glimmer/CMakeLists.txt`, label `glimmer`, CPU only, no fixtures):
  an injected failing allocator (`FailAlloc`, tracks live pointers, refuses a
  chosen allocation call) drives `DevBufT::ensure` (the `step_logits` place),
  `WorkT::owned` (the `grow()` place: failure on the second buffer, and on
  `step_in` after every `own[]` buffer), and `WorkT::host`. Asserts the old
  buffer/bytes/contents, the old cap and `pos_cap`, `p[]` synced to live
  bases, and that the retry grows.
- Verified failing without the fix: with `ensure` / `owned` / `host` reverted
  to free-first, the test reports 28 of 263 checks failed; with the fix,
  `glm_grow_fail_test: OK (264 checks)`.

## Suites run

- `ctest -R '^glm_grow_fail_test$'` (CPU build, `MAYA_BUILD_TESTS=ON`):
  1/1 passed.
- CPU build of `glimmer_model` + `glm_grow_fail_test`: clean.
- HIP syntax check (no GPU): `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`:
  `app 2 of 2, engines/qfn 270 of 270, ggml 56 of 56, models/ 44 of 44,
  runtime/ 20 of 20, scratch 6 of 6, src/ 193 of 193, tests/ 75 of 75,
  tools/ 2 of 2 - HIP compiles clean for gfx1201`.
- No GPU tests were run (no card use). GPU-side confirmation left to the
  manager: on a card, force a workspace-growth allocation refusal (e.g. shrink
  free VRAM between a small and a large step) and check the next step either
  retries the growth or falls back without reading freed buffers, and that
  prepared stages are re-captured after the failed `ensure_lanes`.

## Open questions

- None blocking. `build_comms` (old `glm_model.cpp:1165`) still clears its
  flag vectors before allocating `recv` / `sums`; a throw there leaves
  `comm_cap` unchanged so the next `grow()` rebuilds it, and no step runs
  between the throw and the rebuild - left as is, outside this plan's
  `grow()` / `ensure_lanes()` scope.
