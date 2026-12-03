# Fix report - G21 review (REVIEW-RESULT.md, verdict FIX-FIRST)

Four findings fixed, each its own commit; the two Info items changed nothing (why below).
Nothing was run on a GPU: no CUDA/HIP binary, no engine, no nvidia-smi - the card runs stay the
manager's, listed at the end. All paths below are inside this worktree.

## Finding -> what was done

### 1. Medium (FIX-FIRST): streamed-elastic part without DSA layers fails the load at SEQS>1 - FIXED

`src/core/glm_multi.cu:1151` - commit cfa5904fe. The elastic branch of `seq_alloc_arenas` now reads
`if (c.kv == nullptr && !err.empty()) return false;`, mirroring the sibling static branch (:1192):
null with `err` empty is `kv_stream_make`'s by-design "no DSA layer on this part"
(`src/core/glm_model.cu:959-962`), not a failure. The comment now says so. I checked the rest of
the path tolerates the null the way seq-0's does: every later reader guards it - `kv_ctl_ring`
(:907) and `seq_release`'s re-say (:958) both take `SeqCtx::kv` only after a null check.

### 2. Low: broken markdown table row in SETTINGS.md - FIXED

`docs/SETTINGS.md:139` - commit 5002b8287. The `|` that the G21 replacement had put mid-cell is
`". "` again, the way the replaced text joined its sentences; the row now has the table's 4 pipes
(counted) and the `_POOL` sentence is back in the third column.

### 3. Low: glm_plan's two verbatim-identical elastic branches - FIXED

`src/core/glm_model.cu:1863-1876` - commit 02919af3e. One `if (fast && el_plan)` carries both: the
old pair covered `kv_cells == 0` and `kv_cells > 0`, i.e. every value, so the merge is behaviour
preserving; the pricing lines are byte-for-byte what both branches had. The merged comment keeps
the G21 note (where the streamed shape's rows go instead of card memory), which also settles the
report's open question 2: there is now one branch to adjust if a split's streamed plan reads off.

### 4. Low: kGlmKvRingStartSlots mirrored kKvResolveBlock with no compile-time link - FIXED

Commit 083ea7806. A `static_assert` of the equality (`kGlmKvRingStartSlots == (int64_t) kKvResolveBlock`)
sits in `src/core/glm_fast_state.hpp:40-47` - the private header that already includes both
`maya/kernels/glm_kv_stream.hpp` and `glm_memory.hpp`, so every CUDA and HIP build of the GLM core
refuses to compile if either constant moves. It could not go the other way around:
`glm_kv_stream.hpp` includes `<cuda_runtime.h>`, and `glm_memory.hpp` (and with it
`tests/glm_memory_test.cpp`) must stay readable by the CI line, which compiles with `-Iinclude`
only - no CUDA headers there. The two comments the review cited
(`src/core/glm_memory.hpp:431-434`, `tests/glm_memory_test.cpp:145-146`) now name where the pin is;
the test's literal assert stays as the CPU-side check.

### 5. Info: the ctl[kKvCtlBacked] update is race-tolerant by argument - NOT CHANGED

The review verified every writer/reader pair and found the ordering holds; it is listed as a card
check, not a fix. The stall-while-locked observation (`seq_grow` holds `el_mu_` across the
synchronous `cudaMemcpy`, `src/core/glm_multi.cu:884` -> `:914`) I deliberately left: the safety
argument rests on the ctl writes being serialised against `seq_grow`/`seq_release` under that same
`el_mu_`, so hoisting the copy out of the lock would trade a bounded stall for an ordering the
argument no longer covers, for a few microseconds at each grow. The manager's long-conversation and
reset/release runs (its list items 4-5) are the real check, as the review says.

### 6. Info: a tiny SAGUARO_GLM_ELASTIC_KV_GB now fails the streamed load - NOT CHANGED

Deliberate as written ("backed before read": the load's `seq_grow(0, 1)` must map the ring's
1024-slot floor before any kernel runs, `src/core/glm_model.cu:3953-3960`): a budget under the
floor cannot host the resolve, and an engine that loaded past it would fault at the first clock
step - which is exactly what the floor prevents. The defaults load this way as shipped (the review's
own repro is "an explicit budget below" the floor); only an explicit `_KV_GB` smaller than it now
says so at the load, and the load error names the budget.

## Checks run here (CPU only, one at a time)

- `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Iinclude tests/glm_memory_test.cpp -o
  scratch/glm_memory_test && ./scratch/glm_memory_test` (the CI line) -> "GLM memory policy checks
  passed (CPU only)".
- `/opt/llm/saguaro/.venv/bin/python tools/check_hip_compat.py` -> green (the SyntaxWarning is the
  tool's own pre-existing probe line).
- `g++ -std=c++20 -fsyntax-only -Iinclude -Isrc/core -Iref/upstream-llama.cpp
  -I/usr/local/cuda/include` over a scratch TU including `glm_fast_state.hpp` -> parses, so finding
  4's static_assert is verified live (headers only - no .cu was compiled; there is no nvcc/hipcc
  here). Scratch probes: scratch/assert_probe.cpp, scratch/state_probe.cpp.

## GPU work left to the manager (unchanged from the coder's report, plus what the fixes need)

1. Build both flavors (CUDA; HIP with `SAGUARO_GLM_HIP_VMM`) - no `.cu` line here was compiled;
   this is also where finding 4's static_assert gets its first real compile.
2. `glm_kv_stream_parity` (src/kernels/glm_kv_stream_parity.cpp) - the resolve kernel changed.
3. 9070 XT with the batch's `--kv-streaming on` config: the elastic load line with the ring suffix
   and the `KV streaming: ... elastic VRAM ring` line, no `off with --kv-streaming`.
4. A long conversation crossing ring steps: stepped VRAM growth, no `could not back context
   memory`, no fault, parity against `SAGUARO_GLM_ELASTIC=0`.
5. Second conversation after a reset (ctl[10] survives), context away/back (`seq_release` ->
   re-say), and `SAGUARO_GLM_SEQS=2` streamed on the elastic state - with fix 1 in, a split part
   that carries only KDA layers must now load (finding 1's repro), not fail with an empty error.
6. `tools/mem_vs_ctx.py` at 1M streamed + elastic: declared pin still the host ceiling, card use
   following the conversation.
