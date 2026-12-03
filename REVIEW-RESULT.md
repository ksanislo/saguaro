# Review result - G21 (the elastic state also under --kv-streaming), re-review after the fixes

Diff `44f40891f59f2e6248369d6b21b5c973da762d56..HEAD` (9 commits, 13 files) against
PLAN-g21-glm-elastic-streaming.md, REPORT-g21-glm-elastic-streaming.md and FIX-REPORT.md.
The prior round's FIX-FIRST findings were re-checked where they live, and the whole diff was read
again around them. No code was edited here.

## Verdict: MERGE-WITH-NITS

All four prior findings are fixed as claimed (cfa5904fe, 5002b8287, 02919af3e, 083ea7806 - each
verified in the code below, not in its commit message), the two Info items stayed by argument that
holds. Nothing found in the re-read needs a change before merge; what follows are nits and notes.

## Findings by severity

### Medium

None. (The previous round's Medium - `seq_alloc_arenas'` elastic branch refusing
`kv_stream_make`'s by-design null-with-empty-err on a no-DSA part at `SAGUARO_GLM_SEQS`>1 - is
fixed: `src/core/glm_multi.cu:1151` now reads `if (c.kv == nullptr && !err.empty()) return false;`,
mirroring the static branch at :1193; the seq-0 load already tolerated it, `kv_stream_setup`
returns success on null-with-empty-err (`src/core/glm_model.cu:1150-1154`), and both later readers
of the stream guard the null (`kv_ctl_ring` `src/core/glm_multi.cu:907`, `seq_release` :956).)

### Low

1. **A streamed-elastic part whose `el_create` is refused now plans short by the ring's rows** -
   the merged `glm_plan` branch (`src/core/glm_model.cu:1863-1876`) prices `fast && el_plan`
   elastically: the ring rows and pool rows are out of the card memory (correct for the elastic
   load). But when `el_create` refuses, the load falls back to the STATIC streamed state
   (`src/core/glm_model.cu:3918` -> the else branch at :3962, `cudaMalloc` of the whole streamed
   state including the ring's window rows at :3963) - and pre-G21 the streamed plan always priced
   exactly that static shape (`if (fast && kv_cells == 0 && el_plan)` left `kv_cells > 0` on the
   static price). A refusal is the rare path (it prints its reason and loads), it is bounded by the
   window's rows (~32 MB a DSA layer at the setup's figures), and G20's non-streamed branch carries
   the same gap larger (there the fallback is ctx-sized); the report's open question 2 already
   points at this branch as the place to adjust if a 16 GB split plans off. No action needed now.

2. **The `ctl[kKvCtlBacked]` write is a synchronous `cudaMemcpy` taken under `el_mu_`, on a stream
   the fast path deliberately does not order on** - `kv_ctl_ring` (`src/core/glm_multi.cu:894-915`)
   is called with `el_mu_` held from `seq_grow` (:884) and `seq_release` (:977), and rides the
   legacy NULL stream while the engine's streams are non-blocking by design (the `reset()` comment,
   `src/core/glm_model.cu:847-851`, is explicit that nothing orders a legacy-stream op before
   `fast_->cs`). The safety does not rest on stream order and correctly so: within a conversation
   the backed count only grows and is written after the map op that backs it; the reset kernel
   leaves ctl[10] alone (`src/kernels/cuda/kv_stream.cu:181-185`) so a reset that overtakes the copy
   still ends at the copied value; the shrink case (`seq_release`) device-syncs at :970 before
   unbacking, and maps are per sequence, so a racing resolve on another sequence reads its own
   entry. The FIX-REPORT's reason to keep the copy inside the lock (:44-52) is right - hoisting it
   would drop the writes' serialization against `seq_grow` that keeps "a value a resolve can read
   was true at some point" airtight. What is left is a host stall under the lock at every grow step
   (every `SAGUARO_GLM_ELASTIC_STEP`, 4096 positions); the manager's long-conversation run (its
   item 4) is where a decode hitch there would show first.

3. **CI compiles the new test with `-DNDEBUG`, so its asserts are compiled out in CI** -
   `.github/workflows/tests.yml:54` builds `tests/glm_memory_test.cpp` with `-DNDEBUG`, and every
   check in `check_kv_ring_backed` (`tests/glm_memory_test.cpp:143-170`) is a runtime `assert`. The
   new checks therefore never run in CI as wired - a pre-existing quirk of this file that the new
   test inherits, not introduced here. Verified locally instead, both ways: asserts ON (`c++
   -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude`) PASSED, and the CI line (`-DNDEBUG`) built and
   ran green.

### Info

4. **A ring of <= 1024 slots is fully backed at the load** - `glm_kv_ring_backed` clamps to the
   ring (`src/core/glm_memory.hpp:434-444`: `min(ring_slots, max(1024, stepped))`), so with
   `--kv-resident` windows that are <= `kKvResolveBlock` pools wide (large `kpool`, small window)
   the load's `seq_grow(0, 1)` (`src/core/glm_model.cu:3953-3960`) maps the whole ring at once and
   ctl[10] equals `n_slots`, making the sweep clamp inactive - exactly the static ring's shape,
   correct, but the CHANGELOG's "backed slot by slot as the conversation resolves" only bites for
   rings above the floor (at the default geometry's `idx_kpool = 4` and the setup's 32768-position
   window: 8192 slots - it bites there). A sentence's worth of nuance for the docs at most.

5. **Explicit `SAGUARO_GLM_ELASTIC_KV_GB` under the ring floor now refuses the load** - the
   load-time `seq_grow(0, 1)` must map the 1024-slot floor (4 MB a DSA layer at 512-wide FP16
   latents, `idx_kpool = 4`) before any kernel, so a budget smaller than the floors' sum fails at
   the load naming the budget (`src/core/glm_multi.cu:868-876`). Deliberate per FIX-REPORT :54-61
   ("backed before read": an engine that loaded past it would fault at the first clock step), and
   the shipped defaults load: 250 MB with the pool, one context without, both above the floor.

## What was checked clean

- **The ring's arithmetic and the clock's floor.** `glm_kv_ring_backed`
  (`src/core/glm_memory.hpp:430-444`): the floor = 1024 = `kKvResolveBlock`
  (`include/maya/kernels/glm_kv_stream.hpp:35`), pinned by the static_assert in the GPU builds
  (`src/core/glm_fast_state.hpp:40-47` - both namespaces verified, and the CPU test's literal
  assert at `tests/glm_memory_test.cpp:145` is the CPU-side twin; fix 4 verified). One sweep step
  (RT=1024 threads, `src/kernels/cuda/glm_kv_stream.cu:76-105`) can only name the same slot twice
  when n < 1024; `kv_stream_make` refuses rings under 1024 slots
  (`src/core/glm_model.cu:985-988`), so n is always >= 1024 whether the clamp reads 0 (whole ring)
  or the backed count (>= floor). The overflow path (placed < need) stays unreachable: a resolve
  claims at most `idx_top_k / idx_kpool` = <= 512 blocks (`include/maya/core/glm_model.hpp:89-90`)
  < the floor. Degenerate inputs (kpool <= 0, step 0, pos < 0, ring under floor) are clamped and
  tested.
- **Backed-before-read protocol.** Load: `kv_stream_setup(kv_cells)` then `seq_grow(0, 1)` before
  any kernel can run (`src/core/glm_model.cu:3952-3960`); every grow re-says (`glm_multi.cu:884`);
  `seq_release` device-syncs, unbacks, re-says (:968-978); the reset kernel keeps ctl[10]
  (`kv_stream.cu:185`), a fresh arena's memset starts it at 0 = whole ring
  (`glm_model.cu:1027-1029`), and `kv_stream_reset_maps` re-says whatever path arrived
  (`glm_model.cu:1163-1167`). Grow and the write are serialised under `el_mu_`; backing never
  shrinks inside a conversation (the only grow-region unbacks are `seq_release` :973 and
  `el_destroy` :1008 - the expert-pool lending (`glm_multi.cu:500-545`) unbacks expert slots only).
  `kKvCtlBacked = 10` sits outside the u64 counters at [4]-[9] (`include/maya/kernels/kv_stream.hpp:62-69`).
- **OFF stays as it was.** `SAGUARO_GLM_ELASTIC=0`: the plan branch needs `el_plan`
  (`glm_model.cu:1863`), the load needs `el_want` (:3918) - both skipped; the static load and the
  static price are the pre-diff code plus the arena memset. Elastic-without-streaming:
  `ring_rows = 0` -> `lat_rows = ctx` -> the G20 layout verbatim, the fourth grow element 0.0 ->
  `el_need_bytes` reduces to the old `min(cap, ceil(bpt x tokens))` rounded up
  (`glm_multi.cu:381-393`), and the elastic line prints the same text (the added `%s` is empty).
  Static streamed: fresh ctl[10] is memset 0, the reset leaves it 0, and the sweep clamp no-ops at
  0 (`glm_kv_stream.cu:84-88`) - the resolve computes exactly as before; the QSA resolve never
  reads [10] (`src/kernels/cuda/kv_stream.cu:86-152`).
- **Layout coherence.** The ring region's bytes match the maps: cap / slot_bytes = ring_rows /
  `idx_kpool` = `K->slots` (`glm_model.cu:978`), exact because `kv_resident_cells` rounds the
  window to whole pools (`glm_model.cu:882-890`); `seq_alloc_arenas` re-derives the same window
  from the same call (`glm_multi.cu:1143`). The seq-N streams get the ring layout and their own
  maps (:1146-1152), and `kv_ctl_ring` picks `kv_` for the bound sequence and `seq_[s].kv`
  otherwise (:905-907), which is exactly `seq_bind`'s swap.
- **Locks, threads, stdout.** `el_mu_` is non-reentrant and `kv_ctl_ring` acquires no lock, so the
  calls under it (seq_grow, seq_release) nest nothing; the reset-path call takes it nowhere. No new
  threads; every new print is one `std::fprintf(stderr, ...)` line (the load's elastic line, the
  ring's streaming line, SETTINGS/CHANGELOG text) - no stdout writes, nothing interleaved mid-line.
- **The generated file.** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are not in the
  diff - nothing to extract.
- **The tests exercise the change.** `check_kv_ring_backed` hits the floor, a step past it,
  ceil-at-a-step, the capacity clamp, ring-below-floor, no ring, degenerate kpool/step and a
  kpool x step x pos sweep with the in-use/capacity/whole-step invariants
  (`tests/glm_memory_test.cpp:143-170`) - the only part of the sizing math a CPU can reach; the
  kernel-side cap, the map writes and the reset keep can only be card-tested and are on the
  manager's list.
- **Fixes 2-4 where they live.** The SETTINGS row has its three cells back
  (`docs/SETTINGS.md:139` - "Works with `--kv-streaming` since G21: ... pinned as written." with
  the `_POOL` sentence in column three); `glm_plan`'s pair is one branch whose old pair covered
  every `kv_cells` (`src/core/glm_model.cu:1863-1876`); the static_assert's two names resolve
  against the two headers `glm_fast_state.hpp` includes (:10, :12) and every CUDA/HIP TU of the GLM
  core that includes it recompiles the pin.
- **Paths and secrets.** No out-of-repo path, no URL, no key or token in the diff's code or docs
  (a report line quoting the house venv python for the check command is prose, not a dependency).

## Checks run here (CPU only, one at a time; nothing on a GPU)

- `c++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude tests/glm_memory_test.cpp` (asserts ON) ->
  "GLM memory policy checks passed (CPU only)".
- `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Iinclude tests/glm_memory_test.cpp` (the CI
  line) -> passed (see nit 3 for what that means).
- `/opt/llm/saguaro/.venv/bin/python tools/check_hip_compat.py` -> green (the SyntaxWarning is the
  tool's own pre-existing probe line).
- Binaries and any scratch under `./scratch/`. No nvcc/hipcc here, so the `.cu`/kernel changes are
  verified by reading; their first compile is the manager's build.

## Left to the manager on a card (unchanged from REPORT-g21's list, restated with the fixes)

1. Build both flavors (CUDA; HIP with `SAGUARO_GLM_ELASTIC`/`SAGUARO_GLM_HIP_VMM`) - includes the
   static_assert's first real compile (nit: fix 4).
2. `glm_kv_stream_parity` (`src/kernels/glm_kv_stream_parity.cpp`) - its maps' ctl memset to 0
   (`:45-49`) keeps the changed resolve on its old whole-ring behavior, as expected.
3. 9070 XT, the batch's `--kv-streaming on` config: the elastic load line with the ring suffix and
   the `KV streaming: ... elastic VRAM ring` line; no `off with --kv-streaming` (grep-verified gone
   from the tree).
4. A long conversation crossing ring steps: stepped VRAM growth, no `could not back context
   memory`, no fault, parity vs `SAGUARO_GLM_ELASTIC=0` (and watch for a decode hitch every
   `_STEP` - nit 2).
5. A second conversation after a reset (ctl[10] survives), a context away/back (`seq_release` ->
   re-say), and `SAGUARO_GLM_SEQS=2` streamed on the elastic state - a split part with only KDA
   layers must now load (the fixed Medium).
6. `tools/mem_vs_ctx.py` at 1M streamed + elastic: the declared pin reads the host ceiling, card
   use follows the conversation, not window + context.
