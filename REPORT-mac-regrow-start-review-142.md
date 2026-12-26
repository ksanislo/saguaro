# mac-regrow-start-review-142 - review report

Base: `saguaro/q1-mac-regrow-start` (9cb6cab422); reviewed commit d0ff570445 (4 files, +49).
Verdict: **MERGE** - with the one small fault below fixed here and pinned by a test.
CPU only: no card run, no engine, no `nvidia-smi`/ROCm load. All builds/tests are in `scratch/`.

## Step 1 - `Broker::add_slot` (broker.hpp:125)

- Only production caller: `engines/qfn/src/program/generate.cpp:16239`, inside
  `#if defined(SAGUARO_GPU_METAL)`, in the `unified_drain_on` setup block, right after
  `ubroker->add(uarena_ev.get())`. The only other caller is the test seat
  (`unified_drain_test.cpp:260`, "as generate.cpp"). `note_slot` (`broker.hpp:364`) is
  already used by `grow`, `settle`, `lend`, `external_pressure`.
- Called twice: safe - `note_slot` scans `slots_` and returns on a duplicate, so the slot
  is offered once. Pinned by a new `broker_test` block (add_slot twice -> one offer per
  evictable; a different device is a different slot).
- A slot that ends: there is no `remove_slot`; `slots_` is never erased. That is safe for
  the only caller: `ubroker` is a `unique_ptr` owned by the serve function for its whole
  life, the slot is `(unified, 0)` for that life, and its free-bytes lambda reads
  `window_unified_free()`, not a per-slot resource. A generic caller adding a slot that
  then ends would keep being offered by `regrow()` - the same contract `grow`/`settle`
  already have, and no other caller does it.
- Two threads: `add_slot` touches the unsynchronized `slots_` vector, exactly like
  `add`/`grow`/`settle`/`external_pressure`. The header's rule stands (broker.hpp:15-19):
  single-threaded except the growth queue. The one call runs at startup, before
  `fmonitor.start()` and before any `foreign_unified_tick` - owner-thread only, as used.
- CUDA/HIP: no change. `add_slot` is an additive one-line wrapper over `note_slot`;
  the caller line is Metal-guarded. `pbrokers`/`hbroker`/`ds4_broker` never call it and
  their `regrow()` behaviour is byte-for-byte as before (slots still noted by the calls
  that already noted them).

## Step 2 - `unified_drain.hpp`: the new no-CLEAR start

- Grow while macOS is short? `tick()` now arms only when `level() == 0`, and
  `attempt()` re-checks `level > 0` and the `settled()` (5 s of running answers) guard
  before any step. One fault was real and is fixed here: the new arm checked the level
  but not the share, and the level lags its own count by seconds (gate 1's reason,
  unified_drain.hpp:13-20). With no recorded warn the `warn_pct_` guard is vacuous, so
  it would have stepped at 15-22% available. The arm now also requires the share to be
  unknown (`-1`, gate 1's unknown rule) or at/above `cfg_.skip_pct` (30%). The issue's
  31% case still starts; a new test pins both sides. The 22% rule itself - a step must
  leave `warn_pct_ + warn_margin_pct` (2) above where macOS last asked - is untouched:
  `attempt()` is shared by the CLEAR arm and the new arm, and the new arm requires
  `ops_.running`, so `stepped` is always true there.
- Swing shrink/grow? Any `want > 0` ask sets `pressed_ = true` and disarms an armed
  regrow (pre-existing disarm, now also blocking the new arm until the CLEAR clears
  `pressed_`). Steps stay single-look, retry-paced, sign/hold/size-guarded as before.
- Take memory from a running read? `foreign_unified_tick` runs `run_batch` then `tick`
  at park ticks and, only with `SAGUARO_METAL_CHUNK_GAP=1`, between chunks. A step is
  bounded by `cap_room` (`window_arena_regrow_room`: footprint cap minus footprint and
  the n-gram reserve, `window.cpp:3496`) and by `pressure_regrow_fits` in
  `Window::arena_grow`, and `attempt()` takes no idle K/V while `mid_read_`. A read's
  K/V is pregrown for the whole prompt before its first chunk, so a capped step takes
  only cap room. This is the same shape the CLEAR-armed drain already had mid-read;
  the chunk-gap case is on the manager's list (below) because only a Mac can time it.

## Step 3 - every other place the arena shrinks

`given_` grows only in `ExpertStream::give_way` (`stream.cpp:854`); its three callers:

| Site | Starter after the shrink |
|---|---|
| `Window::arena_give` (window.cpp:3459) via `Broker::external_pressure` | macOS ask: `pressed_` -> CLEAR arms, or the new arm once level and share allow |
| `Window::kv_pregrow` (window.cpp:3805), a batch read | **new arm** (no CLEAR comes if macOS never warns); `arena_regrow` is not called there |
| `Window::kv_room` (window.cpp:4022), solo K/V growth | **new arm**; if the give was not enough and the K/V fits the cap, `grow_back` runs at once (window.cpp:4044) |

`make_arena`'s stepped fill (stream.cpp:541) retires unfilled slots at load but does
**not** set `given_`, and `grow_back` revives only `gave_` slots - those slots never
regrow. That is a load-time layout decision (budget rechecked by `arena_shrink`,
window.cpp:1712), not a shrink after a read, and it predates this branch; left as an
open question, not a fix here. `hold_region` borrows arena slots for a prompt and
restores them; it never sets `given_`. With `SAGUARO_METAL_UNIFIED_DRAIN=0` there is
no drain and no new arm, so `kv_pregrow`/`kv_room` shrinks wait for a later
K/V-shrink `arena_regrow` (window.cpp:3848, 3890, 3982) - pre-existing, and the
switch's A/B comment overstates "keeps its fill" for read shrinks.

## Step 4 - tests, mutations, builds

CPU configure: `scratch/build-cpu`, `-DMAYA_BUILD_TESTS=ON -DMAYA_ENABLE_CUDA=OFF
-MAYA_ENABLE_HIP=OFF -DSAGUARO_TU_STAMPS=OFF`. Baseline (branch as reviewed):
broker 101, unified_drain 276, kv_grow 24 checks OK.

Final: `broker_test` 104 checks OK, `unified_drain_test` 279 checks OK,
`kv_grow_test` 24 checks OK (each run alone).

Mutations, each built and run, each failing as required, then restored and rebuilt:

- Seat `add_slot` out -> `unified_drain_test` FAIL "after a CLEAR alone: back to its size".
- Auto-arm block out -> FAIL "without a CLEAR: back to its size".
- Share gate out only -> FAIL "level normal at 20% available: no start...".
- `add_slot` made a no-op -> `broker_test` FAIL "add_slot twice: the slot is offered once...".

CUDA/HIP (compile only, no GPU load): the changed headers have no HIP part of their
own; the one changed TU with a HIP entry is `generate.cpp`. HIP configure once via
`tools/hip_syntax_check.py`'s own `prepare`/`run_configure` (673-entry database,
gfx1201, syntax toolchain + pinned ggml), then `-fsyntax-only` via the tool's
`entry_command` for `generate.cpp` only - CLEAN; the two test TUs have no HIP entry
(the HIP configure sets `MAYA_BUILD_TESTS=OFF`). The full 668-file sweep was not run
(the integration runs it once). CUDA: configured with
`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`
(explicit arch, no native detection) + pinned ggml, then `-fsyntax-only` on
`generate.cpp` from its `compile_commands.json` entry - rc 0. No CUDA/HIP target was
built or run; no `.cu` file changed.

## What changed (this review, 2 commits)

- `runtime/mem/tests/broker_test.cpp`: pin `add_slot` (offered from the start, twice
  is once, per device). Commit 8c8bda5f5d.
- `runtime/mem/include/saguaro/mem/unified_drain.hpp`: the no-CLEAR arm requires the
  share to be unknown or at `skip_pct`; `runtime/mem/tests/unified_drain_test.cpp`:
  pin it (20% holds, 31% starts). Commit 844b76d791.

`serve/qfn_engine.py` untouched. No switch added (the drain's existing
`SAGUARO_METAL_UNIFIED_DRAIN` governs all of this).

## Verdict

MERGE. The branch's two halves do what they claim; the one fault found (level-only
arm) is fixed with a test. The Mac checks below decide the live behaviour, not the
code's shape.

## Manager's GPU / Mac checks (not run here)

1. M2 Max 32 GB: two 100K reads, macOS never warns -> arena regrows without a CLEAR,
   steps only while an answer runs, share at/above 30%, bounded by the footprint cap;
   log shows `mem.unified_regrow_on` then steps, no step at 20% share with level 0.
2. Same with `SAGUARO_METAL_CHUNK_GAP=1`: regrow between chunks does not slow or
   corrupt the read; no idle K/V yielded mid-read.
3. `SAGUARO_METAL_UNIFIED_DRAIN=0`: a long read still shrinks the arena via
   `kv_pregrow` (pre-existing); confirm whether that A/B shape is acceptable or the
   switch's comment needs correcting.
4. Metal build + one decode/soak run (the 31% / 13-minute case from the branch).
5. CUDA + HIP full builds and the 668-file HIP syntax sweep (integration), plus a
   card soak - the changed headers are compiled into `generate.cpp` on both.
