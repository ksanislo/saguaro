# REPORT - kv-vram-elastic-design

Task: `PLAN-kv-vram-elastic-design.md` - DESIGN ONLY. Run unattended, no GPU (the cards serve other
work), inside the worktree, one step at a time. Base: `saguaro/dev` at `ec20e9978`.

## What changed

One new file: `docs/design/kv-vram-elastic.md` (395 lines), committed as `1cb1dec9e`
("kv-vram-elastic: the design - docs/design/kv-vram-elastic.md, DESIGN ONLY, no code").
No code changed - the plan asks for the design doc and nothing else ("No code changes beyond the
doc"). No build, no engine, no GPU run, no `nvidia-smi`.

The design answers every item the plan names:

- **Where the window size is fixed today** (doc section 1): the four places that all read
  `g_kv_resident` - the one-time parse/validate/set (`generate.cpp:3231`, `:4001-4005`,
  `layer.cpp:622,2237`, min 20480 at `:2239`), `kv_plan`'s mode-1 slot count
  (`layer.cpp:1509-1527`), `qsa_state_init`'s carve of the pools and the residency map's arrays for
  exactly `p.slots` (`layer.cpp:2727-2821`, `:2860-2868`), and `m.n_slots` baked into every captured
  layer graph (`resolve_kernel` takes the map by value, `kv_stream.cu:91-120`; the call site in
  `qsa_layer`, `layer.cpp:3393`). It also records why the elastic-slot path does not already solve
  it: the budget backs the window's chunks but the range reserves `p.slots` units
  (`layer.cpp:2769`) and `slot_units` caps at `a.units` (`slot_sizing.hpp:37-44`).
- **A grow/shrink protocol** (sections 3.3-3.5): granules (2 MiB VMM chunks = 496 int8 slots =
  1,984 cells; logical step `SAGUARO_KV_RESIDENT_ELASTIC_STEP`, 8192 cells, the `kvg.step`
  precedent); eviction order (chunk-granular coldness - one D2H of `slot_stamp`/`slot_ref`, chunks
  scored by fewest referenced slots then oldest minimum stamp, because a chunk's slots are a
  contiguous run; page table re-pointed before unmap, the host copy authoritative); when to re-check
  free VRAM (the serve loop's ~1 Hz settle above the giveway band top, the admit/read fit, a resume,
  the four give-back triggers). The captured-graph problem is solved by moving the live slot count
  into the map's free control int (`ctl[10]`; `kKvCtlInts` is 16 with ints 10-15 unused,
  `kv_stream.hpp:78`) with the `m.n_slots` fallback, so no re-capture and byte-identical behaviour
  when the switch is off.
- **Interaction with batch slots + the prompt reserve** (section 3.6): correctness arrays first
  (a window grow fails soft; an idle park trims a parked slot's window before its other arrays; the
  moving conversation never gives way - `idle_reclaim.hpp:8`); the window never maps into the
  prompt loan `[first_now, slots)` and is frozen while a prompt chunk is read on its card
  (`generate.cpp:15073-15074`); `split_pf_mib` / `--no-prefill-borrow` / `stage_room` arithmetic
  untouched (the window grows after the cache has sized itself).
- **The switch** (section 4): `SAGUARO_KV_RESIDENT_ELASTIC`, default off; requires `--kv-resident`
  > 0, `vmm_available()` and serve; falls back with one `vmm_reason` line; distinct from
  `SAGUARO_KV_VRAM_ELASTIC` (the follow rule) and `--kv-grow` (mode 0, one GPU, no `--batch`).
- **Expected gain** (section 5): from the selection's own width (2,051 cells = 513 blocks a step a
  layer, `qsa.hpp:127-134`) and the PCIe numbers (4x T4 = PCIe 3.0 x16, `BENCHMARKS.md:27`; the
  engine prices an unmeasured link at 12 GB/s, `generate.cpp:9397`): the uniform-selection upper
  bound is <= 256 / 449 / 497 misses a layer a step at 64K / 256K / 1M against the 32768-cell
  window (<= 10.3 / 18.1 / 20.0 MiB, <= 0.90 / 1.58 / 1.75 ms at 12 GB/s; <= 10,240 / 17,960 /
  19,880 cells no longer staged per step) - ~8% / ~15% / ~16% of the ~10.9 ms token wall Qwen4
  decodes at on the T4 rigs. Anchors: +5.4% decode at 128K from 32768 -> 65536
  (`tune_knobs.py:82-83`), 22-34% lost to a window fixed below the context (`tune_knobs.py:164`).
  Full-window VRAM cost: 660 MiB / 2.58 GiB / 10.3 GiB (int8, 10 QSA layers).
- **Test plan for a card check** (section 6): CPU-only first (a pure sizing helper + unit tests per
  the `slot_sizing.hpp` / `ee8e3dc89` pattern, the `ctl[10]` fallback, `vmm_grow_test`'s order
  extended), then ten numbered GPU checks for the manager (correctness A/B at 64K/256K including a
  grow mid-decode, a shrink under the giveway trigger and a park/resume; `kv_stream_counters`
  misses falling toward zero with the overflow flag never set; the four give-backs one at a time
  past `SAGUARO_DEBUG_SLOT_GUARD=1`; `--bench` off vs on at 64K/256K/1M solo and parallel; the
  fallbacks; the load/`VramLive`/Monitor accounting).

## Files

- `docs/design/kv-vram-elastic.md` - new, committed (`1cb1dec9e`).
- `REPORT-kv-vram-elastic-design.md` - this file; the shared `info/exclude` names it (and the PLAN),
  so it is force-added per the house way the history uses ("the report is force-added past the
  shared info/exclude that names FIX-REPORT.md - the house way").
- `PLAN-kv-vram-elastic-design.md` - left uncommitted, as the plan itself asks ("never commit
  REPORT/PLAN files" - the user's instruction to commit the REPORT is the exception it defers to).
- Nothing else touched. `scratch/` unused (no temp files were needed).

## Tests run and their results

None, and none were due: the plan is DESIGN ONLY ("No code changes beyond the doc") and names no
test modules to run. Nothing was compiled, no engine binary was run, no GPU command of any kind
(no CUDA/HIP test binaries, no engine, no `nvidia-smi`). The only verification was reading: every
file:line citation in the design doc was checked against the worktree's source before committing
(the four fix-points of section 1, the `ctl` layout at `kv_stream.hpp:78` and the free ints 10-15,
the resolve guard at `kv_stream.cu:231-238`, `give_floor = 128` at `generate.cpp:15086`,
`step = 8192` at `:9482`, `cache_short`/`kCacheHoldPct` at `idle_reclaim.hpp:21-26`, the
`kv_stream_counters` reader at `kv_stream.cu:330-342`, and the geometry numbers - 40 layers, 10
QSA, `idx_top_k` 2048, `idx_block` 4, `n_head_kv` 2, `head_dim` 256 at `geometry.hpp:24-106`).

GPU tests are left to the manager - the full list is the design doc's section 6 (items 4-10), in
short:

1. build `saguaro-qfn` with `SAGUARO_BUILD_TESTS=ON` and run the CPU suite green;
2. the greedy correctness A/B (switch off vs on) at 64K and 256K, plus a grow mid-decode, a shrink
   under the giveway trigger, and a park/resume with identical answers;
3. `kv_stream_counters` at 64K/256K/1M: misses fall toward zero, `ctl[3]` (overflow) never set,
   the grow/shrink lines carry cells/MiB/source/milliseconds;
4. the four give-backs one at a time (giveway trigger, cache pressure via `cache_short`, prompt
   loan freeze, idle park), all past `SAGUARO_DEBUG_SLOT_GUARD=1` with zero guard events;
5. `./saguaro.sh --bench` decode off vs on at 64K/256K/1M, solo and `--parallel 4`;
6. the fallbacks (no VMM card, `--kv-resident 0`, mode 0, Windows/HIP/Metal) - one line each,
   behaviour byte-identical to the switch off;
7. the load's `DeviceNote` table, `VramLive` and Monitor accounting for the reserved addresses and
   the window's share.

## Open questions

The design doc's section 7 carries them; in short, for the manager:

1. **The zero-copy read rate vs the 12 GB/s DMA assumption.** The staging copies are kernel reads
   of pinned host memory (`kv_stream.cu:169-180`), not DMA; if they run slower the section-5 table
   understates the gain (the grow is worth more), if faster it overstates it. Only the card check
   (items 3 and 5) settles it.
2. **One band, three customers.** The window, the elastic slots and the expert cache would all
   hysteresis on the giveway band (`SAGUARO_VRAM_GIVEWAY_MIB`/`_BAND_MIB`); the design reuses that
   band rather than adding a second, but a card check that sees them chase each other across it
   should give the window a narrower band inside it.
3. **Slot fairness** when one card's budget is short for two growing windows: first-come, as the
   budget is today (`layer.cpp:1773`, all-or-nothing per call). A fairer rule (the shorter window
   grows first) is a policy change the card check can ask for; it is not in this design.
4. **Where a 1M split rig settles the window-vs-cache trade** (the give path's 128-slot floor and
   the RAM tier's load decide it): whether the window should yield to the cache below some hold
   percentage (the `cache_short` 90% rule applied in reverse) is measured by card-check items 4b
   and 5, not assumed.
5. **Not taken, kept warm** (doc section 7): growing the drafter's ring (mode 2) with the same
   machinery, and `--kv-grow` for mode 0 under `--batch` (its gate refuses batch slots today,
   `generate.cpp:6148-6151`) - the ElasticPool work here is the precondition for both.