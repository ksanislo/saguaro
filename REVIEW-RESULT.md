# REVIEW-RESULT.md - kv-vram-elastic implementation (local review agent, CPU-only, in-worktree)

VERDICT: FIX-FIRST

One MEDIUM: the window's settle round never runs in solo serve mode (no `--batch`), so the design's
grow backstop and both pressure-shrink triggers (giveway, cache_short) are silently dead in a
configuration the switch explicitly supports - a one-line fix (MEDIUM-1 below). Everything else is
LOW: no correctness or fault risk found, feature-OFF is byte-identical, locks/threads are clean, the
two plan-named CPU tests pass (53 + 59 checks, matching the report). Reviewed
`git diff ec20e9978..HEAD` against PLAN-kv-vram-elastic.md, REPORT-kv-vram-elastic.md and
docs/design/kv-vram-elastic.md. Nothing was edited, built or run but this file and the two test
binaries (below); no GPU anything; nothing outside the worktree touched.

## What the diff under review is

`ec20e9978..HEAD` on `saguaro/q1-kv-vram-elastic` is ten commits: the design (`1cb1dec9e`), the
design report (`3ce116295`), the design review (`5f0460487`, the previous REVIEW-RESULT.md - merged
first per the plan), then the seven implementation steps the report's table names
(`acd577784` step 1 sizing helper + test, `e367a9b07` step 2 switch, `30137755c` step 3 `ctl[10]`,
`d3f59e381` step 4 load-time reserve, `8c8e8239e` step 5 grow, `1b8118e08` step 6 shrink,
`2590b4665` step 7 accounting). The code diff: 13 files, +1885/-28 - two new headers/sources
(`kv_resident_elastic.hpp` 208 lines, `kv_resident_elastic_test.cpp` 184), `layer.cpp` +490,
`generate.cpp` +99, `session.cpp` +52, `kv_stream.cu` +35, `kv_stream.hpp` +18, `layer.hpp` +45,
`vmm_grow_test.cpp` +34, `CMakeLists.txt` +6. The design and the prior review were reviewed
separately (the prior review's six LOWs stand; its LOW-1 - reset and `ctl[10]` - is addressed by
this diff: `kv_stream.cu:197` preserves int 10 and `layer.cpp:3486` zeroes the ctl array at init).

## Plan compliance (PLAN-kv-vram-elastic.md + the design it names)

- **The window grows into free VRAM and gives it back behind the switch** - implemented: the grow
  (`qsa_window_grow_at`, `layer.cpp:2237-2358`: room taken and held before the map in the design's
  source order - budget spare, fresh VRAM capped at the paging floor + the one giveway band, then the
  cache's give via `vram_relief`; `ctl[10]` up after the map, `layer.cpp:2330-2340`), the shrink
  (`kv_window_shrink_slots`, `layer.cpp:2403-2455`: evict before unmap via `kv_stream_release`,
  `kv_stream.cu:204-213/244-248`, sync, unmap the tail, hand back, `ctl[10]` down), the four
  give-back triggers (giveway + cache_short in `kv_window_step`, `generate.cpp:15975-15991`; budget
  shortfall in `session_window_give_for_budget`, `session.cpp:229-248/299-306`; idle park via
  `qsa_window_trim` in the fits' trim paths, `session.cpp:263/285`), the fits' soft grow after the
  correctness arrays (`session.cpp:315/337/373`).
- **Default OFF, off = byte-identical** - the switch gate (`generate.cpp:6166-6191`, the
  `SAGUARO_KV_GROW` reading pattern, `:6143-6144`), `g_kv_win_elastic` default false
  (`layer.cpp:701`), every win path gated (`layer.cpp:3055/3141` `win = g_kv_win_elastic &&
  p.mode == 1 && vmm_available()`), the kernels' `m.n_slots` fallback (`kv_stream.cu:122/188`).
  Verified per path below.
- **The captured-graph problem** - `ctl[10]` (`kKvCtlLiveSlots`, `kv_stream.hpp:79-86`), read by the
  resolve sweep (`kv_stream.cu:122`) and the reset slot loop (`:188`) with the fallback; reset
  preserves it (`:197`); the host writes it on a quiet card after the map (grow, `layer.cpp:2330-2340`)
  / after the unmap (shrink, `:2450-2453` - see the observation on design 3.2 vs 3.5 below).
- **The load-time reserve** - the window's VmmRange sized for the ceiling, the start step mapped and
  zeroed, the residency map's five arrays over-carved and filled -1/-1/0 (`layer.cpp:3141-3196`,
  `:3299-3312`, `:3483-3487`); `qsa_state_bytes` prices the over-carve and excludes the window's
  arrays (`layer.cpp:3053-3075`); the `DeviceNote` carries the reservation + the start step's charge
  (`layer.cpp:3157-3166`); the load's one line (`layer.cpp:3174-3186`).
- **Unit tests for the grow/shrink bookkeeping, no GPU** - `kv_resident_elastic_test` (53 checks,
  run green) + the `vmm_grow_test` third-customer extension (59 checks, run green).
- **`scratch/kv-vram-elastic/measure.sh`** - present (gitignored, left for the manager; compares
  decode tok/s at 64K/256K off vs on, documents the deep-context bench caveat).
- **The switch's requires and knobs** - `--kv-resident > 0`, serve, `vmm_available()`, one fallback
  line (`generate.cpp:6173-6191`); `SAGUARO_KV_RESIDENT_ELASTIC_STEP`/`_MAX` read in
  `qsa_set_kv_resident_elastic` (`layer.cpp:2599-2606`); the giveway band reused and handed to the
  window's fresh cap (`generate.cpp:15655-15657`, `layer.cpp:2255-2258`).
- **The accounting** - `qsa_window_mapped_bytes` (`layer.cpp:2470-2476`), the vram_line terms
  (`generate.cpp:14296/14306`), the VramLive fingerprint (`generate.cpp:14520/14532-14533`).
- Deviations the report documents, accepted: the test lives in `src/core/` not `tests/core/` (the
  four sibling pure-sizing tests are all there; the design's pointer is contradicted by its own cited
  pattern - the prior review's LOW-5); the shrink evicts from the TAIL, not by coldness (the window is
  a mapped prefix - a hole under `ctl[10]` would fault the copy kernel; the coldness order is
  implemented + unit-tested, `kv_resident_elastic.hpp:176-199`, but not wired - see LOW-6).

## Findings

No HIGH. One MEDIUM, six LOWs.

**MEDIUM-1 - the settle round never runs in solo serve mode: the window's grow backstop and both
pressure-shrink triggers are dead there.** `kvw_seen` is sized from `bslot_ss.size()`
(`generate.cpp:15951`), and `bslot_ss` is only resized under `if (o.batch > 0)`
(`generate.cpp:6427-6428`) - so with `--serve` and no `--batch` it is empty, and `kv_window_step`'s
guard `k >= kvw_seen.size()` (`generate.cpp:15953`) returns for every card. The lambda's own
`if (k == 0) us.push_back(&ss);` (`generate.cpp:15962`) shows the intent to cover the solo session,
which the guard defeats. Consequences in solo serve - a configuration the switch explicitly supports
(design §4, `docs/design/kv-vram-elastic.md:257-258`: "the solo session and the `--batch` slot
sessions"; the report's `measure.sh` drives the solo `--bench`): (a) design 3.4 trigger 1's settle
(the one-step-a-round grow backstop, doc `:139-143`) never runs; (b) design 3.5 trigger 1 (the
giveway trigger - "the window gives back BEFORE the cache gives to the driver", doc `:174-177`) and
trigger 2 (`cache_short`, doc `:178-181`) never fire - the cache's own giveway path still runs
(`generate.cpp:16029` `giveway_step` under the same `elastic_idle`), so the window keeps its VRAM
while the cache gives, inverting design 3.6's priority rule; (c) the report's "the four give-back
triggers" and the design's card-check item 7a (`docs/design/kv-vram-elastic.md:349-356`) cannot be
observed in solo mode. The window still GROWS in solo mode through the fits
(`session_host_fit` -> `session_window_fit`, `session.cpp:337`, per request via `solo_host_fit_r`,
`generate.cpp:6805-6808`), so the headline function works - what is missing is the settle and the
pressure-shrinks. Not a correctness/fault risk, hence MEDIUM not HIGH; but it silently disables
design triggers in a supported mode and the report does not flag it, so fix before merge. The fix is
one line: size `kvw_seen` as `std::max(bslot_ss.size(), (size_t) 1)` (or `1 + stages.size()`) so
card 0's round covers `&ss` without slot sessions.

**LOW-1 - no shrink log line.** Design 3.5 step 5 ("`ctl[10]` down, one line per shrink (cells, MiB,
to whom, the milliseconds)", doc `:204`) and design 4's logging ("one line per grow and per shrink",
doc `:269-271`) require it; the design's card-check item 6 checks "the grow/shrink lines appear with
their cells / MiB / source mix / milliseconds" (doc `:345-348`). `kv_window_shrink_slots`
(`layer.cpp:2403-2455`) logs nothing - only the grow line exists (`layer.cpp:2352`) and the load's
line (`:3174`). The report does not mention the omission. Observability only; adding the line is
trivial.

**LOW-2 - the budget-shortfall window give runs without the design's quiet-card/freeze gate.**
Design 3.6: "the window is FROZEN while a prompt chunk is being read on its card ... a shrink waits
for it too (the eviction's re-point kernel must not cross a read that stages through the same page
table)" (doc `:236-239`), and design 3.5's eviction order is "on a quiet card" (doc `:188`).
`session_window_give_for_budget` (`session.cpp:229-248`) runs inside `session_slot_fit`'s
`qsa_slots_grow`-failure retry (`session.cpp:299-306`), reachable from `slot_fit`'s ungated first
`session_slot_fit` (`generate.cpp:15542` - the `quiet(k)` check gates only the cache give,
`generate.cpp:15548`) and from `slot_grow_or_end` (`generate.cpp:16128` -> `:15542`) - i.e. it can
evict + unmap while a prompt chunk is being read or a window is in flight on that card. It is safe
today: `kv_window_shrink_slots`'s internal `device_sync` (`layer.cpp:2410/2413`) waits for every
in-flight kernel before the evict and before the unmap, the serve thread is the only kernel launcher
and is inside the call while the unmap runs (verified: every window call site - `slot_admit_fit`
`generate.cpp:16045` (device-synced first, `:16050`), `slot_grow_or_end` `:16118` (serve loop
`:16429`/`:17505`), `elastic_idle` `:16002`, the idle park `:21321` (after `pipe_drain`)) - and the
host copy is authoritative, so a re-staged miss is always correct. But the design's explicit freeze
rule is not enforced at this call site (the design's own test 7c targets exactly this,
doc `:353-354`), the design is internally tensioned here (3.6's freeze vs 3.5 trigger 3's emergency
give - the implementation sides with the emergency give, which 3.6's priority rule arguably wants),
and the report does not flag it. Worth one line of comment or a `!in_prompt_read` gate; not
merge-blocking on its own.

**LOW-3 - the grow's failure paths free slot-budget chunks to the driver instead of giving them
back, and `budget_held` over-counts.** In `qsa_window_grow_at`, when a pool array's `map_range`
fails, the array's freshly mapped chunks are unmapped and `vmm_chunk_free`d
(`layer.cpp:2314-2317`), and likewise on the memset failure (`:2321-2326`) - but some of those
chunks may be the budget's (taken via `qsa_slot_budget_take`, which decremented `b.total`,
`layer.cpp:1698-1709`). The budget then permanently loses them: the leftover loop right after
handles this correctly (`if (i < from_pool) qsa_slot_budget_give else vmm_chunk_free`,
`layer.cpp:2343-2346`), and the sibling `qsa_slots_grow` returns its failed-map chunks to `b.free`
(`layer.cpp:1866-1867`). No double-free and the VRAM returns to the driver - the budget's capacity
just leaks on a driver-refused map (rare). Related: `w.budget_held += from_pool`
(`layer.cpp:2340`) counts leftovers that were already given back, so the shrink's
`budget_return = min(unmapped.size(), budget_held)` (`:2443`) can hand fresh chunks to the budget
instead of the window's own - fungibly harmless (handles are interchangeable 2 MiB allocations) but
the accounting drifts.

**LOW-4 - `kvw_grow_target` can grow past what was asked when the live window is not step-aligned.**
`kv_resident_elastic.hpp:73-78`: with `need <= live`, `want = max(need, live)` is then rounded UP to
a whole step - so if `live` is not step-aligned (after a tail shrink to an arbitrary slot target, or
a `--kv-resident` that is not a multiple of 8192, e.g. 25000), any fit call with `need <= live`
rounds `live` up to the next step boundary and grows there (e.g. live = 20480 cells, need = 1 ->
target 24576). Deviates from design 3.3's "the window never exceeds the conversation's own cells"
(doc `:131-132`) by up to one step. Harmless: the extra slots are mapped, zeroed and legal sweep
victims; correctness is unaffected. Reachable e.g. via `solo_host_fit(1)` at load
(`generate.cpp:6749`) with a non-step-aligned `--kv-resident`, or after a shrink plus a smaller-cell
fit.

**LOW-5 - `qsa_state_zero`'s K/V zeroing does not cover the window's grown slots (switch on).**
`layer.cpp:3522-3530`: `live_slots` comes from `slot_units_mapped(p, true, st.n_slots)` - with the
window on, the K/V arrays are no longer in the slot pool, so it returns `st.n_slots` (the start) and
the K/V memsets cover only `[0, n_slots)`; the grown slots `[n_slots, ctl[10])` keep the previous
conversation's K/V data across `session_zero`. Harmless: the reset kernel clears the slot metadata
over the full live range (`kv_stream.cu:188-196` - `ctl[10]` is preserved, so `live` is the grown
count), the page table is fully reset so every named block is a miss and re-stages from the
authoritative host copy, and the copy kernel overwrites a victim slot's data before any read - stale
data is never read. But the "an elastic state zeroes what is mapped" comment (`layer.cpp:3522`) no
longer fully holds, and the design's greedy A/B (doc `:339-344`) is what would catch a violation -
worth a comment or extending the zeroing to `qsa_window_live_cells`.

**LOW-6 - the coldness eviction order (design 3.5 step 2) is implemented and unit-tested but not
wired into the driver** (the tail goes; `kvw_cold_order`, `kv_resident_elastic.hpp:176-199`, is dead
in the driver). Documented in the report with sound reasoning - the window is a mapped prefix, the
captured sweep claims any slot below `ctl[10]`, so a hole would fault the copy kernel, and the host
copy is authoritative either way, so only which blocks re-stage as misses differs. Accepted as a
deviation; the follow-up (teach the sweep to skip unmapped chunks) is left to the card check as the
report says. Noting it so the record is complete: design 3.5 step 2's coldness ranking is not
what runs today.

## Observations (not findings)

- **The shrink writes `ctl[10]` down AFTER the unmap** (`layer.cpp:2450-2453`), following design 3.5
  step 5; design 3.2 says "BEFORE the chunks it drops are unmapped (shrink)" (doc `:113-116`). The
  design contradicts itself; under the quiesce contract + the internal `device_sync` both orderings
  are safe (no kernel runs between the unmap and the write - the serve thread is inside the call).
  The 3.2 ordering would be defense-in-depth if a future change adds a concurrent launcher.
- **`kv_window_step`'s comment is stale** (`generate.cpp:15945-15950`: "this is the grow half") -
  the code implements both the shrink triggers (`:15975-15991`) and the grow (`:15993-16000`).
- **The settle's grow estimates the conversation from the backed cells** (`u->slot_cells` /
  `session_host_backed_cells`, `generate.cpp:15991-15994`) rather than the conversation's position -
  a harmless over-estimate (the window grows toward what the session is backed for, capped at
  `max_cells` and one step a round by `kvw_settle_target`).
- **The fresh-VRAM cap lifts after the first relief ask** (`layer.cpp:2262-2268`: the cap applies
  only while `!relief_asked`) - design 3.4's "fresh while free stays above the floor + band" becomes
  uncapped once the cache has given; self-limiting (the relief hook is itself quiet-gated,
  `generate.cpp:21441-21443`) and the mix is logged.
- **The gate's `vmm_available()` checks the current device** (`generate.cpp:6180`, under
  `OnDevice on0(primary_device)`, `:6136`); the per-state `qsa_state_init` re-checks on the state's
  own card (verified: solo `:6136`, stage `:6251`, slot `:6435` all carry the right `OnDevice`). A
  mixed rig where the primary has VMM but a stage card does not would print ENGAGED while that
  card's states carve as today, with no per-card fallback line. Cosmetic.
- **The ctl zeroing at init runs even with the switch off** (`layer.cpp:3486`) - required for
  correctness now that reset preserves `ctl[10]` (the carved arena is not guaranteed zeroed), and
  behaviorally identical when off (`ctl[10]` reads 0 either way; the kernels fall back to
  `m.n_slots`). The only unconditional additions when off are this memset and the `g_win_band_b`
  store (`generate.cpp:15657`, unused when off).
- **`measure.sh` sets `SAGUARO_KV_RESIDENT_ELASTIC_LOG`**, which the engine does not read (the log
  is captured by `tee` anyway) - harmless; the script is the manager's driver and documents its own
  caveats.

## Brief checklist

- **Correctness bugs**: none found at HIGH. The mapped-prefix invariant holds on every path I traced:
  grow maps + zeroes the chunks before `ctl[10]` goes up (`layer.cpp:2307-2340`, the memset is
  ordered before the sync `cudaMemcpy` on the default stream); shrink evicts (`kv_stream_release`,
  `kv_stream.cu:204-213`), syncs, unmaps the tail, then `ctl[10]` down (`layer.cpp:2403-2455`) -
  always under `device_sync`, so the re-point cannot cross an in-flight staging. The over-carved
  residency arrays are filled -1/-1/0 (`layer.cpp:3303-3311`) and every fresh chunk refills them
  legally (grow zeroes the pool chunks; the reset/fill rules match `follow_fill_locked`'s
  `kSlotFillPending`). The floor (20480 cells = 5120 slots, `layer.cpp:2595`) covers the resolve
  guard (RT = 1024, `kv_stream.cu:24/261-265` - checked on the carved `m.n_slots`, which the live
  count never goes below) and the MTP verify window (4,112 < 5,120, design doc `:118-121`). Mode 0
  and the drafter's ring (mode 2) are excluded from `win` (`layer.cpp:3055/3141`). No double-free on
  any path (each handle is freed or given exactly once; the failure paths leak budget capacity,
  LOW-3). The `kv_stream_release` kernel's grid-stride covers the tail; the page-table re-point is
  safe because a block is resident in at most one slot (resolve's re-point, `kv_stream.cu:148-158`).
- **Feature OFF unchanged (byte-identical)**: verified per path. `g_kv_win_elastic` defaults false
  (`layer.cpp:701`) and the gate sets it false when the env is unset/`0`/non-serve
  (`generate.cpp:6173-6191`); with it false, `win` is false everywhere (`layer.cpp:3055/3141`), the
  carve/pool chains are exactly today's (`if (!win)` guards at `layer.cpp:3064-3067/3070-3071`,
  `:3198-3200/3205-3212/3239-3254`), `win_slots == p.slots` so the map carve is unchanged
  (`:3299-3302`); `ctl[10]` reads 0 (the init memset) so the resolve sweep and the reset fall back
  to `m.n_slots` exactly as today (`kv_stream.cu:122/188`), and reset's ctl preservation is a no-op
  when `ctl[10]` is 0; `session_window_fit`/`qsa_window_grow` are no-ops (`win_elastic < 0`,
  `layer.cpp:2238/2266/2276`), the budget-shortfall retry returns false first when the switch is off
  (`session.cpp:303`), `qsa_window_trim`/`give` return 0 (`layer.cpp:2478/2488`), `kv_window_step`
  returns on its first check (`generate.cpp:15953`), and the vram_line/VramLive terms add 0/false
  (`generate.cpp:14296/14306/14532`). The only off-path additions are the ctl memset (behaviorally
  identical) and the band store (unused).
- **Locks / threads / stdout**: `g_win_mu` is a leaf - never held while taking `g_slot_mu`,
  `g_relief_mu` or the relief hook (the room phase runs outside it, `layer.cpp:2252-2293`; the
  hand-backs run outside it, `:2343-2346/2447-2449`; the state updates take it alone,
  `:2243-2249/2304-2342/2436-2446`) - no lock-order inversion with the budget/relief locks in
  either direction. All window operations run on the serve thread, the engine's only kernel launcher
  (call sites verified: `slot_admit_fit` `generate.cpp:16045`, `slot_grow_or_end` `:16118` from the
  serve loop `:16429`/`:17505`, `elastic_idle` `:16002`, the idle park `:21321` after `pipe_drain`,
  the load-time fits `:6495`/`:6749`); the shrink's internal `device_sync` covers any in-flight work
  (the residual concurrent-launcher exposure is the existing `qsa_slot_trim`'s class or less - it
  unmaps with no sync at all from the same fits). One `fprintf(stderr)` per event (the grow line
  `layer.cpp:2352`, the load line `:3174`, the fallback line `generate.cpp:6188`) - a single call
  each, the house pattern, no new interleaving surface; the missing shrink line is LOW-1.
- **Generated file**: `serve/qfn_engine.py` and `serve/server.py` are not in the diff (0 files
  under `serve/`). Note for the record: in this worktree `serve/qfn_engine.py`'s own header
  declares "This file is the source: edit it directly" and `tools/saguaro/extract_qfn_engine.py`
  does not exist - the generated-file rule is engaged nowhere either way.
- **Tests that exercise the change**: the two plan-named modules (design §6 items 1 and 3) run green
  with `CUDA_VISIBLE_DEVICES=` empty: `kv_resident_elastic_test` - 53 checks OK (the report's count
  matches) - covering the limits, the `ctl[10]` fallback, slots/steps, the 496-int8-slot chunk, the
  over-carve, the giveway asks, the tail-shrink target's binary search, the coldness order and the
  fill constants; `vmm_grow_test` - 59 checks OK (was 56, +3 as the report says) - the window as the
  third customer in the pooled order (budget -> fresh under the cap -> relief -> map). They exercise
  the pure bookkeeping and the source order; the driver code (`qsa_window_grow_at`,
  `kv_window_shrink_slots`, `kv_window_step`) is device-bound and is the card check's scope. The
  report's compile claim is corroborated: `session.cpp.o` rebuilt clean on demand (ninja), and
  `layer.cpp.o`/`generate.cpp.o`/`kv_stream.cu.o` in `scratch/build-kv` are newer than their
  sources.
- **No paths outside the repo, no secrets**: the code diff scanned for absolute paths (`/data`,
  `/home`, `/tmp`, `/opt`) and secret patterns (password/secret/api-key/private-key) - clean; the
  only matches in the whole diff are the previous review's own checklist text. `measure.sh` (scratch,
  gitignored) uses repo-relative paths.
- **Commit hygiene**: seven named-path implementation commits (`acd577784`..`2590b4665`), each
  touching only its step's files; author and committer Ken Sanislo only; zero attribution trailers
  (scanned all ten commit bodies); the report's step table matches `git log` exactly; `measure.sh`
  left in the gitignored `scratch/` per the plan; the PLAN left uncommitted per its own rule; the
  worktree is clean.

## GPU tests left to the manager

None run here (no GPU anything). The design §6 on-card batch (doc `:336-369`), with one addition
from this review: **(0) fix MEDIUM-1 first or run 7a in `--batch` mode** - in solo mode the giveway
and cache_short shrinks cannot fire until the settle round covers card 0 without slot sessions.
Then: (4) the `SAGUARO_BUILD_TESTS=ON` build + CPU suite green; (5) the greedy correctness A/B at
64K/256K held past the window - same tokens - plus a grow mid-decode, a giveway-trigger shrink
mid-decode and a park/resume (`SAGUARO_ELASTIC_IDLE=1`, short `_IDLE_S`); (6) `kv_stream_counters`
at 64K/256K/1M off vs on - misses fall toward zero, `ctl[3]` never set, and the grow/shrink lines
present (the shrink line is missing until LOW-1 is fixed); (7) the four give-backs one at a time
past `SAGUARO_DEBUG_SLOT_GUARD=1` - the giveway trigger (7a) and the prompt-loan freeze (7c) are the
two that exercise MEDIUM-1/LOW-2; (8) `--bench` decode off vs on at 64K/256K/1M via
`scratch/kv-vram-elastic/measure.sh` (solo - so the window's shrinks will not show there until
MEDIUM-1 is fixed); (9) the fallbacks (no VMM card, `--kv-resident 0`, mode 0, Windows/HIP/Metal) -
one line each, byte-identical to the switch off; (10) the load's `DeviceNote` table, `VramLive` and
Monitor accounting. The report's open questions (the zero-copy read rate vs the 12 GB/s DMA
assumption, one band with three customers, slot fairness, the coldness-eviction follow-up) stand.

## What I ran

Only git reads and source reads in this worktree; `ninja kv_resident_elastic_test vmm_grow_test` in
`scratch/build-kv` (no work to do - the build was current with HEAD) and one on-demand rebuild of
`session.cpp.o` (clean, corroborating the compile claim); and the two test binaries with
`CUDA_VISIBLE_DEVICES=` empty, one at a time: `kv_resident_elastic_test` (53 checks OK) and
`vmm_grow_test` (59 checks OK). No engine, no GPU command of any kind, nothing outside the worktree
read, listed or written, no code edited; this REVIEW-RESULT.md is the only file written.