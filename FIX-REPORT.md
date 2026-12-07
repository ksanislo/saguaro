# FIX-REPORT.md - kv-vram-elastic review fixes (local fix agent, CPU-only, in-worktree)

Every FIX-FIRST finding of REVIEW-RESULT.md is addressed: MEDIUM-1 fixed (the review's one line
plus the guard that line alone would have left an out-of-bounds read), LOW-1/3/4 fixed in code,
LOW-2/5 fixed as documented deviations (comments - the review's own cheaper option, with the
reasons), LOW-6 not changed (the review accepted it as a documented deviation; its follow-up is
the card check's). Six named-path commits `b6552e14b`..`3cec4f7fa`, +77/-17 in five files
(generate.cpp, layer.cpp, session.cpp, kv_resident_elastic.hpp, kv_resident_elastic_test.cpp).
The two plan-named CPU tests run green one at a time with `CUDA_VISIBLE_DEVICES=` empty:
`kv_resident_elastic_test` 55 checks OK (was 53; +2 regression checks from LOW-4),
`vmm_grow_test` 59 checks OK (untouched, as expected). No GPU anything: no engine, no CUDA/HIP
binary, no nvidia-smi; every changed TU compiled as an object in `scratch/build-kv` (nice -n 19);
nothing outside the worktree read, listed or written. The full `strata` executable link is left
to the manager (the review's card-check item 4) - see "What I ran" for why it was not chased
here (a pre-existing, unrelated link state in that build dir).

## The fixes, finding by finding

| finding | commit | what changed |
|---|---|---|
| MEDIUM-1 settle/shrinks dead in solo serve | `b6552e14b` | `kvw_seen` sized `1 + stages.size()`; the `bslot_ss[k]` column guarded; stale comment refreshed |
| LOW-1 no shrink log line | `c7ee08886` | `kv_window_shrink_slots` times itself and prints the grow line's shape |
| LOW-2 budget give without the freeze gate | `dbf0c5083` | comment only - the deliberate deviation, its safety, and where it is watched |
| LOW-3 grow failure paths leak budget chunks; `budget_held` over-counts | `863459f4d` | refused arrays give the budget's chunks back (outside the window lock); `budget_held += min(from_pool, gi)` |
| LOW-4 `kvw_grow_target` rounds a non-aligned live window up | `722547738` | need <= live returns `live` unchanged; two regression checks in the test |
| LOW-5 `qsa_state_zero`'s comment no longer holds | `3cec4f7fa` | comment only - what the window-on case zeroes, and why the stale K/V is safe |
| LOW-6 coldness order not wired | - | NOT CHANGED - the review accepted the documented deviation; the follow-up is the card check's |

**MEDIUM-1 - the settle round never runs in solo serve mode** (`b6552e14b`, generate.cpp).
`kvw_seen` was sized from `bslot_ss.size()`, and `bslot_ss` is only resized under
`if (o.batch > 0)` (generate.cpp:6428) - or CLEARED when `--batch` could not fit two slots
(:6529) - so in solo serve the `k >= kvw_seen.size()` guard returned for every card: design
3.4 trigger 1's settle and both pressure-shrink triggers (giveway, cache_short) were dead in a
configuration the switch explicitly supports (design 4), inverting design 3.6's priority rule
(the cache's own giveway_step still ran while the window kept its VRAM).

- `kvw_seen` is now sized `1 + stages.size()` (generate.cpp:15956) - the card count every
  other per-card path uses (`eslot_dev` :15080's rule, `n_pipe` :16690, the give path's
  `gv_parts` :15122 - "one Give per card: CUDA0 + the stages", set with no --batch at all).
  In batch mode this is exactly the old `bslot_ss.size()` (bslot_ss is resized to
  `1 + stages.size()`), so batch behaviour is byte-identical; in solo mode card 0's round now
  covers `&ss` (the lambda's own `k == 0 -> &ss`), and a stage card's round would cover its
  session too if a caller ever asks for one. The review's alternative (`max(bslot_ss.size(),
  1)`) covers card 0 only; this covers the card count the lambda's `us` construction already
  assumes.
- THE GUARD THE REVIEW'S ONE LINE WOULD HAVE MISSED: with the guard letting card 0 through in
  solo mode, `bslot_ss[k]` at the old :15964 would be an out-of-bounds read of the empty
  vector (UB, not a silent skip). The slot-session column is now guarded `k < bslot_ss.size()`
  (generate.cpp:15970-15971) - which also covers the `--batch`-that-could-not-fit case
  (bslot_ss cleared, :6529).
- The stale comment ("this is the grow half") refreshed (generate.cpp:15945-15955) - the
  review's observation: the code implements the shrink triggers and the grow.
- Verified coherent in solo mode: the giveway trigger piggybacks on `gw_lim` (set under
  SAGUARO_VRAM_GIVEWAY, :15650-15654 - the window hystereses on the cache's one band, design
  4) and does not need `gv`; the cache_short trigger's `give_on && k < gv.size()` holds for
  card 0 because `gv` is sized `1 + stages.size()` per card regardless of batch (:15122,
  :15150-15173). generate.cpp.o rebuilt clean (the one warning, :17637, is pre-existing bench
  code).

**LOW-1 - no shrink log line** (`c7ee08886`, layer.cpp). Design 3.5 step 5 ("`ctl[10]` down,
one line per shrink (cells, MiB, to whom, the milliseconds)"), design 4's logging and card-check
item 6 all expect it; only the grow line existed. `kv_window_shrink_slots` now times itself
from the first device_sync and, after the ctl[10] write, prints the grow line's shape:
"saguaro: the resident window shrank to N cells (X MiB, -Y MiB) in Z ms - A chunks back to the
slot budget, B to the driver" (layer.cpp:2480-2484). "To whom" is the design's own hand-back
split (3.5 step 4: budget chunks -> the budget's free list, the rest -> the driver). The line
is said even when the tail freed no whole chunk (the live count still moved down). Observability
only; the line is behind the same `win` gate as the shrink itself.

**LOW-2 - the budget-shortfall give runs without the quiet-card/freeze gate** (`dbf0c5083`,
session.cpp). NOT GATED, ON PURPOSE - the review's cheaper option, and the right one: the give
IS the budget-shortfall emergency design 3.6's priority rule says the window's chunks must
serve first, and a `!in_prompt_read` gate would refuse the very fit that needs the memory (the
review noted the design is internally tensioned here - 3.6's freeze vs 3.5 trigger 3's emergency
give - and that the implementation sides with the emergency give, "which 3.6's priority rule
arguably wants"). `session_window_give_for_budget`'s doc comment (session.cpp:229-237) now
records the deviation, why it is safe mid-read (the shrink device_syncs before the evict and
before the unmap, the serve thread is the only kernel launcher, the host copy authoritative -
a re-staged miss is always correct), and that card-check 7c is where the trade is watched; a
one-line pointer at the retry site (session.cpp:310). Comment-only - no behaviour change.

**LOW-3 - the grow's failure paths free slot-budget chunks; `budget_held` over-counts**
(`863459f4d`, layer.cpp).

- The two failure paths (a pool array's `map_range` refusal, layer.cpp:2323-2331; a fresh
  chunk's memset refusal, :2332-2341) unmapped the array's fresh chunks and `vmm_chunk_free`d
  every one - but the map takes `got`'s chunks in order, so some of those are the budget's
  (`qsa_slot_budget_take` decremented `b.total`): the budget permanently lost them on a
  driver-refused map. They now collect the unmapped handles in `refused` with `refused_budget`
  = how many are the budget's - the mapped ones are `got`'s front ones at positions
  [gi0, gi0 + m), so the first `max(0, min(from_pool, gi0 + m) - gi0)` are the budget's (m =
  how many of the array's fresh are mapped after the refusal; the formula holds for a mid-run
  refusal and for a commit_run refusal alike, and for the memset path where every fresh
  mapped). The hand-back runs OUTSIDE the window lock (layer.cpp:2359-2364 - `g_win_mu` is a
  leaf; `qsa_slot_budget_give` takes the budget's lock): the budget's chunks to the budget's
  free list, the rest to the driver - `qsa_slots_grow`'s rule (:1866-1867) and the leftover
  loop's (:2365-2368). No double-free on any path: the refused handles left `got` via
  `take_grown_chunk`, the leftovers are `got`'s untouched front, each handle given back or
  freed exactly once.
- `w.budget_held += from_pool` (:2356's predecessor) counted the budget's chunks the map NEVER
  took (the leftovers, already given back), so the shrink's `budget_return =
  min(unmapped.size(), budget_held)` could hand the budget fresh chunks - fungibly harmless but
  the accounting drifts. Now `w.budget_held += std::min<int64_t>(from_pool, (int64_t) gi)`
  (layer.cpp:2356): only the budget's chunks the map ACTUALLY took. On the normal path
  `from_pool <= need = gi` so the count is unchanged; only the rare leftover case (a previous
  refusal left chunks mapped, so this map took fewer than it held) stops over-counting.
- RESIDUAL, noted not fixed: the ONE chunk `map_range` itself refuses (vmm.hpp:108-109 frees a
  taken handle when `map_one` fails - a map of an already-created chunk into whole-reserved VA)
  goes to the driver; recovering it needs a vmm.hpp API change shared by every grow path
  (follow pools, scratch, RoPE, slots, windows), for at most one 2 MiB chunk per failed grow on
  the rarest of the rare paths. The review's LOW-3 named the layer.cpp loops, which are fixed.
  Related pre-existing drift, also not made worse: chunks a FAILED grow leaves landed in earlier
  arrays ("what landed stays landed") are budget chunks held by the range but never counted in
  `budget_held` (the grow failed, so `budget_held` was not touched); a later shrink frees those
  to the driver instead of giving them back. No VRAM loss, no double-free; fixing it needs new
  window state, beyond the finding.

**LOW-4 - `kvw_grow_target` grows past what was asked when the live window is not step-aligned**
(`722547738`, kv_resident_elastic.hpp + the test). With `need <= live`, the old code took
`want = max(need, live)` and rounded UP to a whole step - so a non-step-aligned live window
(after a tail shrink to an arbitrary slot target, or a `--kv-resident` that is not a multiple of
the step, e.g. 25000) grew on any fit call with `need <= live`: live 20480 cells, need 1 ->
target 24576, up to one step past design 3.3's "the window never exceeds the conversation's own
cells". Now (kv_resident_elastic.hpp:77-82): the clamped need fits what the window holds ->
return `live` unchanged; the step rounding applies only to a grow that actually asks for more.
The callers' own no-ops are unchanged (`qsa_window_grow`'s `target <= live`, layer.cpp:2392;
`qsa_window_settle`'s `conv <= live` now sees the unrounded live; `kvw_settle_target`'s
min(target, live + step) is unaffected on the paths it already took). Two regression checks in
`kv_resident_elastic_test.cpp` (:71-72): a conversation that fits a non-step-aligned window
asks for nothing (20480, not 24576 - the OLD code failed this check), and one cell past it
grows to the whole step past it (24576). 55 checks OK (was 53), `CUDA_VISIBLE_DEVICES=` empty.
layer.cpp.o (the header's only other includer) rebuilt clean.

**LOW-5 - `qsa_state_zero`'s K/V zeroing does not cover the window's grown slots**
(`3cec4f7fa`, layer.cpp). COMMENT ONLY - the review's cheaper option, and the right one: the
review verified the stale data is never read (kv_stream_reset clears the slot metadata over the
full live range - ctl[10] preserved; the page table is reset whole, so every named block is a
miss re-staged from the authoritative host copy; the copy kernel overwrites a victim slot's data
before any read), and extending the zeroing to the window's live cells would memset the whole
grown window (up to the ceiling) at EVERY new conversation - the work the window exists to
avoid, for data that is never read. The comment at layer.cpp:3553-3560 now says what the
window-on case really does (the memsets cover [0, n_slots); the grown slots keep the previous
conversation's K/V) and why that is safe, and points at the design's greedy A/B (card-check
item 5) as what would catch a violation of the argument.

**LOW-6 - the coldness eviction order is implemented and unit-tested but not wired** - NOT
CHANGED. The review accepted this as the report's documented, sound deviation (the window is a
mapped prefix; the captured sweep claims any slot below ctl[10], so a hole would fault the copy
kernel; the host copy is authoritative either way, so only which blocks re-stage as misses
differs), and left the follow-up (teach the sweep to skip unmapped chunks) to the card check.
`kvw_cold_order` stays dead in the driver, unit-tested, for that follow-up. No code change here
would be a behaviour change the review did not ask for.

## Observations (the review's, not findings)

- **Fixed in passing**: `kv_window_step`'s stale comment (it called itself the grow half; it
  implements both) - refreshed with MEDIUM-1, in the function MEDIUM-1 fixes.
- **Left as the review left them** (all verified safe or cosmetic by the review, none asked
  for): the shrink writes ctl[10] down AFTER the unmap (design 3.5 step 5's ordering; 3.2 says
  before - the design contradicts itself, both safe under quiesce + the internal device_sync;
  the 3.2 ordering would be defense-in-depth for a future concurrent launcher); the settle
  estimates the conversation from the backed cells (harmless over-estimate); the fresh cap
  lifts after the first relief ask (self-limiting, the mix is logged); the gate's
  `vmm_available()` checks the primary while each state re-checks its own card (cosmetic, mixed
  rigs only); the ctl memset at init runs even with the switch off (required now reset
  preserves ctl[10], behaviorally identical); `measure.sh`'s unread env (harmless, the manager's
  driver).

## What I ran

- **Builds** (all `nice -n 19`, in `scratch/build-kv`, no GPU touched): every changed TU
  compiled as an object before its commit - `generate.cpp.o` (MEDIUM-1), `layer.cpp.o` (LOW-1,
  LOW-3, LOW-4's header, LOW-5), `session.cpp.o` (LOW-2) - each clean (the only warnings are
  pre-existing: the dangling-else at layer.cpp:4256 and the unused `w` at generate.cpp:17637,
  both far from the edits and present before them). `libstrata_engine.a` (layer.cpp.o +
  session.cpp.o) and `vmm_grow_test` are current ("no work to do").
- **The full `strata` executable link was NOT achieved here, for a pre-existing reason
  unrelated to this branch**: in `scratch/build-kv` it fails on undefined references from
  `libstrata_prefill.a` / `libstrata_kernels_cpu.a` (`mmq::swiglu_q8_requested`,
  `swiglu_quantize`, `act_quant_q8_1_avx1`, `q2_0_gguf_rows_multi_avx1*` - symbols of
  `src/prefill/moe_mmq.cu` and `src/kernels/cpu/q2_avx1.cpp`, which belong to other tasks'
  build options (SAGUARO_PREFILL_MMQ and the AVX1 source list) and are NOT in this build dir's
  configured target list, and NOT in this branch's 13-file diff - the branch touches neither
  file nor any kernel/prefill file except kv_stream.cu, which links fine). The `strata` binary
  has never existed in that directory: the implementation report and the review both verified
  at the OBJECT level, and the full `SAGUARO_BUILD_TESTS=ON` build + CPU suite is card-check
  item 4 left to the manager by both. Reconfiguring or rebuilding that shared dir was not
  chased (the plan's build rule targets a NEW dir for the feature's builds; this dir is the
  feature's existing object-level build, used as the review used it).
- **Tests - the two plan-named modules only, one at a time, `CUDA_VISIBLE_DEVICES=` empty**:
  `kv_resident_elastic_test` - 55 checks OK (was 53; the +2 are LOW-4's regression checks, one
  of which fails on the pre-fix code); `vmm_grow_test` - 59 checks OK (unchanged; it tests
  vmm_grow.hpp, which nothing here touched). Both binaries rebuilt from current sources first.
- **Nothing else**: no engine run, no GPU command of any kind (no CUDA/HIP test binary, no
  nvidia-smi), no path outside the worktree read, listed or written; scratch files only under
  `scratch/` (the build dir).

## GPU tests left to the manager

None run here. The review's on-card batch stands, with the fixes' effects on it:

1. **(the review's item 0 is resolved)** MEDIUM-1 is fixed, so the solo `--bench` / `measure.sh`
   and card-check 7a (the giveway-trigger shrink) CAN exercise the window's shrinks in solo
   mode now - no need to run them in `--batch` mode instead. The settle's one-step grow and
   both pressure-shrink triggers (giveway, cache_short) run on card 0's quiet settles.
2. (4) the `SAGUARO_BUILD_TESTS=ON` build + CPU suite green - in a fresh build dir (see "What I
   ran": the existing `scratch/build-kv` cannot link the executable for pre-existing reasons;
   every changed TU compiles clean there and both CPU test modules are green).
3. (5) the greedy correctness A/B at 64K/256K held past the window - same tokens - plus a grow
   mid-decode, a giveway-trigger shrink mid-decode (now observable in solo mode) and a
   park/resume (`SAGUARO_ELASTIC_IDLE=1`, short `_IDLE_S`).
4. (6) `kv_stream_counters` at 64K/256K/1M off vs on - misses fall toward zero, `ctl[3]` never
   set, and the grow/shrink lines present: the SHRINK line now exists (LOW-1) - check it names
   cells / MiB / the budget-vs-driver split / the milliseconds.
5. (7) the four give-backs one at a time past `SAGUARO_DEBUG_SLOT_GUARD=1` - 7a (giveway) now
   reachable in solo mode; 7c (the prompt-loan freeze) is where LOW-2's deliberate deviation is
   watched (the budget-shortfall give runs without the freeze gate, on purpose).
6. (8) `--bench` decode off vs on at 64K/256K/1M via `scratch/kv-vram-elastic/measure.sh` -
   solo; the window's shrinks will show there now (MEDIUM-1 fixed).
7. (9) the fallbacks (no VMM card, `--kv-resident 0`, mode 0, Windows/HIP/Metal) - one line
   each, byte-identical to the switch off.
8. (10) the load's `DeviceNote` table, `VramLive` and Monitor accounting.
9. NEW, from LOW-3's residual: a driver-refused map during a window grow (hard to arrange on
   demand - e.g. fill the card past the floor first) should leave the slot budget's capacity
   intact (`qsa_slot_budget_chunks` total unchanged bar the chunks actually mapped); the
   known residual is at most one chunk per failed grow (the map_range-internal free).
10. NEW, from LOW-4: with a non-step-aligned `--kv-resident` (e.g. 25000) or after a shrink, a
    smaller-cell fit must NOT grow the window (no "grew to" line past what was asked).

The report's open questions (the zero-copy read rate vs the 12 GB/s DMA assumption, one band
with three customers, slot fairness, the coldness-eviction follow-up) stand.

## Commit hygiene

Six named-path commits (`b6552e14b` MEDIUM-1, `c7ee08886` LOW-1, `dbf0c5083` LOW-2,
`863459f4d` LOW-3, `722547738` LOW-4, `3cec4f7fa` LOW-5), each touching only its finding's
files, author and committer Ken Sanislo only, zero attribution trailers; this FIX-REPORT.md is
force-added past the shared info/exclude that names it (the house way, as REVIEW-RESULT.md and
the task REPORTs were); the PLAN left uncommitted per its own rule; the worktree is otherwise
clean. Feature-OFF behaviour is unchanged by every fix (MEDIUM-1's guard's first check returns
as before with the switch off; the shrink line is behind the `win` gate; LOW-2/5 are comments;
LOW-3/4's paths are unreachable with `win_elastic < 0` / the switch off).