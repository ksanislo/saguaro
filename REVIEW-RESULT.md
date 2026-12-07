# REVIEW-RESULT.md - kv-vram-elastic implementation, round 2 (local review agent, CPU-only, in-worktree)

VERDICT: MERGE-WITH-NITS

The round-1 FIX-FIRST findings are all addressed and verified: MEDIUM-1 (the settle round dead in
solo serve) is fixed correctly - the fix is better than the one line this review proposed (it also
guards the `bslot_ss[k]` column that line alone would have left an out-of-bounds read of the empty
vector); LOW-1/3/4 are fixed in code; LOW-2/5 are fixed as documented deviations (the review's own
cheaper option, with the reasons); LOW-6 stands as the accepted, documented deviation. No new
correctness, fault, lock or feature-OFF finding; the two plan-named CPU tests run green (55 + 59
checks, matching FIX-REPORT.md). The nits below are observations for the record and the manager's
card check - none blocking. Reviewed `git diff ec20e9978..HEAD` (17 commits: the design, the design
report, the design review, the seven implementation steps, the round-1 review, the six fix commits,
FIX-REPORT.md; 14 files, +2255/-29) against PLAN-kv-vram-elastic.md, REPORT-kv-vram-elastic.md,
FIX-REPORT.md and docs/design/kv-vram-elastic.md. Nothing was edited, built or run but this file and
the two test binaries (below); no GPU anything; nothing outside the worktree touched.

## What this round checked

Round 1 (commit `0aa1b6d6d`) gave FIX-FIRST: one MEDIUM, six LOWs, no HIGH. The fix agent answered
with six named-path commits (`b6552e14b` MEDIUM-1, `c7ee08886` LOW-1, `dbf0c5083` LOW-2,
`863459f4d` LOW-3, `722547738` LOW-4, `3cec4f7fa` LOW-5; +77/-17 in five files - generate.cpp,
layer.cpp, session.cpp, kv_resident_elastic.hpp, kv_resident_elastic_test.cpp) and FIX-REPORT.md
(`1339099f8`). This round verified every fix against the code at HEAD (not the report's account of
it), re-ran the checklist over the whole diff, and re-ran the two plan-named test modules.

## The fixes, verified finding by finding

**MEDIUM-1 - fixed (`b6552e14b`, generate.cpp), correctly.** `kvw_seen` is now sized
`1 + stages.size()` (generate.cpp:15956) - the card count `n_pipe` uses itself
(generate.cpp:16697) and the count `bslot_ss` is resized to under `--batch`
(generate.cpp:6428), so batch mode is byte-identical (same size, same columns, the new
`k < bslot_ss.size()` guard at :15970-15971 always true there) and solo mode now runs card 0's
round over `&ss` (the lambda's own `k == 0 -> &ss`, :15968). Verified the fix's own extra claims:
(a) the out-of-bounds read the fix's commit message names is real - with the guard letting card 0
through in solo mode, the unguarded `bslot_ss[k]` would index the empty vector (UB); the column
guard at :15970-15971 also covers the `--batch`-that-could-not-fit case (`fit < 2` clears
`bslot_ss`, :6527-6530 - there card 0's round now correctly covers the solo session `&ss`);
(b) every `elastic_idle` call site passes a k within `1 + stages.size()` (the `bslot_ss.size()`
loops :16115/:16429/:21276/:21316-21317/:21320-21323/:21369/:21412; the `n_pipe` loop
:17404-17408 with `n_pipe == 1 + stages.size()`; the explicit card-0 calls :17435/:21493), so the
`k >= kvw_seen.size()` guard (:15958) never falsely skips and `eslot_dev(k)` / `stages[k-1]->ss`
(:15962/:15969) stay in bounds; (c) the cache_short trigger's `give_on && k < gv.size()` holds for
card 0 without `--batch` because `gv` is sized `1 + stages.size()` per card regardless of batch
(`gv_parts`, :15122, built :15150-15173) - verified; (d) the giveway trigger needs no `gv` (it
piggybacks on `gw_lim`, :15977). The stale comment is refreshed (:15945-15955 - the round-1
observation). Where the settle runs in solo is NIT-2 below.

**LOW-1 - fixed (`c7ee08886`, layer.cpp).** `kv_window_shrink_slots` times itself from just before
the first `device_sync` (layer.cpp:2445) and, after the `ctl[10]` write, prints the grow line's
shape (:2480-2484): "the resident window shrank to N cells (X MiB, -Y MiB) in Z ms - A chunks back
to the slot budget, B to the driver" - cells, MiB, the design 3.5 step 4 hand-back split (to whom),
the milliseconds; said even when the tail freed no whole chunk (the live count still moved down,
:2444's early return covers the no-op case). Behind the same `win` gate as the shrink itself
(:2426 returns 0 when `win_elastic < 0`). Observability only; one `fprintf(stderr)` per event, the
house pattern.

**LOW-2 - fixed as documented, on purpose (`dbf0c5083`, session.cpp).** Comment only: the doc
comment at session.cpp:229-236 records why the budget-shortfall give runs without the design 3.6
freeze gate (it IS the emergency the freeze yields to - 3.6's priority rule, the window's chunks go
first; a quiet-card gate would refuse the very fit that needs the memory), why it is safe mid-read
(the shrink device_syncs before the evict and before the unmap, the serve thread is the only kernel
launcher, the host copy authoritative), and that card-check 7c watches the trade; a one-line pointer
at the retry site (:310). This sides with the emergency give exactly as round 1 found defensible
("which 3.6's priority rule arguably wants"); the design's internal tension (3.6's freeze vs 3.5
trigger 3) is recorded in the code. No behaviour change.

**LOW-3 - fixed (`863459f4d`, layer.cpp), verified against the chunk machinery.** The two failure
paths (a pool array's `map_range` refusal, layer.cpp:2323-2331; a fresh chunk's memset refusal,
:2332-2341) now collect the refused array's unmapped handles in `refused` with `refused_budget` =
how many are the budget's (:2326, :2335) and hand them back OUTSIDE the window lock (:2361-2364):
the budget's to `qsa_slot_budget_give`, the rest to `vmm_chunk_free` - `qsa_slots_grow`'s rule and
the leftover loop's (:2365-2368). Verified the attribution formula against the machinery:
`take_grown_chunk` takes `got`'s front entries in order and zeroes them (vmm.hpp:29-31), the budget's
chunks are `got`'s front `from_pool` (vmm_grow.hpp:87-88), `map_range` calls the take lambda only
for unmapped chunks in ascending order and stops at the first refusal (vmm.hpp:95-119) - so the
mapped ones are `got`'s positions [gi0, gi0+m), the budget's among them are
`max(0, min(from_pool, gi0 + m) - gi0)`, and `refused` (filled in `fresh` order = take order) puts
the budget's handles first. No double-free on any path (the refused handles left `got` via
`take_grown_chunk`; the leftovers are `got`'s untouched front from `gi` on). `w.budget_held +=
std::min<int64_t>(from_pool, (int64_t) gi)` (:2356) now counts only the budget's chunks the map
ACTUALLY took - the over-count is gone, and on the normal path (`from_pool <= need = gi`) the count
is unchanged. The two residuals FIX-REPORT names are real and honestly scoped: the one chunk
`map_range` itself refuses is freed to the driver inside vmm.hpp:108-109 (at most one per failed
grow; recovering it needs a shared vmm.hpp API change), and chunks a FAILED grow lands in earlier
arrays stay mapped but uncounted in `budget_held` (a later successful grow makes them in-range, a
later shrink then frees them to the driver instead of giving them back - no VRAM loss, no
double-free). Both noted, neither blocking (NIT-4).

**LOW-4 - fixed (`722547738`, kv_resident_elastic.hpp + the test).** `kvw_grow_target` returns
`live_cells` unchanged when the clamped need fits what the window holds (kv_resident_elastic.hpp:77-83:
`if (want <= live_cells) return live_cells;` before the step rounding); the rounding applies only
to a grow that actually asks for more. Verified the callers: `qsa_window_grow`'s `target <= live`
(layer.cpp:2392) and `qsa_window_settle`'s `conv <= live` (:2406) now see the unrounded live;
`kvw_settle_target`'s `min(target, live + step)` (:88-92) is unaffected on the paths it took; the
`live_cells <= 0` (no floor) case is unchanged (`want >= 1 > live` falls through to the grow). The
two regression checks (kv_resident_elastic_test.cpp:71-72) are genuine - I re-derived the old code's
answer for `(1, 20480)`: `want = max(1, 20480) = 20480`, rounded up to 24576, so check 1
(`== 20480`) fails on the pre-fix code, and check 2 (`kvw_grow_target(20481, 20480) == 24576`) pins
the grow side. 55 checks OK (was 53), run green here.

**LOW-5 - fixed as documented (`3cec4f7fa`, layer.cpp).** Comment only: `qsa_state_zero`'s comment
(layer.cpp:3553-3560) now says what the window-on case really does (the memsets cover [0, n_slots);
the grown slots keep the previous conversation's K/V across `session_zero`) and why it is safe
(`kv_stream_reset` clears the slot metadata over the full live range with `ctl[10]` preserved -
kv_stream.cu:188/197; the page table is reset whole so every named block is a miss re-staged from
the authoritative host copy; the copy kernel overwrites a victim slot's data before any read), and
points at the design's greedy A/B (card-check item 5) as what would catch a violation. The review's
other option (zeroing the whole grown window at every new conversation) is the work the window
exists to avoid; the comment records the choice. Verified the safety argument's premises at HEAD.

**LOW-6 - unchanged, as agreed.** The coldness eviction order (`kvw_cold_order`,
kv_resident_elastic.hpp:181-204) stays implemented + unit-tested but not wired (the tail goes; the
mapped-prefix argument in the report and at layer.cpp:2412-2422 holds - a hole under `ctl[10]` would
fault the copy kernel). Round 1 accepted it as a deviation; the follow-up (teach the sweep to skip
unmapped chunks) is the card check's. Noted for the record.

## Findings (this round)

No HIGH, no MEDIUM, no LOW. The nits:

**NIT-1 - with the window on and `SAGUARO_VRAM_GIVEWAY` off, the window's triggers run on
`vram_giveway::Limits`' struct defaults.** `gw_lim` is only filled from the env under `gw_on`
(generate.cpp:15649-15654); off, it keeps the defaults 512 MiB trigger / 512 MiB band / 256 MiB
step (vram_giveway.hpp:33-45), so the window's giveway trigger fires under 512 MiB free
(generate.cpp:15977), its grow gate requires over 1024 MiB (`band_top`, :15996), its fresh cap is
the paging floor + 512 MiB (`qsa_set_kv_window_band` runs unconditionally, :15657; layer.cpp:2270-2274),
while the cache's own `giveway_step` stays off (`if (!gw_on ...) return;`, :15784). No priority
inversion (with giveway off the cache gives nothing, so the window cannot give before it), every
give is soft and the host copy authoritative - but the design does not say what the band is when
giveway is unconfigured (design 4: "the giveway band and trigger are REUSED"), and the card check
will see the window hysteresing on the defaults in that configuration. One line in the report or
the design would settle it; not blocking.

**NIT-2 - solo settle eligibility, for the card check's configuration.** After MEDIUM-1, the
window's settle and both pressure-shrink triggers run in solo mode exactly where the give path's
settle runs: `settle_runs` (vlen_pause.hpp:66-68) admits card 0's `elastic_idle` only with
`eslots_on` (SAGUARO_ELASTIC_SLOTS - the :17404-17408 loop reaches card 0 without `--batch`) or
with the give path on AND a VLEND/VRECLAIM pending or commanded (:17435's `po.run_step`, :21493).
In a bare solo serve with neither, no settle runs - but neither does the cache's giveway/take-back
(same gate, :16014), so there is no band pressure to answer, and the window's headline grow is the
per-request fit (design 3.4 trigger 2; session.cpp:323/345/381) which does run. This is the design's
own placement ("the serve loop's settle ... where `giveway_step` and `eidle_tick` already run",
design 3.4 trigger 1) - not a finding - but card-check 7a and the solo `measure.sh` should be run
with the settle eligible (`--batch`, `SAGUARO_ELASTIC_SLOTS=1`, or VLEND activity) or the shrinks
still will not show there.

**NIT-3 - `kvw_seen(1 + stages.size())` is allocated even with the switch off**
(generate.cpp:15956; previously `bslot_ss.size()`, empty in solo). A default-constructed
`time_point` vector that the switch check (:15958, first) never indexes - behaviorally identical,
the same class as the round-1 observations (the ctl memset at init, the unconditional band store).

**NIT-4 - the LOW-3 residuals stand, documented** (above): the one `map_range`-internal refusal
chunk goes to the driver (vmm.hpp:108-109), and a failed grow's landed-earlier chunks stay
uncounted in `budget_held` (a later shrink frees them to the driver instead of giving them back).
FIX-REPORT scopes both correctly (no VRAM loss, no double-free; fixing needs new window state / a
shared vmm.hpp API change, beyond the finding). Card-check item 9 (FIX-REPORT's list) watches the
first.

The round-1 observations stand as the fix agent left them, all verified safe or cosmetic there (the
shrink's `ctl[10]`-after-unmap ordering vs design 3.2's before - both safe under quiesce +
`device_sync`; the settle's backed-cells conversation estimate; the fresh cap lifting after the
first relief ask; the gate's primary-device `vmm_available()` vs each state's own card; the ctl
memset at init). `measure.sh` is unchanged in the gitignored `scratch/kv-vram-elastic/`.

## Brief checklist

- **Correctness bugs**: none found. The mapped-prefix invariant holds on every path I traced,
  including the new LOW-3 failure handling: a refused grow leaves `live_slots` and `ctl[10]`
  untouched (`mapped = false` skips the update block, layer.cpp:2343-2357), so the chunks it landed
  in earlier arrays sit ABOVE the live count - harmless (the captured sweep claims only slots below
  `ctl[10]`, kv_stream.cu:122) and retried consistently (the next grow recomputes `fresh` from
  `w.range.mapped`, :2312-2314). The shrink is unchanged in shape (evict via `kv_stream_release`,
  sync, unmap the tail, hand back, `ctl[10]` down - layer.cpp:2447-2476); the new log line reads
  only values already computed under the lock. The `kvw_grow_target` fix cannot shrink a window
  (`target_slots = max(target, live)` at layer.cpp:2257 and the `want <= live` early return).
  Arithmetic re-derived where the fixes touched it (the `refused_budget` formula against
  `take_grown_chunk`/`map_range` semantics; `budget_held`'s `min(from_pool, gi)`; the two test
  values). No double-free on any path (each handle given back or freed exactly once - the refused
  handles left `got` via `take_grown_chunk`, the leftovers are `got`'s untouched front from `gi`).
- **Feature OFF unchanged (byte-identical)**: the fixes add nothing to the off path. MEDIUM-1's
  `kvw_seen` sizing is an unconditional allocation but the switch check is the guard's first test
  (generate.cpp:15958) and returns as before with the switch off (NIT-3 - behaviorally identical);
  the shrink line is inside `kv_window_shrink_slots`, unreachable when off (`win_elastic < 0`
  returns 0 at layer.cpp:2426); LOW-2/LOW-5 are comments; LOW-3's failure paths are inside
  `qsa_window_grow_at`, which returns true at its first line when off (layer.cpp:2242) and whose
  window never exists when off; LOW-4's helper is used only by the window's grow/settle paths
  (layer.cpp:2390/2407). Round 1's per-path verification stands (win false everywhere, the carve
  chains unchanged behind `if (!win)`, `ctl[10]` reads 0 via the init memset so the kernels fall
  back to `m.n_slots` - kv_stream.cu:122/188, reset preserving it at :197 - the fits' window calls
  no-op, the vram_line/VramLive terms add 0/false).
- **Locks / threads / stdout**: `g_win_mu` is still a leaf - verified the budget functions take only
  `g_slot_mu` (layer.cpp:1690-1699) and every window-side call into them runs OUTSIDE `g_win_mu`
  (the room phase :2280-2293, the refused hand-backs :2361-2368 - the LOW-3 fix's own note,
  :2359-2360 - the leftover loop :2365-2368, the shrink's hand-backs :2469-2472); no nested
  acquire of a non-reentrant lock in either direction. Threads: no new call sites - every window
  operation still runs on the serve thread, the only kernel launcher (the MEDIUM-1 fix only changes
  which cards' rounds run inside the existing `elastic_idle` call sites). Stdout: one
  `fprintf(stderr)` per shrink event (layer.cpp:2480-2484), a single call - the house pattern, no
  new interleaving surface.
- **Generated file**: `serve/qfn_engine.py` and `serve/server.py` are not in the diff (0 files
  under `serve/`). As round 1 noted: in this worktree `serve/qfn_engine.py`'s own header declares
  "This file is the source: edit it directly" and `tools/saguaro/extract_qfn_engine.py` does not
  exist - the generated-file rule is engaged nowhere either way.
- **Tests that exercise the change**: the two plan-named modules run green with
  `CUDA_VISIBLE_DEVICES=` empty: `kv_resident_elastic_test` - 55 checks OK (was 53; the +2 are
  LOW-4's regression checks, one of which fails on the pre-fix code - verified by re-derivation);
  `vmm_grow_test` - 59 checks OK (unchanged). They exercise the pure bookkeeping (including the
  fixed `kvw_grow_target`) and the grow's source order; the driver code (the MEDIUM-1 settle round,
  the shrink's log line, the grow's refusal handling) is device-bound and is the card check's scope
  - FIX-REPORT lists the card checks that cover each fix (7a for MEDIUM-1, item 6 for LOW-1's line,
  7c for LOW-2, item 9 for LOW-3's residual, item 10 for LOW-4). The compile claim is corroborated:
  `ninja` in `scratch/build-kv` reports "no work to do" for both test targets and for the four
  touched TUs' objects (layer.cpp.o, session.cpp.o, generate.cpp.o, kv_stream.cu.o - newer than
  their sources and headers).
- **No paths outside the repo, no secrets**: the fix diff (82 added lines) and FIX-REPORT.md
  scanned for absolute paths (`/data`, `/home`, `/tmp`, `/opt`) and secret patterns
  (password/secret/api-key/private-key) - clean; all references repo-relative. `measure.sh`
  (scratch, gitignored) unchanged.
- **Commit hygiene**: the six fix commits each touch only their finding's files (`git show --stat`
  each), author and committer Ken Sanislo only, zero attribution trailers (scanned all commit
  bodies `ec20e9978..HEAD`); FIX-REPORT.md is its own commit, force-added past the shared
  info/exclude as the house way; the FIX-REPORT's fix table matches `git log` exactly (commits,
  files, +77/-17 in five files - re-derived); the implementation step table in
  REPORT-kv-vram-elastic.md still matches its seven commits; the PLAN and the task REPORT stay
  uncommitted per their own rule (the shared info/exclude names them; `git check-ignore` confirms;
  the worktree is clean).

## GPU tests left to the manager

None run here (no GPU anything). The design §6 on-card batch (doc :336-369) with FIX-REPORT's
additions stands; round 1's item (0) is resolved by MEDIUM-1. In brief: (4) the
`SAGUARO_BUILD_TESTS=ON` build + CPU suite green in a fresh build dir (`scratch/build-kv` cannot
link the full `strata` executable for pre-existing reasons unrelated to this branch - FIX-REPORT
"What I ran" scopes it; every changed TU compiles and both CPU test modules are green there);
(5) the greedy correctness A/B at 64K/256K held past the window - same tokens - plus a grow
mid-decode, a giveway-trigger shrink mid-decode (now observable in solo mode when the settle is
eligible, NIT-2) and a park/resume (`SAGUARO_ELASTIC_IDLE=1`, short `_IDLE_S`); (6)
`kv_stream_counters` at 64K/256K/1M off vs on - misses fall toward zero, `ctl[3]` never set, and
the grow AND SHRINK lines present (the shrink line is new - check it names cells / MiB / the
budget-vs-driver split / the milliseconds); (7) the four give-backs one at a time past
`SAGUARO_DEBUG_SLOT_GUARD=1` - 7a (giveway) and 7c (the prompt-loan freeze; where LOW-2's
deliberate deviation is watched); (8) `--bench` decode off vs on at 64K/256K/1M via
`scratch/kv-vram-elastic/measure.sh` (solo - the window's shrinks show there now when the settle is
eligible); (9) the fallbacks (no VMM card, `--kv-resident 0`, mode 0, Windows/HIP/Metal) - one line
each, byte-identical to the switch off; (10) the load's `DeviceNote` table, `VramLive` and Monitor
accounting. NEW from FIX-REPORT, kept: (11) a driver-refused map during a window grow should leave
the slot budget's capacity intact bar the chunks actually mapped (the known residual is at most one
chunk per failed grow, NIT-4); (12) with a non-step-aligned `--kv-resident` (e.g. 25000) or after a
shrink, a smaller-cell fit must NOT grow the window (no "grew to" line past what was asked - LOW-4
on the card). The report's open questions (the zero-copy read rate vs the 12 GB/s DMA assumption,
one band with three customers, slot fairness, the coldness-eviction follow-up) stand.

## What I ran

Only git reads and source reads in this worktree; `git check-ignore` / `git ls-files` for the
commit-hygiene check; `ninja kv_resident_elastic_test vmm_grow_test` and the four touched TUs'
objects in `scratch/build-kv` (all "no work to do" - the build was current with HEAD); and the two
test binaries with `CUDA_VISIBLE_DEVICES=` empty, one at a time: `kv_resident_elastic_test`
(55 checks OK) and `vmm_grow_test` (59 checks OK). No engine, no GPU command of any kind (no CUDA/HIP
test binary, no nvidia-smi), no path outside the worktree read, listed or written, no code edited;
this REVIEW-RESULT.md is the only file written (and committed, past the shared info/exclude as the
house way - the file is already tracked, so a plain named-path add).