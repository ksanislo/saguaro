# Report: review of the shared expert storage (experts-tier-review-143, 2026-12-26)

Base `saguaro/q1-experts-tier-143` at 0850f77da9, reviewed as `git diff saguaro/q1-merge-142d...HEAD` (11 commits,
41 files). CPU only; nothing ran on a card. One change made (plan step 6, committed 8f20e7469d); the rest is below.

## Faults, most serious first

### 1. A Mark on the store's own fence corrupts the global fence's slot table (latent)

`runtime/experts/include/saguaro/experts/reader_fence.hpp:449-453` (`tls()` binds the thread's state to
`global()` unconditionally), `:375-394` (`enter()` takes the slot from **this** fence's free list),
`:442-444` (`~ThreadState` retires the slot to `ts->fence`, i.e. `global()`).

`RamStore` owns a fence of its own (`ram_store.hpp:106`), exposed at `ram_store.hpp:49` and documented at
`:47` ("Hold the fence() before asking and until the last read"). A thread that follows that and calls
`store.fence().enter()` gets a slot index from the store's free list, but its thread_local is bound to
`global()`; when the thread exits the index is retired into `global()`'s free list, which still holds it —
the list grows past 256 and hands the same slot to two threads. Two threads on one slot overwrite each
other's epoch/depth, `wait_quiet` can miss a reader, and a give-way discards pages under a live reader:
silent wrong weights, the exact fault the fence exists to prevent.

Input that shows it: any thread calls `ram_store.fence().enter()` (a Mark), the mark dies, the thread
exits; then two QFN readers take `reader_fence::global().enter()` — `acquire_slot` can return the same
index twice.

Why it is latent: today `enter()` is called only on `global()` (QFN's `mark_reads`,
`engines/qfn/include/saguaro_qfn/core/expert_source.hpp:945`); `TieredSource` guards readers with
`hold_async()` (`source.cpp:111,175`), which never touches the slot table. The code moved unchanged from
QFN, where `global()` was the only fence; the per-store fence instance is what this branch added, and with
it the mismatch.

Fix: in `enter()`, bind the thread's state to the fence the slot came from (`if (ts.fence == nullptr)
ts.fence = this;`) instead of relying on `tls()`'s `&global()`, and retire there. One line, plus a test
that enters a second `ReaderFence` instance on one thread and retires.

### 2. `RamStore::take_back` reads `Place::key` outside the lock; the mutators assume one caller

`runtime/experts/src/ram_store.cpp:299-301`: `p.key` is read (and `read_one(p.key, ...)`) after the lock
is dropped, while a concurrent `replace()` renames that very place's key (`ram_store.cpp:213-214`).
`give_way`, `replace` and `take_back` each take `mu_` per step but not across the whole call, so two
threads calling them at once race on `key`, `state` and `hidden` (a data race, UB, and a wrong expert read
into a place). No current user hits it: NemoChonk calls only `give_way` from one thread and never
`replace`/`take_back` (the ref report names "nothing asks it to take back" as a gap); the tests call all
three from the main thread (`source_test.cpp` `busy()`).

Fix: either document "one thread calls the mutators" on `RamStore`, or copy `p.key` under `mu_` before the
read in `take_back` and re-check the state after.

### 3. NemoChonk's `put()` fights for read-cache slots the budget does not count

`models/nemochonk/model/nc_experts.cpp` `put()` (tier path: `tier_->acquire`) and
`models/nemochonk/model/nc_place.hpp:1122` `expert_file_slots() = 2 * (lane_threads() + 1)` — the comment
counts the lane workers and a read's copy thread, but `put()` (the serve thread refilling a card) also
takes a slot per cold expert. Under cache pressure `FileTier::use` waits up to `wait_ms` — the default
10 000 ms, which `open_tier` never lowers (`nc_experts.cpp:422-424`) — so a card refill can stall the
serve path for up to 10 s before falling back to the mapping (correct bytes, slower). Not a correctness
fault; a latency one, and the fallback keeps it minor.

Fix: count `put()` in `expert_file_slots()` (one more holder), and set `f.wait_ms` to a decode-step-sized
value in `open_tier`.

### 4. The one intended behaviour change in the QFN move (noted, an improvement)

`engines/qfn/src/core/expert_source.cpp:2763-2769`: `read_direct` now returns false when no direct handle
is open; the old Linux code indexed an empty `pdirect_` (UB) in that case. The ref report names it; it is
safer, and the only hunk of the move that changes behaviour.

### 5. Cosmetic

`reader_fence.hpp:225-228` still says the fence instance is process-wide; `RamStore` now owns one per
store. Update the comment with the fix for fault 1.

## The five review questions

### 1. The QFN move: behaviour unchanged, hunk by hunk

- `reader_fence.hpp`, `pcie_model.hpp`: the moved copies differ from the QFN originals only in the header
  comment, the namespace (`strata::core` → `saguaro::experts`) and two reworded comments; every statement
  is identical (diffed the whole files). The QFN headers are now forwarding headers: `pcie_model.hpp`
  `using saguaro::experts::PcieModel`, `reader_fence.hpp` a namespace alias, `expert_source.hpp`
  `using` for `tier_room`/`clamp_resident_budget` (moved verbatim into `ram_budget.hpp`, bodies identical).
- `direct_read.hpp` vs the old `FileExpertSource::read_direct`: same sector rounding, same merge rules
  (Windows `kGap` 1 MiB, Linux touching-only, both `kMerge` 32 MiB), same sort, same wave/queue logic,
  same short-read checks; the caller now names ranges (`off`, `n`, `dst` pre-offset by `at`) and the
  merge/copy math is equivalent. The only behaviour change is fault 4.
- `generate.cpp`: untouched (0 diff lines). The engine's names all still resolve to the same definitions.

### 2. The store and the SSD tier

Walked for the listed hazards:

- **Reader beside a give-way**: sound. `begin()` takes `hold_async()` before the first `find()`
  (`source.cpp:111`), `copy_many` likewise (`:175`); `give_way` hides under `mu_`, then `open_epoch`,
  then `wait_quiet` — the two seq_cst fences of the moved protocol cover the store-buffer race. A reader
  that registered before the flip is waited for; one that registers after sees `where_ = -1` and reads the
  file. `free_left` discards only after `wait_quiet(p.hidden, 0)`, and the `busy`/`quiet` epoch walk is
  conservative (skips, never discards early).
- **Short read**: `read_ranges` returns false unless every range arrived whole; `FileTier` marks the slot
  failed and `wait_some` reports it (`source.cpp:153`); `short_file` tests a file shrinking under the model.
- **Full disk / I/O error**: the fake "bad sector" read (`source_test.cpp` `stops()`) covers the path; a
  real disk-full was not tested (no fault found in the code: errors propagate, slots go failed, the batch
  fails with the reason).
- **No memory**: `OsHostMem::map` checks `available()` first; `RamStore::load` retries at 3/4 until it
  fits or notes "all stay on the drive" (`ram_store.cpp:66-83`); a refused pin is noted and the bytes stay
  pageable. Tested (`no_memory`).
- **A stop in the middle**: `fill()` checks `stop` per batch and unwinds (arenas unmapped, nothing held,
  ledger back to 0 — tested); `FileTier::stop` wakes every waiter; `TieredSource::stop` ends waits and
  later calls fail with "stopped" (tested).
- **A file that changes**: covered by `short_file` (shrink under a running model).
- **Locks / lost wake-ups**: none found. `FileTier::use`'s `free_.wait_until` has no predicate but holds
  `mu_` continuously from `claim` to the wait, so a `unuse` either lands before the claim (seen) or after
  the wait is armed (notified); `wait_any`/`queued_`/`cv_` waits are predicate-based with `stop_` in every
  predicate.
- **Use after free**: `find()` reads `places_[i]` without `mu_`, safe because arena/off/span are fixed
  after `load` and `close()` hides everything and waits on the fence before unmapping — but only for a
  reader that holds the fence (the documented contract; `TieredSource` does). A direct `RamStore` user
  that skips the fence and races `close()` would fault; the contract is the guard.
- **Waits without end**: every wait is bounded (`quiet_ms`, `wait_ms`, the 10 s in `close()`, the
  `wait_until` deadline) or predicate-bound by `stop_`.
- `replace`'s key rename covers every state of the swapped-out place (`leaving` → `other` → empty,
  `gone`/`empty` → refilled with the other expert), so no expert ends up served from two places and none
  is served from stale bytes; `take_back`'s first loop re-serves hidden experts without a read. The
  `busy()` test (4 readers against give-ways, swaps and take-backs for 1.5 s, then a full take-back and a
  ledger check) exercises exactly this and passes.

### 3. The two Placement fields

- Both 0: `demand.expert_ram_bytes == 0` skips the new `core()` branch; `expert_file_bytes == 0` adds
  nothing to `host_capacity` or `overheads`; `to_string`/`to_json`/`spec_json` print nothing new; the host
  sets no `cfg.expert_ram_bytes` and `keep_bytes` is unchanged. No family sees a difference.
- Set, every byte is booked once: `expert_file_bytes` leaves `host_capacity` (planner.hpp:355; `overheads`
  at :442 is the reported figure, not charged again — same pattern as `overhead_host_bytes`);
  `expert_ram` is capped by `host_capacity` less the conversations' K/V and parking room (:470-476) and is
  subtracted from `keep_bytes` (host_main.cpp:987-988). Plan → host → family: `cfg.expert_ram_bytes`
  (host_main.cpp:951) → `ResidencyOpts::ram_bytes` (nc_model.cpp:2954) → `RamOptions::budget`
  (nc_experts.cpp:421), and the store's own `load` never exceeds it.

### 4. `SAGUARO_NC_EXPERT_TIER` off is today's path exactly

Every tier entry point checks the switch or the null `tier_`: `build()` resets `tier_` and fills `ram_`
as before when off (`nc_experts.cpp:258,391,397`); `host_rows`, `put`, `ram_bytes()`, `in_ram()`,
`give_ram()` all take the old path with `tier_` null; `placement_report` adds nothing when off
(`nc_spec.hpp:197`); `lane_threads()` moved to `nc_place.hpp` with an identical body; the new `Batch hold`
members are default-constructed and ignored when off. The in-memory-only pack (`path.empty()`) keeps the
old copies even when on. Off is bit-identical by construction.

### 5. The named gaps: which must close before a family may use it by default

- **Not in the Ledger — must close.** NemoChonk builds `OsHostMem(nullptr, nullptr, nullptr)`
  (`nc_experts.cpp:424`): the store's gigabytes are invisible to the host's ledger, so every runtime
  gate and reconciliation that reads it (MEM-1) is blind to the largest host consumer. The plan bounds
  the bytes (they leave `host_capacity`/`keep_bytes`), but the plan's figure is taken at plan time. Close:
  pass the family's ledger, or make the grant a hard reservation the host enforces.
- **No check of really free RAM — must close.** With `available_` null, `OsHostMem::available()` returns
  `~0` (`host_mem.hpp:61`), `map()` never fails, and the plan's grant is the only bound — stale if the box
  changed between plan and load. QFN's old path clamped against MemAvailable at load
  (`ram_budget.hpp` exists for exactly that). Close: pass an `available()` that reads MemAvailable (and
  the cgroup) at load and take the min with the grant.
- **No refill after a give-way — may stay open.** Nothing re-reads given-back experts (the old copies had
  `refill()`); misses then read from the drive: correct, only slower. It is a measured-performance item,
  not a safety one — decide from the card run's numbers, not before.

## Step 6 (done, committed 8f20e7469d)

`runtime/experts/tests/source_test.cpp` `main()` now builds its folder as
`EXPERTS_TEST_DIR/run-<steady_clock ns>-<run counter>` and removes that folder at the end; two runs at
once from one build no longer see each other's files. Verified: two copies run side by side, both 904
checks 0 failed, the parent folder left empty. Until this commit, never run two copies side by side.

## Step 7: the Inkling flake at source_test.cpp:496 — closed, and it was not a torn read

At 40b280829f line 496 was `CHECK(g.noted(mem::Owner::experts) == s.ram().bytes())` at the end of
`busy()`. From the code, the failure was a real state divergence, not two numbers read while a worker
changed them: by that line all four reader threads are joined (`:492-493`) and the final `take_back` is
single-threaded; the file tier's worker threads touch neither the ledger's expert bytes nor the store's
`held_`. The divergence: the old `give_way` returned 0 when `wait_quiet` timed out (a reader preempted
past `quiet_ms`, 250 ms — plausible at Inkling's load), leaving a place `leaving` with its pages held —
`held_` had subtracted them, the ledger still counted them — and the old `take_back` re-served neither
`leaving` places nor freed them, so the last timed-out give-way left the two numbers apart at the check.
1 run in 9 is exactly the "last give-way timed out" shape.

50410ff7fd closed it: every `give_way` now begins with `free_left()` (discards what earlier readers have
left, whatever epoch came later) and `take_back` gained the first loop that re-serves `leaving` places
(`held_` goes back up, ledger agrees) — so the final `take_back` in `busy()` restores equality whatever
the last give-way did. 0850f77da9 closed the remaining divergence (pages of a failed take-back held in
`empty` places: `free_left` now frees them and `can_give` counts them). Both fixes are in 0850f77da9's
tree, which this review ran: 904 checks, 0 failed.

## What changed here

- `runtime/experts/tests/source_test.cpp` (step 6, commit 8f20e7469d): per-run folder, removed at the end.
- No engine, store, tier, plan or family file changed. Faults 1-3 above are reported, not fixed (review
  job); fault 1's fix is one line and wants a test, best as its own branch.

## Tests run (CPU only, as the plan names)

| Test | Result |
|---|---|
| `experts_source_test` (built `scratch/build`, RelWithDebInfo, g++ 14.2) | 904 checks, 0 failed |
| `experts_source_test`, two copies at once (step 6 verification) | both 904 checks, 0 failed; parent folder left empty |

Not run (plan names only `source_test.cpp`): `experts_ring_lane_test`, `host_place_test`, the
nemochonk arms including `nemochonk_model_place_fake_test_tier` / `_tier_split` (fake-card CPU tests —
the branch's own report has their results; re-running them is the integration's job).

HIP: the only file this review changed is a CPU test with no HIP part — no HIP check needed, and no HIP
target touched. The branch's engine files (`nc_experts.cpp`, `nc_model.cpp`, `ram_store.cpp`) were
syntax-checked clean in the branch's own report and are unchanged here. CUDA: no target touched; nothing
to build.

## Left to the manager (card runs, per ref/REPORT-experts-tier-143.md)

1. The five per-family card checks (all-in-RAM text and speed, half-on-drive, give-way mid-answer, ring
   on/off stats, pinning beside a full page cache).
2. NemoChonk's switch: same config with `SAGUARO_NC_EXPERT_TIER` 0 and 1, clocks locked, a cache size
   leaving about half the experts off the cards, plus one run with too little RAM for the rest — the load
   line, identical greedy text, no decode/prompt slowdown beyond spread, and the process within the plan's
   host figure.

## Open questions

- Fault 1: fix on this branch or a new one? It is one line plus a test, latent today; I left it unfixed
  (review job, and a fix wants its own commit and test).
- Fault 3: whether `put()` should share the lane's slot budget or get its own slot — a sizing decision for
  whoever wires the refill (gap 5's third item).