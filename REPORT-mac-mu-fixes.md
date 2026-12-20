# REPORT: the Mac's P3 exit gaps for 1.4.0 (MU-2 arena regrow, MU-1 reconcile, Metal /metrics)

Branch `saguaro/q1-mac-mu-fixes` off `saguaro/q1-int-14l` (d9b0d8a21). Worktree `/Users/ken/llm/saguaro-mac-mufix`.
This is the design and the CPU/build side. No live run was done here: the GPU and ports 8080/8091 were left alone.

## Commits

| commit | what |
|---|---|
| 30ea9f9c3 | Build fix needed to link Metal on int-14l. It takes the `Gemm::native` stub line from 450f819dc (q1-mac-1313-stub). |
| 7e4a622d4 | MU-2: drain coalescing, the armed and retried regrow, the idle K/V yield, in-place arena regrow, and refill of the revived slots. |
| fe2fab45f | MU-1: the resident booking rule, purged allocations un-booked, the host_heap and metal_driver overheads, `INFO mem=`, and the reconcile gap. Also: the regrow stays armed past the CLEAR's room. |
| 574ae3749 | Metal /metrics: step host seconds and grow stalls. Its synchronous pre-grow at commit was reverted in c0275675b. |
| c0275675b | Honest stall count, as the manager decided: any step that waits on K/V growth counts a stall. The whole-prompt sizing before the first chunk stays. |
| b599b6377 | PERF-9 on the Mac (metal-unify Q7 (a)): a decoding slot's copy growth runs on the mem thread and lands between windows. `kv_grow.hpp` plus `kv_grow_test`. |
| c0cdd93fd | REPORT update for the two above. |
| f7d35f5eb | Decode speed: the queued gives run as one give of their SUM (was: the largest ask). |
| 02c47b34f | MU-1 and speed: the ledger report on its own thread; every report printed; host_heap/host_other by region tag; the metal_driver residual removed. |
| b842bf3ca | Mac pressure: a warn that outlasts macOS's lag (6 s) gives again (`insist`, gate 1 does not veto it); the CLEAR comes after the hold even with no hysteresis room. |
| a789e7598 | REPORT: the 12-20 follow-up (section 5). |
| c9b38336a | MU-2 coalesce: repeats of one need (asks against the same pool figure) give their largest, distinct needs add. |
| 7f5382634 | MU-1 round 3: footprint-mode probe, ledger moves under the records' lock, the region self-check and host_untagged, owned-graphics tag, the report printed from the reporter thread. |

## 1. MU-2: the arena regrow

### Root causes (from gate-p3exit run-arena-regrow-1219-232754 and run-mu1-reconcile)
1. **The backlog wears the arena down.** The drain runs only at quiet points.
   - A 100K prompt read has no quiet point for about 3 minutes.
   - Meanwhile the monitor kept posting 1.5 GB warn gives: given_total reached 21 GB while pool_used did not move.
   - At the read's end they all ran: 7 gives in 30 ms, taking the arena from 12.9 to 3.07 GB.
2. **The regrow fails silently.**
   - `give_way` munmapped each chunk's tail.
   - Any later mapping could take that hole (a K/V growth, a capture).
   - `grow_back`'s hinted mmap then landed elsewhere and gave up with no log line.
   - This is why the CLEARs at 23:35:12 and 23:35:22 did nothing, while the regrow at load (nothing mapped in between) worked.
3. **The CLEAR regrows once.** `Broker::regrow` ran a single time. With no room under the footprint cap at that instant, nothing tried again. The monitor posts a CLEAR only after a give.
4. **Idle K/V is held.** After `/v1/cache/clear`, two idle slots kept 3.88 GB of K/V (engine_held 2), so the cap left the arena no room.
5. **Revived slots are empty.** Even after a regrow, the new slots hold nothing, so fresh-chat decode runs at the miss rate (20.0 vs 41.1 tok/s).

### Design
- `unified_drain.hpp`:
  - **`run_batch()`** takes the queue as one decision. Asks before the last CLEAR are stale (REVIEW N3). The gives after it become ONE give of the largest want, logged as `mem.unified_coalesce{asks,...}`.
  - **The CLEAR arms the regrow.** `PressureRequest::room` carries the hysteresis room; `beat_mac` now posts it. `tick()` retries every 5 s (`kUnifiedRegrowRetryMs`) at the park tick, and only while macOS's level is normal. It stops when the arena is back (`mem.unified_regrow_done`) or a new give disarms it (`mem.unified_regrow_off`).
  - **When the CLEAR's room is spent** but the arena is still short, the regrow stays armed (`mem.unified_regrow_wait`). It goes on once macOS's available share reaches gate 1's bar (30%), the same bar at which a give is skipped. The cap and the arena's own `pressure_regrow_fits` still bound every grow.
  - **The idle K/V yields first.** The pure step is `unified_regrow_step`. When the cap leaves less than the arena wants and a conversation has been idle for 30 s or more (`kUnifiedKvIdleS`), `ops.kv_yield` runs first: generate.cpp's `vram_reclaim(0, keep)` saves the slot to the cache or session folder, then gives back its K/V. It keeps the youngest idle slot, gives way to nobody live, and never cuts context. This follows MEM-7's order: idle conversations (ranks 3/6) give before the expert store (rank 7). Log lines: `mem.unified_kv_yield{freed,...}`, plus the existing "memory is short (the expert arena regrows: ...): idle slot ..." line.
- The wear-down rules in the task:
  - "Do not give back when available memory is high" is gate 1 (pct ≥ 30), which still applies to the coalesced give.
  - "Not after a dry give" is gate 2. It now counts truly: `resident_bytes` counts touched pages, both in RAM and compressed (INCORE|PAGED_OUT), so giving back empty revived slots reads as dry.
- `stream.cpp`:
  - `give_way` replaces the tail with a `PROT_NONE MAP_FIXED` mapping, so the addresses stay the arena's.
  - `grow_back` maps `MAP_FIXED` over its own reservation, so it cannot collide.
  - A chunk that ever lost its reservation falls back to the hinted mapping and now logs "cannot grow back ... the addresses past it are taken".
  - `refill_locked` fills the revived slots right away with the best-ranked experts the arena lacks: the decode's own `use_` counts, then the profile's `prior_`. It uses the I/O threads' read-ahead queue and puts them at the LRU front. Log: "the expert arena refills its N revived slots ...".
- window.cpp adds the seams `window_arena_given()` and `window_arena_regrow_room()` (the cap less the footprint less the n-gram reserve, which is `pressure_regrow_fits`' own bound). generate.cpp wires the drain's ops; the Broker's free bytes are `min(window_unified_free, the drain's limit)`.

## 2. MU-1: the reconcile

### Root causes
1. **The ledger over-counts at load (+3.4 GB).** Three things are booked that hold no footprint:
   - every no-copy wrap at its full size, including the weights file's map (clean file pages are the file cache, not phys_footprint) and the lazy K/V's whole capacity;
   - the host code's device weight copies that `purge_device_allocations` made purgeable-empty. They stayed booked.
2. **The ledger under-counts after a give-way or drop (−948 MiB).**
   - The malloc heap is booked nowhere: a conversation's captured turns (about 1.46 GB per 100K tokens), the conversation cache's blocks (std::allocator on macOS), the session buffers.
   - The Metal driver's own memory is booked nowhere.
   - After the arena gives way the over-count shrinks, so the unbooked host side shows through.

### Design (accurate booking; the 256 MiB bound is unchanged)
- **The booking rule** (`mtl_ledger.hpp`):
  - A committed `Context::alloc` (newBuffer + memset) is booked at its size.
  - A no-copy wrap (alloc_lazy, the arena chunks, the weights map, the rewraps) is booked at the pages phys_footprint charges: anonymous and (INCORE or PAGED_OUT), from mincore.
  - `ledger_route::settle()` re-measures the wraps with every report, so the booking follows touch, give and regrow exactly.
  - The probe can be injected for tests.
- **Purged allocations:** the purge returns its pointers and `mem_route::track_free` removes their records. A later free of one is a no-op.
- **Named overheads** (`Ledger::set_overhead` replaces a row by name):
  - `host_heap` is the malloc-tagged regions' dirty plus swapped pages (`mac_heap_footprint`, a mach region walk), refreshed with every report. malloc's own size_in_use misses the free pages the heap keeps.
  - `metal_driver` is measured once in `stream_arena`, before the arena exists: the footprint the records and the heap do not explain then (D-007's driver delta at load). It is logged as "the ledger books X GB before the arena ... Y GB named the Metal driver's".
  - Decision: the driver figure is a load-time residual. It is the only one; every later point is measured, not fitted.
- **The report.** generate.cpp's park tick prints, every 2 s, `INFO saguaro_step_host_seconds_decode=... saguaro_step_host_seconds_prefill=... saguaro_grow_stall_total=N mem=<owner>@unified:<bytes>,... saguaro_reconcile_footprint_gap_bytes=G`. It prints when the steps moved, the gap moved 32 MiB, or 30 s passed.
  - The overhead rows ride in `mem=` beside the owners, so p3lib's `ledger` (the mem section first) sums the whole ledger.
  - The Reconciler's line goes to stderr, at most once a minute, when the gap is over 256 MiB.

## 3. Metal /metrics
- **Root cause:** only the CUDA path's pre-grow wiring printed the INFO step facts (`pregrow_wired`, off by default). The Metal engine never did.
- **The facts:**
  - The window brackets `kv_fit` (the step's own host work: the growth check, the K/V growth, the trim, the arena regrow) per class: decode, or prefill for a prompt chunk.
  - A step that has to grow its K/V inside the step counts `saguaro_grow_stall_total`.
  - `step_info_facts()` in mem_worker.hpp prints them in the same names and order as `StepHostClock::info_facts`; the test pins the two as one format.
- **PERF-9 on the Mac** (the manager's decision: never pass by definition; Ken's metal-unify Q7 (a): copy growth on the mem thread).
  - **The stall rule** (c0275675b): any step that waits on its K/V's growth counts `saguaro_grow_stall_total`, whatever thread or point the wait sits at.
    - A step that grows synchronously is a stall.
    - A step that waits for a posted growth still copying is a stall.
    - A step that finds the growth already landed, or finds room, is not.
    - The whole prompt's K/V is sized before its first chunk (`prompt_run_rows`, before any step of the read). That stays and is not a stall.
  - **The mem thread** (b599b6377, window.cpp plus the pure half in `engines/qfn/metal/src/engine/kv_grow.hpp`):
    - At a decode step's `kv_fit`, a slot whose free cells drop under the low-water mark posts its growth to a `saguaro::mem::MemWorker`. That is ARCH 2.3's "back" shape: mapping new memory, which needs no quiet point.
    - The worker maps the new lazy buffers, copies the cells `[0, used)` the slot held at posting, and, if the slot is the largest, copies and extends the RoPE table. The window keeps decoding into the old buffers meanwhile.
    - The growth **lands** at the next window's `kv_fit`, on the serve thread, between windows. This is the only point a buffer the kernels bind may change, and the same point the synchronous `kv_resize` always used. Landing:
      - copies again the cells written since posting: from the lowest cell written (tracked at every write path: `run`, `run_batch`, `prompt_chunk`, both MTP paths, and a restore through `window_kv_reserve`, which marks cell 0) up to `used`. Cells past `used` are draft rows, rewritten before they are read.
      - swaps the buffers and frees the old ones;
      - resizes `mrope_` (copied whole, 3 MB at 262K) and the score scratch (mapped, untouched), then clears `bcache_`.
    - A step that needs the cells before the growth has landed waits for it and counts a stall.
  - **The low-water mark:** `kv_low_water = 256 cells/s x copy seconds x 4 + one window`, with a floor of 4096 cells and a ceiling of 32768.
    - The copy cost starts at 160 ms/GB, the P3 runs' worst (1.16 GB copied in 119 to 180 ms on the M2 Max), and then follows the window's own copies (a running mean, half weight to the newest).
    - 256 cells/s is above the 41 tok/s decode with MTP drafts.
    - Worst case at max context: 196608 cells x 17.7 KB = 3.48 GB, so 557 ms of copy, 143 cells of decode, 570 cells with the 4x safety. The 4096 floor rules, so the copy lands about 16 s of the fastest decode before it is needed.
    - A copy measured at 2 s/GB (heavy compression) raises the mark to about 7100 cells.
  - **Safety:**
    - **The window reading the old K/V during the copy:** the worker only reads old buffers and writes new ones the kernels never bind. The GPU's writes during the copy are covered by the landing's delta.
    - **The swap point:** landing happens only on the serve thread at `kv_fit`, between windows.
    - **No frees under the copy:** any synchronous `kv_resize` first drops the slot's own job (a give or trim to a smaller cap, after it finishes) or lands it (a larger growth, or another slot's resize, which touches the shared tables). The serve thread therefore never frees a buffer the worker reads, and two growths never interleave. One job at a time.
    - **Shutdown:** `kvworker_` is declared last, so it is destroyed first and drains the job while `cx_` stands.
    - **Allocations off the serve thread:** `Context::allocated_` is atomic now. The Ledger route has its own mutex; the new buffers are booked when they are made, and the old ones are un-booked before their munmap.
  - **Arena, footprint cap and give-way:** the growth's peak footprint is the same as the synchronous copy's (old plus new while copying). Posting only moves it earlier, by the mark (4096 cells, about 70 MB of extra capacity). Nothing refuses: under pressure the unified drain and the arena give way as for any growth ("degrade, don't stop").
    - The posted capacity is not in `s_->cap` until it lands, so `kv_room`/`kv_short` plan on the old capacity. The footprint they read is measured, so it already includes the copied pages.
    - The drain's `cap_room` sees the copy's pages as footprint, so an armed regrow holds off during a copy.
  - **What is not CPU-testable:** the landing, the delta copy and the swap are window code (Metal). `kv_grow_test` pins the mark, the target, the step decision and the stall rule, and the delta's byte spans. The live run confirms the landing lines below.

## Tests
- **CPU** (`build-cpu`, configured with MAYA_BUILD_TESTS=ON): all 16 runtime/mem, ledger and kv_grow ctests pass (kv_grow_test 21 checks: the mark, the target, the step decision and the stall rule, the cost figure, the delta) (broker, giveway_order, host_arena, host_signals, mac_facts, mac_pressure, mem_binding, mem_ledger, mem_overheads, mem_planner, mem_reconcile, mem_worker, mtl_ledger, pressure, unified_drain). Check counts:
  - unified_drain_test 114 (new: coalescing, the armed retry, the K/V yield, disarm, the spent room with the wait and the go-on at the bar, the CLEAR's room, `unified_regrow_step` cases)
  - mtl_ledger_test 49 (new: resident booking with settle, rewrap and free; `set_overhead`)
  - mem_worker_test 88 (new: `step_info_facts`)
  - mac_pressure_test 52, pressure_test 109, broker_test 55, mem_ledger_test 150, mem_reconcile_test 81, mem_overheads_test 83, mac_facts_test all passed
  - A full `ninja` of build-cpu stops in src/kernels/cpu/pool.cpp (`cpu_set_t`, Linux-only). This is not touched here; the test targets were built by name.
- **Metal:** configure and build of `build-metal/qfn` succeeded (rc 0; saguaro-qfn links), against saguaro-beta's third_party (llama.cpp, metal-cpp). I hit no third_party shift.
  - Metal ctest: host_sampler_test and slot_logit_bias_test pass.
  - runtime_hello was not run, because it takes the GPU and a gate holds it.
- **Serve:** test_turn_metrics 14 OK, test_cache_clear 5 OK, test_mem_ledger 21 OK, tools/test_p3_exit 36 OK. Its RunHost cases need a `scratch/` directory in the tree; I created it for the run and removed it afterwards.

## The scenario scripts
- No line or metric the scripts read was renamed, so p3-scenarios.sh and p3lib.py are unchanged. They still match:
  - `expert arena N GB` and `the arena is N GB`;
  - `gave back N slots (N GB` and `grew back N GB`;
  - `/metrics` `mem` (p3lib's ledger now takes the mem section, overheads included);
  - g3-metrics' engine keys.
- The script and the config hardcode saguaro-beta (BETA, the config's `exe` and `cwd`). The live run therefore needs either this branch built in saguaro-beta, or a copy pointed at the worktree (below).

## Live acceptance (the caller's job: GPU, port 8091)
Option A, the normal gate flow: put this branch in saguaro-beta, build `build-metal/qfn` there, then:
```
/Users/ken/llm/gate-p3exit/p3-scenarios.sh mu1-reconcile
/Users/ken/llm/gate-p3exit/p3-scenarios.sh arena-regrow
```
Option B, against the worktree build without touching saguaro-beta:
```
W=/Users/ken/llm/saguaro-mac-mufix; G=/Users/ken/llm/gate-p3exit
/Users/ken/llm/saguaro-beta/.venv/bin/python - <<'PY'
import json; s='/Users/ken/llm/saguaro-beta/saguaro-qwen4-35b-a3b-ud-q4_k_xl-metal.json'
d=json.load(open(s)); d['exe']='/Users/ken/llm/saguaro-mac-mufix/build-metal/qfn/saguaro-qfn'
d['cwd']='/Users/ken/llm/saguaro-mac-mufix/engines/qfn'
json.dump(d, open('/Users/ken/llm/gate-p3exit/cfg-mufix.json','w'), indent=1)
PY
sed -e "s|^BETA=.*|BETA=$W|" -e "s|^SRC_CFG=.*|SRC_CFG=$G/cfg-mufix.json|" $G/p3-scenarios.sh > $G/p3-scenarios-mufix.sh && chmod +x $G/p3-scenarios-mufix.sh
$G/p3-scenarios-mufix.sh mu1-reconcile
$G/p3-scenarios-mufix.sh arena-regrow
```
(The worktree's `.venv` is a symlink to beta's, and `serve/` is the branch's own.)

Then the g3-metrics read: `curl -s -H "Authorization: Bearer <key>" http://127.0.0.1:8091/metrics | python -m json.tool`, or tools/p3_exit.py's g3-metrics check.

### Expected
- **mu1-reconcile:** four `POINT ...: ledger X MiB, phys_footprint Y MiB, diff ±Z MiB (bound 256) -> PASS` lines, then `mu1-reconcile PASS`. `source` is `mem`. The rows include `host_heap@unified` and `metal_driver@unified`.
  - engine.log has "the ledger books ... before the arena ... named the Metal driver's".
  - `saguaro_reconcile_footprint_gap_bytes` is in /metrics' engine section.
- **arena-regrow:**
  - During B, at most one give per drain point (`mem.unified_coalesce{asks=N,...}` where the old build ran N gives).
  - After the drop: `mem.unified_clear{...room=...}`, then `mem.unified_kv_yield{freed=...}` (the idle slot's "memory is short (the expert arena regrows ...)" line and its `BIDLE`), then "the expert arena grew back X GB ... the arena is Y GB now" and "refills its N revived slots".
  - `idle Ns: arena` reaches at least pre − step within 120 s, then `arena-regrow PASS`.
  - `fresh chat after` should be near `fresh chat before` (41 tok/s class).
- **g3-metrics:** `saguaro_grow_stall_total` 0 and `saguaro_step_host_seconds_decode` / `_prefill` greater than 0 after a chat (both appear about 2 s after the first step).

### What to look at if one fails
- **The arena stops short with `mem.unified_regrow_wait`:** macOS's available share stayed under 30% after the drop. That is the hysteresis by design. Report the pct, because the bar is a single constant (`kUnifiedGiveSkipPct`).
- **"cannot grow back ... the addresses past it are taken":** a chunk lost its reservation. This should not happen with the MAP_FIXED reservation.
- **A POINT is past 256 MiB:** the rows show which owner. Compare `metal_driver` (fixed at load) with the gap; the stderr reconcile line names the top owners.
- **The stall total is above 0:** look for "the step waited for it" (the copy was too slow for the mark: report the ms/GB figure in the "grows ... on the mem thread" line), or a synchronous "grew to" line during decode (no growth was posted: a trim followed by a regrow in `kv_fit`, or a jump past the mark, such as a restore or a long drafter range).
- **Wrong text after a growth:** that would mean a missed write path in the delta tracking. Report the turn and the "landed ... (D MB written meanwhile)" line.

## 5. Live follow-up 12-20: the decode speed and MU-1

Measured on :8091 (GPU holds via mac-gpu.sh, Option B config copies), the beta expert profile, four fresh greedy
400-token stories per build; the first one pays the load and the arena's fill, so the steady figure is runs 3-4.

| build | tok/s (runs 1/2/3/4) |
|---|---|
| int-14l base (30ea9f9c3 = d9b0d8a21 + the link stub) | 23.0 / 43.6 / 46.6 / 47.0 |
| branch before the fix (c0cdd93fd) | 31.8 / 31.6 / 31.3 / 32.8 |
| MU-2 alone (7e4a622d4, bisect) | 39.7 / 41.3 / 42.6 / 42.9 |
| + the report off the serve thread | 39.2 / 42.0 / 43.0 / 43.0 |
| + the sum give (f7d35f5eb + 02c47b34f) | 19.1 / 36.0 / 46.7 / 46.8 (one run; another came out 43.0: below) |
| final (b842bf3ca) | 33.3 / 43.3 / 46.9 / 47.9 |

### Causes
1. **The ledger report ran on the serve thread.** settle()'s mincore over ~35 GB of wraps and the region walk took
   570-680 ms every 2 s. Now a detached reporter thread makes the report; the park tick only prints the latest one.
2. **The arena stayed short after the warn at load.** Every build sees a warn while the arena fills (share 26-35%).
   - Base ran all the queued 1.5 GB gives (7 asks), macOS cleared, and the arena regrew to 14.4 GB.
   - MU-2's coalesce-to-the-largest-ask gave 1.5 GB once; the share rose, the counted rule went quiet, macOS kept its
     warn for minutes, no CLEAR came, and the arena sat at 12.9 GB (decode at the miss rate: 42-43).
   - The sum alone was not enough: when the warn outlasted the first give, or the CLEAR's hysteresis room was 0
     (share back to normal but within a step of the warn floor), nothing more happened (43.0 and 35 tok/s runs).
   - b842bf3ca: a warn lasting past `kMacPressureLagMs` (6 s) after a give gives again, marked `insist` (gate 1's
     "the level lags" no longer holds); the CLEAR comes after the hold whatever the room (room 0 leaves the arena's
     own bound, `pressure_regrow_fits`, as the guard). The log shows `pressure_mac_clear{...,room=0}` then
     `unified_regrow_done` within 1 s.
   - Cost: in the 100K read (no quiet point for ~3 min) 21 asks queue and run as one 31.5 GB ask (11.3 GB freed,
     arena to 3.07 GB) - the same as base, which ran all its queued gives too; the CLEAR regrew it 11 s later.

### MU-1 (still FAIL; the numbers from the live rerun of `p3-scenarios-mufix.sh mu1-reconcile`, b842bf3ca)

| point | ledger MiB | phys_footprint MiB | diff | |
|---|---|---|---|---|
| at-load | 21502 | 19863 | +1638 | FAIL |
| after-100K | 23452 | 24878 | -1425 | FAIL |
| after-give-way | 16538 | 19604 | -3066 | FAIL |
| after-drop | 25196 | 25019 | +177 | PASS |

(run-mu1-reconcile-1220-033738.) What the footprint tool says per category (`footprint -w`, mu1diag runs):
- IOAccelerator (graphics) equals the weights + other records within ~15 MiB at every point, swapped pages included.
- Malloc Large + Small equals host_heap within ~10 MiB.
- The remaining errors are all in Untagged (the arena, lazy K/V, drafter, scratch), and are of two kinds:
  1. **Timing.** The arena moves GBs in a second (a 31.5 GB coalesced give, then a 14.3 GB regrow 11 s later); the
     ledger is a report up to ~2.7 s old (2 s pace + ~0.7 s to make it) while the script's footprint is instant.
     after-give-way's -3066 is a report from before the regrow (experts 2924 MiB) against a refilled arena; the
     after-100K -1425 has the footprint rising 4.4 GB in the 8 s between the report and the point (critical warn).
     Booking fixes cannot close this; the point would have to be read at a quiet time or against the report's own
     footprint sample (`saguaro_reconcile_footprint_gap_bytes` takes both at the same instant).
  2. **A steady over-booking of Untagged** (the second run, run-mu1-reconcile-1220-034739 in the scratchpad, same
     build: +476 / +1034 / +841 / +436 MiB). Per category with `footprint -w -f bytes`:

     | point | arena+K/V+drafter+scratch rows | footprint Untagged | over | Untagged swapped |
     |---|---|---|---|---|
     | at-load | 14140 | 13649 | +491 | 8882 |
     | after-100K | 14607 | 13569 | +1038 | 6777 |
     | after-give-way | 6452 | 5611 | +841 | 1465 |
     | after-drop | 15381 | 14941 | +440 | 10883 |

     It does not follow the swapped share (so it is not compressed-size accounting). Suspects, not yet checked: the
     kv and drafter rows are exact multiples of one slot's capacity (370.1 / 37.0 MiB), which reads as booked at size
     rather than at touched pages; and scratch's 272 MiB while the prompt region sits inside the arena. Next step: an
     in-engine self-check that walks the tag-0 regions (mach_vm_region_recurse, dirtied + swapped pages) against the
     resident records overlapping each one and logs the records that disagree.

## 6. Round 3 (12-20): MU-1 closed, the coalesce, the scenario method

### What the over-booking was
The suspects from section 5 (kv/drafter at capacity, scratch inside the arena) were symptoms of one cause, found by
experiment (a 256 MiB anonymous map wrapped with `newBufferWithBytesNoCopy`, phys_footprint from TASK_VM_INFO):

| what touched the pages | phys_footprint | mincore INCORE |
|---|---|---|
| the GPU read it | +0 MiB | 256 MiB |
| the GPU filled it (0 or 7) | +0 | 256 |
| the CPU memset it | +256 | 256 |

Pages the GPU alone faulted in or wrote through a no-copy wrap never enter the task's CPU page tables, and
phys_footprint does not charge them; mincore, `mach_vm_region` and `mach_vm_page_range_query` all report them as
resident and dirty. The lazy K/V's capacity (the GPU reads it), the arena's slot tails and the prompt buffers are such
pages. `vm.self_region_footprint=1` (a per-task switch) makes this task's own mincore and region queries count exactly
what phys_footprint charges (the GPU-filled wrap then reads 0 pages, the memset one 256 MiB). The engine sets it once
(`mac_region_footprint_mode`, mac_memory.hpp), so the resident booking rule stays as it was, now in footprint terms.
In footprint mode the owned graphics memory shows as pseudo-regions with tag 0xFFFFFFFF: counted as GPU memory
(`mac_gpu_tag`), not host_other.

Two more fixes the live runs exposed:
- **Drift.** settle (reporter thread) and the frees (serve thread) moved the Ledger outside the records' lock; a free
  could subtract a record's new size before settle added it, the Ledger clamped at 0, and the experts row stayed
  5.4 GB low (7997 MiB booked against 14804 in the records). Every Ledger move is now made under the lock with its
  record's change; settle probes outside the lock and applies only to records still the ones probed
  (`mtl_ledger_test`'s race case).
- **A still gap in movement.** The ledger report was printed at the park tick, which a 100K read does not reach for
  minutes: /metrics' gap stood at its pre-read value for all 35 samples. The reporter thread now prints its own
  `INFO mem=... saguaro_reconcile_footprint_gap_bytes=...` (an INFO after READY is the engine's fact whatever the
  thread); the park tick prints the step facts.

### The region self-check (item 2)
On the reporter thread after each settle: `mac_untagged_regions` walks the tag-0 regions and
`ledger_route::check_regions` compares each one's charged bytes with the resident records lying in it (a record the
region boundary cuts is re-probed over the overlap). A region off by more than 64 MiB is logged as
`mem.region_mismatch{range,charged_mib,resident_mib,booked_mib,records,biggest=<owner> <MiB> at <addr>|unrecorded}`,
and `mem.region_check{...}` summarizes (untagged / malloc / GPU-tag charge, footprint, booked resident / committed) at
most every 30 s or when the mismatches change. Cost: ~600 regions, no extra mincore except the cut records. The
regions no record lies in (Metal's and the libraries' own anonymous maps, ~200 MiB) are booked as `host_untagged` -
measured per region, not a residual. In the passing run the only mismatches were transient (a give between the
settle and the walk), none at the points.

### The coalesce (B)
The monitor posts a 1.5 GB ask every 2 s while macOS's warn lasts; with no quiet point (a 100K read) they queue, all
against the same pool figure. `PressureRequest::seen` now carries the pool in use the monitor saw; `run_batch` takes
the largest ask per figure (one need) and sums only across figures (distinct needs). Live: `mem.unified_coalesce{asks=58,
needs=1,want=1500000000}` - the arena went 14.4 -> 12.9 GB during the reads, not to 3.07 GB, and was back at 14.4 GB
15 s later.

### The scenario method (A; a deviation from the first method, ruled by the manager 12-20)
Reason: the ledger is the engine's 2 s report (made in up to ~0.75 s), so it is up to ~2.75 s old when /metrics
serves it, while the arena moves GBs a second (a 14 GB regrow lands in 0.3 s; the refill reads for seconds after).
- Points are read only at a quiet moment: `QUIET_S`=8 s with no arena or K/V movement in the engine log (a give posted
  or run, a regrow, a refill, a give-way, a K/V growth or give-back) AND the external footprint steady within 64 MiB
  over 3 s, then one more report (3 s). 8 s is two whole report cycles (2 x 2.75 s) after the last movement plus
  margin; the footprint check catches a refill still reading past its log line. The wait is bounded (240 s); a
  point with no quiet moment FAILs.
- At each point the engine's same-instant gap (footprint - ledger) must agree with the external diff within 64 MiB,
  so the in-engine figure is itself verified. Same 256 MiB bar.
- During each long read the engine's gap is sampled every 5 s (`gap-A.txt`, `gap-B.txt`); every sample must be
  within 256 MiB (the check during movement).
- Changed in `/Users/ken/llm/gate-p3exit/p3-scenarios-mufix.sh` and `p3lib-mufix.py` (new commands `gap`, `quiet`;
  the round-2 copies are kept beside them as `*.bak-round2`). This branch carries no live scenario tool of its own
  (serve/test_p3_scenarios.py and runtime/tests/p3_scenarios_test.cpp are the fake-engine suites), so nothing in the
  repo changed for it.

### Live (7f5382634 + c9b38336a; run-mu1-reconcile-1220-044751)

| point | ledger MiB | phys_footprint MiB | diff | engine gap | agree | |
|---|---|---|---|---|---|---|
| at-load | 20566 | 20585 | -20 | +19.7 | 0 | PASS |
| after-100K | 23801 | 23823 | -22 | +21.6 | 0 | PASS |
| after-give-way | 25176 | 25198 | -22 | +22.3 | 0 | PASS |
| after-drop | 25193 | 25215 | -22 | +22.3 | 0 | PASS |

During movement: read A, 35 engine-gap samples, worst 67.7 MiB; read B, 36 samples, worst 53.4 MiB - PASS.
Before the round-3 fixes, the same method gave +773 / +995 / -608 / -118 (the over-booking) and a gap that never moved.

### arena-regrow and speed on the final build
- `p3-scenarios-mufix.sh arena-regrow` (run-arena-regrow-1220-045840): **PASS** - pre 14.40 GB, low 9.89 GB (three
  1.5 GB gives; the 100K read's 59 queued asks ran as one 1.5 GB need), back to 14.40 GB within 20 s of the drop
  (an idle conversation's K/V yielded 1.33 GB first), needle 7/7 in the 40-turn grow phase at 40.0 tok/s average,
  speed sanity 46.2 / 47.0 tok/s, grow stalls 0. The round-2 run had gone down to 3.07 GB.
- Speed, 4 fresh runs: 38.9 / 44.8 / **47.3 / 46.6** tok/s against base 46.6 / 47.0 (within 1%).
