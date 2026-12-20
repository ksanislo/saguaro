# REPORT: the Mac's P3 exit gaps for 1.4.0 (MU-2 arena regrow, MU-1 reconcile, Metal /metrics)

Branch `saguaro/q1-mac-mu-fixes` off `saguaro/q1-int-14l` (d9b0d8a21). Worktree `/Users/ken/llm/saguaro-mac-mufix`.
This is the design and the CPU/build side. No live run was done here: the GPU and ports 8080/8091 were left alone.

## Commits

| commit | what |
|---|---|
| 30ea9f9c3 | Build fix needed to link Metal on int-14l. It takes the `Gemm::native` stub line from 450f819dc (q1-mac-1313-stub). |
| 7e4a622d4 | MU-2: drain coalescing, the armed and retried regrow, the idle K/V yield, in-place arena regrow, and refill of the revived slots. |
| fe2fab45f | MU-1: the resident booking rule, purged allocations un-booked, the host_heap and metal_driver overheads, `INFO mem=`, and the reconcile gap. Also: the regrow stays armed past the CLEAR's room. |
| 574ae3749 | Metal /metrics: step host seconds and grow stalls, plus PERF-9 pre-growth on the Mac. |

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
- **PERF-9 on the Mac.** g3-metrics requires the stall total to be 0, so growth now happens ahead of need, between steps:
  - before a prompt's first chunk, the K/V is sized for the whole prompt (`prompt_run_rows`);
  - at a decoding window's commit (solo or batch), a slot with fewer than 8192 cells left grows one step.

  This growth is synchronous (the Mac has no memory worker). Its time goes into the class's host seconds, the step that follows does not grow, and that step is not counted as a stall. `used` is unchanged by a pre-grow.

## Tests
- **CPU** (`build-cpu`, configured with MAYA_BUILD_TESTS=ON): all 15 runtime/mem and ledger ctests pass (broker, giveway_order, host_arena, host_signals, mac_facts, mac_pressure, mem_binding, mem_ledger, mem_overheads, mem_planner, mem_reconcile, mem_worker, mtl_ledger, pressure, unified_drain). Check counts:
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
- **The stall total is above 0:** a step grew inside itself. Likely causes are a trim followed by a regrow in `kv_fit`, or a drafter range past the pre-grow margin.
