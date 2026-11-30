# REPORT-p125z2-qfn-host-kv-race — the host K/V gate, the bound, the ring

Branch `saguaro/q1-p125z2-qfn-host-kv-race`, on top of the p125z checkpoint. No GPU was used; the manager
runs the card (mortar A/B + churn) as planned. Files: `engines/qfn/**` (gate, bound, ring, stamps, tests);
the no-GPU microbenchmark source and its output are under `scratch/` (not committed).

## Part 1 + Part 2 — the per-pool gate at every writer

The gate (`engines/qfn/include/strata/core/host_gate.hpp`) is one 64-byte `HostGate`: an atomic tag word
(bit 63 exclusive, low bits the readers in the gate) plus the pool epoch. Readers enter with a load + a CAS
and spin-pause then yield; the exclusive holder sets the tag, drains the readers, and releases through the
epoch bump. The pool's `backed` cells live in layer.cpp's pool registry; `host_epoch_now()` (host_gate.hpp)
is the fold of every registered pool's epoch — the stamp a graph records when it bakes host bases.

Writer / reader sites (file:line — how it enters):

| site | enters |
|---|---|
| `qsa_layer` decode append epilogues — `layer.cpp:3302` | `HostGateGuard` over the capturable step-5…9 block; each host write picks its pool via `qsa_host_write_covers(st, pos + 1)` (`layer.cpp:3303`): false → the launch gets **no host pools** and the event goes to the ring (`bound-fail`), the VRAM page still writes. The nested `qsa_kv_resolve` guard is now safe (the reader gate is re-entrant per thread — FIX-FIRST 2) |
| `qsa_kv_resolve` (miss-resolve host reads) — `layer.cpp:3098` | `HostGateGuard` for the resolve launches |
| `qsa_rope_move` (YaRN crossing, host re-rotation) — `layer.cpp:2595` | the host half's `lim` is clamped to the backed extent, and both re-rotation launches run under a guard that CLOSES before the per-state `cudaStreamSynchronize` (FIX-FIRST 6 — the guard no longer spans the sync) |
| `kv_unstage_to_host` (the SDMA host write, `SAGUARO_KV_HOST_DMA=1`, HIP-only) — `kv_stream.cu:320` | NOT self-guarded (the function body takes no gate). Its only call site is the prefill chunk append (`prefill.cpp`, the `host_by_dma` branch), which enqueues it under that site's pool `HostGateGuard` — CUDA never reaches it |
| `MtpDrafter::kv_restore` (ring refill from the host copy) — `mtp.cpp:1442` | `HostGateGuard` for the resolve launches |
| conversation-snapshot restore refresh — `conversation_snapshot.cpp:425` | `HostGateGuard` over the `kv_ring_restore` it drives (`:425–428`) |
| expert complement give-way (report candidate #5) — `expert_source.cpp:3644` (unregister), `:3729` (re-register) | **STAYS OPEN.** `complement_gate_` is taken EXCLUSIVE across the unregister/re-register, but no launch enters it as a reader and no stream is synced under the hold — so this gate does NOT fence the expert kernels the way the K/V gate fences the elastic copies. The alias is protected only by the pre-existing invariant: the caller syncs the cards, nulls `complement_device_`/`pinned_` before the unregister, and `park_tick`'s idle gate keeps nothing launching while the serve thread is parked. The two give-way writers are mutually serialised (by `complement_mu_`, of which the gate is a redundant copy). Wiring the complement launches under a reader gate + a sync is the open follow-up (FIX-FIRST 5). |
| `qsa_host_grow` (give side) — `layer.cpp:1132` | `host_gate_lock` **before** the device sync, released at `:1152/:1155` with the epoch bump when a prefix alias moved; the already-backed fast path takes no lock |
| `qsa_host_trim` (give side) — `layer.cpp:1262/1272` (prefix), `:1286/1294` (pieces) | exclusive across sync + unpin/dontneed, release bumps the epoch |

Captured graphs replay **nothing gated** — they are refused instead: `SessionGraphs`/`TokenGraph` carry
`host_epoch` (`session.hpp:197/461`), stamped by `session_capture`/`session_capture_token`. The stale-epoch
comparison is made **inside the pools' reader gates** at every replay entry (FIX-FIRST 3), so a give-back
cannot complete between the epoch a graph reads and the launch that baked those bases. A `SessionHostReadGuards`
enters each distinct pool gate, reads the fold as of entry and holds it across the enqueue (released before any
stream sync); `session_run_token` drops it right after the whole token graph is enqueued, so the host drives the
doorbell ungated. The gated replay/loop entries are now: `session_replay`, `session_replay_full`,
`session_replay_stages_per_layer`, `session_replay_stage_sweep`, `session_replay_stage_prefixes`, `session_loop`
and `session_run_token` (the free `graphs_stale()` helper was dead and is removed). There is **no "re-stamp on a
successful replay"** — a refusal surfaces as a `capture again` error and the caller re-captures; a grow that does
not move an alias (pieces, or prefix with the same alias) never bumps, so ordinary growth does not invalidate
graphs. A stale `TokenGraph` no longer ends the engine: the generate decode loop re-captures it (`FIX-FIRST 4`).

## Part 3 — the ring

`engines/qfn/include/strata/core/host_gate.hpp`'s sibling `host_ring.hpp`: 512 static slots
(`reserve`/`pin`/`unpin`/`bound-fail` events: monotonic ns, host + device pointer, bytes, pool, epoch, thread
hash), published per-slot by sequence so readers never tear; recording allocates nothing. It prints **only**
on the sticky-fault FATAL exit (`device_error.hpp`, the last 64) and on SIGUSR1 (`generate.cpp:2836` handler,
`:2862` install, the last 128) — a production run with no fault prints nothing new. What a printout looks
like (real test output):

    saguaro serve: the last 64 host-range events (ring):
    saguaro ring: #0  reserve    dev 0 pool 2 epoch 0 t=42717672811081 [0x7f000000, +800000) tid 0x2d4d115 kv host copy VA (elastic)
    saguaro ring: #7  pin        dev 0 pool 2 epoch 1 t=42717672811082 [0x7f000000, +4096) tid 0x2d4d115 kv host prefix
    saguaro ring: #8  bound-fail dev -1 pool 2 epoch 1 t=42717672811082 [0x0, +1000) tid 0x2d4d115 host write past backed: suppressed
    saguaro ring: #12 unpin      dev 0 pool 2 epoch 1 t=42717672811083 [0x7f000000, +4096) tid 0x2d4d115 kv host prefix
    saguaro ring: #2  <event overwritten while reading>        (a slot the ring wrapped over mid-dump)

## Measured cost (no GPU, g++ -O3, this host)

Before the FIX-FIRST pass the gate's `enter()+leave()` measured ~22.3–22.7 ns uncontended (shared_mutex
~28.0–28.2 ns). **FIX-FIRST 2 made the reader side re-entrant per thread**, which adds a thread-local re-entrancy
check (a TLS load + a short scan of the held-gate list) to every enter/leave: re-measured on this host the gate
is now **~25–30 ns** and `std::shared_mutex` **~27–32 ns** (run-to-run variance is several ns on this box —
the reviewer's 22.70/29.26 and the report's 22.3–22.7/28.0–28.2 were the same binary at a quieter moment; the
`scratch/gate_bench.cpp` run that produced them was on the pre-re-entrancy header). The re-entrancy costs ~4–6 ns
per enter/exit; the gate is still at or below the shared_mutex alternative it was measured against and carries
the epoch bump and the Part-2 bound for free. Against the ~5–10 µs it replaces (one host-page fault and its GPU
TLB refill) the decode token does not see it. Source: `scratch/gate_bench.cpp`, output: `scratch/gate_bench_results.txt`.

## Tests / build

- `host_gate_test` — **Passed**: an enqueue never overlaps the exclusive hold (4 enqueue threads × 3000
  entries against 2 holder threads × 60, overlap counters zero on both sides — the oracle is now `seq_cst`, not
  the relaxed flags that leaned on x86-TSO, per the review), the epoch bumps only with the exclusive release,
  `host_epoch_ensure` reports the change once, the fold moves with a bump, the Part-2 bound answers through
  `qsa_host_write_covers` (covered at the end cell, not past it, whole copies always), and — added for
  FIX-FIRST 2 — a **deterministic nested-entry check**: with the exclusive bit hand-set (a give-back draining),
  a reader already holding the gate enters it again without spinning, the nested pair is ONE reader count, the
  inner leave keeps it, and the outermost leave drops it. 15 consecutive runs, no flakes.
- `host_ring_test` — **Passed**: last N in time order with the header, the wrap (2×N+3 recorded → the newest
  N readable in order), the overwritten-slot gap line, a quiet slot's two reads equal, bound-fail recorded.
  (FIX-FIRST 7: `dump` is now signal-safe — it no longer `fflush`es, so the SIGUSR1 handler cannot hang.)
- `device_error_test` — **Passed** (regression).
- `strata` (`saguaro-qfn`), `strata_kq`, `strata_kq_tab` and both test binaries compile and link clean at
  sm_75 with CUDA 13.1 (`scratch/b-p125z2`).

HIP: the gate and ring are pure C++ (`std::atomic`, `std::thread::id`) — **no new CUDA runtime symbols**, so
nothing was added to `strata/platform/hip_compat/strata_hip.h`; the `qfn-hip-compile` job remains the
follow-up proof (no ROCm host here).

## Open questions

1. The threaded window launch (`SAGUARO_VERIFY_ASYNC_LAUNCH`, `host_graph_launch.hpp`) submits
   `cudaGraphLaunch` on a helper thread: the launching thread's gate covers its own wait, but the helper's
   submit itself is not gated — a documented, extremely narrow residual. Passing the guard context to the
   worker is the follow-up if the manager wants it closed.
2. **FIX-FIRST 4 addressed the crash**: the generate decode loop now re-captures the `TokenGraph` each token when
   the pool epoch moved (or the graph is uncaptured) instead of `return 1`-ing the engine at the first grow/trim
   of a conversation, and drops to `session_loop` for a token whose gated `session_run_token` refuses
   pre-launch. `SessionGraphs` were already re-captured by the `graphs_stale` lambda. What still surfaces as a
   plain request failure (rather than an inline capture-and-retry) is a stale `Verifier`/`MtpDrafter` window: its
   gated entry now refuses (returning an error the caller reruns, and its capture path re-drops-and-recaptures on
   the next step) instead of replaying onto a moved base. A remap mid-serve costs one failed window, not a fault.
3. **A `bound-fail` ring event is a failure signal, not noise** (the Part-2 suppression's consequence): if a
   writer outruns `backed` (grow lag or a refused grow — the `capped` path in `qsa_host_grow`), the row never
   reaches the host copy and a later resolve reads stale bytes, visible only as a `bound-fail` line. Manager runs
   should treat ANY `bound-fail` line in a SIGUSR1/FATAL ring dump as a failure to investigate, not expected
   behaviour. (The per-token cost is one relaxed load.)
4. Bump policy is deliberately conservative: prefix grow bumps only when the alias actually moved, trims
   always, pieces grows never. Tighter or looser policies are one-line changes in `qsa_host_grow`.
5. The ring records the pinned-whole copies too (pool `-1`) so a fault address matches any host range, and
   SIGUSR1 dumps 128 events (FATAL 64) — raise the SIGUSR1 window if repro runs need more.
6. The card itself is the manager's run: decode tok/s and read tok/s A/B vs dev on mortar, plus the churn
   test; expect no measurable difference and, under `SAGUARO_KV_HOST_MIB` pressure, clean growth/trim rounds
   with the ring as the audit trail.
