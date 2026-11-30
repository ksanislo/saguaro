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
| `qsa_layer` decode append epilogues — `layer.cpp:3302` | `HostGateGuard` over the capturable step-5…9 block; each host write picks its pool via `qsa_host_write_covers(st, pos + 1)` (`layer.cpp:3337`): false → the launch gets **no host pools** and the event goes to the ring (`bound-fail`), the VRAM page still writes |
| `qsa_kv_resolve` (miss-resolve host reads) — `layer.cpp:3098` | `HostGateGuard` for the resolve launches |
| `qsa_rope_move` (YaRN crossing, host re-rotation) — `layer.cpp:2591` | the host half's `lim` is clamped to the backed extent, and both re-rotation launches run under the guard |
| `kv_unstage_to_host` (SDMA host write, `SAGUARO_KV_HOST_DMA=1`) — `layer.cpp`, function entry | `HostGateGuard` |
| `MtpDrafter::kv_restore` (ring refill from the host copy) — `mtp.cpp:1442` | `HostGateGuard` |
| conversation-snapshot restore refresh — `conversation_snapshot.cpp:417` | `HostGateGuard` (the `kv_unstage_to_host` it drives is itself guarded) |
| `qsa_host_grow` (give side) — `layer.cpp:1132` | `host_gate_lock` **before** the device sync, released at `:1152/:1155` with the epoch bump when a prefix alias moved; the already-backed fast path takes no lock |
| `qsa_host_trim` (give side) — `layer.cpp:1262/1272` (prefix), `:1286/1294` (pieces) | exclusive across sync + unpin/dontneed, release bumps the epoch |

Captured graphs replay **nothing gated** — they are refused instead: `SessionGraphs`/`TokenGraph` carry
`host_epoch` (`session.hpp:197/461`), stamped by `session_capture`/`session_capture_token`
(`session.cpp:536/1188`); `graphs_stale()` (`session.cpp:766`) refuses replay at all eight replay/loop
entries (`session.cpp:545, 552, 580, 604, 648, 671, 884, 1213`) with `capture again` when a give-back moved
the copies since capture, and a successful replay re-stamps. A grow that does not move an alias (pieces, or
prefix with the same alias) never bumps, so ordinary growth does not invalidate graphs.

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

One `enter()+leave()` uncontended — **22.3–22.7 ns** (23.1 ns with three inlined operations inside the
guard); `std::shared_mutex` `lock_shared()+unlock_shared()` — 28.0–28.2 ns. The gate is ~20 % cheaper than
the shared_mutex alternative the card asked to measure against, and it carries the epoch bump and the
Part-2 bound for free. Against the ~5–10 µs it replaces (one host-page fault and its GPU TLB refill) the
decode token does not see it. Source: `scratch/gate_bench.cpp`, output: `scratch/gate_bench_results.txt`.

## Tests / build

- `host_gate_test` — **Passed**: an enqueue never overlaps the exclusive hold (4 enqueue threads × 3000
  entries against 2 holder threads × 60, overlap counters zero on both sides), the epoch bumps only with the
  exclusive release, `host_epoch_ensure` reports the change once, the fold moves with a bump, and the
  Part-2 bound answers through `qsa_host_write_covers` (covered at the end cell, not past it, whole copies
  always). 15 consecutive runs, no flakes.
- `host_ring_test` — **Passed**: last N in time order with the header, the wrap (2×N+3 recorded → the newest
  N readable in order), the overwritten-slot gap line, a quiet slot's two reads equal, bound-fail recorded.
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
2. A `graphs_stale` refusal surfaces as a normal replay error on the overlapped-split prelaunch path (the
   stage runs the window normally) and as a request failure from the CLI/bench loops — there is no automatic
   capture-and-retry yet. A remap mid-serve costs one failed request instead of a fault; the manager may
   want the recapture wired into the `session_capture` callers.
3. Bump policy is deliberately conservative: prefix grow bumps only when the alias actually moved, trims
   always, pieces grows never. Tighter or looser policies are one-line changes in `qsa_host_grow`.
4. The ring records the pinned-whole copies too (pool `-1`) so a fault address matches any host range, and
   SIGUSR1 dumps 128 events (FATAL 64) — raise the SIGUSR1 window if repro runs need more.
5. The card itself is the manager's run: decode tok/s and read tok/s A/B vs dev on mortar, plus the churn
   test; expect no measurable difference and, under `SAGUARO_KV_HOST_MIB` pressure, clean growth/trim rounds
   with the ring as the audit trail.
