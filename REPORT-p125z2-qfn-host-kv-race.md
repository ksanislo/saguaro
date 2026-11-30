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

Writer / reader sites (file:line — how it enters; review #11 corrected the prefill omission — WRITES and
READS of the elastic range, and the table previously showed neither):

| site | enters |
|---|---|
| `qsa_layer` decode append epilogues — `layer.cpp:3326` | `HostGateGuard` over the capturable step-5…9 block; each host write picks its pool via `qsa_host_write_covers(st, pos + 1)` (`layer.cpp:3327`): false → the launch gets **no host pools** and the event goes to the ring (`bound-fail`), the VRAM page still writes. The nested `qsa_kv_resolve` guard is now safe (the reader gate is re-entrant per thread — FIX-FIRST 2) |
| `qsa_kv_resolve` (miss-resolve host reads) — `layer.cpp:3112` | `HostGateGuard` for the resolve launches |
| `qsa_rope_move` (YaRN crossing, host re-rotation) — `layer.cpp:2613` | the host half's `lim` is clamped to the backed extent, read INSIDE the guard (`:2615`, review #12 F2), and both re-rotation launches run under a guard that CLOSES before the per-state `cudaStreamSynchronize` (FIX-FIRST 6 — the guard no longer spans the sync) |
| prefill chunk-append host WRITE (`kv_append`/`kv_append_q4` + the HIP DMA + the keep hash) — `prefill.cpp:3978` | `HostGateGuard` spans the ENQUEUE of the append, the DMA and the keep/fingerprint only; it closes before the opt-in `SAGUARO_SEL_OVERLAP` / `SAGUARO_IDX_FP16_CHECK` / `SAGUARO_QSA_DUMP` blocks (FIX-FIRST 6); bound `qsa_host_write_covers` at `:3980`, inside the guard (review #12 F2; the HIP DMA honours it too) |
| prefill drafter prompt-row WRITE — `prefill.cpp:2177` | same shape over the drafter `kv_append`/`kv_append_q4` enqueue, bound at `:2178`, inside the guard (review #12 F2) |
| prefill keep fingerprint host READ (`kv_host_block_match` reads `st.host` on `m.kv_copy`) — `prefill.cpp:3106` | `HostGateGuard` over the enqueue, released BEFORE the `cudaStreamSynchronize(m.kv_copy)` below it (review #11 FIX-FIRST 1 — reads are covered too, and no guard spans a sync) |
| prefill KV prefetch host READ (`kv_stage_blocks_from_host`) — `prefill.cpp:3447` | `HostGateGuard` over the side-stream enqueue (the event record is stream-ordered, not a sync) |
| prefill per-chunk prefix host READ (`kv_stage_blocks_from_host`, the largest host read in the engine) — `prefill.cpp:3942` | `HostGateGuard` over the `m.cs` enqueue |
| `kv_unstage_to_host` (the SDMA host write, `SAGUARO_KV_HOST_DMA=1`, HIP-only) — `kv_stream.cu:320` | NOT self-guarded (the function body takes no gate). Its only call site is the prefill chunk append (`prefill.cpp:4008`, the `host_by_dma` branch), which enqueues it under that site's `HostGateGuard` (`:3981`) — CUDA never reaches it |
| `MtpDrafter::kv_restore` (ring refill from the host copy) — `mtp.cpp:1442` | `HostGateGuard` for the resolve launches |
| conversation-snapshot restore refresh — `conversation_snapshot.cpp:425` | `HostGateGuard` over the `kv_ring_restore` it drives (`:425–428`) |
| expert complement give-way (report candidate #5) — `expert_source.cpp:3644` (unregister), `:3729` (re-register) | **STAYS OPEN.** `complement_gate_` is taken EXCLUSIVE across the unregister/re-register, but no launch enters it as a reader and no stream is synced under the hold — so this gate does NOT fence the expert kernels the way the K/V gate fences the elastic copies. The alias is protected only by the pre-existing invariant: the caller syncs the cards, nulls `complement_device_`/`pinned_` before the unregister, and `park_tick`'s idle gate keeps nothing launching while the serve thread is parked. The two give-way writers are mutually serialised (by `complement_mu_`, of which the gate is a redundant copy). Wiring the complement launches under a reader gate + a sync is the open follow-up (FIX-FIRST 5). |
| `qsa_host_grow` (give side) — `layer.cpp:1142` | `host_gate_lock` **before** the device sync, released at `:1164/:1165` with the epoch bump when a prefix alias moved; the already-backed fast path takes no lock |
| `qsa_host_trim` (give side) — `layer.cpp:1272/1282` (prefix), `:1296/1304` (pieces) | exclusive across sync + unpin/dontneed, release bumps the epoch |

Captured graphs replay **nothing gated** — they are refused instead: `SessionGraphs`/`TokenGraph` carry
`host_epoch` (`session.hpp:197/461`). `session_capture`/`session_capture_token` enter the session's reader
gates and stamp the fold **at entry**, so the stamp cannot end up newer than the bases the capture body baked
layer by layer, and a give-back's exclusive — and its `cudaDeviceSynchronize` — wait for the capture instead
of hitting it (review #11 FIX-FIRST 3; the drafter/verifier captures stamped before their bodies already).
The stale-epoch comparison (`host_graph_stale` — since nit 8 it is literally the mechanism every entry calls)
is made **inside the pools' reader gates** at every replay entry (FIX-FIRST 3), so a give-back cannot
complete between the epoch a graph reads and the launch that baked those bases. A `SessionHostReadGuards`
enters each distinct pool gate with no cap (nit 7), reads the fold as of entry and holds it across the
enqueue (released before any stream sync); `session_run_token` drops it right after the whole token graph is
enqueued, so the host drives the doorbell ungated. The gated replay/loop entries are now: `session_replay`,
`session_replay_full`, `session_replay_stages_per_layer`, `session_replay_stage_sweep`,
`session_replay_stage_prefixes`, `session_loop` and `session_run_token`. On the verify side the
window/commit **re-captures run outside the gates** (drop + recapture synchronise — review #11 FIX-FIRST 2:
no guard spans a sync at `commit`, `commit_slot_prefixes`, `commit_deferred` or `pl_commit_async` either);
the epoch check and the launch run inside them, retried when a give-back lands in between. There is **no
"re-stamp on a successful replay"** — a refusal surfaces as a `capture again` error and the caller
re-captures; a grow that does not move an alias (pieces, or prefix with the same alias) never bumps, so
ordinary growth does not invalidate graphs. A stale `TokenGraph` no longer ends the engine (`FIX-FIRST 4`),
and neither does a failed `gr` re-capture: it retries once and serves the token on whatever graph still
works (review #11 FIX-FIRST 6).

## Part 3 — the ring

`engines/qfn/include/strata/core/host_gate.hpp`'s sibling `host_ring.hpp`: 512 static slots
(`reserve`/`pin`/`unpin`/`bound-fail`/`rearm` events: monotonic ns, host + device pointer, bytes, pool, epoch, thread
hash), published per-slot by sequence so readers never tear; recording allocates nothing. `bound-fail` is
LATCHED — one entry per pool per epoch (review #11 FIX-FIRST 5): the check runs per layer per token, so
recording every failure turned the ring over in a couple of tokens exactly in the mode where copies run
short, and paid a clock + a thread-id hash + an atomic RMW per token. It prints **only**
on the sticky-fault FATAL exit (`device_error.hpp`, the last 64) and on SIGUSR1 (`generate.cpp` handler +
install, the last 128) — a production run with no fault prints nothing new. The dump's SIGUSR1-safety is
"no stdio lock, no allocation, whole lines" (`host_ring.hpp` states it honestly now): the per-line `snprintf`
is not on the POSIX async-signal-safe list, only the `write(2)` is, and nothing else was added around it.
What a printout looks like (real test output):

    saguaro serve: the last 64 host-range events (ring):
    saguaro ring: #0  reserve    dev 0 pool 2 epoch 0 t=42717672811081 [0x7f000000, +800000) tid 0x2d4d115 kv host copy VA (elastic)
    saguaro ring: #7  pin        dev 0 pool 2 epoch 1 t=42717672811082 [0x7f000000, +4096) tid 0x2d4d115 kv host prefix
    saguaro ring: #8  bound-fail dev -1 pool 2 epoch 1 t=42717672811082 [0x0, +1000) tid 0x2d4d115 host write past backed: suppressed
    saguaro ring: #12 unpin      dev 0 pool 2 epoch 1 t=42717672811083 [0x7f000000, +4096) tid 0x2d4d115 kv host prefix
    saguaro ring: #2  <event overwritten while reading>        (a slot the ring wrapped over mid-dump)

## Measured cost (no GPU, g++ -O3, this host)

Before the FIX-FIRST pass the gate's `enter()+leave()` measured ~22.3–22.7 ns uncontended (shared_mutex
~28.0–28.2 ns). **FIX-FIRST 2 made the reader side re-entrant per thread**, which adds a thread-local re-entrancy
check (a TLS load + a short scan of the held-gate list) to every enter/leave. Re-measured on this host after
review #11's changes (the uncapped hold list of FIX-FIRST 4 - the hot path is still the inline slots; the tail
only arms past gate 8): the gate is **~26–27 ns** and `std::shared_mutex` **~28–29 ns** (run-to-run variance is
several ns on this box - the reviewer's 22.70/29.26, the earlier report's 22.3–22.7/28.0–28.2 and the fix pass's
25–30/27–32 were the same primitive on different headers at different moments; these numbers are the current
header). The gate is still at or below the shared_mutex alternative it was measured against and carries the
epoch bump and the Part-2 bound for free. Against the ~5–10 µs it replaces (one host-page fault and its GPU
TLB refill) the decode token does not see it. Source: `scratch/gate_bench.cpp`, output: `scratch/gate_bench_results.txt`.

## Tests / build

- `host_gate_test` — **Passed**: an enqueue never overlaps the exclusive hold (4 enqueue threads × 3000
  entries against 2 holder threads × 60, overlap counters zero on both sides — the oracle is now `seq_cst`, not
  the relaxed flags that leaned on x86-TSO, per the review), the epoch bumps only with the exclusive release,
  `host_epoch_ensure` reports the change once, the fold moves with a bump, the Part-2 bound answers through
  `qsa_host_write_covers` (covered at the end cell, not past it, whole copies always), — added for
  FIX-FIRST 2 — a **deterministic nested-entry check**: with the exclusive bit hand-set (a give-back draining),
  a reader already holding the gate enters it again without spinning, the nested pair is ONE reader count, the
  inner leave keeps it, and the outermost leave drops it; and — added for review #11 FIX-FIRST 4 — a
  **many-gates check**: 40 gates held at once (past the 8 inline slots of the thread-local hold list), the
  exclusive bit hand-set on gate 39, a nested enter must return, not wedge (a capped list hangs this and the
  test times out). The stale checks production runs (`host_graph_stale`) are what `epoch_test` asserts (nit 8).
- `host_ring_test` — **Passed**: last N in time order with the header, the wrap (2×N+17 recorded → the newest
  N readable in order), a quiet slot's two reads equal, bound-fail recorded — and the dump's **gap line is now
  asserted** (review #10 nit 10d: it was only checked as "reads as gone", never as what `dump` prints): the
  dump's fd-2 output is captured through a pipe with one slot parked mid-publish (`seq == kWriting`), and the
  test requires the gap line, no torn event, exactly the requested N lines, every one whole.
  (FIX-FIRST 7: `dump` takes no stdio lock and allocates nothing; the honest scope is in `host_ring.hpp` —
  only the per-line `write(2)` is async-signal-safe, the line's `snprintf` is not.)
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
2. **FIX-FIRST 4 (and review #11 FIX-FIRST 6) addressed the crash**: the generate decode loop re-captures the
   `TokenGraph` each token when the pool epoch moved (or the graph is uncaptured) instead of exiting the engine
   at the first grow/trim of a conversation, and drops to `session_loop` for a token whose gated
   `session_run_token` refuses pre-launch; `graphs_stale` likewise now retries its `SessionGraphs` re-capture
   once and serves the token on whatever graph still works, exiting only when nothing can serve the token.
   Review #12 F1 closed what was left of it: a routine bump (an alias-moving grow, the caller's own included,
   or any trim) no longer surfaces as a window failure anywhere. Every graph-replaying entry - the drafter's
   rounds and chains, the verifier's run / prelaunch / pipelined launch, the commits - follows one shape
   (host_gate.hpp `host_graphs_prepare` + `host_gated_launch`): grow first, drop what is stale, capture, then
   enter -> check -> launch inside the gates. A give-back landing between the capture and the gate re-captures
   outside the gates and tries again (3 tries). Only losing that race on every try is reported, and even
   then the drafter serves through it (a refused chain launches nothing, the pipelined loop goes on without
   it, and a refused draft round is a draftless window). The verifier's window and commit entries still
   surface an error after three straight losses: each loss needs a fresh give-back landing in the
   capture-to-gate gap. Residuals: the two batch launches (`run_slot_rows`, `batch_launch_rows`) refuse
   that race without the retry (their stage_batch already does grow -> drop -> capture, so only the race
   remains). The verify/MTP recaptures themselves are not gated: a give-back's device sync can land in
   one and fail it, but a capture is never replayed onto a dead base.
3. **A `bound-fail` ring event is a failure signal, not noise** (the Part-2 suppression's consequence): if a
   writer outruns `backed` (grow lag or a refused grow — the `capped` path in `qsa_host_grow`), the row never
   reaches the host copy and a later resolve reads stale bytes, visible only as a `bound-fail` line. Manager runs
   should treat ANY `bound-fail` line in a SIGUSR1/FATAL ring dump as a failure to investigate, not expected
   behaviour. The event is latched once per pool per epoch (review #11 FIX-FIRST 5), so one line means
   "this pool kept failing the check this epoch", not "the only failure" — and a still-failing token costs one
   relaxed load and a compare. Review #12 F3: the damage no longer outlives the stretch. A grow that WIDENS
   `backed` while the latch is set at the current epoch bumps the epoch (`host_backed_publish`, one `rearm`
   ring event), so the graphs that baked the suppressed write recapture with it, and the bump re-arms the
   latch. The rows lost during the stretch stay lost (a later resolve of them reads stale bytes), which is
   why the `bound-fail` line is still a failure to investigate.
4. Bump policy is deliberately conservative: prefix grow bumps when the alias actually moved, trims always,
   pieces grows never - except that ANY widening grow bumps when a bound-fail is latched at the current
   epoch (review #12 F3). Tighter or looser policies are one-line changes in `qsa_host_grow`.
5. The ring records the pinned-whole copies too (pool `-1`) so a fault address matches any host range, and
   SIGUSR1 dumps 128 events (FATAL 64) — raise the SIGUSR1 window if repro runs need more.
6. The card itself is the manager's run: decode tok/s and read tok/s A/B vs dev on mortar, plus the churn
   test; expect no measurable difference and, under `SAGUARO_KV_HOST_MIB` pressure, clean growth/trim rounds
   with the ring as the audit trail.
