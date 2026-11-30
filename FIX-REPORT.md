# FIX-REPORT — P125z2 review findings (REVIEW-RESULT.md), one entry per finding

Branch `saguaro/q1-p125z2-qfn-host-kv-race`, on top of `549c2e38d` (the review's base for the follow-up).
Each numbered finding from `REVIEW-RESULT.md` maps to what changed (or why it did not). One commit per
finding (plus the report/nits pass). Verified at this tree: `host_gate_test`, `host_ring_test` and
`device_error_test` rebuilt and run **one at a time** (all pass, host_gate/ring 5 consecutive runs);
`strata` (`saguaro-qfn`) compiles and links clean at sm_75 (`scratch/b-p125z2`). No `serve/qfn_engine.py`
or generator change was needed (every change is C++ under `engines/qfn/**`).

## High

### 1 — HEAD does not build (host_ring.hpp + host_gate_test.cpp untracked)
**Already fixed before this pass**, in commit `549c2e38d` ("commit host_ring.hpp and host_gate_test.cpp").
Verified here: `git show HEAD:engines/qfn/include/strata/core/host_ring.hpp` and
`git show HEAD:engines/qfn/tests/core/host_gate_test.cpp` both resolve, and the three test targets build and
run. Nothing further to do.

### 2 — Nested reader entry on one gate deadlocks against a give-back
Fixed by making the **reader side of the gate re-entrant per thread** (host_gate.hpp). `host_gate_enter`
checks a thread-local held-gate list (`detail::ReaderHolds`); a thread already holding that gate deepens the
count instead of spinning on the exclusive bit, and the count is released only by the OUTERMOST `leave`. A
give-back that set the exclusive bit between the outer (`layer.cpp:3302`) and inner (`layer.cpp:3098`) entries
is already blocked draining the outer count, so the inner enqueue never overlaps the exclusive CRITICAL
SECTION (sync + unregister), and the drain finishes when `qsa_layer` returns. `g_host_mu` is never wedged.
The held-gate list is a zero-initialised POD (no dynamic-init guard) to keep the hot path cheap.
`host_gate_test.cpp` adds a **deterministic nested-entry check** (nit 15's ask): with the exclusive bit
hand-set, a nested enter returns, the pair is one reader count, and the outer leave drops it.
Commit: `7c42be546` (+ `91ba23916` for the zero-init speed follow-on).

### 3 — The stale-epoch check runs OUTSIDE the gate
Fixed by making the epoch comparison happen **inside the pools' reader gates** at every replay/launch entry
(enter → check → launch):
- `session.cpp`: a `SessionHostReadGuards` enters each distinct pool gate, reads the fold **as of entry** and
  holds it across the enqueue only, released before any stream sync. Applied to `session_replay`,
  `session_replay_full`, `session_replay_stages_per_layer`, `session_replay_stage_sweep`,
  `session_replay_stage_prefixes`, `session_loop` (released just before its final sync) and
  `session_run_token` (dropped right after the whole token graph is enqueued, so the host drives the doorbell
  ungated and a give-back's device sync drains the queued graph). The per_layer / sweep / prefixes entries
  previously had **no** epoch check; `_stages`' outside-gate check moved into `_per_layer`.
- `verify.cpp` / `verify.hpp`: every gated launch (`prelaunch`, `run`, `commit`, `commit` batch, the deferred
  batch commit, the pipelined commit, `run_slot_rows`, `batch_launch_rows`) re-reads `host_epoch_stale()`
  **inside** the gate and refuses or recaptures rather than replaying onto a moved base.
- `mtp.cpp`: `draft_launch`, the two `draft` round launches and the mid-round step (the `break` moved inside
  the gate) and `chain_launch` re-read `host_graphs_stale()` inside the gate.
No guard is held across a synchronize (F6), and `qsa_host_gate_enter`'s enter-time-epoch intent is honoured
(the session guard reads the fold under the read hold).
Commit: `2395e22c5`.

### 4 — A TokenGraph stale refusal is an engine exit
Fixed: the generate decode loop re-captures the token graph (new `token_graphs_stale()`, sharing the initial
capture's `want_token_graph` predicate) each token when the pool epoch moved or the graph is uncaptured, so an
ordinary grow/trim costs a re-capture, not a restart. A **pre-launch** staleness refusal from
`session_run_token` falls back to `session_loop` for that token (`gr` was just re-captured by `graphs_stale()`);
a real (non-staleness) `session_run_token` failure still exits.
Commit: `9b90fe7b5`.

## Medium

### 5 — The expert give-way is wired to a gate nobody takes
The review's two options were "gate the complement launches + sync under the hold" or "say plainly it stays
open". The former is a large, invasive change to the expert launch path (report candidate #5); I took the
honest path: the misleading `(kernels launch under the reader gate)` comment at `expert_source.cpp:3643` is
rewritten to the real invariant (cards synced by the caller, `complement_device_`/`pinned_` nulled before the
unregister, `park_tick` idle gate keeps nothing launching while parked; `complement_gate_` is only redundant
mutual exclusion of the two give-way writers, which `complement_mu_` already serialises), the field comment in
`expert_source.hpp` matches, and the REPORT writer table gains a row stating this candidate **STAYS OPEN**.
Commit: `91093cb84` (report row in the report commit).

### 6 — Guards held across synchronize
Fixed both. `qsa_rope_move` (layer.cpp) closes the re-rotation guard before the per-state
`cudaStreamSynchronize`. The prefill chunk-append guard closes right after the append/DMA/keep enqueue, so the
opt-in `SAGUARO_SEL_OVERLAP` / `SAGUARO_IDX_FP16_CHECK` / `SAGUARO_QSA_DUMP` blocks' synchronisations, file I/O
and dump mutex are outside the hold.
Commit: `db82e4a8f`.

### 7 — SIGUSR1 handler not async-signal-safe end-to-end
Fixed: dropped the `fflush(stderr)` from `host_ring::dump` (the per-line `write(2)`s are unbuffered and need
no flush, so the SIGUSR1 handler can no longer deadlock on the stderr FILE lock). The FATAL call site
(`device_error.hpp`, normal context) now flushes its buffered header itself before `dump`.
Commit: `2183b5c61`.

### 8 — Silent truncation in `Verifier::HostGateSet`
Fixed as part of the F3 work: `HostGateSet` is now a `std::vector` sized from the states the launch touches
(the fixed 256 array that silently dropped states past the cap — while `host_epoch_now()` folded up to 512 —
is gone), `host_epoch_now()` drops its 512 cap and folds every streamed state, and `Guard` is RAII. (The
per-session fold in `session.cpp` stays at 256, comfortably above any model's QSA-layer count; the multi-slot
Verifier set was the real overflow risk.)
Commit: `2395e22c5`.

### 9 — Bound-fail trades a fault for a permanently missing host row
No code change (the suppression is per plan and the per-token cost is one relaxed load). Documented in the
REPORT (open questions): a `bound-fail` ring line means a writer outran `backed` and a row never reached the
host copy — manager runs must treat ANY `bound-fail` in a SIGUSR1/FATAL dump as a failure signal, not noise.
Commit: report/nits pass.

## Low / nits

- **10 REPORT accuracy** — corrected the writer table and the stale-check narrative (`kv_unstage_to_host` is
  raw at `kv_stream.cu:320` and only gated via its prefill DMA call site; the conversation_snapshot guard
  drives `kv_ring_restore`, not `kv_unstage_to_host`; `qsa_host_write_covers` is `layer.cpp:3303`; the gated
  replay-entry list is the 7 session functions with no `graphs_stale` helper and no replay re-stamp; the
  22/28 ns figures were the pre-re-entrancy binary and are re-measured with a run-variance note). Fixed.
- **11 `graphs_stale()` dead** — removed the free function (every entry now makes the gated comparison itself). Fixed.
- **12 `chain_launch` ungated** — added `host_backed_grow(p + a + max_t_ + 2)` (grow-first) and an in-gate
  `host_graphs_stale()` refusal. Fixed.
- **13 `dump` ignores `out` / `buf[320]` truncation** — `buf` widened to 512; the fd-2 hardcoding is kept and
  its reason documented (fileno(out) is not async-signal-safe; the handler needs a fixed fd). Fixed (documented).
- **14 exception-unsafe enter/leave pairs** — `Verifier::HostGateSet::Guard` is RAII; the manual pairs became
  scoped guards. Fixed.
- **15 `host_gate_test` relaxed oracle / no nesting case** — the overlap oracle is now `seq_cst`; added the
  deterministic nested-entry case. Fixed.
- **16 SIGUSR1 replaces the terminating default** — intended; added a comment at the install site noting that
  an external supervisor's SIGUSR1 liveness probe no longer kills the engine (use SIGTERM/SIGKILL). Documented.

## What deliberately stays open
- The expert-complement launch-side gate (report candidate #5, finding 5) — documented as open in code and the
  REPORT writer table; closing it is an invasive change to the expert launch path, out of scope for this fix pass.
- The threaded verify launch (`SAGUARO_VERIFY_ASYNC_LAUNCH`) helper-thread submit residual (report open
  question 1) — unchanged; the launching thread's gate and the submit-wait spin are retained.
