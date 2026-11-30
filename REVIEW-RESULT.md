# REVIEW-RESULT — P125z2 QFN host K/V gate + bound + ring (diff 1eae9403..a43f6296, review #11)

FIX-FIRST

Reviewed `git diff 1eae94030b4ee741c0bf8e3e50a00082cb1dca85..HEAD` (22 files, +1872/−105) against
PLAN-p125z2-qfn-host-kv-race.md / REPORT-p125z2-qfn-host-kv-race.md and the coder's FIX-REPORT.md. No code was
edited. The three plan-named no-GPU modules were rebuilt at this tree (`ninja -C scratch/b-p125z2 host_gate_test`,
`... host_ring_test`, `... device_error_test` — each "ninja: no work to do", i.e. HEAD is what the binaries were
built from) and run **one at a time**: `host_gate_test` all checks passed (5 consecutive runs, no flakes),
`host_ring_test` all checks passed, `device_error_test` ok. Round #10's findings 1–9 and nits 10–16 all landed;
what follows is what the fix pass left open or introduced.

## High

1. **Part 1 is incomplete: the prefill path's host-copy READS are outside the gate.** The plan is explicit —
   "Every launch site that queues a kernel or copy WRITING (**or reading**) the elastic host K/V ... enters a
   per-pool gate". prefill.cpp holds exactly two `HostGateGuard`s (prefill.cpp:2178 `draft_kv`,
   prefill.cpp:3964 the chunk append), and three host-range launches sit outside them:
   `kv_host_block_match(..., st.host, ...)` at **prefill.cpp:3102** (a kernel folding the host copy, enqueued on
   `m.kv_copy` and then synced at :3105), `kv_stage_blocks_from_host(..., state.host, ...)` at
   **prefill.cpp:3438** (the KV prefetch, enqueued on the side stream `m.kv_copy`), and
   `kv_stage_blocks_from_host(..., st.host, ...)` at **prefill.cpp:3927** (the per-chunk prefix stage — the
   largest host read in the engine: `memcpy_async_split` over every array of `[from_block, p_blocks)`,
   kv_stream.cu:274-281). Each is the same hazard as the site the gate was built for: the give-back thread's
   `cudaDeviceSynchronize` (layer.cpp:1135/1265/1289) drains only what was queued *before* it, so an enqueue that
   starts after that sync and before/after `cudaHostUnregister` reads an unregistered range — the RW:0 class
   `qsa_kv_resolve` was gated for (layer.cpp:3102). The report's writer table (REPORT lines 15-27) presents the
   prefill thread as covered and lists only the `kv_unstage_to_host` DMA call site, so the omission is a coverage
   claim as well as a code gap. Fix: `HostGateGuard` over each of the three enqueues, released before the
   `cudaStreamSynchronize(m.kv_copy)` at :3105 (no guard across a sync).

2. **`drop_host_graphs()` and the graph recapture run INSIDE the reader gates — guards held across a
   synchronize**, the plan's "NOT a lock held across a synchronize" and the claim FIX-REPORT F3/F6 makes twice
   ("guards released before any sync", "No guard is held across a synchronize (F6)"). `drop_host_graphs` syncs
   (`cudaStreamSynchronize(cs_)`, verify.cpp:2994) and every recapture syncs after `cudaGraphUpload`
   (verify.cpp:2702 `capture`, :3837 `capture_batch`, :3971 `capture_commit_batch`). The guarded entries that call
   them under the hold: verify.cpp:3715-3719 (`commit`), verify.cpp:4414-4422 (batch commit — and its
   `cudaStreamSynchronize(cs_)` at **:4422 is inside the guard on the ordinary path**, not just the recapture
   path), verify.cpp:4627-4632 (deferred batch commit), verify.cpp:5244-5251 (pipelined commit). A give-back that
   set the exclusive bit stalls for a whole capture+instantiate+upload+sync, and because it holds `g_host_mu`
   across the drain (layer.cpp:1117/1252) that stall lands on **every** session's grow/trim, not just this pool's;
   with a doorbell/PLE spin kernel still queued on `cs_` (the reason `release_gpu_waits` exists, verify.cpp:3198)
   the wait can outlast the stall. The sibling entries already do it right — `prelaunch` (verify.cpp:3080 grow +
   :3092-3094 enter→check→refuse) and `run` (:3127-3128 outside, :3186-3190 inside) recapture *before* entering
   and only refuse inside. Apply that shape here: drop+recapture outside the gate, then enter → check → launch,
   refusing (caller reruns) if the epoch moved. `session_loop`'s `!overlap` sync inside its hold
   (session.cpp:1111, disclosed in its comment) is the same rule on a benchmark arm.

## Medium

3. **The session captures stamp the epoch AFTER the capture, so a mid-capture give-back produces a graph that
   looks current with dead bases.** `session_capture` stamps `gr.host_epoch = session_host_epoch(s)` at
   session.cpp:573 and `session_capture_token` stamps `tg.host_epoch` at session.cpp:1258 — both after the
   capture body that baked `st.host` (the recorded region is `qsa_layer`'s from layer.cpp:3298 on, so the bases are
   read throughout the capture, layer by layer, each layer's own gate released between layers). A grow/trim that
   lands between layer *l*'s base read and the stamp bumps the epoch, and the stamp is then **newer** than the
   baked bases: the replay checks pass and the graph writes through an alias that was unregistered. The
   drafter/verifier captures take the stamp BEFORE the body, which is the safe order (a bump during the capture
   reads as stale and re-captures): mtp.cpp:1333/1345/1354/1407, verify.cpp:2575/2710/3808/3854. Fix: read the
   fold before the capture body in both session paths. Related and worth the same pass: **no capture is gated at
   all**, so a give-back's `cudaDeviceSynchronize` (layer.cpp:1135, under the exclusive hold) can run during a
   capture — which both bakes a base being unregistered and can invalidate the capture (`cudaErrorStreamCapture*`),
   and the new per-token re-captures (generate.cpp:25581-25582) make captures a mid-serve, not a startup-only,
   event. Holding `SessionHostReadGuards` across the capture and stamping at entry closes all three.

4. **The reader-side re-entrancy list overflows into a wedge, not the "wait" its comment promises**
   (host_gate.hpp:81 `kMax = 8`, host_gate.hpp:118 records the gate only while `h.n < kMax`). A thread holding
   more than 8 distinct gates has the rest untracked, so a nested enter on an untracked one takes the plain path
   and spins on the exclusive bit (host_gate.hpp:113) against a reader count that can only drop when that same
   thread leaves — the exact deadlock FIX-FIRST 2 removed, plus `g_host_mu` wedged behind it. The comment
   ("a missed slot costs a wait, never a wrong answer") understates it: the wait is unbounded. Reproduced with
   `scratch/rv_nest9.cpp` (this review's probe, not part of the tree): hold 10 gates, hand-set the exclusive bit as
   a draining give-back would — a nested enter on the tracked gate 0 returns, on the untracked gate 9 it never
   returns (timeout, exit 124). Today nothing nests inside a multi-gate hold, so it is latent, but the multi-gate
   holds are far past 8 by construction (session.cpp:466-474 one gate per elastic state, verify.cpp:3018/3025 one
   per state per slot), and `qsa_kv_resolve` (layer.cpp:3102, inside `qsa_layer`'s hold) proves nested same-gate entry
   does happen. Fix: size the list from the widest real hold, or record the exclusive holder's thread id in the
   gate so `host_gate_enter` can recognise its own holder regardless of the list, and make an overflow loud rather
   than silent.

5. **`bound-fail` is recorded per token per layer, breaking the plan's "NO per-token entries" and destroying the
   ring's purpose.** `qsa_host_write_covers` records a ring event on every failing check (layer.cpp:1109-1112) and
   is called once per layer per decode token (layer.cpp:3307) plus per chunk (prefill.cpp:3957, prefill.cpp:2177).
   In the mode where a copy genuinely runs short — the `capped` path (`SAGUARO_KV_HOST_MIB`, layer.cpp:1127/1185)
   or a refused grow — that is `n_layers` events per token: the 512-slot ring turns over in a couple of tokens, so
   the reserve/pin/unpin history the ring exists to keep (matching a dmesg fault address to a range, REPORT 42-56)
   is gone by the time anything prints it, and each event pays a `steady_clock::now()` + a thread-id hash + an
   atomic RMW on the token path (REPORT's "the per-token cost is one relaxed load" is true only on the passing
   branch). Fix: latch one bound-fail per pool per epoch (or an atomic counter plus a single line), so a degraded
   run keeps its range history and its per-token cost.

6. **A re-capture failure still ends the engine**, which is the churn-driven restart FIX-FIRST 4 set out to
   remove: generate.cpp:25581 `if (graphs_stale()) return 1;` and `graphs_stale` returns true precisely when the
   re-capture failed (generate.cpp:8104-8111 → `!session_capture(...)`). The stale *refusal* is now handled well
   (re-capture, and `session_run_token`'s pre-launch refusal falls back to `session_loop`,
   generate.cpp:25589-25599), but a transient capture failure — including one caused by finding 3's unordered
   give-back `cudaDeviceSynchronize` hitting the capture, or a VRAM/pin hiccup — prints and exits.
   `token_graphs_stale` (generate.cpp:8638-8650) treats the identical failure gracefully (keep serving without the
   token graph). Give `gr` the same shape (run the token uncaptured / retry once) instead of `return 1`.

## Low / nits

7. The 256-state caps survived in the gate path — session.cpp:441-446 (the fold stops at 256 states) and
   session.cpp:460/466-474 (`SessionHostReadGuards::sts_[256]`, so states past 256 are left out of the fold **and**
   out of the gate set). This is the silent-truncation class of round #10's finding 8; FIX-REPORT 8 removed the cap
   in `Verifier::HostGateSet` and `host_epoch_now` but kept it here ("comfortably above any model's QSA-layer
   count" — true, but it is the same silent mistake, one array away).
8. Dead helpers left in place (the class round #10's nit 11 removed one of): `qsa_host_gate_enter`
   (layer.hpp:459), `qsa_host_gate_leave` (layer.hpp:464) and `qsa_host_backed_now_cells` (layer.hpp:475) have zero
   call sites — `qsa_host_gate_enter` is the very "enter-time epoch" helper the last review called unused.
   `host_graph_stale` / `host_epoch_ensure` (host_gate.hpp:174/180) are used only by `host_gate_test`; every
   production entry hand-rolls the `!=` comparison, so the header's stated mechanism is not the one that runs.
9. `Verifier::host_epoch_now()` builds a fresh `std::vector<const QsaState*>` per call (verify.cpp:2978-2990) and
   `host_epoch_stale()` calls it at every gated entry (several times per window), so a heap allocation per window
   lands on the serve path even with the feature OFF (`host_gates_solo`/`host_gates_rows` allocate per launch too).
   Cheap to avoid: a one-time `any_elastic_` flag makes the OFF path literally free, and a reused buffer avoids the
   per-window malloc.
10. Accuracy of the report/FIX-REPORT, each verified at this tree: (a) "No guard is held across a synchronize
    (F6)" — false, finding 2; (b) the writer table presents prefill as gated while the three staging reads are
    absent from it, finding 1; (c) `dump` is called "async-signal-safe end to end" (host_ring.hpp:145-152) — the
    `write(2)`s are, the per-line `snprintf` (host_ring.hpp:163-165) is not on the POSIX async-signal-safe list, so
    the honest claim is "no stdio lock, no allocation, whole lines"; (d) `host_ring_test` does not assert the
    overwritten-slot gap line (it asserts `over == 0`, host_ring_test.cpp:68) and records `2*N+17`, not the
    report's "2×N+3"; (e) session.hpp:460 names `host_epoch_now(s)` where the function is `session_host_epoch(s)`.
11. `host_ring_test` links nothing (engines/qfn/CMakeLists.txt:703-706) while `host_gate_test` links
    `strata_engine strata_kernels strata_core Threads::Threads`; the ring header uses `<thread>` and
    `std::hash<std::thread::id>`, so a stricter toolchain (static glibc < 2.34) would want `Threads::Threads` there
    too.
12. Test coverage of what this pass actually changed: nothing drives `SessionHostReadGuards` (the dedup at
    session.cpp:470-474) or `Verifier::HostGateSet`/`Guard` (verify.hpp:690-705) — both are pure logic and testable
    with no GPU; the gate test has no multi-gate or list-overflow case (finding 4); the ring test never drives a
    concurrent writer, so the seq-publishing torn-read path (host_ring.hpp:128-143) is only exercised by the wrap.
13. Accepted/documented and agreed: the expert-complement launch gate stays open with an honest comment and report
    row (expert_source.cpp:3643-3655, 3725-3732, expert_source.hpp:1238-1239); the threaded
    `SAGUARO_VERIFY_ASYNC_LAUNCH` submit residual (verify.cpp:3194-3206, REPORT open question 1); SIGUSR1 replacing
    the terminating default (generate.cpp:2859-2866, with the supervisor note); a `bound-fail` line as a failure
    signal (REPORT open question 3).

## Verified good

- Gate core protocol unchanged and right: exclusive bit acquired by CAS against a freshly observed no-exclusive
  value, readers drained before the holder proceeds, epoch bumped under the hold before the bit clears
  (host_gate.hpp:103-165), so no enqueue overlaps the sync+unregister in either direction. Re-entrancy is
  per-thread with the outermost-leave rule and now has a deterministic nested test (host_gate_test.cpp:107-119);
  the zero-init POD trick is real (no guard variable on the hot TLS access).
- Exclusive-before-sync at all four give sites (layer.cpp:1132→1135 and the retry sync :1145, :1262→1265,
  :1286→1289), `backed` published only with `memory_order_release` after the registrations it describes
  (layer.cpp:1154/1219/1271/1293), and the units line up: `p.backed * p.page_size` / `pieces_backed_cells`
  (layer.cpp:1075-1080) are cells, matching every `end_cell` comparison (layer.cpp:1108, 2591-2594, 3307,
  prefill.cpp:2177/3957). `host_pool_make` publishes `backed = 0` with `pinned`/`d` still empty (layer.cpp:798-799,
  824), and no pool is ever erased (no `g_host_pools` removal), so `st.host_gate` never dangles.
- No lock-order inversion or exclusive nesting: every grow/trim runs under `g_host_mu` (layer.cpp:1117/1252), so
  only one exclusive hold exists at a time; the grow→relief→`complement_gate_` order (layer.cpp:1143 →
  generate.cpp:6942-6952 → expert_source.cpp:3652/3729) is never taken in reverse — the complement gate is held
  across one CUDA call each and no reader enters it.
- FIX-FIRST 3 did land where it was claimed: the epoch comparison now runs enter→check→launch at all seven session
  entries (session.cpp:580/600/653/711/779/928/1275, the `_stages` check moved into `_per_layer`), every gated
  verify launch re-reads `host_epoch_stale()` under the hold (verify.cpp:3094/3190/3717/4275/4416/4479/4630/5247)
  and every mtp one `host_graphs_stale()` (mtp.cpp:1749/1824/1869/1901/2032), `chain_launch` grew and checks
  (mtp.cpp:2000 + :2032), the manual enter/leave pairs became RAII (`HostGateSet::Guard`, verify.hpp:698-705), and
  all `cudaGraphLaunch` sites in session.cpp are inside a hold. FIX-FIRST 6's two scopes genuinely close before
  their syncs (layer.cpp:2595-2612, prefill.cpp:3960-4007, the DMA at :3990-3993 covered).
- Feature OFF stays byte-identical: a null gate means `host_covers`/`mirror` unchanged
  (layer.cpp:3316/3327-3328, prefill.cpp:3958-3959/3972/2181-2185), `hlim == lim` (layer.cpp:2592-2594),
  `host_backed_grow`/`host_graphs_stale` inert (mtp.hpp:204, mtp.cpp:1657), and every fold degenerates to the
  constant `1` (host_gate.hpp:188-192), so all the new checks compare equal; the guards are null no-ops. The ring
  prints at exactly two places — device_error.hpp:68-72 (buffered header flushed before the raw lines) and
  generate.cpp:2866 — and a no-fault run prints nothing new; recording allocates nothing and is static
  (host_ring.hpp:68-102).
- Generated-file rule clean: neither `serve/qfn_engine.py`, `serve/server.py` nor
  `tools/saguaro/extract_qfn_engine.py` appears in the range (all changes are C++ under `engines/qfn/**`), and
  `strata/platform/hip_compat/strata_hip.h` is untouched — correct, since gate and ring are pure C++ atomics.
  `SIGUSR1` was unclaimed before this card (no other `SIGUSR` reference in the tree). No paths outside the repo and
  no secrets anywhere in the diff; the bench artifacts stay untracked under `scratch/` as the report says.
- Round #10's finding 1 is really gone: `git ls-tree HEAD` resolves host_gate.hpp, host_ring.hpp,
  host_gate_test.cpp and host_ring_test.cpp, and the tree configures, builds and tests clean at this commit.
