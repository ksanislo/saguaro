# REVIEW-RESULT — P125z2 QFN host K/V gate + bound + ring (diff 1eae9403..1d4e2b05, review #12)

FIX-FIRST

Reviewed `git diff 1eae94030b4ee741c0bf8e3e50a00082cb1dca85..HEAD` (22 files, +2194/-118) against
PLAN-p125z2-qfn-host-kv-race.md / REPORT-p125z2-qfn-host-kv-race.md and FIX-REPORT.md. No code was edited.
The three plan-named no-GPU modules were run at this tree **one at a time** (`scratch/b-p125z2`,
`ninja -n host_gate_test` → "no work to do", i.e. the binaries are HEAD): `host_gate_test` all checks passed,
`host_ring_test` all checks passed, `device_error_test` ok. Review #11's FIX-FIRST 1-6 and nits 7-12 all landed
where FIX-REPORT says; what follows is what that pass left open.

## High

1. **An ordinary epoch bump still ends the process at two launch entries whose callers cannot rerun, and nothing
   anywhere re-captures them there.** REPORT open question 2 (lines 132-138) claims a staleness refusal is "an
   error the caller reruns" and that "a remap mid-serve costs one failed window, not a fault". A bump is *routine*
   (a prefix grow that moves an alias — which is the normal prefix behaviour, `alias_changed` at layer.cpp:897-907
   — and **every** trim, layer.cpp:1272-1282/1296-1304), and a served conversation triggers it every growth step:
   - `MtpDrafter::chain_launch` refuses on `host_graphs_stale()` **inside** the gate (mtp.cpp:2032), and its two
     callers do `return die(err)` (generate.cpp:24131, generate.cpp:24160) — process exit. The chain graphs are
     captured exactly once in the process: `prepare_chain` sits behind the `pl_prepared` latch
     (generate.cpp:10898/10906/10913), and `chain_launch` never drops or re-prepares, so the first bump makes the
     refusal **permanent** (the same for the `round_exec_[T] == nullptr` "chain graphs not prepared" refusals at
     mtp.cpp:1994/1996 after any `stage_round` drop, mtp.cpp:1688). `--pipeline-windows 2` turns the chain path on
     unconditionally (`set_force_capture(true)`, generate.cpp:6258), and under SAGUARO_KV_HOST_ELASTIC the
     drafter's copy is the slot's `host_follow` (generate.cpp:6261-6262), i.e. grown and trimmed with the slot
     (session.cpp:269/287 grow, session.cpp:230/254/303 trim) — so `st_.host_gate` is exactly the pool that bumps.
     Worse, it is self-inflicting: `chain_launch` calls `host_backed_grow` itself at mtp.cpp:2000, which takes the
     pool **exclusive** and can move an alias (bump) — and the very next gated check then reads the graph it just
     invalidated and dies. `stage_round` gets this right (drop → grow → capture, so the stamp is taken after the
     grow, mtp.cpp:1688-1698); `chain_launch` needs the same shape, and the refusal must not be a `die`.
   - `Verifier::prelaunch` refuses on a plain (not enter-check-launch-race) staleness at verify.cpp:3087 **without**
     the drop-and-recapture that `run()` does at verify.cpp:3135. The refusal is carried by the chained helper
     (`nl.ok`, verify.cpp:3253 → `if (!nl.join(err)) return false;` verify.cpp:3405) into the window callers, which
     exit: generate.cpp:22142, generate.cpp:24471, generate.cpp:26292 (`return 1`, the only retry being "out of
     memory"). The capturing side never invalidates `next_`'s graphs either: `next_->capture(T)` at verify.cpp:3142
     returns early while `exec_t != nullptr` (verify.cpp:2571), so once bumped they stay stale until that
     verifier's own `run()` happens to run first. Fix: give `prelaunch` `run()`'s shape (`if (host_epoch_stale())
     drop_host_graphs();` before the grow/capture, gated check kept for the launch), same for the chain.

## Medium

2. **The Part-2 bound is checked OUTSIDE the pool gate at three writer sites**, so a concurrent trim can shrink the
   registration between the answer and the enqueue — the exact RW:1-past-`backed` fault Part 2 exists for, and the
   rule FIX-FIRST 3 applies to the epoch (enter → check → launch) simply not applied to the bound:
   `prefill.cpp:3974` (`host_covers` computed, the `HostGateGuard` is entered at `prefill.cpp:3981`),
   `prefill.cpp:2177` (`dhost_covers`, guard at `prefill.cpp:2178`), and `layer.cpp:2601-2604`
   (`qsa_host_write_covers` plus the `hlim` clamp's `backed` load, guard entered at `layer.cpp:2608`).
   `layer.cpp:3316-3317` already has the right order (guard, then check) — moving the check one line below the
   guard declaration closes all three.
3. **A suppressed write is baked into the captured graphs and never un-suppressed.** `host_covers` at
   `layer.cpp:3317` chooses the graph variant at *capture* time (`host_covers ? &st.host : nullptr`,
   layer.cpp:3326/3337/3338). A grow that keeps the aliases never bumps the epoch (pieces: layer.cpp:1226-1229;
   prefix with a stable alias: layer.cpp:1160-1165, REPORT open question 4), so a graph captured during a
   `capped`/refused-grow stretch keeps writing **no** host rows after `backed` widens again: the rows never reach
   the copy, `qsa_kv_resolve` later reads stale bytes, and nothing records a further `bound-fail` (the check is not
   re-run per token). Either bump the epoch when a grow widens `backed` for a pool whose `bound_fail_epoch` is
   latched at the current epoch (re-arming the latch and invalidating the graphs), or state in REPORT open
   question 3 that a latch means "this pool's host mirror is wrong until the graphs are recaptured by an
   alias-moving grow or a restart", because today the ring says "suppressed" once while the damage continues.

## Low / nits

4. `session_loop` holds every pool's reader gate across the whole token's **host** work — the doorbell spin
   (session.cpp:1054-1091), the `pool()` expert step (session.cpp:1095) and the `hits()` callbacks
   (session.cpp:1092/1109) — releasing only before the final sync (session.cpp:1160). No synchronize is spanned
   (the rule holds; the `!overlap` arm's per-layer sync at session.cpp:1133 stays disclosed), but a give-back that
   set the exclusive bit now waits out a full expert-pool step while holding `g_host_mu`, so its stall lands on
   every other pool's grow/trim too. It also makes an unwritten invariant load-bearing: nothing may take
   `g_host_mu` (`qsa_host_grow`/`qsa_host_trim`/`qsa_host_backed_bytes`/`qsa_host_backed_cells`,
   layer.cpp:1127/1262/1314/1335, e.g. via `session_slot_fit` from a `pool()` callback) while a reader gate is
   held, or the give site's `g_host_mu` + drain-wait becomes a deadlock rather than a stall. I checked every
   grow/trim/fit/backed call site in the tree and none is inside a guard today; host_gate.hpp:12-17 documents the
   give-side rule only — say this half too.
5. `Verifier::host_epoch_now()` mutates the `mutable` scratch `host_sts_` from a `const` method
   (verify.cpp:2988-2996), and this pass made it reachable from a second thread — the chained helper calls
   `next_->prelaunch` (verify.cpp:3253), which now calls `host_epoch_stale()` twice (verify.cpp:3087/3102). The
   owner thread stays out of the epoch path between the spawn and the join (nothing between verify.cpp:3253 and
   3405 touches it), so nothing races as it stands; the safety is entirely that unstated thread-affinity
   invariant. A fixed stack buffer, or one sentence in verify.hpp:684-689, would keep the next caller honest.
6. The fold formula now exists three times with three seedings: `host_epoch_fold` (host_gate.hpp:231-235),
   `qsa_host_epoch_fold_step` (layer.hpp:45-49) and each caller's accumulator (session.cpp:443-449, the guard's
   loop at session.cpp:482-486, verify.cpp:2996). Commit cfbb7272c was precisely a seeding mismatch between two of
   them, caught by hand; the pair that must agree for every replay check to mean anything
   (`SessionHostReadGuards::epoch` == `session_host_epoch(s)`) has no test, and the plan's epoch bullet is still
   only tested at the pure-helper level (host_gate_test.cpp:66-85). One formula, called by all, would remove the
   class.
7. The bound-fail latch this round added (host_gate.hpp:54-60, layer.cpp:1113-1122) has no test of the property it
   was written for: `bound_test` (host_gate_test.cpp:88-99) walks the covered/uncovered branches but never asserts
   "one ring entry per pool per epoch, re-armed by a bump"; `host_ring_test` records a single `kBoundFail`
   (host_ring_test.cpp:29). Three lines against the ring would pin the fix the plan asked for ("NO per-token
   entries").
8. The "never stamped" sentinel is `0` while the fold's empty value is `1` (host_gate.hpp:232), so the two differ
   by one and every call site re-tests `!= 0` by hand (session.cpp:604/624/677/735/803/952/1305,
   generate.cpp:8114/8661/25615, verify.hpp:689, mtp.hpp:203-205). `host_graph_stale` is the shared comparison the
   header advertises (nit 8 made it literal) — owning the sentinel there would stop the next entry from getting it
   wrong.
9. `dump` ignores `write(2)`'s return (host_ring.hpp:176), so a short write (EINTR, a small pipe) silently truncates
   a line. Fine for the `_Exit` path; less fine for the SIGUSR1 dump, which is the on-the-spot diagnostic where a
   torn range line defeats the purpose (the test only asserts wholeness on a quiet pipe,
   host_ring_test.cpp:122-125).
10. Recorded against the card's framing, unchanged by this diff: Part 1 fences **GPU enqueues** only. The snapshot
    paths read and write the elastic copy from CPU threads (`transfer`/`host_copy_threaded`,
    conversation_snapshot.cpp:205/256/259/277), and a trim's `madvise(MADV_DONTNEED)` (layer.cpp:856/935/1241 — all inside the
    give's exclusive hold) can still zero pages under such a reader. The ring will at least show the unpin next
    to the wrong output now.
11. `session_loop`'s signature re-indent (session.cpp:940-941) is whitespace-only churn in the range.

## Verified good

- The gate core is right and unchanged: bit 63 acquired by CAS against a freshly observed no-exclusive value,
  readers drained before the holder proceeds, epoch bumped under the hold before the bit clears
  (host_gate.hpp:148-208) — no enqueue overlaps the sync+unregister in either direction. The reader-hold list is
  now uncapped with a **loud abort** instead of an unrecorded enter (host_gate.hpp:97-138), the pop-with-swap keeps
  the slots true, and the review's wedge probe is a permanent deterministic test (host_gate_test.cpp:126-146,
  nested case at :107-119); the guard-free zero-init TLS trick is intact.
- Review #11's fixes really landed. FIX-FIRST 1: all three prefill reads gated, guards closing before their syncs
  (prefill.cpp:3102-3110 before `cudaStreamSynchronize(m.kv_copy)` at :3111, prefill.cpp:3444-3455 — the event
  record is stream-ordered, prefill.cpp:3938-3946). FIX-FIRST 2: `commit` (verify.cpp:3725-3741),
  `commit_slot_prefixes` (verify.cpp:4432-4446), `commit_deferred` (verify.cpp:4652-4667) and `pl_commit_async`
  (verify.cpp:5274-5287) all re-capture outside and enter→check→launch inside; the `Guard` destructs on the
  `break`, so no guard spans the batch commit's own sync at verify.cpp:4446 or the retry loop. FIX-FIRST 3: both
  session captures enter the read gates and stamp at entry (session.cpp:513-514, session.cpp:1235-1236) — and
  `session_capture`'s body contains no synchronize (capture records only), so the hold spans none. FIX-FIRST 4: the
  list is uncapped (finding 4 above is about the *documented* invariant, not the cap). FIX-FIRST 5: latched
  (layer.cpp:1113-1122). FIX-FIRST 6: `graphs_stale` retries once and degrades to the token graph, exiting only
  when nothing can serve the token (generate.cpp:8104-8124, generate.cpp:25598-25605). Nits 7-12 all verified: no
  256 caps left in the gate path, `qsa_host_gate_enter`/`_leave`/`qsa_host_backed_now_cells` gone, `host_graph_stale`
  is the literal production comparison at all 11 sites, `host_epoch_now` reuses a scratch buffer,
  `host_ring_test` links `Threads::Threads` (engines/qfn/CMakeLists.txt:703-707) and asserts the gap line through a
  pipe with a slot parked at `kWriting` (host_ring_test.cpp:96-129).
- Exclusive-before-sync holds at all four give sites (layer.cpp:1142→1145, 1153→1155, 1272→1275, 1296→1299) and the
  publishes are release-ordered after what they describe (layer.cpp:1164/1229/1281/1289). No early `return` sits
  between `host_gate_lock` and `host_gate_unlock` on any path (checked qsa_host_grow 1124-1258 and qsa_host_trim
  1259-1308); the `capped` path never locks and never unlocks. `backed = 0` at `host_pool_make` is honest — the pool
  pins nothing at creation (layer.cpp:784-800) — and pieces/trim publish the same min-of-arrays extent
  (pieces_backed_cells, layer.cpp:1075-1080). No pool is ever erased, so `st.host_gate` cannot dangle.
- No lock nesting or inversion found: `g_host_mu` (a plain `std::mutex`) is never re-entered — `host_relief`
  (layer.cpp:1153/1245) runs under it without locking it — and `complement_gate_` is never nested: it is released at
  expert_source.cpp:3655 before `re_register_prefix` is called at expert_source.cpp:3689, and `re_register_prefix`
  takes no `complement_mu_` itself (its callers do). Its exclusive holds (expert_source.cpp:3652-3655,
  3728-3731) sit inside `complement_mu_`, and with no readers the two writers cannot wedge each other; the comment
  now says plainly that this is not a fence on the expert kernels (report candidate #5 stays open).
- Feature OFF is unchanged on every path I could follow: a null gate makes each guard a no-op and
  `qsa_host_write_covers` true, so `&st.host`/`mirror` are passed exactly as before (layer.cpp:3326/3337-3338,
  prefill.cpp:3975/3989, prefill.cpp:2180-2186); the rope clamp keeps `hlim == lim` and `cells > p0` at
  layer.cpp:2586 guarantees `lim >= 1`, so the new `hlim > 0` conjuncts cannot skip a launch that used to run;
  every fold degenerates to the constant `1`, so `host_epoch != 0 && stale(...)` is false at all 11 sites and
  `graphs_stale`/`token_graphs_stale` take their old branch; the ring records pins/unpins silently and prints at
  exactly two places (device_error.hpp:65-72 with the header flushed before the raw lines, and generate.cpp:2836-2841
  via the SIGUSR1 install at generate.cpp:2861-2868).
- Ring: static slots, per-slot sequence publication with a retry read (host_ring.hpp:128-143), an explicit gap line
  instead of a torn event, allocation-free recording, and `dump` touching no FILE and no lock on POSIX
  (host_ring.hpp:160-181). No mutex anywhere on the record path, so the exclusive holder's `host_ring_record` calls
  (layer.cpp:843-1030, 1204-1214) cannot ABBA against a reader's bound-fail record.
- Coverage of the writer set: every launch that touches the elastic range is either gated or an epoch-checked
  graph. Direct enqueues — `qsa_layer`'s append/resolve (layer.cpp:3316, 3112; the eager path gets the same guard
  because it runs through `qsa_layer`, so `session_token` at session.cpp:1165 is covered too), the prefill
  appends/DMA/keep (prefill.cpp:2178/3981, `kv_unstage_to_host` at :4008 inside it), the three staging/keep reads
  (:3106/3447/3942), `qsa_rope_move` (layer.cpp:2608), `MtpDrafter::kv_restore` (mtp.cpp:1443),
  `refresh_residency` (conversation_snapshot.cpp:426). Graph launches that bake host bases: all seven session
  entries (session.cpp:603/623/676/734/802/951/1304), every verify window/commit/batch launch (verify.cpp:3101/3195/
  3732/4289/4438/4502/4658/5283) and every MTP round/step/chain launch (mtp.cpp:1745-1749,
  1823-1824, 1868-1869, 1900-1901, 2028-2032) — no
  `cudaGraphLaunch` of a host-baking graph is outside a hold.
- Generated-file rule clean: `serve/qfn_engine.py`, `serve/server.py` and `tools/saguaro/extract_qfn_engine.py` do
  not appear in the range, and neither does `strata/platform/hip_compat/strata_hip.h` — correct, since gate and
  ring are pure C++ atomics with no new CUDA symbol (report's HIP note verified). No paths outside the repo and no
  secrets anywhere in the diff; the bench artifacts stay untracked under `scratch/`.
- Report/table accuracy at this tree: the writer table's file:line entries all resolve to the code they describe
  (prefill.cpp:2178/3106/3447/3942/3981, layer.cpp:2608/3112/3316, mtp.cpp:1442, conversation_snapshot.cpp:425,
  expert_source.cpp:3644/3729), `host_epoch_ensure` is honestly labelled test-only, and the SIGUSR1 note is now the
  truthful "no stdio lock, no allocation, whole lines" rather than "async-signal-safe end to end". The only claim I
  could not confirm is the one behind finding 1 ("the caller reruns", "a remap mid-serve costs one failed window").
