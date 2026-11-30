# FIX-REPORT — review #11 (FIX-FIRST 1-6 + nits 7-13) of the P125z2 host K/V gate

Findings -> what changed. Each fix is its own commit on this branch; the plan's no-GPU modules were
rebuilt at the final tree and run ONE AT A TIME: `host_gate_test` all checks passed, `host_ring_test`
all checks passed (gap-line assertions included), `device_error_test` ok; `strata` compiles and links.
This file replaces the round-#10 FIX-REPORT (its F3/F6 claims - "guards released before any sync",
"prefill covered" - were exactly review #11's F2/F1, so nit 10a resolves with it).

## FIX-FIRST

1. **Prefill host READS ungated** - FIXED (`prefill.cpp`, commit "FIX-FIRST 1"). All three host-range
   enqueues now take the state's pool gate for the enqueue only: the keep-fingerprint
   `kv_host_block_match` (`prefill.cpp:3106`, guard closes before its `cudaStreamSynchronize(m.kv_copy)`),
   the `kv_stage_blocks_from_host` KV prefetch (`:3447`, the `cudaEventRecord` behind it is
   stream-ordered, not a sync), and the per-chunk prefix `kv_stage_blocks_from_host` (`:3942`). No
   guard spans any synchronize. The REPORT writer table gained the missing prefill rows (writes included).

2. **drop_host_graphs + recapture under the reader gates** - FIXED (`verify.cpp`, commit "FIX-FIRST 2").
   `commit`, `commit_slot_prefixes`, `commit_deferred`, `pl_commit_async` take run()/prelaunch's shape:
   re-capture OUTSIDE the gates (drop's `cudaStreamSynchronize` and the recapture's upload+sync), then
   enter -> check -> launch INSIDE them, so FIX-FIRST 3's atomicity stands. `commit_slot_prefixes`'
   post-launch `cudaStreamSynchronize` left the hold too. Difference from the review's literal recipe:
   instead of refusing on a give-back that lands between the recapture and the gate entry, each entry
   RETRIES the (outside-drop, inside-launch) attempt, bounded at 3, because these entries' callers
   (`generate.cpp` 15513/22147/24499/26327/...) `die()`/`return 1` on error - the old code self-healed
   under the hold and a plain refusal would turn a one-in-a-million race into an engine exit, the churn
   FIX-FIRST 4/6 exist to forbid. After 3 consecutive losses it surfaces the usual
   "re-registered since capture" error. No guard spans a sync on any path.

3. **Session capture stamped AFTER the body, ungated** - FIXED (`session.cpp`, commit "FIX-FIRST 3").
   `session_capture` and `session_capture_token` enter `SessionHostReadGuards` at entry and stamp
   `gr.host_epoch` / `tg.host_epoch` from the entry-time fold. Under the read hold the epoch cannot
   move between the per-layer base reads and the stamp, and a give-back's exclusive - and its
   `cudaDeviceSynchronize`, which could formerly hit a mid-serve capture and invalidate it - waits for
   the capture. The hold spans no synchronize: capture RECORDS only (a sync in a capture is illegal)
   and `cudaGraphInstantiate` waits on no stream - unlike the verify recaptures from finding 2.

4. **Reader-hold list overflow wedged** - FIXED (`host_gate.hpp`, commit "FIX-FIRST 4 + 5"). The list is
   uncapped: the first 8 slots stay in the guard-free zero-init TLS POD (hot path unchanged - re-bench
   ~26-27 ns enter+exit, `scratch/gate_bench` re-run), gates past them grow a per-thread malloc'd tail
   (once, geometric, never freed - a few KB away from the hot path, not per event). The tail malloc
   failing ABORTS LOUDLY instead of entering unrecorded: an unrecorded gate is precisely the wedge, so
   overflow is made fatal, not silent - the review's "loud rather than silent" corner, with the
   "size from the widest real hold" corner answered by making the size unbounded instead of guessed.
   `host_gate_test.many_gates_test()` holds 40 gates, hand-sets gate 39's exclusive bit and requires
   the nested enter to return (the review's `rv_nest9` probe, as a permanent deterministic test;
   a capped list times this out).

5. **bound-fail per token per layer** - FIXED (`host_gate.hpp` + `layer.cpp`, same commit).
   `HostGate::bound_fail_epoch` + CAS latches one ring event per pool per epoch; a bump re-arms it, so
   the first failure of every epoch is recorded and a still-suppressed writer afterwards costs one
   relaxed load + one compare (no clock, no thread-id hash, no RMW). The degraded run keeps its
   reserve/pin/unpin history. REPORT open question 3 updated (one line = one latched epoch).

6. **Failed gr re-capture ended the engine** - FIXED (`generate.cpp`, commit "FIX-FIRST 6").
   `graphs_stale` re-captures at the current bases, retries once after 20 ms, and on the second failure
   prints and returns "serving on the token graph" - `session_run_token` never touches `gr`, and the
   next token re-captures on sight (uncaptured `gr` is no longer treated as current). The caller's
   exit stays reachable only when layer graphs AND the token graph are both down - which is
   unrecoverable rather than churn, and is what `token_graphs_stale` already assumed.

## Nits

7. **256-state caps in session.cpp** - FIXED (commit "nit 7"). `session_host_epoch` streams the fold
   with `qsa_host_epoch_fold_step` (the array fold's own formula, exposed in `layer.hpp`);
   `SessionHostReadGuards` uses vectors sized from the states, like `HostGateSet`'s round-#10 fix.
   Self-caught fixup committed: the guard's fold initially seeded from the member's 0 instead of the
   fold's constant 1, which would have made every graph permanently stale - the commit says so plainly.

8. **Dead helpers / header-described mechanism** - FIXED (commit "nit 8").
   `qsa_host_gate_enter`/`qsa_host_gate_leave`/`qsa_host_backed_now_cells` deleted (zero call sites,
   re-verified by grep). `host_graph_stale` is now the literal comparison at every production entry
   (`Verifier::host_epoch_stale`, `MtpDrafter::host_graphs_stale`, all seven session checks, both
   generate.cpp checks), so the header's claim matches what runs. `host_epoch_ensure` stays test-only:
   production stamps the fold directly rather than via an ensure-decision helper, and saying so beats
   pretending - the pure comparison the entries share IS `host_graph_stale`.

9. **host_epoch_now allocated per call** - PARTLY FIXED (commit "nit 9"). The per-call vector became a
   reused `mutable` scratch member (clear, capacity survives): zero mallocs per window after warm-up,
   and OFF nothing is ever pushed. The sticky `any_elastic_` flag was NOT added, deliberately: elastic
   pools are created MID-SERVE (`layer.cpp:823` in `host_pool_make`, at slot fit) and shared-state
   copies inherit the gate pointer without a new pool - a once-set flag can go stale and miss a bump,
   the exact silent-mistake class this card is meant to close. The remaining OFF-path cost is one
   null check per streamed state, per stale check. `host_gates_solo`/`host_gates_rows` keep their
   by-value `HostGateSet` vector: its value semantics are the FIX-FIRST 3 hold itself.

10. **Report/doc accuracy** - FIXED (commit "nits 10+11+12", plus this file for 10a). (a) the false
    F3/F6 claims were in the round-#10 FIX-REPORT, which this file replaces with the true narrative.
    (b) the writer table now lists the prefill appends AND the three new gated reads, with re-verified
    file:line. (c) `host_ring.hpp`'s dump comment (and the SIGUSR1 handler's "write(2) only") now say
    "no stdio lock, no allocation, whole lines", noting `snprintf` is not on the POSIX
    async-signal-safe list and only the `write(2)` is. (d) the ring test now ASSERTS the gap line (see
    12) and the REPORT says 2xN+17, the number the test records. (e) `session.hpp` names
    `session_host_epoch(s)`.

11. **host_ring_test linked nothing** - FIXED (same commit): `target_link_libraries(host_ring_test
    PRIVATE Threads::Threads)`, like `host_gate_test`.

12. **Test coverage** - PARTLY DONE (same commit). Added: the many-gates / overflow case in
    `host_gate_test` (which is finding 4's probe), and the dump gap-line capture in `host_ring_test`
    (pipe over fd 2, slot parked at `kWriting`, exactly N whole lines asserted). NOT done, and why:
    `SessionHostReadGuards` is file-local in `session.cpp` (no header to include) and
    `Verifier::HostGateSet` is a PRIVATE member of `Verifier` - testing them directly means exporting
    new API or befriending the test, which trades a correctness win for surface; their dedup/enter
    logic runs on `host_gate_enter/leave`, which `host_gate_test` now covers at the primitive level up
    to 40 simultaneous gates. A concurrent ring-writer stress would assert a probabilistic property the
    seq-publish protocol makes deterministic (the stable-read path is asserted by the kWriting park);
    skipped rather than shipped flaky.

13. **Accepted/documented items** - NO CHANGE (agreed with the review): the expert-complement gate
    stays open with its honest comment and REPORT row; the `SAGUARO_VERIFY_ASYNC_LAUNCH` submit
    residual stays documented (REPORT open question 1); the SIGUSR1 install note stays; `bound-fail`
    stays a failure signal (with the F5 latch sentence added).

## Notes for the manager

- Beyond the review's list, one self-inflicted bug was found and fixed on self-review: nit 7's
  `SessionHostReadGuards` fold initially seeded from 0 instead of the fold's constant 1, which would
  have made every session graph permanently stale. Committed separately (commit "nit 7 fixup").
- Residuals now written into REPORT open questions 2/3: verify/MTP recaptures are still ungated (a
  give-back device sync landing mid-verify-capture fails the capture -> refused window, never a
  replay onto a dead base); 3 consecutive commit-entry losses still end the request; the
  `session_loop` `!overlap` per-layer sync stays under the hold as disclosed (benchmark arm;
  releasing mid-token would break the invariant that no bump can land between the entry check and
  the last layer's launch).
- No GPU was used. Modules rebuilt at the final tree and run one at a time: host_gate_test PASS,
  host_ring_test PASS, device_error_test ok.
