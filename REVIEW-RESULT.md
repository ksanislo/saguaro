# REVIEW-RESULT — P125z2 QFN host K/V gate + bound + ring (diff 1eae9403..5f7eb83f, review #13)

MERGE-WITH-NITS

Reviewed `git diff 1eae94030b4ee741c0bf8e3e50a00082cb1dca85..HEAD` (22 files, +2652/-155) against
PLAN-p125z2-qfn-host-kv-race.md / REPORT-p125z2-qfn-host-kv-race.md and FIX-REPORT.md. No code was edited.
The three plan-named no-GPU modules were run at this tree **one at a time** (`scratch/b-p125z2`,
`ninja -n host_gate_test host_ring_test device_error_test` → "no work to do", i.e. the binaries are HEAD):
`host_gate_test` all checks passed, `host_ring_test` all checks passed, `device_error_test` ok.
Review #12's F1/F2/F3 and nits 4-9 all landed where FIX-REPORT says; what follows is what that pass
left open. No High finding this round.

## Medium

1. **Review #12 F3's re-arm is race-free on the prefix path only — the pieces-grow publish decides it
   outside the gate.** The latch fix works where the publish runs under the exclusive hold
   (`qsa_host_grow` prefix: lock layer.cpp:1142 → publish/unlock layer.cpp:1166-1168), but the pieces
   branch publishes WITHOUT it: `host_backed_publish` at layer.cpp:1234 stores the widened `backed`
   and reads `bound_fail_epoch` unsynchronised, taking the exclusive hold only afterwards (1235-1237).
   Interleave with a failing check on a serve thread (reader, inside its gate): it loads the old
   `backed` at layer.cpp:1115, the grow stores the new extent and loads `bound_fail_epoch` — still
   `kNoBoundFail` (host_gate.hpp:227-230) — the reader's latch CAS then lands at layer.cpp:1118 for the
   epoch that has just widened. Result: no bump, `bound_fail_epoch == epoch` stays set, and the graph
   captured at that fold keeps `host_covers == false` (layer.cpp:3327 → 3337-3348) — exactly the
   suppressed-write-baked-into-the-graph state F3 was written to end, until some later widen
   re-evaluates the latch at layer.cpp:1234 (the next pieces grow does; a run that has reached its
   target does not). Same-class reachability: the un-gated `qsa_host_write_covers` calls at
   verify.cpp:3132 / verify.cpp:3150 and mtp.cpp:1658-1662 can land their latch across the same store.
   Fix is the lock the branch already takes: hoist `host_gate_lock` above the publish at layer.cpp:1234
   (no device sync under it, as it is today) so the widen-and-latch decision runs with the readers
   drained. A test like `latch_rearm_test` (host_gate_test.cpp:212-247) with the publish on one thread
   and the failing check on another fails the current build deterministically enough to pin it.
2. **A refused grow still ends the engine at the window/round sites — the serve-on framing of REPORT
   open questions 3/6 does not hold there.** The decode/prefill writers degrade a short registration
   to a suppressed write plus one ring line (layer.cpp:3327, prefill.cpp:3980), which is what
   open question 3 describes ("a later resolve reads stale bytes, visible only as a `bound-fail`
   line", open question 6 expects "clean growth/trim rounds with the ring as the audit trail" under
   `SAGUARO_KV_HOST_MIB` pressure). But a grow that FAILS (the `capped` path, or the driver refusing
   RAM) is a hard refusal at the four launch sites that grow first: `host_grow_solo`
   (verify.cpp:3125-3139) and `host_grow_rows` (verify.cpp:3141-3158) fail `Verifier::run` /
   `prelaunch` / `stage_batch`, and `host_backed_grow` (mtp.cpp:1655-1665) fails `stage_round`
   (mtp.cpp:1737) — and those callers die on error (generate.cpp ~22142/~24471/~26292;
   FIX-REPORT itself: "A real launch error still dies"). Only the chain path grew a serve-through
   refusal (`chain_refused`, mtp.cpp:2039/2078, handled at generate.cpp:24131-24165). So a
   capped/refused-grow stretch serves until the first window or drafter round overruns `backed`,
   then exits and restarts — the same END as the pre-card RW:1 fault (so not a regression), but the
   REPORT should say so instead of implying the ring is the only consequence, or those sites should
   degrade the way the decode site does (capture the no-host-pools window/commit variant when the
   check fails, exactly as `host_covers ? &st.host : nullptr` at layer.cpp:3337-3348 does per token).

## Low / nits

3. **The run_token staleness fallback keys on the CURRENT epoch, not on why the call failed**
   (generate.cpp:25622-25633). A genuine mid-token failure — a pool/hit error after some layers have
   already run, or a doorbell timeout — that coincides with a routine bump (the give-back is free to
   bump while `session_run_token` is in its ungated doorbell phase, session.cpp:1304-1323 releases
   before it) reads as "re-registering", frees the token graph and re-runs the SAME token through
   `session_loop` on a partially advanced state: the token's rows are appended twice. Needs a real
   failure and a bump in the same window — rare, and the alternative (exit) is the old behaviour —
   but a run-token failure object saying *where* it failed (pre-launch refusal vs mid-token) would
   make the fallback exact.
4. **Elastic-ON replay now heap-allocates per token on the serve path.** `SessionHostReadGuards`
   builds two vectors per entry (session.cpp:430-447, at every token through `session_loop` /
   `session_run_token` / the five replay entries), and `host_gates_solo`/`host_gates_rows` one or two
   more per gated launch attempt (verify.cpp:3013-3018, 3039-3047). The OFF path is allocation-free
   (empty vectors never grow), and these were the accepted cost of FIX-FIRST 4 / review #11 nit 7 —
   but the report's cost section (REPORT lines 78-89) measured only the gate's ns and never mentions
   the vectors; a reused scratch (as `host_sts_` at verify.hpp:55) or one guard set held on the
   session would keep the ON hot path malloc-free too.
5. **Grow from the drafter's launch sites can device-sync the front stage while a chained window is
   in flight.** `host_graphs_current` → `host_backed_grow` → `qsa_host_grow` →
   `cudaDeviceSynchronize` now runs on the serve thread inside `stage_round` (mtp.cpp:1737) and
   `chain_launch` (mtp.cpp:2039), and the drafter's pool sits on the LAST stage's device
   (generate.cpp:6254) — with `b_done = false` at generate.cpp:24135 a front-stage window can still be
   running there, its layer doorbells CPU-served. The wait is bounded (the launch-timeout path
   releases GPU waits at ~5 s, verify.cpp:467/547), so this is a pressure-only stall of up to seconds
   rather than a wedge — but the three no-GPU modules cannot cover it. The manager's churn run should
   include `--pipeline-windows 2` + elastic + RAM pressure and watch for a multi-second grow in the
   logs. (Open question 1's un-gated helper submit, verify.cpp:3236-3248, stays documented; fine.)
6. A `bound-fail` ring event carries `end_cell` in the `size` field with `base` 0 (layer.cpp:1119-1121),
   so its dump line prints a "range" `[0x0, +N)` — harmless for the op name, but a reader matching a
   dmesg fault address against the dump must know that line names a cell, not a VA. One comment in
   host_ring.hpp:39 or recording size 0 would settle it.

## Verified good

- Review #12's fixes really landed. F1: `chain_launch` grows → drops → captures on demand → gated
  launch with bounded recapture (mtp.cpp:2039-2078), refusals served through at both callers
  (generate.cpp:24131-24146, 24165-24180); `prelaunch`/`run`/`pl_launch` follow one shape
  (`host_graphs_prepare` + `host_gated_launch`, host_gate.hpp:233-264), grow BEFORE the stale check so
  the caller's own bump cannot leave a refused graph (verify.cpp:3094-3098, 3168-3172, mtp.cpp:1737);
  a stale set re-captures OUTSIDE the gates (the `gated_launch_test` asserts the reader count is zero
  during the recapture, host_gate_test.cpp:301-303 and it passes). F2: the bound is read inside the
  guard at every writer site (layer.cpp:2615-2619, layer.cpp:3326-3327, prefill.cpp:2177-2178,
  prefill.cpp:3978-3980). F3: `host_backed_publish` + the kRearm event + latch re-arm on a widen
  (host_gate.hpp:221-231, tested at host_gate_test.cpp:212-247) — with the pieces-path hole of
  finding 1 above. Nits: the reader-side `g_host_mu` rule is written (host_gate.hpp:16-20), the fold is
  one formula from one seed with `kHostEpochFoldSeed`/`kHostEpochNone` in the header and
  `SessionHostReadGuards::epoch == session_host_epoch(s)` by construction (session.cpp:440-447 —
  cfbb7272c's class is gone), the sentinel lives in `host_graph_stale` (host_gate.hpp:266-276), the
  drafter stamp is a fold so pre-first-bump graphs are found stale (mtp.hpp:28-30), and `dump` resumes
  short writes and stops only on a dead fd (host_ring.hpp:178-187).
- The gate core is right: bit 63 acquired by CAS against a freshly-observed no-exclusive value, readers
  drained before the holder proceeds, epoch bumped under the hold before the bit clears
  (host_gate.hpp:150-213); the reader list is uncapped with a loud abort (host_gate.hpp:125-142); the
  nested and 40-gate wedge probes pass deterministically (host_gate_test.cpp:135-174). No lock
  nesting: `g_host_mu` never re-entered (`host_relief`/`host_make_room` run under it without locking
  it), `complement_gate_` unlocked at expert_source.cpp:3655 before `re_register_prefix` re-locks it at
  3652/3729, and the two give-way writers are serialised by `complement_mu_` — the comment says
  plainly this is not a fence on the expert kernels (candidate #5 stays open, as the report table says).
  No early return sits between lock and unlock on any grow/trim path (checked layer.cpp:1142-1168,
  1281-1291, 1305-1313; the `capped` branch locks and unlocks nothing).
- No guard spans a synchronize on any serving path: every prefill guard closes before its sync
  (prefill.cpp:3106-3111, 3447-3455, 3942-3946, and the chunk guard at the `FIX-FIRST 6` brace before
  the `SAGUARO_SEL_OVERLAP`/`IDX_FP16_CHECK`/`QSA_DUMP` blocks at prefill.cpp:4025); rope's guard ends
  before the per-state sync (layer.cpp:2613-2642); `kv_restore`'s before its sync (mtp.cpp:1442-1446);
  the snapshot guard wraps the enqueue only (conversation_snapshot.cpp:423-429); the verify commit
  entries re-capture outside and launch inside (verify.cpp:3760-3777, 4462-4487, 4675-4703,
  5315-5334); `session_capture` holds the gates across a body that contains no synchronize (capture
  records only) and stamps AT ENTRY (session.cpp:455-462, 1227-1235); `session_run_token` drops the
  hold right after the single enqueue (session.cpp:1296-1322). The only sync under a hold is the
  `!overlap` benchmark arm (session.cpp:1132-1133, disclosed at :942-946).
- Feature OFF is unchanged on every path I could follow: null gates make every guard a no-op and
  `qsa_host_write_covers` true (layer.cpp:1113-1114), so `&st.host`/`mirror` are passed exactly as
  before; `lim >= 1` at layer.cpp:2586/2597 makes the new `hlim > 0` conjuncts unable to skip a launch
  that used to run, and `hlim == lim` with a null gate; every fold degenerates to the constant 1 (never
  the 0 sentinel), so all eleven `host_graph_stale` sites are inert and `graphs_stale` /
  `token_graphs_stale` take their old branch; the ring records silently and prints at exactly two
  places (device_error.hpp:65-72 with the buffered header flushed first, generate.cpp:2836-2840 via
  the SIGUSR1 install at :2861-2868 — a supervisor-visible behaviour change the report notes).
- Ring: static slots, per-slot sequence publication with the retry read, gap line instead of a torn
  event, allocation-free record, whole lines through one `write(2)` per line and no FILE touched on
  POSIX (host_ring.hpp:86-193); no mutex on the record path, so the exclusive holder's records cannot
  ABBA a reader's bound-fail record. The dump's gap-line/wrap/order tests assert the printed output
  through a pipe with a slot parked at `kWriting` (host_ring_test.cpp:96-129) and pass.
- Coverage of the writer set is unchanged from review #12's verified list and re-checked: every direct
  enqueue of the elastic range sits under a guard (decode+resolve, rope, the three prefill reads, the
  two prefill writes + DMA + keep, `kv_restore`, the snapshot refresh), and every host-baking graph
  launch is enter→check→launch (seven session entries, verify run/prelaunch/pl_launch/commit x4/batch
  x2, mtp round/steps/chain). The threaded-launch residual (report open question 1) and the expert
  complement launch-side gate (candidate #5) remain the two declared open holes.
- Generated-file rule clean: `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and
  `tools/saguaro/extract_qfn_engine.py` do not appear in the range (nothing to extract), and neither
  does `strata/platform/hip_compat/strata_hip.h` — correct, since the gate and ring are pure C++
  atomics; the only new platform calls are `write(2)`/`realloc`/`_mm_pause` under existing guards
  (the `_mm_pause` in the CUDA-only block, verify.cpp:3240, matches the tree's x86 convention).
  No paths outside the repo and no secrets in the diff; the bench artifacts stay untracked.
- CMake wiring: both new tests are registered with timeouts and `Threads::Threads`
  (engines/qfn/CMakeLists.txt:702-716); the modules ran at this HEAD, one at a time, all green.
