# REVIEW-RESULT — P125z2 QFN host K/V gate + bound + ring (diff 1eae9403..13eab319)

FIX-FIRST

Reviewed `git diff 1eae94030b4ee741c0bf8e3e50a00082cb1dca85..HEAD` (18 files, +979/−45) against
PLAN-p125z2-qfn-host-kv-race.md / REPORT-p125z2-qfn-host-kv-race.md. No code was edited. Plan tests
were rebuilt (`ninja -C scratch/b-p125z2 host_ring_test host_gate_test device_error_test`, no work to do)
and run one at a time: `host_ring_test` all checks passed, `host_gate_test` all checks passed,
`device_error_test` ok.

## High

1. **HEAD does not build: two required files are not committed.**
   `engines/qfn/include/strata/core/host_ring.hpp` and `engines/qfn/tests/core/host_gate_test.cpp`
   exist only as untracked files (`git show HEAD:...` → "exists on disk, but not in HEAD";
   `git check-ignore` says they are not ignored — they were simply never `git add`ed).
   Committed code includes/references them: device_error.hpp:19, layer.cpp:6, expert_source.cpp:6,
   generate.cpp:36, host_ring_test.cpp:5, CMakeLists.txt:703–711 (the `host_gate_test` target names the
   missing source). A clean checkout of HEAD fails to configure and compile. The WIP checkpoint
   f1823d169 and the report commit 13eab3196 both missed them. Fix: commit both files (content verified
   good — ring passes its test, gate test passes).

2. **Nested reader entry on one gate deadlocks against a give-back** — the plan's own "no nested
   acquire of a non-reentrant lock" rule is broken on the decode path. `qsa_layer` takes
   `HostGateGuard host_guard(st.host_gate)` at layer.cpp:3302 and holds it to the end of the function
   body (return at layer.cpp:3407), which includes the `qsa_kv_resolve` call at layer.cpp:3359 — whose
   own guard (layer.cpp:3098) re-enters the SAME gate. `host_gate_enter` (host_gate.hpp:69–79) spins
   while the exclusive bit is set; `host_gate_lock` (host_gate.hpp:88–101) drains the reader count.
   If a give-back takes exclusive between the outer and inner entries, the thread spins forever in the
   inner enter while the holder waits for the outer count, and since `qsa_host_grow` holds `g_host_mu`
   (layer.cpp:1117) while spinning (layer.cpp:1132), every later grow/trim blocks too — engine wedge.
   `host_gate_test` never nests an enter, so it cannot see this. Fix: thread-local re-entrancy depth in
   the reader side, or call the resolve outside the outer guard.

3. **The stale-epoch check runs OUTSIDE the gate — the replay race the card targets is still open.**
   The ordering that makes the gate close the race is enter→check→launch (and `qsa_host_gate_enter`
   returns the epoch as of entry for exactly this, layer.hpp:359–363 — nothing uses it). Instead:
   the session graph replays — the hot serve decode path — check `session_host_epoch` and then
   `cudaGraphLaunch` without ever entering a pool gate (session.cpp:539/545–552, 558/571–581, 635, 648,
   693, 864, 1203); a give-back that completes between check and launch leaves a queued graph with dead
   bases and its device sync drained nothing. Same check-then-enter pattern, narrower window, in the
   gated sites: verify.cpp:3078 vs enter :3091, :3126 vs :3177, :3686 vs :3712, :5229 vs :5239,
   :4266, :4409, :4470, :4622; mtp.cpp:1688 (stage) vs the guards at :1745/:1819/:1862. Move the epoch
   comparison inside the gate at every replay entry (and add the missing gate at the session entries).

4. **A TokenGraph stale refusal is an engine exit, not a failed request.** `session_run_token` refuses
   when `tg.host_epoch` moved (session.cpp:1203); the decode loop prints and `return 1`
   (generate.cpp:25556–25559) → the process exits and the server restarts it. Unlike `gr`, the tgraph is
   captured once (generate.cpp:8617) and the re-capture lambda (generate.cpp:8100–8109) covers only
   `SessionGraphs`. Prefix-mode grows bump whenever the alias moves (layer.cpp:1155 `alias_moved`) and
   trims always bump (layer.cpp:1272, :1294) — with the token graph on by default (generate.cpp:8615),
   an ordinary grow/trim during a served conversation kills the engine at the next decode token. The
   report's open question 2 ("a failed request instead of a fault") understates this; wire
   `session_capture_token` re-capture (or a `session_loop` fallback) into the same lambda before the
   churn test runs.

## Medium

5. **The expert give-way (report candidate #5) is wired to a gate nobody takes.** `relieve_ram_floor`
   and `re_register_prefix` lock `complement_gate_` around `cudaHostUnregister`/`cudaHostRegister`
   (expert_source.cpp:3644–3647, :3718–3724), but no launch site ever enters it as a reader (only those
   two functions touch `complement_gate_`; expert_source.hpp:1238), so the comment "kernels launch under
   the reader gate" (:3643) is false, and the plan's "THEN synchronize every stream that may hold
   queued work on that range" is not done there either. Protection remains the pre-existing park_tick
   idle-gate invariant (expert_source.cpp:3628–3634). Either gate the complement launches and sync under
   the hold, or say plainly that this candidate stays open — the REPORT writer table omits the site.

6. **Guards held across synchronize, against the plan rule** ("NOT a lock held across a synchronize"):
   `qsa_rope_move` holds the guard (layer.cpp:2595) across `cudaStreamSynchronize(cs)` at layer.cpp:2608
   (scope ends at the loop's `}`, :2609) — normal path, once per state per pass; and prefill.cpp:3960's
   guard spans the opt-in debug syncs at prefill.cpp:4054, :4099, :4131 plus file I/O and a mutex wait
   (:4132–4145). No hard deadlock (queued work completes without the spinning exclusive holder), but
   each stalls give-backs for the sync's duration. Close both scopes after the enqueue.

7. **SIGUSR1 handler is not async-signal-safe end-to-end.** `host_ring::dump` finishes with
   `std::fflush(stderr)` (host_ring.hpp:170) and formats with `snprintf` (:111–123) — called from the
   handler at generate.cpp:2836–2838 whose comment claims "write(2) only". If the handler interrupts a
   thread inside `fprintf(stderr,...)` holding the FILE lock, the `fflush` deadlocks and the engine
   hangs instead of "keeps running". Drop the `fflush` (raw `write(2)`s need none); the FATAL call site
   (device_error.hpp:68–69) runs in normal context and is fine. Per-line single `write(2)`s of ≤320 B
   otherwise keep stdout/stderr lines unteared.

8. **Silent truncation in `Verifier::HostGateSet`** (verify.hpp:466–472): `add()` drops states past
   256 while `host_epoch_now` folds up to 512 (verify.cpp:2969–2970) and `session_host_epoch` caps at 256
   (session.cpp:442–445). A rows×states layout over 256 gets epoch-checked but not gated — the "silent
   mistake" the gate header itself warns about. Assert or size the array from geometry.

9. **Bound-fail trades a fault for a permanently missing host row.** Suppression is per plan, but note
   the consequence: if a writer outruns `backed` (grow lag, refused grow at layer.cpp:1150–1161), the row
   never reaches the host copy and a later resolve reads stale bytes — a wrong-answer mode visible only
   as ring events. Manager runs should treat ANY `bound-fail` line in a SIGUSR1 dump as a failure signal.
   (The per-token cost itself is fine: one relaxed load, layer.hpp:370–379.)

## Low / nits

10. REPORT accuracy (each verified): the "kv_unstage_to_host — layer.cpp, function entry" row is wrong —
    no guard exists at function entry anywhere (kv_stream.cu:320 is raw; the only call site is covered by
    the prefill.cpp:3960 guard, and it is the HIP-only DMA path); the conversation_snapshot.cpp:417 row
    says it drives `kv_unstage_to_host` — the guarded call is `kv_ring_restore` (:425–428);
    `qsa_host_write_covers` in `qsa_layer` is layer.cpp:3303, not :3337; the replay-entry line list
    (session.cpp 545/552/580/604/648/671/884/1213) is actually 539/558/635/648/693/864/1203 (7 checks,
    `session_replay_stages_per_layer` has none); "a successful replay re-stamps" — no re-stamp exists in
    session.cpp. The measured 22.70 ns vs 29.26 ns matches scratch/gate_bench_results.txt (report quotes
    22.3–22.7/28.0–28.2 — run variance).
11. `graphs_stale()` (session.cpp:766–768) is dead: not declared in session.hpp, no caller (entries
    duplicate the condition inline; generate.cpp uses its own local lambda, :8100).
12. `MtpDrafter::chain_launch` (mtp.cpp:1977–2013) launches round+step graphs with no `host_graphs_stale`
    check and no `host_backed_grow` (guards only the enqueue); it relies on the previous round's
    `p + a + max_t_ + 2` slack (:1689). A stale-check like the `draft` loop's mid-round `break` (:1893)
    belongs here too.
13. `host_ring::dump` ignores its `FILE* out` and always writes fd 2 (host_ring.hpp:148–149,164) —
    surprising at the device_error.hpp call site; and `buf[320]` can truncate a long `what` line
    mid-line (:159–162).
14. `Verifier`'s manual `gates.enter()/leave()` pairs (verify.cpp:3091/3196, :3712/3714, :5237/5239 …)
    leak reader counts if anything between them throws (emplace/string); an RAII wrapper would match
    `HostGateGuard`.
15. `host_gate_test`'s overlap oracle uses relaxed flags around the exclusive section (:39–51) — sound
    on x86-TSO, unreliable elsewhere; it also has no nested-entry case, which is how finding 2 got past
    "15 consecutive runs".
16. The new SIGUSR1 default (dump + continue) replaces the process-terminating default for that signal
    (generate.cpp:2862) — intended, but external supervisors that ping with SIGUSR1 no longer see the
    engine die.

## Verified good

- Gate core correct for single entry: exclusive bit + reader CAS protocol, drain, epoch bumped under the
  hold before the bit clears (host_gate.hpp:69–101); exclusive-before-sync order at every real give site
  (layer.cpp:1132→1135, :1259→1265, :1270→1289 region), backed published with release after the
  registrations are in place (layer.cpp:1154, :1217 pieces, :1272, :1294).
- Feature-OFF (pinned-whole, `host_gate == nullptr`) paths stay byte-identical: `host_covers` true ⇒
  same launch args (layer.cpp:3312/3323, prefill.cpp:3957–3985/3968), `hlim == lim` (layer.cpp:2592),
  fold constant ⇒ all stale-checks inert (session.cpp:441–447), guards null-no-ops. `SAGUARO_DEBUG_VA`
  lines unchanged; the ring prints at exactly the FATAL exit (device_error.hpp:66–69) and SIGUSR1
  (generate.cpp:2856–2862) — a no-fault run prints nothing new; ring is static, allocation-free,
  seq-published with gap lines on wrap, and its test exercises wrap/order/dup-read.
- Part 2 bound is checked and the window refused (not faulted) at the verify/mtp sites
  (verify.cpp:3079, :3127, :4117; mtp.cpp:1656–1666) with grow-first, and grow takes the same exclusive
  path (layer.cpp:1132) — no exclusive-inside-reader there (checks precede all `gates.enter()`).
- Generated-file rule: neither serve/qfn_engine.py nor serve/server.py nor
  tools/saguaro/extract_qfn_engine.py appears in the range; no HIP mapping needed or added
  (strata_hip.h untouched; cudaHostRegister/Unregister/GraphExecDestroy already mapped,
  strata_hip.h:128/129/151); gate+ring are pure C++. No paths outside the repo, no secrets in the diff;
  scratch bench artifacts untracked as the report says.
- The three plan-named no-GPU tests build and pass at this tree (which contains the untracked files —
  see finding 1 for why HEAD alone would not).
