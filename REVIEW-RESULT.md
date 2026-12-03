# Review result (round 2) - X8 GLM idle-link expert prefetch (SAGUARO_GLM_IDLE_PREFETCH)

`git diff c13dfb56108862064c95b5e97d7993a464574da8..HEAD` (48deab622..8ae837018, the four steps + round-1
review 2958deaed + fixes ad05e1536/17f9c24d9/c1720c5aa/9f74d786c/9d907b1e4 + FIX-REPORT) vs
PLAN-x8-glm-prefetch.md / REPORT-x8-glm-prefetch.md.

## MERGE-WITH-NITS

All five round-1 findings are verifiably fixed (re-checked independently below, not taken on the
FIX-REPORT's word); the OFF path is byte-identical; answers are exact-by-construction ON; locks,
threads and stdout are clean; the CPU tests reproduce. What remains is two LOW/nit behavioural
asymmetries that only bite under degenerate or WARM settings, for the manager's sweep - none blocks a
default-OFF merge. The GPU list below stays the acceptance gate.

## Findings by severity

1. **LOW (ON mode, degenerate settings) - the two arms disagree on what burst <= 0 means, on the
   ONE bucket they share.** The boundary arm clamps unconditionally -
   `credit = min(pf_burst, credit + dt*rate)` (src/core/glm_fast_path.cu:6461-6462) - so
   `SAGUARO_GLM_CONV_PREFETCH_BURST=0` means "boundary preload off"; the idle arm's
   `live_pf_credit` treats `burst <= 0` as **no cap** (include/maya/core/glm_live_pf.hpp:57-63, and
   the test pins it: tests/glm_live_pf_test.cpp:31). With burst 0 inherited (glm_fast_path.cu:6574-
   6575 chains the CONV default) the idle arm still hands (rate-limited, capped only by `_MAX` per
   look) and each boundary's clamp then wipes the credit it banked - inconsistent, not unsafe. Same
   family as REPORT open q2 (the shared bucket is the one coupling). Card sweep row: the off-sentinel
   env values (RATE/BURST 0); or align the idle arm to clamp when CONV's burst is 0.
2. **NIT - the idle pass ignores the CONV_SHADOW_WARM window**: the boundary arm returns while a WARM
   config has no window open (`warm && !warm_on_`, src/core/glm_fast_path.cu:6434-6435), the idle arm
   has no such gate (6567-6571) and marks `g_warm_in` whenever `conv_warm_on()` (6636-6640) - so in a
   `CONV_SHADOW_WARM` config experts move between events (WARM's "released - the live rules alone
   until the next event" intent is diluted; the window's in-window counters then credit them).
   Answers untouched (free-slot + landing rules unchanged); `CONV_SHADOW_WARM` defaults off.
   The idle pass also never sets `g_warm_landed` on an empty scan (the boundary does, 6484) -
   harmless (the next boundary sets it), noted for completeness.
3. **NIT (consistency)**: `pass_last` is a function-local `static [64]` (6584) while every other
   per-device idle/bucket state sits at file scope (177-180) - fine (only the card's service thread
   touches its element) but the split placement invites a future mistake; and the ignored return
   values of `cudaMemcpyAsync`/`cudaStreamCreateWithPriority`/`cudaEventRecord` (6603, 6643-6646)
   mirror the boundary arm exactly (6463, 6422-6425, 6524-6527) - house pattern, not a new delta.
   The idle arm's lack of the boundary's `cudaStreamQuery(F->copy)` gate (6466 vs 6603) is the
   REPORT's stated design (the pass exists to ride the link while the card computes; rate/burst are
   the brake) - unchanged here, one of the card rows.

## Round-1 findings -> verified fixed

* **F1 (HIGH, the ON-mode read abort) - FIXED, re-derived, not trusted.** `lend_slots` sets
  `bg_hold = true` under F->mu (src/core/glm_prefill.cu:1886-1889), the abort path (1896-1899) and
  the success path (2061-2064) clear it under the same lock. Every idle push happens inside the one
  F->mu critical section that starts at the `bg_hold` check (src/core/glm_fast_path.cu:6569) and
  ends after `F->bg.push_back` (6647), so the ON-store either loses (the pass finished first and its
  moves ride `g_conv_pf_stream`, which `conv_preload_sync` now syncs with `idle_pf_on()` too -
  glm_fast_path.cu:281-288, stream set by the idle arm alone at 6604) or wins (the pass' entry check
  returns). The happens-before for the lend thread's unlocked read of `g_conv_pf_stream` at 285 is
  the very F->mu acquire at glm_prefill.cu:1887 (any stream write either precedes it - visible - or
  would come from a pass that then sees the hold), so the sync cannot miss an armed stream.
  Exposure 2: `conv_reading_set` now fires for `conv.on` (src/program/generate.cpp:2848-2853,
  3497-3499) - I confirmed `conv.on` is `CONV_EXPERTS` and `uni`/`shadow` each require it
  (generate.cpp:715, 732-733), so shadow/uni stores are unchanged and the allocation target now
  publishes reads; the engine's other readers of `g_conv_reading` are shadow_token
  (glm_fast_path.cu:4771, only called under `conv.shadow`, generate.cpp:3008), conv_preload_into's
  read_off (6403-6404) and conv_preload_locked's gate (6449) - both behind `conv_target_set()`
  (=union||shadow, 4723), which stays false for an allocation target: nothing else can observe the
  new stores with the switch off.
* **F2 (bg_hold race) - FIXED**: `std::atomic<bool>` (src/core/glm_fast_state.hpp:773-776), all
  writes under F->mu, all seven readers already read it under F->mu (glm_fast_path.cu:2884, 6396,
  6433, 6569, 6981, 7204, 7245; 7206 sits in the boundary's lock too).
* **F3 (per-move in-flight cap) - FIXED**: the hands loop breaks on
  `F->bg.size() >= inflight` before every move (6628-6629), mirroring the boundary's 6487.
* **F4 (deep-idle pass) - FIXED (decided)**: gate `idle >= 1 && idle < 3` (5641); phase 3's
  work-free ~10 wakeups/s stay work-free, phases 1-2 (the between-turns window) keep the pass -
  REPORT open q3 decided, the SETTINGS row says it (docs/SETTINGS.md:148).
* **Nits 5+6 - FIXED**: the fast_setup fprintf continuation lines are byte-identical to base again
  (no hunk touches 1115-1121 in the range diff); glm_live_pf.hpp's kick comment now states the
  boundary arm computes its kick inline and names the parameter's purpose (50-53), and the stale
  defaults line reads the real 275 / 32 / 8 with the CONV_PREFETCH chain (22-24).

## Checked and clean (with evidence)

* **OFF byte-identical**: the only new statements on always-on paths are two env-cached bool tests -
  the poll branch (src/core/glm_fast_path.cu:5641, short-circuits, no lock) and conv_preload_sync's
  `|| idle_pf_on()` (285) - plus the brief F->mu scopes around `bg_hold` stores (a bool store's
  lock, no CUDA-order/print/alloc change: the lend sequence is statement-for-statement the old one),
  and `conv_reading_set` stores into a counter no engine path reads outside `conv_target_set()`/
  `conv.shadow` (above). The bucket/stream statics moved to file scope (177-180) are re-bound by
  references (6450-6454) - same objects, same zero-init, body untouched. Both switches off keep
  `g_conv_pf_stream` null (only 6464/6604 set it).
* **Locks/threads**: no nested acquire anywhere - the poll branch holds nothing before 5642 (the
  route lock at 5703 is the sibling branch); `idle_preload_locked` calls nothing that takes F->mu;
  `lend_slots`' new acquires are at call sites that hold no lock (prefill_lend from prefill_begin
  src/core/glm_prefill.cu:4584/1764, vision_lend from src/program/generate.cpp:5132, pool_give from
  src/core/glm_multi.cu:625 -> :538 - and lend_slots already took F->mu at 1904 before this change,
  so no new lock order; fast_boundary's processed-wait (6760) precedes its F->mu (6762), and no
  thread holds F->mu across a wait - the idle pass enqueues only, never syncs.
* **Answers exact ON**: hands take only `kFree` slots inside `min(n_main, el_live)` (6612-6614), the
  boundary arm's own selector (6498-6503); `kLanding` is neither `kFree` nor `kResident`, so the
  spare filler (6996), the boundary picker (6501/6505), the refill (7259) and `conv_preload_into`
  (6402) skip it; lending's slots are `s >= n_main` (glm_prefill.cu:1870-1872) or the elastic top
  above the floor (glm_multi.cu:504/536) - disjoint. RAM source pinned `kRPin` is skipped by
  ram_victim (6882) and lend's park victim scan (glm_prefill.cu:1959) and released only by the
  landing (7162-7166/7174-7177) incl. the duplicate rule that frees the later copy (7152-7167); no
  table edit before landing; `BgMove{il, vslot, key, rclass, rslot, up, ev, pf}` matches the field
  order (glm_fast_state.hpp:766-771); a step-5-retired idle move lands exactly like the boundary's.
  A re-check before each hand (6634-6635) makes a state that moved after the scan miss a hand, never
  a wrong copy. The device only ever writes kLanding bytes itself (the route's promo writes target
  `kSpare` slots, answered at 5767-5777).
* **Bucket**: both arms touch `pf_credit`/`pf_last` only under F->mu; idle's dt-steal from the
  boundary is the documented coupling (REPORT open q2); kick default 0, engine passes none (the
  boundary computes its mode-2 kick inline, 6461).
* **stdout/counters**: one `fprintf(stderr, ...)` per line (start line 1124-1127 beside its stderr
  siblings; the `_LOG` line 6654-6658 casts its `%llu`s); `g_idle_pf[0..3]` = passes (throttled
  looks), copies, bytes, dry-bucket looks, and the moves additionally ride `g_conv_pf[0]`/`_dev`
  (6648-6649) with `pf=true` so step 5's `g_conv_pf[2]/[3]` (7181-7184) and the existing
  `glm conv: rN end: preload` line count them.
* **Generated file rule**: `git diff c13dfb5..HEAD -- serve/ tools/ engines/ src/metal/` is empty -
  `serve/qfn_engine.py` untouched, no `serve/server.py` change, so no extraction owed and nothing
  hand-edited; Metal has no FastState and is untouched.
* **Tests exercise the change (the CPU-testable half)**: the engine calls the two pinned rules
  verbatim (`live_pf_credit` 6597, `live_pf_plan` 6626); the module covers bucket edges (dt/rate/
  burst/kick/clamp/dt-0/rate-0/burst-0) and hand rules (order level-down ties layer-then-expert,
  repeatability, per-pass and per-layer caps, slot-list order/exhaustion, out-replaced,
  no-candidate/level-0/out-of-table cases). Registration is the house shape (CMakeLists.txt:525-533
  EXCLUDE_FROM_ALL + maya_warnings + add_test, beside idle_gate_test). The engine body itself has
  no automated coverage here (a CUDA TU - the manager's builds and card rows cover it); the
  verbatim-extraction harness lived in scratch/ and is not reproducible from the tree.
* **Docs match code**: docs/SETTINGS.md:148 + the CHANGELOG 1.2.9-draft bullet state the defaults
  verified at 6572-6582 (rate/burst chain CONV's 275/32, MAX 8, LAYER 2, MS 10, LOG 512), the
  free-slot/no-table-edit/no-read-beside rules, the deep-idle exclusion, and where the counters are.
* **HIP / Pascal**: host-only; every cuda* call the new code makes was already in this TU and
  mapped (check_hip_compat exit 0); the GLM engine is not in the 167-source Pascal-tier set
  (check_pre75 exit 0) - the P40/sm_61 rule lands on the other engines, which this diff does not
  touch; no device code changed, no inline PTX.
* **Paths/secrets**: nothing outside the repo in the diff, no URLs/keys; test/build output stayed
  under ./scratch/.

## What I ran (CPU only, one at a time; no GPU touched - no CUDA/HIP binary, no engine, no nvidia-smi)

* `g++ -std=c++20 -Wall -Wextra -Iinclude tests/glm_live_pf_test.cpp` -> clean -> `OK` (exit 0)
* CPU-only `cmake -S . -B scratch/build-review -DMAYA_BUILD_TESTS=ON` -> exit 0;
  `cmake --build scratch/build-review --target glm_live_pf_test` -> clean;
  `ctest -R ^glm_live_pf_test$` -> 1/1 Passed
* `tools/check_hip_compat.py` -> exit 0 (pre-existing SyntaxWarning only)
* `tools/check_pre75.py` -> exit 0 (167 Pascal-tier sources, GLM not among them)
* `tools/test_settings_doc.py` -> 5 OK

## Left to the manager (GPU - I did not run these)

Unchanged from the report + FIX-REPORT, i.e. the round-1 list plus the acceptance rows:

1. CUDA builds (sm_75 stack; GLM's minimum is sm_75, so no GLM binary on P40/sm_61 - the sm_61
   builds of the other engines are untouched by a host-only diff) + full ctest incl.
   glm_live_pf_test on the card box; HIP build (the new atomic + same calls compile into the TU).
2. 4x T4 A/B in the live shadow config (CONV_EXPERTS=1 CONV_SHADOW=1 CONV_PREFETCH=1) with
   IDLE_PREFETCH=0/1: solo, 2-chat turn gaps (the window this closes), long-read-beside; the
   bit-identical-answers gate on/off; counters (start line, `glm idle prefetch` rows,
   `glm conv: ... end: preload` deltas, vram_hits); `SAGUARO_GLM_BOUNDARY_TIMING=1` burst rows;
   decode-beside-idle-pass tok/s.
3. F1 acceptance: a read admitted a few ms into a freshly re-published target's stream (IDLE=1),
   and the same with CONV_PREFETCH=0 (the conv_preload_sync path) - no "glm lending: tier moves
   were not retired", no failed reads; an elastic give (pool_give) landing during an idle pass.
4. Exposure-2 row: CONV_EXPERTS=1 CONV_SHADOW=0 IDLE=1 - passes counter flat during a long read,
   reads succeed. F4 row: quiet past SERVICE_DEEP_S - passes counter flat, idle CPU at the #685
   baseline, first resumed turn prefetched in phases 1-2. (Optional F3 row: small
   CONV_PREFETCH_INFLIGHT beside an idle burst - no cap overshoot by a pass's hands.)
5. New sweep rows from this round: finding 1 (the RATE/BURST 0 off-sentinels on the shared bucket)
   and finding 2 (a CONV_SHADOW_WARM config with IDLE=1 - is moving between events wanted?);
   plus the standing break-even rule -> logs/strata/FUTURE-IMPROVEMENTS.md "may win on other
   cards" (the manager's tree, not in this worktree).
