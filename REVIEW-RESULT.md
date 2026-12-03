# Review result - X8 GLM idle-link expert prefetch (SAGUARO_GLM_IDLE_PREFETCH)

`git diff c13dfb56108862064c95b5e97d7993a464574da8..HEAD` (48deab622..c6b0e58d5) vs PLAN-x8-glm-prefetch.md / REPORT-x8-glm-prefetch.md.

## FIX-FIRST

One ON-mode race (F1) can abort a prompt read with an engine error, and it fires in exactly the
window the feature targets (a request arriving after a turn gap, while the idle pass is streaming).
Everything else checks out: the OFF path is byte-identical, the answers-exact-by-construction claims
hold, locks are clean, the CPU test really pins the new rules, and the report's runs reproduce.

## Findings by severity

1. **HIGH (ON mode, feature switch on only) - an idle hand in flight at prompt read-start aborts the
   pool lending, and the read fails with "glm lending: tier moves were not retired".**
   `lend_slots` (src/core/glm_prefill.cu:1882-1893) retires in-flight tier moves before lending:
   set `bg_hold` (1884), `conv_preload_sync()` the preload stream (1885), `cudaStreamSynchronize
   (F->copy)` + `fast_boundary` (1887), then the safety check `!F->bg.empty()` -> abort (1889-1892).
   That discipline holds only while every mover is inside `fast_boundary`, gated by `bg_hold` which
   the same thread set before its first lock. X8 adds a mover outside that discipline: the service
   thread's `idle_preload_locked` (src/core/glm_fast_path.cu:6560-6652) can push a `BgMove` (6639)
   after the 1885/1887 syncs and before the drain (7134-7194) - its event is NotReady, the move is
   kept, 1889 aborts, `prefill_lend` returns false (1764), `prefill_begin` fails the request
   (src/core/glm_prefill.cu:4570-4591). Concrete exposures:
   * `SAGUARO_GLM_IDLE_PREFETCH=1` with `SAGUARO_GLM_CONV_PREFETCH=0`: `conv_preload_sync()` is
     gated on `conv_pf_on()` (src/core/glm_fast_path.cu:281-284), so idle-arm moves are never
     synced before the drain - any read that starts while the pass streams aborts. The SETTINGS
     row offers this combination as supported ("with CONV_PREFETCH's **target** (`CONV_EXPERTS`'
     allocation or `CONV_SHADOW`'s)", docs/SETTINGS.md:148).
   * `CONV_EXPERTS` without `CONV_SHADOW`/`CONV_UNION`: `g_conv_reading` is only ever set for
     shadow/uni (src/program/generate.cpp:2848-2853, 3494-3500), and `pf_bg` is set only by
     *background* readers and only **after** the lending (src/core/glm_prefill.cu:4573 vs 4599), so
     neither gate at src/core/glm_fast_path.cu:6563-6564 covers a read - the idle arm runs beside
     the read and its moves hit the window above (and the doc's "never beside a prompt read",
     docs/SETTINGS.md:148, is not then enforced).
   * Intended config (`CONV_EXPERTS=1 CONV_SHADOW=1 CONV_PREFETCH=1`): `g_conv_reading` gates most
     of it, but a pass that entered before admission set the flag holds F->mu through its ~ms scan
     + push while `lend_slots` sits in its un-locked 1885-1887 syncs - the push lands after the
     sync, same abort. The report's own A/B scenario (2-chat turn gaps, the resumed request
     arriving exactly when a freshly re-published target starts streaming) is this race.
   `pool_give` (the elastic give, same `lend_slots`, src/core/glm_prefill.cu:1879) shares it.
   Fix directions (either side is small): make `conv_preload_sync` also sync when `idle_pf_on()`
   and `g_conv_pf_stream != nullptr` (the stream stays null with both switches off, so OFF stays
   byte-identical); and/or set `bg_hold` under F->mu (or make it atomic) and re-check it + the
   reading flags inside `idle_preload_locked` after the scan, under the same lock, before pushing;
   and/or consider the arm gated on the target config that actually sets the reading counters.

2. **MEDIUM - data race on `F->bg_hold`** (the mechanism of F1's last bullet): a plain `bool`
   (src/core/glm_fast_state.hpp:773) written with no lock at src/core/glm_prefill.cu:1884 and read
   under F->mu by a new cross-thread caller at src/core/glm_fast_path.cu:6562/6576. The boundary
   arm's reads all sat inside `fast_boundary` (same mutex as its writers); the idle arm reads it
   from the service thread with no happens-before edge for that store. Formal UB today, and the
   reason F1's window exists even in the shadow config. Same treatment: atomic (acquire/release,
   like `pf_bg` at glm_fast_state.hpp:482) or write it under F->mu.

3. **LOW - the in-flight cap is checked once a pass, not per move**: src/core/glm_fast_path.cu:6576
   checks `F->bg.size() >= inflight` before the plan, but a pass can then push up to
   `SAGUARO_GLM_IDLE_PREFETCH_MAX` (8); the boundary arm re-checks before every move (6480-6481,
   with the union's "lending waits for these" comment). A pass can exceed
   `SAGUARO_GLM_CONV_PREFETCH_INFLIGHT` by up to 7 - and F1 shows what an oversized bg vector does
   to a concurrent lending. Cheap: mirror the per-move re-check in the hands loop (6620).

4. **LOW (ON mode) - the pass runs in every quiet phase, including the ones the sleeps were
   written to silence**: the branch at src/core/glm_fast_path.cu:5634 fires for `idle >= 1`, i.e.
   also `idle == 2` (2 ms sleeps) and `idle == 3` (the deep-idle gate whose whole point is ~10
   wakeups/s and no work, 5540-5549, issue #685). Every `_MS` then costs the full-table scan
   (6600-6617: ~layers x n_expert `conv_level` loads + per-layer slot scans) on an otherwise idle
   machine - re-adding the CPU the poll redesign took out. REPORT open question 3 (deep-idle-only
   variant) is the right knob; worth deciding before cards, or the "2x V100 CPU idle" regression
   returns for opt-in users.

5. **NIT - whitespace-only edit to an unrelated fprintf continuation** in `fast_setup`
   (src/core/glm_fast_path.cu:1116-1117): two continuation lines re-indented by one space -
   gratuitous diff noise in an otherwise clean commit.

6. **NIT - header comment slightly wrong**: include/maya/core/glm_live_pf.hpp:50-52 says "the
   engine keeps its prompt-read kick on the boundary arm" - the boundary arm does not call
   `live_pf_credit` at all (mode 2 computes the kick inline, src/core/glm_fast_path.cu:6454); the
   `kick` parameter currently has no caller. Wording only.

## Checked and clean (with evidence)

* **OFF is byte-identical**: the only new statement on any always-on path is the env-cached bool
  test at src/core/glm_fast_path.cu:5634 (short-circuits, no lock taken, house pattern like
  `conv_pair_on()` at 231-234); `conv_preload_locked`'s bucket/stream statics moved to file scope
  (`pf_credit`/`pf_last`/`pf_stream_dev`, 177-180) are re-bound to their old names by references
  (6445-6447) - same objects, same zero-init, same single-writer-under-F->mu; `idle_pf_on` is false
  everywhere else, so nothing reads, allocates or prints. Verified against the pre-diff function
  (git show 170281461^): statement-for-statement unchanged apart from the binds.
* **No nested locks**: the service-thread poll branch (5634-5637) holds no lock (the route lock at
  5696 is a sibling branch), acquires F->mu once, and `idle_preload_locked` calls nothing that
  takes it (`conv_level` 252-256 and `el_live` read lock-free tables; `get_event`
  (glm_fast_state.hpp:1021) pops a pool; the cuda calls match the boundary body's). No
  plan_mu/ah_mu in the idle path, no lock-order cycle. The F->mu scope is not re-entered by
  `continue` (guard dies at 5637).
* **Answers cannot change (ON)**: hands take only `kFree` slots inside `min(n_main, el_live)` -
  the same selector as the boundary arm (6605 vs 6491) and disjoint from lending's tail slots
  (`s >= n_main`, glm_prefill.cu:1866-1872); a `kLanding` slot (enum glm_fast_state.hpp:623) is
  invisible to every other slot picker (6395, 6494, 7296 check `kFree`); `kRPin` RAM slots are
  only ever released by the move's landing (7154, 7166); no table edit - the route that fetches
  the expert first keeps its RAM entry (rtab stays valid, 6937) and the landing's duplicate rule
  frees the later copy (7144-7159), exactly as the report claims; `BgMove{il, slot, key, rc, rs,
  true, ev, true}` matches the field order (glm_fast_state.hpp:766-771).
* **Shared-bucket plumbing**: both arms fill/read `pf_credit[dev_]` under F->mu; the idle arm
  stamps `pf_last` (6588-6589) - the dt-stealing from the boundary arm is the documented coupling
  (REPORT open q2); the boundary arm's own credit math (6454-6455) is untouched.
* **stdout interleaving / counters**: every new line is one `fprintf(stderr, ...)` (1122-1125,
  6646-6650) - house style; the `%llu` args are cast; `g_idle_pf[0..3]` (passes, copies, bytes,
  dry-bucket) matches the SETTINGS row and the moves additionally ride `g_conv_pf[0]`/`_dev` so
  the existing `glm conv: ... preload` line counts them (verified 6640-6641 against 6420/6522).
* **Generated file rule**: `serve/qfn_engine.py`, `serve/server.py` and `tools/` are not in the
  diff (`git diff --stat` over serve/ tools/ src/metal/ is empty) and no server.py change was
  made, so none was owed; nothing was hand-edited. Metal (src/metal) untouched.
* **Tests exercise the change**: tests/glm_live_pf_test.cpp pins both pure rules the engine calls
  verbatim (`live_pf_credit` 6590, `live_pf_plan` 6619) - bucket edges (dt/rate/burst/kick/clamp)
  and hand order/caps (level down, ties layer-then-expert, per-pass/per-layer caps, slot-list
  order, out-replaced); registered house-shape (CMakeLists.txt:525-533: EXCLUDE_FROM_ALL +
  maya_warnings + add_test, beside idle_gate_test).
* **Docs match code**: docs/SETTINGS.md:148 and the CHANGELOG 1.2.9-draft bullet list the switch,
  defaults (rate/burst chain CONV's 275/32, MAX 8, LAYER 2, MS 10, LOG 512 - verified against
  6565-6575) and the counters; tools/test_settings_doc passes.
* **Paths/secrets**: nothing outside the repo, no URLs/keys anywhere in the diff or docs.
* **HIP / Pascal**: host-only change; every cuda* call used was already in this TU
  (check_hip_compat passes); the GLM engine is not in the sm_61 source set (check_pre75 passes),
  matching the report's P40 note.

## What I ran (CPU only, one at a time; no GPU touched)

* `g++ -std=c++20 -Wall -Wextra -Iinclude tests/glm_live_pf_test.cpp` -> clean -> `OK`
* CPU-only `cmake -S . -B scratch/build-cpu -DMAYA_BUILD_TESTS=ON` +
  `--target glm_live_pf_test` + `ctest -R ^glm_live_pf_test$` -> 1/1 Passed
* `tools/check_hip_compat.py` -> exit 0 (pre-existing SyntaxWarning only)
* `tools/check_pre75.py` -> exit 0 (167 Pascal-tier sources, GLM not among them)
* `tools/test_settings_doc.py` -> 5 OK

## Left to the manager (GPU - I did not run these)

As the report's list: the CUDA (sm_75 stack) and HIP builds + full ctest on the card box; the
4x T4 A/B in the live shadow config with `IDLE_PREFETCH=0/1` (solo / 2-chat turn gaps /
long-read-beside), the bit-identical-answers gate, the counter lines (start line, `glm idle
prefetch`, `glm conv: end: preload` deltas), the `SAGUARO_GLM_BOUNDARY_TIMING=1` burst rows and
the decode-beside-idle-pass tok/s row - **plus a row for F1**: a read admitted a few ms after a
freshly published target starts streaming (2-chat resume) with IDLE=1, watching for
"glm lending: tier moves were not retired" / failed reads, and the same with CONV_PREFETCH=0.
