# Fix report - X8 GLM idle-link expert prefetch (review FIX-FIRST + nits)

REVIEW-RESULT.md (the range c13dfb5..c6b0e58) -> 5 commits: ad05e1536 (F1+F2), 17f9c24d9 (F1 exposure 2),
c1720c5aa (F3), 9f74d786c (F4), 9d907b1e4 (nits 5+6). All CPU-only here; no GPU was touched - the card list is
at the bottom. serve/, tools/ and src/metal/ are still an empty diff (`git diff --stat serve/ tools/ src/metal/`:
0 lines), so no qfn re-extraction was owed and nothing was hand-edited.

## Finding -> fix

1. **HIGH, the ON-mode read abort ("glm lending: tier moves were not retired") - FIXED, ad05e1536 + 17f9c24d9.**
   Both of the review's fix directions landed, on the lending side (the reviewer's "either side is small" - the
   store side was picked because it also fixes F2 and needs no new state):
   * `lend_slots` (src/core/glm_prefill.cu:1881-1893) sets `F->bg_hold = true` **under F->mu** now (a scoped
     lock_guard, released before the syncs, so fast_boundary's own lock is unaffected; the abort-path and the
     success-path `bg_hold = false` moved under the same lock too). The idle pass holds F->mu continuously from
     its `bg_hold` check (glm_fast_path.cu:6569) through the whole scan and the hands loop, so the ON-store
     serializes with it: either the store wins and the next pass returns at its entry check, or the pass finishes
     its pushes first and the store waits - and every move it just queued rides the stream the sync below lands.
     No re-check inside the pass is then needed (a store that holds the lock cannot slip between check and push);
     the review's third option (re-check after the scan) would only cover half the window without the locked
     store, so it was not added.
   * `conv_preload_sync` (src/core/glm_fast_path.cu:281-288) fires with `idle_pf_on()` too: the idle arm sets
     `g_conv_pf_stream` itself, so with `IDLE_PREFETCH=1 CONV_PREFETCH=0` the old `conv_pf_on()`-gated test
     synced nothing and ANY read starting while the pass streamed died at the safety check - the SETTINGS row
     offers exactly that combination. Both switches off: the stream stays null and the two env bools
     short-circuit, so OFF still syncs nothing (the sync order on the lend path is byte-for-byte the old one;
     the only OFF-mode change anywhere is the brief lock taken to store a bool at a prompt's start - no CUDA
     call, no print, no allocation).
   * **Exposure 2 (CONV_EXPERTS without CONV_SHADOW/UNION) - FIXED, 17f9c24d9.** `conv_reading_set` was gated on
     `conv.shadow || conv.uni` (src/program/generate.cpp:2848, 3495), so an allocation target never published a
     read and the idle arm's gate saw none - beside a read and beside the lending. Both sites go to `conv.on`
     (CONV_EXPERTS implies it, so shadow/uni are untouched); with an allocation target the counter is now real
     and "never beside a prompt read" (docs/SETTINGS.md:148) holds for both targets the row documents. The
     engine's other readers of `g_conv_reading` cannot see the difference: conv_preload_into's read_off
     (glm_fast_path.cu:6404) and conv_preload_locked's READ_RATE gate (:6449) both sit behind
     `conv_target_set()`, which stays false without a computed target, and `shadow_token()` (:4771) is only
     ever called under `conv.shadow` (src/program/generate.cpp:3008) - so no existing configuration changes
     behavior, and with the switch off the stores feed a counter no engine path reads. (pf_bg needs no
     extension: it covers the background reads, and after this the in-thread ones are counted everywhere the
     idle pass can run.)
   * `pool_give` (src/core/glm_multi.cu:538, the elastic give) calls the same `lend_slots` and shares all of it.
   * Why the ON mode is safe after this, per window: pushes happen only in `conv_preload_into`,
     `conv_preload_locked`, `idle_preload_locked` and fast_boundary step 5's refill - every one checks
     `bg_hold` under F->mu, so after the hold is set no push can start; before it, the stream sync retires the
     DMA and step 5 retires the metadata (the pre-existing discipline), and the check at :1895 sees both empty.
     A read admitted AFTER the lend is gated by `pf_bg`/`g_conv_reading` at the pass entry (:6570-6571, the
     store at glm_prefill.cu:4610 is an atomic release as before) - and hands take only `kFree` slots inside
     min(n_main, el_live), invisible to every picker, so even a hand racing an admission (the pf_bg store is not
     under F->mu) is a perf question, never a wrong byte: the review's "answers exact by construction" analysis
     is untouched by these commits.
2. **MEDIUM, the `bg_hold` data race - FIXED, ad05e1536.** `bg_hold` is `std::atomic<bool>{false}` (pf_bg's
   kind, src/core/glm_fast_state.hpp:773-777) AND all three writes are under F->mu now; every reader was
   already reading under F->mu (glm_fast_path.cu:2884 fast_helper_adapt from fast_boundary, :6396, :6433,
   :6569, :6981, :7204-7206, :7245 - all inside the boundary's or the caller's lock), so the mutex edge is the
   real fix and the atomic is the belt to the braces (the header comment says both).
3. **LOW, the per-pass in-flight cap - FIXED, c1720c5aa.** The idle hands loop breaks on
   `(int) F->bg.size() >= inflight` before EVERY move, mirroring the boundary arm's per-move test - a pass can no
   longer overshoot SAGUARO_GLM_CONV_PREFETCH_INFLIGHT by up to 7, and F1 showed what an oversized F->bg does to
   a concurrent lending.
4. **LOW, the pass in the silenced phases - FIXED (decided), 9f74d786c.** The poll branch is
   `idle_pf_on() && idle >= 1 && idle < 3`: no pass at deep idle, where the gate's ~10 wakeups/s are made for
   NO work (issue #685) and a full-table scan every _MS is exactly the CPU the sleeps removed. Phase 2 was
   DELIBERATELY kept: 2 s - DEEP_S without a route is the long between-turns gap this feature exists for, and
   that phase already wakes ~500 times a second polling, far above a scan every 10 ms - cutting it would remove
   the feature's main window to save ~2%. REPORT open question 3 is decided this way (no new switch; the card
   can still revisit). The SETTINGS row now says "but not at deep idle"; the CHANGELOG bullet stays (it never
   promised deep idle).
5. **NIT, the fast_setup reindent - FIXED, 9d907b1e4.** The two fprintf continuation lines are back at their
   original column; `git diff c13dfb56..HEAD` over them is empty again.
6. **NIT, the header comment - FIXED, 9d907b1e4.** glm_live_pf.hpp:51-53 no longer claims the engine "keeps its
   prompt-read kick on the boundary arm" - it states that the boundary arm computes its kick inline and no
   caller passes `kick` today, and what the parameter is for. Same-commit extra (comment only): line 23's stale
   "default 2 / 32 / 8" is the real 275 / 32 / 8 with the CONV_PREFETCH chain named - the code defaults
   IDLE_PREFETCH_RATE to CONV_PREFETCH_RATE (275), as SETTINGS says.

## What I ran (CPU only, one at a time; no GPU touched)

* the review's harness method, re-run for the changed code: `idle_preload_locked` awk-extracted VERBATIM again
  and compiled against the stub surface (scratch/idle_pf_harness.cpp, its FastState bg_hold stub raised to
  atomic<bool> to mirror the real one): `g++ -std=c++20 -Wall -Wextra -Iinclude -c` clean (compile is the
  check - the stubs are declared, never defined).
* `g++ -std=c++20 -Wall -Wextra -Iinclude tests/glm_live_pf_test.cpp` -> clean -> `OK`
* `cmake --build scratch/build-cpu --target glm_live_pf_test` + `ctest -R ^glm_live_pf_test$` -> 1/1 Passed
* `tools/check_hip_compat.py` -> exit 0 (the pre-existing SyntaxWarning only; no new CUDA name)
* `tools/check_pre75.py` -> exit 0 (167 Pascal-tier sources, GLM not among them)
* `tools/test_settings_doc.py` -> 5 OK (with the edited SETTINGS row)

## Left to the manager (GPU - I did not run these)

The review's full list stands, unchanged by these fixes: the CUDA (sm_75 stack) and HIP builds plus full ctest
on the card box; the 4x T4 A/B in the live shadow config with IDLE_PREFETCH=0/1 (solo / 2-chat turn gaps /
long-read-beside), the bit-identical-answers gate, the counter lines (start line, `glm idle prefetch`,
`glm conv: end: preload` deltas), the SAGUARO_GLM_BOUNDARY_TIMING=1 burst rows and the decode-beside-idle-pass
tok/s row. The F1 row is the acceptance test of the first commit and should now be CLEAN:

* the F1 row, twice: a read admitted a few ms after a freshly re-published target starts streaming (2-chat
  resume) with IDLE=1 - and the same with CONV_PREFETCH=0 (that is the conv_preload_sync path) - watching for
  "glm lending: tier moves were not retired" or failed reads; plus an elastic give (pool_give) landing during
  an idle pass.
* the exposure-2 row: CONV_EXPERTS=1 CONV_SHADOW=0 IDLE=1 - the `glm idle prefetch` passes counter must stay
  flat while a long prompt reads (the read gate now bites for the allocation target too), and reads must not
  fail.
* the F4 row: a server quiet past SAGUARO_GLM_SERVICE_DEEP_S with IDLE=1 - the passes counter must stay flat
  through deep idle, idle CPU back at the #685 baseline, and the first turn after a resume prefetched again in
  phases 1-2.
* the F3 row (optional): a small SAGUARO_GLM_CONV_PREFETCH_INFLIGHT beside an idle burst - F->bg (visible in
  the boundary-timing rows) never overshoots the cap by a pass's 8 hands any more.
