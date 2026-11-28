# P124s report - the verify batch hang on mortar (ERR ... layer 20 ... #267 -> exit -9)

## Step 1 - REPORT: from the ERR line to the -9

The 1.2.4-pre engine (bdc5130db) already contains P124x (d), so the log's shape matters: the note the engine
printed was **"its GPU waits were released but the GPU did not finish within 5 s (#267)"** - the one timed-out
shape P124x still keeps fatal (a "released and the GPU finished" line would NOT have killed the engine).

The chain, engine -> server -> SIGKILL:

1. C++ batch decode loop (serve --serve, SAGUARO_SLOT_SOLO batch slots): every turn the loop pumps every
   running stage - `engines/qfn/src/program/generate.cpp:15936` `vk.batch_poll(...)`. `batch_poll` ends the
   window when the GPU's host-memory ring word `*seq` has not rung a new layer for 20 s:
   `engines/qfn/src/core/verify.cpp:4490-4494` (ext-serve path) / `verify.cpp:4513-4517`
   (`err = "verify batch: timed out at layer " + N + timed_out_note()`; the blocking variant is
   `verify.cpp:4130-4133`). Layer 20 = `lb_ + b_k_` - the stage served 20 layer steps, the GPU never rang the next.
2. `Verifier::timed_out_note()` (`verify.cpp:517`) calls `release_gpu_waits(5000, false, &re_armed)`
   (`verify.cpp:523-564`): stores UINT32_MAX into the four mapped host words the spin kernels read
   (`h_flag_`, `h_flagA_`, `h_flagB_`, `hflag_in_h_`), then polls `cudaStreamQuery` on `cs_` (the graph's compute
   stream) and `copy_` for 5 s. Not drained -> `released_note(false, _)` = "did not finish within 5 s"
   (`verify.cpp:492`) and `released_` is poisoned (`verify.cpp:543`), so any later launch says
   "an earlier window never finished" (`verify.cpp:3906` etc.).
3. `batch_poll` returns -1: the pump prints `ERR <err>` on stdout (`generate.cpp:15937`) and returns false;
   the main stdin loop turns that into `return 1` (`generate.cpp:19332`), i.e. main exits. The engine could not
   safely unwind anyway: `Verifier::~Verifier()` starts with `cudaStreamSynchronize(cs_)` (`verify.cpp:648`),
   which waits on the very stream that just failed to drain in 5 s (same reasoning as the CUDA-fault branch
   `std::_Exit(1)` at `generate.cpp:22284-22289`).
4. Server side: the pump thread of the engine driver reads every stdout line.
   `fatal_engine_line()` (`engines/qfn/serve/server.py:954`, extracted copy `serve/qfn_engine.py:547`) is true
   for this note (only "released and the GPU finished" is exempt, `server.py:951`), so `_pump`
   (`server.py:1416-1428`, extracted `serve/qfn_engine.py:971-983`): sets `silent_note`
   ("Unrecoverable native verification failure ..."), `self.ended = True`, and **`proc.kill()` - a SIGKILL**
   ("the engine ignores SIGTERM in --serve") - then breaks and publishes EOF on the control queue and every
   slot queue (`server.py:1492-1498`).
5. Both in-flight slot requests (`generate_batched`, `server.py:2617-2619`) get EOF -> `EngineDied("the engine
   stopped unexpectedly (exit code -9)")`. The shared frontend ends both turns and prints
   "[saguaro] the engine had stopped (exit code -9); starting it again (a minute or two)"
   (`serve/server.py:3687`) - the log's last line. Both "done ... (length)" lines at 06:49:30 are the
   frontend finalizing the two turns whose slot streams hit EOF; "the engine said: ERR ..." is `server.py:1407-1412`
   (extracted `serve/qfn_engine.py:964`).

Why the engine was ended instead of the request: on this note the verifier poisoned itself (`released_`), the
GPU had a kernel still running after every host word was raised, and the engine was going to end the process
anyway (`return 1` at `generate.cpp:19332`) with a teardown that can hang on the stuck stream. The pump's
SIGKILL pre-empted a self-exit that the engine could not perform cleanly - hence exit -9, not a request-level
end, and a 1-2 minute reload that took the OTHER conversation down too.

What the verify at layer 20 waits on:

- The timed-out wait is the HOST spinning on the pinned host-memory ring `*seq` (`verify.cpp:4474-4495`): it
  only advances when the GPU graph leaves the previous layer's wait point.
- On the GPU side the graph contains `wait_flag_ge_or(m_flag_, ring, skip)` (`verify.cpp:2214`) plus the plan (A)
  and copies (B) waits (`verify.cpp:2181`, `2198`) - spin kernels reading mapped host memory. They end when a
  HOST thread raises the words: the doorbell thread (`generate.cpp:18754-18778`, the "bells" thread) calling
  `batch_serve` (`verify.cpp:4421-4466`), whose per-layer `pool(...)` fetches the layer's experts (CPU experts,
  RAM/file tiers, PCIe). So yes - a host thread's work (the per-layer expert fetch) is what the GPU needs to
  finish; no separate GPU event/stream feeds the ring itself.
- The 60 lines before it support a stalled host fetch, not a GPU fault: 5.9 GiB free RAM with 24.0 GiB in swap,
  3235 major faults / 5131 MB from storage this request, "decode waited 2301.2 ms in 1039 fetches", the prompt
  read of 4303 new tokens took 29.8 s (06:48:32-06:49:02), and the 2.23 GB turn save (main) ran 06:49:02.6-
  06:49:05.6 in the background exactly when the window's ring died (~20 s before 06:49:28). Both conversations
  were crawling (1.4 tok/s and 0.0 tok/s); one slot had just taken 130526 tokens (give-way copy), elastic grew
  slot 1 (host K/V 2016 MiB), and the park pool gave 1248 MiB back to the OS at 06:49:01.
- Why the RELEASE then failed to drain `cs_`/`copy_` within 5 s is NOT proven by the log. Candidates: expert/KV
  copies queued on `copy_` (or queued work on `cs_`) whose host pages are swapped (the same thrashing), or the
  graph running its remaining ~40 layers with empty plans on a card still under memory pressure. The known
  #646/#871 shape (doorbell graph + skipped per-window service) is unlikely here: the stage was not all-resident
  (40.4% expert-cache hits), so `ar_on()` was off and the per-layer service was running. No amdgpu fault and no
  OOM in dmesg matches "queues full of slow work", not a faulted kernel.

## Step 2 - fix the escalation (verify timeout ends the request; engine ends itself, no pump SIGKILL)

Engine (`engines/qfn`): every serve path that prints a timed-out verify ERR now ends the process ITSELF when the
note says the release did not drain - same shape as the CUDA-fault branch, which already said "unwinding the
destructors on it could hang until the 60 s watchdog: leave at once":

- `strata::core::verify_err_stuck_gpu(err)` (new, `verify.cpp:517-523`, declared `verify.hpp:82`): true for the
  not-drained words themselves - "did not finish within 5 s" (review F1: no "timed out at layer" prefix needed, so
  `check_external`'s x_failed_ gather give-up and `done()`'s "the window never finished" count too; a drained
  release - re-armed or the split's still-closed note - unwinds fine and keeps today's clean `return 1`).
- Checked at every serve ERR path that ends the request loop: the batch pump's `batch_poll` failure
  (`generate.cpp:15937`, mortar's exact shape), `batch_step()`'s window failure (`generate.cpp:15147`), the piped
  loop's `die()` (`generate.cpp:22546`), the solo decode window (`generate.cpp:23354`), and the batch_fatal /
  solo prompt-read exit, which extends its existing `cudaPeekAtLastError()` `_Exit(1)` condition
  (`generate.cpp:22300-22307`). Each: `ERR` printed and flushed on stdout first, then `std::_Exit(1)` - the
  process leaves on its own with exit code 1, the stuck kernel dies with it, and nothing syncs a poisoned stream.
  At the two `drive.d.failed` sites the gate checks the SHOWN message OR `err` (review F4: a pool message in
  `drive.d.fail` can shadow the note-carrying `err`; the card is stuck whichever string the request reads).

Server (`engines/qfn/serve/server.py`, re-extracted to `serve/qfn_engine.py` via
`tools/saguaro/extract_qfn_engine.py`):

- `_pump` never SIGKILLs a process that has just announced its end: on a fatal #267 line it marks the engine
  ended, breaks, and publishes EOF to the control queue and every slot queue FIRST (so the verify timeout ends
  the REQUEST: each request gets `EngineDied` with the engine's last ERR as `death_note`'s words). Only then,
  after the EOF, it waits `ENGINE_FATAL_EXIT_S` (new module constant, 10 s, P124x-constant style; `SAGUARO_FATAL_EXIT_S`
  overrides it, review F5 / open question 3 below) for the process and kills it only if it will not leave - an older
  build still ends -9, but only after its requests already ended.
- `exit_code()` polls before it waits (review F2 - the pump's grace wait usually reaped the process already) and
  then 5 s only while the pump has NOT declared the engine gone; during the self-exit grace it waits 0.5 s, so the
  request's `EngineDied(... exit code ...)` wording does not stall on the dying process. The reload's line words
  the still-lingering case "exit code not reported yet: it is still ending" instead of "exit code None".
- The P124x (d) comment block records the new protocol half.

The request-ends half was already true (EOF -> EngineDied); what changed is that the engine process now always
ends by itself (exit 1 for a stuck GPU, exit 1 via the normal return for a drained one) and the reload's line
reads "the engine had stopped (exit code 1)" instead of -9. "Keeps serving" after a RECOVERED (drained,
re-armed) timeout - P124x review F-A's return-to-stdin in the batch loop - is NOT implemented here; that shape
still restarts, now cleanly. (Open question below.)

## Step 3 - diagnostics the next occurrence needs (the GPU-wait cause itself is not proven)

The REPORT gives two plausible causes (slow host-side expert pool under the 24 GiB swap, or queued copies/graph
work that outlives the 5 s release) but the 1.2.4 log cannot separate them, so the engine now says so itself,
always (no SAGUARO_VERIFY_TRACE needed), in `engines/qfn/src/core/verify.cpp`:

- `timed_out_note()` prints, before releasing, who was waiting on whom at the timed-out layer: the window note
  (batch slots, cell range, backed; or the solo window's tokens/position) plus the handshake words - "the host
  served flag %u, plan A %u, copies B %u; the GPU rang seq %u". If flag lags seq, the GPU waited on the host
  (pool stall); if the words are all ahead, the GPU had other queued work.
- `release_gpu_waits()`' not-drained path names WHICH stream stayed busy (`the window's stream (cs_)` /
  `the copy stream (copy_)`), the ring's movement since the raise (`%u -> %u`: a spin kernel released by the
  store moves the ring, merely-slow queued work does not ring), every word's value now, and that
  SAGUARO_VERIFY_TRACE=1 would have added the handshake ring and the GPU breadcrumbs (the last kernels).
  The line lands in the serve log right before the ERR line, which already reaches it.

## Build check (no GPU runs)

CUDA sm_75 compile of the engine, in the new `scratch/qfn-cuda75/`:

    cmake -S engines/qfn -B scratch/qfn-cuda75 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
    cmake --build scratch/qfn-cuda75 --target strata -j 40          # the saguaro-qfn binary

Result: `Built target strata` and `saguaro-qfn` links (nvcc CUDA 13.1, ggml-tq overlay applied); re-run after
the review fixes (F1/F4) with the same.

## Files changed

- `engines/qfn/include/strata/core/verify.hpp` - declare `verify_err_stuck_gpu`.
- `engines/qfn/src/core/verify.cpp` - `verify_err_stuck_gpu`; timeout/release diagnostic lines (step 3).
- `engines/qfn/src/program/generate.cpp` - `_Exit(1)` after the timed-out ERR at the five serve exit paths.
- `engines/qfn/serve/server.py` - `ENGINE_FATAL_EXIT_S` (+ `SAGUARO_FATAL_EXIT_S`); `_pump` EOF-first + graceful
  wait before the kill; `exit_code()` poll-first and short grace while ended; the reload line's not-yet-reported
  wording; comments.
- `serve/qfn_engine.py` - regenerated by `tools/saguaro/extract_qfn_engine.py` (never edited by hand).
- `engines/qfn/serve/test_fatal_recovery.py` - new `selfexit` and `gatherexit` (review F1) fake modes + the
  no-preemptive-SIGKILL tests; `feed()`'s fake grows a `wait()` that times out (the kill-fallback path stays pinned).
- `REPORT-p124s-verify-hang.md` - this report.

## Tests run (one module at a time, as the plan allows)

- `python tools/run_qfn_serve_tests.py test_fatal_recovery` (the plan-lineage module: "the plan-named
  serve/test_fatal_recovery.py, the drain/kill protocol of P124x d" per the runner's docstring):
  baseline before the fix: 11 tests OK; after the fix: **13 tests OK** (11 unchanged + the new
  `test_a_stuck_gpu_timeout_ends_the_process_itself_not_by_sigkill`, which pins exit code 1, not -9, and that
  the pump only kills a process that stays + the review-F1 `gatherexit` test, which pins the not-drained note
  WITHOUT the timed-out prefix: self-exit, plain EOF, exit code 1, no silent note). One adjustment fell out of
  it: `exit_code()`'s 5 s wait had to shrink once the dying process lingers during the pump's grace (it first
  made `test_http_health_and_next_request_recovery` time out at 5 s).
- C++: no GPU tests run (plan: none). Compile check above (re-run after the review fixes: Built target).

## Open questions

1. Full P124x F-A (a RECOVERED drained timeout keeps the engine: the batch loop returns to stdin and ends each
   slot with a BDONE-error instead of the process returning 1) is not implemented - it needs group/slot bookkeeping
   reset across stages that this review cannot test on a card; the plan's "or restarts cleanly without a SIGKILL"
   covers the shipped half. Should P124s grow it into the batch loop, or is a separate plan for F-A better?
2. Whether the 5 s release can be given more time (or the pool fetch a longer bound) when the file tier is
   thrashing: the 20 s per-layer wait and the 5 s release are both plain constants here; the diagnostics (step 3)
   should say which side stalls next time before anything is retuned.
3. (review F5: taken) `SAGUARO_FATAL_EXIT_S` now overrides `ENGINE_FATAL_EXIT_S` (SAGUARO_SHUTDOWN_S-style
   fallbacks, 0 = the pre-P124s kill at once); the module value stays plain so a test can shorten it directly.
   Note: a fatal engine that nothing closes idles inside the grace until close()'s QUIT reaps it.

## Review fixes (REVIEW-RESULT.md, one commit per finding; details in FIX-REPORT.md)

- F1 taken: `verify_err_stuck_gpu` gates on the not-drained words alone (gather give-up and done()'s
  never-finished note now `_Exit` too); the `gatherexit` fake pins the shape.
- F4 taken: the two `drive.d.failed` sites gate on the shown message OR `err`.
- F2 taken (nit): `exit_code()` polls first; the reload line words the lingering case.
- F5 taken (nit): `SAGUARO_FATAL_EXIT_S` (open question 3 closed).
- F3 taken (nit): this body committed with the steps 2-3 text.
