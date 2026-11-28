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

## Step 2 - fix the escalation (verify timeout ends the request; engine exits itself, no pump SIGKILL)

(see below: files + tests)
