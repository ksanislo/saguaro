# REPORT-ckpt-commit-event

The 1.3.8 structural fix for the 12-13 RX 9070 XT crash: the deferred commit's completion signal now rides a stream
no capture ever claims - on every CUDA/HIP host, same bytes.  The cause (an admission's checkpoint restore does
cudaEventSynchronize on a slot's deferred commit event while that event's stream cs_ is being captured, HIP rejects
the wait, the failed wait poisons the open capture, the next launch inside it ends the engine) is REPORT-gfx12-
ckpt-capture.md §1 at file:line; the design implemented here is its §5.  1.3.7-rc7 only took the four batch-stack
switches out of the gfx12 defaults (the window-opener); the race exists whenever admissions overlap captures, any
vendor - this closes the hole itself, and the switches stay available.

Base and inputs, disclosed: the plan names saguaro/q1-rel-137 (v1.3.7-rc7) as base.  The worktree branch
(saguaro/q1-ckpt-commit-event) stood at cde67168cb (the 1.3.7-rc1 tree + slot-picture-saves), a strict ancestor of
fcea245180 ("Saguaro 1.3.7-rc7", the remote q1-rel-137's tip; the local q1-rel-137 branch is stale at cde67168cb).
The branch was fast-forwarded to fcea245180 (git merge --ff-only, clean tree, no new commit) before any change, so
the fix sits on the named base - which already carries the 1.3.7 pullback (2fc840c7ca, 72e616149c) this work builds
on.  The cause report was read from git (saguaro/q1-gfx12-ckpt-capture:REPORT-gfx12-ckpt-capture.md); its crash log
(plans/q1/gfx12-ckpt-capture/crash-mortar-0017.log) is still not in the worktree or its history - the analysis runs
off the plan's excerpt plus the code, as its §0 disclosed.  No GPU was touched; nothing outside the worktree was
read or written; no sub-agents; relative paths only; build artifacts under scratch/ (git-ignored).

## 1. What changed

- engines/qfn/include/strata/core/verify.hpp:584-591 - the Verifier gains a lazily created non-blocking side stream
  `watch_` and one intermediate event `watch_ev_` (created under the commit_deferred call's OnDevice(device_), as
  the verifier's own streams are).  Nothing ever captures `watch_`: every capture in the tree is a begin/end pair on
  a stream the engine owns for windows/commits (cs_), sessions, or the drafter - never this one.
- engines/qfn/src/core/verify.cpp:5128-5155 (in commit_deferred, :5061) - after the commit graph launches on `cs_`
  (:5120) and before the dcommit event is recorded: `watch_ev_` is recorded on `cs_` (:5148) - the commit graph's
  end marker, safe outside any capture because commit_deferred runs on the serving thread and every capture of
  `cs_` is a begin/end pair on that same thread, closed before the call runs (the captures: verify.cpp:3051/3058
  window, :3187/3300 capture_commit, :4386/4398 capture_batch, :4441/4580 capture_commit_batch - itself called from
  inside this function, its pair closed before :5148; the call sites generate.cpp:18699 and :19151, both the
  serving loop); `watch_` waits it stream-ordered (cudaStreamWaitEvent, :5149 - no host wait); the dcommit event is
  recorded on `watch_` behind the wait (:5150).  A watch path that cannot be made - stream/event creation failing
  (:5137-5145) or any of the three calls failing (:5151-5153) - falls back to recording on `cs_` as before
  (:5154-5155, the pre-fix shape including its failure sync); the commit is never lost.
- engines/qfn/src/core/verify.cpp:761-762 (~Verifier) - `watch_ev_` and `watch_` are destroyed after the `cs_`
  sync at :738, so the watch chain has drained (watch_ev_ was recorded on cs_; its fire released watch_'s wait).
- engines/qfn/tests/core/commit_watch_test.cpp + engines/qfn/CMakeLists.txt - the CPU test (§3), ctest #71.

No bytes move, no token changes, no new lock, thread or stdout line: the change is where the completion event is
recorded and one stream-ordered wait.  Same completion order: `watch_ev_` fires exactly when the commit graph ends
on `cs_`, `watch_` passes the wait exactly then, and the dcommit event fires exactly when `watch_` reaches its
record - the same instant the pre-fix event fired at.  Metal is untouched: commit_deferred's Metal branch
(verify.cpp:5062-5071) returns before the watch path, and Metal holds no dcommit events (commit_events hands out
empty); the watch code compiles there as unreachable dead code (the metal_compat stubs cover every name used -
§3's check_non_linux run compiled it in both worlds).

Why this closes the race, at the racing sites: the failing wait was the admission thread's cudaEventSynchronize of
a scoped event (ConvStreams::run, generate.cpp:2498, under the slot_writers scope generate.cpp:20289-20298 - the
read thread's first act :21510/:21515 and the setup thread :22289/:22302 restore the slot's turn checkpoint beside
a decoding slot, the error line printed at conversation_state.cpp:46) while the serve thread held `cs_` in capture
mode.  After the fix that event's recording stream is `watch_` - never capturing - and no record of it ever happens
inside a capture, so the wait is legal under both readings of HIP's rule (the recording stream capturing at the
wait - the reading the crash's log order supports; or the last record having happened inside a capture - the report's
open question 2).  The serving thread's own waits (verify.cpp:4927 batch_launch_rows, :5040 batch_launch_ready's
query) are unaffected in behaviour: the query works on any event, and the sync now waits an event that is legal
everywhere.  The intermediate event `watch_ev_` is internal - only `watch_` ever waits it, no thread synchronizes
it - and it is re-recorded per commit: a wait snapshots the event's record as of its call (cudaStreamWaitEvent's
contract), so one shared intermediate event serves any number of in-flight groups (pinned by the test's two-commit
case).

## 2. What was NOT changed

- No switch gates the fix: it is unconditional, on every host (the plan: "on every host, same bytes").  There is
  nothing to turn off; the fallback covers the only failure modes (resource exhaustion on the watch stream/event).
- generate.cpp, conversation_state.cpp, capture_lock.hpp, the four batch-stack switches and their defaults: untouched.
  The wait side (ConvStreams::run, slot_writers) keeps waiting the same dcommit events - only where they are recorded
  moved.
- serve/qfn_engine.py and engines/qfn/serve/server.py: untouched (no engine read changed - the generated-file rule
  is moot).
- CHANGELOG.md / docs / NOTICE: untouched - the plan's scope is code + test + report ("code-only"); the 1.3.8
  release-notes bullet is the manager's at release (open question 5).

## 3. Tests run and their results (all off-card, CPU-only, one module at a time)

- commit_watch_test (the plan's "CPU test of the ordering where possible"; new): a model of the runtime semantics
  the fix rests on - streams as ordered queues, events as records on a stream, capture as a per-stream mode, the
  host's event wait rejected under reading A (the recording stream capturing at the wait) or reading B (the last
  record enqueued inside a capture) - replaying the exact sequence commit_deferred issues.  Built CPU-only
  (cmake -S engines/qfn -B scratch/build-ckpt -G Ninja -DSAGUARO_BUILD_TESTS=ON; ninja commit_watch_test) and run:
  "commit_watch_test: OK (25 checks)", rc 0; ctest -R ^commit_watch_test$ Passed (test #71).  What it pins: the old
  shape reproduces the crash (reading A rejects the admission's wait, the open capture dies with it, the next
  launch inside it fails; reading B alone would have allowed it - why the log's order decides the question); the
  fix's shape is legal under both readings, no capture ever claims the watch stream, the capture survives the
  admission's wait, and the dcommit event still fires exactly at the commit graph's end; two deferred commits beside
  one another keep their per-commit completion order with the shared intermediate event re-recorded; the fallback
  keeps the pre-fix completion order.  Also -Wall -Wextra -Werror -fsyntax-only clean and ASan/UBSan clean
  (scratch/commit_watch_test_asan, 25 checks, rc 0).  Limit, disclosed: the model cannot see a regression in
  verify.cpp itself - it pins the design's ordering, not the runtime calls; the card run (§4) is where the fix is
  proven.
- tools/check_non_linux.py (the plan's named check): rc 0 - "30 of 31 source(s) checked (the Linux and non-Linux
  worlds compile and define the same strata:: symbols), 1 skipped" (the skip is the pre-existing src/core/mtp.cpp
  ggml.h / no-llama.cpp-checkout one, unchanged).  verify.cpp - the changed file - is in the Metal host source set
  and was compiled in BOTH worlds with the Metal build's stub headers: a real compile of the change off-card.
- tools/check_hip_compat.py (additional - not plan-named; run as the closest off-card stand-in for the plan's
  hipcc -fsyntax-only clause, which needs the absent ROCm): rc 0 - every CUDA name the change uses has its HIP
  mapping (strata_hip.h: cudaStreamCreateWithFlags, cudaStreamNonBlocking, cudaEventCreateWithFlags,
  cudaEventDisableTiming, cudaEventRecord, cudaStreamWaitEvent, cudaStreamDestroy, cudaEventDestroy,
  cudaGetLastError, cudaStreamSynchronize - all pre-existing mappings; no new name was introduced).
- The plan's nvcc/hipcc -fsyntax-only clause: NOT run - neither toolchain is on this host (`which nvcc hipcc`
  empty, as the gfx12 report and the recent reviews found), and no ROCm is reachable from the worktree.  No device
  code changed (the fix is host C++ calling runtime APIs); the engine build itself (CUDA sm_75 + HIP gfx1201) is
  the manager's - §4 item 1.
- Not run, per "run ONLY the test modules the plan names": nothing else.  (No CPU test target compiles verify.cpp
  - engines/qfn/CMakeLists.txt:887 is the engine library's own source list - so no existing module could regress
  from the verify.cpp change off-card; the Metal-world compile above and the card build are the coverage.)

## 4. The card tests to run (the manager's; the plan's ask - no GPU was run here)

1. Engine build on the card box: CUDA sm_75 and HIP gfx1201 - where verify.cpp's change compiles against the real
   toolchains (§3's off-card coverage is the Metal-world compile and the HIP name scan, not nvcc/hipcc).
2. The exactness gate (same bytes): greedy tokens equal between the pre-fix (rc7) and post-fix builds on the same
   traffic - trivially expected (no byte moves), but the deferred commit's completion ordering is new, so run the
   state check (SAGUARO_KV_VERIFY) over a long run in b2a2c3360c's 132-mount validation shape (restores from disk
   at a checkpoint beside a decoding chat).
3. Mortar (RX 9070 XT, HIP) - the crash shape with the four switches ON: SAGUARO_CKPT_POOL=1
   SAGUARO_SLOT_CKPT_MOVE=1 SAGUARO_SLOT_COPY_DIRECT=1 SAGUARO_SLOT_COPY_BATCHSYNC=1 (set by hand - since rc7 they
   are no longer gfx12 defaults), --batch 2 (two slots), --batch-mtp, --session-dir, the elastic/streamed K/V on
   (the crashing read staged 16.39 GiB host->VRAM): conversation A decodes a long answer in slot 0 while
   conversation B (a >200K-token prompt, KV streaming) finishes its read into slot 1; then a new request is admitted
   that reuses a slot checkpoint, so the admission's setup thread restores the slot's turn checkpoint beside the
   decoding slot - the racing pair.  Keep the expert cache under pressure (frequent give-backs drop the host graphs
   - drop_host_graphs - so the next window recaptures) to keep captures frequent.  Mortar took ~5 h of agent
   traffic for one pre-fix hit: run long, or run the state check - a clean short run proves nothing either way.
   Pre-fix expected crash signature: "saguaro serve: checkpoint restore: conversation snapshot synchronize:
   operation not permitted on an event last recorded in a capturing stream" then "ERR verify layer N: native MMVQ
   launch: operation failed due to a previous error during capture", engine exit 1.  Post-fix expectation: no such
   lines, the wait legal, the same greedy tokens.
4. Mangonel (4x T4, CUDA) - the same shape with the switches set by hand (CUDA hosts never had the gfx12 defaults):
   the four env vars above, --batch 2, one slot decoding while the other finishes a >200K KV-streamed read, a
   checkpoint-reuse admission beside the decode.  This arm answers the gfx12 report's open question 4 (whether the
   race ever fired on a CUDA host - CUDA's runtime may permit the wait HIP forbids; the structural yes of its §3
   stands either way).
5. Unchanged and still owed, separately: the 9070 XT A/B that prices the four batch-stack rows apart (699ad582e5's;
   this fix does not move the switches).

## 5. Open questions

1. HIP's exact rule (the gfx12 report's open question 2): whether the pre-fix wait was rejected because the
   recording stream was capturing at the wait (reading A - this fix's comment and the test take it as the one the
   log supports) or because the event's last record happened inside a capture (reading B), and whether a rejected
   wait really poisons the open capture (the log's MMVQ line says it does).  The fix is written to be legal under
   both readings (commit_watch_test pins both); the question decides whether any retry-style fix could ever work -
   it decides none can, if the poisoning is real.
2. Whether the race ever fired on a CUDA host (§4 item 4 answers it on real traffic).
3. The crash log itself (plans/q1/gfx12-ckpt-capture/crash-mortar-0017.log) is not in the worktree or its history;
   the manager should confirm its lines match REPORT-gfx12-ckpt-capture.md §1's reconstruction (its open question
   1, still open here).
4. The four rows' speed share on the 9070 XT - unmeasured, the A/B owed (§4 item 5; unchanged by this fix).
5. The 1.3.8 CHANGELOG/release-notes bullet: this branch adds none (the plan's scope is code-only); it lands
   wherever 1.3.8's notes are written.

## 6. Record

Commits on saguaro/q1-ckpt-commit-event (each names its files; no attribution trailers), on the fast-forwarded
base fcea245180 (v1.3.7-rc7):

- ab4ad5cdf3 - the fix: verify.hpp (the watch_ stream and watch_ev_ event) + verify.cpp (commit_deferred's watch
  path and fallback, ~Verifier's destroy).
- d2db8e9ebe - the test: tests/core/commit_watch_test.cpp + engines/qfn/CMakeLists.txt (ctest #71).
- (this report) - force-added past the shared info/exclude that names REPORT-*.md, the house way.

serve/qfn_engine.py untouched (the generated-file rule moot; engines/qfn/serve/server.py untouched too).  No locks,
threads or stdout lines added (the watch path is two host-side runtime calls and one stream-ordered wait per
deferred commit).  No secrets; no paths outside the worktree; no GPU; no sub-agents; no questions asked; relative
paths only; scratch/ holds the build (scratch/build-ckpt) and the ASan binary (git-ignored).