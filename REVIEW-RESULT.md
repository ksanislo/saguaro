# REVIEW-RESULT - metal-slot-watchdog (the 1.3.7 Mac BLOCKER: the Metal slot decode never beat issue #29's watchdog)

**Verdict: MERGE.**

Scope: `git diff cde67168cba1de508992100b75664a22f5af2f84..HEAD` - 4 commits (e56e4f0ae0 verify.cpp, 3648b0d05d
watchdog_test.cpp, 078b1648ee release_gate.py + test_release_gate.py + long_answer_check.py, cc94da4364 the REPORT),
6 files, +568/-19 - read-only against PLAN-metal-slot-watchdog.md and REPORT-metal-slot-watchdog.md. **No correctness
bug.** The fix beats the engine's real progress() exactly where the CUDA tails beat - one beat per finished Metal
window, never per token, never on a failed window - and nowhere else; both verify.cpp hunks sit inside
`#if defined(SAGUARO_GPU_METAL)` so every non-Metal translation unit is byte-identical by construction. The report's
central claims all verified at the cited lines, including the pre-fix base's beat sites (4057/5280/5757), the
pre-fix Metal batch_poll's missing beat, and v1.3.6's solo-loop beats (27664/28173). No findings at nit level or
above; five INFO observations (section 7), the most substantive being a commit-count error in the report's open
question 4 (INFO-1) that slightly changes the manager's rebase picture. The report's GPU-test list (section 9)
stands as written; nothing was run on a GPU here.

## 1. The fix, verified hunk by hunk (verify.cpp at HEAD)

- **`Verifier::run`'s Metal branch (3637-3647)** - the old `return window_run(...)` became a checked result: failure
  returns false with no beat (the window did not finish - the CUDA tail's contract, and the batch side's error paths
  at 5238/5243/5265/5270/5279/5282/5285 likewise beat nothing), success beats `progress_at("decode")` +
  `progress_beat()` (3644-3645) - mirroring run()'s CUDA tail (4061-4063) exactly, including the stage name. The
  layer-split hand-off the CUDA tail has at 4003-4007 (`le_ < g.n_layers` → next stage, no beat there, the next
  stage's own tail beats) has no Metal counterpart - a Metal window is the whole model's (init at 848-852 returns
  the single Metal window) - so beating on every finished window is right, once, not per token. Reached by exactly
  the three `Verifier::run` call sites the report names: the GEN 1 first-token round (generate.cpp:27780, whose
  T-line loop keeps its own per-token beat at 27857 - shared host code, the same double-beat CUDA's GEN 1 has),
  the main context's verify-window prompt read (25967) and the CLI spec loop (30053).
- **`Verifier::batch_poll`'s Metal branch (5209-5218)** - `progress_beat()` added after `batch_ended()`, the CUDA
  tail's exact order (`++windows; batch_ended(); progress_beat();`, 5289-5291). The beat lands where the window
  finished: Metal's `batch_launch_rows` runs `window_run_rows` synchronously (4914) and sets `b_running_` only on
  success (4917), and `batch_ended()` (verify.hpp:281) is called from batch_poll and nowhere else in the tree - so
  every launched Metal window's first poll beats exactly once; a failed launch never sets `b_running_` and the
  pump returns before polling (generate.cpp:19001-19004); a poll with nothing running returns at 5208 without a
  beat. Both call sites are single: `batch_launch_rows` at generate.cpp:19000, `batch_poll` at 18775 - the pump's
  one launch and one poll per window, so one beat per finished window for every slot window kind (grouped,
  fast-lane, pipelined-MTP all launch through 19000). The deferred commit (`commit_deferred`, 5059-5068) runs
  after the poll's beat - bounded host-side work between beats, as CUDA's draft waits and the lane catch-up are
  (mtp.cpp:2150-2167's Metal draft branch runs `mtp_draft` synchronously, bounded by the drafter's 8 steps; the
  draft waits set only the stage name, mtp.cpp:2213/2250 - no beats there on CUDA either).
- **The watchdog side** - the Fire line is generate.cpp:15764 (the plan's ~15766; the report's number is exact);
  the sample lambda (15730-15734) reads `p.beats`/`p.busy` once a second; `WatchdogState::tick`
  (progress.hpp:139-162) resets on any beat movement and Fires only a busy request quiet past the limit with no
  allowance. The beats added are the lock-free relaxed atomics of progress.hpp:65-73 - no lock is taken anywhere
  in the diff, nothing nests, no new thread, no new C++ stdout line (the beats are counter increments; the
  GEN 1 T-lines and BSTAT lines are untouched).
- **The cause the fix addresses, verified** - pre-fix (base cde67168cb): verify.cpp's beats sat at 4057 (run's CUDA
  tail, with progress_at at 4056), 5280 (batch_poll's CUDA tail), 5757 (pl_finish) - the plan's exact numbers -
  and Metal's batch_poll branch was `++windows; batch_ended(); return 1;` with nothing beating, Metal's run branch
  returned `window_run`'s result before the CUDA tail; the serve loop's beats stop at the admission's last chunk
  (generate.cpp:21342-21343, 22238-22239) and the pump re-raises busy at 18995 without a progress_at, which is
  the stall report's "idle -1" (BusyScope's destructor sets "idle", 23970-23981). v1.3.6 beat per emitted token in
  both solo loops (`printf("T %d\n")` + `progress_beat()` pairs at exactly 27664 and 28173 - verified with
  `git show v1.3.6:engines/qfn/src/program/generate.cpp`); 1.3.7's solo-loop removal (the refusal at
  generate.cpp:6877-6881, the GEN parse at 24386-24395) left the replacement unbeaten on Metal. The fix's beat
  cadence - a window at most kVerifyMaxT rows, ~0.1-2 s at the reported 52 tok/s - sits far inside the 60 s limit.

## 2. DO 2 - the audit's four paths, verified at the cited lines

All four already beat; no code owed, as the report says: slot prompt read - the per-chunk callback beats
(generate.cpp:21342-21343 adm_run, 22238-22239 make_piece, `progress_at("reading a prompt into a batch slot...")`
+ `progress_beat()`); slot drafter catch-up - covered by the window beats (section 1; bounded, synchronous, and
CUDA beats nowhere in them either); slot restore from file - the takeover restore (generate.cpp:19262-19302) and
the copies beat per copy (conversation_copy.hpp:137 copy_nonblocking's stream-sync beat, :149 copy_stream_done)
and the RESTORE/SAVE commands carry `progress_allow` per moved block and per blocking phase (generate.cpp:24033-24039
`moving`, 24041-24047 `blocking`; progress_allow beats, progress.hpp:99-102); the session dir's write wait beats
and allows per moved block (session_dir.cpp:325-340 `wait_write_locked`); parked RAM copy - `copy_beating` beats
per 1 MiB slice (conversation_copy.hpp:238-249, the beat at :246) and the park stage brackets with progress_at +
progress_beat (generate.cpp:13331-13334 ParkStage).

## 3. DO 3 - the CUDA/HIP listing, verified; their code is unchanged

- Solo window - run()'s CUDA tail: `++windows; progress_at("decode"); progress_beat();` (verify.cpp:4061-4063);
  the layer split's hand-off at 4003-4007 passes without one, as designed.
- Batch window - batch_poll's CUDA tail: `++windows; batch_ended(); progress_beat();` (5289-5291); error paths
  return -1 without a beat (5238/5243/5265/5270/5279/5282/5285) - a failed window is not a finished one. The
  external-serving paths (batch_serve, 5147-5205) serve doorbells only; completion stays batch_poll's.
- Pipelined window - pl_finish's `progress_beat()` (verify.cpp:5768 - the report's citation is exact); the
  per-window waits name the stage (progress_at) and the beat is pl_finish's.
- HIP takes the same sites: the only split in these functions is each one's Metal branch head; SAGUARO_USE_HIP /
  SAGUARO_HIP_GFX906 compile the same CUDA tails. No HIP-specific window completion path exists.
- The diff is two Metal-guard hunks (verified in the diff text: both hunks lie between `#if defined(SAGUARO_GPU_METAL)`
  and `#endif`), so the CUDA/HIP arms are byte-unchanged by construction - the non-Metal preprocessor output is
  identical, which is the feature-OFF guarantee for the engine. (nvcc is not on this box - `which nvcc` rc 1 - and
  the report says the same; the card box's compile is formality.)

## 4. DO 4 - the test (watchdog_test.cpp), verified

The two new blocks (229-249, 254-264) run over the engine's real `progress()` global through a `live()` helper
(34-37) mirroring generate.cpp's sample lambda field for field (beats, busy, ticks, allow_until; no file tier, no
state-D threads). The fixed-loop block beats once per simulated window - the exact call the fix adds - for 120 s,
past twice the 60 s limit: every tick Keep, the request's end (busy off, "idle") Keep. The contrast block is the
pre-fix Metal (nothing beating): Fire at the limit - the rc5 Mac's failure pinned. Both directions of
`WatchdogState::tick` are exercised, and the block ordering is safe: every earlier block uses synthetic samples
(`samp`), only the new blocks touch the global, and busy is restored to false at each block's end. The CMake target
is the existing one (engines/qfn/CMakeLists.txt:1982-1984). Built and run here: "watchdog_test: ok", rc 0 - again
under `-fsanitize=address,undefined`, rc 0. The test pins the beat PATTERN, not verify.cpp's Metal branch itself -
no CPU build can compile that branch (no Metal toolchain on Linux); the report says so openly (open question 3) and
the plan's own words ("a fake slot loop that only beats through the new Metal call sites keeps the watchdog quiet
past 60 s") are met as written. The end-to-end exercise of the real sites is the gate's long-answer step (section 5).

## 5. DO 5 - the gate step, verified

- tools/qwen4/long_answer_check.py (new) follows served_smoke.py's established pattern line for line where it
  matters: the config copy moves only port/log/session-dir (104-109, vs served_smoke.py:185-188), `api_key` is
  popped and never printed (106), `cards_held`/`load_failure` are the smoke's (57-76), the server lifecycle is the
  smoke's (health wait 123-140, Popen with its own process group 119, the same finally/cleanup 180-186). The
  verdict is the plan's: ONE long answer (thinking on, `chat_template_kwargs.enable_thinking`, max_tokens from
  --max-tokens, default 6000 - the plan's ~6000; 146-148), then the engine log scanned from the pre-request offset
  (143-144) for the watchdog's own words "no progress for" (48, 79-86) - and the answer not coming back finished
  is a FAIL too (158-164: an engine the watchdog ended fails its request). The scan's offset logic was exercised
  directly here: a stall line before the offset unseen, after it seen, a missing log returns [] without raising.
  The log scanned is the right one: the server appends the engine's stderr to the config's log (serve/server.py:1776
  opens it append, 1781-1783's Popen carries `stderr=self.log`), and nothing else in the tree prints "no progress
  for" into it (the server's own stall watchdog words differ; the CLI's line at generate.cpp:29829 never runs under
  --serve).
- tools/release_gate.py: the step lands after restart-saves in steps_for (205) for every non-win host - the Mac
  included, and _clear_around never wraps the Mac (152-157), as the report says - and in steps_for_win (890) behind
  `_win_gpu_gate("long-answer")` (1142-1150), the cardless VM's SKIP-and-pass. MODEL_STEPS (154), the module
  docstring's step list (34-37) and the main() print (1466) all carry it; `--long-tokens` (1411-1413, default 6000)
  reaches both hosts' scripts; it is a model step, so the cards are claimed and production cleared around it
  (gate-prod-stop/gate-inflight-check) exactly as around the other model steps.
- tools/test_release_gate.py: the pins follow - STEP_NAMES/WIN_STEP_NAMES (36, 39-40), knobs' long_tokens (49),
  the new LongAnswerStep class (command, --config/--root/--port, the 6000 default and the 3000 override, the port
  knob), the prod-clear CLAIM membership and the gate_metrics_idle wait (338-341, 436), Paul's hold pairs 5→6 with
  long_answer_check.py among the held tools (529-534), the win card-gate and command pins (752-756, 811-814).
  Ran here: 112 tests, OK.

## 6. Feature OFF, locks/threads/stdout, generated file, paths, secrets

- Feature OFF: the engine's non-Metal builds are byte-identical (section 3's guard argument). The gate's new step
  is the plan's explicit ask ("add a step (all hosts)"), not a behaviour change to anything existing; the other
  steps' generated scripts are untouched apart from the additions pinned by the tests.
- Locks/threads/stdout: no new lock (progress_beat/progress_at are relaxed atomics, progress.hpp:65-73 - nothing
  acquires, nothing can nest), no new thread, no new C++ stdout/stderr line; the Python tool's lines are its own
  process's.
- Generated file: serve/qfn_engine.py - empty diff (verified); verify.cpp is a source file, not generated.
- Paths outside the repo / secrets in the diff: none new. The only /tmp in the added lines is the smoke tools'
  established mkdtemp workdir convention (INFO-3) and the test's pin of the pre-existing paul.hold mechanism;
  api_key is popped, never printed; no credential, key or host path beyond the existing conventions.

## 7. Findings (none at nit level or above; all INFO)

- **INFO-1 - the report's open question 4 miscounts the branch's commits.** It says "this branch 7 not in rc5 -
  the slot-picture-saves range and this run's three". Actually: `git rev-list --count HEAD ^v1.3.7-rc5` = 4 (this
  run's three code commits + the REPORT commit), and the slot-picture-saves range is ALREADY in rc5 - the merge-base
  of HEAD and v1.3.7-rc5 is cde67168cb, that range's own tip (= branch saguaro/q1-rel-137), and 2b2a634c54 is an
  ancestor of rc5. The plan's "saguaro/q1-rel-137 (v1.3.7-rc5)" conflates the branch (cde67168cb) with the tag
  (57a817ceee, which carries 27 commits not here). The substantive conclusion stands - rc5 is not an ancestor, the
  branch is owed a rebase or cherry-pick onto rc5's tree before the Mac's gate runs it - but the rebase carries
  this run's 4 commits, not 7, and nothing from the slot-picture-saves range needs carrying.
- **INFO-2 - run()'s Metal branch does not increment `windows`** (verify.cpp:3640-3646) where the CUDA tail does
  (4061). Stats-only and pre-existing (the base's Metal branch did not increment either - the diff does not
  regress it); BSTAT and the stat lines read the batch verifiers' counters (generate.cpp:16439, 22915, 26442),
  and batch_poll's Metal branch does increment (5214). The report discloses it (open question 2) and the plan's
  scope is the beats; leaving it is the right scope discipline - noted so whoever pins Metal's window stats finds
  it here first.
- **INFO-3 - long_answer_check.py's default workdir is a `tempfile.mkdtemp` under /tmp** (long_answer_check.py:102)
  and the gate step does not pass --work (release_gate.py:700), so gate runs put the server's work files in
  /tmp/qwen4-long-*. That is served_smoke.py's established pattern for exactly these test servers
  (served_smoke.py:182, :202 - same invocation shape from the gate), so it is the house convention, not a new
  deviation; the report discloses the one /tmp directory its own dry-run created before --work was passed (empty,
  no data). Recorded for completeness.
- **INFO-4 - the test pins the pattern, not the site.** watchdog_test.cpp's blocks cannot compile verify.cpp's
  Metal branches off-card (no Metal toolchain on Linux); they exercise the real progress()/WatchdogState with the
  beats' exact call pattern, and the real sites get their first end-to-end exercise on the Mac's gate (section 9's
  items 1-3). The report states this openly (open question 3); the plan's DO 4 asked for the fake-loop test and
  got it.
- **INFO-5 - the report's open question 1 (the conc_serving doorbell thread on Metal) describes the code as it
  stands**: the thread and conc_serving at generate.cpp:22846-22888, batch_serve's head writing `*h_flag_ = 1`
  when b_ar_ && ple.ready() && ple_stage() (verify.cpp:5155-5159), and Metal's init returning at 848-852 before
  the CUDA host flags are allocated - so h_flag_ is null on Metal. Pre-existing, outside this plan's scope, and
  the report's reading is right: if it fired it would crash (a null write), not stall, so the Mac's gate would
  show it immediately. Not a finding against this diff; flagged so it is not lost.

## 8. Off-card checks run here (CPU only, one at a time; no GPU touched)

- watchdog_test built standalone (`g++ -std=c++20 -Wall -Wextra -I engines/qfn/include`) → "watchdog_test: ok",
  rc 0 (scratch/review/watchdog_test); again under `-fsanitize=address,undefined` → rc 0 (scratch/review/watchdog_test_asan).
- Metal-world syntax check of the touched file, the house recipe:
  `g++ -std=c++20 -fsyntax-only -x c++ -DSAGUARO_NATIVE_EXPERTS=1 -DSAGUARO_GPU_METAL=1 -DSTRATA_VERSION='"0.1.48-metal"'
  -I engines/qfn/metal/include/metal_compat -I engines/qfn/metal/include -I engines/qfn/include -I engines/qfn/src/core
  -I engines/qfn/third_party/ggml engines/qfn/src/core/verify.cpp` → rc 0, zero diagnostics (scratch/review/verify_syntax.log).
- `scratch/metal-syntax/check.sh`: not present (confirmed) - nothing to run, as the report says.
- `python3 -m unittest tools.test_release_gate` → 112 tests, OK.
- `python3 -m py_compile` of release_gate.py, test_release_gate.py, long_answer_check.py → OK.
- `python3 tools/check_non_linux.py` → rc 0, 30 of 31 PASS, 1 skipped (core/mtp.cpp: needs a llama.cpp checkout;
  not modified by this diff).
- long_answer_check.py `--dry-run` on a synthetic config with --work under scratch/review/ → rc 0, the config copy
  (port/log/session-dir moved, api_key popped) and the server line as served_smoke's; the stall scan exercised
  directly (before-offset line unseen, after-offset seen, missing log → [] no raise).
- `nvcc -fsyntax-only`: not possible here - no nvcc on this box (`which nvcc` rc 1), as the report says. The diff
  is inside `#if defined(SAGUARO_GPU_METAL)`, so the CUDA/HIP arms are byte-unchanged by construction.
- Ancestry checks for INFO-1: merge-base HEAD v1.3.7-rc5 = cde67168cb; `rev-list --count` both ways = 4 / 27.

## 9. GPU tests left to the manager (none run here - no GPU touched)

The report's list stands as written and complete; this review adds nothing to it:

1. The Metal engine build on macOS (the qfn-metal CI job): the off-card check above is g++'s Metal world, not the
   real Metal toolchain - the engine must compile with the fix (verify.cpp's two hunks).
2. The Mac gate - the real test: `python tools/release_gate.py mac <ref>`, which now carries the long-answer step
   (or by hand: load the model, one chat with thinking on and max_tokens 6000, watch the engine log). Pass = the
   answer comes back and no "no progress for" line in the engine log.
3. The original failing scenario on the Mac: a lone 99K-token thinking chat, max_tokens 65536 - decoding must run
   past 60 s (the reported 52 tok/s, ~3190 tokens in 64 s) with no watchdog kill; the stall report's "idle -1"
   stage should not reappear mid-answer.
4. nvcc -fsyntax-only on engines/qfn/src/core/verify.cpp on a box with the CUDA toolkit - formality: both hunks
   are Metal-guarded, the CUDA arms byte-unchanged.
5. Optionally, the CUDA/HIP engine rebuilds (mangonel / mortar / Paul's box): formality, no behaviour change owed.

Plus the manager's own call from INFO-1: the branch is owed a rebase or cherry-pick onto v1.3.7-rc5's tree (this
run's 4 commits) before the Mac's gate runs it there, and the gate should run the rebased branch.

## 10. Hygiene

Four commits, each touching exactly its named files (verified with git show --stat: e56e4f0ae0 verify.cpp;
3648b0d05d watchdog_test.cpp; 078b1648ee the three tools files; cc94da4364 the REPORT); no attribution trailers
(grep clean); serve/qfn_engine.py untouched (the generated-file rule moot); no locks, threads or stdout lines added
by the C++ change; PLAN untracked as the house way (the shared info/exclude names it at line 1154), REPORT
force-added by named path past the exclude that names it at line 1155 (check-ignore --no-index rc 0, verified);
the working tree was clean at the review's start; no paths outside the repo read or written by any command of this
review (scratch files under scratch/review/ only: the test binaries, the syntax log, the fake config and work dir);
no GPU, no engine, no nvidia-smi; no sub-agents; relative paths only, no cd, no git stash, no git add -A.
REVIEW-RESULT.md is the only file written and committed, force-added past the shared info/exclude that names it at
line 42 (the house way, as the previous run's REVIEW-RESULT commit cde67168cb did); nothing else edited or
committed.