# REPORT-metal-slot-watchdog (1.3.7 BLOCKER, Mac) - the Metal slot decode beats issue #29's watchdog again

Base: saguaro/q1-metal-slot-watchdog, the worktree's HEAD at the run's start - 1.3.7-rc1 (da6bf91c61) plus the
slot-picture-saves range (2b2a634c54..cde67168cb). NOTE: the plan names saguaro/q1-rel-137 (v1.3.7-rc5) as its
base; rc5 is NOT an ancestor of this worktree (27 commits rc5 carries are not here - open question 4). The plan's
cited code is this tree's code as written: verify.cpp's three progress_beat sites were at 4057 / 5280 / 5757 here
before the fix, exactly the plan's numbers, and generate.cpp's watchdog Fire line is at 15764 against the plan's
~15766. Plan: PLAN-metal-slot-watchdog.md, carried out step by step, code-only, no GPU touched.

## The failure, and the cause confirmed

Mac production on rc4/rc5: a lone 99K-token thinking chat decoding fine at 52.3 tok/s was killed 4 times -
`saguaro serve: no progress for 60 s during a request (idle -1) - stopping the engine ... (issue #29)` at
00:08:27.420, 64 s into the answer, stage "idle -1", 0 layers served since the last finished step. Every answer
longer than the watchdog's limit (SAGUARO_WATCHDOG_S, default 60 s) died; the gate's answers are all < 25 s and
missed it.

The plan's CAUSE verified, with the sites:

- Since PLAN-solo-loop-removal (step 4) the solo decode loop is gone: `--serve` answers in batch slots
  (engines/qfn/src/program/generate.cpp:6877-6881's refusal line, :24386-24395's GEN parse - "a request of more
  than one token decodes in a batch slot"). A lone chat's decode windows are the batch windows.
- On Metal a batch window runs to the end synchronously inside `Verifier::batch_launch_rows`'s Metal branch
  (engines/qfn/src/core/verify.cpp:4901-4919: `window_run_rows` then `window_commit_rows`), and
  `Verifier::batch_poll`'s Metal branch - :5203-5207 before this change, now :5209-5218 - was
  `++windows; batch_ended(); return 1;` - no `progress_beat()`. `Verifier::run`'s Metal branch (:3637-3641 before
  the change) returned `window_run`'s result before the CUDA body's tail - the CUDA tail beats
  (progress_at("decode") + progress_beat(), :4062-4063). So neither Metal window site beat.
- The serve loop's own beats stop at the admission's end: the slot prompt read beats per chunk
  (generate.cpp:21342-21343, :22238-22239), the GEN 1 first-token round beats per token (:27857), and then the
  decode - on Metal - beat nowhere. The watchdog's last beat was the read's last chunk; 60 s of decoding later it
  fired. The stall report's "idle -1" is the stage the serve loop last set (BusyScope's neighbour lines,
  generate.cpp:23970-23981: the request's scope sets "request", the pump's quiet end sets the engine's beats aside
  and `where` stays whatever the last progress_at left - "idle" from the previous request's end, busy re-raised by
  the pump's window launches at :18995 without a progress_at of its own).
- 1.3.6's solo loop beat for the Mac's main path, as the plan said: v1.3.6's generate.cpp beat per emitted token
  in both solo loops (git show v1.3.6:engines/qfn/src/program/generate.cpp, the `std::printf("T %d\n", ...)` +
  `strata::core::progress_beat()` pairs at :27664 and :28173). 1.3.7 removed the loop and nothing beat for its
  replacement on Metal.

## DO 1 - the fix: the Metal window sites beat where their CUDA tails beat

engines/qfn/src/core/verify.cpp, both hunks inside `#if defined(SAGUARO_GPU_METAL)` (CUDA/HIP code untouched):

1. `Verifier::run`'s Metal branch (:3637-3648): `window_run`'s result now checked, and on success
   `progress_at("decode"); progress_beat();` - mirroring run()'s CUDA tail exactly (:4062-4063). A Metal window is
   the whole model's - there is no layer split's earlier stage that hands off without beating (the CUDA tail's
   `le_ < g.n_layers` hand-off at :4003 has no Metal counterpart) - so every finished window beats here, once, not
   per token. Reached by the GEN 1 first-token round (generate.cpp:27780), the main context's verify-window prompt
   read (:25967) and the CLI spec loop (:30053) on Metal.
2. `Verifier::batch_poll`'s Metal branch (:5207-5218): `progress_beat()` added after `batch_ended()` - mirroring
   batch_poll's CUDA tail exactly (`++windows; batch_ended(); progress_beat(); return 1;`, :5289-5292). On Metal
   the window has already run (batch_launch_rows runs it synchronously), so this is where it finished: one beat per
   finished window. Reached by every batch slot window kind - grouped, fast-lane and pipelined-MTP slot groups all
   launch through batch_launch_rows (generate.cpp:19000) and finish through batch_poll (generate.cpp:18775).

The slot's draft rounds and the lane catch-up need no beat of their own, as CUDA's need none: on Metal they are
synchronous rounds between those window beats - `MtpDrafter::draft_launch`'s Metal branch runs the whole round
(engines/qfn/src/core/mtp.cpp:2119-2135 -> `mtp_draft`, metal/src/engine/window.cpp:3764-3773), the lane catch-up
is `d.prefill` (generate.cpp:18631 -> mtp.cpp:1762-1767 -> window.cpp:3758-3763), bounded by the lane's
SAGUARO_FAST_LANE_MAX (96 by default) rows and the draft's 8 steps - and CUDA beats nowhere in them either (its
mtp draft waits only set the stage name, progress_at, mtp.cpp:2213/:2250). A decode window is at most
kVerifyMaxT rows; at the reported 52 tok/s a window beats every ~0.1-2 s, far inside the 60 s limit.

Commit: e56e4f0ae0.

## DO 2 - the audit: the other 1.3.7 Metal request paths already beat

Each path the plan named, checked for the same missing beat (all shared host code - the beats run on Metal):

- Slot prompt read: BEATS. The admission's per-chunk callback - generate.cpp:21342-21343 (adm_run's read) and
  :22238-22239 (make_piece's pieces) - `progress_at("reading a prompt into a batch slot, done up to token", done)`
  + `progress_beat()`. On Metal the read dispatches Prefill::run -> strata::metal_engine::prompt_run
  (engines/qfn/src/prefill/prefill.cpp:7074-7084), and prompt_run_rows calls on_chunk after every chunk/window
  (metal/src/engine/window.cpp:3710-3756, all three branches). The fast-lane read needs no beat either: its rows
  ride the group windows, which beat at DO 1's batch_poll site.
- Slot drafter catch-up: COVERED by the window beats, no gap (see DO 1's paragraph - between beats, bounded, and
  CUDA beats nowhere there either). The drafter's K/V inside the read's own on_chunk (generate.cpp:21330's
  prompt_draft_kv, :22222's dr->prefill) runs before that chunk's beat.
- Slot restore from file: BEATS. The takeover restore (generate.cpp:19262-19302) and the slot-to-main copy
  (:18003-18048) go through conversation_checkpoint_restore / conversation_kv_restore, whose copies beat per copy
  (engines/qfn/src/core/conversation_copy.hpp:137, copy_nonblocking - "#2049: a parked conversation is many of
  these") and at the stream wait (:149, copy_stream_done). The RESTORE/SAVE commands carry progress_allow per moved
  block (generate.cpp:24034-24039) and an explicit allowance per blocking phase (:24041-24047); progress_allow
  beats (include/strata/core/progress.hpp:99-102). The session dir's write wait beats per moved block and allows
  the blocking flush (core/session_dir.cpp:326-339).
- Parked RAM copy: BEATS. copy_beating beats per 1 MiB slice (conversation_copy.hpp:238-249, at :246 - the #2049
  fix for exactly this watchdog on paged-out checkpoints), used by the turn-save captures
  (core/conversation_state.cpp:430-434, :523); the park stage itself brackets with progress_at + progress_beat
  (generate.cpp:13332-13333).

No gap found in any of the four; no code owed beyond DO 1.

## DO 3 - the CUDA/HIP slot paths beat on every window kind (listed; code unchanged)

The beat sites in engines/qfn/src/core/verify.cpp (line numbers at this branch's HEAD), and the window kinds that
reach them:

- Solo window - `Verifier::run`'s CUDA tail, verify.cpp:4062-4063 (`progress_at("decode")` + `progress_beat()`;
  the layer split's earlier stages hand off at :4003 without one, as designed). Reached by: the main
  context's verify-window prompt read (generate.cpp:25967), the GEN 1 first-token round (:27780) and the CLI spec
  loop (:30053). Per-token beats beside it: generate.cpp:27857 (the GEN 1 round's T-line loop), and the CLI's
  spec loop sets only stage names (progress_at, :29930/:30130) - its windows beat at :4062-4063.
- Batch window - grouped, fast-lane and pipelined-MTP slot groups - `Verifier::batch_poll`'s tail,
  verify.cpp:5289-5292 (`++windows; batch_ended(); progress_beat()`). All three kinds launch through
  batch_launch_rows (generate.cpp:19000; the fast-lane's rows are the group's lane members, fl_verdict at
  :18436-18514 reads their picks) and finish through batch_poll (generate.cpp:18775). The external-serving paths
  (SAGUARO_PIPED_CONCURRENT / SAGUARO_STAGE_SERVE's batch_serve, verify.cpp:5147-5205) serve doorbells only;
  completion - and the beat - stays batch_poll's. Error paths return -1 without a beat, as before (a failed window
  is not a finished one).
- Pipelined window - `Verifier::pl_finish`, verify.cpp:5768 (`progress_beat()`), the main context's pipelined
  prompt read (--pipeline-windows on a layer split; read_windows_pl, generate.cpp:25879/:25898, and pl_drain's
  :12508). Its per-window waits name the stage (progress_at, verify.cpp:3822/:3850/:3897/:3968/:3992) and the
  per-layer service ticks (progress_tick, :5697 area); the beat is pl_finish's.
- HIP takes the same sites: the only split in these functions is the Metal branch at each one's head
  (`#if defined(SAGUARO_GPU_METAL)`); SAGUARO_USE_HIP / SAGUARO_HIP_GFX906 compile the same CUDA tails above -
  the batch path's completion code carries no HIP guard of its own (the file's HIP guards are at the kernel and
  include level, e.g. run()'s launch at :3974). No HIP-specific window completion path exists.

No gap found on CUDA/HIP; their code is unchanged (the diff is two Metal-guard hunks, verified by the diff and by
the Metal-world compile below leaving the CUDA arms byte-identical).

## DO 4 - the test: a fake Metal slot loop over the engine's real progress()

engines/qfn/tests/core/watchdog_test.cpp (the plan's "watchdog_test or a new CPU test" - extended, header-only,
CPU, no device, no threads): two blocks over the engine's real `progress()` global, sampled the way the serve
loop's watchdog thread samples it (a new `live()` helper mirroring generate.cpp's sample lambda):

- The fixed loop: generate.cpp's pump shape over a Metal stage - launch a window (busy on, no beat: the launch is
  not a finished step), the window runs, batch_poll reports it finished - the fix's `progress_beat()`, the loop's
  only beat - the verdict, the next window. 120 windows a second of simulated decoding, past twice the 60 s
  watchdog: every tick Keep, 120 s in and the request's end (busy off, stage "idle") Keep.
- The contrast - the pre-fix Metal (batch_poll's branch returning after batch_ended() with nothing beating): the
  same loop without the per-window beat fires at the limit - the 1.3.7-rc5 Mac's failure, pinned.

Commit: 3648b0d05d.

## DO 5 - the gate: a long-answer step on every host

- tools/qwen4/long_answer_check.py (new): served_smoke.py's server lifecycle (the install's own run config copied
  with only its port, log and saved-conversations moved; the install's own server.py on the gate's own port), then
  ONE long answer - thinking on, max_tokens 6000 by default (`--max-tokens`; the plan: ~6000, or a prompt that
  makes it think > 90 s on the Mac - at the reported 52 tok/s the whole budget is ~115 s of decoding) - and the
  engine log scanned after it for the watchdog's "no progress for" line (the server appends the engine's stderr to
  the config's log, serve/server.py:1777-1783's spawn; the scan reads from the log's size before the request). The
  answer not coming back finished is a FAIL too (an engine the watchdog ended fails its request). The prompt is the
  plan's "makes it think" kind (an exhaustive history-of-mathematics ask); the budget, not the prompt, caps the
  answer. A host that answers 6000 tokens in well under the limit passes trivially - the step is for the hosts and
  engines that answer slowly, the Mac first.
- tools/release_gate.py: the new `long-answer` step after `restart-saves` on every host (steps_for; the win host's
  steps_for_win carries the same step behind its nvidia-smi gate, SKIP - and pass - on the cardless VM). It is a
  model step (MODEL_STEPS): the cards are claimed and production cleared around it on mangonel / mortar / Paul's
  box exactly as around the other model steps (gate-prod-stop, gate-inflight-check), the Mac never wrapped. The
  `--long-tokens` knob (default 6000) and the module docstring's step list follow.
- tools/test_release_gate.py: the pins follow - STEP_NAMES / WIN_STEP_NAMES, the model-step membership in the
  prod-clear and in-flight-wait tests, Paul's hold pairs (six with --load, long_answer_check.py among the held
  tools), the new step's command and the knob (Linux + win).

Commit: 078b1648ee.

## Off-card checks run here (CPU only, one at a time; no GPU touched)

- Metal-world syntax check of the touched file, the house recipe (the metal-slot-draft-null review's):
  `g++ -std=c++20 -fsyntax-only -x c++ -DSAGUARO_NATIVE_EXPERTS=1 -DSAGUARO_GPU_METAL=1 -DSTRATA_VERSION='"0.1.48-metal"'
  -I engines/qfn/metal/include/metal_compat -I engines/qfn/metal/include -I engines/qfn/include -I engines/qfn/src/core
  -I engines/qfn/third_party/ggml engines/qfn/src/core/verify.cpp` -> exit 0, no diagnostics
  (scratch/metal-syntax/verify_syntax.log). verify.cpp is a Metal host source (engines/qfn/metal/CMakeLists.txt:97).
- `scratch/metal-syntax/check.sh`: not present (scratch/ was empty at the run's start) - nothing to run.
- `python3 tools/check_non_linux.py` -> rc 0, 30 of 31 sources PASS, 1 skipped (core/mtp.cpp: needs a llama.cpp
  checkout; not modified here).
- `python3 -m unittest tools.test_release_gate` -> 112 tests, OK (the new step's generation, the win step's, the
  prod-clear membership, Paul's holds, bash -n over every generated script of every host).
- watchdog_test: built standalone (`g++ -std=c++20 -Wall -Wextra -I engines/qfn/include
  engines/qfn/tests/core/watchdog_test.cpp`, scratch/metal-syntax/watchdog_test) -> "watchdog_test: ok", rc 0;
  again under `-fsanitize=address,undefined` -> rc 0. (The CMake target engines/qfn/CMakeLists.txt:1982-1984 builds
  the same source; a full engine configure needs the GPU toolchains and is the manager's.)
- py_compile of release_gate.py, test_release_gate.py, long_answer_check.py -> OK; long_answer_check.py --dry-run
  on a synthetic config (scratch/metal-syntax/fake-cfg.json, --work under scratch/) -> rc 0, the config copy and
  the server line as served_smoke's; the stall-log scan exercised directly (a stall line before the offset: seen;
  after it: not; a missing log: no raise).
- `nvcc -fsyntax-only`: not possible here - no nvcc on this box (checked). The diff is inside
  `#if defined(SAGUARO_GPU_METAL)`, so the CUDA/HIP arms are byte-unchanged by construction; the card box's
  compile is formality (listed below).

## GPU tests left to the manager (none run here - no GPU touched)

1. The Metal engine build on macOS (the qfn-metal CI job): the off-card check above is g++'s Metal world, not the
   real Metal toolchain - the engine must compile with the fix (verify.cpp's two hunks).
2. The Mac gate - the real test: `python tools/release_gate.py mac <ref>`, which now carries the long-answer step
   (or by hand: load the model, one chat with thinking on and max_tokens 6000, watch the engine log). Pass = the
   answer comes back and no "no progress for" line in the engine log.
3. The original failing scenario on the Mac: a lone 99K-token thinking chat, max_tokens 65536 - decoding must run
   past 60 s (the reported 52 tok/s, ~3190 tokens in 64 s) with no watchdog kill; the stall report's "idle -1"
   stage should not reappear mid-answer.
4. nvcc -fsyntax-only on engines/qfn/src/core/verify.cpp on a box with the CUDA toolkit (this box has none) -
   formality: both hunks are Metal-guarded, the CUDA arms byte-unchanged.
5. Optionally, the CUDA/HIP engine rebuilds (mangonel / mortar / Paul's box): formality, no behaviour change owed.

## Open questions

1. The conc_serving doorbell thread on Metal (pre-existing, out of this plan's scope, flagged): with
   SAGUARO_SLOT_ADMIT on (the default), adm_run sets conc_serving and spawns the doorbell thread
   (generate.cpp:22846-22888), which calls vk.batch_serve whenever batch_busy() (b_running_). batch_serve has no
   Metal branch: on Metal its loop breaks at once (b_steps_ is never set - the Metal batch_launch_rows stores only
   b_ar_), but its head writes `*h_flag_ = 1` when b_ar_ && PLE ready && ple_stage() (verify.cpp:5156-5159), and
   h_flag_ is never allocated on Metal (init returns at verify.cpp:848-852 before the CUDA host flags). ple_stage()
   is true on Metal (lb_=0, le_=n_layers); whether b_ar_ (all-resident, verify.hpp:626's ar_on()) can be true on a
   Mac depends on the expert-cache config - production running at 52 tok/s suggests it cannot, or the thread never
   catches b_running_ (true only between the synchronous launch and the next poll). Not touched here; the Mac's
   gate would show it (a null write would crash, not stall).
2. The `windows` counter: run()'s CUDA tail increments it (:4061) and batch_poll's Metal branch did before this
   change; run()'s Metal branch still does not (stats only - the batch paths' BSTAT reads the batch verifiers').
   Left as found (the plan's scope is the beats); noted for whoever pins Metal's window stats.
3. The Mac's gate is the real test of the beat sites: no CPU test can exercise a Metal window (the plan says so;
   the fake-loop test pins the beat PATTERN the sites produce, and the release gate's long-answer step is the
   end-to-end check on every host).
4. The plan's base vs this worktree: the plan names saguaro/q1-rel-137 (v1.3.7-rc5); this worktree's branch is
   1.3.7-rc1 plus the slot-picture-saves range, and rc5 is not an ancestor of it (rc5 carries 27 commits not here,
   this branch 7 not in rc5 - the slot-picture-saves range and this run's three). The plan's cited code is this
   tree's code as written (verify.cpp's beat sites at the plan's exact numbers 4057/5280/5757 before the fix;
   generate.cpp's watchdog within two lines of the plan's ~15766), so the fix applies here as carried - but the
   branch is owed a rebase or a cherry-pick onto q1-rel-137 before it reaches rc5's tree, and the Mac's gate
   should run the rebased branch (the manager's call; nothing here touches rc5's own commits).

## Hygiene

Three commits, each touching exactly its named files (e56e4f0ae0 verify.cpp; 3648b0d05d watchdog_test.cpp;
078b1648ee release_gate.py + test_release_gate.py + long_answer_check.py); no attribution trailers; serve/qfn_engine.py
untouched (the generated-file rule moot - no engine-side Python); no locks, threads or stdout lines added (the
beats are the engine's existing progress counters; the gate step's output is the tool's own lines); PLAN untracked
as the house way; this REPORT force-added by named path past the shared info/exclude that names REPORT-*.md
(check-ignore rc 0, the house way); scratch/ stays untracked (scratch/metal-syntax/: the syntax log, the test
binaries, the fake config and work dir); no paths outside the repo read or written by any command (the one lapse -
long_answer_check.py's --dry-run defaulting its work dir to a tempfile.mkdtemp under /tmp before I passed
--work - created one empty temp dir, no data; every later run stayed under scratch/); no GPU, no engine, no
nvidia-smi; no sub-agents; relative paths only, no cd, no git stash, no git add -A.