# REVIEW-RESULT - gl-pictures-141 (Glimmer reads pictures and video through the model host)

VERDICT: FIX-FIRST

Review of `git diff 8ccd713919..HEAD` (6 commits: the five numbered steps plus the report) against
PLAN-gl-pictures-141.md, REPORT-gl-pictures-141.md, ref/RULES.md (its no-card rule holds here), the plan's
binding references (ref/REPORT-gl1-5-vision.md, ref/DECISIONS-ken-glimmer.md Q9/Q10 and R1's order) and the
base's own review (8ccd713919's N5/O2, both of which this job answers). Every plan item is done and every
test count and build result reproduces - I re-ran the whole named check set myself at HEAD, CPU/compile only,
one at a time, no GPU (logs under scratch/review/): the seven C++ modules pass at the report's exact counts
(glm_tower_test 39, glm_vision_test 232, glimmer_model_test 136, host_place_test 224 checks; host_pictures_test
both seats, host_loop_test, nemochonk_vision_seat_test clean), the seven Python modules pass (15/15/15/31/7/9
plus the driver's 14 over the toy), the CUDA build is rc 0 complete (glimmer's .cu kernels in, saguaro-model
linked), and the HIP syntax check with the harness's exact command is clean for gfx1201 - 655/655, the report's
per-tree counts matching line for line. The verdict is FIX-FIRST on one high-severity finding, F1: step 5's
`pic_place` takes the tower's encode mutex on the loop thread at every picture admission, so a second picture
request admitted while an encode is in flight freezes the entire host - every conversation's reads, decodes
and cancels - for the rest of that encode. It is reachable at the shipped default (parallel 2), it is a
regression (the loop never touched the tower's mutex before this step), it sits inside the plan's own
interleaved-picture scenario, and no test can see it (the toy tower's `set_gpu` is atomic). The fix is small
and named below. Three low findings and one observation follow; none is a plan-item gap, so no BLOCKED.md -
the block is code, and the manager's card checks are listed at the end.

## Plan conformance

The plan names no PLAN-UPDATE or RCA; its binding references are ref/RULES.md, ref/REPORT-gl1-5-vision.md and
ref/DECISIONS-ken-glimmer.md Q9/Q10 (R1's order rides Q9/the plan's item 5). All checked; none touched a SPEC
(SPEC-saguaro.md absent - see the Rules checked line below).

| # | Plan item (PLAN-gl-pictures-141.md) | Status | Commit / evidence |
|---|---|---|---|
| 1 | The vision program built with Glimmer's projector, started and stopped by the server as QFN's is | done (with a disclosed architectural reading - see the note) | f63545d113. `vision-glimmer` (tools/glimmer/vision/glimmer_vision.cpp + CMakeLists.txt): mtmd at the pin with `LLAMA_BUILD_MTMD=ON`, the family's `glm_vision.cpp` compiled in (the IMG1 reader, the SVE1 writer, the 4,096 cap and the grid rule are the host's own code), `cp.image_max_tokens` at the family's cap (glimmer_vision.cpp:133) and the post-encode over-cap refusal (:212-214); the QFN lifecycle (READY/ENC/QUIT, restart on death) per glm_tower.hpp:11-17. Started and stopped: by the model host's `GlimmerTower` over `glm_proc` (glm_tower.cpp:75-118 lazy start + READY width check, :40-44 QUIT), not by the Python server - the note below. The host's driver carries `--vision-exe` (host_main.cpp:410-413, serve/model_host.py:52-53); the tower loads at bind by name with the three refusals (glm_model.cpp:890-901, tested glm_model_test.cpp section J). Lifecycle tests: glm_tower_test over a fake program (real fork/exec/pipes) - cold encode, width check, non-IMG1, death + restart, 39 checks |
| 1-note | "by the server as QFN's is": QFN's reader is started by the Python server (serve/qfn_engine.py's Vision); Glimmer's is started by the host's tower, because the job joins host-pictures-141's shared step, where the host's picture step calls `tower->encode` - the program must be owned by whoever encodes | done (the reading is forced by the plan's own "join it to host-pictures-141's shared step"; disclosed as invented-and-named, REPORT:85-89) | The lifecycle QFN's is - resident, one command at a time, the answer in a file, QUIT, restart - is what the plan's "as QFN's is" carries, and it is carried (glm_tower.hpp:11-17 quotes the reference). The Python server's half is the pass-through (`--vision-exe` beside `--mmproj`). Nothing here is deferred; noted so the manager sees the reading |
| 2 | Pictures, 4,096 tokens at most each | done | 4b79d90db0. The cap: `Limits::tokens_per_picture` 4,096 pinned in glm_tower_test.cpp:144; the server's `grid_tokens()` (serve/families/glimmer.py:123-159) verified a line-for-line port of `grid_for()` (glm_vision.cpp:34-79 - ratio, cap scaling, floor/ceil candidates, the tie-break, the lround fallback all match), so the span and the tower's records match by construction; over-budget pictures pre-scaled to the tower's grid with LANCZOS (glimmer.py:184-195); the read's splice (glm_model.cpp:1212-1231 - absolute positions intersected with the walk's span, wrong width refuses the read by name via prefill's catch at :1824-1829, uncovered pictures left alone); tests: glm_model_test section K (the decode differs, the wrong width refuses, the uncovered picture is the no-picture read, a span straddling two subchunks splices both), test_glimmer_pictures 15/15 |
| 3 | Video: 2 frames a second, at most 600 frames, 256 tokens a frame, ffmpeg; no ffmpeg = a clear error | done | 31dadfc026. The numbers (glimmer.py:69-71: VIDEO_FPS 2.0, VIDEO_MAX_FRAMES 600, VIDEO_TOKENS_PER_FRAME 256); ffmpeg `fps=2,scale=448:448:flags=lanczos` with `-frames:v 600`, rawvideo RGB24, `-protocol_whitelist file`, 300 s timeout, the temp file unlinked whatever happens (glimmer.py:335-354); the tail dropped, not refused (`video_frames` :86-91, min with the cap); the no-ffmpeg error names the installs (glimmer.py:316-318); the container rule (MP4/MOV/WebM/MKV/AVI only, a playlist refused - :330-333); the video marker named lazily so a picture-only request is not refused by a tokenizer that lacks it (:231-237); a video's frames are pictures - no C++ changed. Tests: test_glimmer_video 17/17, real ffmpeg-made videos through the whole path, the frame cap and the command's shape mocked, the refusals named |
| 4 | Setup offers the published mmproj | done | 486cdc07e3. The default pack carries `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (tools/glimmer/models.json - size 1664293760 / sha256 7b7ccaf0... verified identical to the held_types entry it leaves), the other packs stay text only, the other repos' mmprojs stay held; `PACK_ROLES` + `host_config()` name the mmproj and the reader together or neither (tools/glimmer/setup.py:283-308); saguaro.py's `compile_vision_glimmer` / `glimmer_vision_reader` follow QFN's reader pattern (own build folder, own stamp with the backend in it, None said why when it does not compile - text only until `--setup --rebuild`); the download weighs the mmproj (test_setup_pictures 9/10 weight cases). The `--update` gap (`refresh_vision` is vision-glm's and vision-qfn's) is disclosed as a follow-up (REPORT:216-218) and is not this plan's item |
| 5 | On the RX 9070 XT and one T4 the loan does not fit beside the model: the park / CPU order must work there | done on this machine's terms - with finding F1 below | b38f8115c7. The order: `GlimmerTower::place()` (glm_tower.cpp:46-61) verified the same formula as `choose_place` (glm_vision.cpp:190-197 - free now, else the shortfall as the park's room when parkable and host RAM cover it, else the CPU) on the seat's loan; `pic_place` (host_loop.cpp:609-700) gathers the facts at admission, parks idle records oldest first then the asking one's, falls back to the CPU and goes back best-effort on a shortfall, and `restore_pics` (:702-716) returns the room when the encode lands (ok or refused); Q9's terms held - nothing resident at load, the loan counted not reserved (`peak_bytes()` = kVisionLoanEstimate, pinned in glm_tower_test.cpp:142 and glm_model_test section J so the tower and the planner cannot drift), the place per encode, reported not planned (the per-encode line). RULES:7's one line at load (host_loop.cpp:123-129) plus the per-encode line. Tests: the five park/restore cases on both seats (host_pictures_test.cpp - park-before-encode + restore, the oldest-first order across the 16->32 growth boundary, the CPU answer parking nothing, the shortfall going back, the single conversation's own K/V) and the tower's place + the backend's flip (glm_tower_test.cpp:210-259). F1 is the defect inside this step - the order's logic is right and tested; the admission path stalls the loop (below). What only a card can say is the report's (REPORT:162-198), listed at the end |
| 6 | CPU tests; the report names the card checks | done | Every item's CPU tests above, all re-run by me at HEAD and passing at the report's counts; REPORT:162-198 names the card checks (the park/CPU order on the two cards read against the per-encode line, the loan's measured replacement, the F32-accumulation KL check, the rows against the real mmproj, the reader's build on a setup machine, two chats and a saved picture chat on the real model, the multi-card mapping) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - verified at the
brief's path and by find; the plan names no SPEC rule ids).

## The checks I re-ran myself at HEAD (CPU/compile only, one at a time, no GPU)

| Check | Result | Log |
|---|---|---|
| CPU build current at HEAD (the coder's scratch/build-cpu; my target build over it) | rc 0 - "no work to do": the tree is HEAD's | direct |
| ctest glm_tower_test (step 1's lifecycle; step 5's place + the flip) | 39 checks, 0 failed | direct run |
| ctest glm_vision_test (the family's arithmetic, choose_place included) | 232 checks, 0 failed | direct |
| ctest glimmer_model_test (sections J + K over the tiny fixture) | 136 checks, 0 failed | direct |
| ctest host_pictures_test (both seats; the five new park/restore cases) | all checks passed on both seats | direct |
| ctest host_loop_test, host_place_test | passed; host_place_test 224 checks, 0 failed | direct |
| ctest nemochonk_vision_seat_test (the in-host tower under the changed seat) | passed | direct |
| serve.test_glimmer_pictures / test_glimmer_video (real ffmpeg) / test_nemochonk_pictures / test_glimmer_encoding / test_glimmer_vision / tools.glimmer.test_setup_pictures | 15/15, 17/17, 15/15, 31/31, 7/7, 9/9 - all OK | direct |
| serve.test_model_host (the driver's halves over the toy) | HostEngineTest + HostPicturesTest 14/14 with MODEL_HOST_TEST_TOY set; without it 36 skip; HostServerTest errors on the manager's card hold (see N3 - environmental, the file is not in this diff) | direct |
| CUDA build (the report's command: nvcc 13.1, sm_75, MAYA_ENABLE_CUDA=ON, the pin's ggml) | rc 0, zero error lines; the tree complete - 324 objects incl. glimmer's .cu kernels (glimmer_linear/attn/prefill, glm_tp), saguaro-model/ik2/ds4 linked; my run was incremental over the coder's full build | scratch/review/cuda-build.log |
| HIP syntax check (the harness's exact command, gfx1201, -j 16) | clean - app 2 of 2, engines/qfn 264 of 264, ggml 56 of 56, models/ 44 of 44, runtime/ 14 of 14, scratch 6 of 6, src/ 192 of 192, tests/ 75 of 75, tools/ 2 of 2 = 655/655; the report's counts match line for line; no FAIL | scratch/review/hip-check.log |

The report's numbers reproduce throughout: the diff is 29 files +2981/-65 excluding the report itself
(3219/65 with it); every test count matches my re-runs; the commit hashes and file lists match the diff.

## Findings by severity

### F1 (high - the FIX-FIRST ground): `pic_place`'s `set_gpu` blocks the loop thread for the rest of an in-flight encode - concurrent picture admissions freeze the whole host

- The lock: `GlimmerTower::encode` takes `mu_` at entry and holds it across the blocking `readline` - the
  whole encode (models/glimmer/vision/glm_tower.cpp:120-144, lock at :121, the blocking read at :132).
  `GlimmerTower::set_gpu` takes the same `mu_` (glm_tower.cpp:63-69). The mutex's own comment names only two
  contenders - "encode (the encoder thread) vs ~GlimmerTower (the host's thread)" (glm_tower.hpp:90) - and
  step 5 added a third without widening it.
- The call path: `admit()` runs on the loop thread (step() -> admit(), host_loop.cpp; admit() holds no
  other lock here) and calls `pic_place(r, rec)` at every picture admission (host_loop.cpp:347). `pic_place`
  calls `tower_->set_gpu(...)` on all three of its paths (:639 CPU, :678 the park shortfall's CPU, :687 the
  card). The encode runs on the encoder thread (`encode_loop` -> `tower_->encode`, host_loop.cpp:517), which
  holds `mu_` for the encode's duration - seconds on a card, and 15-20 s on the CPU per R1's own estimate
  (ref/DECISIONS-ken-glimmer.md:54), which is exactly the tight-card fallback this step exists for.
- The scenario: the host serves concurrent conversations - `rows_` is the parallel count (host_loop.cpp:66),
  the default is 2 (host_main.cpp:74; tools/glimmer/setup.py's `host_config(parallel: int = 2)`), and
  `pic_start` queues picture jobs on `enc_queue_` for exactly the overlap case (host_loop.cpp:480-501).
  Admit picture A, then B while A's encode runs (the same admit() loop or the next step()): B's `pic_place`
  -> `set_gpu` -> blocks on `mu_` until A's encode finishes. The loop thread is stuck inside `admit()`: no
  `read_one`, no `decode_all`, no cancel handling - for every row, every conversation, every card - for the
  rest of A's encode. New submissions queue behind it; cancels are not acted on until it ends.
- Why it is a regression and untested: before this step `admit()` never touched the tower's mutex (the loop
  only checked the done flag); the report and the header both promise the opposite of what happens - "The
  sched thread only records; the restart is the encoder thread's, so it never blocks on a program start"
  (REPORT:77; glm_tower.hpp:79-83) - true of a program start, but `set_gpu` blocks on the mutex for the rest
  of a running encode. No test can catch it: the toy tower's `set_gpu` is an atomic store with no lock
  (toy_family.hpp:66-70), and the five new host_pictures_test cases admit one picture request at a time.
- The fix (small; I did not apply it - review-only): make `want_gpu_` a `std::atomic<bool>` and have
  `set_gpu` store it lock-free; `ensure_running` keeps reading it under `mu_` as it does now (glm_tower.cpp:76,
  :82, :115-116). The per-encode semantics are unchanged - `pic_place(N+1)` may update the flag while encode
  N runs, but encode N read it at its start and encode N+1 reads it when it starts, which is the place N+1's
  `pic_place` set. `on_gpu_`/`running_gpu_` stay encoder-thread-owned. A regression test wants two picture
  requests with the first's encode gate-held: the second's admission must not delay the loop (the loop keeps
  stepping the text rows while the encode is held).

### Nits (non-blocking)

- **N1 - Windows: the child inherits the parent's pipe handles, so the documented EOF cleanup does not fire**
  (models/glimmer/vision/glm_proc.cpp:40-79). `CreatePipe` with an inheritable `SECURITY_ATTRIBUTES` plus
  `CreateProcessA(..., TRUE, ...)` (:63) hands the child duplicates of `out_read` and `in_write` beyond its
  std handles, and neither glimmer_vision.cpp nor the wrapper ever closes them. The child's duplicate of
  `in_write` keeps the stdin pipe's write end alive after the parent's `stop()` closes its own (:133-138), so
  the child's `getline` never sees the EOF that stop()'s comment ("the program's read loop ends on EOF, as
  strata_vision.cpp's does", :132) relies on - the child ends on the QUIT line (written first) or is killed
  after the 2 s wait. Bounded and Windows-only (untestable on this host; the model host's POSIX path is the
  one that runs here), but the cleanup contract the comment states does not hold on Windows: the child should
  `CloseHandle` the inherited ends it does not use.
- **N2 - the SIGPIPE comment overstates what survives into a restarted child** (glm_proc.cpp:200-207). The
  parent sets `SIGPIPE` to `SIG_IGN` after the fork, so the first child keeps the default - as the comment
  says ("execvp resets handled signals; only ignored ones would survive"). But on a restart (`ensure_running`
  starts a fresh program, glm_tower.cpp:79-91) the parent's disposition is already `SIG_IGN` at fork time, so
  the restarted child inherits it and `execvp` preserves ignored signals - the comment's "the child keeps the
  default" is true only of the first start. Harmless in effect (the child's writes then fail as EPIPE and its
  stdin EOF ends its loop), but the claim is wrong for the case the restart path exists for; a word in the
  comment, or the disposition set once at host start as the engines do (src/program/generate.cpp:1120-1125),
  would make it true.

### Observation (environmental - no action owed by this diff)

- **O1 - the report says `serve.test_model_host`'s server-level tests "skip" under the card hold; with the
  toy binary set they error** (REPORT:211-212). My runs: without `MODEL_HOST_TEST_TOY` all 36 skip (as the
  report's table says); with it set - the way the driver's halves were run - `HostServerTest.setUpClass`
  raises "the server did not come up: cards held for testing by manager" rather than skipping. The file is
  not in this diff (pre-existing behaviour), the hold is the manager's, and the driver's picture half - the
  part this job touches - passes (14/14). Noted so the manager is not surprised by an ERROR where the report
  reads "skipped" when the hold is released mid-run.

## Verified good (the brief's checklist, each first-hand)

- **Correctness beyond F1**: `place()` is `choose_place`'s formula on the seat's loan (glm_tower.cpp:46-61 vs
  glm_vision.cpp:190-197 - compared line for line; the loan difference is disclosed, REPORT:77 - the seat's
  figure is the one the planner counts, so the place agrees with the guarantee). The park order is oldest
  first with the asking one's last, the shortfall goes back best-effort and runs the CPU, the restore skips
  records a later admission already brought back and leaves an unrestorable one parked (the store's own
  semantics); a cancel leaves the room parked on purpose (host_loop.cpp:586-600 - reasoned: restoring while
  the program still holds the loan's room would overcommit the card). The splice's arithmetic is right
  (glm_model.cpp:1212-1231: absolute positions intersected with `[pos0, pos0+m)`, the width refusal reaches
  the caller as a named Status through prefill's catch at :1824-1829); the grid port is faithful (the
  tie-break, the cap scaling and the lround fallback all match `grid_for`; the test pins the two together).
  `vision-glimmer`'s parse falls back to the last-space rule after the quoted form (#480's lesson carried);
  the READY width check is NcTower's `n_out` refusal's shape; the blob/answer order matches the server's
  `all_pics` = images then frames with `starts` in the same order (glimmer.py:270, server.py:6883).
- **No nested acquire of a non-reentrant lock**: `set_gpu` calls nothing that takes `mu_`; `encode` never
  calls `set_gpu`; `pic_place` runs without HostLoop's `mu_` (admit() holds none - drain()'s lock is released
  before); `pic_start` takes `enc_mu_` after `pic_place` returns; the destructor's `mu_` -> `proc_->stop()`
  nests nothing. F1 is contention (a stall), not a deadlock - no cycle exists.
- **Threads and stdout**: every new host log line goes to stderr (host_loop.cpp:127, :640, :665, :689 - the
  engine's protocol-fd rule is untouched); the vision program's READY/OK/ERR ride its own stdout (the pipe);
  the child's stderr passes through to the host's (glm_proc.cpp:3-6, :61). The sched-thread claim's other
  half holds: the restart is the encoder thread's - `set_gpu` only flips the flag the next `ensure_running`
  reads (glm_tower.cpp:76) - so no program start ever happens on the loop thread.
- **Behaviour with the feature OFF unchanged**: a Glimmer pack without the mmproj gets no tower
  (glm_model.cpp:895 - `cfg.mmproj` empty -> null), so `tower_` is null, `pic_place` is never reached (a
  picture request is refused at admission as before) and neither new log line prints - the text path is
  byte-identical. NemoChonk: `NcTower` overrides neither `place` nor `set_gpu` (nc_vision.hpp:27-52 - the
  base defaults answer CPU/no-park and no-op; `on_gpu()` false, its card path is host-pictures-141's named
  follow-up), so its encodes run exactly as before - the only change is the two new stderr lines, and
  "runs on the CPU" is accurate for it. server.py's branch for NemoChonk is result-identical: `prep` is
  nemochonk (:6875), videos refuse before any work (:6871, the old wording), `vframes` stays empty and
  `all_pics == pics` (:6883), and nemochonk's `expand_ids` gained a documented no-op parameter
  (nemochonk.py:126-135) - test_nemochonk_pictures 15/15. `walk()`'s new parameters default to no splice, so
  the decode path is untouched (glm_model.cpp:1802).
- **Tests exercise the change; nothing weakened**: the diff's test changes are purely additive (new files;
  glm_model_test's sections J/K; host_pictures_test's five cases; the toy's place knobs). The fake program is
  a real child process (fork/exec/pipes - the lifecycle, the death and the restart are exercised, not mocked);
  the video tests run real ffmpeg; the grid test pins the port against the tower's own arithmetic; the loan is
  pinned between the tower and the planner's figure. No assertion flipped and no refusal replaced an answer
  anywhere in the range.
- **Generated files**: serve/qfn_engine.py untouched (not in the diff - verified); no generated table or
  codec is in the diff either. The CMakeLists edits are direct.
- **No paths outside the repo, no secrets**: the diff's code adds no absolute path (grepped /data, /tmp, /opt,
  /home, C:\ across all added lines - the only hits are the report's own command lines and the tests' use of
  the system temp folder for their own files, the tree's standing practice); no secret-shaped string.
- **D-069**: no decision by a card's product name in the added code (grepped T4/T40/P40/RTX/9070/gfx12/
  sm_75/sm_61/RDNA: the only hits are the report's prose and models.json's documentation strings). The place
  order reads only the facts at the moment - free VRAM, the loan, the parkable room, the host's RAM - and the
  family's accumulation rule (GL1.5, untouched here) reads the compute capability/RDNA generation from the
  card, which is what D-069 allows.
- **Push**: nothing pushed (the manager's job); the branch carries the six commits, which satisfies the plan's
  push step per the brief.

## GPU / card work for the manager (listed per the brief; never run here - no GPU touched)

Carried from REPORT-gl-pictures-141.md:162-198 (the plan's last line), each verified as named there:

1. **The park/CPU order on the RX 9070 XT and one T4** (item 5's own check): a picture request whose loan does
   not fit beside the model parks the room, encodes on the card and restores - and with no room to park falls
   back to the CPU and still answers. Read the per-encode place line (host_loop.cpp:689-693) against the
   card's free figure at the moment. Do this after F1 is fixed - on two interleaved picture conversations the
   line would be read across a frozen host.
2. **The loan's measured replacement**: `kVisionLoanEstimate` (1.8 GiB) is the plan's figure; the card job
   measures the program's actual peak (activations + stream + context at the 4,096-token cap, per
   `loan_for()`'s terms) and replaces the figure term by term - the place order's arithmetic is only as right
   as the loan (glm_place.hpp and glm_spec.hpp's vision fact are the two places it rides).
3. **F32 accumulation on the cards** (GL1.5's note): the KL/numeric check of the card-side reader against the
   CPU program's rows on the T4 (sm_75) and the RX 9070 XT (RDNA4) - the CPU program is the reference.
4. **The rows against the real mmproj**: the host's SVE1 answer against mtmd's own embeddings for real
   pictures and real video frames through `vision-glimmer` over the published INT4 mmproj - the geometry
   (4,096 cap, 448 frame side, 28-pixel cell) and the resize policy are what the real file checks.
5. **`vision-glimmer` builds on a setup machine**: the `--setup` reader build over the pin's checkout on the
   card PC's toolchain, and `--setup --rebuild` repairing a stale one (`--update`'s `refresh_vision` does not
   cover it - the report's named follow-up, REPORT:216-218).
6. **Two chats and a saved picture chat on the real model** (with F1 fixed first - see finding 1 above): two
   picture conversations interleaved with traffic beside them; a restarted host resuming a saved picture
   chat; a changed picture - same size, so the same tokens - another chat.
7. **The multi-card mapping** (the report's follow-up, REPORT:219-221): `pic_place` reads the free VRAM of
   `cfg_.head_dev` while the vision program picks its own GPU; the two agree on single-card PCs.
8. **HostServerTest** (serve/test_model_host.py's server-level half): runs with the manager's card hold
   released - with the toy binary set it errors on the hold rather than skipping (N3 above).

## Process notes

Review-only: REVIEW-RESULT.md is the only file written (named-path git add, overwriting the prior tracked
version per the established pattern; the host-pictures-141 review it supersedes stays in git at 8ccd713919).
No code edited, nothing committed but this file. No GPU test binary run, no engine started, no
nvidia-smi/rocm-smi load; the CUDA build and the HIP syntax check are compile-only (the HIP check is
syntax-only, `-fsyntax-only` per entry); every log under scratch/review/; relative paths only (the harness's
two toolchain paths used as given, the sanctioned venv python for the Python modules); tests one at a time,
the plan's and report's own; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked;
no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A. tools/review_lint.py run on this file:
see the commit's trail.