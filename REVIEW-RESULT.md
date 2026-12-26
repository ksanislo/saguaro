# REVIEW-RESULT - gl-pictures-141 (re-review at the fix HEAD)

VERDICT: MERGE

Re-review of `git diff 8ccd713919..HEAD` (11 commits: the five numbered steps, the report, the prior review,
the three fix commits, the fix report) against PLAN-gl-pictures-141.md, REPORT-gl-pictures-141.md,
FIX-REPORT.md, ref/RULES.md and the plan's binding references (ref/REPORT-gl1-5-vision.md,
ref/DECISIONS-ken-glimmer.md Q9/Q10, R1's order). The prior review (`d8d6d59163`) was FIX-FIRST on one
high-severity finding (F1: `pic_place`'s `set_gpu` took the tower's encode mutex on the loop thread, freezing
the host for the rest of an in-flight encode) plus two nits (N1 Windows pipe inheritance, N2 the SIGPIPE
comment) and one observation (O1). All three are fixed here, each exactly as the review's fix paragraph
names it, and I re-ran the whole named check set myself at HEAD, CPU/compile only, one at a time, no GPU
(logs under scratch/review2/): every C++ module passes at the report's and fix report's exact counts
(glm_tower_test 47 - the fix report's +8 over 39; glm_vision_test 232; glimmer_model_test 136; host_place_test
224; host_pictures_test both seats incl. the new F1 case; host_loop_test; nemochonk_vision_seat_test), the
seven Python modules pass (15/17/15/31/7/9 plus the driver's 14 over the toy), the CUDA build of the changed
targets is rc 0 with every changed file's object current and zero warnings, and the HIP syntax check of the
changed files with database entries is clean 5/5 for gfx1201. No new finding; the plan's items are all done;
the manager's card checks are listed at the end (the two F1-gated ones are unblocked).

## The prior review's findings - verified fixed at HEAD

### F1 (was the FIX-FIRST ground): `set_gpu` lock-free + the two regression tests - FIXED - commit `a647b56392`

- The fix, as the review named it: `want_gpu_` is a `std::atomic<bool>` (glm_tower.hpp:100), `set_gpu` is a
  lock-free store (glm_tower.cpp:71) and takes no lock; `ensure_running` still reads the flag under `mu_`
  (glm_tower.cpp:79, :85, :118-119) and is called only from `encode`, which holds `mu_` across its whole
  read (glm_tower.cpp:124-125) - so the per-encode semantics hold exactly as the review states: encode N read
  the flag at its start, `pic_place(N+1)` may update it meanwhile, encode N+1 reads what N+1's admission set.
  `on_gpu_`/`running_gpu_` stay encoder-thread-owned; the restart stays the encoder thread's. The header's
  `mu_` comment now names what it guards (glm_tower.hpp:94-96).
- The regression tests, the review's named shape, both decisive: the tower-level block (glm_tower_test.cpp:273-311)
  holds an encode on a thread via the fake's `.hold` gate and measures `set_gpu` - with the lock restored it
  would stall for the whole hold (up to 10 s; the coder's validation: 10136.8 ms), the check demands < 500 ms
  with the encode still in flight, then the in-flight encode answers where it was told at its start and the
  next one starts fresh at what the admission set. The loop-level case (host_pictures_test.cpp:651-714) runs
  the REAL seat adapter (`GlimmerTower` over the fake program - the toy's `set_gpu` is a lock-free store, so
  only the real tower holds F1's shape; the toy gains a non-owning `toy::set_tower` swap, toy_family.hpp:109-114):
  two picture requests with the first's encode gate-held, and the loop must keep stepping a text row to answer
  in < 3 s while the encode is held - with the lock the second admission blocks the loop for the rest of the
  encode and that check fails. Both tests pass at HEAD (47 checks 0 failed; host_pictures_test both seats);
  the coder validated the fix by restoring the lock (both fail) and restoring it (both pass),
  FIX-REPORT:672-673. The fake's hold hook is inert without a `.hold` file (fake_vision_reader.cpp:135-150),
  so no existing test's behaviour changes.
- No new lock nesting: `set_gpu` calls nothing that takes `mu_`; the destructor's `mu_` -> `proc_->stop()`
  nests nothing; `pic_place` still runs without HostLoop's `mu_`. No cycle exists (F1 was contention).

### N1 (nit, Windows): the child no longer inherits the parent's pipe ends - FIXED - commit `11d1867279`

`in_write` and `out_read` are made non-inheritable (`SetHandleInformation(..., HANDLE_FLAG_INHERIT, 0)`,
glm_proc.cpp:56-57) before the spawn, so `CreateProcessA(bInheritHandles=TRUE)` hands the child only its two
std handles and the documented EOF cleanup (QUIT-then-close) holds on Windows too; the parent keeps the other
two ends for itself (it needs no inheritance). Parent-side is the robust seat, as the fix report says.
Windows-only code, not compilable on this host (no mingw, no windows.h - disclosed, FIX-REPORT:633-636); the
Windows build is the manager's to confirm (card list item 9).

### N2 (nit): the SIGPIPE comment - FIXED (comment) - commit `2470835085`

The comment now says the first child keeps the default (execvp resets handled signals) and a restarted child
inherits the parent's `SIG_IGN` (execvp preserves ignored signals) - harmless in effect, its writes fail as
EPIPE and its stdin's EOF ends its loop (glm_proc.cpp:212-216). The review's other option (the disposition set
once at host start) was not taken, for the stated reason (process-wide behaviour change for no effect gain).

### O1 (observation, environmental): carried - no action owed by this diff

`serve.test_model_host`'s server-level tests error rather than skip under the manager's card hold with the toy
binary set (pre-existing behaviour; the file is not in this diff). The driver's halves - the part this job
touches - pass (14/14, re-run below). Listed for the manager at item 8.

## Plan conformance

The plan names no PLAN-UPDATE or RCA; its binding references are ref/RULES.md, ref/REPORT-gl1-5-vision.md and
ref/DECISIONS-ken-glimmer.md Q9/Q10 (R1's order rides Q9/the plan's item 5). All checked; none touched a SPEC
(SPEC-saguaro.md absent - see the Rules checked line below). The fix commits change no plan item's scope; each
row's evidence was re-verified at HEAD by my re-runs below.

| # | Plan item (PLAN-gl-pictures-141.md) | Status | Commit / evidence |
|---|---|---|---|
| 1 | The vision program built with Glimmer's projector, started and stopped by the server as QFN's is | done (with the prior review's disclosed architectural reading - the host's tower owns the program, forced by joining host-pictures-141's shared step, invented-and-named per REPORT:85-89) | f63545d113. `vision-glimmer` (tools/glimmer/vision/glimmer_vision.cpp + CMakeLists.txt): mtmd at the pin with `LLAMA_BUILD_MTMD=ON`, the family's `glm_vision.cpp` compiled in (IMG1 reader, SVE1 writer, the 4,096 cap and the grid rule are the host's own code), the QFN lifecycle (READY/ENC/QUIT, restart on death) per glm_tower.hpp:11-17; the host's driver carries `--vision-exe` (host_main.cpp, serve/model_host.py); the tower loads at bind by name with the three refusals (glm_model.cpp, tested glm_model_test section J); lifecycle tests over a real fake child process (glm_tower_test - re-run at HEAD: 47 checks, 0 failed, the count now carrying the fix's +8) |
| 2 | Pictures, 4,096 tokens at most each | done | 4b79d90db0. The cap pinned in glm_tower_test.cpp:144; the server's `grid_tokens()` (serve/families/glimmer.py:123-159) verified a line-for-line port of `grid_for()` (glm_vision.cpp:34-79) in the prior review, so the span and the tower's records match by construction; over-budget pictures pre-scaled to the tower's grid with LANCZOS (glimmer.py:184-195); the read's splice (glm_model.cpp:1212-1231 - absolute positions intersected with the walk's span, wrong width refuses the read by name, uncovered pictures left alone); tests: glm_model_test section K, test_glimmer_pictures 15/15 (re-run at HEAD) |
| 3 | Video: 2 frames a second, at most 600 frames, 256 tokens a frame, ffmpeg; no ffmpeg = a clear error | done | 31dadfc026. The numbers (glimmer.py:69-71); ffmpeg `fps=2,scale=448:448:flags=lanczos` with `-frames:v 600`, rawvideo RGB24, the tail dropped not refused, the no-ffmpeg error names the installs, the container rule (MP4/MOV/WebM/MKV/AVI only), the video marker named lazily; a video's frames are pictures - no C++ changed. Tests: test_glimmer_video 17/17 with real ffmpeg-made videos (re-run at HEAD) |
| 4 | Setup offers the published mmproj | done | 486cdc07e3. The default pack carries `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (tools/glimmer/models.json - size/sha256 verified identical to the held_types entry it leaves in the prior review), the other packs text only; `PACK_ROLES` + `host_config()` name the mmproj and the reader together or neither (tools/glimmer/setup.py:283-308); saguaro.py's `compile_vision_glimmer`/`glimmer_vision_reader` follow QFN's reader pattern. The `--update` gap is disclosed as a follow-up (REPORT:216-218), not this plan's item. Tests: test_setup_pictures 9/9 (re-run at HEAD) |
| 5 | On the RX 9070 XT and one T4 the loan does not fit beside the model: the park / CPU order must work there | done (the prior review's F1 - the defect inside this step - is fixed and regression-tested at HEAD; the order's logic and tests are unchanged and re-verified) | b38f8115c7 + a647b56392. `GlimmerTower::place()` (glm_tower.cpp:46-61) is `choose_place`'s own formula (glm_vision.cpp:190-197) on the seat's loan; `pic_place` (host_loop.cpp:609-700) gathers the facts at admission, parks idle records oldest first then the asking one's, falls back to the CPU and goes back best-effort on a shortfall; `restore_pics` returns the room when the encode lands; Q9's terms hold (nothing resident at load, the loan counted not reserved, the place per encode, reported not planned); RULES:7's one line at load plus the per-encode line. Tests: the five park/restore cases on both seats and the tower's place + the backend's flip (glm_tower_test, host_pictures_test - both re-run at HEAD, passing), plus F1's two new regression cases (above). What only a card can say is the report's (REPORT:162-198), listed at the end |
| 6 | CPU tests; the report names the card checks | done | Every item's CPU tests above, all re-run by me at HEAD and passing at the report's and fix report's counts; REPORT:162-198 names the card checks (the park/CPU order on the two cards read against the per-encode line, the loan's measured replacement, the F32-accumulation KL check, the rows against the real mmproj, the reader's build on a setup machine, two chats and a saved picture chat on the real model, the multi-card mapping) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - verified at the
brief's path; the plan names no SPEC rule ids).

## The checks I re-ran myself at HEAD (CPU/compile only, one at a time, no GPU)

| Check | Result | Log |
|---|---|---|
| CPU build current at HEAD (scratch/build-cpu, the tree's own configure) | rc 0 - "no work to do": the tree is HEAD's | scratch/review2/cpu-build.log |
| glm_tower_test (step 1's lifecycle; step 5's place + the flip; F1's tower-level block) | 47 checks, 0 failed (the fix report's count: 39 + 8) | scratch/review2/glm_tower_test.log |
| glm_vision_test (the family's arithmetic, choose_place included) | 232 checks, 0 failed | scratch/review2/glm_vision_test.log |
| glimmer_model_test (sections J + K over the tiny fixture) | 136 checks, 0 failed | scratch/review2/glimmer_model_test.log |
| host_pictures_test (both seats; the five park/restore cases; F1's loop-level case) | all checks passed on both seats | scratch/review2/host_pictures_test.log |
| host_loop_test | OK | scratch/review2/host_loop_test.log |
| host_place_test (the device set, the loan in the plan) | 224 checks, 0 failed | scratch/review2/host_place_test.log |
| nemochonk_vision_seat_test (the in-host tower under the changed seat) | 30 checks, 0 failed | scratch/review2/nemochonk_vision_seat_test.log |
| serve.test_glimmer_pictures / test_glimmer_video (real ffmpeg) / test_nemochonk_pictures / test_glimmer_encoding / test_glimmer_vision / tools.glimmer.test_setup_pictures | 15/15, 17/17, 15/15, 31/31, 7/7, 9/9 - all OK | direct |
| serve.test_model_host (the driver's halves over the toy: HostEngineTest + HostPicturesTest, MODEL_HOST_TEST_TOY set) | 14/14 OK; HostServerTest not run - the manager's card hold makes it error rather than skip (O1 - environmental, the file is not in this diff) | direct |
| CUDA build of the changed targets (nvcc 13.1, sm_75, MAYA_ENABLE_CUDA=ON, MAYA_BUILD_TESTS=OFF, -j 6: glimmer_vision, saguaro_host, glimmer_model, saguaro-model) | rc 0, zero warnings, zero errors - "no work to do": every changed file's object is current (glm_tower.cpp.o, glm_proc.cpp.o, glm_model.cpp.o at the fix's build; host_loop.cpp.o, host_main.cpp.o current with the step's) | scratch/review2/cuda-build.log |
| HIP syntax check of the changed files with compile-database entries (the existing configure at scratch/hip-syntax, 655 entries; -fsyntax-only via tools/hip_syntax_check.py's own entry_command - the recorded compile with its -o/-c pair turned into -fsyntax-only, nothing added) | clean 5/5 for gfx1201: runtime/sched/src/host_loop.cpp, app/model_host/host_main.cpp, models/glimmer/glm_model.cpp, models/glimmer/vision/glm_tower.cpp, models/glimmer/vision/glm_proc.cpp | scratch/review2/hip-changed-files.log (script scratch/review2/hip_changed_files.py) |

Changed files with no database entry, stated per the brief: the five test files (host_pictures_test.cpp,
toy_family.cpp, fake_vision_reader.cpp, glm_tower_test.cpp, glimmer_model_test.cpp - the HIP configure does
not build them, MAYA_BUILD_TESTS=OFF; no HIP part) and tools/glimmer/vision/glimmer_vision.cpp + its
CMakeLists.txt (a separate CMake project over the pin's llama.cpp mtmd - not in this tree's database; its
build on a setup machine is the manager's card check 5). The headers the fix changed (glm_tower.hpp,
glm_proc.hpp - comment only, toy_family.hpp, model.hpp's seat seam from step 5) ride the TUs above. The full
655-entry sweep was not re-run (the brief: configure once, stop the sweep - the prior review ran it clean
655/655 at the pre-fix HEAD and the fix delta's database entries are the five above).

The counts reproduce throughout: the fix delta is 9 code files +229/-18 (plus the two report files); every
test count matches the fix report's; the commit hashes and file lists match the diff.

## The brief's checklist, re-verified on the fix delta (the steps' detail is the prior review's, carried above)

- **Correctness**: the F1 fix is the review's named fix, applied exactly (atomic store, no lock, the reads
  unchanged under `mu_`); the per-encode place semantics hold by construction (encode N read the flag at its
  start under `mu_`, N+1 reads what N+1's admission set); N1's non-inheritable ends leave the parent's own
  handles intact; no new code path changes any answer.
- **Locks / threads / stdout**: no nested acquire (set_gpu takes nothing; encode's `mu_` still guards the
  program's lifecycle only); no new log line or stdout write in the fix delta (the fake's `.held` marker is a
  test file; the per-encode line stays on stderr - host_loop.cpp:640/:665/:689, verified in the prior review).
- **Behaviour with the feature OFF unchanged**: a Glimmer pack without the mmproj gets no tower
  (glm_model.cpp:895), so `pic_place`/`set_gpu` are never reached and the text path is byte-identical;
  NemoChonk overrides neither `place` nor `set_gpu` (the base defaults answer CPU/no-park and no-op);
  toy_family's `tower()` returns `tower_.get()` whenever `tower_override_` is null (toy_family.cpp:300-301) -
  the default path is identical; the CMakeLists change touches only the host_pictures_test target.
- **Tests exercise the change; nothing weakened**: the fix's test changes are purely additive (two new cases,
  the fake's inert hold hook, the toy's opt-in tower swap); no assertion flipped or removed anywhere in
  8ccd713..HEAD; both new cases fail with the lock restored (the coder's validation) and pass with the fix.
- **Generated files**: serve/qfn_engine.py not in the diff (verified); no .cu/.hip file in the fix delta; the
  CMakeLists edit is direct.
- **No paths outside the repo, no secrets**: grepped the fix delta's added lines for /data, /tmp, /opt, /home,
  C:\ - none; no secret-shaped string.
- **D-069**: grepped the fix delta for card product names (T4/T40/P40/RTX/9070/gfx12/sm_75/sm_61/RDNA) -
  none; the place order reads only the facts at the moment.
- **Push**: nothing pushed (the manager's job); the branch carries the eleven commits, which satisfies the
  plan's push step per the brief.

## GPU / card work for the manager (listed per the brief; never run here - no GPU touched)

Carried from REPORT-gl-pictures-141.md:162-198 and the prior review's list; the two F1-gated ones are
unblocked now:

1. **The park/CPU order on the RX 9070 XT and one T4** (item 5's own check): a picture request whose loan does
   not fit beside the model parks the room, encodes on the card and restores - and with no room to park falls
   back to the CPU and still answers. Read the per-encode place line against the card's free figure at the
   moment. Unblocked by F1's fix (on two interleaved picture conversations the line was previously read
   across a frozen host).
2. **The loan's measured replacement**: `kVisionLoanEstimate` (1.8 GiB) is the plan's figure; the card job
   measures the program's actual peak and replaces the figure term by term (glm_place.hpp and glm_spec.hpp's
   vision fact are the two places it rides).
3. **F32 accumulation on the cards** (GL1.5's note): the KL/numeric check of the card-side reader against the
   CPU program's rows on the T4 (sm_75) and the RX 9070 XT (RDNA4) - the CPU program is the reference.
4. **The rows against the real mmproj**: the host's SVE1 answer against mtmd's own embeddings for real
   pictures and real video frames through `vision-glimmer` over the published INT4 mmproj.
5. **`vision-glimmer` builds on a setup machine**: the `--setup` reader build over the pin's checkout on the
   card PC's toolchain, and `--setup --rebuild` repairing a stale one (`--update`'s `refresh_vision` does not
   cover it - the report's named follow-up, REPORT:216-218).
6. **Two chats and a saved picture chat on the real model** - unblocked by F1's fix: two picture
   conversations interleaved with traffic beside them; a restarted host resuming a saved picture chat; a
   changed picture - same size, so the same tokens - another chat.
7. **The multi-card mapping** (REPORT:219-221): `pic_place` reads the free VRAM of `cfg_.head_dev` while the
   vision program picks its own GPU; the two agree on single-card PCs.
8. **HostServerTest** (serve/test_model_host.py's server-level half): runs with the manager's card hold
   released - with the toy binary set it errors on the hold rather than skipping (O1).
9. **The Windows build** (N1's `SetHandleInformation` change): no Windows toolchain on this host; the fix
   report discloses it (FIX-REPORT:633-636).

## Observations (non-blocking, no action owed)

- REPORT-gl-pictures-141.md's glm_tower_test count (39) is the pre-fix figure; the fix report carries the
  current one (47) - the report is the historical deliverable, per the house pattern.
- glm_tower.hpp ends without a trailing newline - pre-existing since step 1 (present at 3afbcd5245 too), not
  introduced by the fix; a one-byte nit for whoever touches the file next.

## Process notes

Review-only: REVIEW-RESULT.md is the only file written (named-path git add, superseding the prior tracked
version per the established pattern; the prior review stays in git at d8d6d59163). No code edited, nothing
committed but this file. No GPU test binary run, no engine started, no nvidia-smi/rocm-smi load; the CUDA
build and the HIP syntax check are compile-only (the HIP check is `-fsyntax-only` per entry, via the tool's
own entry_command); every log under scratch/review2/; relative paths only (the harness's two toolchain paths
used as given, the sanctioned venv python for the Python modules); tests one at a time, the plan's and
report's own; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no
Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A. The test run's own byproducts in the worktree
root (nemochonk-*-synth files, written there by nemochonk_vision_seat_test itself) were removed after the
run. tools/review_lint.py run on this file: OK (the commit's trail).