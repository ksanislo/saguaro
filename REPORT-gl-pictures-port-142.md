# REPORT-gl-pictures-port-142 - Glimmer's pictures ported onto today's code (1.4.2 lane)

Job: `PLAN-gl-pictures-port-142.md`. Role: coder. Base: `saguaro/q1-int-141l` (`9cb6cab422`).
Branch: `saguaro/q1-gl-pictures-port-142`, local (the manager pushes).

The branch `saguaro/q1-gl-pictures-141` (Glimmer reads pictures and video through the model host; its plan at
`ref/PLAN-orig.md`, its report and review carried in as `REPORT-gl-pictures-141.md`, `REVIEW-RESULT.md`,
`FIX-REPORT.md`) passed its review but stands on the pre-rebuild history. This port brings its twelve own
commits - the five steps, the report, the review, the three review fixes, the fix report, the re-review - onto
today's code with `git cherry-pick` (no `-x`; author and message kept), resolving each conflict so today's
code wins where it was changed since and the job's intent is kept. The port is 33 files, +4378 / -73 (30
files / +3212 / -73 excluding the three carried record files); the new files (the vision program, the tower,
the process wrapper, the family's server half, their tests) are byte-identical to the reviewed branch
(verified: `git diff saguaro/q1-gl-pictures-141 HEAD` is empty for them), and the shared files carry today's
evolutions plus the job's intent (the conflicts below). CPU only: no card, no GPU binary run, no engine, no
nvidia-smi/rocm-smi (ref/RULES.md's no-card rule holds); the card checks are named below.

## The commits (plan step 1-2; the list is `scratch/step1-branch-commits.txt`)

The branch's own commits, from its first for this job (`f63545d113`, named by the report) to its tip
(`70b45e2080`), cherry-picked in order:

| original | ported | what it is |
| --- | --- | --- |
| `f63545d113` | `138a3157d1` | step 1: the vision program (tools/glimmer/vision) and the tower's lifecycle over it (GlimmerTower, glm_proc, `ModelConfig.vision_exe`, `--vision-exe` both sides) |
| `4b79d90db0` | `342c80b849` | step 2: the pictures at 4,096 tokens at most each - the family's prepare and the read's splice |
| `31dadfc026` | `61267a393d` | step 3: the video - a video's frames are pictures |
| `486cdc07e3` | `3217338afb` | step 4: setup offers the published mmproj |
| `b38f8115c7` | `ebcd32f754` | step 5: R1's order - where each encode runs, from the facts at that moment |
| `3afbcd5245` | `6dceaf05f8` | the report (carried as the historical deliverable) |
| `d8d6d59163` | `f9e1059f03` | the review: REVIEW-RESULT.md - FIX-FIRST |
| `a647b56392` | `9187d6aea2` | review F1: set_gpu lock-free + the two regression tests |
| `11d1867279` | `b9d83e2851` | review N1: the Windows child's pipe ends non-inheritable |
| `2470835085` | `c6d678325d` | review N2: the SIGPIPE comment |
| `db917a7cd4` | `86cca3aca7` | the fix report (carried) |
| `70b45e2080` | `475149530b` | the re-review: REVIEW-RESULT.md - MERGE |

Steps 1 and 3 of this plan produced no file of their own (step 1: the commit list, `scratch/`; step 3: the
meeting points named below), so the commits above are the whole of the work; this report closes the plan.

## The conflicts, and how each was resolved (plan step 2: today's code wins where it was changed since, the job's intent is kept)

1. **step 1, `app/model_host/host_main.cpp`** (2 hunks): today added `Args.settings_file` (the
   `--settings-file` config seed) and `devices_given`; the branch added `vision_exe`. Kept both: `vision_exe`
   joins today's member list, the `--vision-exe` parse sits beside today's `--devices` line (with
   `devices_given`). The config seed (`settings_seed`) reads `mmproj` but not `vision_exe` - as on the branch,
   the driver passes `--vision-exe` through `host_args()`' argv (which the cherry-pick brought in); the seed
   was left as today's, the two keys' flows matching their own precedents.
2. **step 1, `models/glimmer/glm_model.{hpp,cpp}`** (2 hunks): today's `GlimmerModel` grew
   `read_chunk()/give_way()/take_back()/fallen_steps()` (the host-RAM give-way lane) beside the branch's
   `tower()`. Kept both sides' members and definitions - additive, no overlap in intent.
3. **step 2, `serve/server.py`** (1 hunk): today's picture branch hashes each picture's key over **its sides
   and pixels** (`a0ad22a513`: "the sides are part of the key"); the branch dispatched the family's prepare
   and marker swap but still hashed the pixels alone (its base predated `a0ad22a513`). Today's formula won,
   the branch's `prep = glimmer if ... else nemochonk` dispatch kept - the keys now cover Glimmer's pictures
   too, through the family's own `prepare_pictures`.
4. **step 2, `models/glimmer/glm_model.cpp`** (1 hunk): today's `do_prefill` calls
   `feed_drafter({&row, 1}, m)` (the span signature of today's drafter lane); the branch's `walk()` call grew
   the read's picture rows (`walk(chunk.data() + t0, m, rc.pictures, row.pos + t0)`). Both kept: today's
   `feed_drafter` shape, the branch's `walk` arguments - the splice itself (the rows replacing the pad
   tokens' embeddings in `x_host`) auto-merged line for line.
5. **step 3, `serve/server.py`** (1 hunk): the same key-formula meeting as 3, now over `all_pics` (the
   request's images then the videos' frames): today's sides-and-pixels hash over `all_pics`, the branch's
   `vframes`/`expand_ids(self, ids, pics, vframes)` kept.
6. **step 4, `saguaro.py`** (1 hunk): the branch's `vision_exe = str(reader) if reader else None` +
   `write_config_glimmer(..., vision_exe=...)` met today's rewritten CTX-3 comment (the host answers the
   check's verdict format now). The branch's plumbing kept, today's comment kept.
7. **step 5, `runtime/sched/include/saguaro/sched/host_loop.hpp`** (1 hunk): today's `Row` grew
   `lane/turn/t_read` (the lane group and the read timer); the branch grew `pic_gpu/pic_parked` (step 5's).
   Kept both - the row carries today's fields and the place's.
8. **step 5, `runtime/sched/src/host_loop.cpp`** (3 hunks - the port's real work; today's loop was restructured
   since the branch's base: `find_state` at admission, `open()` as its own phase, `resume()`/`hold()` around
   the read, and `9e94b41ada`'s reuse-aware encode start):
   - **admit() vs open() - where the place and the start run.** The branch ran `pic_place` + `pic_start` at
     admission, where its admit() had already matched or created the record. Today's admit() only matches
     (`find_state`); the record is created or made resident in `open()`, and `9e94b41ada` starts the encode
     only for pictures the reused state does not already hold (`first_picture(r, r.match.reuse)`). The job's
     intent - the room parked **before** the encode starts, and the place counting the asking conversation's
     own bytes (step 5's fifth test case parks a new chat's own K/V, whose record exists only from `open()`
     on) - needs the place where the record exists. So the place and the start moved to `open()`, right after
     `r.reused` is set and before the phase turns to reading: `if (!r.req.pictures.empty() &&
     first_picture(r, r.reused) >= 0) { pic_place(r, rec); pic_start(r); }`. `step()` runs admit(), open() and
     read_rows() in one call, so the encode still starts before any read - the timing the branch had, kept.
     admit() keeps the blob's header read and the `pic_heads` move; today's `first_picture` check at admission
     is replaced by the same check in `open()` against the record's real state (`r.reused`), which subsumes
     it: `9e94b41ada`'s goal (no encode for pictures the reused state already holds) holds, and the mismatch
     its lazy start covered (the state serving less than the match said) is now checked against the real
     state directly.
   - **read_one()'s guard.** Today's `read_one` reads the text before the first picture while the encode runs
     (`9e94b41ada`'s overlap) and `resume()` (its first line) re-resides any record off the device tier -
     which would undo the place's park of the asking conversation's own record mid-encode. A guard now stands
     before `resume()`: while the row's encode is in flight and its record is one the place parked
     (`r.pic_parked`), the row is skipped - the record stays parked, the read waits for the rows, exactly the
     branch's semantics for its fifth case. When the encode is not the one that parked the record (the common
     case: the room came from idle records), today's overlap is untouched.
   - **read_one()'s restore.** The branch's `restore_pics(r)` - the parked room goes back when the encode
     lands, ok or refused - now sits in today's overlap structure's done branch (before the failed/build
     checks), where the branch had it before its failure checks. Idempotent as on the branch (the list clears
     on the first call).
   - **The function block.** Today's `note_pictures`/`keep_checkpoint` kept; the branch's `pic_place`/
     `restore_pics` added; the branch's `window_host()` **dropped** - today's code removed that function
     (the `Window` struct replaced it; no declaration, no caller in today's tree), so reviving it would not
     compile.
   - **The lazy start kept as today's.** `read_one`'s `if (!r.pic) pic_start(r);` (the state serves less than
     its match said) stays byte as today's, with no place of its own: after the `open()` check above it is
     near-dead (first_picture is monotonic in pos, so a -1 at open stays -1 at any later pos), and if it ever
     fires the encode runs at the tower's current `want_gpu_` - whose default is the CPU, R1's order's safe
     fallback. Noted as an open question below; adding a place there would mean parking the asking record
     mid-read, which the guard above exists to avoid.
9. **the review commits' records** (`REVIEW-RESULT.md`, `FIX-REPORT.md`): today's tree carries neither file
   (the lane papers stayed out of the rebuild's history); the cherry-picks' bases carried the branch's. The
   branch's versions were taken (`git checkout <commit> -- <file>`): the port's tip carries the gl-pictures-141
   review record (FIX-FIRST) and the re-review (MERGE) and the fix report, as the branch's tip had them. The
   sibling branches' own REVIEW-RESULT.md versions meet this at the merges (below).
10. **clean picks**: steps 1's new files (the vision program, the tower, the wrapper, the fake reader, the
    tower test), step 3's family modules, step 4's catalog half, F1's fix and tests, N1, N2, the report and
    the re-review's text all applied without conflict; `serve/families/glimmer.py`, `nemochonk.py`,
    `tools/glimmer/{setup.py,models.json}`, `saguaro.py`'s reader functions, `model.hpp`'s place seam,
    `glm_tower.{hpp,cpp}`'s place/set_gpu and `toy_family`'s knobs auto-merged into today's trees.

## The places the merges will meet (plan step 3 - named, not copied)

Pictures share code with `saguaro/q1-mmproj-reserve-142` (the picture-encoding cache in host RAM) and
`saguaro/q1-host-encode-stop-142` (the encode's abandon flag, the give-way's encode-waiting, the pixtral CPU
encode's thread count). Neither was copied from; where each meets this port:

**saguaro/q1-mmproj-reserve-142** (base `f396d4532c`, on today's loop already):

- `include/saguaro/model/model.hpp`: its `Tower::encode()` doc-comment change (the cache keeps the rows) sits
  directly above this port's `PlaceFacts`/`PlacePlan`/`place()`/`set_gpu()` seam - adjacent hunks, a conflict
  is likely but mechanical.
- `runtime/sched/include/saguaro/sched/host_loop.hpp`: its `encode_cached()` declaration lands between
  `encode_loop()` and `pic_start()` - the same declaration block this port extended with `pic_place`/
  `restore_pics`; its `HostConfig` fields (`vision_file`, `pic_cache_cap`) and `pic_cache_` member are new
  ground. Note the two config keys meet in `app/model_host/host_main.cpp`: its `hc.vision_file = a.mmproj`
  (the cache key's encoder-file part) beside this port's `cfg.vision_exe = a.vision_exe` (the program's path)
  - different fields, one region of the config build; its host_main hunk (`@@ -965`) does not overlap this
  port's (`cfg.mmproj`/`vision_exe` near :755, `Args` near :91).
- `runtime/sched/src/host_loop.cpp`: its cache block after `done_line`, the `~HostLoop` free, the
  `pick_rows`-region comment, the 85-line `encode_cached` implementation after `first_picture` (between
  `first_picture` and `pic_start` - clean against this port, which touched neither) and the `encode_loop`
  call site all sit in functions this port did not change; the semantic meeting is the encode thread's:
  `encode_cached` decides whether the tower is reached at all, this port's `pic_place` (loop thread, before
  the encode starts) decides where - a cache hit skips the tower, and the parked room still goes back through
  `restore_pics` when the job's done flag lands.
- `app/model_host/tests/host_pictures_test.cpp`: its cache cases append to the same `cases()` body this
  port's five park/restore cases and F1's case live in - textual conflict likely, additive in intent.
  `host_place_test.cpp`: its 17 lines do not overlap this port (untouched here).
- `REVIEW-RESULT.md`: its own review record vs this port's carried re-review - the manager's at merge time.

**saguaro/q1-host-encode-stop-142** (same base):

- `include/saguaro/model/model.hpp`: its `Tower::encode()` **signature** change (the nullable
  `const std::atomic<bool>* abandon` parameter, `#include <atomic>`) - the seat every tower overrides. This
  port added `GlimmerTower::encode()` (models/glimmer/vision/glm_tower.{hpp,cpp}) after that signature was
  fixed; the merge must extend `GlimmerTower::encode` to the new signature - and Glimmer's encode blocks on
  the external program's `OK`/`ERR` line, so what "stops at its next check" means for a program encode (the
  host stops waiting? the program is told?) is a design question the merge decides; the branch never saw
  GlimmerTower (it predated it).
- `runtime/sched/include/saguaro/sched/host_loop.hpp`: its `pic_waiting()` declaration lands between
  `pics_ready()` and `pic_drop()` - the block this port extended (`pic_place`/`restore_pics` sit right after
  `pic_drop`); adjacent, likely a small conflict.
- `runtime/sched/src/host_loop.cpp`: its `hold()` change (a row waiting for its encode is not running for the
  give-way: `pic_waiting(o)`) and `encode_loop`'s `tower_->encode(..., &job->abandoned)` are in functions
  this port did not touch - clean. The semantic meeting: `pic_waiting`'s "not running" and this port's
  read_one guard's "the row is skipped while its encode runs" describe the same row state from two sides
  (give-way's `runs` count vs the read's wait); `pause_newest` must not treat a row whose encode is in
  flight as a pausable blocker - its current filters (`hold.waiting`, phase, tier) already exclude the
  skipped-not-held row, but the merge should re-check that together.
- `app/model_host/tests/toy_family.{hpp,cpp}`: its `SyntheticTower::encode` signature change vs this port's
  place knobs (`place_mode`/`place_gpu`/`place_park`, `set_gpu`, `set_tower`) in the same class - adjacent
  members, likely a small conflict, additive in intent.
- `app/model_host/tests/host_pictures_test.cpp`: its abandon/give-way cases vs this port's cases - same
  `cases()` body, textual conflict likely.
- `models/glimmer/vision/glm_vision.{cpp,hpp}`, `models/nemochonk/**`: its CPU-encode thread count and
  pixtral changes touch files this port did not change (glm_vision is byte-identical between the two bases -
  verified) - clean.
- `REVIEW-RESULT.md`: as above, the manager's.

## The checks - what ran, and what it said (plan step 4)

One module at a time (ref/RULES.md); builds and logs under `scratch/` (gitignored). No card, no GPU binary,
no engine, no nvidia-smi/rocm-smi; the CUDA build and the HIP check are compile-only.

**Builds** (all rc 0):

- The CPU build of what the port touches (`cmake -B scratch/build-cpu -G Ninja -DMAYA_BUILD_TESTS=ON
  -DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`, then `ninja -j 6` over `glimmer_vision
  saguaro_host glimmer_model saguaro-model` + the seven test binaries + `fake_vision_reader` +
  `saguaro-model-toy` + `saguaro-model-fake` + `nemochonk_model_run` + the header consumers `ds4_spec_test`,
  `glm_spec_test`, `qfn_model`): rc 0, 136 + 4 targets, no error.
- `vision-glimmer` over the pin (`tools/glimmer/vision` over `scratch/llama.cpp` cloned at the root
  CMakeLists' pin `3cf03257f...`, the tree carrying `PROJECTOR_TYPE_MUSE_GLIMMER` - the pin's checkout was
  not in this worktree, so it was fetched into `scratch/`): rc 0 over 132 targets, zero warnings, and the
  step 1 report's start-path smoke checks reproduce: usage rc 2, `--version` rc 0, a bad mmproj
  "ERR cannot load the vision encoder" rc 1.
- The CUDA build of the changed targets (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_ENABLE_CUDA=ON ... -DMAYA_BUILD_TESTS=OFF`, `ninja -j 6` over
  `glimmer_vision saguaro_host glimmer_model saguaro-model`): rc 0, 144 targets, no error, and none of the
  39 warning lines comes from a file this port changed (the pre-existing ones sit in exl3.cu, weights.cpp,
  glm_fast.cu, glm_ffn.cu - as the original report found).
- The HIP syntax check, the tool's own configure run once (`tools/hip_syntax_check.py`'s `prepare` +
  `run_configure`, `--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
  --arch gfx1201`, database under `scratch/hip-syntax/`), then `-fsyntax-only` through the tool's own
  `entry_command` for the changed files the database carries (the full sweep of every entry is the
  integration's, run once there): **5 of 5 clean for gfx1201** - `app/model_host/host_main.cpp`,
  `models/glimmer/glm_model.cpp`, `models/glimmer/vision/glm_proc.cpp`,
  `models/glimmer/vision/glm_tower.cpp`, `runtime/sched/src/host_loop.cpp`. The six changed files without a
  database entry (stated, per the re-review's note): the five test sources (`host_pictures_test.cpp`,
  `toy_family.cpp`, `fake_vision_reader.cpp`, `glm_model_test.cpp`, `glm_tower_test.cpp` - the HIP configure
  compiles no tests) and `tools/glimmer/vision/glimmer_vision.cpp` (its own CMake project; built and
  smoke-run above, CPU). The changed headers ride the entries that include them. The driver is
  `scratch/hip_check_changed.py`, the log `scratch/hip-check.log`.

**The C++ modules the report names** (the fixtures generated first: `tools/glimmer/goldens.py check` and
`tools/nemochonk/goldens.py check` into the build dir - the report's runs had them via ctest's fixture
setup):

| check | result | the report's figure |
| --- | --- | --- |
| `glm_tower_test` (step 1's lifecycle; step 5's place + the backend's flip; F1's tower-level block) | 47 checks, 0 failed | 47 (the fix report's 39+8) |
| `host_pictures_test` (every read path; the five park/restore cases; F1's loop-level case - both seats) | passed, both seats ("host seat" + "device seat (gpu::fake)": all checks passed) | passed |
| `host_loop_test` (the loop's own tests, both seats) | passed | passed |
| `host_place_test` (the device set, the loan in the plan) | 256 checks, 0 failed | 224 (today's tree carries more checks - `ef849fadf6` and after added to it) |
| `glm_vision_test` (the family's vision arithmetic, `choose_place` included) | 232 checks, 0 failed | 232 |
| `glimmer_model_test` (the model over the tiny fixture; sections J + K) | 137 checks, 0 failed | 136 (today's tree carries one more) |
| `nemochonk_vision_seat_test` (+ its fixtures, via ctest - the in-host tower under the changed seat) | 30 checks, 0 failed | 30 (the re-review's figure) |

**The Python modules** (`/opt/llm/saguaro/.venv/bin/python -m unittest`, the agreement's exception; the
system python3 lacks jinja2/Pillow):

| check | result | the report's figure |
| --- | --- | --- |
| `serve.test_glimmer_pictures` (step 2's server half) | 15/15 | 15 |
| `serve.test_glimmer_video` (step 3's server half, real ffmpeg-made videos) | 17/17 | 17 |
| `serve.test_nemochonk_pictures` (the neighbour family's picture half) | 20/20 | 15 (today's `a0ad22a513` added to it) |
| `serve.test_glimmer_encoding` (the template the family's facts ride) | 36/36 | 31 |
| `serve.test_glimmer_vision` (GL1.5's vision half) | 7/7 | 7 |
| `tools.glimmer.test_setup_pictures` (step 4's catalog half) | 9/9 | 9 |
| `serve.test_model_host` (the driver's halves) | ctest `host_e2e_py` passed; ctest `host_fake_cards_py` passed (gpu::fake cards, CPU-only); direct run without the toy: 54 tests OK (51 skipped - the card hold); with the toy: the driver's halves pass, `HostServerTest` errors on the manager's card hold (below, O1) | passed (36 skipped - the card holds) |
| `serve.test_server` (the changed `serve/server.py`'s own tests - the plan's "the Python tests of the files it changes") | 253/253 | (not in the report's table; run for the port) |

Every test of the original is there and passes. The one error - `HostServerTest`'s setUpClass under the toy -
is the manager's card hold ("cards held for testing by manager until 04:28 PST: Glimmer speed work (Ken: top
priority)", GPUs 0-3; the hold file is outside this worktree and the hold is the manager's to release): the
re-review's O1, carried - "with the toy binary set they error rather than skip - environmental, the file is
not in this diff" (serve/test_model_host.py is not a file this port changes). The ctest-registered runs
(`host_e2e_py`, `host_fake_cards_py`) - the repo's own names for this module - both pass.

## What a card check still has to show (the re-review's nine items, carried; none run here)

1. **The park/CPU order on the RX 9070 XT and one T4**: a picture request whose loan does not fit beside the
   model parks the room, encodes on the card and restores - and with no room to park falls back to the CPU
   and still answers. Read the per-encode place line against the card's free figure at the moment. (Unblocked
   by F1's fix, carried.)
2. **The loan's measured replacement**: `kVisionLoanEstimate` (1.8 GiB) is the plan's figure; the card job
   measures the program's actual peak and replaces it term by term (glm_place.hpp and glm_spec.hpp's vision
   fact are the two places it rides).
3. **F32 accumulation on the cards**: the KL/numeric check of the card-side reader against the CPU program's
   rows on the T4 (sm_75) and the RX 9070 XT (RDNA4) - the CPU program is the reference.
4. **The rows against the real mmproj**: the host's SVE1 answer against mtmd's own embeddings for real
   pictures and real video frames through `vision-glimmer` over the published INT4 mmproj.
5. **`vision-glimmer` builds on a setup machine**: the `--setup` reader build over the pin's checkout on the
   card PC's toolchain, and `--setup --rebuild` repairing a stale one (`--update`'s `refresh_vision` does not
   cover it - the report's named follow-up). (Here the build was reproduced over a fetched pin checkout, CPU,
   rc 0 zero warnings; the setup machine's own toolchain is the card job's.)
6. **Two chats and a saved picture chat on the real model** (unblocked by F1's fix, carried): two picture
   conversations interleaved with traffic beside them; a restarted host resuming a saved picture chat; a
   changed picture - same size, so the same tokens - another chat.
7. **The multi-card mapping**: `pic_place` reads the free VRAM of `cfg_.head_dev` while the vision program
   picks its own GPU; the two agree on single-card PCs.
8. **HostServerTest** (serve/test_model_host.py's server-level half): runs with the manager's card hold
   released - with the toy binary set it errors on the hold rather than skipping (O1).
9. **The Windows build** (N1's `SetHandleInformation` change): no Windows toolchain on this host; the fix
   report discloses it.

## Open questions (decided here, said for the record)

- **The lazy encode start carries no place of its own** (conflict 8, last bullet): after the `open()`
  adaptation, `read_one`'s `if (!r.pic) pic_start(r);` is near-dead, and if it fires the encode runs at the
  tower's current `want_gpu_` (default: the CPU - R1's order's safe fallback, never a failed allocation).
  Adding a place there would mean parking the asking record mid-read - the very thing the read_one guard
  exists to prevent - so the port keeps today's code there. If the manager wants a place at every possible
  start, the fix is to place in `open()` only (done) and let the lazy start's encode answer CPU; that is the
  state this port lands.
- **The place counts a new chat's record from `open()` on** (conflict 8, first bullet): the branch's admit()
  always had a record (it created one); today's creates it in `open()`. The place therefore runs there - the
  same `step()` call, before any read. The fifth park/restore case (the asking conversation's own K/V parked)
  passes on both seats, which is the check that this reading holds.
- **`serve/test_model_host.py`'s server half under the hold** is environmental (O1), not owed by this diff.
- **sm_61 (Pascal)** cannot be compiled with the pinned CUDA 13.1 (it dropped Pascal) - the original report's
  environmental note, carried; no plan card is sm_61 (the T4 is sm_75, covered by the build above; the RX
  9070 XT by the gfx1201 syntax check). A CUDA 12.9 toolkit sits at `/data/llm/toolchains/cuda-12.9-pip`
  should the manager ever want an sm_61 compile - not the pin, not used here.
- The real mmproj, real pictures and real videos are unavailable offline: everything under "what a card check
  still has to show" is the manager's.

## Rules compliance (ref/RULES.md)

- Never ran a GPU, CUDA or HIP binary, the engine, or nvidia-smi/rocm-smi; the CUDA build and the HIP check
  are compile-only (the HIP check is syntax-only); the vision-glimmer build is CPU-only and its smoke runs
  are the program's own start paths on a missing mmproj (no device touched).
- Stayed in the worktree; relative paths only (the exceptions per the agreement:
  `/opt/llm/saguaro/.venv/bin/python`, and the two toolchain paths the plan's HIP configure and the CUDA
  compiler name); build and temp output under `scratch/` (gitignored) - including the pin's checkout
  (`scratch/llama.cpp`) and the HIP configure (`scratch/hip-syntax/`).
- No sub-agents. Committed per step (the twelve cherry-picks, then this report), named files only (no `-A`;
  the `models/glimmer` paths are gitignored - the cherry-picks staged them through the index, and the test
  runs' stray fixture files at the repo root were removed before committing).
- No `cd`, `git stash`, `pkill -f`, `pgrep -f`. The plan's test modules ran one at a time. No Co-Authored-By
  / Claude-Session / Assisted-by lines. Nothing pushed (the manager's job).