# REVIEW-RESULT - gl-pictures-port-142 (Glimmer's pictures ported onto today's code)

VERDICT: MERGE

Review of `git diff 9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (13 commits: the twelve cherry-picks of
`saguaro/q1-gl-pictures-141`'s own history - the five steps, the report, the prior review, the three review
fixes, the fix report, the re-review - plus the port report `4949920e76`) against
PLAN-gl-pictures-port-142.md, REPORT-gl-pictures-port-142.md and ref/RULES.md (binding; its plan at
ref/PLAN-orig.md). The port's carrier - the branch's content - already passed its review (the re-review at
`475149530b`, MERGE, carried in as this branch's `REVIEW-RESULT.md` history); what this review adds is the
port itself: the twelve cherry-picks (order and authorship verified against the local
`saguaro/q1-gl-pictures-141`), the ten conflict resolutions (the port's real work is `host_loop.cpp`'s move
of the place and the encode's start from `admit()` to `open()`), and every named check re-run by me at HEAD,
CPU/compile only, one at a time, no GPU (logs under scratch/review/): the CPU build of the touched targets
rc 0, the CUDA build of the changed targets rc 0, the `vision-glimmer` build rc 0 with its three start-path
smoke checks reproducing, the HIP syntax check clean 5/5 for gfx1201 over the existing configure, the seven
C++ modules at the report's exact counts (glm_tower_test 47/0, host_pictures_test both seats incl. the five
park/restore cases and F1's loop-level case, host_loop_test both seats, host_place_test 256/0,
glm_vision_test 232/0, glimmer_model_test 137/0 with sections J+K, nemochonk_vision_seat_test 30/0), and the
eight Python modules (15/17/20/36/7/9, the driver's over the toy, test_server 253/253). No finding at any
severity; the plan's items are all done; three observations (one carried and still environmental, one
disclosed decision verified safe, one bookkeeping); the manager's card checks are listed at the end (nine,
the report's own, carried).

## Findings

No high, medium or low findings. The diff is additive where it must be, the feature-OFF paths are
byte-identical (verified below), no nested acquire, no stdout change, no generated file touched, no
out-of-repo paths, no secrets, D-069 clean, no test weakened. Three observations, none requiring action:

- **O1 (carried from the re-review, still environmental)**: `serve/test_model_host.py`'s `HostServerTest`
  errors under the toy binary set while the manager's card hold is live - I reproduced it at HEAD (the hold
  now reads "until 09:27 PST: Glimmer speed work", GPUs 0-3; the hold file is outside this worktree and the
  release is the manager's). The file is not in this diff; the ctest-registered runs of the module
  (`host_e2e_py`, `host_fake_cards_py`) both pass (the former's Python has no jinja2, so the server half
  skips there - why ctest passes while the venv run errors), and the direct run without the toy is 54 OK /
  51 skipped, exactly the report's figures. On the manager's card list as item 8.
- **O2 (the report's disclosed decision, verified safe)**: `settings_seed` (app/model_host/host_main.cpp:228)
  seeds `mmproj` but not `vision_exe` from a `--settings-file` config. Every shipped path is unaffected: the
  driver passes `--vision-exe` through argv (serve/model_host.py:271 `host_args`, :56-57 of the diff), and
  `--plan`/`--describe` never bind (host_main.cpp:777-813 returns before the bind at :940), so the CTX-3
  setup check is unaffected; a direct `--serve --settings-file` of a Glimmer config would refuse the bind by
  name (glm_tower.cpp:21 "the vision program is not configured") - a named refusal, never a silent start.
  Leaving the seed as today's is also what the plan's own conflict rule prescribes (today's code wins where
  it was changed since; the seed is today's addition, and the branch predates it).
- **O3 (bookkeeping)**: the report's "33 files, +4378 / -73" counts the port without the report itself; the
  full range is 34 files / +4689 / -73 (the figures reconcile: 4378 + the report's 311 lines = 4689; the
  30 code files are +3212 once the three carried record files - FIX-REPORT.md, REPORT-gl-pictures-141.md,
  REVIEW-RESULT.md - come out too). No action.

## The port's conflict resolutions - verified (the plan's step 2, the port's real work)

The new files are byte-identical to the reviewed branch (verified: `git diff saguaro/q1-gl-pictures-141
HEAD` is empty for models/glimmer/vision/, tools/glimmer/vision/, serve/families/glimmer.py,
serve/test_glimmer_pictures.py, serve/test_glimmer_video.py, glm_tower_test.cpp, fake_vision_reader.cpp,
test_setup_pictures.py), so the review below is the shared files' resolutions plus the whole:

- **host_loop.cpp - the place and the start moved to `open()`** (conflict 8, the report's own account
  checked line by line): `admit()` keeps the header read and the `pic_heads` move; the place and the start
  run in `open()` right after `r.reused` is set and before the phase turns to reading
  (host_loop.cpp:505-508: `if (!r.req.pictures.empty() && first_picture(r, r.reused) >= 0) { pic_place(r,
  rec); pic_start(r); }`). The record exists only from `open()` on today, and the place must count the
  asking conversation's own bytes - the fifth park/restore case (its own K/V parked, host_loop's test:598-620
  in host_pictures_test.cpp) passes on both seats, which is the check that this reading holds.
  `first_picture` is monotonic in pos (host_loop.cpp:845-856: it returns the first picture whose span end is
  past pos, so a -1 at open stays -1 at any later pos), so `read_one`'s lazy `if (!r.pic) pic_start(r);`
  (host_loop.cpp:690) is near-dead after the open() check, and if it ever fires the encode runs at the
  tower's current `want_gpu_` - default false, the CPU (R1's order's safe fallback; the report's open
  question, decided and disclosed).
- **read_one's guard** (host_loop.cpp:676-680): while the row's encode is in flight and its record is one
  the place parked, the row is skipped before `resume()` - the record stays parked (today's `resume()` would
  re-reside it mid-encode and undo the park). When the encode is not the one that parked the record (the
  common case), today's overlap is untouched. `pic_drop` clears the bookkeeping and leaves the records parked
  (host_loop.cpp:964-965 - the store's own semantics, as on the branch). `restore_pics` sits in today's
  done branch before the failed/build checks (host_loop.cpp:695), idempotent (the list clears on the first
  call, :1102), reverse park order.
- **No nested acquire**: `pic_place` runs on the loop thread and calls only `tower_->place()` (pure
  computation on the facts, glm_tower.cpp:46-60, no mutex) and `tower_->set_gpu()` (the lock-free atomic
  store, glm_tower.cpp:63-73 - the F1 fix, carried byte-identical); the tower's `mu_` is held by `encode`
  across its readline alone (glm_tower.cpp:123-125) and by the destructor; `pic_start` takes HostLoop's own
  `enc_mu_` (host_loop.cpp:858-878), never the tower's. `pic_parked` is loop-thread-only (set in `pic_place`,
  read in the guard and `restore_pics`, cleared in `pic_drop`); the encode thread touches only the job's
  atomics.
- **glm_model.cpp**: `walk()` grew `pics = {}` / `pos0 = 0` defaults (glm_model.cpp:1717) - the decode path
  (every other caller) is byte-identical; the splice runs only for a non-empty `pics` (:1722-1735, the width
  refusal by name, the uncovered picture left alone); `do_prefill` passes today's `feed_drafter({&row, 1}, m)`
  span shape and the branch's `walk(chunk.data() + t0, m, rc.pictures, row.pos + t0)` (:2755) - both kept.
  `ReadCtx::pictures` defaults empty (model.hpp:288).
- **serve/server.py**: today's sides-and-pixels key formula won over `all_pics` (serve/server.py:7129-7131) -
  for an image-only request `all_pics == pics` (vframes empty), so today's keys are byte-identical; the
  branch's family dispatch (`prep = glimmer if ... else nemochonk`, :7121) kept. A video-only or
  image+video request on a non-Glimmer model host enters the branch and raises the same ValueError text as
  the base raised at the same point (:7117 vs the base's :7108 equivalent) - the OFF behaviour is
  result-identical. `nemochonk.expand_ids`'s body is unchanged (the `vframes` parameter is accepted and
  unused - its docstring says why).
- **host_main.cpp**: `vision_exe` joins today's `Args` (:91), the `--vision-exe` parse sits beside today's
  `--devices` line (:149), `cfg.vision_exe = a.vision_exe` (:755), usage updated (:123). The tower is
  built in `do_bind` only when `cfg.mmproj` is non-empty (glm_model.cpp:1315-1322) - no mmproj, no tower,
  no behaviour change.
- **host_loop.hpp**: the Row carries today's `lane/turn/t_read` and the place's `pic_gpu/pic_parked`
  (host_loop.hpp:227-231) - additive.
- **saguaro.py / tools/glimmer**: the branch's plumbing (compile_vision_glimmer, glimmer_vision_reader,
  `--vision-exe` through host_config) met today's rewritten CTX-3 comment; today's comment kept, the
  plumbing kept. `host_config` writes `mmproj` + `vision_exe` together or neither (setup.py:303-308) - an
  mmproj without a reader is never named. The catalog change (the default pack's mmproj out of held_types,
  pins kept: size 1664293760, sha256 7b7ccaf0..., the same pin held_types carried) is covered by the new
  test_setup_pictures.py's nine tests (default pack carries it, the download weighs it, the other packs stay
  text only, the other repos' mmprojs stay held, the entry offers it, mmproj+reader together, no reader no
  mmproj, no mmproj text only, the default files carry it).
- **The record files** (REVIEW-RESULT.md, FIX-REPORT.md, REPORT-gl-pictures-141.md): the branch's versions
  taken as the report says - the port's tip carries the gl-pictures-141 review history; the sibling
  branches' own versions meet these at the merges (the manager's).

## The checks I ran myself at HEAD (CPU/compile only, one at a time, no GPU)

Builds (ref/RULES.md: only the targets the change touches, at most 6 jobs, nice -n 10; the changed sources
touched first so the compilers really ran):

- CPU (`scratch/build-cpu`, Release, MAYA_BUILD_TESTS=ON, MAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257):
  `glimmer_vision saguaro_host glimmer_model saguaro-model` + the seven test binaries + `fake_vision_reader`
  + `saguaro-model-toy` + `saguaro-model-fake` + `nemochonk_model_run` + the header consumers `ds4_spec_test`,
  `glm_spec_test`, `qfn_model`: rc 0 (scratch/review/cpu-build.log), zero errors.
- CUDA (`scratch/build-cuda`, nvcc 13.1 at /usr/local/cuda-13.1/bin/nvcc, sm_75, MAYA_ENABLE_CUDA=ON,
  tests off, -j 6): `glimmer_vision saguaro_host glimmer_model saguaro-model`: rc 0, 23 steps
  (scratch/review/cuda-build.log); the single warning line is engine_server.cpp:51's unused function - a
  pre-existing warning in a file this port did not change (it rebuilds because model.hpp changed).
- `vision-glimmer` (`scratch/build-vision-glimmer`, over the pin fetched into `scratch/llama.cpp`): rc 0,
  zero warnings (scratch/review/vision-build.log); the step 1 report's start-path smokes reproduce: usage
  rc 2, `--version` rc 0, a bad mmproj "ERR cannot load the vision encoder" rc 1
  (scratch/review/vg-*.log). No device touched (the CPU build, the missing mmproj).
- HIP: the tool's configure was run once (the coder's, with --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 - the cache verifies all three); I ran
  `-fsyntax-only` through the tool's own `entry_command` for the changed files the database carries
  (scratch/review/hip_check.py, log scratch/review/hip-check.log): **5 of 5 clean for gfx1201** -
  host_main.cpp, glm_model.cpp, glm_proc.cpp, glm_tower.cpp, host_loop.cpp. The six changed files without a
  database entry, stated: the five test sources (the HIP configure compiles no tests) and
  tools/glimmer/vision/glimmer_vision.cpp (its own CMake project). The changed headers ride the entries that
  include them. The full sweep of 668 files is the integration's - not run here, per ref/RULES.md.

The C++ modules the report names (fixtures already in the build dir, sha256-checked; one at a time):

| module | my result | the report's figure |
| --- | --- | --- |
| glm_tower_test | 47 checks, 0 failed | 47 |
| host_pictures_test | passed, both seats ("host seat" + "device seat (gpu::fake)"), incl. the five park/restore cases and F1's loop-level case | passed |
| host_loop_test | passed, both seats | passed |
| host_place_test | 256 checks, 0 failed | 256 |
| glm_vision_test | 232 checks, 0 failed | 232 |
| glimmer_model_test | 137 checks, 0 failed (sections J + K ran; its temp files cleaned up) | 137 |
| nemochonk_vision_seat_test | 30 checks, 0 failed (via ctest with its fixtures) | 30 |

The Python modules (`/opt/llm/saguaro/.venv/bin/python -m unittest`, one at a time):

| module | my result | the report's figure |
| --- | --- | --- |
| serve.test_glimmer_pictures | 15/15 | 15 |
| serve.test_glimmer_video | 17/17 | 17 |
| serve.test_nemochonk_pictures | 20/20 | 20 |
| serve.test_glimmer_encoding | 36/36 | 36 |
| serve.test_glimmer_vision | 7/7 | 7 |
| tools.glimmer.test_setup_pictures | 9/9 | 9 |
| serve.test_model_host | ctest host_e2e_py passed; ctest host_fake_cards_py passed (gpu::fake cards); direct without the toy 54 OK / 51 skipped; with the toy the driver's halves pass, HostServerTest errors on the manager's card hold (O1) | as stated |
| serve.test_server | 253/253 | 253 |

Every test of the original (REPORT-gl-pictures-141.md's list, grepped) is there and passes; the port adds
test_server (the changed serve/server.py's own tests). No test changed from answered to refused/fails and no
assertion was weakened: the changed existing test files are additive (host_pictures_test.cpp +257 with a
defaulted Rig parameter; toy_family.{hpp,cpp} +44 of knobs and the test-side tower swap; glm_model_test.cpp
+117 with a defaulted `read()` parameter), and the catalog change's tests are new.

The feature-OFF paths, verified: no mmproj - no tower built (glm_model.cpp:1315), `tower()` null, no run()
line (host_loop.cpp:184's `if (tower_)`), no place/start (no pictures admitted without a tower), `walk()`'s
defaults keep the decode path; NemoChonk and the other families - the server branch's keys, blob and marker
swap result-identical to the base (above), `expand_ids`'s body unchanged; the non-Glimmer video refusal
keeps the base's exact wording. D-069: the place reads the facts (free VRAM, parkable bytes, host RAM, the
loan - numbers from the card and the store), never a product name; the T4/P40/RDNA mentions in the tree are
pre-existing comments reading arch numbers (glm_vision.hpp, not a file this port changes) and pre-existing
setup text. Generated files: serve/qfn_engine.py's diff is empty. No out-of-repo paths and no secrets in the
added lines (grepped). One log line at load says the step is on (host_loop.cpp:184-188, stderr, inert
without a tower - ref/RULES.md's line). Nothing pushed (the manager's job; the branch is local).

## Plan conformance

| PLAN-gl-pictures-port-142.md item | status | evidence |
| --- | --- | --- |
| 1. Find the branch's own commits (from its first for this job to its tip) and list them | done | the report's 12-row table (`f63545d113`..`70b45e2080` -> `138a3157d1`..`475149530b`), committed in `4949920e76`; the list also at scratch/step1-branch-commits.txt; the original branch is local and I verified both ends (f63545d113 = step 1, 70b45e2080 = the re-review) |
| 2. Cherry-pick them onto this branch in order (no -x; author and message kept), resolving each conflict - today's code wins where it was changed since, the job's intent kept - and note each one | done | the twelve commits in order on the branch (git log verified; authorship kept - f63545d113 and 138a3157d1 both Ken Sanislo); the report's ten conflict notes, each verified above (host_loop's open() adaptation, the read_one guard, server.py's key formula, glm_model's walk/feed_drafter, host_main's Args/parse/cfg, host_loop.hpp's Row, saguaro.py's CTX-3 meeting, the record files) |
| 3. Name where the merges with saguaro/q1-mmproj-reserve-142 and saguaro/q1-host-encode-stop-142 will meet (not copied from them) | done | the report's "places the merges will meet" section: file-by-file for both branches (model.hpp's seat, host_loop.hpp's declaration block, host_loop.cpp's encode thread's two sides, the test files' shared cases() body, toy_family's class, REVIEW-RESULT.md), with the two design questions named (GlimmerTower::encode's new signature; pic_waiting vs the read_one guard) |
| 4. Build what it touches (CPU targets), run the tests its report names and the Python tests of the files it changes; every test of the original there and passing | done | the report's check tables; re-run by me at HEAD - the builds rc 0 (CPU, CUDA, vision-glimmer), the HIP check 5/5 clean, the seven C++ modules and eight Python modules at the report's exact counts (the tables above); the original report's full test list grepped and covered |
| Finish: REPORT-gl-pictures-port-142.md (the commits, conflicts, test counts, what a card check still has to show) | done | committed as `4949920e76`; the card-check list carried and re-listed below |

Rules checked: none touched (SPEC-saguaro.md absent, verified - plans/arch-next/SPEC-saguaro.md does not
exist in this worktree). ref/RULES.md (the plan's binding ref) holds: builds of the touched targets only at
<= 6 jobs nice -n 10, the HIP check compile-only over the changed files with no full sweep, the one load line
(host_loop.cpp:184), commit per piece (the twelve cherry-picks + the report), no push.

## What a card check still has to show (the report's nine, carried; none run here - the manager's)

1. The park/CPU order on the RX 9070 XT and one T4: a picture request whose loan does not fit beside the
   model parks the room, encodes on the card and restores - and with no room to park falls back to the CPU
   and still answers; the per-encode place line read against the card's free figure at the moment.
2. The loan's measured replacement: kVisionLoanEstimate (1.8 GiB) is the plan's figure; the card job
   measures the program's actual peak and replaces it term by term (glm_place.hpp and glm_spec.hpp's vision
   fact).
3. F32 accumulation on the cards: the KL/numeric check of the card-side reader against the CPU program's
   rows on the T4 (sm_75) and the RX 9070 XT (RDNA4).
4. The rows against the real mmproj: the host's SVE1 answer against mtmd's own embeddings for real pictures
   and real video frames through vision-glimmer over the published INT4 mmproj.
5. vision-glimmer builds on a setup machine: the --setup reader build over the pin's checkout on the card
   PC's toolchain, and --setup --rebuild repairing a stale one.
6. Two chats and a saved picture chat on the real model: interleaved picture conversations with traffic
   beside them; a restarted host resuming a saved picture chat; a changed picture - same size, so the same
   tokens - another chat.
7. The multi-card mapping: pic_place reads the free VRAM of cfg_.head_dev while the vision program picks its
   own GPU; the two agree on single-card PCs.
8. HostServerTest (serve/test_model_host.py's server-level half) with the manager's card hold released -
   with the toy binary set it errors on the hold rather than skipping (O1; the hold is live until 09:27 PST
   at the time of this review).
9. The Windows build (N1's SetHandleInformation change): no Windows toolchain on this host.

## Compliance

REVIEW-RESULT.md the only file written and committed (named-path add, superseding the carried version - the
gl-pictures-141 re-review stays in git at `475149530b`); no code edited, nothing else committed. No GPU test
binary run, no engine, no nvidia-smi/rocm-smi load: the builds are compile-only, the HIP check is
syntax-only, the vision-glimmer smokes are its own start paths on a missing mmproj, the tests are the
CPU/compile ones (host_pictures_test's "device seat" is gpu::fake). Worktree-contained; scratch/review/ for
every log and driver; relative paths only (the agreement's exceptions: /opt/llm/saguaro/.venv/bin/python,
and the toolchain paths the plan's HIP configure and the CUDA compiler name). No cd, no git stash, no
pkill -f/pgrep -f. No sub-agents. The plan's test modules ran one at a time. No Co-Authored-By /
Claude-Session / Assisted-by lines. No git add -A. Nothing pushed (the manager's job).