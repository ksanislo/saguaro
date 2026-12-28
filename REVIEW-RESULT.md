VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - ling-pictures-144 (Ling unit 5: pictures on the model host) - re-review

Reviewed: `git diff 4987a434167472ad39c8fd328fa0e4b8be84f41f..HEAD` (HEAD `3dae5ff847`) on branch
`saguaro/q1-ling-pictures-144`, against PLAN-ling-pictures-144.md, REPORT-ling-pictures-144.md and
FIX-REPORT.md. The range's branch-own commits are the five the prior review saw (`b0181e1db1` C++ half,
`4dfe0c175b` fake-card test, `c64f3465b1` merge of `saguaro/q1-int-144`, `35f1d3af6a` server half,
`c471f69da1` report) plus the fix round this re-review covers (`b5d966ca03` F1/F2, `3949bc2812` F3,
`aa2d5ecd06` O1, `3dae5ff847` fix report); everything else in the range came from the already-reviewed
`q1-int-144`. Read-only: no code touched, this file is the only output.

The prior review was FIX-FIRST on one blocking pair (F1 the `want_gpu_` latch, F2 its data race) plus a
latent trap (F3) and a citation nit (O1). **All four are fixed and verified here.** The plan is now fully
conformant - all twelve items done - and every build and test I re-ran is green. One cosmetic nit and a
handful of observations stand; none blocks the merge.

## The fix round, verified

### F1 (was FIX-FIRST) - `place()` guarded on mutable per-request state - FIXED (`b5d966ca03`)

- The guard `if (!want_gpu_) return plan;` is gone from `LingTower::place()`
  (`models/ling/ling_host.cu:67-79`); `place()` is now a pure function of the facts, the shape
  `QfnTower::place` follows (`models/qfn/qfn_tower.cpp:99-112`, which guards on the immutable `cfg_.gpu`
  at :101, never per-request state). A request the facts place off the card ends that request only -
  `encode` still refuses it by name (`models/ling/ling_host.cu:102-105`) - and the next request is placed
  from the facts of its own moment. The plan's exact words, "a refused picture ends that request only"
  (PLAN:4), now hold.
- The fix carries the test the prior review required: `models/ling/tests/ling_tower_test.cpp` (new target
  `ling_tower_test`, `models/ling/CMakeLists.txt:48-57`), the tower's first direct test. Its F1 check
  (`:104-108`: `set_gpu(false)` after a prior off-GPU placement, then `place()` with ample free VRAM
  returns `gpu=true`) is the check that fails without the fix. The coder's before/after proof is recorded
  and genuine: `scratch/fix_f1_proof_before.log` (`FAIL 103: p.gpu && p.park_bytes == 0`, 7 checks 1
  failed) then `scratch/fix_f1_proof_after.log` (7 checks 0 failed). I re-ran the test at HEAD: 14 checks,
  0 failed (`scratch/review_rerun_ling_tower_test.log`).

### F2 (was FIX-FIRST) - data race on `want_gpu_` - FIXED (`b5d966ca03`)

- `want_gpu_` is `std::atomic<bool>` (`models/ling/ling_vision_host.hpp:142`), the external twin's own
  convention (`models/glimmer/vision/glm_tower.hpp:105`, verified at that line), and `set_gpu` stores it
  lock-free (`ling_vision_host.hpp:122`). On top of that F1's fix makes the race moot for `place()`: the
  member is no longer cross-thread for the placement decision - `set_gpu` and `encode` both run on the
  encoder thread (`runtime/sched/src/host_loop.cpp` `run_tower`/`pic_place`), and `place()` reads neither
  flag. One convention for the class's two per-request flags, as the review asked.

### F3 (was latent) - `on_gpu_` stale-answer trap, inconsistent locking - FIXED (`3949bc2812`)

- `on_gpu_` is `std::atomic<bool>` (`ling_vision_host.hpp:143`), reset at every `encode`'s start
  (`models/ling/ling_host.cu:101`) and set true only by a completed one (`:137`); `on_gpu()` reads it
  lock-free (`ling_vision_host.hpp:110`). The trap - true after a first success plus any later refusal -
  is closed. `mu_` guards the tower's lifecycle alone, the glimmer twin's convention
  (`glm_tower.hpp:99-108`). No `on_gpu()` caller exists in the host loop today, so no behaviour ships; the
  convention is pinned offline by `ling_tower_test`'s F3 block (`:119-131`: a refusal and a missing-blob
  encode both leave `on_gpu()` false). Latent, fixed, no card needed for the two refusal paths.

### O1 (was nit) - family-reference citations incomplete - FIXED (`aa2d5ecd06`)

- `REPORT-ling-pictures-144.md` now quotes all three family references file:line, as PLAN:3 asks:
  nemochonk's `NcTower` at `models/nemochonk/model/nc_vision.hpp:28` (REPORT:14), qfn's
  `models/qfn/qfn_tower.cpp:99-112` and glimmer's `GlimmerTower::place` at
  `models/glimmer/vision/glm_tower.cpp:53-69` (REPORT:16). I verified each at its line: `nc_vision.hpp:28`
  is `class NcTower : public saguaro::model::vision::Tower`; `qfn_tower.cpp:99-112` is `QfnTower::place`;
  `glm_tower.cpp:53-69` is `GlimmerTower::place`.

## Nit

### N1 - four files the branch added end without a trailing newline

`models/ling/ling_vision_host.hpp` (`b0181e1db1`), `models/ling/tests/ling_tower_test.cpp`
(`b5d966ca03`), `serve/families/ling_pictures.py` and `serve/test_ling_pictures.py` (`35f1d3af6a`) each
end without a newline (git's `\ No newline at end of file`). The repo's core files end with one
(`serve/server.py`, `models/qfn/qfn_tower.cpp`, `src/ling/ling_main.cu` at the base), and sibling reviews
have flagged and fixed exactly this (`mm3-pictures-144`'s MERGE-WITH-NITS named "the two new files lack
trailing newlines"; `ling-draft-144` nit 7). Cosmetic, one character a file; the coder or the manager can
take it or leave it. (Two pre-existing files the branch touched, `serve/families/ling.py` and
`serve/test_ling_host.py`, also lacked one at the base - not the branch's doing.)

## Observations (not nits, not FIX-FIRST)

### O1' - the toy-host wiring test could not be re-run here: the cards are held by the manager's card test

`serve.test_ling_host`'s wiring test (`serve/test_ling_host.py:326`,
`test_the_server_moves_a_ling_config_onto_the_host`) starts the toy host; the toy refuses to start while
the GPUs are held - right now by `mangonel-144-ling` ("1.4.4 card tests, Ling first", all GPUs, until
15:23 PST), the manager's own card run. The test passed in the prior review
(`scratch/review_test_ling_host2.log`: 26 OK) and the coder's run (`scratch/fix_test_ling_host_toy.log`:
26 OK), both before the hold; the fix round touches no `serve/` file, so the wiring is unchanged. The
other 25 `test_ling_host` tests pass with and without the toy. Environmental, not a branch defect; the
manager's card run is exactly the ground this test stands in for. Left to the manager once the hold lifts.

### O2 - the REPORT / FIX-REPORT / REVIEW-RESULT force-add vs ref/RULES.md 12-28 (unchanged, manager's call)

As the prior review noted and the coder's FIX-REPORT agrees: ref/RULES.md 12-28 keeps REPORT-/
REVIEW-RESULT/PLAN- files out of the branch's tree, but the practice documented in the base commit
(`4987a43416`: "force-added past the info/exclude task-report entry the way the four tracked REPORT-*-144.md
precede") and followed by every prior review is to force-add them. `REPORT-ling-pictures-144.md` and
`FIX-REPORT.md` are tracked; this REVIEW-RESULT.md is committed the same way (named-path `git add -f` past
the shared git dir's exclude entry). The manager's integration drops it or `git rm --cached`s it at merge,
as with the branch's REPORT file. Not a coder defect.

### O3 - the feature-OFF path is behaviour-identical, not byte-identical (stands as accepted)

Unchanged from the prior review: with the feature off the OFF path calls `engine_->set_images({})` per
prefill chunk - a provable no-op - and the old by-name refusal's replacement is unreachable through the
server when off (admission rejects first). The switch default is untouched (`serve/model_host.py`
`DEFAULT_HOST=False`; `test_the_default_stays_saguaro_ling` pins it). The fix round does not touch the OFF
path. Accepted; recorded for completeness.

### O4 - the prior reviewer's stray file outside the worktree (unchanged, outside reach)

`/data/llm/review_cuda_build2.log` - the prior reviewer's own misdirected redirect, outside this worktree.
Not a branch defect; my brief forbids touching any path outside the worktree, so it stays.

## Verified clean (no findings)

- **Merge resolution** (`c64f3465b1`): the prior review verified the six conflicted Ling files are sound
  unions; the merged state builds and tests pass (re-confirmed here).
- **Generated file** `serve/qfn_engine.py`: empty diff over the whole range (it is edited directly, its
  generator gone since 12-05; untouched here).
- **Locks / threads / stdout**: no nested acquisition of a non-reentrant lock - `encode` holds `mu_` across
  its work and nothing it calls re-takes `mu_`; `set_device` takes `mu_` but runs at loop start before the
  encoder thread exists; `set_gpu`/`on_gpu`/`place` touch no lock (the two flags atomic, F1/F2/F3). No new
  stdout writes; every new log line goes to stderr like the host loop's.
- **Engine changes are additive / behaviour-preserving**: `src/ling/ling_model.{hpp,cu}` gain `host_mrope`
  (a new seam only the host calls); `src/ling/ling_vision.{hpp,cu}`'s room arithmetic moves verbatim into
  the header (constants become aliases, `align256`->`vision_align` and `max_room_bytes`->`vision_max_room_bytes`
  identical - I compared each term). `src/ling/ling_main.cu` (the old program's loop) is untouched, so
  `saguaro-ling` keeps working unchanged and stays the default.
- **Server half gated**: `--mmproj`/`--vision` are handled only in `serve/families/ling.py`'s `to_host()`
  (host mode); the default switch and the old-program path are untouched; `--vision` values other than
  off/0 are refused by name, `--mmi1`/`--image`/`--vision-dump-emb` stay refused.
- **No paths outside the repo, no secrets** in any branch-own commit (scanned); **D-069 clean** - no
  card-product-name decision in the code (the report's "one T4 first" is the plan's own test procedure).
- **Citations** verified at their lines (above); the loan figures the report books re-derive from the
  engine's own `vision_max_room_bytes` at `max_side` 2048 -> `(2048/32)^2` = 4096 tokens a picture.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Merge `saguaro/q1-int-144` first, build on the merged state (added 12-28, binding) | done (`c64f3465b1`; conflicts resolved in six Ling files, sound unions; build + tests on the merged state) |
| 2 | Real port onto shared code (runtime/, app/model_host, serve/); old program's loop never called or wrapped | done (`b0181e1db1`, `35f1d3af6a`; `models/ling` family + `src/ling` seam + `serve/families/ling_pictures.py`; `src/ling/ling_main.cu` untouched) |
| 3 | Family references (nemochonk, glimmer, qfn) quoted file:line in the report | done (`aa2d5ecd06`; all three quoted and verified at their lines - O1 closed) |
| 4 | Tower = `src/ling/ling_vision.cu`, a `vision::Tower` as Glimmer's / Qwen's | done (`b0181e1db1`; `LingTower : vision::Tower`, delegates to the engine's `ling::VisionTower`) |
| 5 | Card memory borrowed from the experts and given back | done (`b0181e1db1`; `peak_bytes` -> `vision_loan_bytes`, `app/model_host/host_plan.hpp:188,243`; `release_idle`, nothing resident between encodes) |
| 6 | 3-axis positions of a picture's rows in the prompt read | done (`b0181e1db1`; engine M-RoPE prefill + `set_pictures` + rope delta via `meta.reserved[0]`, `models/ling/ling_host.cu:406,430`) |
| 7 | Picture key in the conversation identity (same text + other pictures never share state) | done (shared mechanism, `serve/server.py:7101-7108`; Ling flows through it, nothing family-specific added) |
| 8 | Pictures in a second turn | done structurally (`store_round` pins the delta carry; `set_pictures` per prefill); the engine-bound proof is the card test's ground, which the plan's own "NO card, no model start" places with the manager |
| 9 | A refused picture ends that request only | done (`b5d966ca03`; the `want_gpu_` latch is gone - `place()` a pure function of the facts, `ling_host.cu:67-79`; `ling_tower_test` pins it and fails without the fix) |
| 10 | Old program (`saguaro-ling`) keeps working unchanged and stays the default | done (`serve/model_host.py` default off; engine changes additive / behaviour-preserving; `ling_main.cu` untouched; CUDA build clean; OFF path behaviour-identical, O3) |
| 11 | Fake-card tests plus one that FAILS without the change (proof) | done (`4dfe0c175b` records the `describe()` proof; `ling_tower_test` is the fix's fail-without-change test, `b5d966ca03`, before/after recorded; `serve/test_ling_pictures.py` 11, `serve/test_ling_host.py` 26) |
| 12 | Commit per step; REPORT with done / not done, card memory booked, card commands (one T4 first), known gaps | done (`b0181e1db1`, `4dfe0c175b`, `c64f3465b1`, `35f1d3af6a`, `c471f69da1` + the fix round; the report carries all four sections; force-add convention noted, O2) |

Rules checked: none touched - `plans/arch-next/SPEC-saguaro.md` is not present in this worktree (no `plans/`
directory, verified); ref/RULES.md 1.4.1 (switch default, one load-time line, refuse-by-name), 12-28
(no new `SAGUARO_*` reads; the report-file convention, O2) and D-069 (no card-product-name decisions) were
checked against the diff instead.

## What was run here (no GPU, per the brief)

- CUDA build of the changed targets (`scratch/build-cuda`, nvcc 13.1, arch 80, `nice -n 10 ninja -j 6`):
  `ling_engine ling_model ling_spec_test ling_tower_test saguaro-model saguaro-ling` clean; the changed TUs
  (`src/ling/ling_vision.cu`, `src/ling/ling_model.cu`, `models/ling/ling_host.cu`, `register.cpp`, the two
  test sources) force-deleted and rebuilt: exit 0, zero warnings (`scratch/review_cuda_rebuild.log`).
- HIP `-fsyntax-only` (`scratch/review_hip_recheck.py`, gfx1201, reusing the one-time configure's
  753-entry database - no reconfigure, no sweep): OK on the three changed files with a HIP part
  (`scratch/review_hip_recheck.log`). The rest have no HIP entry and need no check, said so: the headers
  (`ling_vision_host.hpp`, `ling_spec.hpp`, `ling_vision.hpp`, `ling_model.hpp` - they ride along in the
  three `.cu` files above), the two test sources (`models/ling/tests/*.cpp` - the HIP GLOB covers `src/
  bench/ tests/`, not `models/*/tests/`), `serve/*.py`, the docs and the reports.
- CPU tests, one at a time: `ling_spec_test` 191 checks 0 failed; `ling_tower_test` 14 checks 0 failed
  (host-only - it links the engine but calls no CUDA API: the only card path, `ensure()`, is unreachable,
  both `encode` calls refuse before it); `serve.test_ling_pictures` 11 tests OK; `serve.test_ling_host`
  26 tests OK (default, the wiring test skipped) and 25 pass + the wiring test blocked by the card hold
  with the toy (O1'). Logs: `scratch/review_rerun_*.log`.
- No CUDA/HIP test binary was run on a card, no engine started, no `nvidia-smi` / `rocm-smi` load. The
  cards are serving the manager's card test right now (O1'); I touched none of them.

## Card tests left to the manager (from the report and the FIX-REPORT, unrun here)

1. Build `saguaro-model*` and the Ling family for the card's arch (T4 = sm_75), then the golden:
   `python3 tools/ling/exactness_check.py --bin <the saguaro-ling build> --gguf <Ling-3.2-air.gguf>
   --mmproj <mmproj-BF16.gguf> --gpus <the T4's id> --quick`.
2. Start the host with `SAGUARO_LING_HOST=1` and the Ling config carrying `--mmproj`, send the picture
   prompt: the greedy hash must match the golden - the ground for the engine-bound halves
   (`LingTower::encode`'s IMG1/SVE1 pair, the M-RoPE delta's ride across chunks) and for pictures in a
   second turn.
3. The latch's real-world trace (F1's fix, on the card): two consecutive picture requests where the first
   is refused (no room) must not disable the second once the card frees - and the same for a transient
   card-side encode failure, then a later request with room placed on the card again.
4. F3's report side, if/when an `on_gpu()` caller exists: after a refused picture it answers false.
5. The toy-host wiring test (`serve/test_ling_host.py:326`) once the card hold lifts (O1').

The manager's `mangonel-144-ling` card run ("Ling first") is already in flight and covers 1-2.

REVIEW-RESULT.md the only file written and committed (named-path `git add -f` past the shared git dir's
exclude entry, the way every prior review commits it); no code edited; no GPU test binary run, no engine,
no `nvidia-smi`/`rocm-smi` load; worktree-contained (the brief's own toolchain paths for the HIP database
excepted), `scratch/` for every log; relative paths only; no `cd ..`, no `git stash`, no `pkill -f`/
`pgrep -f`; no sub-agents; tests one at a time, the plan's own; no Co-Authored-By/Claude-Session/
Assisted-by lines; no `git add -A`; nothing pushed (the manager's job).