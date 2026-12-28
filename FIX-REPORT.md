# FIX-REPORT - ling-pictures-144 (the review's findings, fixed)

Reviewed: `REVIEW-RESULT.md` (verdict FIX-FIRST) against `PLAN-ling-pictures-144.md`, range
`4987a434..c471f69da1`. One commit per finding below; the tree was clean at the report commit
`c471f69da1` when this work started. No GPU was used here (the brief's rule): GPU code was built, the
CPU-only tests run, and the card tests are listed for the manager at the end.

Fix commits, in order:

- `b5d966ca03` - F1 + F2 (the blocking pair) + the test the fix must carry
- `3949bc2812` - F3 (the latent trap) + its test coverage
- `aa2d5ecd06` - O1 (the report's citations)

## Findings

### F1 (FIX-FIRST) - `place()` guarded on mutable per-request state: one refused picture ended every later
picture request until restart - FIXED (`b5d966ca03`)

- What changed: the guard `if (!want_gpu_) return plan;` is gone from `LingTower::place()`
  (`models/ling/ling_host.cu`). `place()` is now a pure function of the facts - the review's fix direction,
  and the cited reference's own shape (`QfnTower::place` guards on the immutable `cfg_.gpu`,
  `models/qfn/qfn_tower.cpp:99-112`). The facts carry the decision, and the encode-side refusal by name
  (`encode`: `want_gpu_` false -> "the picture tower computes only on a card (Ling has no CPU reader)")
  remains the by-name end for a job the facts placed off-GPU: a refused picture ends that request only, as
  the plan's words ask.
- The test that fails without it: new `models/ling/tests/ling_tower_test.cpp` (target `ling_tower_test`,
  `models/ling/CMakeLists.txt`, over the engine build since the seat adapter lives in `ling_host.cu`).
  Its F1 check: after a prior off-GPU placement (`set_gpu(false)`, what the encoder thread does for a job
  the facts placed off the card), `place()` with ample free VRAM returns `gpu=true` - the old guard answered
  `gpu=false` and every later picture request was refused the same way until the host restarted.
- Proof, recorded (`scratch/fix_f1_proof_before.log`, `scratch/fix_f1_proof_after.log`): the test was built
  and run against the unfixed code first - 7 checks, 1 failed, `FAIL 103: p.gpu && p.park_bytes == 0` (the
  F1 check; the other six pass) - then the guard came out and it was rebuilt and re-run: 7 checks, 0 failed.
- The test needs no card, as the review's fix note says: `place()` reads only `want_gpu_` and the facts;
  the tower is never loaded and no CUDA API is called (the binary links the engine - the seat adapter is in
  `ling_host.cu` - but runs entirely on the host). The two `encode` calls in it refuse before the tower
  loads (a missing blob: `img1_headers` answers false + err; see F3).

### F2 (FIX-FIRST) - data race on `want_gpu_`: plain bool, two threads, no synchronization - FIXED
(`b5d966ca03`)

- The review's primary resolution is applied: `place()` no longer reads `want_gpu_`, so the member is no
  longer cross-thread - `set_gpu` and `encode` both run on the encoder thread only (verified: `run_tower`
  is reached only from `encode_loop` / `encode_cached`, `runtime/sched/src/host_loop.cpp:1331,1390,1474-1475`,
  and `place()` only from `pic_place` on the loop thread, `:1635`).
- On top of that the member is `std::atomic<bool>` (`models/ling/ling_vision_host.hpp`) - the cited external
  twin's own convention (`models/glimmer/vision/glm_tower.hpp:105`) - so the flag is safe for any caller
  and `set_gpu`/`encode` read and store it lock-free. The comment records the convention: `place()` must
  never read it (that is F1).

### F3 (latent) - `on_gpu_` is a stale-answer trap, and the class's locking discipline is inconsistent -
FIXED (`3949bc2812`)

- `on_gpu_` is reset at every `encode`'s start (`models/ling/ling_host.cu`) and set true only by a completed
  encode: a refusal or a failure leaves it false. The trap - after the first success plus any later refusal,
  `on_gpu()` still answered true - is closed. A completed encode is the card test's ground (no card here);
  the two refusal paths are pinned offline by `ling_tower_test` (14 checks, 0 failed).
- One convention for the class's two per-request flags, as the review asks: both are `std::atomic<bool>`,
  read lock-free, written by the encoder thread; `mu_` guards the tower's lifecycle alone - the glimmer
  twin's convention (`models/glimmer/vision/glm_tower.hpp:99-108`). Latent today (no `on_gpu()` caller in
  the host loop, the review verified), so no behaviour change ships; the convention closes the trap for the
  next caller.

### O1 (nit) - family-reference citations incomplete - FIXED (`aa2d5ecd06`)

- `REPORT-ling-pictures-144.md` now quotes all three family references file:line, as the plan asks:
  nemochonk's `NcTower` at `models/nemochonk/model/nc_vision.hpp:28` (named without a line before), and
  glimmer's `GlimmerTower::place` at `models/glimmer/vision/glm_tower.cpp:53-69` beside qfn's
  `models/qfn/qfn_tower.cpp:99-112` (glimmer was uncited before). The glimmer span is the verified one:
  the function opens at :53 and closes at :69 (the review's 53-68 stops at `return plan`).

### O2 (convention) - the REPORT force-add vs ref/RULES.md 12-28 - NOT CHANGED (the manager's decision)

- The review says the manager decides; the practice is the base commit's own documented convention (the
  four tracked REPORT-*-144.md precede). Left as committed. This report follows the same practice: it is
  excluded by the repository's info/exclude (`FIX-REPORT.md`, line 43) and is committed with `git add -f`,
  the way the branch's REPORT was (`c471f69da1`, noted in O2).

### O3 (observation) - the feature-OFF path is behaviour-identical, not byte-identical - NOT CHANGED (accepted)

- The review's own verdict is "Acceptable; recorded for completeness": the OFF path's `set_images({})` is a
  provable no-op, the old refusal's replacement is unreachable through the server when off, and the switch
  default is untouched and pinned. No action.

### O4 (observation) - stray file outside the worktree (the reviewer's own) - NOT TOUCHED (outside my reach)

- `/data/llm/review_cuda_build2.log` is the reviewer's, outside this worktree. My brief forbids touching
  any path outside the worktree, so it stays; the reviewer's own note says deletion is denied by the
  harness rules. No branch defect, no effect.

## What was run here (no GPU, per the brief)

- CUDA build - the targets the fix touches only (`scratch/build-cuda`, the review's tree reconfigured with
  `-DMAYA_BUILD_TESTS=ON`, nvcc 13.1 at `/usr/local/cuda-13.1/bin/nvcc`, arch 80): `ling_model` (the
  changed `ling_host.cu` and `register.cpp` over the changed header) and the new `ling_tower_test`, built
  after each C++ commit, zero warnings (`scratch/fix_build.log`, `scratch/fix_build_f3.log`). Job count:
  the first build ran before I capped it (5 steps, `nice -n 10`, ninja's default jobs on a 20-core host -
  noted for honesty); every build after used `-j 6`.
- HIP - `-fsyntax-only` on the files this branch changed that have a HIP part: `models/ling/ling_host.cu`,
  OK after each of the two C++ commits (`scratch/fix_hip_check.py` over the `tools/hip_syntax_check.py`
  database configured once with `--rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`; only the changed entries, never the full
  sweep - `scratch/fix_hip_check.log`, `scratch/fix_hip_check_f3.log`).
- Files with no HIP part, needing no HIP check (said so, per the brief): `models/ling/ling_vision_host.hpp`
  (a header - no compile entry), `models/ling/tests/ling_tower_test.cpp` (new; a `.cpp` under `models/` -
  the root's HIP GLOB covers `src/ bench/ tests/` only), `models/ling/CMakeLists.txt` (build script),
  `REPORT-ling-pictures-144.md` (markdown).
- CPU tests, one at a time: `ling_tower_test` - 7 checks, 0 failed at F1; 14 checks, 0 failed at F3
  (`scratch/fix_f1_proof_after.log`, `scratch/fix_ling_tower_test_f3.log`). `ling_spec_test` - 191 checks,
  0 failed, on the CPU tree rebuilt after each header change (`scratch/fix_ling_spec_test.log`,
  `scratch/fix_ling_spec_test_f3.log`). `serve.test_ling_pictures` - 11 tests, OK. `serve.test_ling_host` -
  26 tests, OK, and with `MODEL_HOST_TEST_TOY=scratch/build/saguaro-model-toy` - 26 tests, 0 skips
  (`scratch/fix_test_ling_pictures*.log`, `scratch/fix_test_ling_host*.log`).
- No CUDA/HIP test binary was run on a card, no engine started, no `nvidia-smi`. `ling_tower_test` links
  the engine but calls no CUDA API - it is the review's own sanctioned "unit test over `place()` ...
  constructible without a card", run on the host.

## Card tests left to the manager (unrun here)

From the review's list, plus the fixes' own traces:

1. Build `saguaro-model*` and the Ling family for the card's arch (T4 = sm_75), then the golden:
   `python3 tools/ling/exactness_check.py --bin <the saguaro-ling build> --gguf <Ling-3.2-air.gguf>
   --mmproj <mmproj-BF16.gguf> --gpus <the T4's id> --quick`
2. Start the host with `SAGUARO_LING_HOST=1` and the Ling config carrying `--mmproj`, send the picture
   prompt: the greedy hash must match the golden - the ground for the engine-bound halves
   (`LingTower::encode`'s IMG1/SVE1 pair, the M-RoPE delta's ride across chunks) and for pictures in a
   second turn.
3. The latch's real-world trace (F1's fix, on the card): two consecutive picture requests where the first
   is refused (no room) must not disable the second once the card frees - and the same for the transient
   card-failure trace (a card-side encode failure, then a later request with room, placed on the card
   again). Both go through the same removed guard.
4. F3's report side, if/when a caller of `on_gpu()` exists: after a refused picture it answers false (the
   old member would have kept answering true after an earlier success).