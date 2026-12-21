# REVIEW-RESULT.md - gl1-5-vision (Glimmer GL1.5: vision + video, the vision process side)

VERDICT: MERGE-WITH-NITS

Reviewed `git diff b8ef817d..HEAD` (4 code commits + the report: `models/glimmer/vision/tower.hpp`,
`models/glimmer/vision/glm_vision.hpp`, `models/glimmer/vision/glm_vision.cpp`,
`models/glimmer/tests/glm_vision_test.cpp`, `models/glimmer/CMakeLists.txt`, `serve/families/glimmer.py`,
`serve/test_glimmer_vision.py`) against PLAN-gl1-5-vision.md and REPORT-gl1-5-vision.md.

Rules checked: none touched

## What I ran myself (all CPU-only; no GPU binary, engine or nvidia-smi)

- **CPU build** (`scratch/build-cpu`): `glimmer_vision` + `glm_vision_test` up to date; `glm_vision_test`
  re-run first-hand: **232 checks, 0 failed, rc 0** (matches the report).
- **`serve.test_glimmer_vision` + `serve.test_glimmer_encoding`** (`python -m unittest`): **35 tests, OK**
  (7 + 28, matches the report).
- **CUDA build, fresh** (`scratch/build-cuda-review`, cmake + Ninja, nvcc 13.1 at
  `/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`, `-DMAYA_ENABLE_CUDA=ON`,
  `-DMAYA_GGML_DIR` the worktree's fetched pin): configure rc 0, full build **rc 0, zero errors**, no warning
  from `models/glimmer` or `serve`; `libglimmer_vision.a` and `glm_vision_test` link, the family's `.cu`
  sources (`glm_tp.cu`, `head.cu`, ...) compile. (The report's "821/821" is the coder's accumulated build
  directory's edge count; a fresh configure gives the same graph, rc 0 - the substance of the claim holds.)
- **HIP syntax check, the plan's exact command** (`tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax
  --ggml .../llama.cpp-3cf03257 --arch gfx1201 -j 16`): **rc 0 - src/ 106 of 106, engines/qfn 82 of 82**
  (matches the report; this job adds no HIP source, so unchanged from the base is correct).
- **The two ports checked against the pin's own sources** (read from the worktree's fetched tree at
  `scratch/build-cpu/_deps/maya_llamacpp-src`): `grid_for()` is a faithful transcription of
  `tools/mtmd/mtmd-image.cpp:1682-1718` `muse_glimmer_grid_size()` (same scaling, same four candidates,
  same tie-break, same clamp fallback); `sparse_for()` is faithful to `tools/mtmd/clip.cpp:4585-4650`
  (window grouping, 1-indexed `rpos_w/h`, `inv_perm`, block-diagonal mask, `ds_perm` - line for line);
  `clip.cpp:783` carries `ggml_prec_set_acc(cur, GGML_PREC_F32)` (#35195, the substance of "pin >=
  d01252fb5e") and `mtmd-helper.cpp` the `duration x fps + 0.5` frame rule the plan's 2.0/600 replaces.

## Correctness

The code is clean. The grid and mask arithmetic in the test is re-derived from the window lengths' own
arithmetic (1024^2 + 256^2 + 256^2 + 64^2 for a 20x20 grid), not transcribed from the implementation;
the IMG1/SVE1 layouts match `serve/img1.py` byte for byte (`<4si` + per-picture `<qii`; `<5i` header +
float32 rows; `SVE1_MAGIC` 0x31455653); `MemoryWeights::read_layer`'s offsets cannot run past the buffer;
`choose_place` has no underflow (`loan - free_vram` is only reached when `free_vram < loan`);
`sve1_read` refuses a trailing partial record (the step-3 fix) and `sve1_write` removes a short file.
`loan_for`'s formula lands at 1.767 GiB, inside the plan's section 6 band, and the test checks each term.

- **Behaviour with the feature OFF is unchanged**: `serve/families/glimmer.py` is additive (the only
  pre-existing line touched is the file's last line, gaining its missing newline); `models/glimmer/CMakeLists.txt`
  adds a new host-only library and a test; `serve/qfn_engine.py` and every generated file are untouched; no
  shared code path is modified. The new library is dead code until GL1.1/GL1.6 link it.
- **Locks / threads / stdout**: no locks, no threads, no stdout writes (the test reports on stderr); no
  interleaving possible.
- **Tests exercise the change**: yes - 232 C++ checks over the ports, the loan, the place, the streaming and
  the synthetic encode (including determinism, a changed picture changing the rows, per-encode place choice,
  the 4,096-token maximum picture, and the non-IMG1 refusal), plus 35 Python tests over the server-side policy.
- **No paths outside the repo, no secrets**: the C++ test writes only relative files under its build dir and
  removes them; no env reads, no credentials.

## Plan conformance

PLAN-gl1-5-vision.md (no PLAN-UPDATE or RCA named; ref/PLAN-glimmer.md's GL1.5 row and DECISIONS Q9/Q10
read as its context):

| # | The plan's item | Status |
|---|---|---|
| 1 | the Glimmer tower from llama.cpp mtmd (pin >= d01252fb5e; read, port, MIT) | done (e2f54c8b2 - `grid_for`/`sparse_for` ported; verified against the pin's own tree, above; the graph itself stays mtmd's, per D-012) |
| 2 | F32 accumulation on T4 / P40 | done (e2f54c8b2 - `accum_for` glm_vision.hpp:78; the pin's own `clip.cpp:783` verified) |
| 3 | tower weights streamed from RAM per encode on every host | done (e2f54c8b2 - `WeightSource`/`MemoryWeights`, `SyntheticTower::encode`'s one-layer-at-a-time loop, high-water checked) |
| 4 | the CPU encode fallback chosen per encode from free VRAM | done (e2f54c8b2 - `choose_place` glm_vision.cpp:190, R1's order; re-chosen per encode, tested) |
| 5 | no load-time reservation (the activation loan is counted, Q9) | done (e2f54c8b2 - `loan_for`/`Loan::host_bytes`, `peak_bytes()` is the loan; nothing reserved, tested) |
| 6 | IMG1 | done (e2f54c8b2 - `img1_read`/`img1_headers`/`img1_pixels`, layout verified against serve/img1.py) |
| 7 | the preprocessor: 4,096 tokens a picture | done (e2f54c8b2 + d36650b8b - `Limits::tokens_per_picture`, `grid_for`'s cap, serve/families/glimmer.py's `TOKENS_PER_PICTURE`/`tower_max_pixels`) |
| 8 | video at 2 fps, <= 600 frames, 256 tokens a frame (ffmpeg) | done on this branch's side (e2f54c8b2 + d36650b8b - `video_for`, `video_frames`/`video_tokens`/`video_max_seconds`; the ffmpeg frame decode itself lives in mtmd's reader, which is GL1.1/GL1.6's ground - see observation O1) |
| 9 | the hand-off to the Model, a stub, defined on the vision process side only | done (e2f54c8b2 - `models/glimmer/vision/tower.hpp`; `include/saguaro/model/model.hpp` confirmed absent, the Model side untouched) |
| 10 | CPU tests on a synthetic tower | done (e2f54c8b2, extended 6d30b7051/8adc6290d - `glm_vision_test`, 232 checks 0 failed, re-run here) |
| 11 | CUDA build | done (e2f54c8b2..8adc6290d; re-run fresh here, rc 0) |

No required item is missing or deferred. The report's open questions (the reader binary, `pgrid = 32` from
the pin's comment, the pin's ordering against d01252fb5e not checkable offline, the per-family video wiring
in `serve/server.py`) are scope facts the plan itself supports - the plan's brief stops at the stub
interface, "no card", "commits on the local branch" - not skipped items.

## Findings by severity

### Nits (do not block)

1. `models/glimmer/vision/glm_vision.hpp:137` - the comment says a frame's span is "a sixth of a picture's";
   256 of 4,096 is a sixteenth (the tests - `glm_vision_test.cpp:226` and
   `serve/test_glimmer_vision.py:63` - say sixteenth). Comment only.
2. `serve/families/glimmer.py:73` - the docstring names `VIDEO_MAX_SECONDS`, which does not exist (the
   function is `video_max_seconds()`). Also both `serve/families/glimmer.py` and
   `serve/test_glimmer_vision.py` end without a trailing newline (the diff shows it).
3. `models/glimmer/vision/glm_vision.cpp:229` - `p.rgb.resize(n)` runs on untrusted width/height before any
   bound: a crafted blob with huge sides throws (`length_error`/`bad_alloc`) through `img1_read`, whose
   contract (glm_vision.hpp:199) is "raises nothing". `serve/img1.py`'s `MAX_COUNT`/`MAX_SIDE` guards are
   not mirrored. Reachable only by a hostile IMG1 blob on a path nothing here wires up yet; worth a bound
   when the reader lands.

### Observations (for the record, not findings)

- O1: the actual ffmpeg frame decode and the 2 fps wiring into the mtmd process live in the reader binary,
  which the report deliberately does not build (GL1.1/GL1.6's ground, no mmproj to run against). The plan's
  numbered deliverables do not include it; flagged here so the manager sees the boundary.
- O2: `Limits::pgrid = 32` and `n_embd = 1536` are the pin's comment and the plan's figures, unmeasured -
  the report says so and lists the real-mmproj geometry check under the manager's card batch.

## GPU / card work owed to the manager (nothing run here touches a card)

1. The loan's measurement on a T4 and a P40 (one 4,096-token picture, the three `LoanParts` terms confirmed
   or replaced) - the report's card batch item 1.
2. Whether the non-flash attention path needs F32 accumulation on the cards without BF16 (GR5) - the report's
   item 2, answered by the same encode.
3. No GPU test binaries were run by this review (none exist for this change; the CUDA build was compile and
   link only).

No BLOCKED.md: nothing here is blocked on a manager action, a missing tool or a scope decision - the plan's
items are all landed and verified, and the card batch is owed work, not a blocker.