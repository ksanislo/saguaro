# REPORT-gl1-5-vision - Glimmer GL1.5: vision + video, the vision process side

Plan: `PLAN-gl1-5-vision.md` (ref/PLAN-glimmer.md's GL1.5 row; DECISIONS Q9 revised = a+c, Q10).
Base: `saguaro/q1-int-gl0a` at b8ef817d3. Branch: `saguaro/q1-gl1-5-vision`. Four code commits plus this
report: 7 files, +1346/-1. No card, no GPU binary run, no engine.

## What the job is, and where it stops

GL1.5's tower is **external** (D-012; ref/ARCH-saguaro.md 9): llama.cpp's mtmd at the pin, which already
carries `PROJECTOR_TYPE_MUSE_GLIMMER`, the muse-glimmer graph and its preprocessor. So the job is the
family's **host side** of that process - the numbers, the steps and the files around the graph - plus the
hand-off ARCH 3 names and the plan scopes: *"The hand-off to the Model is a stub interface the GL1.1 work
(Opus, branch saguaro/q1-gl1-1-model) will call - define it in the vision process side only."*

The Model side is therefore untouched: `include/saguaro/model/model.hpp` is not in this branch and was not
created. `saguaro::model::vision::Tower` is defined in `models/glimmer/vision/tower.hpp` and nothing else.

## What changed

| File | | |
|---|---|---|
| `models/glimmer/vision/tower.hpp` | new, 53 lines | the seat: `saguaro::model::vision::Tower` - `peak_bytes()`, `tokens_per_picture()`, `encode(blob, out, err)`, `on_gpu()`. Pure header, no allocation, no device. |
| `models/glimmer/vision/glm_vision.hpp` | new, 299 lines | the family's host side: `Limits`, `Accum` / `accum_for()`, `Grid` / `grid_for()`, `Sparse` / `sparse_for()`, `Video` / `video_for()`, `Loan` / `loan_for()` / `LoanParts`, `Place` / `choose_place()`, `Img1Picture` / `img1_read()` / `img1_headers()` / `img1_pixels()`, `Sve1Record` / `sve1_write()` / `sve1_read()`, `WeightSource` / `MemoryWeights`, `SyntheticTower`. |
| `models/glimmer/vision/glm_vision.cpp` | new, 420 lines | the implementation. |
| `models/glimmer/tests/glm_vision_test.cpp` | new, 436 lines | the CPU test on a synthetic tower. |
| `models/glimmer/CMakeLists.txt` | +17 | `glimmer_vision` (a host-only library, outside the tests guard so GL1.1 can link it) + `glm_vision_test`, labelled `glimmer`. |
| `serve/families/glimmer.py` | +49/-1 | the same numbers on the server's side: `PATCH`, `MERGE`, `TOKENS_PER_PICTURE`, `VIDEO_FPS`, `VIDEO_MAX_FRAMES`, `VIDEO_TOKENS_PER_FRAME`, `tower_cell()`, `tower_max_pixels()`, `video_frames()`, `video_tokens()`, `video_max_seconds()`. |
| `serve/test_glimmer_vision.py` | new, 73 lines | the policy's test. |

### The plan's requirements, row by row

| The plan's row | Where it is | |
|---|---|---|
| the Glimmer tower from llama.cpp mtmd (pin >= d01252fb5e; read, port, MIT) | read from the pin's own tree (see below); the two host-side pieces ported: `grid_for()` from `mtmd-image.cpp:1682`'s `muse_glimmer_grid_size()` and `sparse_for()` from `clip.cpp:4585`'s `PROJECTOR_TYPE_MUSE_GLIMMER` set_input block. The graph itself stays mtmd's. | |
| F32 accumulation on T4 / P40 | `accum_for(sm, rdna)`: F32 on sm_60/61/70/75 and RDNA2 (GR5, #35195), the native width from sm_80 / RDNA3 up. The pin carries the same rule inside mtmd (`clip.cpp:783`, `ggml_prec_set_acc(cur, GGML_PREC_F32)`). | |
| tower weights streamed from RAM per encode on every host | `WeightSource` / `MemoryWeights` and the encode's streaming loop: one layer's share at a time through one buffer, nothing held between encodes. | |
| the CPU encode fallback chosen per encode from free VRAM | `choose_place(free_vram, loan, parkable, host_ram)` - R1's order: the free VRAM now, else the K/V park, else the CPU. `SyntheticTower::encode` re-chooses on every call. | |
| no load-time reservation (the activation loan is counted, Q9) | `loan_for(accum, started, tower_bytes)` and `Loan::host_bytes()`; the tower's `peak_bytes()` is the loan, which is what the planner counts in `must(d)` (D-031). Nothing is reserved. | |
| IMG1 | `img1_read()` / `img1_headers()` / `img1_pixels()` read serve/img1.py's blob; `sve1_write()` / `sve1_read()` write and read the answer. | |
| the preprocessor: 4,096 tokens a picture | `Limits::tokens_per_picture` (mtmd's `set_limit_image_tokens(1, 4096)`, `clip.cpp:1691`), `grid_for()`'s cap, and `serve/families/glimmer.py`'s `TOKENS_PER_PICTURE` + `tower_max_pixels()`. | |
| video at 2 fps, <= 600 frames, 256 tokens a frame (ffmpeg) | `Limits::video_fps` / `video_max_frames` / `video_tokens_per_frame` and `video_for()`; the same on the server's side. | |
| the hand-off to the Model, a stub, defined on the vision process side only | `models/glimmer/vision/tower.hpp`. | |
| CPU tests on a synthetic tower | `glm_vision_test` over `SyntheticTower`. | |
| CUDA build | 821/821, rc 0 (below). | |

### The pin, and what was read from it

`setup.py:30` pins `LLAMA_CPP_COMMIT = 3cf03257f219afbe7334045ff7c6a06ac68c627d`. The worktree has no
`third_party/llama.cpp`; the root CMakeLists FetchContents the pin into the build tree, so the source was
read at `scratch/build-cpu/_deps/maya_llamacpp-src` (ggml version 0.24.0, commit 3cf03257f, as the
configure log says). What the pin carries, and what this job took from it:

- `tools/mtmd/clip-impl.h:506` `PROJECTOR_TYPE_MUSE_GLIMMER`, `:571` the projector's name;
- `tools/mtmd/clip.cpp:1683-1691` the hparams: `n_merge` 2, LANCZOS, rope_theta 10000,
  `muse_glimmer_patch_temporal` 2, `muse_glimmer_sparse_factor` 4, `set_limit_image_tokens(1, 4096)`,
  warmup 32 x 32;
- `tools/mtmd/models/muse-glimmer.cpp` (88 lines) the graph: patchify + bilinear position embeddings, the
  window permutation, 50 layers with the every-4th-and-last global mask, 2D RoPE, the pixel-shuffle
  downsample, then the adapter 6144 -> 4096 -> 4096 and the LLM's vision projection 4096 -> 6656;
- `tools/mtmd/clip.cpp:4585-4650` the graph's four host inputs - **ported**;
- `tools/mtmd/mtmd-image.cpp:1682-1745` the grid size and the preprocessor - **ported**;
- `tools/mtmd/clip.cpp:783` `ggml_prec_set_acc(cur, GGML_PREC_F32)` on the encoder's flash-attention path,
  i.e. #35195 (merged d01252fb5e) - the commit the plan's "pin >= d01252fb5e" names;
- `tools/mtmd/mtmd-helper.cpp:690` `n_frames = duration * fps_target + 0.5` and `:864` the 4.0 default,
  which the plan replaces with 2.0 and a 600-frame cap.

`Limits`' constants are the plan's own, not guessed: ref/PLAN-glimmer.md section 3's *"The tower: 50 layers,
every 4th full attention, the rest windowed; patch 14, merge 2; ij position encoding"* and its mmproj row's
*1.66 GB (1.55 GiB)*.

## The loan, as a formula

The plan says the loan is *"measured in GL1.5"* and gives ESTIMATEs (~1.0-1.5 GiB of activations at 4,096
tokens, ~0.2 GiB of streaming buffer, ~0.3 GiB of process context, ~1.8 GiB whole). There is no card here,
so the measurement is the manager's; what is landed is the formula the measurement replaces term by term,
with the plan's figures as its constants:

```
activations = n_tok^2 * 4                          the sparse-window mask, F32 (1 GiB at 16,384 ViT tokens)
            + n_tok * 3 * n_embd * accum_bytes     the residual stream + q/k/v + the attention's output
stream      = (tower_bytes / 50) * 6               one layer's share, six deep
context     = 0.3 GiB when the encode starts the process, else 0
```

At the plan's 1.55 GiB tower and F32 accumulation: activations 1.281 GiB, stream 0.186 GiB, context
0.300 GiB, **1.767 GiB whole** - the plan's ~1.8. `glm_vision_test` checks each term and the band.

## Checks run (all CPU-only; no GPU binary, engine or nvidia-smi run)

- **CPU build** (`scratch/build-cpu`, cmake 3.31 + Ninja, g++ 14.2, `MAYA_BUILD_TESTS=ON`): configured
  rc 0; `glimmer_vision` and `glm_vision_test` built rc 0, zero warnings.
- **`glm_vision_test`**, one module, through ctest: **Passed, 0.23 s - 232 checks, 0 failed.** What it
  covers: the accumulation per arch (sm_60/61/70/75 and RDNA2 F32; sm_80/89/120, RDNA3/4 F16); the family's
  picture facts; the grid's candidates re-derived from the aspect rule's own arithmetic (1792x1792 -> 64x64
  = 4,096 tokens; 4000x3000 -> 55x73 = 4,015; 2000x4000 -> 90x45 = 4,050; 100x100 -> 4x4 through the
  tie-break; 36 size pairs all inside 1..4,096 and on whole grid units); the graph's inputs against the
  window lengths' own arithmetic (a 2 x 2 grid's mask entirely on, a 20 x 20 grid's on-blocks
  1024^2 + 256^2 + 256^2 + 64^2 with -inf everywhere else, `sp_perm` a permutation, `inv_perm` inverting
  it, the gather grouping the 2 x 2 neighbours, the RoPE positions 1-indexed and in range); the video's
  frames and tokens at 0 / 0.25 / 10 / 300 / 300.1 / 400 / 1000 s; the loan's three terms and the plan's
  band; the place's boundaries; the streaming (seven layers, the bounds, the refusals); the two files'
  round trips, the trailing-partial-record refusal and the refusals; and the encode on a synthetic tower -
  50 layers streamed one at a time (high-water = one layer), one record per picture, the rows finite and
  deterministic, a different picture giving different rows, the place chosen per encode from the free VRAM,
  a maximum picture coming back as 4,096 tokens on a 64 x 64 grid, and a non-IMG1 blob refused with words.
- **`serve.test_glimmer_vision`** (`python -m unittest`): **7 tests, OK.** The cell against
  serve/vision_scale.py's own `tower_cell`, the budget against its `tower_max_pixels`, the scaling rule on
  a 4000x3000 picture (inside the budget, on the grid, aspect within 5%) and on a 56x56 one (untouched),
  the frames, the tokens, a frame's span as a sixteenth of a picture's, and the 300 s horizon.
- **`serve.test_glimmer_encoding`** re-run after editing `serve/families/glimmer.py`: **28 tests, OK**
  (the regression the edit could have caused).
- **CUDA sm_75 build** (`scratch/build-cuda`, nvcc 13.1 at `/usr/local/cuda-13.1/bin/nvcc`,
  `CMAKE_CUDA_ARCHITECTURES=75`, `-DMAYA_GGML_DIR` the worktree's fetched pin, `-j 16`): **821/821, rc 0,
  zero errors.** `libglimmer_vision.a` and `glm_vision_test` link; the family's `.cu` sources
  (`models/glimmer/kernels/glm_attn.cu`, `glm_tp.cu`, `head.cu` and the shared `glimmer_attn.cu`,
  `glimmer_linear.cu`) compile. The log's warnings are all pre-existing `src/` files (weights.cpp, mm3,
  hy4, exl3, generate.cpp) - none from `models/glimmer` or `serve`. Compile and link only; no binary from
  that build was run.
- **HIP syntax check** - the plan's exact command (`tools/hip_syntax_check.py --rocm the 7.1-syntax
  toolchain --ggml the 3cf03257 checkout --arch gfx1201 -j 16`): **rc 0 - src/ 106 of 106 and
  engines/qfn 82 of 82 HIP compiles clean for gfx1201.** Unchanged from the base: the tool's glob covers
  `src/` and `engines/qfn`, not `models/glimmer`, and this job adds no `.cu` / HIP source (its library is
  host code). The standing follow-up every review has noted stands.
- **`check_non_linux`** (`--ggml-dir` the worktree's fetched pin): **rc 0** - 33 of 33 sources checked,
  642 kernel entry points declared, 564 called, all defined in every backend (CUDA, HIP, Metal); the two
  designed skips (pool.cpp's non-Linux stub world, generate.cpp's Mac-only SDK header).
- **`check_env_ban`**: **rc 0** - 3132 `SAGUARO_*` reads, all in the allowlist; this job adds no env read.
- **`tools/review_lint.py`**: **OK, rc 0.**
- **the five `gen_* --check`** (gen_env_switch_table, gen_kernel_registry, gen_region_map,
  gen_settings_doc, gen_tuning_table): **all rc 0** - the generated files are generator-consistent.

## GPU / card work owed to the manager (nothing here touches a card)

1. **The loan's measurement.** The activations figure is the plan's section 6 ESTIMATE expressed as a
   formula; the mask term (n_tok^2 F32 = 1 GiB at the maximum input) is the dominant one and is the first
   thing a real encode should confirm or replace. One picture at 4,096 tokens on a T4 and on the P40, with
   the process's own use read, gives all three terms. `LoanParts`' constants are the only places to change.
2. **The F32 accumulation on the cards without BF16** (GR5): the pin sets it on the flash-attention path
   (`clip.cpp:783`); whether the non-flash path needs it too is mtmd's own open question (its
   `clip.cpp:796` line is commented out). A T4 / P40 encode of a 4,096-token picture answers it.
3. **The reader binary.** Not built here - see the open questions.
4. **The real mmproj's geometry**: `Limits::pgrid` (the sparse window's side, 32) is taken from the pin's
   own comment at `clip.cpp:4590` (`// 32`); the real mmproj's position-embedding count confirms it, and
   `Limits::n_embd` (1536) and the 1.55 GiB tower size are the plan's figures, not measured.

## Open questions

1. **The reader binary is not built.** The plan's brief stops at the stub interface ("define it in the
   vision process side only"), GL1.1's Model - the caller - is on `saguaro/q1-gl1-1-model` and not in this
   branch, and there is no mmproj to run a reader against. The reader would be a CMake project over the
   pinned llama.cpp in the shape of `engines/qfn/tools/vision/` (that tree configures llama.cpp itself
   with `LLAMA_BUILD_MTMD=ON`; the root build takes ggml only, so mtmd is not a target here). Flagged for
   the manager rather than guessed at: it is GL1.1's and GL1.6's ground, and building it blind would put
   an untestable binary in the tree.
2. **`pgrid = 32`** is the pin's comment, not a measurement (above).
3. **The pin's ordering against d01252fb5e is not checkable offline.** The fetched tree carries no git
   history and there is no network. What is checkable was: the pin's tree carries the tower, the
   preprocessor and #35195's `ggml_prec_set_acc(cur, GGML_PREC_F32)` at `clip.cpp:783` - the substance of
   "pin >= d01252fb5e".
4. **The video's 256 tokens a frame** is the plan's number; mtmd has no per-family video token cap, so the
   frames' scaling to a 16 x 16 grid is ours to do in the reader (the server's `serve/preprocess.py` is
   where a family's resize policy lives). `Limits::video_tokens_per_frame` and
   `serve/families/glimmer.py`'s `VIDEO_TOKENS_PER_FRAME` are the one place each.
5. **`serve/server.py`'s `Vision` is untouched.** Its `VIDEO_FPS = 4.0` and `SAGUARO_VIDEO_MAX_FRAMES = 240`
   are the shared defaults for every tower; GL1.5's 2 fps / 600 frames are Glimmer's. Wiring a per-family
   video policy into that class is server work with no Glimmer engine to exercise it, so the family's
   numbers are landed as data in `serve/families/glimmer.py` and the wiring is left to whoever lands the
   Glimmer engine.
6. **The standing ones from the int-gl0a report** are unchanged: `.gitignore`'s `/models/*` does not
   re-include `models/glimmer` (new files there need `git add -f`, as every commit here did), and
   `MANAGER-NOTE.md`'s drop stands.

## Rules kept

Relative paths only (the one exception the brief names: the HIP syntax check's two toolchain paths, run as
given). Nothing read, listed or written outside the worktree; the llama.cpp source was read from the
worktree's own build tree. Temp files and logs under `scratch/` only. No `cd`, no `git stash`, no
`pkill -f` / `pgrep -f`, no sub-agents, no questions asked, no attribution lines, no `git add -A`; every
commit named its paths. `serve/qfn_engine.py` not touched. Only the plan's test modules run, one at a
time. No GPU binary, engine or nvidia-smi run.