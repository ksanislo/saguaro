# REPORT-gl-pictures-141 - Glimmer reads pictures and video through the model host (1.4.1)

Job: `PLAN-gl-pictures-141.md`. Role: coder. Base: `saguaro/q1-host-pictures-141` (`8ccd713919`).
Branch: `saguaro/q1-gl-pictures-141`, local (the manager pushes).

The model host served Glimmer text only: `GlimmerModel` answered no tower (host-pictures-141's follow-up
named it), the family's vision work (GL1.5) lived in `models/glimmer/vision` but connected to nothing, and
the server's picture branch named NemoChonk's functions unconditionally. This job joins Glimmer to the
host's shared picture step: the encoder runs in the external vision program (llama.cpp's mtmd at the pin,
with Muse Glimmer's projector), the tower is a seat adapter over it, pictures carry at most 4,096 tokens
each, a video's frames are pictures (2 fps, at most 600 frames, 256 tokens a frame, ffmpeg - no ffmpeg is
a clear error), the stock setup offers the published mmproj and builds the reader, and R1's place order -
the card when the loan fits beside the model, else the K/V park then the encode, else the CPU - is decided
per encode from the facts at that moment, because on the RX 9070 XT and one T4 the loan does not fit.
The plan's five items, one commit each; CPU tests for every item (a fake vision program, the toy family's
synthetic tower, gpu::fake's cards); no card, no GPU binary run, no engine (ref/RULES.md's no-card rule
holds); the report names the card checks below.

## What changed (29 files across 5 commits, +2981 / -65 lines)

### Step 1 - the vision program and the tower's lifecycle over it (`f63545d113`, 14 files, +1302 / -5)

| file | what it is |
| --- | --- |
| `tools/glimmer/vision/{CMakeLists.txt,glimmer_vision.cpp}` | vision-glimmer - the program (QFN's reader's shape, the reference RULES names): `READY <n_embd>`, then per stdin line `ENC "<img1 blob>" "<out>"` -> `OK` / `ERR`, `QUIT`; it reads the IMG1 blob and writes the SVE1 answer through the family's own host code (`glm_vision.cpp` compiled into it - the IMG1 reader, the SVE1 writer, the limits and the grid rule are the same code the host runs), encodes each picture through the pin's `PROJECTOR_TYPE_MUSE_GLIMMER` graph at the family's 4,096-token cap, and refuses a picture over the cap by name. Built over the pinned llama.cpp with `LLAMA_BUILD_MTMD=ON` (the pin carrying the Glimmer projector). |
| `models/glimmer/vision/glm_tower.{hpp,cpp}` | `GlimmerTower` - the seat adapter: the program starts at the first encode (Q9: nothing resident at load - the loan is counted, not reserved), the READY handshake checks the program's width against the model's embedding width (NcTower's `n_out` refusal's shape), one ENC at a time, QUIT at the end; a program that dies is said so by name and started again at the next encode (QFN's restart). `peak_bytes` is `kVisionLoanEstimate` - the one figure `glm_spec.hpp`'s vision fact counts (the test pins the two together). |
| `models/glimmer/vision/glm_proc.{hpp,cpp}` | the child-process wrapper - invented here and named (ref/RULES.md): the model host has no child-process precedent (the server starts the readers in Python), so the wrapper is new: POSIX fork + execvp + two pipes; Windows CreateProcess + two anonymous pipes. SIGPIPE is ignored on the parent's write side per the engines' rule for the same shape (`src/program/generate.cpp:1120-1125`): a program that already ended must not end the host with SIGPIPE when `stop()` writes its QUIT to the closed pipe - the write then fails as EPIPE and the callers say so by name. |
| `include/saguaro/model/model.hpp` | `ModelConfig.vision_exe` - the vision program's path, by name only as the mmproj is (empty: a family whose tower is in the host, or has none). |
| `models/glimmer/glm_model.{hpp,cpp}` | `tower()` over the adapter; `bind()` loads it by name (`cfg.mmproj` + `cfg.vision_exe` - NemoChonk's pattern, `nc_model.cpp:309`), a missing program or mmproj refusing the bind by name. |
| `app/model_host/host_main.cpp`, `serve/model_host.py` | `--vision-exe` on both sides of the driver, as `--mmproj` is. |
| `models/glimmer/tests/{fake_vision_reader.cpp,glm_tower_test.cpp}` | the fake program (deterministic records, no mtmd, no mmproj, no device) and the lifecycle test: the constructor's refusals, the cold encode and the answer's records and rows, the READY width check, a non-IMG1 blob's words, a program that dies and is started again, the seat's facts. |
| `models/glimmer/CMakeLists.txt` | the `glimmer_vision` library and the test targets. |

### Step 2 - the pictures at 4,096 tokens at most each (`4b79d90db0`, 5 files, +547 / -6)

| file | what it is |
| --- | --- |
| `serve/families/glimmer.py` | `grid_tokens()` - a line-for-line port of the tower's own grid rule (`glm_vision.cpp`'s `grid_for()`, which is mtmd's `muse_glimmer_grid_size` at the pin: aspect-preserving, whole 28-pixel cells, the product at most 4,096, the candidate closest to the picture's aspect winning), so the span and the tower's records match by construction; `GlimmerPreprocessor` - the server decodes, and scales only a picture over the tower's pixel budget, to the tower's own grid target with Pillow's LANCZOS (mtmd's resize algorithm, the closest the server has; a stretch, no padding), so the tower takes it without resizing it again; `expand_ids()` swaps the template's `<|patch|>` marker for each picture's span (a tokenizer that does not name it, or markers the prompt does not carry: refused by name); `prepare_pictures()` loads the sources through the server's own loader. |
| `serve/server.py` | the model-host picture branch dispatches the family's prepare and marker swap (Glimmer's `<|patch|>` / NemoChonk's `[IMG]`, each family's `serve/families/` module). The branch had named NemoChonk's functions unconditionally - Glimmer would have been refused by the wrong module's wording (a latent bug this step's first test caught). |
| `models/glimmer/glm_model.cpp` | the read's splice: `walk()` takes the read's `PictureRows` and the chunk's absolute position; after the embedding read the rows replace the pad tokens' embeddings in `x_host`, which the h2d below copies to every member (NemoChonk's rule, `nc_model.cpp:1950`); rows of the wrong width refuse the read by name; a picture the walk does not cover is left alone. |
| `models/glimmer/tests/glm_model_test.cpp` | section J (the tower by name, the three bind refusals) and K (the splice: the rows differ from the pad's, a wrong width refuses, an uncovered picture is left alone, a span straddling two 16-slot subchunks splices across both). |
| `serve/test_glimmer_pictures.py` | the server's half on CPU (15 tests): the grid against the tower's own arithmetic, the preprocessor's scaling, the marker swap, the blob and its starts, the refusals. |

### Step 3 - the video: a video's frames are pictures (`31dadfc026`, 4 files, +422 / -20)

A video's frames are pictures - the family's rule, and mtmd's own shape (the pin's chunks are images; it
has no video chunk type). This step changes no C++ at all: the host's picture step, the reader and the
splice are the pictures'.

| file | what it is |
| --- | --- |
| `serve/families/glimmer.py` | `video_frame_side()` - the 448, the 16 x 16 grid a frame's 256 tokens are at the tower's cell (`grid_tokens(448, 448)` is `(16, 16)`, so the tower takes every frame without resizing it again; the test pins the two together); `prepare_videos()` - ffmpeg reads the frames at the family's fps (2), each scaled to the tower's grid with its LANCZOS, raw RGB24, at most `VIDEO_MAX_FRAMES` (600) out - the tail dropped, not refused; no ffmpeg is the engine path's clear error ("videos need ffmpeg and ffprobe on this PC ..."), and a format Saguaro does not read the engine path's container rule (only MP4 / MOV, WebM / MKV or AVI reach ffmpeg - a playlist is text); `expand_ids()`: the `<|video|>` markers -> each video's frames' spans, the video's own marker repeated for them as the picture path repeats `<|patch|>` for `<|patch|>`'s. The blob's pictures are the request's images then the videos' frames, and `starts[i]` is blob picture i's start (the positions carry the prompt's interleave; the host matches the tower's records to the starts, not to order). The video marker is named lazily - only when a video's frames exist - so a picture-only request is not refused by a tokenizer that does not name it. |
| `serve/families/nemochonk.py` | `expand_ids` gains a documented no-op `vframes=()` parameter, so the shared branch stays one call (NemoChonk's video refusal is the server's, by name, as before). |
| `serve/server.py` | the branch takes videos (Glimmer only) and builds `all_pics` = the request's images then the videos' frames. |
| `serve/test_glimmer_video.py` | 17 tests: real ffmpeg-made videos through the whole path, a mocked ffmpeg for the frame cap and the command's shape, and the refusals (no ffmpeg, a bad container, an undecodable video). |

### Step 4 - setup offers the published mmproj (`486cdc07e3`, 4 files, +251 / -48)

| file | what it is |
| --- | --- |
| `tools/glimmer/models.json` | the default pack (`int4_q4_k` - Meta's trained INT4 Q4_K recipe, the Q5 default on every PC) carries `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` - meta-models' pinned INT4 tower weights (1.66 GB, sha256 `7b7ccaf0...`, the pin the 12-22 record kept on file). `held_types` leaves meta-models: the other repos' mmprojs (ggml-org's BF16 / Q8_0, unsloth's) stay held, the pins on record, and their packs stay the model + the drafter, text only. The download is now model + drafter + mmproj (19.23 GB for the default). |
| `tools/glimmer/setup.py` | `PACK_ROLES` carries `"mmproj"`; `host_config()` names the mmproj + the reader together (the host's `--mmproj` + `--vision-exe`; an mmproj without the reader is not named - the host's bind would refuse it, Q9's nothing-resident-at-load is the reader's own start); the docstrings and `about()` say what the default pack serves now. |
| `saguaro.py` | `compile_vision_glimmer()` + `glimmer_vision_reader()` - QFN's reader pattern (`engines/qfn`'s `compile_vision_qfn` / `qfn_vision_reader`): its own build folder (`build-vision-glimmer`), its own stamp with the backend in it, the tree at the pin the root CMakeLists names (the one carrying `PROJECTOR_TYPE_MUSE_GLIMMER`), None said why when it does not compile (the model then reads text only until `--setup --rebuild`). No Metal path: the Mac's Glimmer is marked off the model question. `set_up_glimmer` compiles the reader after the engine, and the config names it (`write_config_glimmer` passes the pack's mmproj + the reader's path); `glimmer_model_step` returns the pack's mmproj. |
| `tools/glimmer/test_setup_pictures.py` | the catalog's half (9 tests): the default pack's roles, the pin, the gate, the download's weight, the other packs text only, the other repos' mmprojs held, the entry offers it. |

### Step 5 - R1's order: where each encode runs, from the facts at that moment (`b38f8115c7`, 9 files, +483 / -10)

On the RX 9070 XT and one T4 the loan (1.8 GiB, `kVisionLoanEstimate`) does not fit beside the model.
R1's order - the card when the free VRAM covers the loan, else the K/V park makes the room and then the
encode, else the CPU (Ken's Q9, ref/DECISIONS-ken-glimmer.md) - is decided per encode, from the facts at
that moment: reported, not planned; nothing is reserved at load, and no whole-loan reservation exists
anywhere (Q10).

| file | what it is |
| --- | --- |
| `include/saguaro/model/model.hpp` | the seat's place seam - invented here and named (ref/RULES.md): `PlaceFacts` (the free VRAM now, the parkable room, the host's available RAM, the loan) / `PlacePlan` (the GPU or the CPU, the bytes to park) and `Tower::place()` / `Tower::set_gpu()`. `place()`'s default answers the CPU and parks nothing, and `set_gpu()`'s default is a no-op: a tower whose encoder is in the host - NemoChonk's - runs where it runs, and the loop changes nothing for it. |
| `models/glimmer/vision/glm_tower.{hpp,cpp}` | `GlimmerTower::place()` answers R1's order - `choose_place`'s own, `glm_vision.cpp`'s tested formula - on the seat's loan (`peak_bytes()`, the figure the planner counts, so the place agrees with what the plan guaranteed; `choose_place` itself takes the family's per-card `loan_for()` figures, the card-side reader's - the two agree within the plan's band, and the comment says so). `set_gpu()` records the told backend; the next encode's program starts at it - a program at the other backend is started fresh (QFN's restart; Q9's place is per encode - a backend switch is a restart, never a reconfiguration). The sched thread only records; the restart is the encoder thread's, so it never blocks on a program start. |
| `runtime/sched/{include/saguaro/sched/host_loop.hpp,src/host_loop.cpp}` | the loop's half: `pic_place()` gathers the facts at the moment a picture request is admitted (the free VRAM via the host's device, the parkable room - the idle device-tier records' bytes plus the asking conversation's own - and the host's available RAM), asks the tower, and parks the room on its own thread before the encode starts: the idle records oldest first (the LRU's own order), then the asking one's (its read waits for the rows anyway). A park that falls short of the plan's room goes back best-effort and the encode runs on the CPU. `restore_pics()` returns the room when the encode lands (`read_one`, on the encode's done flag - ok or refused); a record a later admission already restored stays as it is, and one that cannot come back stays parked - the store's own semantics ("the request reads anew, and the conversation is still there for the next one"). A cancel leaves the room parked on purpose: restoring an abandoned encode's room while the program still runs would take the room back from the encode that is still holding it. One line at load (ref/RULES.md) says the order is on; one line per encode says where each encode ran - the card check reads it. The step is inert unless the loan does not fit beside the model: the free VRAM covering the loan is the card with nothing parked, exactly as before this step. |
| `app/model_host/tests/toy_family.{hpp,cpp}` | `SyntheticTower` gains the place seam's knobs: `place_mode` 0 answers the GPU when the free VRAM covers the loan and the CPU otherwise - never a park (the fake card's free figure is not the tests' to set); 1 answers a fixed plan; 2 the GPU with everything parkable parked. `set_gpu` records the told backend for the tests. |
| `app/model_host/tests/host_pictures_test.cpp` | five park / restore cases on both seats: the room parked before the encode and restored when it lands (the asking one's stays - its read waits on it); the oldest-first order (the plan's room sits strictly between the newer and the older conversation's bytes - the store grows by powers of two, so the test sizes the conversations across the 16 -> 32 boundary); the CPU answer parking nothing; a park that falls short falling back to the CPU and going back; and the asking conversation's own K/V parked when no idle one can make the room (the single conversation's case). |
| `models/glimmer/tests/glm_tower_test.cpp` | the place logic (the free VRAM covering the loan; the shortfall as the park's room; the park or the host RAM short: the CPU; no free VRAM at all: the whole loan is the room) and the backend's flip (told a card, the encode runs and reports it; told the CPU, the program is started fresh at the other backend). |

## The decisions worth recording (invented here, named per ref/RULES.md)

1. **`glm_proc` - the child-process wrapper.** The model host had no precedent for starting a process
   (the server starts the readers in Python); QFN's reader is the reference's shape, but its process code
   lives in the engine. The wrapper is new: POSIX fork + execvp + two pipes, Windows CreateProcess + two
   anonymous pipes, and SIGPIPE ignored on the parent's write side per the engines' rule for the same
   shape (`src/program/generate.cpp:1120-1125`).
2. **The quoted `ENC` path rule.** The blob's and the answer's paths travel quoted on the program's stdin
   (a space in a path broke QFN's reader once - #480 - and the blob's path is the server's, which the
   tower cannot bound), with the last-space rule as the hand-call fallback.
3. **A video's frames are pictures.** mtmd at the pin has no video chunk type (only TEXT / IMAGE / AUDIO);
   mtmd's own video is a sequence of image chunks. The server extracts the frames, and the host's picture
   step, the reader and the splice are the pictures' - step 3 changes no C++ at all.
4. **`grid_tokens()` is ported, not reimplemented.** The server's grid arithmetic is a line-for-line port
   of the tower's own (`glm_vision.cpp`'s `grid_for()`, mtmd's `muse_glimmer_grid_size`), so the span the
   server swaps in and the records the tower answers match by construction; the test pins the port against
   the tower's arithmetic.
5. **The seat's place seam.** The sched runtime cannot name a family (`runtime/sched` includes no family
   header), so the place decision rides the seat: `place()` / `set_gpu()` with conservative defaults (the
   CPU, no park, no-op), and Glimmer's tower answers R1's order. NemoChonk's in-host tower is untouched by
   construction - its test (`nemochonk_vision_seat_test`) passes unchanged.
6. **The video marker is named lazily.** A tokenizer that does not name `<|video|>` refuses only a request
   that carries video - a picture-only request on the same pack is not refused by a marker it never uses.
7. **The per-encode place line.** Beyond RULES' one line at load, every picture encode logs where it ran
   (the loan, the free VRAM, the park's reach) - the card checks read it, and it is the only record of
   what the facts were at each moment (Q9: reported, not planned).

## The plan's checks - what ran, and what it said

One module at a time (ref/RULES.md); builds and logs under `scratch/` (gitignored). The full CPU build
(`cmake -B scratch/build-cpu -G Ninja -DMAYA_BUILD_TESTS=ON -DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`)
is rc 0 after every step and again over the final tree. The HIP syntax check
(`python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`)
is clean for gfx1201 on the final tree - every group compiles: app 2 of 2, engines/qfn 264 of 264,
ggml 56 of 56, models/ 44 of 44, runtime/ 14 of 14, scratch 6 of 6, src/ 192 of 192, tests/ 75 of 75,
tools/ 2 of 2. The CUDA compile check
(`cmake -B scratch/build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
-DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257 -DMAYA_BUILD_TESTS=OFF`) is rc 0 on the final
tree: 425 of 425 targets, no error, and none of the build's warnings come from this job's files (the
pre-existing ones sit in mm3, exl3, weights and the like). sm_75 is the plan's T4; sm_61 (Pascal) cannot
be built with the pinned CUDA 13.1 - see Blocked / environmental below.

| check | result |
| --- | --- |
| `glm_tower_test` (step 1's lifecycle; step 5's place + the backend's flip) | 39 checks, 0 failed |
| `host_pictures_test` (host-pictures-141's every read path; step 5's five park / restore cases, both seats) | passed |
| `host_loop_test` (the loop's own tests, both seats) | passed |
| `host_place_test` (the device set, the loan in the plan) | 224 checks, 0 failed |
| `glm_vision_test` (the family's vision arithmetic, `choose_place` included) | 232 checks, 0 failed |
| `glimmer_model_test` (the model over the tiny fixture; sections J + K) | 136 checks, 0 failed |
| `nemochonk_vision_seat_test` (+ its fixtures, via ctest - the in-host tower under the changed seat) | passed |
| `serve.test_glimmer_pictures` (step 2's server half) | 15/15 |
| `serve.test_glimmer_video` (step 3's server half, real ffmpeg-made videos) | 17/17 |
| `serve.test_nemochonk_pictures` (the neighbour family's picture half) | 15/15 |
| `serve.test_glimmer_encoding` (the template the family's facts ride) | 31/31 |
| `serve.test_glimmer_vision` (GL1.5's vision half) | 7/7 |
| `tools.glimmer.test_setup_pictures` (step 4's catalog half) | 9/9 |
| `serve.test_model_host` (the driver's halves) | passed (36 skipped - the card holds) |

## The bugs the checks caught (signal that the tests and builds earn their keep)

1. **The server's picture branch named NemoChonk's functions unconditionally** (step 2, caught by the
   step's first Glimmer test): a Glimmer picture request would have been refused by the wrong module's
   wording - "the model host serves no pictures for family" territory - with the right blob and the wrong
   error. The branch now dispatches the family's prepare and marker swap.
2. **SIGPIPE would have ended the host when a vision program died** (step 1, designed out by the engines'
   rule): `stop()` writes the program's QUIT to its stdin pipe; a program that already ended makes that
   write a SIGPIPE, and the default disposition ends the process - the host, not the program. The engines
   carry the rule for the same shape (`src/program/generate.cpp:1120-1125`: "a server that is already
   gone must not end it with SIGPIPE when it writes its last lines"); `glm_proc` ignores SIGPIPE on the
   parent's write side, the write then fails as EPIPE, and the callers say so by name. The child keeps
   the default (execvp resets handled signals).
3. **The park order's test at first assumed record sizes grew linearly with the prompt** (step 5, caught
   by the test itself): the store grows a region by powers of two (`ensure_cells`: 16 -> 32 -> 64), so a
   30-cell and an 18-cell conversation both land on 32 and their K/V is the same size - the order could
   not be told apart. The test now sizes the conversations across the boundary (30 cells grown to 32
   against 14 cells at the initial 16), which is also what makes the oldest-first check decisive.

## The card checks the report names (the plan's last line; no card here)

The plan: "CPU tests; the report names the card checks." The plan's own card sentence is item 5's: "On
the RX 9070 XT and one T4 the loan does not fit beside the model: the park / CPU order must work there."
The CPU tests cover the order's mechanics on gpu::fake's cards and the toy family; what only a card can
say:

- **The park / CPU order on the RX 9070 XT and one T4** (item 5's own check): a picture request whose loan
  does not fit beside the model must park the room, encode on the card, and restore - and with no room to
  park, fall back to the CPU and still answer. The per-encode place line (step 5's) says what each encode
  ran at: read it against `nvidia-smi` / `rocm-smi`'s free figure at the moment. On the T4 (16 GB, sm_75)
  the 1.8 GiB loan beside the INT4 model is the tight case; on the RX 9070 XT (32 GB) it should fit with
  nothing parked - both outcomes are the order working, and the line tells which happened.
- **The loan's measurement replaces the estimate**: `kVisionLoanEstimate` (1.8 GiB) is the plan's figure
  (GL1.5's report's first owed item); the card job measures the program's actual peak (activations +
  stream + context at the 4,096-token cap, per `loan_for()`'s terms) and the report's figure is replaced
  term by term - the place order's arithmetic is only as right as the loan.
- **F32 accumulation on the card** (GL1.5's note, the plan's card set): the card-side reader's accum is
  F32 on sm 60/61/70/75 and RDNA2 - the T4 is sm_75, the RX 9070 XT is RDNA4 (gfx1201): the KL / numeric
  check against the CPU program's rows on both cards is the manager's (the CPU program is the reference;
  `glm_vision_test` pins the host-side arithmetic, not the card kernels').
- **Rows against the real mmproj**: the fake program and the synthetic tower prove the plumbing; the card
  job compares the host's answer (the SVE1 records) against mtmd's own embeddings for real pictures and
  real video frames through `vision-glimmer` over the published INT4 mmproj - the geometry (the 4,096-token
  cap, the 448 frame side, the 28-pixel cell) and the resize policy (the tower's own LANCZOS-equivalent,
  not the server's stretch) are what the real file checks.
- **`vision-glimmer` builds on a setup machine**: step 4's reader build runs at `--setup`; the card job
  (or any setup run) confirms `build-vision-glimmer/bin/vision-glimmer` compiles over the pin's checkout
  on the card PC's toolchain, and that `--setup --rebuild` repairs a stale one (`--update`'s `refresh_vision`
  is vision-glm's and vision-qfn's - named below).
- **Two chats and a saved picture chat on the real model** (host-pictures-141's card checks, now with
  Glimmer): two picture conversations interleaved with traffic beside them; a restarted host resuming a
  saved picture chat; a changed picture - same size, so the same tokens - another chat. The C++ tests
  cover these on the toy; the card job runs them on Glimmer with real pictures.
- **The multi-card mapping** (named follow-up below): `pic_place` reads the free VRAM of `cfg_.head_dev`
  - the host's primary device - while the vision program picks its own GPU. On the plan's single-card
  cases the two agree; a multi-card PC's mapping is the manager's to confirm.

## Blocked / environmental (named, per ref/RULES.md)

- **sm_61 (Pascal) cannot be compiled with the pinned toolkit**: CUDA 13.1 - the toolkit the tree's CUDA
  pass builds with, and the one the agreement names - dropped Pascal (its architectures start at
  compute_75). The plan's cards are the T4 (sm_75, covered by the CUDA 13.1 build above) and the RX 9070 XT
  (HIP, covered by the gfx1201 syntax check); no plan card is sm_61. A CUDA 12.9 toolkit sits at
  `/data/llm/toolchains/cuda-12.9-pip` (its nvcc lists compute_61) should the manager ever want an sm_61
  compile - it is not the pin, and this job did not build with it.
- The real mmproj, real pictures and real videos are unavailable offline (no GPU, no downloads): everything
  under "the card checks" above, plus the published mmproj's tensor types and shapes against the reader's
  expectations, is the manager's.
- `serve.test_model_host`'s server-level tests skip on this machine (the manager's card hold); the driver's
  picture half runs over the toy family and passes.

## Follow-ups (not this job)

- **`--update` does not rebuild `vision-glimmer`**: `refresh_vision` is vision-glm's and vision-qfn's; a
  stale `vision-glimmer` is repaired by `--setup --rebuild` (named here per step 4's commit). Folding it
  into `refresh_vision` is a one-line follow-up for whoever owns that path.
- **The multi-card place**: `pic_place` gathers the free VRAM of `cfg_.head_dev` (the host's primary
  device fact) while the vision program picks its own GPU; the two agree on the plan's single-card cases.
  A family that places its tower on a named card would pass that device through the seat's facts.
- **The loan's measured replacement**: `kVisionLoanEstimate` -> the measured figures (the card checks
  above); `glm_place.hpp`'s comment and `glm_spec.hpp`'s vision fact are the two places the figure rides.
- **NemoChonk's GPU tower**: the seat's place seam now exists for it (`place()` / `set_gpu()` defaults
  keep its in-host CPU tower untouched); a card backend for NcTower is its own job (host-pictures-141's
  follow-up, unchanged).

## Rules compliance

- Never ran a GPU, CUDA or HIP binary, the engine, or nvidia-smi/rocm-smi; the CUDA build and the HIP
  check are compile-only (the HIP check is syntax-only).
- Stayed in the worktree; relative paths only (the one exception, `/opt/llm/saguaro/.venv/bin/python`,
  per the agreement); build and temp output under `scratch/` (gitignored).
- No sub-agents. Committed after each numbered step, named files only (no `-A`; the `models/glimmer`
  paths need `-f` - the directory is gitignored), no Co-Authored-By / Claude-Session / Assisted-by lines.
- No `cd`, `git stash`, `pkill -f`, `pgrep -f`. The plan's test modules ran one at a time.
- QFN's `vision-qfn` and its reader were the reference (RULES' naming); no Project Maya or peasantsmith
  code was read or copied.