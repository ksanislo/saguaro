# REPORT-glm-pictures-144 - GLM-5.3-Flash pictures on the model host (unit 6)

Base `saguaro/q1-int-144`, branch `saguaro/q1-glm-pictures-144`. Three commits, one per numbered step of
PLAN-glm-pictures-144.md: `4c5005f5e2` (step 1, the tower), `3733f632b3` (step 2, the rows at the prompt's
place), `9b9c00d10a` (step 3, the overflow rule). CPU build and tests only, per the plan: no card, no engine
run, no model start. The old program (`saguaro-glm`, serve/server.py's Vision) is untouched and stays the
default; nothing of it is called or wrapped - the tower drives the same external `vision-glm` program
(tools/vision/maya_vision.cpp) over the same READY / ENC / SVE1 protocol, in QFN's reader shape.

## Done (in the tree, built, CPU-tested)

### Step 1 - the tower behind vision::Tower, memory booked (`4c5005f5e2`)

- `models/glm/glm_pictures.hpp` (new): `kVisionLoanEstimate` (2 GiB, below), `kVisionTokensDefault` (4096),
  the config's picture tuning read from `ModelConfig::settings` keys `max_tokens|threads|gpu|no_flash_attn|
  idle_s`, then the family's environment (`SAGUARO_GLM_VISION_MAX_TOKENS|_THREADS|_GPU|_NO_FA|_IDLE_S`), then
  the defaults (4096 / 0 / true / false / 30 s) - mm3's `setting()` shape; the cap clamps to [64, 65536]; and
  `seat_image_rows`, the read's pictures as the engine's image rows (step 2's tool).
- `models/glm/glm_tower.{hpp,cpp}` (new): `GlmTower : vision::Tower` over the external `vision-glm` program.
  QFN's reader shape (models/qfn/qfn_tower.cpp): nothing starts at load (Q9), the program starts at the first
  encode, one image a call, the SVE1 records joined in prompt order (GLM has no M-RoPE grid, so every record
  is `nx = n_tokens, ny = 1`, maya_vision.cpp:283), a card encode that failed runs again on the CPU this
  request only (qfn_tower.cpp:169-177), a backend switch is a fresh start, `place()` is R1's order (free VRAM
  / the K/V park / the CPU / a resident program's room not asked twice), `peak_bytes()` is the loan on cards
  and 0 off them. The process driver is glimmer_vision's `VisionProc` (glm_proc.hpp), as QFN's reader's is.
- `glm_model.cpp`'s `bind()` builds the tower when the config names an mmproj (a file that is not there
  refuses the load by name, glm_model.cpp:196-213); `tower()` serves it (null when text-only, :377). At load
  one line, per ref/RULES.md: "pictures: vision-glm over <mmproj> (<loan> MiB loan, <n> tokens a picture)"
  (glm_model.cpp:279-281).
- `glm_pack.hpp`'s `describe_config_on` books the vision fact from the config's mmproj: peak = the loan,
  tokens = the cap, served, on_card; 0 peak when the config keeps the tower off cards. The host's plan counts
  it (app/model_host/host_main.cpp:488-492, host_plan.hpp:188: `d.vision_loan_bytes = s.vision->peak_bytes`,
  `d.overhead_host_bytes += sched::kPicCacheBytes`), the planner into the first card's `must`
  (runtime/mem/include/saguaro/mem/planner.hpp:361,466) and the K/V guarantee yields to it (D-031,
  host-pictures-141 step 3).
- Tests: `glm_pic_tower_test` over a new fake program (`models/glm/tests/fake_vision_glm.cpp` -
  deterministic records, no mtmd, no mmproj, no device): the constructor's refusals, the cold encode and the
  answer's join order, the READY width check, a non-IMG1 blob, a program that dies and is started again, R1's
  place, the backend's flip, the card refusal's CPU fallback, an abandoned encode under the lock, the elastic
  release / release_idle, one_card_env's card visibility and the program's exact arguments.
  (`glm_host_pack_test` pins the vision fact; the two CMake target names are why the test is
  `glm_pic_tower_test`: glimmer's `glm_tower_test` is a different family's and target names are global.)

### Step 2 - the picture's rows at the prompt's place (`3733f632b3`)

- `glm_model.cpp`'s `Impl::seat_images` hands the read's pictures to the engine as its image rows:
  `seat_image_rows(pics, n_embd, pos, rows, err)` - one absolute position a row, the picture's span
  `[pos, pos + n)`, the rows contiguous in prompt order, the two refusals by name - then
  `Glm5Model::set_image_rows`, whose contract the prefill View reads where a token is embedded
  (src/core/glm_prefill.cu:4690). `prefill()` seats `ctx.pictures` before anything is bound or embedded; an
  empty set clears the last prompt's, as the old engine does between requests (src/program/generate.cpp:5842);
  every call seats anew so a read's chunks - and another row's reads between them - carry the right picture's
  rows whichever way the loop interleaves (mm3's seat every prefill, models/mm3/mm3_runtime.cpp:104,179, the
  plan's named example). The refusal "pictures are not served on the model host yet" is gone.
- The host's picture gate keys off `Model::tower()` (runtime/sched/src/host_loop.cpp:617-623), not a family
  list: a GLM config naming an mmproj is served, one naming none is refused by name as before. The picture
  keys (`Request::img_keys`) are the host's own generic plumbing (runtime/serve/src/engine_server.cpp:199-279
  -> `sched::Submit::img_keys` -> `conv::Store`'s match); the family does not touch them.
- Tests: `glm_pictures_test` (new, pure - no device, no engine, no pack) pins `seat_image_rows` (the spans'
  flat ascending positions, the rows contiguous in prompt order, the two refusals by name, the empty set
  clearing stale positions and rows) and the loan / cap figures and the tuning's roads (settings beat the
  environment beats the default, the cap's bounds).

### Step 3 - a picture that does not fit ends that request alone (`9b9c00d10a`)

The rule mm3 states for its card-only tower - "a picture the room will not hold is refused, and that request
alone ends" (models/mm3/mm3_tower.cpp:102-103) - gets GLM's CPU-road form. The tower's `encode` is the
tower's half: a card's refusal falls back to the CPU inside the encode this request only (glm_tower.cpp's
encode, QFN's shape), and refused on both backends it answers false with the program's words - never throwing,
never hanging - so the host's `fail()` ends that request alone and the same tower stays usable for the next
picture (the refusal was that request's; the next encode starts a fresh program on the backend it is told).
The host's `run_tower` (host_loop.cpp:1390-1398) additionally retries on the CPU after `set_gpu(false)` - a
redundant safety net behind the tower's own fallback, harmless: the tower's CPU success answers true so the
host does not retry, and only a both-backends refusal reaches the host's retry, which refuses again and ends
the request. (The tower keeps QFN's internal fallback rather than Glimmer's host-only one
(models/glimmer/vision/glm_tower.cpp:131-158): QFN is ref/RULES.md's reference and runs live; the redundancy
costs one extra CPU attempt only in the both-refused case.)
- Tests: `fake_vision_glm` gains the reject-all hook (refuses on either backend, beside the GPU-only one the
  fallback test uses); `glm_pic_tower_test` gains the step's block - told the card, both backends refuse:
  `encode` answers false (a throw fails the check) carrying the program's words; told the CPU (place's
  choice), a refusal there ends the request too with no card retry; the refusal lifted, the same tower encodes
  the next picture on the card it is told and its answer is whole.

### Verification (CPU only)

- Build: `cmake -S . -B scratch/build -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON` clean
  (`MAYA_BUILD_TESTS` defaults OFF - tests/CMakeLists.txt is absent - so the option is named).
- Tests: `ctest -R "^(glm_spec_test|glm_host_pack_test|glm_draft_test|glm_mem_route_test|glm_pic_tower_test|
  glm_pictures_test)$"` - **6 of 6 pass, 0 failed** (`glm_pic_tower_test` alone: 104 checks).
- Fail-without-change proofs, one per step, each restored and re-proven green: step 1 - the vision fact
  disabled in `describe_config_on` -> `glm_host_pack_test` fails; step 2 - `seat_image_rows` stubbed to refuse
  -> `glm_pictures_test` fails; step 3 - `encode` stubbed to throw on the fallback's failure -> exactly the
  two step checks fail (glm_pic_tower_test.cpp:385-386).
- CUDA: `glm_model.cpp`'s engine branch (`-DSAGUARO_GLM_ENGINE=1`, the CUDA 13.1 headers) `-fsyntax-only`
  clean after every change.
- HIP: `scratch/hip_check_changed.py` (a driver importing tools/hip_syntax_check.py's own `prepare` +
  `run_configure`, then its `entry_command` - the recorded compile's own flags, nothing added - for the
  changed files only, never the sweep): **`models/glm/glm_model.cpp` and `models/glm/glm_tower.cpp` HIP syntax
  clean for gfx1201** (the ROCm 7.1 syntax toolchain, the pin's llama.cpp at
  /data/llm/toolchains/llama.cpp-3cf03257). These are the only two changed files with a HIP part: the engine
  branch compiles for CUDA and HIP (models/glm/CMakeLists.txt:11-14), and `glm_tower.cpp` compiles under the
  HIP configure's flags though it is host code. `glm_pictures.hpp` is a pure header, `glm_pack.hpp`'s change
  is host code every build compiles, the tests are CPU-only by construction, docs are prose.
- Link: `saguaro-model` links with `-DSAGUARO_HOST_GLM=ON` (scratch/build-glmhost), the family's engine and
  the new `glimmer_vision` dependency included.

## Memory booked

- **The loan: `kVisionLoanEstimate` = 2 GiB** (glm_pictures.hpp), an **ESTIMATE**: the mmproj-BF16 weights
  (1,164,010,176 B, tools/glm/all_quants.json's "mmproj" table) + the encoder's work buffers + the old
  server's 256 MiB slack. Not measured: `vision-glm --measure` prints "MEM <bytes> <base> <total>"
  (maya_vision.cpp:11-13); the old server measures at load and caches in vision-memory.json keyed by the
  mmproj's path, size, mtime, the card and the cap (serve/server.py:3759-3764). The host's plan books the
  estimate until measured.
- Where it is booked: `peak_bytes()` returns the loan when the config keeps the tower on cards and 0 when it
  does not (glm_tower.cpp; host_plan.hpp:246 zeroes it off-card); the planner counts it into the **first
  card's `must`** (planner.hpp:361,466) and the K/V guarantee yields to it (host_main.cpp:488-492, D-031);
  `--plan`'s JSON carries `"vision_loan_bytes"` (planner.hpp:857).
- The host's picture cache: `kPicCacheBytes` = 512 MiB of host overhead per served family
  (runtime/sched/include/saguaro/sched/img1.hpp:31, booked at host_main.cpp:492) - generic, not family's.
- The cap: 4096 tokens a picture by default (`kVisionTokensDefault`), tunable (settings / environment, above),
  clamped to [64, 65536].
- At runtime nothing is booked at load (Q9): the program starts at the first encode, its weights stay in its
  own RAM and go to the card per encode (host_main.cpp:488-491's comment), only the activations are the loan,
  and between encodes none exists. A backend switch is a fresh start; `stop()` ends the program.
- Divergence from unit 6's original sketch (docs/design/GLM-ON-HOST.md's "the tower's room lent from the
  expert pool"): the room is the planner's booked loan (D-031, host-pictures-141 step 3), the same mechanism
  mm3, Glimmer and QFN use on this base - not the expert pool's lent slots. The row now says so.

## Not done (honest)

- **No card test.** Per the plan: no card, no engine, no model start. Nothing here has run on a GPU. The
  card gates are the manager's, commands below.
- **`serve/families/glm.py` is not written** - job ports-server-144's (plan line 6); what it must pass is
  written below, the file itself is not this unit's.
- **End-to-end picture serving therefore does not exist yet** on the host path: the wire-3 plumbing is the
  host's and generic, but no family routes GLM pictures through it.
- **The loan is unmeasured** (the 2 GiB estimate above).
- **The prefill splice is not CPU-testable**: `maya::core::Glm5Model` is real CUDA / HIP with no fake backend
  as nemochonk's `gpu::fake` gives it, so `seat_images` -> `set_image_rows` -> the prefill View's read
  (glm_prefill.cu:4690) is proven only at its pure half (`seat_image_rows`, pinned) and by syntax; the splice
  is a card check.
- **The draft path's interleaving gap is unverified** (known gaps 2 below).
- **`ModelConfig::settings` is not yet filled from the config by the host**: the map exists for the family's
  settings but nothing in production fills it yet (include/saguaro/model/model.hpp:723-726: "The host fills
  them from its config (the serve/ switch-over); empty: the family reads its own environment, as before").
  Until that lands, the tuning arrives by the `SAGUARO_GLM_VISION_*` environment.

## Exact card test commands (one T4 first)

Placeholders: `<pack-dir>` the GLM pack folder (`--family glm` is required for a folder pack,
docs/design/GLM-ON-HOST.md's item 5), `<mmproj>` the setup-downloaded `mmproj-BF16.gguf` (1,164,010,176 B;
the F16 row is 1,128,047,296 B), `<llama-pin>` the pinned llama.cpp checkout (on this machine
`/data/llm/toolchains/llama.cpp-3cf03257`; `third_party/llama.cpp` is absent from the tree).

1. Build the encoder program (CUDA; the T4 is sm_75 - mtmd's ggml-cuda takes it, as the old server's does):

   ```sh
   cmake -S tools/vision -B scratch/build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
         -DLLAMA_DIR=<llama-pin> -DMAYA_VISION_CUDA=ON
   cmake --build scratch/build-vision --target maya-vision -j6      # -> scratch/build-vision/vision-glm
   ```

2. Measure the loan (replaces the 2 GiB estimate; the old server's vision-memory.json key is the same shape):

   ```sh
   ./scratch/build-vision/vision-glm --measure --mmproj <mmproj> --gpu
   # prints "MEM <bytes> <base> <total>" - the GPU memory this process's context had
   ```

3. Build the host with the family (CUDA; touched targets only, -j6 max per the tree's rule):

   ```sh
   cmake -S . -B scratch/build-card -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_GLM=ON \
         -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
   cmake --build scratch/build-card --target saguaro-model -j6
   ```

4. One T4 - the plan and the description, no engine load (the first card's line must book the loan; the
   K/V guarantee yields to it):

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --mmproj <mmproj> --vision-exe ./scratch/build-vision/vision-glm --describe
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --mmproj <mmproj> --vision-exe ./scratch/build-vision/vision-glm --plan
   ```

   Expect: describe's JSON carries `"images": 1` (host_main.cpp:918) and the vision fact (served, on_card,
   peak = the loan); plan's JSON carries `"vision_loan_bytes": 2147483648` inside the first card's `must`;
   the per-card lines book it. Then the same two without `--mmproj`: `"images": 0`, no loan, and a text-only
   serve.

5. One T4 - the load line and the tower's first encode on the card:

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --mmproj <mmproj> --vision-exe ./scratch/build-vision/vision-glm --serve
   ```

   Expect the load line "pictures: vision-glm over <mmproj> (2048 MiB loan, 4096 tokens a picture)"
   (glm_model.cpp:279-281), and at the first picture request the program starting on the card with the exact
   arguments `glm_pic_tower_test` pins. An end-to-end picture **request** needs `serve/families/glm.py`
   (ports-server-144); until it lands, the wire-3 `Submit` with an IMG1 blob is the only driver (the loop's
   half is covered on CPU by app/model_host/tests/host_pictures_test.cpp over a toy tower).

6. The overflow gates (one T4; the tower half is pinned CPU-side in `glm_pic_tower_test`, these are the
   real-program halves):
   - card refusal falls back: fill the T4's VRAM (another process), send a picture request - expect the log
     "[host] the pictures could not be read on the card (...); this request's are read on the CPU"
     (glm_tower.cpp's encode) and the request answered from the CPU;
   - a picture that does not fit ends that request alone: refuse both (VRAM full + the CPU program unable -
     e.g. `SAGUARO_GLM_VISION_MAX_TOKENS=64` with a picture over the clamp's floor, or a killed program
     mid-encode), expect the request ended by name and the **next** request served (the tower reusable);
   - then the same on four cards (the loan books on the first card's line only, planner.hpp:466).

## What serve/families/glm.py must pass (ports-server-144 - written here, not written there)

- The host's config keys, which serve/model_host.py turns into the host's flags:
  - `"mmproj"`: the setup-downloaded mmproj file's path (the catalog's pin, tools/glm/all_quants.json's
    "mmproj" table; absent: the family serves no pictures) -> `--mmproj` (serve/model_host.py:59-60).
  - `"vision_exe"`: the `vision-glm` program's path (built from tools/vision, as Glimmer's tower drives
    `vision-glimmer`) -> `--vision-exe` (serve/model_host.py:61-62).
- The picture tuning: the host reads `ModelConfig::settings` keys `max_tokens|threads|gpu|no_flash_attn|
  idle_s`, then `SAGUARO_GLM_VISION_MAX_TOKENS|_THREADS|_GPU|_NO_FA|_IDLE_S`, then the defaults
  (4096 / 0 / true / false / 30 s). The host does not fill `settings` from the config yet
  (model.hpp:723-726), so until the serve/ switch-over lands, glm.py must translate the config's "vision"
  entry - the same keys the old server's Vision reads (serve/server.py:3671-3775) - into those environment
  variables in the host child's env.
- The picture keys: the family never passes them. `Request::img_keys` -> `Submit::img_keys` -> `conv::Store`
  is the host's generic plumbing (engine_server.cpp:199-279); the host loop encodes via the tower
  (host_loop.cpp:1445) and the family seats the rows (glm_model.cpp's `seat_images`).
- The server sends picture requests only to a host that announced `"images": 1` in its caps
  (host_main.cpp:918; serve/model_host.py:347) - which the host says whenever the config names the mmproj.
- The family's own server-side picture preparation (the template's image marks, the resizing - Glimmer's
  `IMAGE_MARK` / `grid_tokens` pattern, serve/families/glimmer.py:184-249) is glm.py's. The host expects one
  SVE1 record per picture (`nx = n_tokens, ny = 1`), the rows contiguous in prompt order, the spans' flat
  ascending absolute positions - `seat_image_rows`' contract, pinned in `glm_pictures_test`.

## Known gaps

1. **The loan is an estimate** (2 GiB). The real number comes from `vision-glm --measure` (command 2 above);
   until it replaces `kVisionLoanEstimate`, the plan books 2 GiB and a card whose free memory sits between
   the estimate and the truth plans wrong. The old server's measurement cache (vision-memory.json) is the
   model to follow.
2. **The draft path's interleaving gap**: `glm_mtp_rows.cu:887-888` reads the image rows - `image_row(q)` for
   the current sequence, `image_row_in(seq_[rb.seq]...)` for a parked one - and re-seating means an
   interleaved text chat's empty seat clears the rows before an image chat's window-cache fill reads them.
   The old engine forbade interleaving and gaps for image prompts (generate.cpp), so this is a divergence
   from today's behaviour, to verify on a card (an image chat's drafts under an interleaved text chat).
3. **The prefill splice is not CPU-testable** (above): the pure half is pinned, the splice itself is a card
   check - the rows' spans against the prompt's image-token positions, and the empty seat clearing between
   conversations.
4. **No family file yet** (ports-server-144): no end-to-end picture serving on the host path until it lands.
5. **`settings` unfilled** (above): the tuning's first road is dark until the serve/ switch-over; the
   environment road works today.
6. **The double CPU retry**: the tower's internal card->CPU fallback and the host's `run_tower` retry overlap
   (step 3's note). Harmless - one extra CPU attempt only in the both-refused case - but the card log will
   show the tower's line, not the host's, when the CPU road answers.