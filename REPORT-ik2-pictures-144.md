# REPORT-ik2-pictures-144 - Inkling 2 on the model host: pictures (unit 7)

Branch `saguaro/q1-ik2-pictures-144`, base `saguaro/q1-ik2-joined-144`. A REAL port: the tower, the seat and the
server half are on the shared code (`models/ik2`, `runtime/`, `app/model_host`, `serve/`); the old program's loop
(src/ik2's `main --serve`) is never called or wrapped. `saguaro-ik2` is untouched and stays the default
(`HOST_DEFAULT` off, serve/families/ik2.py). CPU build and tests, CUDA build of the touched targets, HIP
`-fsyntax-only` of the changed files; NO card, no model start (ref/RULES.md binds).

Commits, one per plan step:

- `9ba9ebe390` - step 1: the tower behind `vision::Tower`, its loan booked in the plan.
- `03bf02bc19` - step 2: the picture's rows at the prompt's place, the seat's whole path.
- `49c447141f` - step 3: pictures go through for Inkling 2 on the model host, the refusal is a translation.
- (this one) - step 4: the state in docs/design/IK2-ON-HOST.md and this report.

## The four plan items, with file:line

### 1. The tower behind vision::Tower, its memory booked in the plan

**Done.** `models/ik2/ik2_tower.{hpp,cpp}` (new): `saguaro::model::ik2::Ik2Tower : vision::Tower`, driving the
EXTERNAL reader `vision-glm` (tools/vision/maya_vision.cpp + tools/vision/inkling2v_patch.py's inkling2v
projector) over `glimmer::vision::VisionProc` - the QFN shape (`models/qfn/qfn_tower.{hpp,cpp}`), not MiniMax's
in-pack tower. Inkling 2's reader reads its pictures from the mmproj alone (maya_vision.cpp:152 - no `--model`;
docs/INKLING2.md:340 "needs no text model for it").

- Lazy start at the first encode (Q9 - nothing resident at load); the READY handshake's width is checked against
  the model's (`ik2_tower.cpp`'s `start`, qfn_tower.cpp's).
- One `ENC` per picture: the IMG1 blob's pictures written one BMP at a time, the reader's SVE1 records joined in
  prompt order (the seat's contract, `include/saguaro/model/model.hpp`'s `VisionSpec`/`Tower`); a program that
  dies is said so by name and started again.
- R1's order in `place()` (free VRAM now, else the K/V park, else the CPU - qfn_tower.cpp's), the per-encode CPU
  retry (qfn_tower.cpp:169's), `release()` / `release_idle()` give the card back. `--gpu` with no device reads on
  the CPU anyway (maya_vision.cpp:120's own fallback - no `-hip` sibling needed, unlike QFN's reader).
- The family builds the tower at `bind()` BEFORE the engine's load (a missing file is named there -
  `ik2_model.cpp`'s tower build, qfn_model.cpp:94's order) and answers it from `tower()`.

**Memory booked** (the plan's "memory booked in the plan"): `ik2_spec.hpp`'s `kVisionLoan = 1290ull << 20`
(1290 MiB - the T4 measurement docs/INKLING2.md section 10 keeps, 1.29 GB at 4,096 image tokens), `peak_bytes() =
cfg_.gpu ? cfg_.loan : 0` (no `kCardFloor` on top - unlike QFN, the measurement IS the whole footprint). The
declaration carries the vision fact where the config names the mmproj (`ik2_spec.hpp`'s `describe()`, the QFN
shape at qfn_spec.hpp:519): `peak_bytes = kVisionLoan`, `tokens_per_picture = kPictureTokens` (4096 -
inkling2v_patch.py's `set_limit_image_tokens(1, 4096)`), `served`, `on_card`. The host's `picture_facts`
(app/model_host/host_plan.hpp:243) keeps it and the planner books it into the card demand (D-031 -
host_plan.hpp:188 / host_main.cpp:492: `d.vision_loan_bytes = s.vision->peak_bytes`); a card that cannot hold the
loan is refused by name at the load. `caps["images"] = 1` is announced when the mmproj is named
(host_main.cpp:918), so the server knows the host serves pictures.

### 2. The picture's rows at the prompt's place, the picture keys with them

**Done.** The seat's whole path, the GENI path's own machinery:

- `src/ik2/ik2_host.hpp`: `Picture { pos, rows, n }` and `Row::pics` (the host's `PictureRows` built into spans -
  the call's own, `model.hpp:318`), plus `kImageToken = 200054` (the template's `<|unused_200054|>`,
  tools/ik2/chat_template.jinja:87; the engine's `load_pictures` matches that token, ik2_main.cu:12256).
- `src/ik2/ik2_main.cu`'s hosted path: `hosted_seat` fills the engine's `g_img` (the GENI path's own `Pictures`
  shape, ik2_main.cu:2399) from the call's pictures - the rows copied, `row_at` over the positions they cover, so
  `place_pictures` (:2446) and the single-token guards (:10168, :10348, :10363) read them as they read the GENI
  path's. Seated at `hosted_row`'s start, per row; `hosted_par` and `hosted_window` clear them (a decode carries
  none - a decode's positions are past the prompt's, so a stale span could not be read there anyway; the clear is
  the rule, not the arithmetic - and the window's token-path fallback runs `forward()`, which reads `g_img`).
- The family's prefill (`models/ik2/ik2_model.cpp`) replaces the unit's refusal ("pictures are not on the host path
  yet"): each chunk intersects the read's picture set with its positions and seats them through `Row::pics`; the
  refusals are the GENI path's own matching's, in its words - the rows' width is the model's (another width is
  another model's answer), the rows placed, the prompt's picture positions carry the image token, and no more image
  tokens in the chunk than the pictures have rows (`load_pictures`' words, ik2_main.cu:2409's).

**The picture keys** (`Request::img_keys`): the generic host path carries them (host-pictures-141 step 4 - the
server hashes each prepared picture's sides + pixels, serve/server.py:7110; the driver sends them as
`strata_img_keys`, server.py:9030; the host's store matches a record only while its own keys are a prefix - a
changed picture is another chat). Inkling 2's pictures ride that same branch (server.py:7096 selects
`ik2_vision` for family `ik2`), so the keys come with them with no family code.

### 3. serve/families/ik2.py: pictures through, no longer refused

**Done.**

- `serve/families/ik2.py`'s `to_host`: the config's `"vision"` entry becomes the host's tower - `mmproj` +
  `vision_exe` (the host's `--mmproj` / `--vision-exe`, app/model_host/host_main.cpp:847-851), as QFN's is
  (serve/qfn_host.py:319's). A `"vision"` entry without its mmproj or its encoder is refused by name; the encoder's
  `"gpu"` does NOT carry over (the host's picture step decides per encode, R1's order - ik2_tower.hpp's `place`),
  and that is noted.
- `serve/families/ik2_vision.py` (new): the family's picture facts. The mmproj's own geometry read from its header
  (`clip.vision.patch_size`; `clip.vision.spatial_merge_size` with `clip.projector.scale_factor` behind it for
  Inkling 2 Small's file; `clip.vision.image_max_pixels` - the keys tools/vision/inkling2v_patch.py's projector
  reads), the token cap the projector sets (4,096), and the span's rule.
- **The server sizes every picture to the tower's grid and budget before the blob is written** - the seat's
  contract (model.hpp:485) - so the tower's preprocessor rules are a no-op on what it receives: a picture inside
  the budget passes through as decoded (the tower pads it bottom-right to `patch x merge`, `ceil(w/f) * ceil(h/f)`
  tokens - the same pixels the legacy path's tower padded); one over the budget is scaled first
  (vision_scale.scaled_size's walk-down on the grid, NemoChonk's pattern) and the tower takes it at the target's
  sides without resizing it again. `budget = min(max_pixels if > 0 else inf, MAX_TOKENS * factor^2,
  img1.MAX_PIXELS)`.
- `serve/server.py`: the model-host branch's `prep` choice carries Inkling 2 (family `ik2` -> `ik2_vision`,
  server.py:7096), the import beside the families' (server.py:91). `serve/model_host.py`: `ModelHostEngine` holds
  the config's `mmproj` (the preprocessor reads the geometry from it, model_host.py:312-315).
- The marker pair is the template's own (`<|content_image|><|unused_200054|>`, tools/ik2/chat_template.jinja:87);
  `expand_ids` follows the legacy path's rule (serve/server.py:7244-7251) - a placeholder is a picture's span only
  where the start marker names it; the same text inside a message stays plain text.

### 4. A picture that does not fit ends that request alone

**Done - already the host's generic rule; verified for Inkling 2, no code needed:**

- The encode's failure (the reader's `ERR`, a program that dies, the READY width mismatch) propagates as
  `encode() == false` + the reader's words; the host loop ends that request alone and the conversation stays
  (`fail(r, "the picture could not be encoded: " + err, false)`, runtime/sched/src/host_loop.cpp:940-941 - the
  generic picture step's, host-pictures-141). `ik2_tower_test`'s "the reader's ERR is the answer's" check is the
  tower half of this.
- `pic_build`'s refusals (a record's count, a span past the prompt, overlapping spans) end that request alone the
  same way (host_loop.cpp:941, `fail(..., false)`).
- Admission-time refusals (not IMG1, a family without a tower) end the request before it is queued
  (host_loop.cpp:617-629).
- The family's prefill refusals (width, placement, the image token, extra tokens - item 2's) end the request as
  every prefill failure does (`fail(..., true)`, host_loop.cpp:1159). These are also the safety net for a span the
  server predicted wrong in EITHER direction: a tower answer with more rows than its span is caught by "the prompt's
  picture does not carry the image token where its rows go", fewer by "more image tokens than its pictures have
  rows" - so even a mis-read mmproj geometry cannot seat rows over the wrong tokens; the request ends by name.
- Server side: an unreadable picture, a picture over IMG1's side limit, a missing mmproj or encoder, a tokenizer
  that will not expand - each is a `ValueError` (a 400) for that request alone; the blob write's own `img1.check`
  names side/pixel/count limits (serve/img1.py:61-72).
- The tower's own token cap (4,096) is a second net: a picture the server mis-sized above it is refused by the
  reader (`ERR`), which ends that request alone through the path above.

The request-level behaviour is tested generically by `app/model_host/tests/host_pictures_test.cpp` (a failing tower
ends that slot's request, :793-797; a text turn beside a failing tower ends nothing, :447-453); the tower-level and
family-level halves by `ik2_tower_test` and `ik2_host_test` (below).

## Tests (no GPU, no card)

The plan's "one that fails without the change": `ik2_tower_test` cannot build on the base (no `ik2_tower.hpp`),
and `ik2_host_test`'s prefill checks fail on the base (it refuses every picture). Both are new here.

CPU, one module at a time (scratch/build-cpu, `-DMAYA_ENABLE_CUDA=OFF`):

- `ik2_host_test`: **365 checks, 0 failed** (the six new prefill checks: a valid set passes to the call, the
  width, the placement, the image token, the extra-tokens refusal, a chunk without the span seating none; plus
  step 1's vision-fact and tower-refusal checks - 359 before step 2).
- `ik2_tower_test` (new, over `tests/ik2_fake_vision.cpp` - maya_vision's protocol without a model: READY 4,
  per-call SVE1 rows, an image path containing "fail" -> `ERR`): **18 checks, 0 failed** - the IMG1 blob's pictures
  to the reader one at a time, the SVE1 records joined in prompt order, the reader's ERR said by name, the READY
  width check against the model's, `set_gpu`'s backend and `release()`/`release_idle()`'s card going back, the next
  encode starting the program again, the constructor's refusals by name (reader not a file, mmproj not a file).
- `ik2_hosted_call_test`: 18/0, `ik2_store_test`: 29/0, `ik2_lookup_test`: 126/0 - unchanged.

serve/ (Python, `/opt/llm/saguaro/.venv/bin/python -m unittest`, one module at a time):

- `serve.test_ik2_pictures` (new): **16 tests, OK** - the geometry's readings (the keys, Small's `scale_factor`,
  the missing-key and missing-file refusals), the budget, `span()`'s rule against the tower's own arithmetic done by
  hand (passthrough's ceils, the grid snap at the cap, the token cap holding, the absurd budget refused), the
  preprocessor's `prepare` (passthrough, the scaled picture, the family's facts), `expand_ids` (the spans, the
  stray placeholder's literal spelling, the count refusal, the tokenizer refusal) and `Service.prepare`'s branch end
  to end over the pack's own template (tools/ik2/chat_template.jinja) and the marker stand-in tokenizer (the blob's
  starts at the spans, two pictures' order, the picture keys, the no-mmproj refusal).
- `serve.test_ik2_host`: **11 tests, OK** (the vision refusal becomes `test_pictures_go_as_the_host_asks_them` -
  the translation, the `host_args` line, the two refusals, no keys without the entry).
- Regressions, one at a time: `serve.test_nemochonk_pictures`, `serve.test_glimmer_pictures`,
  `serve.test_inkling2_frontend` (1 skip, as before), `serve.test_model_host` (59 skips - it needs its toy host
  binary, which ctest sets; unchanged), `serve.test_preprocess`, `serve.test_families` - all OK.

CUDA (nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_HOST_IK2=ON -DMAYA_GGML_DIR=<the pinned llama.cpp>`,
`-j 6`): `ik2_engine`, `ik2_model`, `saguaro-ik2` build, rc 0, the pre-existing `#128-D`/`#177-D` warnings only.

HIP: the one-time configure (`tools/hip_syntax_check.py --rocm <rocm-7.1-syntax> --ggml <the pinned llama.cpp>
--arch gfx1201`), then `-fsyntax-only` over the branch's changed files' own database entries (scratch/hip_check.py):
`src/ik2/ik2_main.cu` as the database has it AND with `-DSAGUARO_IK2_HOSTED=1` (both entries the configure writes
natively), `models/ik2/ik2_model.cpp` and `models/ik2/ik2_tower.cpp` with `IK2_MODEL_ENGINE` - all clean. The
753-entry sweep is left to the integration (ref/RULES.md: stop after the touched files).

## The card tests (exact commands, one T4 first)

None ran - no card in any of these worktrees. The full ordered list is docs/design/IK2-ON-HOST.md's
"The card tests, in order (one T4 first)"; the pictures step is its **step 11**, after step 3's host baseline:

    python tools/vision/inkling2v_patch.py third_party/llama.cpp
    cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_DIR=third_party/llama.cpp -DMAYA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
    cmake --build build-vision -j6 --target maya-vision

    SAGUARO_IK2_HOST=1 /opt/llm/saguaro/.venv/bin/python -m serve.server --config ik2-mini.json --port 18977
    curl -s localhost:18977/v1/chat/completions -H 'content-type: application/json' \
        -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":[
               {"type":"text","text":"What is in this picture?"},
               {"type":"image_url","image_url":{"url":"data:image/png;base64,<the picture>"}}]}],
             "temperature":0,"max_tokens":64}'

(`ik2-mini.json` is docs/INKLING2.md:424's config - the old program's own with the `"vision"` entry;
`SAGUARO_IK2_HOST=1` makes the server translate it through serve/families/ik2.py's `to_host` and start the host.)

Pass: the answer names what is in the picture; the load's placement figures book the tower's loan (the plan's card
demand counts `kVisionLoan`, 1290 MiB - D-031; a card that cannot hold it is refused by name); the host's
announcement carries `images=1`. Then the same request without the switch (the old program, the reference) gives
the same answer. Then traffic: `tools/card_tests/picture_beside.py --url http://127.0.0.1:18977` (its #35/#36/#37
checks - the picture beside other requests, the resume past a picture, the idle stop under load). A picture the
tower refuses ends that request alone - the server says so and the conversation stays.

## Known gaps (honest)

1. **The tower's own resize is not transcribed.** The tower's preprocessor resizes an over-budget picture with
   llama.cpp's `calc_size_preserved_ratio` at the processor's algorithm (inkling2v_patch.py's note; the algorithm
   body is not in this worktree - `third_party/llama.cpp` is not checked out). The server sizes every picture to the
   tower's grid and budget BEFORE the blob is written (item 3), so a picture the server has sized never reaches the
   tower's resize - it is a no-op on what the tower receives. The known difference: an over-budget picture's pixels
   are the server's LANCZOS resample's (serve/vision_scale.py), not the tower's. Named in
   serve/families/ik2_vision.py's module note.
2. **docs/INKLING2.md's "640 x 480 photo, 240 tokens" cannot be reproduced** from any square `patch * merge`
   factor (240 is not a square's product, and 640x448 - the doc's other figure - is 192). The geometry is therefore
   read from the mmproj's own metadata at runtime, not hardcoded; the span's rule is tested against the tower's
   arithmetic done by hand (serve.test_ik2_pictures's SpanTest), not against that figure.
3. **No card ran.** Every card figure above is the plan's / the measurement's, not measured here. The card tests
   are listed above and in the design doc; `HOST_DEFAULT` stays off until they pass (the plan's rule).
4. **The full server-level picture path is not exercised offline.** `to_host` and `prepare` are unit-tested; the
   end-to-end run (server -> host -> tower -> rows -> answer) needs the host binary, the reader and a card - design
   doc step 11.
5. **The HIP 753-entry sweep did not run** (ref/RULES.md: the touched files' own entries only; the rest is the
   integration's).
6. **Strata packs are still refused** (unit 7's second half - `read_geometry`, ik2_spec.hpp:58; this plan's item
   list is pictures only).

## What is NOT done / not touched

- `saguaro-ik2` (the old program): untouched, stays the default. Its GENI path and vision tower are unchanged.
- The K/V streaming (unit 5), the CPU lane (unit 4), expert pairs / four cards (unit 6), Metal (unit 8): not this
  job; the design doc's table says so.
- No new `SAGUARO_*` environment reads were added (the tower's knobs are config fields), so
  config/env_reads_allow.txt / docs/SETTINGS.md need no row.