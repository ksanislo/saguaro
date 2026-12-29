# REPORT-ds4-pictures-144.md - DeepSeek's pictures on the model host (unit 6)

Branch `saguaro/q1-ds4-pictures-144`; base `saguaro/q1-ds4-joined-144`, `saguaro/q1-int-144` merged in first
(`1acb507fa9`, the plan's FIRST merge). The plan's constraints held: no card, no model start - CPU build and
tests, CUDA and HIP compile of the changed files only; `ref/RULES.md` binds; the old program's picture path
(`src/ds4/ds4_main.cpp`'s `--images` / `--encode-image` and its GENI file) is neither called nor wrapped, keeps
working unchanged and stays the default (`DEFAULT_HOST` in `serve/families/ds4.py` is still `False`).

## Done (committed, per step)

| step | commit | what |
|---|---|---|
| 0 | `1acb507fa9` | the merge of `saguaro/q1-int-144` |
| 1 | `be06ef4116` | the tower's facts, sized, declared and booked (6 files, +235) |
| 2 | `b00237ba07` | the seat and the runtime's seating (7 files, +786/-7) |
| 3 | `417955327b` | the serve side: `ds4.py` passes pictures on (5 files, +268/-14) |
| 4 | (this commit) | the state (`docs/design/DS4-ON-HOST.md`) and this report |

**Step 1 - the facts.** `src/ds4/ds4_vision.cuh`: `vision_room_max` / `vision_host_bytes`, pure, transcribed from
`VisionTower::load`'s put order (`src/ds4/ds4_vision.cu:359-435`) - the room one encode lays itself out in (the
plan's loan of the card's VRAM) and the tower's pinned weights. `Model::vision_room()` / `vision_device()` so the
runtime can say a difference at the load, by name. `models/ds4/ds4_spec.hpp` / `ds4_pack.hpp`: the pack declares
the tower under the engine's own condition for having one, `describe()` marks it served / on_card / in_pack, and
the plan books the pinned weights inside the host total (`Work::vision`, `Work::host()`); `describe_host` lets
`caps.images` stand as the pack declared it (`host_main.cpp:919` announces it). Pinned by `ds4_pack_test` against
an independent hand count at the fixture's geometry (D 64, heads 4, I 128, 2 layers, patch 14, merge 3,
max_tokens 64, out 1024 -> room 112980480, pinned 3523328, 64 tokens a picture).

**Step 2 - the seat and the seating.** `models/ds4/ds4_tower.{hpp,cpp}` (new): `Ds4Tower` behind
`vision::Tower`, as `models/mm3/mm3_tower.{hpp,cpp}` does it - the IMG1 read with the engine's own bounds
(`kDs4Img1MaxCount` 4096, `MaxSide` 8192, `MaxPixels` 4194304, the same figures `serve/img1.py` carries), the
BF16 widening (lossless, a bit shift), the SVE1 answer; the encoder a `Ds4SpanEncoder` seam, so the tower
carries no engine include. `models/ds4/ds4_runtime.{hpp,cpp}`: `Impl::engine_mu` and `Impl::tower`; the tower
made at the bind when the pack carries one AND the engine loaded it (`image_token() >= 0` - a tower that failed
to load leaves the engine reading text, `src/ds4/ds4_model.cu:5055-5063`), `Model::encode_image` seated behind
the mutex; a planned loan that differs from the tower's room noted by name (as mm3's seat); the one load line
(`ref/RULES.md`) saying `pictures on (the engine's tower: a loan of K MiB of card during an encode, T tokens a
picture at most)` or `no pictures`. Every engine entry - `propose()` (:125), `prefill()` (:331), `decode()`
(:369), `keep()` (:432) - and the seat's encoder (:246) take `Impl::engine_mu` after their pure checks: the
host's picture step runs the encode on its own thread beside every other row's reads and steps
(`runtime/sched/src/host_loop.cpp:730-733`) and the engine is single-threaded by origin. `prefill()` places the
read's picture rows at the prompt's place (the f32->BF16 conversion pure, before the lock; `set_images`
unconditional inside it, so interleaved reads and encodes carry the right rows - as mm3's `seat_images`).
`ds4_tower_test` (new): the fake-card test that fails without the change - a fake encoder answering a known
pattern, the SVE1 read back through the host's own `sve1_read`, the BF16 round trip, the IMG1 reader's guards,
the encoder refusal with the partial output removed, the abandon before the first picture.

**Step 3 - the serve side.** `serve/families/ds4_pictures.py` (new): the family's facts and policy over
`serve/ds4_vision.py`'s picture code (the legacy path's), so both paths size a picture the same way - the
engine's grid (14 x 14 patches merged 3 x 3, at most `max_tokens` prompt tokens), the image token 129264 (pinned
against the pack's own tokenizer by `serve/test_ds4_vision.py`), the span's rule `n_h * (n_w + 1) + 2` with every
position an image token. `geometry()` reads the engine's INFO facts where an announcement carries them and the
family's defaults where it does not (the host names no vision geometry in its info); `prepare_pictures()` loads
through the server's own loader (`Vision.load` - the body limit, the network paths' refusal); `expand_ids()`
returns the spans and the starts the host splices at - the legacy `Vision.expand`'s rule and wording. Shaped like
`ik2_vision.py`'s: the two calls the shared step makes (`serve/server.py:7112`, `:7122`). `serve/server.py`: the
dispatch's ds4 branch (`:7098-7106`, `engine.family` "ds4" - what the host announces, `ds4_spec.hpp:38,126`),
nemochonk stays the default. `serve/families/ds4.py`: `--vision` translated, not refused (as
`serve/families/mm3.py:123-130`) - on -> the note that the host serves the pack's own vision tower; off -> the
note that the host loads the pack's tower when the pack has one; the picture one-shot flags read as the
server's requests carrying their own pictures. Tests: `serve/test_ds4_pictures.py` (new, 8 - fails without the
module) and `serve/test_ds4_host.py`'s `test_vision_is_translated_not_refused` (fails without `ds4.py`'s
change).

## Verification here (exact commands, all CPU)

    cmake -S . -B scratch/build-cpu -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON \
          -DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF -DSAGUARO_HOST_DS4=ON     # rc 0 (Generating ~344 s)
    cmake --build scratch/build-cpu --target ds4_tower_test -j6                  # rc 0
    ctest --test-dir scratch/build-cpu -R '^ds4_(spec|pack|describe|mem_route|tower)_test$'
        # 5/5 Passed (ds4_spec, ds4_pack 3220 checks, ds4_describe, ds4_mem_route, ds4_tower)
    /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_ds4_pictures        # 8/8 OK
    /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_ds4_host            # 22 OK (2 pre-existing skips: MODEL_HOST_TEST_TOY)
    /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_ds4_vision          # 5 OK (2 pre-existing skips: no model pack here)

CUDA - the changed files only, nvcc 13.1, `-j6`, never deferred: the step 1 and step 2 `maya-ds4` objects
(`src/ds4/ds4_model.cu`, `models/ds4/ds4_runtime.cpp.o`, `models/ds4/ds4_tower.cpp.o`) all compiled rc 0.

HIP - per the task: `tools/hip_syntax_check.py` configured once (`--rocm
/data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`), its full
sweep stopped (the integration runs it once), then `-fsyntax-only` through that configure's
`compile_commands.json` on exactly the three compile targets the branch changed - `src/ds4/ds4_model.cu`,
`models/ds4/ds4_runtime.cpp`, `models/ds4/ds4_tower.cpp`: all PASS. The two `*_test.cpp` are CPU-only and
excluded from the HIP configure (`MAYA_BUILD_TESTS=OFF`). Step 3 changed no C++: no CUDA/HIP part.

## Memory booked

- **The card loan** (`vision_room_max`): counted by the plan (`host_main.cpp`'s demand_of) and announced at the
  load twice - the engine's `[ds4]` line (`pictures on (the engine's tower: a loan of K MiB of card during an
  encode, T tokens a picture at most)`) and the loop's (`[host] the picture step runs by R1's order ...: the
  loan K MiB at each encode's moment - the free VRAM now, else the K/V park, else the CPU`,
  `host_loop.cpp:322-325`). At the fixture: 112980480 bytes (~107.8 MiB); the real pack's figure is the load
  line's. The loan is taken during an encode and given back after (the engine's own `take_vis_room`), and a row
  waiting for its encode is not running for the give-way (`host_loop.cpp:815`).
- **The pinned weights** (`vision_host_bytes`): booked in `Work::vision`, inside `Work::host()`'s host total.
  At the fixture: 3523328 bytes (~3.4 MiB). The weights stay in the tower's own RAM and go to the card per
  encode (`host_loop.cpp:1277-1278`).
- **The worst case is the contract's**: the server sizes every picture to the tower's grid before the blob is
  written (`include/saguaro/model/model.hpp:485`), so the loan covers what the tower will be asked; a picture
  over IMG1's bounds is refused by name before the blob (`serve/img1.py`'s check).

## The card tests (for the manager - none has run here: no card)

The pack must carry the tower - `ds4.txt`'s `vision.*` keys / `image_token_id` (`serve/models.py`'s
`ds4_has_vision` reads exactly that); whether the list's `pack-maya` carries one was not verifiable from this
worktree. Build once (the arch the box's card wants; 75 is the T4's, 61 the P40's):

    cmake -S . -B build-host -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
          -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_HOST_DS4=ON
    cmake --build build-host --target maya-ds4 saguaro-model -j6

**1. The start and its lines.** The install's own DeepSeek config (the args' `--vision on` translates to a note;
the tower stands or falls with the pack), started over the host:

    SAGUARO_DS4_HOST=1 python3 serve/server.py --config <cfg.json> --port 8099

Expected in the log: `[ds4] on the model host: ... pictures on (the engine's tower: a loan of K MiB of card
during an encode, T tokens a picture at most)` and the loop's loan line above. **`no pictures` means the pack
carries no tower or its load failed (the warning beside it) - stop there; that is a pack's problem, not this
unit's.** No `[ds4] NOTE: the vision loan planned ... differs from the tower's room` (a difference would name
both figures).

**2. The picture request** (temperature 0; `POST /v1/chat/completions`, the server's OpenAI-compatible API):

    python3 - <<'EOF'
    import base64, io, json, urllib.request
    from PIL import Image
    buf = io.BytesIO(); Image.new("RGB", (64, 64), (200, 30, 30)).save(buf, format="PNG")
    body = {"model": "deepseek-v4.1-flash", "temperature": 0, "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What color is this picture? One word."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                                                      + base64.b64encode(buf.getvalue()).decode()}}]}]}
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
    EOF

**Expected:** the answer describes the picture (red here) - the tower encoded it and its rows took the image
tokens' places; no error, no refusal.

**3. The parity against the old program** (the same request, the same config, no switch - `saguaro-ds4` serves,
its own GENI path):

    python3 serve/server.py --config <cfg.json> --port 8098

**Expected:** both answers describe the same picture at temperature 0 (not necessarily bit-equal from run to run
- an expert's sums depend on where it runs, as the list's first test says; if the two old runs part early,
compare KL against the old-against-old spread).

**4. The concurrency** (the encode's thread beside the reads and steps). Start a long text-only chat
(`"max_tokens": 256`), and while it decodes send test 2's request; then two picture chats and one text chat at
once. **Expected:** the text chat never waits for an encode (`host_loop.cpp:1279-1280` - a text answer keeps
running beside it), every request is answered, and each answer matches the same request sent alone.

**5. The bounds.** A 4000 x 3000 picture: the server resizes it to the token grid (within IMG1's bounds), the
answer comes - the loan covers the worst case (the contract above). A 20000 x 30 picture (no
`vision_max_wh_ratio` declared): the grid's side passes IMG1's 8192 and the server refuses by name (400,
`IMG1 reads sides of 1 .. 8192`) - the known edge below, not a regression to fix here.

**A picture that does not fit ends that request alone** is pinned off-card: `ds4_tower_test` (the encoder's
refusal and the abandon, the partial output removed) and the host's loop (the encode's failure ends that one
request with the tower's words, `host_loop.cpp:942` and `:1334-1340`, while every other row carries on; a
request arriving where no tower loaded is refused by name at the admission, `:616-621`). On a card it fires
only if the tower refuses after its CPU retry (`:1393-1402` - the room was measured, not reserved); then that
request ends with the tower's own words and the others go on.

## Not done, and the known gaps (honest)

1. **No card ran any of this.** Every command above the manager's to run; the doc's card-test list's tests 1-5
   are untouched by this unit (no drafter, no give-way in any of them).
2. **The vision-while-giving-way combination is not serialized.** `give_way()` / `take_back()` do not take
   `Impl::engine_mu` - they are the loop's `card_lend` / `card_back` (unit 2, behind `DS4_HOST_GIVE_WAY`, off by
   default), and locking them would block the loop's own memory management. A single feature's use is
   serialized; the pair is not. When the give-way's switch is measured, its fourth test's procedure with a
   picture chat beside it is the pair's card test.
3. **Extreme-aspect pictures.** With no `vision_max_wh_ratio` declared, a picture whose grid side passes IMG1's
   8192 bound (aspect past roughly 585:1 - the 20000 x 30 case) is refused by name (400) on the host path; the
   old DSI1 path carries no such bound. Glimmer scales such pictures down to its tower's grid
   (`serve/families/glimmer.py:253-263`); DeepSeek keeps the reference's resize (`serve/ds4_vision.py`'s
   `plan` / `prepare`, pinned by `test_ds4_vision.py`) - whether to scale like Glimmer is a product decision,
   not taken here.
4. **`caps.images` follows the pack's declaration**, announced at the handshake before the load's outcome is
   known: a pack whose tower fails to load still announces `images=1`, the server prepares the blob, and the
   host refuses the request by name at the admission (`its pack carries no vision tower`) - wasted work, a
   named refusal, nothing silent.
5. **`DEFAULT_HOST` stays `False`** - flipped after the card tests pass (the manager's call, as the plan says).

## Open questions

1. Gap 3: scale extreme-aspect pictures like Glimmer, or keep the named refusal? (Ken's call.)
2. Gap 4: should the host re-announce `images=0` after a failed vision load, or is the admission refusal
   enough? (The announcement is the handshake's; changing it is the engine's host's call.)
3. Which install's pack carries the tower (`ds4.txt`'s `vision.*` keys)? Not verifiable from this worktree -
   the manager's, for test 1 above.