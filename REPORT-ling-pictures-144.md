# REPORT-ling-pictures-144.md

Ling-3.2-air (`bailingmoe3`) unit 5 on the shared model host: `src/ling/ling_vision.cu`'s picture tower
behind the host's `vision::Tower` seat, and the server's half that feeds it. CPU build and tests, CUDA
+ HIP compile of the changed files only; NO card, no model start. `saguaro-ling` stays the default.
Plan: `PLAN-ling-pictures-144.md` (its 12-28 addendum binds: merge `saguaro/q1-int-144` first, build on
the merged state). `ref/RULES.md` binds.

## Done (committed)

- **b0181e1db1** - the C++ half: `src/ling/ling_vision.cu`'s tower behind `vision::Tower`. New
  `models/ling/ling_vision_host.hpp`: `vision_geometry` / `vision_facts` (the `clip.vision.*` keys read
  without a GPU build) and `LingTower` - the engine's own `ling::VisionTower` as a `vision::Tower`, the
  in-host shape `models/nemochonk/model/nc_vision.hpp:28`'s `NcTower` follows. `models/ling/ling_host.cu`:
  `encode` (the IMG1 blob, one SVE1 record per picture), `place()` (R1's order,
  `models/qfn/qfn_tower.cpp:99-112`, `models/glimmer/vision/glm_tower.cpp:53-69`), `set_pictures` (the
  read's `PictureRows` become the engine's `Images`), and `run()` applying `host_mrope(meta.reserved[0])`
  after every `host_bind` (the conversation's M-RoPE delta rides the state). `models/ling/ling_spec.hpp`:
  `describe()`'s vision fact.  Nothing of the old program's serve loop is called or wrapped.
- **4dfe0c175b** - the C++ test: `ling_spec_test`'s `mmproj()` writer, `vision()` and `describe()`'s
  vision fact, and `store_round`'s `reserved[0]` ride. The check that fails without the change, shown
  and recorded there: the vision fact's condition taken out of `describe()` -> the images/peak lines
  fail; restored -> green.
- **c64f3465b1** - the plan's binding addendum: `saguaro/q1-int-144` merged, unit 5 built on the merged
  state.
- **35f1d3af6a** - the server half: new `serve/families/ling_pictures.py` (the family's facts; the
  resize Ling's tower expects - the tower reads pixels AT THE SIZE WRITTEN and does not resize again,
  its grid the sides over the factor, `src/ling/ling_vision.cu:441`, so the server's `smart_resize` is
  the whole of it and `LingPreprocessor` is the base's `prepare()` with no override; and the
  `<|image_pad|>` marker swap that places the tower's rows); `serve/server.py`'s picture-step dispatch
  gains Ling's branch (engine family `ling`), as qfn's does; `serve/families/ling.py` carries `--mmproj`
  to the host config's `mmproj` key and takes `--vision off`, refusing any other `--vision` value;
  `serve/test_ling_pictures.py` (new) + `serve/test_ling_host.py`; `docs/design/LING-ON-HOST.md`'s
  pictures rows.

## Verified (CPU only)

- `ling_spec_test`: 191 checks, 0 failed - verified on the CPU build after the merge (`c64f3465b1`);
  the server-half commit touches no C++, so this stands.
- `serve.test_ling_pictures`: 11 tests, OK.  `serve.test_ling_host`: 26 tests, OK (the wiring test
  skips without a built `saguaro-model-toy`).
- CUDA: the changed targets build clean.  HIP: `-fsyntax-only` clean on the three changed files.

## New card memory, booked in the plan

The tower's activation loan (D-031): `peak_bytes` = `vision_max_room_bytes` at the tower's maximum
input - `max_side` 2048, so `(2048/32)^2` = 4096 tokens a picture (`src/ling/ling_vision.hpp:106`;
`models/ling/ling_host.cu:37-39`). Ling's `describe()` serves it as
`VisionSpec{peak_bytes, tokens_per_picture, served, on_card}` (`models/ling/ling_spec.hpp:654-656`).
The host's memory plan books it: `picture_facts` (`app/model_host/host_plan.hpp:243`) keeps the vision
when the config names an mmproj and the family serves it, and the demand books
`vision_loan_bytes = peak_bytes` beside the picture cache (`app/model_host/host_plan.hpp:188`). On a
card the peak is booked; on the CPU nothing is reserved
(`app/model_host/tests/host_place_test.cpp:1234`). The loan is lent from the expert pool at the encode
and given back; a picture whose encode cannot get the room ends that request, by name.

## Card test commands (one T4 first)

T4 is sm_75; build the model host (`saguaro-model*`, `serve/model_host.py:11`) and the ling family for
it. The picture smoke's golden is `saguaro-ling`'s - `tools/ling/exactness_check.py` hashes the picture
prompt's greedy tokens when given `--mmproj` (its line 9; usage at lines 23-24):

    python3 tools/ling/exactness_check.py --bin <the saguaro-ling build> \
        --gguf <Ling-3.2-air.gguf> --mmproj <mmproj-BF16.gguf> --gpus <the T4's id> --quick

Then the same picture prompt through the host: start with `SAGUARO_LING_HOST=1` and the Ling config
carrying `--mmproj`, send the picture prompt, and the greedy hash must match the golden. The
engine-bound halves - `LingTower::encode`'s IMG1/SVE1 pair and the M-RoPE delta's ride across chunks -
are what this checks on the card.

## Known gaps (not done / not proven)

- Nothing here has run on a card. The encode/splice and the delta's ride across chunks are unproven
  off the CPU.
- A full request through `Service.prepare()` (the IMG1 blob and its starts) is the card test's ground;
  `serve/test_ling_pictures.py` pins the facts and the swap offline.
- Ling on the host reads pictures, not videos - a video request is refused before the family's step
  (`serve/server.py`).
- Drafts (MTP) are still refused by name - unit 4.