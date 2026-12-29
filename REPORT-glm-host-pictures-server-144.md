# REPORT-glm-host-pictures-server-144: GLM's picture step in the server

Three commits on saguaro/q1-glm-host-pictures-server-144 (base saguaro/q1-int-144), CPU only - no card, no
engine, no model start.

## What changed

1. `serve/families/glm_pictures.py` (new) - GLM-5.3-Flash's picture facts, the shape
   serve/families/ik2_vision.py has (the same external reader, vision-glm over the config's mmproj, behind the
   host's seat - models/glm/glm_tower.hpp's GlmTower):
   - the marker: the template's `<|begin_of_image|><|image|><|end_of_image|>` (serve/glm5_chat_template.
     jinja:51; the legacy path's pair, serve/server.py:7187-7189). The span is the template's start/end kept
     as written and the `<|image|>` placeholder repeated once per row the tower's answer will carry (the
     legacy rule, serve/server.py:7277-7286); a placeholder outside its start marker stays plain text.
   - the geometry: read from the mmproj's own header (clip.vision.patch_size 14, clip.vision.
     spatial_merge_size 2, clip.vision.image_min_tokens with the patch's own default 16, clip.vision.image_
     mean / image_std) - the keys tools/vision/glm5next_patch.py's hparams reads.
   - the resize: the server's. The seat's contract (model.hpp:485) has the server scale every picture to the
     tower's maximum input before encoding, so the tower's preprocessing is a no-op on what it receives:
     smart_resize (serve/preprocess.py) to multiples of patch x merge (the 28) within the tower's token
     bounds - the processor's minimum 16 and the tower's 4,096 cap (models/glm/glm_pictures.hpp:38's
     kVisionTokensDefault, which GlmTower passes as --max-tokens, glm_tower.cpp:137; the mmproj's own
     image_max_tokens is the reader's fallback when none is given, which the tower always gives) - with
     Pillow's BICUBIC, the tower's own resize algorithm (glm5next_patch.py's RESIZE_ALGO_BICUBIC). The span
     (h/28) x (w/28) is the tower's rows by construction.
   - a picture whose sides pass IMG1's bound (8192) is refused by name (a panorama inside the pixel budget
     can still carry one).
   - videos: refused by name upstream - serve/server.py's model-host branch refuses one for a non-Glimmer
     family before the step (:7105-7106), as for the others.
2. `serve/server.py` - the chain (the `prep = (qwen4 if ... else nemochonk)` at the host-pictures-141 step 2
   comment) becomes `FAMILY_PICTURES`, a table by the engine's family name: qfn -> qwen4, ling ->
   ling_pictures, mm3 -> mm3_pictures, glm -> glm_pictures, ik2 -> ik2_vision, nemochonk -> nemochonk,
   glimmer -> glimmer. A Glimmer template keeps its own step (its videos ride glimmer.prepare_videos); an
   engine that names no family at all keeps NemoChonk's, as before (the tests' MockEngines). A family that
   is not in the table is refused with its own name ("... has no picture module for its family (ds4) ..."),
   never served by another family's module - the MiniMax-M3.1 fall-through this plan's header describes.
   DeepSeek (ds4-pictures-144) and Hy4 (hy4-pictures-144) are other agents' jobs: the table's comment names
   the place their entries go, nothing more.
3. `serve/test_glm_pictures.py` (new) - the tests the plan's item 3 names, in serve/test_mm3_pictures.py /
   serve/test_ik2_pictures.py's shape: picture -> blob -> ids and starts (through Service.prepare's
   model-host branch, the pack's own GLM template, a minimal GGUF mmproj written by the test), wrong marker
   counts (more pictures than placeholders, a picture with none left, a stray placeholder kept as text, a
   tokenizer that does not name the markers), a family without a module (ds4, hy4 - refused with their own
   name), plus the geometry's readings, the sizing's arithmetic (the grid, the minimum's upscale, the cap's
   downscale, the side bound) and the family facts.

No switch: this is the fix's shape the plan names (the mm3 precedent, 9e1ffe6478) - a family that fell
through to NemoChonk's module and had every picture refused now takes its own step, and ds4/hy4's fall-through
becomes a refusal by name (the plan's item 2, asked for). No new SAGUARO_* setting is read (the env ban's
check is untouched); no C++ changed.

## Files

- serve/families/glm_pictures.py (new, 226 lines)
- serve/server.py (import line, FAMILY_PICTURES table, the prep choice in Service.prepare)
- serve/test_glm_pictures.py (new, 312 lines)

## Tests run (CPU only, /opt/llm/saguaro/.venv/bin/python, one at a time)

- `python -m unittest serve.test_glm_pictures` - 17 tests, OK
- `python -m unittest serve.test_nemochonk_pictures` - 20 tests, OK (the family-less fallback path)
- `python -m unittest serve.test_ik2_pictures` - 16 tests, OK (the chain's ik2 route)
- `python -m unittest serve.test_mm3_pictures` - 1 test, OK
- `python -m unittest serve.test_glimmer_pictures` - 18 tests, OK (the chain's Glimmer route)

## HIP / CUDA

Nothing to compile: the branch changed three Python files, no C++/HIP/CUDA part - no HIP check and no CUDA
build needed (the rule's "files with no HIP part need no HIP check: say so" applies to every file here).

## Card tests (the manager's - a card run must show)

1. A GLM config on the model host (saguaro-model --family glm with the config's mmproj and vision_exe,
   SAGUARO_GLM_HOST=1) answers a picture request: the picture's rows are spliced at the image tokens' places
   and the answer describes the picture - the span and the tower's rows matching is the whole contract, and a
   mismatch ends the request at the host's pic step (host_loop's fail()). One T4 first, then the 9070.
2. An over-budget picture (> 4,096 tokens, e.g. 4000 x 4000) is scaled server-side to 1792 x 1792 and read.
3. A picture under the processor's minimum (e.g. 100 x 100) is upscaled to 112 x 112 (16 tokens) and read.
4. A video request on the GLM host is refused by name ("reads pictures, not videos").
5. A ds4 or hy4 config's picture request is refused with its own family name until ds4-pictures-144 /
   hy4-pictures-144 land.

## Open questions

- The tower's cap is tunable on the host side (the config's "max_tokens" setting, then
  SAGUARO_GLM_VISION_MAX_TOKENS, then the 4096 default - glm_pictures.hpp:77's vision_tuning_of) and
  GlmPort does not forward the knob (serve/families/glm.py), so the server sizes against the 4096 default.
  Raising the tower's cap only makes the server's sizing the smaller of the two (spans still match);
  lowering it below the server's budget would leave the tower resizing pictures the server believes need no
  resize - a follow-up for whatever job forwards the knob (the module's docstring names it).
- The no-op assumption (a picture on the grid inside [min, max] tokens leaves the tower's preprocessing
  alone) is the one Inkling 2's (ik2_vision.py), Glimmer's (glimmer.py's grid_tokens) and Qwen4's
  (qwen4.py) modules make of the same external reader; the glm5next processor shares GLM-4V's shape
  (glm5next_patch.py) and its own test (glm_pic_tower_test) pins the tower, not the server's arithmetic.
  Card test 1 is what proves it for GLM.
- The pixels of a picture the tower would have resized are the server's BICUBIC resample's, not the
  tower's - a known difference from the legacy path's, bounded the same way ik2_vision.py's module note
  bounds its own (both resamples bicubic, both targets the same grid).
- The mmproj's clip.vision.image_max_tokens (8000 in the published files) is deliberately not the server's
  budget: the tower always passes --max-tokens, so the cap in force is the tuning's (4,096 by default).