"""serve/families/glm_pictures.py - GLM-5.3-Flash's picture facts (glm-host-pictures-server-144 item 1).

The family's tower is the external reader vision-glm (tools/vision/maya_vision.cpp over llama.cpp's mtmd with
the glm5next projector - GLM-4V's shape, tools/vision/glm5next_patch.py), behind the model host's vision::Tower
seat (models/glm/glm_tower.hpp's GlmTower over the config's mmproj) - as Inkling 2's reader is
(serve/families/ik2_vision.py), the same external program.  A picture request is the wire's bgeni with the
IMG1 blob's path (serve/img1.py), the host's picture step encodes it with the tower and splices the rows into
the read; the server's part is the policy around it - and these are the family's facts, read from the mmproj
file itself: the geometry lives there (the keys tools/vision/glm5next_patch.py's hparams reads -
clip.vision.patch_size, clip.vision.spatial_merge_size, clip.vision.image_min_tokens with the patch's own
default 16, clip.vision.image_mean / clip.vision.image_std as tools/vision/glm5next_mmproj.py writes them),
and the token cap is the tower's own (models/glm/glm_pictures.hpp:38's kVisionTokensDefault - the host's
GlmTower passes it as --max-tokens, glm_tower.cpp:137, from its vision tuning).

The split of work, and why: the tower owns the encode and the normalisation; the server owns the decode and
the sizing.  The seat's contract (model.hpp:485, quoted in ik2_vision.py's note): "The server scales every
picture to the tower's maximum input before encoding, so this is also the worst case the loan above is sized
against" - so the server sizes every picture to the tower's grid and budget before the blob is written, and
the tower's own preprocessing is a no-op on what it receives:

  * the sides go to multiples of patch x merge (the 28) and the pixels into the tower's token bounds -
    serve/preprocess.py's smart_resize, the HF rule the family's own processor uses (Glm5NextImageProcessor,
    tools/vision/glm5next_ref.py:32's "448 = 16 x 28: no resize") - with Pillow's BICUBIC, the tower's own
    resize algorithm (glm5next_patch.py's RESIZE_ALGO_BICUBIC);
  * a picture the server has sized is on the grid and inside [image_min_tokens, MAX_TOKENS] tokens, so the
    tower's resize, its minimum's upscale and its maximum's downscale all leave it alone, and the span -
    (height / 28) * (width / 28) - is the tower's answer's rows by construction.

The pixels of a picture the tower would have resized are the server's resample's, not the tower's - a known
difference from the legacy path's, bounded the same way Inkling 2's is (ik2_vision.py's module note): both
resamples are bicubic and the targets agree, so the difference is the resampler's, not the grid's.

The known gap: the host's tower cap is tunable (the config's "max_tokens" setting, then
SAGUARO_GLM_VISION_MAX_TOKENS, then the 4096 default - glm_pictures.hpp:77's vision_tuning_of), and GlmPort
does not forward the knob yet (serve/families/glm.py), so the server sizes against the default.  Raising the
tower's cap only makes the server's sizing the smaller of the two (the spans still match); lowering it below
this module's budget would leave the tower resizing pictures the server believes it need not - a follow-up
for whatever job forwards the knob.

The marker: the template writes <|begin_of_image|><|image|><|end_of_image|> (serve/glm5_chat_template.
jinja:51; the legacy path's pair, serve/server.py:7164-7166) - a picture's span is its placeholder token
<|image|>, repeated once per row the tower's answer will carry, between the template's own start and end
markers (the legacy path's rule, serve/server.py:7253-7261).  Only the placeholder the start marker names is
a picture's: the same text inside a message stays plain text.  Videos: the family reads pictures, not videos
(serve/server.py's model-host branch refuses one before it gets here, :7090-7091).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from serve import img1
from serve.preprocess import Family, Picture, Preprocessor

# the template's markers (serve/glm5_chat_template.jinja:51; serve/server.py:7164-7166's legacy pair)
IMAGE_MARK = "<|image|>"
IMAGE_START = "<|begin_of_image|>"

# the tower's image-token cap: the host's GlmTower passes --max-tokens from its vision tuning, whose default is
# this figure (models/glm/glm_pictures.hpp:38's kVisionTokensDefault, glm_tower.cpp:137).  The mmproj's own
# clip.vision.image_max_tokens is the reader's fallback when no --max-tokens is given (maya_vision.cpp:166) -
# the tower always gives one, so the cap the server sizes against is this, not the file's.
MAX_TOKENS = 4096

# the reader's own default for the minimum (glm5next_patch.py's "int min_tok = 16"), when the mmproj names none
MIN_TOKENS_DEFAULT = 16

# the geometry per path (read once; the file does not change under a running server)
_geometry: dict = {}


@dataclass(frozen=True)
class Geometry:
    """The mmproj's picture facts: the patch grid, the processor's token bounds and the normalisation constants
    (the tower applies mean/std inside itself; the data is here as ARCH 9 asks)."""

    patch: int
    merge: int
    min_tokens: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @property
    def factor(self) -> int:
        """The resized sides' multiple: patch x merge (the 28)."""
        return self.patch * self.merge

    @property
    def min_pixels(self) -> int:
        """The processor's smallest picture: its minimum tokens on the grid."""
        return self.min_tokens * self.factor * self.factor

    @property
    def max_pixels(self) -> int:
        """The tower's maximum input as a pixel budget: its token cap on the grid, and IMG1's bound - the
        smallest (the seat's contract sizes the loan against it)."""
        return min(MAX_TOKENS * self.factor * self.factor, img1.MAX_PIXELS)


def geometry(mmproj) -> Geometry:
    """The mmproj's own header's picture facts - the keys the reader's projector reads (glm5next_patch.py's
    hparams: clip.vision.patch_size; clip.vision.spatial_merge_size; clip.vision.image_min_tokens, the patch's
    own default 16 when the file names none; clip.vision.image_mean / clip.vision.image_std).  ValueError names
    what is missing: a file the reader could not load either (the tower refuses it at its start - the READY
    line's shape, glm_tower.cpp)."""
    key = str(mmproj)
    if key in _geometry:
        return _geometry[key]
    try:
        tools = str(Path(__file__).resolve().parents[2] / "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        from gguf_reader import GGUFFile
        md = GGUFFile(Path(key)).metadata
        patch = md.get("clip.vision.patch_size")
        merge = md.get("clip.vision.spatial_merge_size")
        min_tokens = md.get("clip.vision.image_min_tokens")
        mean, std = md.get("clip.vision.image_mean"), md.get("clip.vision.image_std")
    except Exception as e:   # noqa: BLE001 - a header it cannot read is the reader's refusal too
        raise ValueError(f"the picture geometry could not be read from {mmproj} ({e})") from None
    if not isinstance(patch, int) or patch <= 0:
        raise ValueError(f"{mmproj} names no picture patch size (clip.vision.patch_size): the tower's geometry "
                         "is unknown, so a picture's span cannot be placed")
    if not isinstance(merge, int) or merge <= 0:
        raise ValueError(f"{mmproj} names no picture merge factor (clip.vision.spatial_merge_size)")
    if not isinstance(min_tokens, int) or min_tokens < 1:
        min_tokens = MIN_TOKENS_DEFAULT
    if not (isinstance(mean, list) and len(mean) == 3 and all(isinstance(v, (int, float)) for v in mean)
            and isinstance(std, list) and len(std) == 3 and all(isinstance(v, (int, float)) for v in std)):
        raise ValueError(f"{mmproj} names no picture normalisation (clip.vision.image_mean / "
                         "clip.vision.image_std): the tower's facts are unknown")
    out = Geometry(patch, merge, min_tokens, tuple(float(v) for v in mean), tuple(float(v) for v in std))
    _geometry[key] = out
    return out


class GlmPreprocessor(Preprocessor):
    """The GLM family (the glm5next projector, vision-glm): the server's step is the decode and the sizing to
    the tower's grid and bounds (`prepare` below); the tower owns the normalisation and the encode.  The family
    `prepare` returns carries an `n` that is what the tower's answer will carry - the span and the rows match
    by construction (the module's note).  The facts are per mmproj (the geometry lives in the file, not in a
    constant), so `family` is set at the instance."""

    def __init__(self, mmproj):
        self.mmproj = str(mmproj)
        g = geometry(self.mmproj)
        self.geometry = g
        self.family = Family(name="glm", patch=g.patch, merge=g.merge, resample="BICUBIC", padding="none",
                             mean=g.mean, std=g.std, min_pixels=g.min_pixels, max_pixels=g.max_pixels)

    def prepare(self, data: bytes) -> Picture:
        pic = super().prepare(data)
        if max(pic.width, pic.height) > img1.MAX_SIDE:
            # (a panorama inside the pixel budget can still carry a side past the blob's bound: IMG1 cannot
            #  carry one and the tower never sees it - refused by name, as the readers' refusals)
            raise ValueError(f"a picture of {pic.width} x {pic.height} has a side past the picture blob's bound "
                             f"({img1.MAX_SIDE} pixels), so no reader can take it: send the picture with sides "
                             "at most that long")
        return pic


def expand_ids(svc, ids: list[int], pics: list[Picture],
               vframes: list[list[Picture]] = ()) -> tuple[list[int], list[int]]:
    """The template's picture placeholders -> each picture's image tokens.  -> (ids, starts): the prompt with
    every placeholder the start marker names replaced by the picture's span, and each picture's `start` - the
    position of the first image token of its span (IMG1's record; the host splices the tower's rows there).

    The legacy path's rule (serve/server.py:7253-7261): a placeholder is a picture's only where the template
    writes it for one (right after <|begin_of_image|>); the same token inside a message stays plain text (its
    literal spelling), or it took an image's place and the counts no longer matched.  A placeholder the request
    carries no picture for, or more pictures than placeholders: the legacy wording ("the prompt and its images
    do not match").

    (`vframes` keeps the two families' calls uniform - the shared step calls it one way: GLM reads pictures,
    not videos, and serve/server.py's model-host branch refuses a video before it gets here.)"""
    pad_ids = svc.tok.encode(IMAGE_MARK, parse_special=True)
    start_ids = svc.tok.encode(IMAGE_START, parse_special=True)
    if len(pad_ids) != 1 or len(start_ids) != 1:
        raise ValueError("the pack's tokenizer does not name the template's picture markers (" + IMAGE_MARK + " / " +
                         IMAGE_START + ") as one token each, so the pictures' rows cannot be placed")
    pad, start = pad_ids[0], start_ids[0]
    literal = svc.tok.encode(IMAGE_MARK, parse_special=False)
    out: list[int] = []
    starts: list[int] = []
    k = 0
    for j, t in enumerate(ids):
        if t == pad and j > 0 and ids[j - 1] == start and k < len(pics):
            n = pics[k].n
            if n <= 0:
                raise ValueError(f"a picture carries no image tokens ({pics[k].width} x {pics[k].height})")
            starts.append(len(out))
            out.extend([pad] * n)
            k += 1
        elif t == pad:
            out.extend(literal)
        else:
            out.append(t)
    if k != len(pics):
        raise ValueError("the prompt and its images do not match")
    return out, starts


def prepare_pictures(svc, images: list) -> list[Picture]:
    """The request's picture sources (a data: URL, an http(s) URL or a local path - serve/frontend.py's
    _image_source) -> the prepared pictures (the module's note over the family's facts).  The sources load
    through the server's own loader (serve/server.py's Vision.load: the body limit, the network paths'
    refusal); a source that cannot be read is a ValueError (the 400's wording, as the readers' refusals)."""
    from serve.server import Vision   # (lazy: serve/server.py imports this module)
    mmproj = getattr(getattr(svc, "engine", None), "mmproj", "")
    if not mmproj:
        raise ValueError("the model host's config names no mmproj file for GLM's pictures "
                         "(a \"vision\" entry in the config: the encoder and the model's mmproj file)")
    prep = GlmPreprocessor(mmproj)
    pics = []
    for src in images:
        try:
            data = Vision.load(src)
        except ValueError:
            raise
        except Exception as e:   # noqa: BLE001 - whatever the loader raises for a source it cannot read
            raise ValueError(f"the picture could not be read ({e})") from None
        pics.append(prep.prepare(data))
    return pics