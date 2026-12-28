"""serve/families/ik2_vision.py - Inkling 2's picture facts (ik2-pictures-144).

The family's tower is the external reader vision-glm (tools/vision/maya_vision.cpp over llama.cpp's mtmd with
tools/vision/inkling2v_patch.py's inkling2v projector), behind the model host's vision::Tower seat (models/ik2/
ik2_tower.hpp) - as QFN's reader (serve/qfn_host.py) and Glimmer's (serve/families/glimmer.py) are.  A picture
request is the wire's bgeni with the IMG1 blob's path (serve/img1.py), the host's picture step encodes it with
the tower and splices the rows into the read (runtime/sched's HostLoop); the server's part is the policy around
it - and these are the family's numbers, read from the mmproj file itself: the geometry lives there (the keys
tools/vision/inkling2v_patch.py reads - clip.vision.patch_size, clip.vision.spatial_merge_size with
clip.projector.scale_factor behind it for Inkling 2 Small's file, clip.vision.image_max_pixels), and the token
cap is the projector's own (set_limit_image_tokens(1, 4096), inkling2v_patch.py:91).

The tower's preprocessor (inkling2v_patch.py's mtmd_image_preprocessor_inkling2v): pad bottom-right to a
multiple of patch x merge, resize (aspect kept) only above image_max_pixels; the token rule is the grid's -
x_patch * y_patch (the STEP3VL case the patch extends, inkling2v_patch.py:210-216).  The server sizes every
picture to that grid and budget before the blob is written - the seat's contract (model.hpp:485: "The server
scales every picture to the tower's maximum input before encoding, so this is also the worst case the loan
above is sized against") - so the tower's rules are a no-op on what it receives and the span the template
carries is what the tower's answer will carry by construction:

  * a picture inside the budget passes through as decoded; the tower pads it bottom-right to the grid and its
    answer carries ceil(w / factor) * ceil(h / factor) tokens - the span computed here (the same pixels the
    legacy path's tower padded, serve/server.py's Vision);
  * a picture over the budget (the tower's image_max_pixels, or the token cap / IMG1's pixel bound on the
    server's side of it) is scaled first - vision_scale.scaled_size's walk-down on the grid, NemoChonk's
    pattern (serve/families/nemochonk.py) - and the tower then takes it at the target's sides without resizing
    it again, so the span is (w / factor) * (h / factor) exactly.  (The tower's own resize - calc_size_
    preserved_ratio at the processor's algorithm - is not transcribed here: a picture the server has already
    sized never reaches it, and one it would have resized is scaled by the server instead.  The pixels of an
    over-budget picture are the server's resample's, not the tower's - a known difference from the legacy
    path's, bounded to pictures the loan is sized against.)

The marker: the template writes <|content_image|><|unused_200054|><|end_message|> (tools/ik2/chat_template.
jinja:87) - a picture's span is its image token <|unused_200054|> (200054, the engine's own picture intake's
token, src/ik2/ik2_host.hpp's kImageToken), repeated once per row the tower's answer will carry.  Only the
placeholder the start marker names is a picture's (the legacy path's rule, serve/server.py:7244-7251): the
same text inside a message stays plain text.  Videos: the family reads pictures, not videos (serve/server.py's
model-host branch refuses one before it gets here).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import sys
from pathlib import Path

from serve import img1, vision_scale
from serve.preprocess import Family, Picture, Preprocessor

# the template's markers (tools/ik2/chat_template.jinja:87; serve/server.py:7160's legacy pair)
IMAGE_MARK = "<|unused_200054|>"
IMAGE_START = "<|content_image|>"

# the projector's own token cap (tools/vision/inkling2v_patch.py:91's set_limit_image_tokens(1, 4096)); the
# family's declaration carries the same figure (models/ik2/ik2_spec.hpp's kPictureTokens) - the seat's
# tokens_per_picture, the worst case the loan is sized against.
MAX_TOKENS = 4096

# the mmproj's geometry per path (read once; the file does not change under a running server)
_geometry: dict = {}


def geometry(mmproj) -> tuple[int, int, int]:
    """(patch, merge, max_pixels) from the mmproj's own header - the keys the reader's projector reads
    (clip.vision.patch_size; clip.vision.spatial_merge_size, clip.projector.scale_factor behind it for Inkling
    2 Small's file; clip.vision.image_max_pixels, 0 when the file names none - the tower then never resizes,
    and the server's budget is the token cap and IMG1's bound alone).  ValueError names what is missing: a
    file the reader could not load either (the tower refuses it at its start - ik2_tower.cpp's READY)."""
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
        if not isinstance(merge, int) or merge <= 0:
            merge = md.get("clip.projector.scale_factor")
        max_pixels = md.get("clip.vision.image_max_pixels") or md.get("clip.image_max_pixels") or 0
    except Exception as e:   # noqa: BLE001 - a header it cannot read is the reader's refusal too
        raise ValueError(f"the picture geometry could not be read from {mmproj} ({e})") from None
    if not isinstance(patch, int) or patch <= 0:
        raise ValueError(f"{mmproj} names no picture patch size (clip.vision.patch_size): the tower's geometry "
                         "is unknown, so a picture's span cannot be placed")
    if not isinstance(merge, int) or merge <= 0:
        raise ValueError(f"{mmproj} names no picture merge factor (clip.vision.spatial_merge_size / "
                         "clip.projector.scale_factor)")
    if not isinstance(max_pixels, int) or max_pixels < 0:
        max_pixels = 0
    out = (patch, merge, max_pixels)
    _geometry[key] = out
    return out


def budget(patch: int, merge: int, max_pixels: int) -> int:
    """The pixel budget a picture is sized within: the tower's image_max_pixels when it names one, the token
    cap on the grid (MAX_TOKENS tokens of factor^2 pixels each), and IMG1's pixel bound - the smallest.  A
    picture inside it passes through; one over it is scaled to it (the module's note)."""
    factor = patch * merge
    return min(max_pixels if max_pixels > 0 else 1 << 62, MAX_TOKENS * factor * factor, img1.MAX_PIXELS)


def span(width: int, height: int, patch: int, merge: int, max_pixels: int) -> tuple[int, int, int]:
    """-> (width, height, n): the picture's sides after the server's sizing and the tokens its span carries -
    the tower's answer's rows by construction (the module's note).  Sides the tower pads to the grid carry
    ceil(w / factor) * ceil(h / factor) tokens; sides already on the grid (scaled here) carry the exact
    product."""
    factor = patch * merge
    cap = budget(patch, merge, max_pixels)
    if cap < factor * factor:
        raise ValueError(f"the tower's picture budget ({cap} pixels) is below one grid cell "
                         f"({factor} x {factor}): no picture fits it")
    aw = -(-width // factor) * factor   # CLIP_ALIGN: up to the next multiple (inkling2v_patch.py:275)
    ah = -(-height // factor) * factor
    if aw * ah <= cap:
        return width, height, (aw // factor) * (ah // factor)
    tw, th = vision_scale.scaled_size(width, height, cap, grid=factor)
    if tw % factor or th % factor or tw * th > cap:   # (scaled_size's give-up path: an absurd budget)
        raise ValueError(f"a picture of {width} x {height} has no target the tower's grid fits within "
                         f"{cap} pixels")
    return tw, th, (tw // factor) * (th // factor)


class Ik2Preprocessor(Preprocessor):
    """The Inkling 2 family (the inkling2v projector, vision-glm): the server's step is the decode and the
    sizing to the tower's grid and budget (span() above); the tower owns the padding, the normalisation (0.5 /
    0.5, processor_config.json of Mini and Small alike - inkling2v_patch.py:79-88) and the encode.  `prepare`
    returns the Picture whose `n` is what the tower's answer will carry - the span and the rows match by
    construction.  The family's facts are per mmproj (the geometry lives in the file, not in a constant), so
    `family` is set at the instance: the base's numbers are the mmproj's own."""

    def __init__(self, mmproj):
        self.mmproj = str(mmproj)
        self.patch, self.merge, self.max_pixels = geometry(self.mmproj)
        self.family = Family(name="inkling2", patch=self.patch, merge=self.merge, resample=None,
                             padding="none", mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                             max_pixels=self.max_pixels or None)

    def prepare(self, data: bytes) -> Picture:
        im = self.decode(data)
        w, h, n = span(im.width, im.height, self.patch, self.merge, self.max_pixels)
        if (w, h) != (im.width, im.height):
            try:
                from PIL import Image
            except ImportError:
                raise ValueError("a picture over the tower's maximum needs Pillow "
                                 "(python -m pip install pillow); the rest work without it") from None
            im = im.resize((w, h), Image.LANCZOS)   # (the server's resample - the module's known difference)
        try:
            import numpy as np
        except ImportError:
            raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
        a = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
        assert a.shape == (im.height, im.width, 3), a.shape
        return Picture(a.tobytes(), im.width, im.height, n)


def expand_ids(svc, ids: list[int], pics: list[Picture],
               vframes: list[list[Picture]] = ()) -> tuple[list[int], list[int]]:
    """The template's picture placeholders -> each picture's image tokens.  -> (ids, starts): the prompt with
    every placeholder the start marker names replaced by the picture's span, and each picture's `start` - the
    position of the first image token of its span (IMG1's record; the host splices the tower's rows there).

    The legacy path's rule (serve/server.py:7244-7251): a placeholder is a picture's only where the template
    writes it for one (right after <|content_image|>); the same token inside a message stays plain text (its
    literal spelling), or it took an image's place and the counts no longer matched.  A placeholder the request
    carries no picture for, or more pictures than placeholders: the legacy wording ("the prompt and its images
    do not match").

    (`vframes` keeps the two families' calls uniform - the shared step calls it one way: Inkling 2 reads
    pictures, not videos, and serve/server.py's model-host branch refuses a video before it gets here.)"""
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
        raise ValueError("the model host's config names no mmproj file for Inkling 2's pictures "
                         "(a \"vision\" entry in the config: the encoder and the model's mmproj file)")
    prep = Ik2Preprocessor(mmproj)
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