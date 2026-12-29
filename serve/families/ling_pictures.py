"""serve/families/ling_pictures.py - Ling-3.2-air's picture facts (ling-pictures-144 unit 5).

Ling's tower is IN the model host (models/ling/ling_vision_host.hpp's LingTower, the BailingMM2 encoder of
src/ling/ling_vision.cu behind the runtime's vision::Tower seat): a picture request is the wire's bgeni with the
IMG1 blob's path, the host encodes it and splices the rows into the read.  The server's part is the policy around
it - and these are the family's numbers, the same ones src/ling/ling_vision.hpp's VisionGeo carries as its
defaults (a published mmproj's clip.vision.* keys override them with the same figures) and the resize
src/ling/ling_main.cu:405's own reader applies.

The split of work, and why it differs from NemoChonk's (serve/families/nemochonk.py):
  * the server decodes, resizes and writes the IMG1 blob (serve/img1.py) with each picture's `start` - the
    position of the first image token of its span in the prompt's ids.  The resize is serve/preprocess.py's base
    smart_resize over the family's factor and pixel bounds, BICUBIC - Ling's own rule (the snippet
    src/ling/ling_main.cu:405-416 runs the same arithmetic);
  * the tower reads the pixels AT THE SIZE THE SERVER WROTE and does NOT resize them again - its grid is the
    picture's sides divided by the factor (src/ling/ling_vision.cu:441) - so the server's resize is the whole of
    it, and LingPreprocessor is the base's decode + resize with no override.  (NemoChonk's tower owns the resize
    and the server only pre-scales what the tower cannot read; Ling's is the reverse.)  The resized sides are
    multiples of the factor, so the tower's grid divides them exactly and the span and the rows match by
    construction;
  * the template's <|image_pad|> marker becomes the picture's image tokens - one per row the tower's answer will
    carry (expand_ids());  the <|vision_start|> / <|vision_end|> around it are the template's own and stay single
    tokens (the old program splices the bare image token into the run the same way, src/ling/ling_main.cu:3031).

The tower owns the normalisation: its patch_pack_kernel applies the VisionGeo's mean/std inside itself
(src/ling/ling_vision.cu:532), so the server never touches pixel values and the constants are here as ARCH 9 asks.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

from serve.preprocess import Family, Picture, Preprocessor, smart_resize

# The tower's facts (src/ling/ling_vision.hpp:24-37's VisionGeo defaults; a published mmproj's clip.vision.* keys
# carry the same numbers): patch 16, merge 2 (the factor 32), the pixel bounds 4096 / 4194304 (a side to 2048),
# and the CLIP normalisation the tower applies inside itself.
PATCH = 16
MERGE = 2
MIN_PIXELS = 4096
MAX_PIXELS = 4194304
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)

IMAGE_MARK = "<|image_pad|>"   # the template's media placeholder (tools/ling/chat_template.jinja:40)

FAMILY = Family(name="ling", patch=PATCH, merge=MERGE, resample="BICUBIC", padding="none",
                mean=MEAN, std=STD, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)


def tower_cell() -> int:
    """The pixel side of one image token on the tower's grid: patch x merge (the 32)."""
    return PATCH * MERGE


def rows_of(width: int, height: int) -> int:
    """The image tokens a picture of these sides carries after the server's resize: smart_resize to the family's
    factor and bounds, then (h / factor) * (w / factor) - Ling's rule, no newline row (the tower's own tokens(),
    src/ling/ling_vision.hpp:42).  A picture the resize cannot place (an aspect past 200:1) raises."""
    hb, wb = smart_resize(height, width, FAMILY)
    return (hb // (PATCH * MERGE)) * (wb // (PATCH * MERGE))


class LingPreprocessor(Preprocessor):
    """The Ling family (the BailingMM2 tower): the server's step is the decode and the resize - the tower reads the
    pixels at the size they are written (it does not resize), so the base's prepare() is the whole of it.  The
    Picture `prepare` returns carries the `n` the tower's answer will: the resized sides are multiples of the
    factor, the tower's grid divides them exactly, and the span and the rows match by construction."""

    family = FAMILY


def expand_ids(svc, ids: list[int], pics: list[Picture],
               vframes: list[list[Picture]] = ()) -> tuple[list[int], list[int]]:
    """The template's <|image_pad|> markers -> each picture's image tokens.  -> (ids, starts): the prompt with every
    marker's single token replaced by the picture's span, and each picture's `start` - the position of the
    first image token of its span (IMG1's record; the host splices the tower's rows there).

    (`vframes` keeps the two families' calls uniform - the shared step calls it one way: Ling's model host reads
    pictures, not videos, and serve/server.py's branch refuses a video before it gets here, so it is always
    empty.)

    The marker is the vocabulary's image token (157157): the template writes <|vision_start|><|image_pad|>
    <|vision_end|> and the pack's tokenizer names <|image_pad|> special (encode(parse_special=True) answers one
    token);  the <|vision_start|> / <|vision_end|> around it stay single tokens.  A tokenizer that does not name
    the marker cannot place the rows, and the request is refused by name (never silently dropped - CTX-8).
    Markers the prompt does not carry, or more markers than pictures: "the prompt and its images do not
    match"."""
    mark_ids = svc.tok.encode(IMAGE_MARK, parse_special=True)
    if len(mark_ids) != 1:
        raise ValueError("the pack's tokenizer does not name the template's picture marker (" + IMAGE_MARK +
                         ") as one token, so the pictures' rows cannot be placed")
    mark = mark_ids[0]
    out: list[int] = []
    starts: list[int] = []
    k = 0
    for t in ids:
        if t == mark:
            if k >= len(pics):
                # (a marker the request carries no picture for: refused, never sent as an unplaced image token)
                raise ValueError("the prompt and its images do not match")
            n = pics[k].n
            if n <= 0:
                raise ValueError(f"a picture carries no image tokens ({pics[k].width} x {pics[k].height})")
            starts.append(len(out))
            out.extend([mark] * n)
            k += 1
        else:
            out.append(t)
    if k != len(pics):
        raise ValueError("the prompt and its images do not match")
    return out, starts


def prepare_pictures(svc, images: list) -> list[Picture]:
    """The request's picture sources (a data: URL, an http(s) URL or a local path - serve/frontend.py's
    _image_source) -> the prepared pictures (serve/preprocess.py's base over the family's facts).  The
    sources load through the server's own loader (serve/server.py's Vision.load: the body limit, the network
    paths' refusal); a source that cannot be read is a ValueError (the 400's wording, as the readers'
    refusals)."""
    from serve.server import Vision   # (lazy: serve/server.py imports this module)
    prep = LingPreprocessor()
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