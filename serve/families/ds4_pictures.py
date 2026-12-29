"""serve/families/ds4_pictures.py - DeepSeek-V4.1's pictures on the model host (ds4-pictures-144).

The family's tower is the engine's own (src/ds4's vision tower, Model::encode_image), behind the model host's
vision::Tower seat (models/ds4/ds4_tower.hpp) - as Inkling 2's external reader (serve/families/ik2_vision.py)
and Glimmer's (serve/families/glimmer.py) are.  A picture request is the wire's bgeni with the IMG1 blob's path
(serve/img1.py); the host's picture step encodes it with the tower and splices the rows into the read
(runtime/sched's HostLoop); the server's part is the policy around it - and this module is the family's facts and
the resize, over serve/ds4_vision.py's (the legacy path's) picture code, so both paths size a picture the same
way: the grid is the engine's - 14 x 14 patches merged 3 x 3 by the aligner, at most max_tokens prompt tokens -
and the marker the template writes for a picture is its image token (<｜deepseek_image｜>, 129264, the engine's
own picture intake's token, pinned against the pack's tokenizer by serve/test_ds4_vision.py) repeated once per
position the tower's answer will carry.

The span (serve/ds4_vision.py's rule): [IMAGE_START] + ([IMAGE] * n_w + [IMAGE_NEW_LINE]) * n_h + [IMAGE_END],
every position of which carries the image token - n_h * (n_w + 1) + 2 tokens.  The server sizes every picture to
that grid before the blob is written - the seat's contract (include/saguaro/model/model.hpp: the server scales
every picture to the tower's maximum input before encoding, so this is also the worst case the loan is sized
against) - and the span the template carries is what the tower's answer carries by construction.  A picture over
IMG1's bounds (serve/img1.py's sides and pixels, the same figures the tower's IMG1 reader bounds) is refused by
the blob's own check, by name, before anything is sent.

Videos: the family reads pictures, not videos (serve/server.py's model-host branch refuses one before it gets
here; expand_ids keeps the vframes argument only to keep the families' calls uniform).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

from serve import ds4_vision

# the picture the server's IMG1 blob carries and the host splices: ds4_vision's (rgb, width, height, n_h, n_w,
# and its .tokens the span's length) - the legacy path's Picture, so both paths size a picture the same way.
Picture = ds4_vision.Picture

# the marker the template writes for a picture (serve/ds4_vision.py's): one image token, repeated per position
# the tower's answer carries.  Kept here for the test's sake; the id itself is the geometry's image_token.
PLACEHOLDER = ds4_vision.PLACEHOLDER


def geometry(svc) -> ds4_vision.Geometry:
    """The engine's vision facts (its INFO vision=ds4 vision_patch=... vision_merge=... image_token=...), or the
    family's defaults where the host's announcement carries none - the host names no vision geometry in its info,
    and ds4's grid is the standard one ds4_vision.Geometry defaults to (14 x 14 patches, merged 3 x 3, image
    token 129264).  Read the same way the legacy path reads it (serve/server.py's ds4_vision.Geometry.from_info)."""
    info = getattr(getattr(svc, "engine", None), "info", None)
    return ds4_vision.Geometry.from_info(info if isinstance(info, dict) else {})


def prepare_pictures(svc, images: list) -> list[Picture]:
    """The request's picture sources (a data: URL, an http(s) URL or a local path - serve/frontend.py's
    _image_source) -> the resized pictures the tower reads (the family's grid: serve/ds4_vision.prepare - aspect
    kept, gray padding, at most max_tokens prompt tokens).  The sources load through the server's own loader
    (serve/server.py's Vision.load: the body limit, the network paths' refusal); a source that cannot be read is
    a ValueError (the 400's wording, as the readers' refusals)."""
    from serve.server import Vision   # (lazy: serve/server.py imports this module)
    g = geometry(svc)
    pics: list[Picture] = []
    for src in images:
        try:
            data = Vision.load(src)
        except ValueError:
            raise
        except Exception as e:   # noqa: BLE001 - whatever the loader raises for a source it cannot read
            raise ValueError(f"the picture could not be read ({e})") from None
        pics.append(ds4_vision.prepare(data, g))
    return pics


def expand_ids(svc, ids: list[int], pics: list[Picture],
               vframes: list[list[Picture]] = ()) -> tuple[list[int], list[int]]:
    """Each image token the template wrote for a picture -> that picture's span (every position an image token);
    -> (ids, starts): the prompt with every placeholder replaced by its picture's span, and each picture's
    `start` - the position of the first image token of its span (IMG1's record; the host splices the tower's
    rows there).  A placeholder the request carries no picture for, or more pictures than placeholders: the
    legacy path's wording ("the prompt and its images do not match", serve/ds4_vision.py's Vision.expand).

    (`vframes` keeps the families' calls uniform - the shared step calls it one way: DeepSeek reads pictures, not
    videos, and serve/server.py's model-host branch refuses a video before it gets here.)"""
    tok = geometry(svc).image_token
    out: list[int] = []
    starts: list[int] = []
    k = 0
    for t in ids:
        if t == tok:
            if k >= len(pics):
                raise ValueError("the prompt and its images do not match")
            n = pics[k].tokens
            if n <= 0:
                raise ValueError(f"a picture carries no image tokens ({pics[k].width} x {pics[k].height})")
            starts.append(len(out))
            out += [tok] * n
            k += 1
        else:
            out.append(t)
    if k != len(pics):
        raise ValueError("the prompt and its images do not match")
    return out, starts
