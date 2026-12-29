"""serve/families/hy4_pictures.py - Hy4-flash's pictures on the model host.

The tower is the pack's own, in the host (models/hy4/hy4_tower.cpp over the engine's src/hy4 vision tower); it
reads the pixels at the size the server wrote.  The resize, the span (start of image, the rows, end of image) and
the token ids are serve/hy4_vision.py's, the same ones saguaro-hy4 is served with.  Hy4's template writes each
picture's start, a single pad and end (<｜hy_image▁start｜><｜hy_image▁pad｜><｜hy_image▁end｜>), and expand_ids widens
the pad into the picture's rows - the one source, hy4_vision.expand_ids, that saguaro-hy4's own path uses too.
CPU only."""
from __future__ import annotations

from serve import hy4_vision

GEOMETRY = hy4_vision.Geometry()


def prepare_pictures(svc, images: list) -> list[hy4_vision.Picture]:
    from serve.server import Vision   # (lazy: serve/server.py imports this module)
    pics = []
    for src in images:
        try:
            data = Vision.load(src)
        except ValueError:
            raise
        except Exception as e:   # noqa: BLE001 - whatever the loader raises for a source it cannot read
            raise ValueError(f"the picture could not be read ({e})") from None
        pics.append(hy4_vision.prepare(data, GEOMETRY))
    return pics


def expand_ids(svc, ids: list[int], pics: list, vframes: list = ()) -> tuple[list[int], list[int]]:
    """Each image pad token of the rendered prompt -> its picture's span; and where each picture's rows start.
    Hy4's template already wrote the start and end around the pad, so the widening is hy4_vision.expand_ids'
    (the pad between start and end becomes the picture's image tokens); Hy4 reads no videos, so vframes is empty."""
    return hy4_vision.expand_ids(ids, pics, GEOMETRY)
