"""serve/families/mm3_pictures.py - MiniMax-M3.1's pictures on the model host.

The tower is the pack's own, in the host (models/mm3/mm3_tower.cpp); it reads the pixels at the size the server
wrote.  The resize, the span (start of image, the rows, end of image) and the token ids are serve/mm3_vision.py's,
the same ones saguaro-mm3 is served with.  CPU only."""
from __future__ import annotations

from serve import mm3_vision

GEOMETRY = mm3_vision.Geometry()


def prepare_pictures(svc, images: list) -> list[mm3_vision.Picture]:
    from serve.server import Vision   # (lazy: serve/server.py imports this module)
    pics = []
    for src in images:
        try:
            data = Vision.load(src)
        except ValueError:
            raise
        except Exception as e:   # noqa: BLE001 - whatever the loader raises for a source it cannot read
            raise ValueError(f"the picture could not be read ({e})") from None
        pics.append(mm3_vision.prepare(data, GEOMETRY))
    return pics


def expand_ids(svc, ids: list[int], pics: list, vframes: list = ()) -> tuple[list[int], list[int]]:
    """Each image token of the rendered prompt -> its picture's span; and where each picture's rows start."""
    return mm3_vision.expand_ids(ids, pics, GEOMETRY)
