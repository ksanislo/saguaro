"""serve/test_ds4_pictures.py - ds4-pictures-144, the server's half: DeepSeek's picture facts
(serve/families/ds4_pictures.py) - the family's grid and span over serve/ds4_vision.py's picture code, and the
IMG1 blob the host's tower reads.

    python -m unittest serve.test_ds4_pictures

Offline, no GPU, no engine, no tower: the pictures are generated here (Pillow), the blob is read back with
serve/img1.py's own readers (the ones the host's side shares).  The family's numbers - the 14 x 14 grid merged
3 x 3, the image token 129264, the span's rule - are serve/ds4_vision.py's, pinned by serve/test_ds4_vision.py;
the tower's own test is models/ds4/tests/ds4_tower_test.cpp.  These FAIL without the module (the import) and
the translation half fails without serve/families/ds4.py's --vision (serve/test_ds4_host.py).
"""
from __future__ import annotations

import base64
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import ds4_vision as DV  # noqa: E402
from serve import img1  # noqa: E402
from serve.families import ds4_pictures as P  # noqa: E402


def png(width: int, height: int) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(out, format="PNG")
    return out.getvalue()


def data_url(width: int, height: int) -> str:
    return "data:image/png;base64," + base64.b64encode(png(width, height)).decode("ascii")


def fake_svc(info: dict | None = None):
    """A stand-in for the server's Service: the host's announcement (engine.info, engine.family) and nothing
    else - the prep module reads no more of it."""
    return SimpleNamespace(engine=SimpleNamespace(info={} if info is None else info, family="ds4"))


class GeometryTest(unittest.TestCase):
    """geometry()'s reading of the host's announcement."""

    def test_the_defaults_when_the_host_names_none(self):
        # (the host's info carries no vision geometry - host_main.cpp announces the family and the caps alone -
        #  so DeepSeek's standard grid stands: 14 x 14 patches merged 3 x 3, the image token 129264)
        g = P.geometry(fake_svc())
        self.assertEqual((g.patch, g.merge, g.image_token, g.max_tokens), (14, 3, 129264, 1024))

    def test_the_engines_facts_when_they_stand(self):
        g = P.geometry(fake_svc({"vision_patch": 16, "vision_merge": 4, "image_token": 777,
                                 "vision_max_tokens": 512}))
        self.assertEqual((g.patch, g.merge, g.image_token, g.max_tokens), (16, 4, 777, 512))


class SpanTest(unittest.TestCase):
    """expand_ids: each image token the template wrote -> its picture's span (every position an image token),
    and the starts the host splices the tower's rows at."""

    def test_the_spans_and_their_starts(self):
        svc = fake_svc()
        tok = DV.Geometry().image_token
        a = DV.Picture(b"\x01" * (42 * 28 * 3), 42, 28, 1, 1)   # 1 x (1 + 1) + 2 = 4 tokens
        b = DV.Picture(b"\x02" * (84 * 42 * 3), 84, 42, 1, 2)   # 1 x (2 + 1) + 2 = 5 tokens
        self.assertEqual((a.tokens, b.tokens), (4, 5))
        ids, starts = P.expand_ids(svc, [5, tok, 6, tok, 7], [a, b])
        self.assertEqual(starts, [1, 6])
        self.assertEqual(ids, [5] + [tok] * 4 + [6] + [tok] * 5 + [7])

    def test_the_geometrys_token_is_the_marker(self):
        # (the expansion matches the geometry's image token, whatever the announcement named)
        svc = fake_svc({"image_token": 777})
        a = DV.Picture(b"\x01" * (42 * 28 * 3), 42, 28, 1, 1)
        ids, starts = P.expand_ids(svc, [5, 777, 6], [a])
        self.assertEqual(ids, [5] + [777] * a.tokens + [6])
        self.assertEqual(starts, [1])

    def test_the_counts_must_match(self):
        svc = fake_svc()
        tok = DV.Geometry().image_token
        a = DV.Picture(b"\x01" * (42 * 28 * 3), 42, 28, 1, 1)
        with self.assertRaisesRegex(ValueError, "do not match"):
            P.expand_ids(svc, [5, tok, 6], [a, a])        # a picture without a placeholder
        with self.assertRaisesRegex(ValueError, "do not match"):
            P.expand_ids(svc, [5, tok, tok, 6], [a])      # a placeholder without a picture

    def test_a_picture_without_tokens_is_refused(self):
        svc = fake_svc()
        tok = DV.Geometry().image_token
        empty = SimpleNamespace(tokens=0, width=1, height=1)
        with self.assertRaisesRegex(ValueError, "carries no image tokens"):
            P.expand_ids(svc, [tok], [empty])


class PrepareTest(unittest.TestCase):
    """prepare_pictures: the request's sources -> the resized pictures, and the blob they make."""

    def test_a_picture_is_sized_to_the_grid(self):
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("no Pillow")
        pics = P.prepare_pictures(fake_svc(), [data_url(300, 200)])
        self.assertEqual(len(pics), 1)
        n_h, n_w, bh, bw = DV.plan(300, 200, DV.Geometry())
        p = pics[0]
        self.assertEqual((p.width, p.height, p.n_h, p.n_w), (bw, bh, n_h, n_w))
        self.assertEqual(len(p.rgb), bw * bh * 3)

    def test_the_blob_the_host_reads(self):
        # (the server -> host contract: prepare -> expand -> img1.write -> the readers the tower's side shares,
        #  each picture at its span's first token)
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("no Pillow")
        svc = fake_svc()
        pics = P.prepare_pictures(svc, [data_url(300, 200), data_url(100, 100)])
        tok = DV.Geometry().image_token
        ids, starts = P.expand_ids(svc, [tok, 9, tok], pics)
        with tempfile.TemporaryDirectory() as d:
            path = img1.write(Path(d) / "x.img1", pics, starts)
            heads = img1.read_headers(path.read_bytes())
        self.assertEqual([(h.start, h.width, h.height) for h in heads],
                         [(starts[0], pics[0].width, pics[0].height),
                          (starts[1], pics[1].width, pics[1].height)])


if __name__ == "__main__":
    unittest.main()