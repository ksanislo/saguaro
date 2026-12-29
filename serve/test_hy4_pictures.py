"""serve/families/hy4_pictures.py: Hy4-flash's pictures on the model host - the thin seat the server's picture step
calls.  The resize, the span and the token ids are saguaro-hy4's (serve/hy4_vision.py), the same ones saguaro-hy4 is
served with: prepare_pictures decodes each source and resizes it, and expand_ids widens the span the template wrote
(start, a single pad, end) into the picture's rows.  The tower itself is the pack's own, in the host
(models/hy4/hy4_tower.cpp); this module never touches it.  CPU only.

    python -m unittest serve.test_hy4_pictures -v
"""
import base64
import io
import tempfile
import unittest
from pathlib import Path

from serve import hy4_vision, img1
from serve.families import hy4_pictures

try:
    from PIL import Image
except ImportError:
    Image = None


class Geometry(unittest.TestCase):
    def test_the_geometry_is_hy4s(self):
        g = hy4_pictures.GEOMETRY
        self.assertEqual((g.factor, g.image_token, g.image_start, g.image_end), (32, 120120, 120118, 120119))
        self.assertEqual((g.patch, g.merge, g.max_pixels), (16, 2, 4194304))
        # (the same figures the family's describe() declares and the engine's room is sized against)
        self.assertEqual(g.rows(224, 320), 7 * 11)


@unittest.skipIf(Image is None, "Pillow is not installed")
class Pictures(unittest.TestCase):
    def test_picture_to_blob(self):
        buf = io.BytesIO()
        Image.new("RGB", (640, 480), (200, 10, 10)).save(buf, "PNG")
        pics = hy4_pictures.prepare_pictures(
            None, ["data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()])
        g = hy4_pictures.GEOMETRY
        p = pics[0]
        self.assertEqual((p.width % g.factor, p.height % g.factor), (0, 0))
        self.assertEqual(p.n, (p.height // g.factor) * (p.width // g.factor + 1))   # (hy4's rule: a newline row each)
        self.assertEqual(p.tokens, p.n)
        # (the template writes start + a single pad + end; expand widens the pad into the picture's rows)
        s, pad, e = g.image_start, g.image_token, g.image_end
        ids, starts = hy4_pictures.expand_ids(None, [7, s, pad, e, 8], pics)
        self.assertEqual(starts, [2])
        self.assertEqual(ids, [7, s] + [pad] * p.n + [e, 8])
        with tempfile.TemporaryDirectory() as d:
            f = img1.write(Path(d) / "a.img1", pics, starts)
            self.assertGreater(Path(f).stat().st_size, len(p.rgb))
        # (a span without its pad, or a pad with no picture: the prompt and its images do not match)
        with self.assertRaises(ValueError):
            hy4_pictures.expand_ids(None, [7, s, e, 8], pics)
        with self.assertRaises(ValueError):
            hy4_pictures.expand_ids(None, [7, s, pad, e, 8], [])

    def test_two_pictures_keep_their_order(self):
        g = hy4_pictures.GEOMETRY
        a = hy4_vision.Picture(b"\x01" * (64 * 32 * 3), 64, 32, g.rows(32, 64))   # (3 rows)
        b = hy4_vision.Picture(b"\x02" * (32 * 64 * 3), 32, 64, g.rows(64, 32))   # (4 rows)
        s, pad, e = g.image_start, g.image_token, g.image_end
        ids, starts = hy4_pictures.expand_ids(None, [1, s, pad, e, 2, s, pad, e, 3], [a, b])
        self.assertEqual((a.n, b.n), (3, 4))
        self.assertEqual(ids, [1, s] + [pad] * 3 + [e, 2, s] + [pad] * 4 + [e, 3])
        self.assertEqual(starts, [2, 8])


if __name__ == "__main__":
    unittest.main()