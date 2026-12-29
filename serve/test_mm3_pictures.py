"""MiniMax's pictures on the model host: the resize and the span are saguaro-mm3's (serve/mm3_vision.py), written as IMG1."""
import base64
import io
import tempfile
import unittest
from pathlib import Path

from serve import img1, mm3_vision
from serve.families import mm3_pictures

try:
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipIf(Image is None, "Pillow is not installed")
class TestMm3Pictures(unittest.TestCase):
    def test_picture_to_blob(self):
        buf = io.BytesIO()
        Image.new("RGB", (640, 480), (200, 10, 10)).save(buf, "PNG")
        pics = mm3_pictures.prepare_pictures(None, ["data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()])
        g = mm3_vision.Geometry()
        p = pics[0]
        self.assertEqual((p.width % g.factor, p.height % g.factor), (0, 0))
        self.assertEqual(p.n, (p.width // g.factor) * (p.height // g.factor))
        ids, starts = mm3_pictures.expand_ids(None, [7, g.image_token, 8], pics)
        self.assertEqual(starts, [2])
        self.assertEqual(ids[:2] + ids[-2:], [7, g.image_start, g.image_end, 8])
        self.assertEqual(ids[2:-2], [g.image_token] * p.n)
        with tempfile.TemporaryDirectory() as d:
            f = img1.write(Path(d) / "a.img1", pics, starts)
            self.assertGreater(Path(f).stat().st_size, len(p.rgb))
        with self.assertRaises(ValueError):
            mm3_pictures.expand_ids(None, [7, 8], pics)


if __name__ == "__main__":
    unittest.main()
