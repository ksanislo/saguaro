"""serve/test_ling_pictures.py - ling-pictures-144 unit 5, the server's half: Ling-3.2-air's picture facts
(serve/families/ling_pictures.py) - the family's numbers, the resize the tower expects, and the marker swap that
places the tower's rows.

    python -m unittest serve.test_ling_pictures

Offline, no GPU, no engine: the tokenizer is the small stand-in (serve.server's ByteTokenizer, whose vocabulary
already names the template's vision marks as single tokens), the pictures generated here (Pillow).  The family's
numbers are checked against the tower's own arithmetic done here (src/ling/ling_vision.hpp's tokens(), by hand -
the C++ side's own test is ling_spec_test's vision()), and the marker against the template's
(tools/ling/chat_template.jinja:40).  A full request through Service.prepare() (the IMG1 blob and its starts) is
the card test's ground; here the facts and the swap are pinned where they can be, offline.
"""
from __future__ import annotations

import io
import unittest
from types import SimpleNamespace

from serve.families import ling_pictures
from serve.server import ByteTokenizer


class TextOnlyTok(ByteTokenizer):
    """ByteTokenizer whose vocabulary names no picture marker (a pack without the vision specials): the marker
    encodes as its bytes - several ids - so the rows cannot be placed and expand_ids refuses it by name."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}


def png(width: int, height: int) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(out, format="PNG")
    return out.getvalue()


class FactsTest(unittest.TestCase):
    """The family's numbers against the tower's own arithmetic (src/ling/ling_vision.hpp's tokens, by hand)."""

    def test_cell(self):
        self.assertEqual(ling_pictures.PATCH, 16)
        self.assertEqual(ling_pictures.MERGE, 2)
        self.assertEqual(ling_pictures.tower_cell(), 32)

    def test_bounds(self):
        self.assertEqual(ling_pictures.MIN_PIXELS, 4096)
        self.assertEqual(ling_pictures.MAX_PIXELS, 4194304)
        self.assertEqual(ling_pictures.FAMILY.factor, 32)
        self.assertEqual(ling_pictures.FAMILY.resample, "BICUBIC")

    def test_rows(self):
        # sides already a multiple of the factor: the rows are (h / 32) * (w / 32), no newline row
        self.assertEqual(ling_pictures.rows_of(64, 64), 4)
        self.assertEqual(ling_pictures.rows_of(128, 64), 8)
        # a side that is not: smart_resize rounds it to the nearest multiple of 32 (56 -> 64)
        self.assertEqual(ling_pictures.rows_of(56, 56), 4)
        # the tower's maximum input: (max_side / 32)^2, max_side the largest square the bounds read (2048)
        self.assertEqual(ling_pictures.rows_of(2048, 2048), 4096)
        self.assertEqual(ling_pictures.rows_of(2048, 2048), (2048 // ling_pictures.tower_cell()) ** 2)


class PreprocessorTest(unittest.TestCase):
    def test_a_picture_is_resized_to_a_multiple_of_the_factor(self):
        # 56 x 56 is not a multiple of 32: the server's smart_resize rounds it to 64 x 64.  The tower reads the
        # pixels at the size they are written (it does not resize), so the server's resize is the whole of it.
        pic = ling_pictures.LingPreprocessor().prepare(png(56, 56))
        self.assertEqual((pic.width, pic.height), (64, 64))
        self.assertEqual(pic.n, 4)
        self.assertEqual(len(pic.rgb), 64 * 64 * 3)

    def test_a_picture_already_a_multiple_passes_through(self):
        pic = ling_pictures.LingPreprocessor().prepare(png(64, 64))
        self.assertEqual((pic.width, pic.height), (64, 64))
        self.assertEqual(pic.n, 4)

    def test_a_tiny_picture_is_scaled_up_to_the_minimum(self):
        # 32 x 32 is 1024 pixels, under the family's minimum (4096): smart_resize scales it up to 64 x 64
        pic = ling_pictures.LingPreprocessor().prepare(png(32, 32))
        self.assertEqual((pic.width, pic.height), (64, 64))
        self.assertEqual(pic.n, 4)

    def test_the_span_is_the_towers_rows(self):
        # the placeholder span the server writes is what the tower's answer carries (sides a multiple of 32)
        prep = ling_pictures.LingPreprocessor()
        self.assertEqual(prep.placeholder_span(64, 64), ling_pictures.rows_of(64, 64))
        self.assertEqual(prep.placeholder_span(96, 128), ling_pictures.rows_of(128, 96))


class ExpandIdsTest(unittest.TestCase):
    def svc(self, tok=None):
        return SimpleNamespace(tok=tok or ByteTokenizer())

    def test_the_markers_become_the_pictures_spans(self):
        tok = ByteTokenizer()
        mark = tok.special_tokens["<|image_pad|>"]
        ids = [1, 2, mark, 3, mark, 4]
        pics = [SimpleNamespace(n=4, width=64, height=64), SimpleNamespace(n=2, width=64, height=32)]
        out, starts = ling_pictures.expand_ids(self.svc(tok), ids, pics)
        self.assertEqual(out, [1, 2] + [mark] * 4 + [3] + [mark] * 2 + [4])
        self.assertEqual(starts, [2, 7])

    def test_the_vision_start_and_end_stay_single(self):
        # the template writes <|vision_start|><|image_pad|><|vision_end|> (chat_template.jinja:40); only the
        # middle becomes the picture's run, the two around it stay the single tokens they are
        tok = ByteTokenizer()
        mark = tok.special_tokens["<|image_pad|>"]
        vstart = tok.special_tokens["<|vision_start|>"]
        vend = tok.special_tokens["<|vision_end|>"]
        out, starts = ling_pictures.expand_ids(self.svc(tok), [vstart, mark, vend],
                                               [SimpleNamespace(n=3, width=64, height=64)])
        self.assertEqual(out, [vstart] + [mark] * 3 + [vend])
        self.assertEqual(starts, [1])

    def test_more_markers_than_pictures_is_refused(self):
        tok = ByteTokenizer()
        mark = tok.special_tokens["<|image_pad|>"]
        with self.assertRaises(ValueError):
            ling_pictures.expand_ids(self.svc(tok), [1, mark, mark], [SimpleNamespace(n=4, width=64, height=64)])

    def test_a_tokenizer_that_does_not_name_the_marker_is_refused(self):
        with self.assertRaises(ValueError):
            ling_pictures.expand_ids(self.svc(TextOnlyTok()), [1, 2], [SimpleNamespace(n=4, width=64, height=64)])


if __name__ == "__main__":
    unittest.main()