"""serve/test_glm_pictures.py - glm-host-pictures-server-144 item 3: GLM-5.3-Flash's picture facts
(serve/families/glm_pictures.py) and the server's prepare() branch that writes the request's IMG1 blob.

    python -m unittest serve.test_glm_pictures

Offline, no GPU, no engine, no tower: the template is the server's own GLM-5 copy (serve/glm5_chat_template.
jinja, whose emit_image writes <|begin_of_image|><|image|><|end_of_image|>), the tokenizer the small stand-in
with the template's marks as single tokens, the mmproj a minimal GGUF written here (the geometry the reader's
projector reads: tools/vision/glm5next_patch.py's hparams keys), the pictures generated here (Pillow).  The
family's numbers are checked against the tower's own arithmetic done here (the glm5next processor's - the
smart_resize grid at patch x merge, the processor's token bounds with the patch's own minimum 16 and the
tower's 4,096 cap, glm5next_patch.py / glm_pictures.hpp quoted; the C++ side's own test is glm_pic_tower_test),
and the blob against serve/img1.py's readers.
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
sys.path.insert(0, str(ROOT / "tools"))

from serve import img1                                    # noqa: E402
from serve.families import glm_pictures                   # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402
from glm_synth_gguf import arr_f32, kv_str, kv_u32, write_gguf   # noqa: E402

PUBLIC = ROOT / "serve" / "glm5_chat_template.jinja"


class GlmPictureTok(ByteTokenizer):
    """ByteTokenizer with the GLM template's marks as one token each (serve/test_server.py's LiteralSpecials.
    GlmTok's shape): the picture trio <|begin_of_image|> / <|image|> / <|end_of_image|> among them."""
    SPECIALS = ByteTokenizer.SPECIALS + ["[gMASK]", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
                                         "<|begin_of_image|>", "<|image|>", "<|end_of_image|>",
                                         "<|begin_of_video|>", "<|video|>", "<|end_of_video|>",
                                         "<|begin_of_audio|>", "<|end_of_audio|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}


def png(width: int, height: int) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(out, format="PNG")
    return out.getvalue()


def data_url(width: int, height: int) -> str:
    return "data:image/png;base64," + base64.b64encode(png(width, height)).decode("ascii")


def mmproj(d: Path, name: str, patch=14, merge=2, min_tokens=16, mean=None, std=None, max_tokens=None) -> str:
    """A minimal GGUF carrying the mmproj's geometry keys (the reader's projector reads them:
    tools/vision/glm5next_patch.py's hparams - clip.vision.patch_size, clip.vision.spatial_merge_size,
    clip.vision.image_min_tokens; tools/vision/glm5next_mmproj.py also writes clip.vision.image_mean /
    clip.vision.image_std and clip.vision.image_max_tokens)."""
    md = [("general.architecture", kv_str("clip"))]
    if patch is not None:
        md.append(("clip.vision.patch_size", kv_u32(patch)))
    if merge is not None:
        md.append(("clip.vision.spatial_merge_size", kv_u32(merge)))
    if min_tokens is not None:
        md.append(("clip.vision.image_min_tokens", kv_u32(min_tokens)))
    if max_tokens is not None:
        md.append(("clip.vision.image_max_tokens", kv_u32(max_tokens)))
    md.append(("clip.vision.image_mean", arr_f32(mean if mean is not None else [0.5, 0.5, 0.5])))
    md.append(("clip.vision.image_std", arr_f32(std if std is not None else [0.5, 0.5, 0.5])))
    path = d / name
    write_gguf(path, md, [])
    return str(path)


class GeometryTest(unittest.TestCase):
    """geometry()'s readings of the mmproj's own header."""

    def test_the_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = mmproj(Path(d), "a.gguf", patch=14, merge=2, min_tokens=16,
                       mean=[0.5, 0.25, 0.75], std=[0.125, 0.5, 0.25])
            glm_pictures._geometry.pop(p, None)
            g = glm_pictures.geometry(p)
            self.assertEqual((g.patch, g.merge, g.min_tokens), (14, 2, 16))
            self.assertEqual(g.mean, (0.5, 0.25, 0.75))
            self.assertEqual(g.std, (0.125, 0.5, 0.25))
            self.assertEqual((g.factor, g.min_pixels), (28, 16 * 28 * 28))
            # the cap is the tower's, not the file's: the mmproj's own image_max_tokens (the reader's fallback
            # when no --max-tokens is given) never reaches the server's budget (glm_pictures.py's MAX_TOKENS)
            self.assertEqual(g.max_pixels, min(glm_pictures.MAX_TOKENS * 28 * 28, img1.MAX_PIXELS))
            p2 = mmproj(Path(d), "b.gguf", max_tokens=65536)
            glm_pictures._geometry.pop(p2, None)
            self.assertEqual(glm_pictures.geometry(p2).max_pixels, g.max_pixels)
            # the minimum's own default when the file names none (glm5next_patch.py's "int min_tok = 16")
            p3 = mmproj(Path(d), "c.gguf", min_tokens=None)
            glm_pictures._geometry.pop(p3, None)
            self.assertEqual(glm_pictures.geometry(p3).min_tokens, glm_pictures.MIN_TOKENS_DEFAULT)

    def test_what_is_missing_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            p = mmproj(Path(d), "a.gguf", patch=None)
            glm_pictures._geometry.pop(p, None)
            with self.assertRaisesRegex(ValueError, "no picture patch size"):
                glm_pictures.geometry(p)
            p2 = mmproj(Path(d), "b.gguf", merge=None)
            glm_pictures._geometry.pop(p2, None)
            with self.assertRaisesRegex(ValueError, "no picture merge factor"):
                glm_pictures.geometry(p2)
            # no normalisation constants: the file is not the mmproj this family's reader runs on
            md = [("general.architecture", kv_str("clip")), ("clip.vision.patch_size", kv_u32(14)),
                  ("clip.vision.spatial_merge_size", kv_u32(2))]
            p3 = Path(d) / "c.gguf"
            write_gguf(p3, md, [])
            glm_pictures._geometry.pop(str(p3), None)
            with self.assertRaisesRegex(ValueError, "no picture normalisation"):
                glm_pictures.geometry(p3)
            # a file that is not there: the reader could not load it either (the tower's READY refusal)
            with self.assertRaisesRegex(ValueError, "could not be read"):
                glm_pictures.geometry(str(Path(d) / "none.gguf"))


class PreprocessorTest(unittest.TestCase):
    """The server's sizing against the tower's own arithmetic (the glm5next processor's, by hand)."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.mm = mmproj(Path(self.d.name), "p.gguf")
        glm_pictures._geometry.pop(self.mm, None)
        self.prep = glm_pictures.GlmPreprocessor(self.mm)

    def test_the_grid_is_the_processors(self):
        # 448 = 16 x 28 (tools/vision/glm5next_ref.py:32's "no resize"): on the grid, inside the bounds -
        # the picture passes through as decoded and its span is the grid's own tokens
        pic = self.prep.prepare(png(448, 448))
        self.assertEqual((pic.width, pic.height), (448, 448))
        self.assertEqual(pic.n, 256)
        self.assertEqual(len(pic.rgb), 448 * 448 * 3)

    def test_a_picture_under_the_minimum_is_upscaled(self):
        # the processor's image_min_tokens 16: 100 x 100 (10,000 pixels under the 12,544 bound) is scaled up
        # to the grid's smallest fit - 112 x 112, exactly 16 tokens - so the tower's minimum never fires
        pic = self.prep.prepare(png(100, 100))
        self.assertEqual((pic.width, pic.height), (112, 112))
        self.assertEqual(pic.n, 16)
        # 28 x 28 is on the grid but one cell: the same minimum's rule (smart_resize's min branch)
        self.assertEqual(self.prep.prepare(png(28, 28)).n, 16)

    def test_a_picture_over_the_maximum_is_scaled_on_the_grid(self):
        # 4000 x 4000: over the 3,211,264-pixel budget -> the grid's own 1792 x 1792, exactly the cap's
        # 4,096 tokens (the tower's maximum's own size)
        pic = self.prep.prepare(png(4000, 4000))
        self.assertEqual((pic.width, pic.height), (1792, 1792))
        self.assertEqual(pic.n, 4096)
        self.assertLessEqual(pic.width * pic.height, self.prep.family.max_pixels)

    def test_the_cap_and_the_minimum_hold(self):
        # no picture's span carries fewer than the minimum's or more than the cap's tokens
        for wh in ((4000, 4000), (8000, 100), (100, 8000), (3000, 3000), (56, 56), (28, 28)):
            pic = self.prep.prepare(png(*wh))
            self.assertGreaterEqual(pic.n, 16, str(wh))
            self.assertLessEqual(pic.n, glm_pictures.MAX_TOKENS, str(wh))
            self.assertEqual(pic.width % 28, 0, str(wh))
            self.assertEqual(pic.height % 28, 0, str(wh))

    def test_a_side_past_the_blob_bound_is_refused(self):
        # a panorama inside the pixel budget can still carry a side IMG1 cannot: refused by name
        with self.assertRaisesRegex(ValueError, "8192"):
            self.prep.prepare(png(20000, 100))

    def test_the_family_facts_are_the_mmprojs_own(self):
        self.assertEqual(self.prep.family.name, "glm")
        self.assertEqual((self.prep.family.patch, self.prep.family.merge), (14, 2))
        self.assertEqual(self.prep.family.resample, "BICUBIC")   # the tower's own resize algorithm
        self.assertEqual(self.prep.family.min_pixels, 16 * 28 * 28)
        self.assertEqual(self.prep.family.max_pixels, 4096 * 28 * 28)
        self.assertEqual(self.prep.family.mean, (0.5, 0.5, 0.5))


class ExpandIdsTest(unittest.TestCase):
    def svc(self, tok=None):
        return SimpleNamespace(tok=tok or GlmPictureTok())

    def test_the_placeholders_become_the_pictures_spans(self):
        tok = GlmPictureTok()
        pad, start = tok.special_tokens["<|image|>"], tok.special_tokens["<|begin_of_image|>"]
        ids = [1, 2, start, pad, 3, start, pad, 4]
        pics = [SimpleNamespace(n=4, width=56, height=56), SimpleNamespace(n=2, width=64, height=32)]
        out, starts = glm_pictures.expand_ids(self.svc(tok), ids, pics)
        self.assertEqual(out, [1, 2, start] + [pad] * 4 + [3, start] + [pad] * 2 + [4])
        self.assertEqual(starts, [3, 9])

    def test_a_placeholder_outside_its_markers_stays_plain_text(self):
        # (the legacy path's rule, serve/server.py:7277-7286: the same text inside a message is plain text,
        #  or it took an image's place and the counts no longer matched)
        tok = GlmPictureTok()
        pad, start = tok.special_tokens["<|image|>"], tok.special_tokens["<|begin_of_image|>"]
        literal = tok.encode("<|image|>", parse_special=False)
        ids = [1, pad, start, pad, 2]
        out, starts = glm_pictures.expand_ids(self.svc(tok), ids, [SimpleNamespace(n=4, width=1, height=1)])
        self.assertEqual(out[:1 + len(literal)], [1] + literal)   # (the stray placeholder: its literal spelling)
        self.assertEqual(starts, [2 + len(literal)])              # (the span follows the literal and the start marker)
        self.assertEqual(out.count(pad), 4)                       # (only the marker's own became the span)

    def test_more_pictures_than_placeholders_is_refused(self):
        tok = GlmPictureTok()
        pad, start = tok.special_tokens["<|image|>"], tok.special_tokens["<|begin_of_image|>"]
        with self.assertRaisesRegex(ValueError, "do not match"):
            glm_pictures.expand_ids(self.svc(tok), [1, start, pad],
                                    [SimpleNamespace(n=2, width=1, height=1)] * 2)

    def test_a_picture_with_no_placeholders_left_is_refused(self):
        with self.assertRaisesRegex(ValueError, "do not match"):
            glm_pictures.expand_ids(self.svc(), [1, 2], [SimpleNamespace(n=4, width=1, height=1)])

    def test_a_tokenizer_that_does_not_name_the_markers_is_refused(self):
        with self.assertRaises(ValueError):
            glm_pictures.expand_ids(self.svc(ByteTokenizer()), [1, 2], [SimpleNamespace(n=4)])


class PrepareBranchTest(unittest.TestCase):
    """Service.prepare()'s model-host branch for GLM (serve/server.py's FAMILY_PICTURES choice): the marker
    swap, the IMG1 blob and its starts, the picture keys, and the refusals."""

    def service(self, mmproj="", family="glm", images=True):
        tok = GlmPictureTok()
        eng = MockEngine(tok, "x", max_context=32768)
        eng.images = images
        eng.family = family
        eng.mmproj = mmproj
        return Service(eng, tok, ChatTemplate(PUBLIC)), tok

    def prepare(self, svc, content):
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": content}],
                                              "max_tokens": 50})
        return svc.prepare(msgs, tools, kw, 50), kw

    def test_a_picture_request_gets_its_blob_and_its_span(self):
        with tempfile.TemporaryDirectory() as d:
            mm = mmproj(Path(d), "p.gguf")
            glm_pictures._geometry.pop(mm, None)
            svc, tok = self.service(mmproj=mm)
            self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                            and Path(svc.embeddings.path).unlink(missing_ok=True))
            pad = tok.special_tokens["<|image|>"]
            start = tok.special_tokens["<|begin_of_image|>"]
            (ids, _, _), kw = self.prepare(svc, [{"type": "text", "text": "what?"},
                                                 {"type": "image_url", "image_url": {"url": data_url(448, 448)}}])
            # the prompt carries the picture's span: 256 image tokens where the placeholder was
            self.assertEqual(ids.count(pad), 256)
            at = ids.index(pad)
            self.assertEqual(ids[at - 1], start)
            # the blob: one picture, at the span's first position, at the sides the tower will read
            blob = Path(svc.embeddings.path)
            self.assertTrue(blob.is_file())
            heads = img1.read_headers(blob.read_bytes())
            self.assertEqual(len(heads), 1)
            self.assertEqual((heads[0].width, heads[0].height), (448, 448))
            self.assertEqual(heads[0].start, at)
            # the picture keys (host-pictures-141 step 4): one per picture, the host's wire's shape
            self.assertEqual(len(kw.get("_img_keys") or ()), 1)
            self.assertRegex(kw["_img_keys"][0], r"^[0-9a-f]{16}$")
            blob.unlink(missing_ok=True)

    def test_two_pictures_keep_their_order(self):
        with tempfile.TemporaryDirectory() as d:
            mm = mmproj(Path(d), "p.gguf")
            glm_pictures._geometry.pop(mm, None)
            svc, tok = self.service(mmproj=mm)
            self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                            and Path(svc.embeddings.path).unlink(missing_ok=True))
            pad = tok.special_tokens["<|image|>"]
            start = tok.special_tokens["<|begin_of_image|>"]
            (ids, _, _), _ = self.prepare(svc, [{"type": "image_url", "image_url": {"url": data_url(448, 448)}},
                                                {"type": "image_url", "image_url": {"url": data_url(100, 100)}},
                                                {"type": "text", "text": "and?"}])
            heads = img1.read_headers(Path(svc.embeddings.path).read_bytes())
            self.assertEqual(len(heads), 2)
            self.assertLess(heads[0].start, heads[1].start)
            # each picture's span is its rows (256 at 448 x 448, the minimum's 16 at 100 x 100): the first
            # starts at its span's first image token, the second where its own <|begin_of_image|>'s
            # placeholder follows
            self.assertEqual(ids[heads[0].start], pad)
            self.assertEqual(ids[heads[1].start], pad)
            self.assertEqual(heads[1].start, ids.index(start, heads[0].start) + 1)
            self.assertEqual(ids[heads[0].start:heads[0].start + 256], [pad] * 256)
            self.assertEqual(ids[heads[1].start:heads[1].start + 16], [pad] * 16)

    def test_a_host_without_the_mmproj_refuses_by_name(self):
        svc, _ = self.service(mmproj="")
        with self.assertRaises(ValueError) as cm:
            self.prepare(svc, [{"type": "image_url", "image_url": {"url": data_url(448, 448)}}])
        self.assertIn("no mmproj file", str(cm.exception))

    def test_a_family_without_a_module_is_refused_with_its_own_name(self):
        # (glm-host-pictures-server-144 item 2: the chain is the table by family name - a family that is not
        #  in it is refused with its own name, never served by another family's module.  DeepSeek is another
        #  job's until its module lands; Hy4's has - hy4-pictures-144, so it is no longer refused here.)
        for family in ("ds4",):
            svc, _ = self.service(family=family)
            with self.assertRaises(ValueError) as cm:
                self.prepare(svc, [{"type": "image_url", "image_url": {"url": data_url(448, 448)}}])
            self.assertIn(family, str(cm.exception))
            self.assertIn("no picture module", str(cm.exception))


if __name__ == "__main__":
    unittest.main()