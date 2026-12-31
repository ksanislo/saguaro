"""serve/test_ik2_pictures.py - ik2-pictures-144 item 3, the server's half: Inkling 2's picture facts
(serve/families/ik2_vision.py) and the server's prepare() branch that writes the request's IMG1 blob.

    python -m unittest serve.test_ik2_pictures

Offline, no GPU, no engine, no tower: the template is the pack's own (tools/ik2/chat_template.jinja, the pin
serve/test_inkling2_frontend.py holds), the tokenizer the small stand-in with the template's marks as single
tokens, the mmproj a minimal GGUF written here (the geometry the reader's projector reads), the pictures
generated here (Pillow).  The family's numbers are checked against the tower's own arithmetic done here (the
inkling2v preprocessor's - pad bottom-right to the grid, resize above image_max_pixels, x_patch * y_patch
tokens, the 4,096 cap - tools/vision/inkling2v_patch.py quoted; the C++ side's own test is ik2_tower_test),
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
from serve.families import ik2_vision                     # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402
from glm_synth_gguf import kv_str, kv_u32, write_gguf     # noqa: E402

PUBLIC = ROOT / "tools" / "ik2" / "chat_template.jinja"
USER, MODEL, SYSTEM, TOOL = "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>"
THINK, TEXT, CALL, END = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|end_message|>"
EOS = "<|content_model_end_sampling|>"


class InkTok(ByteTokenizer):
    """ByteTokenizer with the template's marks as one token each (serve/test_inkling2_frontend.py's stand-in):
    the picture pair <|content_image|> / <|unused_200054|> among them."""
    SPECIALS = ByteTokenizer.SPECIALS + [USER, MODEL, SYSTEM, TOOL, THINK, TEXT, CALL, END, EOS, "<|content_xml|>",
                                         "<|content_image|>", "<|unused_200054|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": special_tokens[EOS]}


def png(width: int, height: int) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(out, format="PNG")
    return out.getvalue()


def data_url(width: int, height: int) -> str:
    return "data:image/png;base64," + base64.b64encode(png(width, height)).decode("ascii")


def mmproj(d: Path, name: str, patch=16, merge=2, max_pixels=0, scale_factor=None) -> str:
    """A minimal GGUF carrying the mmproj's geometry keys (the reader's projector reads them:
    tools/vision/inkling2v_patch.py's KEY_SPATIAL_MERGE_SIZE / KEY_PROJ_SCALE_FACTOR, clip.vision.patch_size,
    clip.vision.image_max_pixels)."""
    md = [("general.architecture", kv_str("clip"))]
    if patch is not None:
        md.append(("clip.vision.patch_size", kv_u32(patch)))
    if merge is not None:
        md.append(("clip.vision.spatial_merge_size", kv_u32(merge)))
    if scale_factor is not None:
        md.append(("clip.projector.scale_factor", kv_u32(scale_factor)))
    if max_pixels:
        md.append(("clip.vision.image_max_pixels", kv_u32(max_pixels)))
    path = d / name
    write_gguf(path, md, [])
    return str(path)


class GeometryTest(unittest.TestCase):
    """geometry()'s readings of the mmproj's own header."""

    def test_the_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = mmproj(Path(d), "a.gguf", patch=16, merge=2, max_pixels=1048576)
            ik2_vision._geometry.pop(p, None)
            self.assertEqual(ik2_vision.geometry(p), (16, 2, 1048576))
            # Inkling 2 Small's file: the merge as clip.projector.scale_factor (inkling2v_patch.py:76)
            p2 = mmproj(Path(d), "b.gguf", patch=16, merge=None, scale_factor=2)
            ik2_vision._geometry.pop(p2, None)
            self.assertEqual(ik2_vision.geometry(p2), (16, 2, 0))
            # no patch size: the geometry is unknown, a picture's span cannot be placed
            p3 = mmproj(Path(d), "c.gguf", patch=None)
            ik2_vision._geometry.pop(p3, None)
            with self.assertRaisesRegex(ValueError, "no picture patch size"):
                ik2_vision.geometry(p3)
            # no merge either way
            p4 = mmproj(Path(d), "d.gguf", patch=16, merge=None)
            ik2_vision._geometry.pop(p4, None)
            with self.assertRaisesRegex(ValueError, "no picture merge factor"):
                ik2_vision.geometry(p4)
            # a file that is not there: the reader could not load it either (ik2_tower.cpp's READY)
            with self.assertRaisesRegex(ValueError, "could not be read"):
                ik2_vision.geometry(str(Path(d) / "none.gguf"))

    def test_the_budget(self):
        # the tower's image_max_pixels when it names one, the token cap on the grid, IMG1's bound - the smallest
        self.assertEqual(ik2_vision.budget(16, 2, 0), min(4096 * 32 * 32, img1.MAX_PIXELS))
        self.assertEqual(ik2_vision.budget(16, 2, 1048576), 1048576)
        self.assertEqual(ik2_vision.budget(16, 2, 1 << 40), min(4096 * 32 * 32, img1.MAX_PIXELS))


class SpanTest(unittest.TestCase):
    """span()'s rule against the tower's own arithmetic (inkling2v_patch.py's preprocessor, by hand)."""

    def test_inside_the_budget_passes_through(self):
        # the tower pads bottom-right to the grid: 56 x 56 -> 64 x 64, 2 x 2 = 4 tokens
        self.assertEqual(ik2_vision.span(56, 56, 16, 2, 0), (56, 56, 4))
        # a side already on the grid: its own grid
        self.assertEqual(ik2_vision.span(64, 32, 16, 2, 0), (64, 32, 2))

    def test_over_the_budget_is_scaled_on_the_grid(self):
        # 4000 x 4000: aligned 16M over the 4,194,304 bound -> scaled_size's snap lands on 2048 x 2048
        # (64 cells a side, exactly the budget), and the tower takes it at those sides without resizing it
        # again - the token cap's own maximum
        w, h, n = ik2_vision.span(4000, 4000, 16, 2, 0)
        self.assertEqual((w, h), (2048, 2048))
        self.assertEqual(n, 64 * 64)
        self.assertLessEqual(w * h, ik2_vision.budget(16, 2, 0))
        # the tower's image_max_pixels is the cap here: 1100 x 1100's aligned 1120 x 1120 is over it, the
        # scaled 1024 x 1024 is exactly on it (the tower's too_large is a strict >)
        self.assertEqual(ik2_vision.span(1100, 1100, 16, 2, 1048576), (1024, 1024, 1024))
        # 1000 x 1000: aligned 1024 x 1024, exactly the budget - no resize, the grid's own tokens
        self.assertEqual(ik2_vision.span(1000, 1000, 16, 2, 1048576), (1000, 1000, 1024))

    def test_the_cap_holds(self):
        # the token cap: no picture's span carries more than MAX_TOKENS tokens
        for wh in ((4000, 4000), (8000, 100), (100, 8000), (3000, 3000)):
            _, _, n = ik2_vision.span(wh[0], wh[1], 16, 2, 0)
            self.assertLessEqual(n, ik2_vision.MAX_TOKENS, str(wh))

    def test_an_absurd_budget_is_refused(self):
        with self.assertRaisesRegex(ValueError, "below one grid cell"):
            ik2_vision.span(56, 56, 100, 2, 100)


class PreprocessorTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.mm = mmproj(Path(self.d.name), "p.gguf", patch=16, merge=2, max_pixels=1048576)
        ik2_vision._geometry.pop(self.mm, None)
        self.prep = ik2_vision.Ik2Preprocessor(self.mm)

    def test_a_picture_within_the_budget_passes_through(self):
        pic = self.prep.prepare(png(56, 56))
        self.assertEqual((pic.width, pic.height), (56, 56))
        self.assertEqual(pic.n, 4)
        self.assertEqual(len(pic.rgb), 56 * 56 * 3)

    def test_a_picture_over_the_budget_is_scaled(self):
        pic = self.prep.prepare(png(1100, 1100))
        self.assertEqual((pic.width, pic.height), (1024, 1024))
        self.assertEqual(pic.n, 1024)
        self.assertEqual(len(pic.rgb), 1024 * 1024 * 3)

    def test_the_family_facts_are_the_mmprojs_own(self):
        self.assertEqual(self.prep.family.patch, 16)
        self.assertEqual(self.prep.family.merge, 2)
        self.assertEqual(self.prep.family.max_pixels, 1048576)
        self.assertEqual(self.prep.family.mean, (0.5, 0.5, 0.5))


class ExpandIdsTest(unittest.TestCase):
    def svc(self, tok=None):
        return SimpleNamespace(tok=tok or InkTok())

    def test_the_placeholders_become_the_pictures_spans(self):
        tok = InkTok()
        pad, start = tok.special_tokens["<|unused_200054|>"], tok.special_tokens["<|content_image|>"]
        ids = [1, 2, start, pad, 3, start, pad, 4]
        pics = [SimpleNamespace(n=4, width=56, height=56), SimpleNamespace(n=2, width=64, height=32)]
        out, starts = ik2_vision.expand_ids(self.svc(tok), ids, pics)
        self.assertEqual(out, [1, 2, start] + [pad] * 4 + [3, start] + [pad] * 2 + [4])
        self.assertEqual(starts, [3, 9])

    def test_a_placeholder_outside_its_markers_stays_plain_text(self):
        # (the legacy path's rule, serve/server.py:7244-7251: the same text inside a message is plain text,
        #  or it took an image's place and the counts no longer matched)
        tok = InkTok()
        pad, start = tok.special_tokens["<|unused_200054|>"], tok.special_tokens["<|content_image|>"]
        literal = tok.encode("<|unused_200054|>", parse_special=False)
        ids = [1, pad, start, pad, 2]
        out, starts = ik2_vision.expand_ids(self.svc(tok), ids, [SimpleNamespace(n=4, width=1, height=1)])
        self.assertEqual(out[:1 + len(literal)], [1] + literal)   # (the stray placeholder: its literal spelling)
        self.assertEqual(starts, [2 + len(literal)])       # (the span follows the literal and the start marker)
        self.assertEqual(out.count(pad), 4)               # (only the marker's own became the span)

    def test_more_pictures_than_placeholders_is_refused(self):
        tok = InkTok()
        pad, start = tok.special_tokens["<|unused_200054|>"], tok.special_tokens["<|content_image|>"]
        with self.assertRaisesRegex(ValueError, "do not match"):
            ik2_vision.expand_ids(self.svc(tok), [1, start, pad], [SimpleNamespace(n=2, width=1, height=1),
                                                                   SimpleNamespace(n=2, width=1, height=1)])

    def test_a_tokenizer_that_does_not_name_the_markers_is_refused(self):
        with self.assertRaises(ValueError):
            ik2_vision.expand_ids(self.svc(ByteTokenizer()), [1, 2], [SimpleNamespace(n=4)])


class PrepareBranchTest(unittest.TestCase):
    """Service.prepare()'s model-host branch for Inkling 2 (serve/server.py:7094's prep choice): the marker
    swap, the IMG1 blob and its starts, the picture keys, and the refusals."""

    def service(self, mmproj="", images=True):
        tok = InkTok()
        eng = MockEngine(tok, "x", max_context=32768)
        eng.images = images
        eng.family = "ik2"
        eng.mmproj = mmproj
        return Service(eng, tok, ChatTemplate(PUBLIC)), tok

    def prepare(self, svc, content):
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": content}],
                                              "max_tokens": 50})
        return svc.prepare(msgs, tools, kw, 50), kw

    def test_a_picture_request_gets_its_blob_and_its_span(self):
        with tempfile.TemporaryDirectory() as d:
            mm = mmproj(Path(d), "p.gguf", patch=16, merge=2)
            ik2_vision._geometry.pop(mm, None)
            svc, tok = self.service(mmproj=mm)
            self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                            and Path(svc.embeddings.path).unlink(missing_ok=True))
            pad = tok.special_tokens["<|unused_200054|>"]
            start = tok.special_tokens["<|content_image|>"]
            (ids, _, _), kw = self.prepare(svc, [{"type": "text", "text": "what?"},
                                                 {"type": "image_url", "image_url": {"url": data_url(56, 56)}}])
            # the prompt carries the picture's span: four image tokens where the placeholder was
            self.assertEqual(ids.count(pad), 4)
            at = ids.index(pad)
            self.assertEqual(ids[at - 1], start)
            # the blob: one picture, at the span's first position, at the sides the tower will read
            blob = Path(svc.embeddings.path)
            self.assertTrue(blob.is_file())
            heads = img1.read_headers(blob.read_bytes())
            self.assertEqual(len(heads), 1)
            self.assertEqual((heads[0].width, heads[0].height), (56, 56))
            self.assertEqual(heads[0].start, at)
            # the picture keys (host-pictures-141 step 4): one per picture, the host's wire's shape
            self.assertEqual(len(kw.get("_img_keys") or ()), 1)
            self.assertRegex(kw["_img_keys"][0], r"^[0-9a-f]{16}$")
            blob.unlink(missing_ok=True)

    def test_two_pictures_keep_their_order(self):
        with tempfile.TemporaryDirectory() as d:
            mm = mmproj(Path(d), "p.gguf", patch=16, merge=2)
            ik2_vision._geometry.pop(mm, None)
            svc, tok = self.service(mmproj=mm)
            self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                            and Path(svc.embeddings.path).unlink(missing_ok=True))
            pad = tok.special_tokens["<|unused_200054|>"]
            start = tok.special_tokens["<|content_image|>"]
            (ids, _, _), _ = self.prepare(svc, [{"type": "image_url", "image_url": {"url": data_url(56, 56)}},
                                                {"type": "image_url", "image_url": {"url": data_url(64, 32)}},
                                                {"type": "text", "text": "and?"}])
            heads = img1.read_headers(Path(svc.embeddings.path).read_bytes())
            self.assertEqual(len(heads), 2)
            self.assertLess(heads[0].start, heads[1].start)
            # each picture's span is its rows (4 at 56 x 56, 2 at 64 x 32): the first starts at its span's
            # first image token, the second where its own <|content_image|>'s placeholder follows (the
            # template's blocks between them: end_message, the role token, the start marker)
            self.assertEqual(ids[heads[0].start], pad)
            self.assertEqual(ids[heads[1].start], pad)
            self.assertEqual(heads[1].start, ids.index(start, heads[0].start) + 1)
            self.assertEqual(ids[heads[0].start:heads[0].start + 4], [pad] * 4)

    def test_a_host_without_the_mmproj_refuses_by_name(self):
        svc, _ = self.service(mmproj="")
        with self.assertRaises(ValueError) as cm:
            self.prepare(svc, [{"type": "image_url", "image_url": {"url": data_url(56, 56)}}])
        self.assertIn("no mmproj file", str(cm.exception))

    def test_a_copies_host_reads_its_mmproj(self):
        # (inkling-copies-145 step 1: the picture step over several copies - HostCopies carries the config's
        # mmproj (serve/host_copies.py), and prepare_pictures reads it as it does on the one engine)
        from serve import host_copies as hc
        from serve.test_host_copies import NoEngine
        with tempfile.TemporaryDirectory() as d:
            mm = mmproj(Path(d), "p.gguf", patch=16, merge=2)
            ik2_vision._geometry.pop(mm, None)
            eng = hc.HostCopies({"copies": [[0], [1]], "parallel": 1, "mmproj": mm}, make=NoEngine)
            self.addCleanup(eng.close)
            self.assertEqual(eng.mmproj, mm)
            pics = ik2_vision.prepare_pictures(SimpleNamespace(engine=eng), [data_url(56, 56)])
            self.assertEqual([(p.width, p.height, p.n) for p in pics], [(56, 56, 4)])
            none = hc.HostCopies({"copies": [[0]], "parallel": 1}, make=NoEngine)
            self.addCleanup(none.close)
            self.assertEqual(none.mmproj, "")
            with self.assertRaisesRegex(ValueError, "no mmproj file"):
                ik2_vision.prepare_pictures(SimpleNamespace(engine=none), [data_url(56, 56)])


if __name__ == "__main__":
    unittest.main()