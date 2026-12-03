"""tools/test_q36_rope_paths.py - every path of the q36 engine that moves, copies, resets or feeds a conversation
carries its RoPE level (ROADMAP-qwen36-35b P4).  Strata's elastic YaRN had three bugs of exactly one kind - the level
not carried by one checkpoint / slot / parked / session-file path - so this reads q36_engine.cu and pins each path
to the one carrier (Engine::Sess::rope, a ConvRope; rope_level_test pins the carrier itself).  CPU only, no build.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "engines" / "qfn" / "src" / "qwen35" / "q36_engine.cu").read_text(encoding="utf-8")


def body(name: str) -> str:
    """The text of the first member function `name(` up to the next one at the same indent (good enough here)."""
    m = re.search(r"\n    [\w:<>*&\s]*\b" + re.escape(name) + r"\(.*?\{\n(.*?)\n    \}\n", SRC, re.S)
    if m is None:
        raise AssertionError(f"{name} not found")
    return m.group(1)


class RopeLevelPaths(unittest.TestCase):
    def test_no_bare_offset_left(self):
        # the picture offset lives only inside the carrier: a bare Sess::rdelta would be a path without the level
        self.assertNotRegex(SRC, r"\bss\.rdelta\b|\bb\.rdelta\b|\]\.rdelta\b")

    def test_the_device_words_carry_the_level(self):
        self.assertIn("ss.rope.word()", body("set_delta"))
        self.assertIn("rope.word()", body("run_rows"))
        self.assertIn("rope.word()", body("mtp_rows"))

    def test_copy_and_reset(self):
        self.assertIn("b.rope = a.rope", body("copy_session"))
        self.assertIn("rope.reset()", body("reset"))
        self.assertIn("rope.mrope = mrope", body("set_images"))
        self.assertIn("rope.mrope.clear()", body("clear_images"))

    def test_the_kernels_get_the_scaled_constants(self):
        self.assertIn("rope.args", body("layer"))
        self.assertIn("rope.args", body("yarn_move"))

    def test_every_write_is_prepared(self):
        req = body("request")
        self.assertLess(req.index("E.prepare(s, (int64_t) ids.size())"), req.index("E.process(ids.data() + reuse"))
        self.assertLess(req.index("room(E.pos + E.mtp_d + 1)"), req.index("E.spec_step("))
        self.assertLess(req.index("room(E.pos + 1)"), req.index("E.process(&one, 1"))
        self.assertIn("slot_room(", body("window_plain"))
        self.assertIn("slot_room(", body("window_mtp"))

    def test_a_move_takes_every_key_array(self):
        mv = body("yarn_move")
        self.assertIn("ss.kc.size()", mv)       # every state index: the attention layers and the MTP block's
        self.assertIn("ss.rope.level = 1", mv)


if __name__ == "__main__":
    unittest.main()
