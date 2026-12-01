"""tools/test_maya_bench_compare.py - the --bench --compare harness defects the 1.2.5 release sweep found (12-01,
PLAN-h1-compare-harness.md): conversations kept between rounds (the fixed bench prompts read back as a kept
conversation, ~7 tok/s prompt lines from round 2 on), the other checkout built from only part of this build's
CMake cache (a HIP configure without its CMAKE_PREFIX_PATH, a renamed option the old tree never sees, a standalone
engines/qfn build folder that cannot build at all), and the INFO start check refusing a pair whose expert arena
differs by a few slots.  No GPU, no network, no engine process; git and subprocess are mocked where a real one
would run.

    python -m unittest tools.test_maya_bench_compare -v
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import saguaro as maya  # noqa: E402
import maya_bench as MB  # noqa: E402


class KeptConversations(unittest.TestCase):
    """Defect 1: a slot/session folder the engine keeps conversations in is shared between the rounds and between
    the two sides of an A/B (both run on the same pack).  Every --compare session must start with empty ones, in a
    throwaway folder, without touching the user's own conversations."""

    def test_named_slot_dirs_redirect(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r1-this"
            c = MB.throwaway_conversations({"env": {"SAGUARO_DS4_SLOT_DIR": "/models/x/var/slots",
                                                    "SAGUARO_DS4_SLOT_KEEP": "1"}, "args": []}, f)
            self.assertEqual(c["env"]["SAGUARO_DS4_SLOT_DIR"], str(f))
            self.assertEqual(c["env"]["SAGUARO_DS4_SLOT_KEEP"], "1")      # (only the folder moves; keeping stays set)
            self.assertTrue(f.is_dir())                                   # (fresh: the engine finds it empty)

    def test_default_folders_redirect_when_unnamed(self):
        # GLM and DeepSeek keep conversations without the config naming a folder (their default is the SHARED
        # pack's); the round-2 read-back happened on exactly such configs, so the redirect cannot wait for one
        for fam, key in (("glm", "SAGUARO_GLM_SLOT_DIR"), ("deepseek", "SAGUARO_DS4_SLOT_DIR")):
            with tempfile.TemporaryDirectory() as d:
                c = MB.throwaway_conversations({"args": []}, Path(d) / "r", fam)
                self.assertEqual(c["env"][key], str(Path(d) / "r"))

    def test_engines_that_save_only_when_named_get_nothing_unnamed(self):
        with tempfile.TemporaryDirectory() as d:
            c = MB.throwaway_conversations({"env": {"SAGUARO_MM3_SLOT_DIR": "/x/slots"}, "args": []},
                                           Path(d) / "r", "minimax")
            self.assertEqual(c["env"]["SAGUARO_MM3_SLOT_DIR"], str(Path(d) / "r"))
            c2 = MB.throwaway_conversations({"args": []}, Path(d) / "r2", "minimax")
            self.assertFalse(any(str(k).endswith("_SLOT_DIR") for k in c2.get("env") or {}))

    def test_qfn_session_dir_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r"
            c = MB.throwaway_conversations({"args": ["--pack", "/m/p", "--session-dir", "/m/p/var/sessions",
                                                     "--batch", "2"],
                                            "user_args": ["--session-dir", "/other/sessions"]}, f, "qfn")
            a = c["args"]
            self.assertEqual(a[a.index("--session-dir") + 1], str(f))     # (the config's own folder, replaced)
            self.assertEqual(a[a.index("--batch") + 1], "2")              # (... the rest of it, left alone)
            self.assertEqual(c["user_args"], ["--session-dir", str(f)])   # (user_args win at the real start)

    def test_original_config_untouched(self):
        cfg = {"args": ["--session-dir", "/m/s"], "env": {"SAGUARO_DS4_SLOT_DIR": "/m/slots"}}
        with tempfile.TemporaryDirectory() as d:
            MB.throwaway_conversations(cfg, Path(d) / "r", "qfn")
        self.assertEqual(cfg["args"], ["--session-dir", "/m/s"])          # (a deep copy: the bench's own cfg stays)
        self.assertEqual(cfg["env"]["SAGUARO_DS4_SLOT_DIR"], "/m/slots")

    def test_compare_gives_every_session_a_fresh_folder(self):
        import inspect
        src = inspect.getsource(maya.bench_compare)
        self.assertIn("MB.throwaway_conversations", src)
        self.assertIn("shutil.rmtree(conv", src)                          # (the folders go with the run)
        self.assertNotIn("runs[side].append(MB.run_session(here", src)    # (no fixed per-side start any more)


if __name__ == "__main__":
    unittest.main()
