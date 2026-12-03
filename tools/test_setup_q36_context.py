"""tools/test_setup_q36_context.py - the Qwen3.6-35B-A3B (q36 engine) contexts the setup offers and what a config
carries for each (saguaro.py Q36_CONTEXTS / q36_context_args, ROADMAP-qwen36-35b P4): QFN's list up to 1M, no rope
flag inside the trained 262144, QFN's YaRN flags past it with the factor as computed, SAGUARO_YARN_ELASTIC=1 always,
and the sizes the engine is not set up for refused.  The flags must be ones the engine parses (q36_engine.cu run()).
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402

ENGINE = ROOT / "engines" / "qfn" / "src" / "qwen35" / "q36_engine.cu"


class Q36Context(unittest.TestCase):
    def test_offers_one_million(self):
        self.assertIn(1048576, maya.Q36_CONTEXTS)
        self.assertIn(524288, maya.Q36_CONTEXTS)
        self.assertEqual(max(maya.Q36_CONTEXTS), 1048576)

    def test_inside_the_trained_context_no_rope_flag(self):
        for ctx in (32768, 65536, 262144):
            args, env = maya.q36_context_args(ctx)
            self.assertEqual(args, ["--max-context", str(ctx)])
            self.assertEqual(env, {"SAGUARO_YARN_ELASTIC": "1"})

    def test_past_it_qfns_yarn_flags(self):
        args, env = maya.q36_context_args(1048576)
        self.assertEqual(args[args.index("--rope-scaling") + 1], "yarn")
        self.assertEqual(args[args.index("--rope-scale") + 1], "4")
        self.assertEqual(args[args.index("--yarn-orig-ctx") + 1], "262144")
        self.assertEqual(env["SAGUARO_YARN_ELASTIC"], "1")
        self.assertEqual(maya.q36_context_args(524288)[0][maya.q36_context_args(524288)[0].index("--rope-scale") + 1], "2")
        a384 = maya.q36_context_args(393216)[0]
        self.assertEqual(a384[a384.index("--rope-scale") + 1], "1.5")   # never rounded

    def test_sizes_it_is_not_set_up_for(self):
        for bad in (100, 300000, 2097152):
            with self.assertRaises(ValueError):
                maya.q36_context_args(bad)

    def test_the_engine_parses_every_flag(self):
        src = ENGINE.read_text(encoding="utf-8")
        for ctx in maya.Q36_CONTEXTS:
            for flag in maya.q36_context_args(ctx)[0]:
                if flag.startswith("--"):
                    self.assertRegex(src, re.escape(f'a == "{flag}"'), flag)
        self.assertIn("SAGUARO_YARN_ELASTIC", src)


if __name__ == "__main__":
    unittest.main()
