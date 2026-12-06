"""The run config's "repeatable": true (bl33's opt-in testing mode): the engine's --repeatable, "parallel" not passed
on, and the mode's state for the server's /health capabilities."""
import contextlib
import io
import unittest

from serve.qfn_engine import StrataEngine, engine_args, parallel_args, repeatable_args


class RepeatableConfig(unittest.TestCase):
    def test_off_by_default(self):
        self.assertEqual(repeatable_args({}, []), [])
        self.assertEqual(repeatable_args({"repeatable": None}, []), [])
        self.assertEqual(repeatable_args({"repeatable": False}, []), [])
        self.assertEqual(repeatable_args({"repeatable": 1}, []), [])       # only the word true, as the other flags read it
        self.assertEqual(engine_args({"args": ["--pack", "p"]}), ["--pack", "p"])   # nothing is added to an ordinary config

    def test_true_adds_the_flag_and_says_so(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(repeatable_args({"repeatable": True}, []), ["--repeatable"])
        self.assertIn("repeatable", buf.getvalue())

    def test_the_args_own_flag_wins(self):
        self.assertEqual(repeatable_args({"repeatable": True}, ["--repeatable"]), [])

    def test_parallel_is_not_passed_on_under_repeatable(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(parallel_args({"repeatable": True, "parallel": 4}, []), [])
        self.assertIn("parallel", buf.getvalue())
        self.assertIn("repeatable", buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(parallel_args({"repeatable": True}, []), [])          # no "parallel": nothing to say
        self.assertEqual(buf.getvalue(), "")

    def test_parallel_still_works_without_repeatable(self):
        self.assertEqual(parallel_args({"parallel": 4}, []), ["--batch", "4"])

    def test_reaches_the_engine_arguments(self):
        args = engine_args({"args": ["--pack", "p"], "repeatable": True, "parallel": 4})
        self.assertIn("--repeatable", args)
        self.assertNotIn("--batch", args)

    def test_the_engine_carries_the_state_for_health(self):
        self.assertFalse(StrataEngine("x", ["--pack", "p"], lazy=True).repeatable)
        self.assertTrue(StrataEngine("x", ["--pack", "p", "--repeatable"], lazy=True).repeatable)


if __name__ == "__main__":
    unittest.main()