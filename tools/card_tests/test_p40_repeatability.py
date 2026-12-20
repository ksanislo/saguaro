#!/usr/bin/env python3
"""tools/card_tests/test_p40_repeatability.py - the batch's host-aware card rule, the cards-empty wait's batch
side (PLAN-gate-wait-cards-empty: the helper's own verdicts are tools/gate/test_cards.py's) and G1's prompt set,
CPU only: no server, no card (the dry-run reads the config and starts nothing; the wait's helper call is faked).
Run: python -m unittest tools.card_tests.test_p40_repeatability -v"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p40_repeatability as B   # noqa: E402


class GpuRule(unittest.TestCase):
    def test_paul_refuses_gpu0(self):
        for host in ("paul", "p40"):
            with self.assertRaises(SystemExit) as cm:
                B.gpu_guard({"gpu": [0]}, 1, False, False, host=host)
            self.assertIn("GPU 1 only", str(cm.exception))

    def test_paul_default_host_keeps_the_rule(self):
        with self.assertRaises(SystemExit):
            B.gpu_guard({"gpu": [0]}, 1, False, False)
        self.assertEqual(B.gpu_guard({"gpu": [1]}, 1, False, False), "")

    def test_other_hosts_run_on_the_configs_gpu(self):
        for host, gpu in (("mortar", [0]), ("mangonel", [0, 1, 2, 3]), ("mac", None)):
            cfg = {"gpu": gpu} if gpu is not None else {}
            self.assertEqual(B.gpu_guard(cfg, 1, False, True, host=host), "")


class CardsWait(unittest.TestCase):
    """PLAN-gate-wait-cards-empty: before each run's server starts, the batch waits on the shared helper
    tools/gate/cards.py for the config's cards to empty.  The helper's OWN verdicts are faked in
    tools/gate/test_cards.py; these pin the batch's side of the call - the --gpus it builds from the config, the
    NOTE when the tree has no helper, and the stop when the wait times out.  CPU only: the helper file and the
    subprocess are both faked, nothing runs and no card is read."""

    def test_the_gpus_are_the_configs_own(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tools" / "gate").mkdir(parents=True)
            (root / "tools" / "gate" / "cards.py").write_text("")
            seen = {}

            class FakeProc:
                returncode = 0

            def fake_run(cmd, **kw):
                seen["cmd"] = cmd
                return FakeProc()

            old_root, old_run = B.ROOT, B.subprocess.run
            B.ROOT, B.subprocess.run = root, fake_run
            try:
                B.cards_wait({"gpu": [0, 1, 2, 3]}, "py", 0)
                self.assertEqual(seen["cmd"][2:6], ["wait", "--gpus", "0,1,2,3", "--below-mib"])
                B.cards_wait({}, "py", 1)                    # no gpu in the config: the run's own card
                self.assertEqual(seen["cmd"][4], "1")
            finally:
                B.ROOT, B.subprocess.run = old_root, old_run

    def test_a_tree_without_the_helper_is_a_note_not_a_stop(self):
        with tempfile.TemporaryDirectory() as td:
            old_root = B.ROOT
            B.ROOT = Path(td)                                 # no tools/gate/cards.py under it
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    B.cards_wait({"gpu": [1]}, "py", 1)       # returns, does not raise
            finally:
                B.ROOT = old_root
            self.assertIn("NOTE", buf.getvalue())

    def test_a_timeout_stops_the_batch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tools" / "gate").mkdir(parents=True)
            (root / "tools" / "gate" / "cards.py").write_text("")

            class FakeProc:
                returncode = 1

            old_root, old_run = B.ROOT, B.subprocess.run
            B.ROOT, B.subprocess.run = root, lambda cmd, **kw: FakeProc()
            try:
                with self.assertRaises(SystemExit) as cm:
                    B.cards_wait({"gpu": [1]}, "py", 1)
                self.assertIn("did not empty", str(cm.exception))
            finally:
                B.ROOT, B.subprocess.run = old_root, old_run


class G1Prompts(unittest.TestCase):
    def test_g1_set_is_the_gates_fixed_set_and_deterministic(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate"))
        import g1
        a, b = B.prompts("g1"), B.prompts("g1")
        self.assertEqual([n for n, _ in a], list(g1.PROMPTS))
        self.assertEqual([B.content_text(t) for _n, t in a], [B.content_text(t) for _n, t in b])
        d = dict(a)
        self.assertGreater(len(d["120k"]), 120000 * 4)
        self.assertGreater(len(d["32k"]), 32000 * 4)
        self.assertTrue(any(p.get("type") == "image_url" for p in d["picture"]))

    def test_rp1_set_unchanged(self):
        self.assertEqual([n for n, _ in B.prompts()], ["p0", "p1", "p2", "p3", "p4"])


class ArmSkip(unittest.TestCase):
    """beta.10's P3 exit: arm B (give path off) on an elastic picture encoder without --vram-elastic - the server
    refuses the picture by design, so the probe is skipped, not a failed run."""
    PIC = [{"type": "image_url", "image_url": {"url": "data:,"}}]

    def cfg(self, arm, **kw):
        c, _ = B.apply_arm({"env": {"SAGUARO_ELASTIC_SLOTS_GIVE": "1"}, "args": [], "vision": {"elastic": True}, **kw},
                           arm)
        return c

    def test_give_off_arms_skip_the_picture(self):
        for arm in ("B", "D"):
            self.assertIn("refuses pictures", B.arm_skip(self.cfg(arm), arm, "picture", self.PIC))
            self.assertEqual(B.arm_skip(self.cfg(arm), arm, "short", "hello"), "")

    def test_the_other_arms_and_configs_ask_it(self):
        for arm in ("A", "C", "E"):
            self.assertEqual(B.arm_skip(self.cfg(arm), arm, "picture", self.PIC), "")
        self.assertEqual(B.arm_skip(self.cfg("B", vram_elastic=True), "B", "picture", self.PIC), "")
        c = self.cfg("B")
        c["args"] += ["--vram-elastic"]
        self.assertEqual(B.arm_skip(c, "B", "picture", self.PIC), "")
        c = self.cfg("B")
        c["vision"] = {"elastic": False}
        self.assertEqual(B.arm_skip(c, "B", "picture", self.PIC), "")

    def test_the_report_names_the_skip(self):
        import p40_repeatability_report as R
        runs = [{"arm": "B", "run": 1, "probes": [{"p": "short", "sha": "a", "text": "x"}],
                 "skipped": [{"p": "picture", "why": "no room"}]}]
        self.assertIn("skipped: arm B prompt picture - no room", R.render(runs))


class DryRun(unittest.TestCase):
    def run_main(self, host, gpu, extra=()):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "c.json"
            cfg.write_text(json.dumps({"gpu": gpu, "exe": "/x/saguaro-qfn"}))
            argv = ["--dry-run", "--out", str(Path(td) / "out"), "--host", host, *extra]
            old = os.environ.get("CFG")
            os.environ["CFG"] = str(cfg)
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = B.main(argv)
            finally:
                if old is None:
                    os.environ.pop("CFG", None)
                else:
                    os.environ["CFG"] = old
            return rc, buf.getvalue()

    def test_mortar_dry_run_on_gpu0(self):
        rc, out = self.run_main("mortar", [0], ("--prompt-set", "g1"))
        self.assertEqual(rc, 0)
        self.assertIn("the config's gpu [0]", out)
        for name in ("short", "32k", "120k", "picture"):
            self.assertIn(f"  {name}: ", out)

    def test_mangonel_dry_run_on_four_cards(self):
        rc, out = self.run_main("mangonel", [0, 1, 2, 3], ("--prompt-set", "g1"))
        self.assertEqual(rc, 0)
        self.assertIn("the config's gpu [0, 1, 2, 3]", out)

    def test_paul_dry_run_still_refuses_gpu0(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main("paul", [0], ("--prompt-set", "g1"))
        self.assertIn("never GPU 0", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
