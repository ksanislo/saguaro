"""tools/card_tests/vram_giveway.py's pure parts on recorded readings: the hog's size and the verdict.  CPU only."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vram_giveway as vg  # noqa: E402


def card(state, cache, full=10240, free=3072, reserve=3072, others=0, takes=0):
    return {"dev": 0, "state": state, "cache_mib": cache, "cache_full_mib": full, "free_mib": free,
            "reserve_mib": reserve, "others_mib": others, "takes": takes}


class GivewayCard(unittest.TestCase):
    def test_card_of(self):
        m = {"engine": {"vram_giveway": [card("steady", 10240), {**card("steady", 5000), "dev": 1}]}}
        self.assertEqual(vg.card_of(m, 1)["cache_mib"], 5000)
        self.assertIsNone(vg.card_of({"engine": {}}, 0))

    def test_hog_takes_the_free_room_plus_the_extra(self):
        self.assertEqual(vg.hog_mib(card("steady", 10240, free=3500), 3072), 3584)   # 428 + 3072 -> whole pieces
        self.assertEqual(vg.hog_mib(card("steady", 10240, free=1000), 100), 256)     # at least one piece

    def test_pass(self):
        ok, line = vg.judge(card("steady", 10240), [card("others_grew", 7168, others=6000)],
                            [card("holding", 7168), card("room_free", 10240, takes=1)], 6144, 6144, True)
        self.assertTrue(ok, line)
        self.assertIn("gave 3072 MiB", line)

    def test_baseline_is_before_the_hog(self):
        # a display card gave at the start (start_short): the hog's give and the take-back are judged from there
        start = card("start_short", 8000)
        ok, line = vg.judge(start, [card("others_grew", 5000)], [card("room_free", 8000, takes=1)], 3072, 3072, True)
        self.assertTrue(ok, line)
        self.assertIn("gave 3000 MiB", line)

    def test_fails(self):
        full = card("steady", 10240)
        self.assertIn("never gave", vg.judge(full, [card("at_floor", 10240)], [], 6144, 6144, True)[1])
        self.assertIn("got 4096 of 6144", vg.judge(full, [card("others_grew", 900)], [], 4096, 6144, True)[1])
        self.assertIn("no answer", vg.judge(full, [card("others_grew", 7168)], [], 6144, 6144, False)[1])
        self.assertIn("did not take", vg.judge(full, [card("others_grew", 7168)], [card("holding", 7168)],
                                               6144, 6144, True)[1])


if __name__ == "__main__":
    unittest.main()


class Hog(unittest.TestCase):
    def test_the_hog_lets_go_when_its_stdin_closes(self):
        # the 12-03 mortar run: the hog never saw its stdin close (sys.stdin.closed stays False) and the run died on
        # TimeoutExpired.  A fake runtime (no GPU): the hog takes, holds, frees every piece and exits on EOF
        import subprocess
        import textwrap
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            shim = Path(d) / "shim.py"
            shim.write_text(textwrap.dedent(f"""
                import sys, ctypes
                sys.path.insert(0, {str(Path(vg.__file__).parent)!r})
                import vram_giveway as vg
                class RT:
                    freed = 0
                    def __getattr__(self, n):
                        if n.endswith("Free"):
                            def f(p): RT.freed += 1; return 0
                            return f
                        return lambda *a: 0
                vg._runtime = lambda: (RT(), "hip")
                rc = vg.hog(512, 0, 60)
                print("FREED", RT.freed, flush=True)
                sys.exit(rc)
            """))
            p = subprocess.Popen([sys.executable, str(shim)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            for line in p.stdout:
                if line.startswith("HOG holding"):
                    break
            vg.stop_hog(p)
            rest = p.stdout.read()
            p.stdout.close()
            self.assertEqual(p.returncode, 0)
            self.assertIn("HOG freed 512", rest)
            self.assertIn("FREED 2", rest)

    def test_engine_mode_lines(self):
        log = ("saguaro generate: expert cache mode: static, one allocation (no --vram-elastic, no VMM arena)\n"
               "saguaro generate: SAGUARO_VRAM_GIVEWAY: no segments for the expert cache: --batch\nother\n")
        m = vg.engine_mode(log)
        self.assertIn("static, one allocation", m)
        self.assertIn("no segments for the expert cache: --batch", m)
