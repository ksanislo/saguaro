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

    def test_fails(self):
        full = card("steady", 10240)
        self.assertIn("never gave", vg.judge(full, [card("at_floor", 10240)], [], 6144, 6144, True)[1])
        self.assertIn("got 4096 of 6144", vg.judge(full, [card("others_grew", 900)], [], 4096, 6144, True)[1])
        self.assertIn("no answer", vg.judge(full, [card("others_grew", 7168)], [], 6144, 6144, False)[1])
        self.assertIn("did not take", vg.judge(full, [card("others_grew", 7168)], [card("holding", 7168)],
                                               6144, 6144, True)[1])
        self.assertIn("not at its full size", vg.judge(card("no_room", 9000), [], [], 0, 0, True)[1])


if __name__ == "__main__":
    unittest.main()
