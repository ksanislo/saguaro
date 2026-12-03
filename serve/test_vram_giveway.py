"""SAGUARO_VRAM_GIVEWAY in the shared server: an engine's GIVEWAY lines (GLM's pump here; QFN's driver has its own,
engines/qfn/serve/test_vram.py) land in the engine's info - /metrics' engine.vram_giveway - newest per card, never in
a request's line queue, and /metrics/prometheus carries them as maya:vram_giveway_* gauges per card."""
from __future__ import annotations

import queue
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LINE = ("GIVEWAY dev=0 state=others_grew cache_mib=6000 cache_full_mib=9000 cache_min_mib=800 slots=0 slots_full=0 "
        "free_mib=2900 total_mib=16304 reserve_mib=3072 others_mib=4100 hold_s=45 hold_left_s=0 gives=2 takes=1 "
        "gave_mib=3000 took_mib=0 moved=0 via=elastic_pool sampler=amdgpu top=900:game:4000\n")


class GlmPump(unittest.TestCase):
    def test_lines_go_to_info(self):
        e = StrataEngine.__new__(StrataEngine)   # (no process: only the pump's routing)
        e.proc = mock.Mock()
        e.proc.stdout = iter([LINE, LINE.replace("dev=0", "dev=1"), LINE.replace("cache_mib=6000", "cache_mib=9000"),
                              "T 7\n"])
        e.info, e.vram, e.multi, e.ended = {}, [], False, False
        e._routes, e._routes_lock = {}, __import__("threading").Lock()
        q = queue.Queue()
        e.lines = q
        e._pump()
        cards = e.info["vram_giveway"]
        self.assertEqual([c["dev"] for c in cards], [0, 1])
        self.assertEqual(cards[0]["cache_mib"], 9000)
        self.assertEqual(cards[0]["top"], [{"pid": 900, "name": "game", "mib": 4000}])
        self.assertEqual(q.get_nowait(), "T 7\n")
        self.assertIsNone(q.get_nowait())


class Prometheus(unittest.TestCase):
    def test_gauges_per_card(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.assertNotIn("vram_giveway", svc.prometheus())
        from serve.qfn_engine import parse_giveway
        svc.engine.info = {"vram_giveway": [parse_giveway(LINE), parse_giveway(LINE.replace("dev=0", "dev=1"))]}
        prom = svc.prometheus()
        self.assertIn('maya:vram_giveway_cache_mib{dev="0"} 6000', prom)
        self.assertIn('maya:vram_giveway_cache_full_mib{dev="1"} 9000', prom)
        self.assertIn('maya:vram_giveway_gives_total{dev="0"} 2', prom)
        self.assertEqual(prom.count("# TYPE maya:vram_giveway_cache_mib gauge"), 1)


if __name__ == "__main__":
    unittest.main()
