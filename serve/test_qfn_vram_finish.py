"""A DONE / BDONE that says `vram` fails that request the #879 way (sent once more when nothing went out), not the
engine; and the engine's stdout ERR lines reach its log.

1.3.11 (grow-or-wait-1311): a slot whose context grow found no room is no longer ended mid-answer - the engine
waits (the give-way runs, the window retries; engines/qfn/src/program/generate.cpp's slot_grow_or_end, the
decision in strata/program/grow_wait.hpp), so a running answer's BDONE no longer says `ram`/`vram` for a grow
short.  What still reaches raise_bad_finish: a window that found no VRAM on its stage (end_slots_vram - the
window itself, not the K/V grow), the one case a wait can never answer (the RAM give-way exhausted with nothing
else holding memory and nothing of the request streamed yet - the clear error before any output), and the
admission refusals (_leave_slot's wait and its failure).  The driver's mapping below is unchanged."""
import queue
import tempfile
import threading
import unittest
from pathlib import Path

from serve.qfn_engine import EngineNonFinite, EngineOutOfRam, EngineOutOfVram, StrataEngine, engine_refusal, raise_bad_finish


class BadFinish(unittest.TestCase):
    def test_vram_is_its_own_error(self):
        with self.assertRaises(EngineOutOfVram) as c:
            raise_bad_finish("vram")
        self.assertIsInstance(c.exception, EngineNonFinite)   # Service.run's retry-once path
        self.assertIn("no free memory", str(c.exception))

    def test_nonfinite_unchanged(self):
        with self.assertRaises(EngineNonFinite) as c:
            raise_bad_finish("nonfinite")
        self.assertNotIsInstance(c.exception, EngineOutOfVram)

    def test_ram_is_the_servers_error(self):
        with self.assertRaises(EngineOutOfRam) as c:
            raise_bad_finish("ram")
        self.assertIsInstance(c.exception, EngineOutOfVram)   # the same retry-once, then 503
        self.assertIn("no RAM is left", str(c.exception))
        e = engine_refusal("no RAM is left to pin 300000 cells of context in slot 2")
        self.assertIsInstance(e, EngineOutOfRam)
        self.assertIn("300000 cells", str(e))
        self.assertNotIsInstance(engine_refusal("a token id is outside the vocabulary"), EngineNonFinite)

    def test_vram_refusal_says_vram(self):
        # P124e round 6: the grow's VRAM refusal never reaches the user as a RAM shortage
        e = engine_refusal("no VRAM is left for this request's context (546145 tokens): the card's expert cache "
                           "gave all it can")
        self.assertIsInstance(e, EngineOutOfVram)
        self.assertNotIsInstance(e, EngineOutOfRam)
        self.assertIn("no VRAM is left", str(e))
        self.assertNotIn("no RAM is left", str(e))

    def test_ordinary_finishes_pass(self):
        for f in ("stop", "length", "cancel", None):
            raise_bad_finish(f)


class ErrLinesLogged(unittest.TestCase):
    def test_err_line_goes_to_the_log(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "engine.log"
            eng = StrataEngine.__new__(StrataEngine)

            class Proc:
                stdout = iter(["T 5\n", "ERR verify: batch instantiate: out of memory (CUDA3, 2 MiB free)\n"])

            eng.proc, eng.lines, eng.slot_q = Proc(), queue.Queue(), []
            eng.log = open(p, "a", encoding="utf-8")
            t = threading.Thread(target=eng._pump)
            t.start()
            t.join(5)
            eng.log.close()
            text = p.read_text()
            self.assertIn("[saguaro] engine said: ERR verify: batch instantiate: out of memory (CUDA3, 2 MiB free)", text)
            self.assertNotIn("T 5", text)
            self.assertEqual(eng.last_err, "verify: batch instantiate: out of memory (CUDA3, 2 MiB free)")


if __name__ == "__main__":
    unittest.main()
