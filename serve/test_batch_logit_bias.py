"""batch-logit-bias (Ken 12-19, "support them"): a request's logit_bias in a batch slot.

The server no longer refuses a bias because the engine answers in batch slots (every QFN request is a slot's,
PLAN-p3-delete-solo-session); it still refuses an engine whose INFO lacks logit_bias=1, and a slot's list past
SLOT_BIAS_MAX (1024) entries - a 400 before anything is sent, never truncated.  The request's bias rides its BGEN line
as the same ` logit_bias=<id>:<bias>,...` key engine_key builds (ids ascending, %.9g, -100 a ban), and the engine's own
refusal of the key (ERR logit_bias: <reason>) reaches the client as that reason, not as a slot wait."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import logit_bias as bias_api  # noqa: E402
from serve import qfn_engine as QE  # noqa: E402
from serve.test_lone_in_main import FAKE  # noqa: E402

# the lone_in_main fake, noting each BGEN's keys (the tokens between max_new and the ids) and refusing a line whose
# logit_bias names id 999999 the way the engine refuses a bad key (BQ <slot> 0, then ERR logit_bias: <reason>)
NOTE = 'note(f"{f[0]} {where} {ids[0]} {len(ids)}")'
assert NOTE in FAKE
KEYED = FAKE.replace(
    "        if b:\n",
    "        if b and any(k.startswith('logit_bias=') and '999999:' in k for k in f[2:-1]):\n"
    "            note('REFUSED ' + ' '.join(f[2:-1]))\n"
    "            print('BQ -1 0', flush=True)\n"
    "            print('ERR logit_bias: logit_bias ID outside vocabulary, duplicated, or missing \\':\\'', flush=True)\n"
    "            continue\n"
    "        if b:\n", 1).replace(NOTE, NOTE + "; note('KEYS ' + ' '.join(f[2:-1]))", 1)
SAYS = "mtp=1+slot_drafts=0+logit_bias=1"


def engine(info=None, batch=2):
    return types.SimpleNamespace(info={"logit_bias": 1} if info is None else info, batch=batch)


class ValidateRequest(unittest.TestCase):
    def test_a_batch_engine_takes_the_bias(self):
        got = bias_api.validate_request({"logit_bias": {"7": -100, "42": 2.5}}, engine(), None)
        self.assertEqual(got, {7: -100.0, 42: 2.5})

    def test_an_engine_without_biases_is_still_refused(self):
        for batch in (0, 2):
            with self.assertRaises(ValueError) as cm:
                bias_api.validate_request({"logit_bias": {"7": 1}}, engine(info={}, batch=batch), None)
            self.assertIn("does not support token biases", str(cm.exception))

    def test_no_bias_is_fine_anywhere(self):
        self.assertEqual(bias_api.validate_request({}, engine(info={}), None), {})
        self.assertEqual(bias_api.validate_request({"logit_bias": {}}, engine(info={}), None), {})

    def test_the_slot_bound(self):
        ok = {str(i): -100 for i in range(bias_api.SLOT_BIAS_MAX)}
        self.assertEqual(len(bias_api.validate_request({"logit_bias": ok}, engine(), None)), 1024)
        over = {str(i): -100 for i in range(bias_api.SLOT_BIAS_MAX + 1)}
        with self.assertRaises(ValueError) as cm:
            bias_api.validate_request({"logit_bias": over}, engine(), None)
        self.assertIn("1025 entries", str(cm.exception))
        self.assertIn("at most 1024", str(cm.exception))
        self.assertIn("not truncated", str(cm.exception))
        # an engine without batch slots (none today for QFN; the bound is the slots') is not bounded here
        self.assertEqual(len(bias_api.validate_request({"logit_bias": over}, engine(batch=0), None)), 1025)

    def test_the_bound_matches_the_engine(self):
        hdr = (ROOT / "engines/qfn/include/strata/core/logit_bias.hpp").read_text(encoding="utf-8")
        self.assertIn(f"inline constexpr int kSlotLogitBiasMax = {bias_api.SLOT_BIAS_MAX};", hdr)
        self.assertEqual(QE.StrataEngine.logit_bias_max, bias_api.SLOT_BIAS_MAX)


class CheckRequest(unittest.TestCase):
    """Service.check_request: an engine with a slot bound (the QFN engine's logit_bias_max) answers a longer list with
    a 400 before anything is sent - ignore_eos' bans counted; an engine without the attribute is unchanged.  (A small
    bound on the mock engine: the bound is the engine's attribute, the byte tokenizer's vocabulary is short.)"""

    def svc(self, cap):
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        if cap is not None:
            svc.engine.logit_bias_max = cap
        return svc

    def test_over_the_bound_is_a_400(self):
        svc = self.svc(4)
        with self.assertRaises(ValueError) as cm:
            svc.check_request({"logit_bias": {str(i): 1 for i in range(65, 70)}})
        self.assertEqual(str(cm.exception), "logit_bias: 5 entries - a batch slot takes at most 4 (the request is "
                                            "refused, not truncated)")
        req = {"logit_bias": {str(i): 1 for i in range(65, 69)}}
        svc.check_request(req)                                     # the bound itself is taken
        self.assertEqual(len(req["logit_bias"]), 4)

    def test_ignore_eos_bans_count(self):
        svc = self.svc(4)
        ends = sorted(svc.stop_ids | svc.eos_ids)
        n = 4 - len(ends) + 1                                      # the client's list fits, with the bans it does not
        self.assertGreaterEqual(n, 1)
        with self.assertRaises(ValueError):
            svc.check_request({"ignore_eos": True, "max_tokens": 8, "logit_bias": {str(65 + i): 1 for i in range(n)}})

    def test_no_bound_no_refusal(self):
        req = {"logit_bias": {str(i): 1 for i in range(65, 165)}}
        self.svc(None).check_request(req)
        self.assertEqual(len(req["logit_bias"]), 100)


class SlotLine(unittest.TestCase):
    """The request's bias on its slot's BGEN line, through the driver's real generate() (validate_request included)."""

    def start(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, self.log = Path(tmp.name) / "fake.py", Path(tmp.name) / "log"
        script.write_text(KEYED, encoding="utf-8")
        self.log.touch()
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), "--says", SAYS, "--lag", "0.01",
                                                       *cmd[1:]], **kw)), contextlib.redirect_stdout(io.StringIO()):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(self.log)])
        self.addCleanup(self.eng.unload)
        self.assertEqual(self.eng.info.get("logit_bias"), 1)
        self.assertTrue(self.eng.batch)
        return self.eng

    def run_one(self, eng, sampling, new=4):
        out = []
        with contextlib.redirect_stdout(io.StringIO()):
            for t in eng.generate([1] + [7] * 9, new, sampling, threading.Event()):
                if t is not None:
                    out.append(t)
        return out

    def keys(self):
        return [ln[5:] for ln in self.log.read_text().splitlines() if ln.startswith("KEYS ")]

    def test_the_key_rides_the_slot_line(self):
        eng = self.start()
        self.assertEqual(len(self.run_one(eng, {"temperature": 0, "logit_bias": {42: 2.5, 7: -100.0}})), 4)
        self.assertEqual(len(self.run_one(eng, {"temperature": 0.7, "logit_bias": {9: -99.99999}})), 4)
        self.assertEqual(len(self.run_one(eng, {"temperature": 0.7})), 4)
        k = self.keys()
        self.assertEqual(len(k), 3, k)
        self.assertIn("logit_bias=7:-100,42:2.5", k[0].split())             # ids ascending, -100 the ban
        self.assertIn("logit_bias=9:-99.99999", k[1].split())               # nine digits: not rounded to a ban
        self.assertFalse([x for x in k[2].split() if x.startswith("logit_bias")], k[2])   # none asked: no key
        # the key is engine_key's, byte for byte
        self.assertIn(bias_api.engine_key({42: 2.5, 7: -100.0}).strip(), k[0].split())

    def test_the_engines_refusal_reaches_the_client(self):
        eng = self.start()
        with self.assertRaises(ValueError) as cm:
            self.run_one(eng, {"logit_bias": {999999: 1.0}})
        self.assertIn("logit_bias", str(cm.exception))
        self.assertIn("outside vocabulary", str(cm.exception))
        self.assertTrue([ln for ln in self.log.read_text().splitlines() if ln.startswith("REFUSED ")])
        self.assertEqual(len(self.run_one(eng, {"logit_bias": {5: 1.0}})), 4)   # the engine serves on


if __name__ == "__main__":
    unittest.main()
