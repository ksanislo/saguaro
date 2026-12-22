"""serve/test_model_host.py - the model host end to end on CPU: `saguaro-model-toy` (the host over the toy family,
app/model_host/tests) driven by serve/model_host.py, then the whole server (serve/server.py) in front of it.

MODEL_HOST_TEST_TOY names the binary (ctest sets it: host_e2e_py); without it the tests skip.
Checked: greedy equals the toy's reference (toy_greedy, mirrored below), with drafting too; two requests at once;
a cancel ends its request and the host goes on; a continuation reuses the history; park + restore (resident 1);
the session dir across a restart; the server's chat completions, streaming and not, equal, two at once, and an
early-closed stream.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import model_host  # noqa: E402

TOY = os.environ.get("MODEL_HOST_TEST_TOY")
try:
    import jinja2  # noqa: F401  (the server's templates: the server half skips in a Python without it)
    HAVE_SERVER = True
except ImportError:
    HAVE_SERVER = False
M64 = (1 << 64) - 1


def mix(h: int, tok: int) -> int:
    h ^= (tok + 0x9E3779B97F4A7C15 + ((h << 6) & M64) + (h >> 2)) & M64
    h = (h * 0xff51afd7ed558ccd) & M64
    return h ^ (h >> 33)


def toy_greedy(prompt, n, stop=()):
    h = 0
    for t in prompt:
        h = mix(h, t)
    out = []
    for _ in range(n):
        t = (h >> 17) % 256
        out.append(t)
        if t in stop:
            break
        h = mix(h, t)
    return out


def run(engine, ids, n, sampling=None, cancel=None):
    ev = cancel or threading.Event()
    return [t for t in engine.generate(ids, n, sampling or {}, ev) if t is not None]


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class HostEngineTest(unittest.TestCase):
    def engine(self, **kw):
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 2, "draft": 3}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log))
        self.addCleanup(e.close)
        return e

    def test_greedy_drafting_two_cancel_continue(self):
        e = self.engine()
        self.assertEqual(e.multi, 2)
        self.assertEqual(e.family, "toy")
        p1, p2 = list(range(10, 40)), list(range(100, 117))
        self.assertEqual(run(e, p1, 40), toy_greedy(p1, 40))
        self.assertEqual(e.last["finish"], "length")
        self.assertGreater(e.last["drafts_accepted"], 0)
        out = {}
        th = [threading.Thread(target=lambda k, p: out.__setitem__(k, run(e, p, 60)), args=(k, p))
              for k, p in ((0, p1 + [7]), (1, p2))]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
        self.assertEqual(out[0], toy_greedy(p1 + [7], 60))
        self.assertEqual(out[1], toy_greedy(p2, 60))
        # a cancel: the request ends early, the host goes on
        cancel = threading.Event()
        got = []
        for t in e.generate(p2 + [1], 100000, {}, cancel):
            if t is not None:
                got.append(t)
            if len(got) == 5:
                cancel.set()
        self.assertLess(len(got), 100000)
        self.assertEqual(got, toy_greedy(p2 + [1], len(got)))
        # a generator left early: the slot drains, the next request is clean
        g = e.generate(p1, 50, {}, threading.Event())
        next(t for t in g if t is not None)
        g.close()
        # the continuation: the history is reused
        reply = run(e, p1, 12)
        nxt = p1 + reply + [3, 4, 5]
        self.assertEqual(run(e, nxt, 9), toy_greedy(nxt, 9))
        self.assertEqual(e.last["reused"], len(p1) + len(reply) - 1)
        self.assertEqual(e.last["mode"], "continue")
        # sampled + seeded: repeats
        s = {"temperature": 0.8, "seed": 42}
        self.assertEqual(run(e, p2, 20, s), run(e, p2, 20, s))

    def test_park_restore_and_session_dir(self):
        d = tempfile.mkdtemp()
        e = self.engine(parallel=1, resident=1, session_dir=d)
        h = [list(range(1, 20)), list(range(50, 81))]
        for turn in range(3):
            for c in range(2):
                r = run(e, h[c], 8)
                self.assertEqual(r, toy_greedy(h[c], 8))
                if turn:
                    self.assertGreater(e.last["reused"], 0)
                h[c] = h[c] + r + [9, 9]
        e.close()
        log = self.log.read_text()
        self.assertRegex(log, r"[1-9]\d* parked, [1-9]\d* restored")
        self.assertTrue(any(Path(d).glob("*.sgcv")))
        # a restart: the conversations come back from the session dir
        e2 = self.engine(parallel=1, resident=1, session_dir=d)
        self.assertEqual(run(e2, h[0], 6), toy_greedy(h[0], 6))
        self.assertEqual(e2.last["reused"], len(h[0]) - 3)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@unittest.skipUnless(TOY and Path(TOY).exists() and HAVE_SERVER,
                     "MODEL_HOST_TEST_TOY names no built saguaro-model-toy, or this Python has no jinja2")
class HostServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 2, "draft": 2,
               "tokenizer": "bytes", "model_name": "toy-64", "log": str(cls.dir / "engine.log")}
        (cls.dir / "cfg.json").write_text(json.dumps(cfg))
        cls.port = free_port()
        env = dict(os.environ, SAGUARO_SERVER_LOG="0")
        cls.proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(cls.dir / "cfg.json"),
                                     "--port", str(cls.port)], stdout=open(cls.dir / "server.log", "wb"),
                                    stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        end = time.time() + 60
        while time.time() < end:
            try:
                c = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=2)
                c.request("GET", "/health")
                body = json.loads(c.getresponse().read() or b"{}")
                if body.get("status") == "ok":
                    return
                if body.get("status") == "failed":
                    break
            except (OSError, ValueError):
                pass
            time.sleep(0.3)
        cls.tearDownClass()
        raise RuntimeError("the server did not come up: " + (cls.dir / "server.log").read_text()[-3000:])

    @classmethod
    def tearDownClass(cls):
        if cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(30)
            except subprocess.TimeoutExpired:
                cls.proc.kill()

    def chat(self, text, stream=False, n=24, early=False):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        body = {"model": "toy-64", "messages": [{"role": "user", "content": text}], "max_tokens": n,
                "temperature": 0, "stream": stream}
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        if not stream:
            m = json.loads(r.read())["choices"][0]["message"]   # (the default template opens a thinking block:
            return (m.get("reasoning_content") or "") + (m.get("content") or "")   #  the toy writes into it)
        out = ""
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            for ch in d.get("choices") or ():
                dl = ch.get("delta") or {}
                out += (dl.get("reasoning_content") or "") + (dl.get("content") or "")
            if early and len(out) >= 3:
                c.close()
                return out
        return out

    def test_chat(self):
        a = self.chat("hello there")
        self.assertTrue(a)
        self.assertEqual(self.chat("hello there", stream=True), a)
        out = {}
        th = [threading.Thread(target=lambda k: out.__setitem__(k, self.chat(k)), args=(k,))
              for k in ("first chat", "second chat")]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
        self.assertEqual(out["first chat"], self.chat("first chat"))
        self.assertEqual(out["second chat"], self.chat("second chat"))
        self.chat("a long one", stream=True, n=700, early=True)
        self.assertEqual(self.chat("hello there"), a)


# ---- NemoChonk TINY on a card (skips unless MODEL_HOST_TEST_BIN, MODEL_HOST_TEST_NC_PACK and MODEL_HOST_TEST_NC_RUN
# name the built saguaro-model, the tiny pack and nemochonk_model_run; the caller pins the card with
# CUDA_VISIBLE_DEVICES): the host's greedy equals nemochonk_model_run's on the same tokens.
HOST = os.environ.get("MODEL_HOST_TEST_BIN")
NC_PACK = os.environ.get("MODEL_HOST_TEST_NC_PACK")
NC_RUN = os.environ.get("MODEL_HOST_TEST_NC_RUN")


def nc_reference(prompt, n, draft=0):
    """nemochonk_model_run's greedy continuation (one read, then n decode tokens)."""
    with tempfile.NamedTemporaryFile("w", suffix=".tok", delete=False) as f:
        f.write(" ".join(str(t) for t in prompt))
    args = [NC_RUN, "--pack", NC_PACK, "--tokens", f.name, "--decode", str(n)]
    if draft:
        args += ["--draft", str(draft)]
    out = subprocess.run(args, capture_output=True, text=True, timeout=300)
    os.unlink(f.name)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    line = next(x for x in out.stdout.splitlines() if x.startswith("tokens:"))
    return [int(t) for t in line.split()[1:]]


@unittest.skipUnless(HOST and NC_PACK and NC_RUN, "no card run asked (MODEL_HOST_TEST_BIN / _NC_PACK / _NC_RUN)")
class HostNemoChonkTest(unittest.TestCase):
    def engine(self, **kw):
        cfg = {"engine": "model-host", "exe": HOST, "pack": NC_PACK, "devices": [0], "parallel": 2, "draft": 0}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log))
        self.addCleanup(e.close)
        return e

    P1 = [(i * 37 + 11) % 240 for i in range(48)]
    P2 = [(i * 53 + 5) % 240 for i in range(29)]

    def test_greedy_two_draft_cancel(self):
        ref1, ref2 = nc_reference(self.P1, 40), nc_reference(self.P2, 40)
        e = self.engine()
        self.assertEqual(e.family, "nemochonk")
        self.assertEqual(run(e, self.P1, 40), ref1, "solo greedy vs nemochonk_model_run")
        out = {}
        th = [threading.Thread(target=lambda k, p: out.__setitem__(k, run(e, p, 40)), args=(k, p))
              for k, p in ((1, self.P1), (2, self.P2))]
        for t in th:
            t.start()
        for t in th:
            t.join(120)
        self.assertEqual(out[1], ref1, "row 1 of two at once")
        self.assertEqual(out[2], ref2, "row 2 of two at once")
        cancel = threading.Event()
        got = []
        for t in e.generate(self.P2, 3000, {}, cancel):
            if t is not None:
                got.append(t)
            if len(got) == 6:
                cancel.set()
        self.assertEqual(e.last["finish"], "cancel")
        self.assertEqual(got[:6], ref2[:6])
        self.assertEqual(run(e, self.P1, 40), ref1, "after the cancel")
        e.close()
        d = self.engine(draft=3)
        self.assertEqual(run(d, self.P1, 40), nc_reference(self.P1, 40, draft=3), "drafting vs --draft 3")
        self.assertGreater(d.last["drafts_accepted"] or 0, 0)

    def test_continue_park_restore_save(self):
        sdir = tempfile.mkdtemp()
        e = self.engine(parallel=1, resident=1, session_dir=sdir)
        h = [list(self.P1), list(self.P2)]
        for turn in range(2):
            for c in range(2):
                r = run(e, h[c], 12)
                self.assertEqual(r, nc_reference(h[c], 12), f"turn {turn} conversation {c}")
                if turn:
                    self.assertGreater(e.last["reused"], 0)
                h[c] = h[c] + r + [7, 8, 9]
        e.close()
        self.assertRegex(self.log.read_text(), r"[1-9]\d* parked, [1-9]\d* restored")
        e2 = self.engine(parallel=1, resident=1, session_dir=sdir)
        r = run(e2, h[0], 12)
        self.assertEqual(r, nc_reference(h[0], 12), "after a restart, from the session dir")
        self.assertEqual(e2.last["reused"], len(h[0]) - 4)


# ---- NemoChonk TINY on gpu::fake's cards (CPU build; ctest's host_fake_cards_py sets MODEL_HOST_TEST_FAKE = the built
# saguaro-model-fake, MODEL_HOST_TEST_FAKE_PACK = the tiny pack, MODEL_HOST_TEST_NC_RUN = nemochonk_model_run): the
# layer split over two and four fake cards through the host and its driver - greedy equals one card's and
# nemochonk_model_run's, two at once, drafting, park / restore, the session dir; a card too small refuses by name.
FAKE = os.environ.get("MODEL_HOST_TEST_FAKE")
FAKE_PACK = os.environ.get("MODEL_HOST_TEST_FAKE_PACK")


def fake_reference(prompt, n, draft=0):
    with tempfile.NamedTemporaryFile("w", suffix=".tok", delete=False) as f:
        f.write(" ".join(str(t) for t in prompt))
    args = [NC_RUN, "--pack", FAKE_PACK, "--tokens", f.name, "--decode", str(n)]
    if draft:
        args += ["--draft", str(draft)]
    out = subprocess.run(args, capture_output=True, text=True, timeout=300)
    os.unlink(f.name)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    line = next(x for x in out.stdout.splitlines() if x.startswith("tokens:"))
    return [int(t) for t in line.split()[1:]]


@unittest.skipUnless(FAKE and FAKE_PACK and NC_RUN and Path(FAKE).exists(),
                     "no fake-card run asked (MODEL_HOST_TEST_FAKE / _FAKE_PACK / _NC_RUN)")
class HostFakeCardsTest(unittest.TestCase):
    P1 = [(i * 37 + 11) % 240 for i in range(48)]
    P2 = [(i * 53 + 5) % 240 for i in range(29)]

    def engine(self, cards=2, mib=1024, **kw):
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": list(range(cards)),
               "numa": [d // 2 for d in range(cards)], "p2p": [[0, 1], [2, 3]], "parallel": 2, "draft": 0,
               "max_context": 4096}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS=str(max(cards, 1)), MODEL_HOST_TEST_FAKE_MIB=str(mib))
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(e.close)
        return e

    def test_split_greedy_two_draft(self):
        ref1, ref2 = fake_reference(self.P1, 32), fake_reference(self.P2, 32)
        one = self.engine(cards=1)
        self.assertEqual(run(one, self.P1, 32), ref1, "one fake card vs nemochonk_model_run")
        one.close()
        for cards in (2, 4):
            e = self.engine(cards=cards)
            log = self.log.read_text()
            self.assertIn("layer-split", log)
            for c in range(cards):
                self.assertIn(f"card {c} (node {c // 2})", log)
            self.assertEqual(run(e, self.P1, 32), ref1, f"{cards} cards: solo greedy")
            out = {}
            th = [threading.Thread(target=lambda k, p: out.__setitem__(k, run(e, p, 32)), args=(k, p))
                  for k, p in ((1, self.P1), (2, self.P2))]
            for t in th:
                t.start()
            for t in th:
                t.join(240)
            self.assertEqual(out.get(1), ref1, f"{cards} cards: row 1 of two")
            self.assertEqual(out.get(2), ref2, f"{cards} cards: row 2 of two")
            e.close()
        d = self.engine(cards=2, draft=3)
        self.assertEqual(run(d, self.P1, 32), fake_reference(self.P1, 32, draft=3), "2 cards: drafting vs --draft 3")
        self.assertGreater(d.last["drafts_offered"] or 0, 0)   # the tiny pack's MTP head accepts none (the reference: 0 / 96)

    def test_split_park_restore_save(self):
        sdir = tempfile.mkdtemp()
        e = self.engine(cards=2, parallel=1, resident=1, session_dir=sdir)
        h = [list(self.P1), list(self.P2)]
        for turn in range(2):
            for c in range(2):
                r = run(e, h[c], 10)
                self.assertEqual(r, fake_reference(h[c], 10), f"turn {turn} conversation {c}")
                if turn:
                    self.assertGreater(e.last["reused"], 0)
                h[c] = h[c] + r + [7, 8, 9]
        e.close()
        self.assertRegex(self.log.read_text(), r"[1-9]\d* parked, [1-9]\d* restored")
        e2 = self.engine(cards=2, parallel=1, resident=1, session_dir=sdir)
        self.assertEqual(run(e2, h[0], 10), fake_reference(h[0], 10), "2 cards, after a restart")

    def test_small_card_refuses(self):
        with self.assertRaises(RuntimeError) as cm:
            self.engine(cards=2, mib=40)
        msg = str(cm.exception)
        self.assertIn("the cards do not hold the model", msg)
        self.assertRegex(msg, r"card [01] needs")
        self.assertIn("SHORT", self.log.read_text())


# ---- Glimmer TINY over several (host-seat) cards on the CPU build: MODEL_HOST_TEST_GLM_BIN = the CPU saguaro-model,
# MODEL_HOST_TEST_GLM_PACK = the tiny pack.  The layer split and exec's TP2 x 2 answer as one card does.
GLM_BIN = os.environ.get("MODEL_HOST_TEST_GLM_BIN")
GLM_PACK = os.environ.get("MODEL_HOST_TEST_GLM_PACK")


@unittest.skipUnless(GLM_BIN and GLM_PACK and Path(GLM_BIN).exists(), "no CPU Glimmer run asked (MODEL_HOST_TEST_GLM_*)")
class HostGlimmerCardsTest(unittest.TestCase):
    P = [(i * 37 + 11) % 200 for i in range(40)]

    def answer(self, **kw):
        cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": GLM_PACK, "parallel": 2, "draft": 0,
               "max_context": 2048, **kw}
        log = Path(tempfile.mkdtemp()) / "host.log"
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(log))
        try:
            return run(e, self.P, 24), log.read_text()
        finally:
            e.close()

    def test_split_and_tp_equal_one_card(self):
        one, _ = self.answer(devices=[0])
        split, log = self.answer(devices=[0, 1], layout="layer-split")
        self.assertEqual(split, one, "layer split over two")
        self.assertIn("layer-split", log)
        tp, log = self.answer(devices=[0, 1, 2, 3], numa=[0, 0, 1, 1], p2p=[[0, 1], [2, 3]])
        self.assertEqual(tp, one, "exec's TP2 x 2 over four")
        self.assertIn("tp-stages", log)


if __name__ == "__main__":
    unittest.main()
