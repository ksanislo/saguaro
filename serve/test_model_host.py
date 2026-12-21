"""serve/test_model_host.py - the model host end to end on CPU: `saguaro-model-toy` (the host over the toy family,
app/model_host/tests) driven by serve/model_host.py, then the whole server (serve/server.py) in front of it.

SAGUARO_MODEL_HOST_TOY names the binary (ctest sets it: host_e2e_py); without it the tests skip.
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

TOY = os.environ.get("SAGUARO_MODEL_HOST_TOY")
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


@unittest.skipUnless(TOY and Path(TOY).exists(), "SAGUARO_MODEL_HOST_TOY names no built saguaro-model-toy")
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
                     "SAGUARO_MODEL_HOST_TOY names no built saguaro-model-toy, or this Python has no jinja2")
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


if __name__ == "__main__":
    unittest.main()
