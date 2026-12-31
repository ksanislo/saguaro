"""serve/test_fast_status.py - fast-status-145: the status answers never wait for work.

With SAGUARO_FAST_STATUS on, the status routes (/health, /status, /slots, /v1/models, /metrics) and the loading
page's /health read a snapshot the server refreshes in the background (serve/status_snapshot.py, LoadState's
refresher) instead of building their bodies in the request: no lock held during a read/load/tokenize/save, no
child process, no disk.  This module runs the plan's scenarios against the real serve.server on fake engines
(CPU only, no GPU, no card): 16 chats writing, one 300K-prompt read, one stuck engine, one load that runs on for
20 s on the loading page, and a 1 MB tokenize in parallel - 200 calls of every route in each, the slowest under
200 ms (400 ms on a busy machine; the numbers print).  Plus what the snapshot must not change: the bodies are
the live routes' own (payload methods), the snapshot follows a state change within a refresh, and with the
switch off everything answers live exactly as before.

    python -m unittest serve.test_fast_status -v
"""
from __future__ import annotations

import http.client
import json
import os
import statistics
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as SV  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent / "chat_template.jinja"
ROUTES = ["/health", "/status", "/slots", "/v1/models", "/metrics", "/v1/models?installed=1"]
CALLS = 200            # the plan's count: 200 calls of each route in every scenario
LIMIT_MS = 200.0       # ref/CHOLLA-API.md: under 200 ms in any state
BUSY_LIMIT_MS = 400.0  # the plan allows 400 on a busy test machine


class _FakeEngine:
    """The Engine protocol the Service uses, in three flavours (the measurement harness's, kept here).  The
    tokens are printable-ASCII byte ids - the range ByteTokenizer decodes without erroring."""

    max_context = 32768
    multi = 1
    can_pause = False
    info: dict = {}
    last: dict = {}

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def alive(self) -> bool:
        return True

    @staticmethod
    def _byte(i: int) -> int:
        return 32 + (i % 95)


class SlowWriteEngine(_FakeEngine):
    """Writes max_new tokens at tok_s, like an engine decoding (16 chats writing)."""

    def __init__(self, tok_s: float = 8.0):
        super().__init__()
        self.tok_s = tok_s

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        with self._lock:
            self.calls += 1
        self.last = {}
        n = min(max_new, 256)
        step = 1.0 / max(0.1, self.tok_s)
        for i in range(n):
            if cancel.is_set():
                return
            time.sleep(step)
            yield self._byte(i * 7 + self.calls)
        self.last = {"generated": n, "decode_ms": n * step * 1000, "prompt_ms": len(ids) * 0.3, "reused": 0}


class BigReadEngine(_FakeEngine):
    """"Reads" the prompt (sleeps read_s, the GPU prompt-read of a 300K prompt), then writes a few tokens."""

    def __init__(self, read_s: float = 3.0):
        super().__init__()
        self.read_s = read_s
        self.reading = threading.Event()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        with self._lock:
            self.calls += 1
        self.reading.set()
        deadline = time.monotonic() + self.read_s
        while time.monotonic() < deadline:
            if cancel.is_set():
                self.reading.clear()
                return
            time.sleep(0.05)
        self.reading.clear()
        for i in range(min(max_new, 8)):
            if cancel.is_set():
                return
            time.sleep(0.02)
            yield self._byte(i * 5 + self.calls)
        self.last = {"generated": 8, "decode_ms": 160.0, "prompt_ms": self.read_s * 1000, "reused": 0}


class StuckEngine(_FakeEngine):
    """The engine is stuck: generate() blocks until cancelled, yielding nothing."""

    def __init__(self):
        super().__init__()
        self.started = threading.Event()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        with self._lock:
            self.calls += 1
        self.started.set()
        while not cancel.is_set():
            time.sleep(0.1)
        return
        yield 0  # pragma: no cover - makes this a generator


def _make_svc(engine):
    tok = SV.ByteTokenizer()
    svc = SV.Service(engine, tok, ChatTemplate(TEMPLATE))
    svc.loop_guard = False          # (the fake tokens are not prose; the guard would end them as loops)
    return svc


def _limit() -> float:
    """200 ms, or the plan's 400 when the machine is busy (load over the core count)."""
    try:
        load = os.getloadavg()[0]
    except (OSError, AttributeError):
        load = 0.0
    busy = load > os.cpu_count()
    print(f"  machine: load {load:.1f} on {os.cpu_count()} cores - limit {BUSY_LIMIT_MS if busy else LIMIT_MS:.0f} ms")
    return BUSY_LIMIT_MS if busy else LIMIT_MS


def _poll_routes(base, calls: int = CALLS) -> dict:
    """`calls` GETs of every route, one thread each (HTTP/1.0 reconnects per request); {route: [(ms, status)]}."""
    out = {ep: [] for ep in ROUTES}
    lock = threading.Lock()

    def hit(ep):
        conn = http.client.HTTPConnection("127.0.0.1", base, timeout=30)
        try:
            for _ in range(calls):
                t0 = time.perf_counter()
                conn.request("GET", ep)
                r = conn.getresponse()
                r.read()
                ms = (time.perf_counter() - t0) * 1000
                with lock:
                    out[ep].append((ms, r.status))
        finally:
            conn.close()

    threads = [threading.Thread(target=hit, args=(ep,), daemon=True) for ep in ROUTES]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def _report(out: dict, label: str) -> float:
    print(f"  === {label} ===")
    worst = 0.0
    for ep in ROUTES:
        v = sorted(ms for ms, _ in out.get(ep, []))
        if not v:
            print(f"    {ep:26s} (no samples)")
            continue
        p50, p99, mx = statistics.median(v), v[min(len(v) - 1, int(len(v) * 0.99))], v[-1]
        worst = max(worst, mx)
        print(f"    {ep:26s} n={len(v):4d}  p50={p50:7.1f}  p99={p99:8.1f}  max={mx:8.1f} ms")
    return worst


def _start_chat(base, i: int, max_tokens: int = 256) -> threading.Thread:
    """One streaming chat (the plan's 16 writing); the thread ends when the answer does."""
    def chat():
        conn = http.client.HTTPConnection("127.0.0.1", base, timeout=120)
        body = json.dumps({"model": "m", "stream": True, "max_tokens": max_tokens,
                           "messages": [{"role": "user", "content": f"chat {i} " + "word " * 20}]})
        try:
            conn.request("POST", "/v1/chat/completions", body=body,
                         headers={"Content-Type": "application/json"})
            conn.getresponse().read()
        except Exception:  # noqa: BLE001 - a cut answer is fine here
            pass
        conn.close()
    t = threading.Thread(target=chat, daemon=True)
    t.start()
    return t


class TestStatusRoutesFast(unittest.TestCase):
    """The plan's scenarios: the routes stay under the limit while the work runs (switch on)."""

    def setUp(self):
        self._env = os.environ.get("SAGUARO_FAST_STATUS")
        os.environ["SAGUARO_FAST_STATUS"] = "1"
        self._servers = []

    def tearDown(self):
        if self._env is None:
            os.environ.pop("SAGUARO_FAST_STATUS", None)
        else:
            os.environ["SAGUARO_FAST_STATUS"] = self._env
        for httpd, svc in self._servers:
            httpd.shutdown()
            httpd.server_close()
            if svc.status_snapshot is not None:
                svc.status_snapshot.stop()
        self._servers = []

    def _serve(self, engine):
        svc = _make_svc(engine)
        httpd = SV.serve(svc, port=0)
        self._servers.append((httpd, svc))
        return svc, httpd, httpd.server_address[1]

    def test_writing_16_chats_and_tokenize(self):
        """16 chats writing and a 1 MB prompt tokenized in parallel: 200 calls of each route."""
        svc, httpd, base = self._serve(SlowWriteEngine())
        for i in range(16):
            _start_chat(base, i)
        time.sleep(0.5)   # let them get going
        stop = threading.Event()
        big = ("the quick brown fox jumps over the lazy dog. " * 30000)[:1_000_000]

        def tokenize():
            tok = SV.ByteTokenizer()
            while not stop.is_set():
                tok.encode(big, parse_special=True)

        tk = threading.Thread(target=tokenize, daemon=True)
        tk.start()
        try:
            out = _poll_routes(base)
        finally:
            stop.set()
        worst = _report(out, "writing + 1 MB tokenize")
        self.assertTrue(all(s == 200 for v in out.values() for _, s in v), "a route did not answer 200")
        self.assertLess(worst, _limit(), f"the slowest status answer was {worst:.1f} ms")

    def test_reading_300k_prompt(self):
        """One request whose engine reads a 300K prompt: 200 calls of each route while it reads."""
        svc, httpd, base = self._serve(BigReadEngine())
        _start_chat(base, 0, max_tokens=8)
        time.sleep(0.3)   # into the read
        out = _poll_routes(base)
        worst = _report(out, "300K prompt read")
        self.assertTrue(all(s == 200 for v in out.values() for _, s in v), "a route did not answer 200")
        self.assertLess(worst, _limit(), f"the slowest status answer was {worst:.1f} ms")

    def test_stuck_engine(self):
        """A request whose engine is stuck (no token, no end): 200 calls of each route."""
        svc, httpd, base = self._serve(StuckEngine())
        _start_chat(base, 0)
        time.sleep(0.3)
        out = _poll_routes(base)
        worst = _report(out, "stuck engine")
        self.assertTrue(all(s == 200 for v in out.values() for _, s in v), "a route did not answer 200")
        self.assertLess(worst, _limit(), f"the slowest status answer was {worst:.1f} ms")

    def test_loading_page_while_load_runs_on(self):
        """The loading page's /health while a load runs on (its log keeps landing): 200 calls, then the failure
        shows within a refresh."""
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "engine.log"
            log.write_text("", encoding="utf-8")
            state = SV.LoadState("m", log_path=str(log))
            httpd = SV.serve_loading(state, port=0)
            base = httpd.server_address[1]
            stop = threading.Event()

            def load_lines():   # the load's own log lines, for its whole 20 s (the test polls ~6 s of it)
                i = 0
                while not stop.is_set() and time.time() - state.t0 < 20.0:
                    try:
                        with open(log, "a", encoding="utf-8") as f:
                            f.write(f"INFO step {i}\n")
                            f.flush()
                    except OSError:
                        return
                    i += 1
                    time.sleep(0.2)

            th = threading.Thread(target=load_lines, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", base, timeout=30)
                v = []
                for _ in range(CALLS):
                    t0 = time.perf_counter()
                    conn.request("GET", "/health")
                    r = conn.getresponse()
                    r.read()
                    v.append(((time.perf_counter() - t0) * 1000, r.status))
                conn.close()
            finally:
                stop.set()
            ms = sorted(x for x, _ in v)
            print(f"  === loading page /health ===\n    n={len(ms)}  p50={statistics.median(ms):7.1f}  "
                  f"p99={ms[int(len(ms) * 0.99)]:8.1f}  max={ms[-1]:8.1f} ms")
            self.assertTrue(all(s == 503 for _, s in v), "the loading page must answer 503 while loading")
            self.assertLess(ms[-1], _limit(), f"the slowest /health was {ms[-1]:.1f} ms")
            # a load that fails says so on /health within a refresh (the supervisor takes a 200 as ready)
            state.fail("boom")
            deadline = time.time() + 2.0
            body = {}
            while time.time() < deadline:
                conn = http.client.HTTPConnection("127.0.0.1", base, timeout=5)
                conn.request("GET", "/health")
                r = conn.getresponse()
                body = json.loads(r.read())
                conn.close()
                if body.get("status") == "failed":
                    break
                time.sleep(0.05)
            self.assertEqual(body.get("status"), "failed", "the failed load never reached /health")
            httpd.shutdown()
            httpd.server_close()


class TestSnapshotMatchesLive(unittest.TestCase):
    """What the snapshot must not change: the same bodies, refreshed, and the switch off answers live."""

    def setUp(self):
        self._env = os.environ.get("SAGUARO_FAST_STATUS")
        self._servers = []

    def tearDown(self):
        if self._env is None:
            os.environ.pop("SAGUARO_FAST_STATUS", None)
        else:
            os.environ["SAGUARO_FAST_STATUS"] = self._env
        for httpd, svc in self._servers:
            httpd.shutdown()
            httpd.server_close()
            if svc.status_snapshot is not None:
                svc.status_snapshot.stop()
        self._servers = []

    def _serve(self, engine):
        svc = _make_svc(engine)
        httpd = SV.serve(svc, port=0)
        self._servers.append((httpd, svc))
        return svc, httpd, httpd.server_address[1]

    @staticmethod
    def _get(base, path) -> object:
        conn = http.client.HTTPConnection("127.0.0.1", base, timeout=10)
        conn.request("GET", path)
        r = conn.getresponse()
        body = json.loads(r.read())
        conn.close()
        return body

    def test_bodies_are_the_live_routes_own(self):
        """On, idle: every route's body equals the Service's payload method's - the snapshot and the live route
        cannot drift (the refresher may be at most one interval stale; idle state does not change)."""
        os.environ["SAGUARO_FAST_STATUS"] = "1"
        svc, httpd, base = self._serve(SlowWriteEngine())
        deadline = time.time() + 2.0
        while svc.status_snapshot.get() is None and time.time() < deadline:
            time.sleep(0.02)
        self.assertIsNotNone(svc.status_snapshot.get(), "the snapshot never landed")
        self.assertEqual(self._get(base, "/status"), svc.status_payload())
        self.assertEqual(self._get(base, "/slots"), svc.slots_payload())
        self.assertEqual(self._get(base, "/v1/models"), svc.models_payload())
        self.assertEqual(self._get(base, "/health"), svc.health_payload())

    def test_snapshot_follows_a_change(self):
        """On: a state change shows on /status within a refresh (the refresher is live, not a one-shot)."""
        os.environ["SAGUARO_FAST_STATUS"] = "1"
        svc, httpd, base = self._serve(SlowWriteEngine())
        deadline = time.time() + 2.0
        while svc.status_snapshot.get() is None and time.time() < deadline:
            time.sleep(0.02)
        with svc.status_lock:
            svc.status.update({"busy": True, "started": time.time()})   # (as run() writes it, line 8385)
        deadline = time.time() + 2.0
        body = {}
        while time.time() < deadline:
            body = self._get(base, "/status")
            if body.get("busy"):
                break
            time.sleep(0.05)
        self.assertTrue(body.get("busy"), "the snapshot never picked the change up")

    def test_switch_off_answers_live(self):
        """Off (the default): no snapshot, the routes answer live exactly as before."""
        os.environ.pop("SAGUARO_FAST_STATUS", None)
        svc, httpd, base = self._serve(SlowWriteEngine())
        self.assertIsNone(svc.status_snapshot, "the snapshot started with the switch off")
        self.assertEqual(self._get(base, "/status"), svc.status_payload())
        self.assertEqual(self._get(base, "/health"), svc.health_payload())


if __name__ == "__main__":
    unittest.main()