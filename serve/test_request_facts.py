"""serve/test_request_facts.py - request-facts-145: the facts a gateway acts on (ref/CHOLLA-API.md).

Step 1: the too-long refusal (400 context_length_exceeded) carries the request's sizes beside the envelope -
"prompt_tokens", "max_tokens" (as asked; left out when the request names none) and "limit" (the most prompt +
max_tokens may be) - on every answer path.  The refusal comes before anything is read or queued: also for a
request that arrives while the model is unloaded or loading, a known context refuses it at once - no load
started, no wait taken.  Against the mock engine, CPU only, no GPU, no pack.

    python -m unittest serve.test_request_facts -v
"""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import errors as errors_mod  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (CTX_SLACK, ByteTokenizer, ContextOverflow, MockEngine, Service,  # noqa: E402
                          serve)

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096
LIMIT = CTX - CTX_SLACK               # the most prompt + max_tokens may be (prepare's room cap)
BIG = "y" * (CTX + 5000)              # a prompt that overflows the context on its own


class HoldingEngine(MockEngine):
    """The first request holds the engine until `release` is set (heartbeats meanwhile); the later ones answer
    as usual - the queue is full while it holds, so a request behind it either waits or is refused before it."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.release, self.held, self.calls = threading.Event(), threading.Event(), 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls += 1
        if self.calls == 1:
            self.held.set()
            while not self.release.is_set() and not cancel.is_set():
                yield None
                time.sleep(0.02)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class ServedFacts(unittest.TestCase):
    """The server on the mock engine, a small context so a refusal is cheap to draw."""

    engine_cls = MockEngine

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = self.engine_cls(self.tok, "</think>\n\nhello", max_context=CTX)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.model_management = True
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        release = getattr(getattr(self, "engine", None), "release", None)
        if release is not None:
            release.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body, timeout=15):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def queued(self):
        with self.svc.status_lock:
            return self.svc.status.get("queued", 0)

    def overflow_bodies(self, budget):
        """-> [(path, body)] for the answer paths, each a prompt over the context.  `budget` is the output cap
        the request names (None: it names none) - each API's own field for it (Ollama's is options.num_predict)."""
        name = self.svc.model
        msgs = [{"role": "user", "content": BIG}]
        cap = {} if budget is None else {"max_tokens": budget}
        ocap = {} if budget is None else {"options": {"num_predict": budget}}
        return [("/v1/chat/completions", {"model": name, "messages": msgs, **cap}),
                ("/v1/messages", {"model": name, "messages": msgs, **cap}),
                ("/v1/responses", {"model": name, "input": BIG,
                                   **({} if budget is None else {"max_output_tokens": budget})}),
                ("/api/chat", {"model": name, "messages": msgs, "stream": False, **ocap}),
                ("/api/generate", {"model": name, "prompt": BIG, "stream": False, **ocap})]


class ContextFacts(ServedFacts):
    """The sizes the too-long 400 carries, on every answer path."""

    def test_too_long_carries_the_sizes(self):
        for path, body in self.overflow_bodies(8):
            with self.subTest(path=path):
                s, b = self.post(path, body)
                self.assertEqual(s, 400, b)
                err = b["error"]
                self.assertEqual(err["code"], "context_length_exceeded")
                self.assertEqual(err["saguaro_code"], "ERR-1")
                self.assertEqual(err["limit"], LIMIT)
                self.assertEqual(err["max_tokens"], 8)              # as asked
                self.assertGreater(err["prompt_tokens"], LIMIT)     # BIG overflows on its own

    def test_max_tokens_left_out_when_the_request_names_none(self):
        for path, body in self.overflow_bodies(None):
            with self.subTest(path=path):
                s, b = self.post(path, body)
                self.assertEqual(s, 400, b)
                err = b["error"]
                self.assertEqual(err["code"], "context_length_exceeded")
                self.assertEqual(err["limit"], LIMIT)
                self.assertGreater(err["prompt_tokens"], LIMIT)
                self.assertNotIn("max_tokens", err)                 # named by no request: left out, never guessed

    def test_a_prompt_that_fits_with_a_budget_over_it(self):
        s, b = self.post("/v1/chat/completions",
                         {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": CTX})
        self.assertEqual(s, 400, b)
        err = b["error"]
        self.assertEqual(err["code"], "context_length_exceeded")
        self.assertEqual(err["limit"], LIMIT)
        self.assertEqual(err["max_tokens"], CTX)                    # as asked, though it does not fit completely
        self.assertLess(err["prompt_tokens"], LIMIT)                # the prompt alone fits; the budget is what spills


class OverflowUnit(unittest.TestCase):
    """errors.from_exception carries the sizes off the exception - and only for ERR-1."""

    def test_the_fields_ride_the_envelope(self):
        e = ContextOverflow("too long", prompt_tokens=100, max_tokens=8, limit=LIMIT)
        err = errors_mod.from_exception(e)["error"]
        self.assertEqual((err["code"], err["saguaro_code"]), ("context_length_exceeded", "ERR-1"))
        self.assertEqual((err["prompt_tokens"], err["max_tokens"], err["limit"]), (100, 8, LIMIT))

    def test_a_value_not_known_is_left_out(self):
        err = errors_mod.from_exception(ContextOverflow("too long", prompt_tokens=100, limit=LIMIT))["error"]
        self.assertEqual((err["prompt_tokens"], err["limit"]), (100, LIMIT))
        self.assertNotIn("max_tokens", err)
        bare = errors_mod.from_exception(ContextOverflow("too long"))["error"]
        self.assertEqual(bare["code"], "context_length_exceeded")
        for f in ("prompt_tokens", "max_tokens", "limit"):
            self.assertNotIn(f, bare)

    def test_the_sizes_never_leak_onto_another_kind(self):
        class Stray(ValueError):                                    # a plain error that happens to carry a size
            code = "invalid_request"
            max_tokens = 999
        err = errors_mod.from_exception(Stray("bad"))["error"]
        self.assertEqual(err["saguaro_code"], "ERR-2")
        self.assertNotIn("max_tokens", err)


class RefusedBeforeTheQueue(ServedFacts):
    """The refusal comes before anything is read or queued: a too-long request is refused at once even with the
    engine held by another request - it never takes a place in the line."""

    engine_cls = HoldingEngine

    def test_refused_while_the_engine_is_held(self):
        done = {}

        def hold():
            done["r1"] = self.post("/v1/chat/completions",
                                   {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                                    "max_tokens": 8})
        t = threading.Thread(target=hold)
        t.start()
        self.assertTrue(self.engine.held.wait(5), "the first request should hold the engine")
        try:
            s, b = self.post("/v1/chat/completions",
                             {"model": self.svc.model, "messages": [{"role": "user", "content": BIG}],
                              "max_tokens": 8}, timeout=10)
            self.assertEqual(s, 400, b)
            self.assertEqual(b["error"]["code"], "context_length_exceeded")
            # the first request is still holding: this one was refused without waiting for it, and never queued
            self.assertFalse(self.engine.release.is_set())
            self.assertEqual(self.queued(), 0)
        finally:
            self.engine.release.set()
            t.join(10)
        self.assertEqual(done["r1"][0], 200, done["r1"])            # the holder answered once released


class RefusedWhileNotReady(ServedFacts):
    """A known context refuses a too-long request at once while the model is unloaded or loading: no load
    started, no wait taken.  A request that fits keeps the retryable 503 (#344)."""

    def test_refused_at_once_while_the_model_loads(self):
        self.engine.max_context = 0                                 # (a start under way has not reported its context)
        self.engine.known_ctx = CTX                                 # (the last known one still sizes the request)
        self.engine.starting = True
        s, b = self.post("/v1/chat/completions",
                         {"model": self.svc.model, "messages": [{"role": "user", "content": BIG}],
                          "max_tokens": 8}, timeout=10)
        self.assertEqual(s, 400, b)                                 # refused at once - not the 503, not a wait
        self.assertEqual(b["error"]["code"], "context_length_exceeded")
        self.assertEqual(b["error"]["limit"], LIMIT)
        s, b = self.post("/v1/chat/completions",                       # (a request that fits: the retryable 503)
                         {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": 8}, timeout=10)
        self.assertEqual(s, 503, b)
        self.assertIn("starting", b["error"]["message"])

    def test_refused_at_once_while_the_model_is_unloaded(self):
        self.engine.max_context = 0
        self.engine.known_ctx = CTX
        self.svc.unloaded = True
        s, b = self.post("/v1/chat/completions",
                         {"model": self.svc.model, "messages": [{"role": "user", "content": BIG}],
                          "max_tokens": 8}, timeout=10)
        self.assertEqual(s, 400, b)                                 # refused at once - no load started for it
        self.assertEqual(b["error"]["code"], "context_length_exceeded")
        self.assertEqual(b["error"]["limit"], LIMIT)
        self.assertGreater(b["error"]["prompt_tokens"], LIMIT)

    def test_unknown_context_still_answers_the_retryable_503(self):
        self.engine.max_context = 0                                 # (no known context: nothing to refuse against)
        s, b = self.post("/v1/chat/completions",
                         {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": 8}, timeout=10)
        self.assertEqual(s, 503, b)
        self.assertIn("starting", b["error"]["message"])


if __name__ == "__main__":
    unittest.main()