"""serve/test_request_facts.py - request-facts-145: the facts a gateway acts on (ref/CHOLLA-API.md).

Step 1: the too-long refusal (400 context_length_exceeded) carries the request's sizes beside the envelope -
"prompt_tokens", "max_tokens" (as asked; left out when the request names none) and "limit" (the most prompt +
max_tokens may be) - on every answer path.  The refusal comes before anything is read or queued: also for a
request that arrives while the model is unloaded or loading, a known context refuses it at once - no load
started, no wait taken.

Step 2: every 5xx - however built - and every stream's error event carry the request's own "started" fact:
false while no token of the prompt is read and none written, true from the first one read or written, unknown
= true.

Step 3: POST /v1/messages/count_tokens - Anthropic's counter on families.count_tokens: an Anthropic Messages
body in, {"input_tokens": n} out, the same template as the real /v1/messages request renders, the door's key
/v1/messages' own, and nothing waited for: a request in flight holds the engine, the counter answers anyway.

Step 4: X-Saguaro-Client - the client's own name, up to 32 characters [A-Za-z0-9._-]: the Monitor's rows show
it beside the request and the request's log line names it; display and log only, never rights or order, and
anything that is not the name is ignored.

Against the mock engine, CPU only, no GPU, no pack.

    python -m unittest serve.test_request_facts -v
"""
from __future__ import annotations

import contextlib
import io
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
from serve.server import (CTX_SLACK, ByteTokenizer, ContextOverflow, EngineDied, MockEngine, Service,  # noqa: E402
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

    def post(self, path, body, timeout=15, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def get(self, path, timeout=15):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read())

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


class DyingEngine(MockEngine):
    """A mock engine that dies where the test says - before the read starts, mid-read (after reporting the read
    the way a PP line does), or mid-answer (after the answer's tokens).  request-facts-145 step 2: the "started"
    fact a 5xx carries tells which of these the request was cut at."""

    dies_at = "before_read"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._tls = threading.local()          # (the read hooks Service._answer installs land here)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if self.dies_at == "before_read":
            raise EngineDied("the engine died before the read")
        if self.dies_at == "during_read":
            on_read = getattr(self._tls, "on_read", None)
            if on_read is not None:
                on_read(len(ids))              # the prompt read, as the drivers' PP lines report it
            raise EngineDied("the engine died mid-read")
        for t in self.script[:-1]:             # the answer's own tokens (its end token left out)...
            yield t
        raise EngineDied("the engine died mid-answer")


class StartedFacts(ServedFacts):
    """Every 5xx carries the request's own "started" fact (CHOLLA-API "Errors"): false while nothing of the prompt
    is read and nothing written (another host may take it), true from the first token read or written."""

    engine_cls = DyingEngine

    def started_503(self, dies_at):
        self.engine.dies_at = dies_at
        # max_tokens well over the script's length: the slice's own cap never stops the engine before it dies
        s, b = self.post("/v1/chat/completions",
                         {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": 100}, timeout=10)
        self.assertEqual(s, 503, b)
        self.assertEqual(b["error"]["saguaro_code"], "ERR-14")
        return b["error"]["started"]

    def test_dies_before_the_read_is_not_started(self):
        self.assertIs(self.started_503("before_read"), False)

    def test_dies_mid_read_is_started(self):
        self.assertIs(self.started_503("during_read"), True)

    def test_dies_mid_answer_is_started(self):
        self.assertIs(self.started_503("during_answer"), True)


class StartedWhileLoading(ServedFacts):
    """A request that arrives while the model is loading gets the retryable 503 with "started": false - nothing of
    its prompt has been read, so another host may take it."""

    def test_loading_503_is_not_started(self):
        self.engine.max_context = 0                                # (a start under way has not reported its context)
        self.engine.known_ctx = CTX                                # (the last known one still sizes the request)
        self.engine.starting = True
        s, b = self.post("/v1/chat/completions",
                         {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": 8}, timeout=10)
        self.assertEqual(s, 503, b)
        self.assertIn("starting", b["error"]["message"])
        self.assertIs(b["error"]["started"], False)                # (the engine never read a token of it)


class StartedWaitExpired(ServedFacts):
    """A request whose own deadline (max_wait_s) runs out while it waits for the engine gets the retryable
    wait_expired 503 (ERR-10) - and it never read a token of its prompt, so "started" is false."""

    engine_cls = HoldingEngine

    def test_wait_expired_503_is_not_started(self):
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
                             {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 8, "max_wait_s": 0.5}, timeout=15)
            self.assertEqual(s, 503, b)
            self.assertEqual(b["error"]["saguaro_code"], "ERR-10")
            self.assertIs(b["error"]["started"], False)        # (it waited in the line: never read a token)
        finally:
            self.engine.release.set()
            t.join(10)


class StartedWhileStopping(ServedFacts):
    """A request the server's stop cuts - still waiting, the engine never read for it - gets the retryable 503
    that says the server is shutting down, with "started": false (another host may take it)."""

    def test_stopping_503_is_not_started(self):
        self.svc.stopping = True
        self.svc.stop_why = "the server is shutting down"
        s, b = self.post("/v1/chat/completions",
                         {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": 8}, timeout=10)
        self.assertEqual(s, 503, b)
        self.assertEqual(b["error"]["saguaro_code"], "ERR-7")
        self.assertIs(b["error"]["started"], False)            # (the stop cut it before the engine read it)


class StartedUnit(unittest.TestCase):
    """errors.stamp_started - the one place that puts the "started" fact on a 5xx (CHOLLA-API "Errors")."""

    def test_a_5xx_status_stamps_it(self):
        body = errors_mod.envelope(errors_mod.MODEL_LOADING, "x")
        errors_mod.stamp_started(body, status=503, started=False)
        self.assertIs(body["error"]["started"], False)
        errors_mod.stamp_started(body, status=503, started=True)
        self.assertIs(body["error"]["started"], True)

    def test_unknown_is_true(self):
        body = errors_mod.envelope(errors_mod.ENGINE_FAULT, "x")
        errors_mod.stamp_started(body, status=503)                 # started not given: unknown
        self.assertIs(body["error"]["started"], True)

    def test_a_4xx_is_left_alone(self):
        body = errors_mod.envelope(errors_mod.INVALID_REQUEST, "x")
        errors_mod.stamp_started(body, status=400, started=False)
        self.assertNotIn("started", body["error"])                 # (the field belongs to 5xx alone)

    def test_a_stream_event_is_told_by_its_kind(self):
        # (a stream's error event: the HTTP status is already out (200), the error is 5xx by its kind alone)
        body = errors_mod.envelope(errors_mod.ENGINE_FAULT, "x")
        errors_mod.stamp_started(body, kind=errors_mod.ENGINE_FAULT, started=False)
        self.assertIs(body["error"]["started"], False)

    def test_the_kind_is_read_off_the_envelope_when_none_is_given(self):
        body = errors_mod.envelope(errors_mod.WAIT_EXPIRED, "x")   # (saguaro_code ERR-10, a 5xx)
        errors_mod.stamp_started(body, started=False)
        self.assertIs(body["error"]["started"], False)
        ok = errors_mod.envelope(errors_mod.CONTEXT_LENGTH_EXCEEDED, "x")   # (ERR-1, a 400)
        errors_mod.stamp_started(ok, started=False)
        self.assertNotIn("started", ok["error"])

    def test_a_body_with_no_error_object_is_returned_as_is(self):
        body = {"choices": []}
        self.assertIs(errors_mod.stamp_started(body, status=503, started=False), body)
        self.assertNotIn("started", body)


class NeverBegun(unittest.TestCase):
    def test_a_switch_a_load_and_held_cards_never_began(self):
        for code in ("model_loading", "cards_held"):
            body = errors_mod.envelope(errors_mod.MODEL_LOADING, "loading", code=code)
            self.assertIs(errors_mod.stamp_started(body, status=503)["error"]["started"], False)
        body = errors_mod.envelope(errors_mod.ENGINE_FAULT, "x")
        self.assertIs(errors_mod.stamp_started(body, status=500)["error"]["started"], True)


class CountTokensAnthropic(ServedFacts):
    """Step 3: POST /v1/messages/count_tokens - Anthropic's counter: an Anthropic Messages body in,
    {"input_tokens": n} out, the same template as the real /v1/messages request renders; the door's key is
    /v1/messages' own."""

    def test_the_count_is_the_real_prompt(self):
        from serve.frontend import anthropic_to_messages
        body = {"model": self.svc.model, "system": "Be brief.",
                "messages": [{"role": "user", "content": "hello there"},
                             {"role": "assistant", "content": "Hi! How can I help?"},
                             {"role": "user", "content": [{"type": "text", "text": "count me"}]}]}
        s, b = self.post("/v1/messages/count_tokens", body)
        m, tools, kw = anthropic_to_messages(body)
        ids, _, _ = self.svc.prepare(m, tools, kw)
        self.assertEqual((s, b), (200, {"input_tokens": len(ids)}))

    def test_the_same_prompt_counts_the_same_on_both_routes(self):
        msgs = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "Hi!"}]
        s1, b1 = self.post("/v1/messages/count_tokens", {"model": self.svc.model, "messages": msgs})
        s2, b2 = self.post("/api/tokens", {"messages": msgs})
        self.assertEqual((s1, s2), (200, 200))
        self.assertEqual(b1, {"input_tokens": b2["tokens"]})

    def test_blocks_and_a_system_message_count_what_they_say(self):
        base = {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}]}
        s1, b1 = self.post("/v1/messages/count_tokens", base)
        s2, b2 = self.post("/v1/messages/count_tokens",
                           {"model": self.svc.model,
                            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]})
        self.assertEqual((s1, s2), (200, 200))
        self.assertEqual(b1, b2)                                 # (the same words as blocks are the same words)
        s3, b3 = self.post("/v1/messages/count_tokens", {"system": "Be brief.", **base})
        self.assertGreater(b3["input_tokens"], b1["input_tokens"])

    def test_the_key_is_the_messages_route(self):
        body = {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}]}
        self.svc.api_key = "s3cret"
        try:
            s, b = self.post("/v1/messages/count_tokens", body)
            self.assertEqual((s, b["error"]["saguaro_code"]), (401, "ERR-3"))
            s, b = self.post("/v1/messages/count_tokens", body, headers={"Authorization": "Bearer s3cret"})
            self.assertEqual((s, sorted(b)), (200, ["input_tokens"]))
            s, b = self.post("/v1/messages", {"model": self.svc.model, "messages": []})   # (the same door)
            self.assertEqual((s, b["error"]["saguaro_code"]), (401, "ERR-3"))
        finally:
            self.svc.api_key = ""

    def test_a_body_that_is_not_a_conversation_is_a_400(self):
        s, b = self.post("/v1/messages/count_tokens", {"model": self.svc.model, "messages": "hi"})
        self.assertEqual((s, b["error"]["saguaro_code"]), (400, "ERR-2"))
        s, b = self.post("/v1/messages/count_tokens", {"model": self.svc.model})   # (nothing to count: the template's own refusal)
        self.assertEqual((s, b["error"]["saguaro_code"]), (400, "ERR-2"))

    def test_it_counts_while_the_model_is_not_ready(self):
        self.engine.max_context = 0                              # (a start under way has not reported its context)
        self.engine.known_ctx = CTX
        self.engine.starting = True
        s, b = self.post("/v1/messages/count_tokens",
                         {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}]}, timeout=10)
        self.assertEqual((s, b["input_tokens"] > 0), (200, True))   # (the counter needs no engine: it answers at once)


class CountedWhileHeld(ServedFacts):
    """Step 3: the counter never waits - with the engine held by a request in flight it answers at once, taking
    no place in the line."""

    engine_cls = HoldingEngine

    def test_counted_while_a_request_holds_the_engine(self):
        done = {}

        def hold():
            done["r1"] = self.post("/v1/chat/completions",
                                   {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                                    "max_tokens": 8})
        t = threading.Thread(target=hold)
        t.start()
        self.assertTrue(self.engine.held.wait(5), "the first request should hold the engine")
        try:
            s, b = self.post("/v1/messages/count_tokens",
                             {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}]}, timeout=10)
            self.assertEqual((s, b["input_tokens"] > 0), (200, True))
            # the holder is still holding: the counter was answered without waiting for it, and never queued
            self.assertFalse(self.engine.release.is_set())
            self.assertEqual(self.queued(), 0)
        finally:
            self.engine.release.set()
            t.join(10)
        self.assertEqual(done["r1"][0], 200, done["r1"])         # the holder answered once released


class ClientName(ServedFacts):
    """Step 4: X-Saguaro-Client - the client's own name.  The Monitor's rows show it beside the request and the
    request's log line names it; display and log only, never rights or order, and anything that is not the name
    (over 32 characters, or outside [A-Za-z0-9._-]) is ignored - the request is never refused for it."""

    def test_the_name_rides_the_row_and_the_log_line(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s, b = self.post("/v1/chat/completions",
                             {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 4},
                             headers={"X-Saguaro-Client": "opencode"})
        self.assertEqual(s, 200, b)
        self.assertEqual(self.get("/metrics")["requests"][0]["client"], "opencode")   # (the Monitor's row)
        self.assertIn("client=opencode", buf.getvalue())                              # (the request's log line)

    def test_every_answer_route_carries_it(self):
        name, msgs = self.svc.model, [{"role": "user", "content": "hi"}]
        routes = [("/v1/chat/completions", {"model": name, "messages": msgs, "max_tokens": 4}, "openai-rt"),
                  ("/v1/messages", {"model": name, "messages": msgs, "max_tokens": 4}, "anthropic-rt"),
                  ("/v1/responses", {"model": name, "input": "hi", "max_output_tokens": 4}, "responses-rt"),
                  ("/api/chat", {"model": name, "messages": msgs, "stream": False,
                                 "options": {"num_predict": 4}}, "ollama-rt")]
        for path, body, client in routes:
            with self.subTest(route=path):
                s, b = self.post(path, body, headers={"X-Saguaro-Client": client})
                self.assertEqual(s, 200, b)
                self.assertEqual(self.get("/metrics")["requests"][0]["client"], client)

    def test_a_name_that_is_not_a_name_is_ignored(self):
        body = {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        for bad in ("x" * 33, "has space", "slash/es", "ünicode", ""):
            with self.subTest(bad=bad):
                s, b = self.post("/v1/chat/completions", body, headers={"X-Saguaro-Client": bad})
                self.assertEqual(s, 200, b)                          # (never a refusal: display and log only)
                self.assertIsNone(self.get("/metrics")["requests"][0]["client"])
        s, b = self.post("/v1/chat/completions", body, headers={"X-Saguaro-Client": "z" * 32})
        self.assertEqual(s, 200, b)
        self.assertEqual(self.get("/metrics")["requests"][0]["client"], "z" * 32)   # (32 is the cap, and it is kept)


class ClientNameLive(ServedFacts):
    """Step 4 on the Monitor's live rows: a request in the engine and the one in line behind it each carry their
    own name while the engine is held."""

    engine_cls = HoldingEngine

    def test_the_live_rows_carry_the_names(self):
        done = {}

        def ask(tag, **extra):
            done[tag] = self.post("/v1/chat/completions",
                                  {"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                                   "max_tokens": 8, **extra},
                                  headers={"X-Saguaro-Client": tag}, timeout=30)
        t1 = threading.Thread(target=ask, args=("holder",))
        t1.start()
        self.assertTrue(self.engine.held.wait(5), "the first request should hold the engine")
        t2 = threading.Thread(target=ask, args=("waiter",), kwargs={"max_wait_s": 30})
        t2.start()
        try:
            chats = []
            for _ in range(100):                           # up to ~5 s for the waiter to take its place in the line
                chats = self.get("/metrics")["live"]["chats"]
                if any(c["state"] == "queued" for c in chats):
                    break
                time.sleep(0.05)
            by_client = {c.get("client"): c for c in chats}
            self.assertEqual(set(by_client), {"holder", "waiter"})               # (both rows are named, no others)
            self.assertEqual(by_client["waiter"]["state"], "queued")             # (the one in line behind the holder)
        finally:
            self.engine.release.set()
            t1.join(15)
            t2.join(15)
        self.assertEqual((done["holder"][0], done["waiter"][0]), (200, 200))     # (both answered once released)


if __name__ == "__main__":
    unittest.main()