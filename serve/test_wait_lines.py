"""serve/test_wait_lines.py - wait-lines-145: a waiting stream says whether it has started.

While a streamed request waits for the engine (queued in the FIFO for its turn, or paused / queued again for a
higher priority) and while it is paused, its stream carries a comment line every SAGUARO_QUEUE_PING_S (2 s as
ever) that begins ": saguaro waiting started=false" (no prompt token read yet - another machine may take the
request) or ": saguaro waiting started=true" (the first prompt token read or the first answer token written -
the request-facts-145 rule), then "; " and words for people.  When it starts or goes on, ": saguaro running"
rides once.  A request that never waits is framed byte for byte as before, the Ollama streams have no comments
and keep none, and the keep-alive settings (SAGUARO_WAIT_EVENT_S, SAGUARO_WAIT_SPACE_S) keep working.

    python -m unittest serve.test_wait_lines -v
"""
from __future__ import annotations

import json
import os
import random
import socket
import string
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.test_fair import ROOT, ResumingEngine  # noqa: E402
from serve.test_priority import wait_while  # noqa: E402

LONG = "".join(random.Random(600).choices(string.ascii_letters, k=400))     # (no loop: the guard stays out)


class WaitLines(unittest.TestCase):
    """The waiting line on the three SSE APIs, against the scripted engines that hold the engine and pause:
    the same shapes serve/test_priority.py's WaitKeepAlive uses (a blocker that holds the engine, a paused low
    answer), read back with the client's own SSE rules - comments (`:`) are the waiting lines here."""

    NAMES = ("SAGUARO_FAIR_SLICE_S", "SAGUARO_FAIR_READ_S", "SAGUARO_PRIORITY_AGE_S", "SAGUARO_PRIORITY_IDLE_S",
             "SAGUARO_QUEUE_PING_S", "SAGUARO_WAIT_EVENT_S", "SAGUARO_WAIT_SPACE_S")
    WAIT = "".join(random.Random(701).choices(string.ascii_lowercase, k=30))

    def setUp(self):
        self.env = {k: os.environ.get(k) for k in self.NAMES}
        for k in self.NAMES:
            os.environ.pop(k, None)
        os.environ["SAGUARO_PRIORITY_IDLE_S"] = "0"      # the pause races cut and continue at once
        os.environ["SAGUARO_QUEUE_PING_S"] = "0.1"       # the waiting line's beat, fast for the test
        os.environ["SAGUARO_WAIT_EVENT_S"] = "0.3"
        os.environ["SAGUARO_WAIT_SPACE_S"] = "0.3"
        self.tok = ByteTokenizer()
        self.engine = ResumingEngine(self.tok, {"wait": self.WAIT, "block": LONG, "long": LONG}, delay_s=0.004)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()

    def stream(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return [raw.decode().rstrip("\r\n") for raw in r]

    def blocked(self, make):
        """Run `make` while the other conversation holds the engine; returns its result."""
        a = threading.Thread(target=self.post,
                             args=("/v1/chat/completions", {"stream": False,
                                                            "messages": [{"role": "user", "content": "block one"}]}))
        a.start()
        wait_while(lambda: not self.svc.current_requests, "the request to register")
        time.sleep(0.1)
        try:
            return make()
        finally:
            a.join(60)

    def waiting_lines(self, lines):
        return [l for l in lines if l.startswith(": saguaro waiting started=")]

    def running_lines(self, lines):
        return [l for l in lines if l.startswith(": saguaro running")]

    def test_a_queued_chat_stream_says_waiting_started_false(self):
        body = lambda: {"stream": True, "messages": [{"role": "user", "content": "wait one"}]}
        plain = self.stream("/v1/chat/completions", body())
        lines = self.blocked(lambda: self.stream("/v1/chat/completions", body()))
        waiting = self.waiting_lines(lines)
        self.assertTrue(waiting)                          # the line came while it waited ...
        self.assertTrue(all(l.startswith(": saguaro waiting started=false; ") for l in waiting))
        self.assertGreaterEqual(len(waiting), 2)          # ... more than once: every beat of the wait
        text = lambda ls: "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                                  for l in ls if l.startswith("data: ") and l[6:] != "[DONE]")
        self.assertEqual(text(lines), text(plain))        # the answer text is unchanged
        running = self.running_lines(lines)
        self.assertEqual(len(running), 1)                 # step 2: it started - said once ...
        last_wait = max(i for i, l in enumerate(lines) if l.startswith(": saguaro waiting"))
        self.assertGreater(lines.index(running[0]), last_wait)   # ... after the wait it ended, ...
        # ... and before the first chunk of the answer itself (the role chunk's empty content comes first,
        # before the queue - it is the stream's first line, as it always was)
        first_word = next(i for i, l in enumerate(lines)
                          if l.startswith("data: ") and l[6:] != "[DONE]"
                          and json.loads(l[6:])["choices"][0]["delta"].get("content"))
        self.assertLess(lines.index(running[0]), first_word)

    def test_a_queued_anthropic_stream_says_waiting_started_false(self):
        body = lambda: {"max_tokens": 256, "stream": True,
                        "messages": [{"role": "user", "content": "wait one"}]}
        lines = self.blocked(lambda: self.stream("/v1/messages", body()))
        waiting = self.waiting_lines(lines)
        self.assertTrue(all(l.startswith(": saguaro waiting started=false; ") for l in waiting))
        self.assertGreaterEqual(len(waiting), 2)
        self.assertEqual(len(self.running_lines(lines)), 1)   # and the one running line when it started

    def test_a_queued_responses_stream_says_waiting_started_false(self):
        body = lambda: {"input": "wait one", "stream": True}
        lines = self.blocked(lambda: self.stream("/v1/responses", body()))
        waiting = self.waiting_lines(lines)
        self.assertTrue(all(l.startswith(": saguaro waiting started=false; ") for l in waiting))
        self.assertGreaterEqual(len(waiting), 2)
        self.assertEqual(len(self.running_lines(lines)), 1)

    def test_a_request_that_never_waits_has_no_saguaro_lines(self):
        # (step 4's framing rule, checked here too): alone on an idle server the stream is the pre-wait-lines
        # one - the plain ": keep-alive" comments, no waiting line, no running line
        body = {"stream": True, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "wait one"}]}
        lines = self.stream("/v1/chat/completions", body)
        self.assertEqual(self.waiting_lines(lines), [])
        self.assertEqual(self.running_lines(lines), [])
        comments = [l for l in lines if l.startswith(":")]
        self.assertTrue(all(l == ": keep-alive" for l in comments))
        text = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                       for l in lines if l.startswith("data: ") and l[6:] != "[DONE]")
        self.assertEqual(text, self.WAIT)

    def test_the_ollama_stream_gets_no_waiting_lines(self):
        self.svc.model_management = True                 # (/api/chat is gated on model management)
        body = lambda: {"messages": [{"role": "user", "content": "wait one"}], "stream": True}
        plain = self.stream("/api/chat", body())
        lines = self.blocked(lambda: self.stream("/api/chat", body()))
        self.assertEqual([l for l in lines if l.startswith(":")], [])   # no comments at all: ndjson as before
        norm = lambda ls: [sorted(json.loads(l)) for l in ls if l.strip()]
        self.assertEqual(norm(lines), norm(plain))       # nothing extra while queued

    def test_a_paused_stream_says_waiting_started_true(self):
        # a low answer streaming is cut for a high one: while it waits in the line again its stream says
        # started=true (it has written tokens), and it goes on after - ": saguaro running" once, and the
        # same answer text.  (The request asks no thinking: the scripted answer is plain text, and a plain
        # answer under the thinking template ends as the thinking's note - the real text proves the resume
        # lost and repeated nothing.)
        box = {}

        def low():
            box["lines"] = self.stream("/v1/chat/completions", {
                "stream": True, "priority": "low",
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "long one"}]})

        t = threading.Thread(target=low)
        t.start()
        wait_while(lambda: not self.svc.current_requests, "the low request to register")
        wait_while(lambda: not any(getattr(s, "first_token", None) for s in list(self.svc.running)),
                   "the low answer to start writing")
        hi = self.post("/v1/chat/completions", {"stream": False, "priority": "high",
                                                "chat_template_kwargs": {"enable_thinking": False},
                                                "messages": [{"role": "user", "content": "block one"}]})
        t.join(60)
        self.assertFalse(t.is_alive())
        lines = box["lines"]
        waiting = self.waiting_lines(lines)
        self.assertTrue(all(l.startswith(": saguaro waiting started=true; ") for l in waiting))
        self.assertTrue(waiting)                          # the pause was seen: at least one line
        running = self.running_lines(lines)
        self.assertEqual(len(running), 1)                 # it went on - said once ...
        last_wait = max(i for i, l in enumerate(lines) if l.startswith(": saguaro waiting"))
        self.assertGreater(lines.index(running[0]), last_wait)   # ... after the pause it came out of, ...
        text = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                       for l in lines if l.startswith("data: ") and l[6:] != "[DONE]")
        self.assertEqual(text, LONG)                      # paused, continued, nothing lost or repeated

    def test_wait_event_s_still_pads_a_waiting_stream(self):
        # (wait-lines-145 step 4): SAGUARO_WAIT_EVENT_S (0.3 in setUp) still pads a stream that waits -
        # R122's empty event after the beat - and still only for a request that waited: the plain stream's
        # chunks all carry a delta, the queued stream's waits carry empty ones.
        body = lambda: {"stream": True, "messages": [{"role": "user", "content": "wait one"}]}
        empties = lambda ls: sum(1 for l in ls if l.startswith("data: ") and l[6:] != "[DONE]"
                                 and json.loads(l[6:])["choices"][0] == {"index": 0, "delta": {},
                                                                         "finish_reason": None})
        plain = self.stream("/v1/chat/completions", body())
        self.assertEqual(empties(plain), 0)
        lines = self.blocked(lambda: self.stream("/v1/chat/completions", body()))
        self.assertGreaterEqual(empties(lines), 1)        # the wait ran ~1.5 s: several 0.3 s pads fit

    def test_wait_space_s_still_pads_a_waiting_non_stream(self):
        # (wait-lines-145 step 4): SAGUARO_WAIT_SPACE_S (0.3 in setUp) still starts a waiting non-streaming
        # request's padding - the 200 and headers go out, a space every SAGUARO_WAIT_EVENT_S until the JSON -
        # and a request that never waits still answers whole: the JSON, no spaces, as before R122.
        body = {"stream": False, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "wait one"}]}
        plain = self.post("/v1/chat/completions", body)
        self.assertEqual(plain[0], 200)
        self.assertFalse(plain[1].startswith(b" "))      # never waited: the JSON whole, no spaces
        json.loads(plain[1])
        status, out = self.blocked(lambda: self.post("/v1/chat/completions", body))
        self.assertEqual(status, 200)
        self.assertTrue(out.startswith(b" "),            # waited past SAGUARO_WAIT_SPACE_S: spaces first ...
                        "the wait's spaces came before the JSON")
        self.assertEqual(json.loads(out)["choices"][0]["message"]["content"], self.WAIT)   # ... and the answer

    def test_a_client_that_leaves_leaves_the_line_at_once(self):
        # (wait-lines-145 step 4): a client that closes its connection while its request waits in the FIFO is
        # noticed (the watch's 0.5 s poll, or the next write's broken pipe) and the request gives its place
        # back at once - the line is empty while the engine is still the blocker's: it left the line, it did
        # not stay in it for its turn.
        a = threading.Thread(target=self.post,
                             args=("/v1/chat/completions", {"stream": False,
                                                             "messages": [{"role": "user", "content": "block one"}]}))
        a.start()
        wait_while(lambda: not self.svc.current_requests, "the blocker to register")
        time.sleep(0.1)
        s = socket.create_connection(("127.0.0.1", self.httpd.server_address[1]), timeout=30)
        body = json.dumps({"stream": True, "messages": [{"role": "user", "content": "wait one"}]}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  b"Content-Type: application/json\r\nContent-Length: " + str(len(body)).encode() +
                  b"\r\n\r\n" + body)
        f = s.makefile("rb")
        saw = False
        for raw in f:
            if raw.startswith(b": saguaro waiting"):
                saw = True
                break
        f.close()
        s.close()
        self.assertTrue(saw, "the stream was in the line: its first waiting line came")
        wait_while(lambda: bool(self.svc.waiting), "the line to lose the left request", timeout=10)
        self.assertTrue(self.svc.current_requests)       # the engine is still the blocker's: it left at once
        a.join(60)


if __name__ == "__main__":
    unittest.main()