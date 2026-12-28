"""serve/test_server_hunt.py - server-hunt-144: serve/server.py's own requests under disorder, over real sockets
to a server on a free port (PLAN-server-hunt-144.md).  The first find of the hunt, fixed with this test: the
template's own refusals ("No messages provided.", "Unexpected message role.") came out of render_ids as a
jinja2 TemplateError, which passes do_POST's except clauses - socketserver dropped the connection and the client
got no answer at all, however plain the request that drew it.  render_ids now answers them as the ValueError
every endpoint already turns into a 400 ERR-2 carrying the template's own words.  Against the mock engine:
CPU only, no GPU, no pack.

    python -m unittest serve.test_server_hunt
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class TemplateRefusalTest(unittest.TestCase):
    """Every endpoint that renders a prompt answers the template's refusals as a 400 ERR-2 envelope - and the
    server goes on: the next plain request is answered after each one."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "</think>alpha answer", max_context=32768)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.model_management = True
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def assertRefusal(self, path, body, message):
        s, out = self.post(path, body)
        self.assertEqual(s, 400, f"{path} {body}: {out}")
        err = out.get("error", {})
        self.assertEqual(err.get("type"), "invalid_request_error", out)
        self.assertEqual(err.get("saguaro_code"), "ERR-2", out)
        self.assertEqual(err.get("message"), message, out)
        s2, out2 = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s2, 200, f"the server did not go on after {path}: {out2}")

    def test_chat_completions_refusals(self):
        self.assertRefusal("/v1/chat/completions", {"messages": []}, "No messages provided.")
        self.assertRefusal("/v1/chat/completions", {"messages": [{"content": "hi"}]}, "Unexpected message role.")
        self.assertRefusal("/v1/chat/completions", {"messages": [{"role": None, "content": "hi"}]},
                           "Unexpected message role.")
        self.assertRefusal("/v1/chat/completions", {"messages": [{"role": "quantum", "content": "hi"}]},
                           "Unexpected message role.")

    def test_messages_refusals(self):
        self.assertRefusal("/v1/messages", {"model": "x", "max_tokens": 32}, "No messages provided.")
        self.assertRefusal("/v1/messages", {"model": "x", "max_tokens": 32, "messages": []},
                           "No messages provided.")
        self.assertRefusal("/v1/messages", {"model": "x", "max_tokens": 32, "messages": [{}]},
                           "No messages provided.")

    def test_responses_model_api_and_token_endpoints(self):
        self.assertRefusal("/v1/responses", {"input": [{}]}, "unsupported message role: None")
        self.assertRefusal("/api/chat", {"messages": [{"role": "quantum", "content": "hi"}], "stream": False},
                           "Unexpected message role.")
        self.assertRefusal("/api/tokens", {"messages": [{"role": "quantum", "content": "hi"}]},
                           "Unexpected message role.")
        self.assertRefusal("/api/tokens", {"messages": []}, "No messages provided.")
        self.assertRefusal("/tokenize", {"messages": [{"role": "quantum", "content": "hi"}]},
                           "Unexpected message role.")


if __name__ == "__main__":
    unittest.main()