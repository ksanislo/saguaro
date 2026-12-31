"""serve/test_server_hunt.py - server-hunt-144: serve/server.py's own requests under disorder, over real sockets
to a server on a free port (PLAN-server-hunt-144.md).  Two halves.

TemplateRefusalTest: the first find of the hunt, fixed with this module - the template's own refusals ("No messages
provided.", "Unexpected message role.") came out of render_ids as a jinja2 TemplateError, which passes do_POST's
except clauses - socketserver dropped the connection and the client got no answer at all, however plain the request
that drew it.  render_ids now answers them as the ValueError every endpoint already turns into a 400 ERR-2 carrying
the template's own words.

ServerHuntStressTest: the seeded random hunt itself.  Every seed is a round on its own server: a handful of clients
drawn by the seed - half a body, a wrong length, broken JSON, unknown fields, wrong types, 5 MB of text, a socket
closed at any moment, a slow reader, tool calls, a model unloaded or switched meanwhile - each must get one
well-formed answer or one well-formed error with the right status, a stream must end as its API says, and the round
must hold: the FIFO empty, no thread left beyond the server's own, the next plain request answered.  The chaos
(unload mid-flight, an idle unload, an engine that dies mid-answer, a model switched between requests) is drawn by
the seed too.  The three planted faults the harness is shown it can catch are in PlantedFaultTest.
Against the mock engine: CPU only, no GPU, no pack.

    python -m unittest serve.test_server_hunt
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import random
import socket
import struct
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import errors as errors_mod  # noqa: E402
from serve import server as server_mod  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, EngineDied, IM_END,  # noqa: E402
                          MockEngine, Service, serve)

ROOT = Path(__file__).resolve().parents[1]

SOCK_TIMEOUT_S = 10          # one socket read: a well-formed answer is here in well under a second
DRAIN_S = 6.0                # grace for the server's own per-request threads (client-watch included) to end
IDLE_POLL_S = 0.05
BIG_BYTES = 5_000_000        # the plan's 5 MB of text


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


# --------------------------------------------------------------------------- the hunt engine

class HuntEngine(MockEngine):
    """The mock engine that answers by the request's own marker: TOOL writes a tool call, SLOW writes slowly (a
    request to hit with mid-flight chaos), DIE ends the engine mid-answer.  alive/close/restart are the
    model-management surface (/models/unload, ensure_engine's restart after a death) - restart() counts."""

    PLAIN = "</think>alpha answer"
    TOOL = ("</think>Let me write it.<tool_call>write<arg_key>path</arg_key>"
            "<arg_value>PLAN.md</arg_value></tool_call>")
    SLOW = "</think>" + "slow thinking " * 5

    def __init__(self, tokenizer, max_context: int = 32768):
        super().__init__(tokenizer, self.PLAIN, max_context=max_context)
        self.alive_ = True
        self.restarts = 0
        self.dies = 0

    def alive(self):
        return self.alive_

    def close(self):
        self.alive_ = False

    def restart(self):
        self.alive_ = True
        self.restarts += 1

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        prompt = self.tok.decode(list(ids))
        if "DIE" in prompt:
            self.alive_ = False
            self.dies += 1
            raise EngineDied("the engine died mid-answer (planted)")
        slow = "SLOW" in prompt
        script = self.TOOL if "TOOL" in prompt else self.SLOW if slow else self.PLAIN
        toks = self.tok.encode(script, parse_special=True) + self.tok.encode(IM_END, parse_special=True)
        self.last_prompt = list(ids)
        for t in toks[:max_new]:
            if cancel.is_set():
                return
            if slow:
                time.sleep(0.02)                      # a request worth hitting with: about 1.5 s in flight
            yield t


# --------------------------------------------------------------------------- the client's side of the wire

class Result:
    """One client's view of one request: what came back, or that nothing did."""

    def __init__(self, status=None, headers=None, body=b"", timeout=False, dropped=False):
        self.status, self.headers, self.body = status, headers or {}, body
        self.timeout, self.dropped = timeout, dropped

    def json(self):
        return json.loads(self.body.decode(errors="replace"))


def _head(path, length):
    return (f"POST {path} HTTP/1.1\r\nHost: h\r\nContent-Type: application/json\r\n"
            f"Connection: close\r\nContent-Length: {length}\r\n\r\n").encode()


def _read(s, timeout):
    s.settimeout(timeout)
    buf, tmo = b"", False
    try:
        while True:
            b = s.recv(65536)
            if not b:
                break
            buf += b
    except socket.timeout:
        tmo = True
    except OSError:
        pass
    return buf, tmo


def _parse(buf):
    head, _, body = buf.partition(b"\r\n\r\n")
    if not head:
        return None, {}, b""
    lines = head.split(b"\r\n")
    parts = lines[0].split(b" ")
    status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
    headers = {}
    for ln in lines[1:]:
        k, _, v = ln.partition(b":")
        if k:
            headers[k.decode(errors="replace").strip().lower()] = v.decode(errors="replace").strip()
    return status, headers, body


def post(port, path, body, *, length=None, timeout=SOCK_TIMEOUT_S, half_close=False):
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        s.sendall(_head(path, len(body) if length is None else length) + body)
        if half_close:
            s.shutdown(socket.SHUT_WR)
        buf, tmo = _read(s, timeout)
    finally:
        s.close()
    status, headers, rbody = _parse(buf)
    return Result(status, headers, rbody, timeout=tmo, dropped=status is None)


def connect_close(port):
    """A client that connects and leaves before saying anything: the server must survive it."""
    socket.create_connection(("127.0.0.1", port), timeout=5).close()


def post_half_rst(port, path, body):
    """Half a body, then a reset: no answer is owed, the server's life is."""
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        s.sendall(_head(path, len(body)) + body[:len(body) // 2])
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    finally:
        s.close()
    return Result(dropped=True)


def post_slow_read(port, path, body, pause=0.4):
    """A stream read slowly: the first chunk, a pause, then the rest - the whole answer must still arrive."""
    s = socket.create_connection(("127.0.0.1", port), timeout=SOCK_TIMEOUT_S)
    try:
        s.sendall(_head(path, len(body)) + body)
        s.settimeout(SOCK_TIMEOUT_S)
        first = s.recv(65536)
        time.sleep(pause)
        rest, tmo = _read(s, SOCK_TIMEOUT_S)
    finally:
        s.close()
    status, headers, rbody = _parse(first + rest)
    return Result(status, headers, rbody, timeout=tmo, dropped=status is None)


def post_close_midstream(port, path, body):
    """A stream client that reads a few lines and leaves: the server must end the request itself."""
    s = socket.create_connection(("127.0.0.1", port), timeout=SOCK_TIMEOUT_S)
    try:
        s.sendall(_head(path, len(body)) + body)
        s.settimeout(SOCK_TIMEOUT_S)
        got = b""
        while got.count(b"\n") < 4:
            b = s.recv(65536)
            if not b:
                break
            got += b
    finally:
        s.close()
    return Result(dropped=True)


# --------------------------------------------------------------------------- the requests, and what they owe

OPENAI_TOOL = {"type": "function", "function": {"name": "write", "description": "write a file",
                                                "parameters": {"type": "object",
                                                               "properties": {"path": {"type": "string"}}}}}
ANTHROPIC_TOOL = {"name": "write", "description": "write a file",
                  "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}
RESPONSES_TOOL = {"type": "function", "name": "write",
                  "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}

TEXT = {"plain": "alpha answer", "tool": "Let me write it.", "slow": "slow thinking"}


def build_body(recipe, nonce):
    """The request's body: the endpoint's own shape, the content's marker in the user text (so the engine knows
    what to write), the disorder's flaw in it."""
    path, d = recipe["path"], recipe.get("disorder")
    ck = recipe.get("content", "plain")
    if ck == "big":
        text = "a" * BIG_BYTES
    else:
        marker = {"plain": "", "tool": "TOOL", "slow": "SLOW", "die": "DIE"}[ck]
        text = f"{marker} {nonce}".strip()
    stream = bool(recipe.get("stream"))
    tools = recipe.get("tools", False)
    if path == "/v1/chat/completions":
        msgs = [{"role": "user", "content": text}]
        if d == "no_role":
            msgs = [{"content": text}]
        elif d == "empty_messages":
            msgs = []
        body = {"messages": msgs, "stream": stream, "max_tokens": 300}
        if tools:
            body["tools"] = [OPENAI_TOOL]
        if d == "wrong_type":
            body["temperature"] = "warm"
        if d == "unknown_fields":
            body["bogus"] = 1
        return body
    if path == "/v1/messages":
        msgs = [{"role": "user", "content": text}]
        if d == "no_role":
            msgs = [{"content": text}]
        elif d == "empty_messages":
            msgs = []
        body = {"model": "x", "max_tokens": 300, "messages": msgs, "stream": stream}
        if tools:
            body["tools"] = [ANTHROPIC_TOOL]
        if d == "wrong_type":
            body["temperature"] = "warm"
        if d == "unknown_fields":
            body["bogus"] = 1
        return body
    if path == "/v1/responses":
        if d == "empty_messages":
            body = {"input": [], "stream": stream}
        elif d == "no_role":
            body = {"input": [{}], "stream": stream}
        else:
            body = {"input": text, "stream": stream, "max_output_tokens": 512}
        if tools:
            body["tools"] = [RESPONSES_TOOL]
        if d == "wrong_type":
            body["temperature"] = "warm"
        if d == "unknown_fields":
            body["bogus"] = 1
        return body
    if path == "/api/chat":
        msgs = [{"role": "user", "content": text}]
        if d == "no_role":
            msgs = [{"content": text}]
        elif d == "empty_messages":
            msgs = []
        body = {"model": "x", "messages": msgs, "stream": stream}
        if tools:
            body["tools"] = [OPENAI_TOOL]
        if d == "wrong_type":
            body["temperature"] = "warm"
        if d == "unknown_fields":
            body["bogus"] = 1
        return body
    if path == "/v1/completions":
        return {"prompt": text, "stream": stream, "max_tokens": 300}
    raise ValueError(path)


def run_recipe(port, recipe, nonce):
    d = recipe.get("disorder")
    if d == "close_after_connect":
        connect_close(port)
        return Result(dropped=True)
    if d == "half_rst":
        return post_half_rst(port, recipe["path"], json.dumps(build_body(recipe, nonce)).encode())
    if d == "bad_json":
        return post(port, recipe["path"], b'{"messages": [tru')
    if d == "half_fin":
        return post(port, recipe["path"], b'{"messages": [{"role": "user", "content": "hi"}], "st')
    if d == "wrong_len":
        return post(port, recipe["path"], b'{"messages": [{"r', length=500, half_close=True)
    body = json.dumps(build_body(recipe, nonce)).encode()
    if d == "slow_read":
        return post_slow_read(port, recipe["path"], body)
    if d == "close_midstream":
        return post_close_midstream(port, recipe["path"], body)
    return post(port, recipe["path"], body)


def data_lines(body):
    return [ln for ln in body.decode(errors="replace").splitlines() if ln.strip()]


def sse_events(body):
    """(event, data) pairs from an SSE body, keep-alive comments dropped."""
    out, event = [], None
    for ln in data_lines(body):
        if ln.startswith(":"):
            continue
        if ln.startswith("event: "):
            event = ln[7:].strip()
        elif ln.startswith("data: "):
            out.append((event, ln[6:]))
    return out


def stream_text(endpoint, body):
    """The answer's text, put back together from a stream body."""
    if endpoint == "/v1/chat/completions":
        out = ""
        for _, data in sse_events(body):
            if data == "[DONE]":
                continue
            c = json.loads(data)
            out += (c["choices"][0].get("delta") or {}).get("content") or ""
        return out
    if endpoint == "/v1/messages":
        out = ""
        for _, data in sse_events(body):
            d = json.loads(data)
            if d.get("type") == "content_block_delta" and d.get("delta", {}).get("type") == "text_delta":
                out += d["delta"]["text"]
        return out
    if endpoint == "/v1/responses":
        out = ""
        for _, data in sse_events(body):
            d = json.loads(data)
            if d.get("type") == "response.output_text.delta":
                out += d.get("delta") or ""
        return out
    if endpoint == "/api/chat":
        out = ""
        for ln in data_lines(body):
            out += json.loads(ln).get("message", {}).get("content") or ""
        return out
    raise ValueError(endpoint)


def answer_text(endpoint, res):
    if endpoint == "/v1/chat/completions":
        return res.json()["choices"][0]["message"].get("content") or ""
    if endpoint == "/v1/messages":
        return "".join(b.get("text") or "" for b in res.json()["content"] if b.get("type") == "text")
    if endpoint == "/v1/responses":
        out = res.json()
        return "".join(c.get("text") or "" for o in out.get("output", []) if o.get("type") == "message"
                       for c in o.get("content", []) if c.get("type") == "output_text")
    if endpoint == "/api/chat":
        return res.json().get("message", {}).get("content") or ""
    raise ValueError(endpoint)


def check_envelope(failures, label, res, status, code, message=None, contains=None):
    """One well-formed error: the status, the envelope's shape, the kind's saguaro_code - and the words when the
    probe named them (the template's refusals, the sampling's, the body limit's)."""
    if res.timeout:
        failures.append(f"{label}: no answer, the read timed out")
        return
    if res.status != status:
        failures.append(f"{label}: status {res.status}, owed {status} ({res.body[:200]!r})")
        return
    if res.headers.get("content-type") != "application/json":
        failures.append(f"{label}: content-type {res.headers.get('content-type')!r}, owed application/json")
        return
    try:
        err = res.json()["error"]
    except (ValueError, KeyError, TypeError):
        failures.append(f"{label}: not an error envelope ({res.body[:200]!r})")
        return
    if err.get("saguaro_code") != code:
        failures.append(f"{label}: saguaro_code {err.get('saguaro_code')!r}, owed {code} ({err})")
    if message is not None and err.get("message") != message:
        failures.append(f"{label}: message {err.get('message')!r}, owed {message!r}")
    if contains is not None and contains not in (err.get("message") or ""):
        failures.append(f"{label}: message {err.get('message')!r} does not carry {contains!r}")


def check_answer(failures, label, res, recipe):
    """One well-formed answer: 200, the endpoint's own content-type, the text the engine writes, the tool call's
    name - and for a stream, the terminator the API ends with."""
    ep, stream = recipe["path"], bool(recipe.get("stream"))
    if res.timeout:
        failures.append(f"{label}: no answer, the read timed out")
        return
    if res.status != 200:
        failures.append(f"{label}: status {res.status}, owed 200 ({res.body[:200]!r})")
        return
    if stream:
        want_ct = "application/x-ndjson" if ep == "/api/chat" else "text/event-stream"
    else:
        want_ct = "application/json"
    if res.headers.get("content-type") != want_ct:
        failures.append(f"{label}: content-type {res.headers.get('content-type')!r}, owed {want_ct!r}")
        return
    body = res.body
    try:
        if stream:
            if ep == "/v1/chat/completions":
                lines = data_lines(body)
                if not lines or lines[-1] != "data: [DONE]":
                    failures.append(f"{label}: stream does not end with data: [DONE] (tail {lines[-2:]})")
                text = stream_text(ep, body)
                if '"finish_reason": "tool_calls"' not in body.decode(errors="replace") and recipe.get("tools"):
                    failures.append(f"{label}: tool stream has no finish_reason tool_calls chunk")
            elif ep == "/v1/messages":
                events = [e for e, _ in sse_events(body) if e]
                if not events or events[-1] != "message_stop":
                    failures.append(f"{label}: stream does not end with event: message_stop (tail {events[-2:]})")
                text = stream_text(ep, body)
                if recipe.get("tools"):
                    if '"type": "tool_use"' not in body.decode(errors="replace"):
                        failures.append(f"{label}: tool stream has no tool_use block")
                    if '"stop_reason": "tool_use"' not in body.decode(errors="replace"):
                        failures.append(f"{label}: tool stream does not say stop_reason tool_use")
            elif ep == "/v1/responses":
                events = [e for e, _ in sse_events(body) if e]
                if not events or events[-1] != "response.completed":
                    failures.append(f"{label}: stream does not end with event: response.completed "
                                     f"(tail {events[-2:]})")
                text = stream_text(ep, body)
                if recipe.get("tools"):
                    if '"type": "function_call"' not in body.decode(errors="replace"):
                        failures.append(f"{label}: tool stream has no function_call item")
            elif ep == "/api/chat":
                lines = data_lines(body)
                last = json.loads(lines[-1]) if lines else {}
                if not last.get("done"):
                    failures.append(f"{label}: stream does not end with a done line (tail {lines[-1:]})")
                text = stream_text(ep, body)
            else:
                failures.append(f"{label}: no stream checker for {ep}")
                return
        else:
            text = answer_text(ep, res)
            if ep == "/v1/chat/completions":
                msg = res.json()["choices"][0]
                if recipe.get("tools"):
                    calls = msg["message"].get("tool_calls") or []
                    if [c["function"]["name"] for c in calls] != ["write"]:
                        failures.append(f"{label}: tool calls {[c.get('function') for c in calls]}")
                    elif "PLAN.md" not in calls[0]["function"]["arguments"]:
                        failures.append(f"{label}: tool arguments {calls[0]['function']['arguments']!r}")
                elif msg.get("finish_reason") not in ("stop", None):
                    failures.append(f"{label}: finish_reason {msg.get('finish_reason')!r}")
            elif ep == "/v1/messages":
                blocks = res.json().get("content") or []
                if recipe.get("tools"):
                    tu = [b for b in blocks if b.get("type") == "tool_use"]
                    if [b.get("name") for b in tu] != ["write"] or tu[0].get("input") != {"path": "PLAN.md"}:
                        failures.append(f"{label}: tool_use blocks {tu}")
                elif res.json().get("stop_reason") != "end_turn":
                    failures.append(f"{label}: stop_reason {res.json().get('stop_reason')!r}")
            elif ep == "/v1/responses":
                out = res.json()
                if out.get("status") != "completed":
                    failures.append(f"{label}: status {out.get('status')!r}, owed completed")
                if recipe.get("tools"):
                    fc = [o for o in out.get("output", []) if o.get("type") == "function_call"]
                    if [f.get("name") for f in fc] != ["write"] or "PLAN.md" not in (fc[0].get("arguments") or ""):
                        failures.append(f"{label}: function_call items {fc}")
            elif ep == "/api/chat":
                msg = res.json().get("message") or {}
                if not res.json().get("done"):
                    failures.append(f"{label}: the answer has no done line ({res.body[:120]!r})")
                if recipe.get("tools"):
                    calls = msg.get("tool_calls") or []
                    if [c.get("function", {}).get("name") for c in calls] != ["write"]:
                        failures.append(f"{label}: tool calls {calls}")
                    elif calls[0].get("function", {}).get("arguments") != {"path": "PLAN.md"}:
                        failures.append(f"{label}: tool arguments {calls[0].get('function', {}).get('arguments')!r}")
    except (ValueError, KeyError, TypeError, IndexError) as e:
        failures.append(f"{label}: the answer does not read as {ep} ({type(e).__name__}: {e}; {res.body[:160]!r})")
        return
    want = TEXT[recipe.get("content", "plain")]
    if want not in text:
        failures.append(f"{label}: the answer's text {text[:120]!r} does not carry {want!r}")


def check(failures, label, res, recipe):
    d = recipe.get("disorder")
    if d in ("close_after_connect", "half_rst", "close_midstream"):
        return                                       # no answer owed: the round's probe is the server's life
    if res.dropped and d not in ("bad_json", "half_fin", "wrong_len"):
        failures.append(f"{label}: the connection was dropped with no answer at all")
        return
    if d in ("bad_json", "half_fin", "wrong_len"):
        check_envelope(failures, label, res, 400, "ERR-2")      # the JSON reader's own words, not owed exact
        return
    if d == "slow_read":
        check_answer(failures, label, res, recipe)
        return
    want = recipe.get("expect")
    if want is None:
        check_answer(failures, label, res, recipe)
        return
    if want.get("answer"):
        if want.get("status") == 200:
            check_answer(failures, label, res, recipe)
        else:
            check_envelope(failures, label, res, want["status"], want["code"],
                           message=want.get("message"), contains=want.get("contains"))
        return
    check_envelope(failures, label, res, want["status"], want["code"],
                   message=want.get("message"), contains=want.get("contains"))


# every request the hunt draws, with what it owes - each expectation probed against the server (smoke5..smoke12)
def recipe_pool():
    pool = []
    eps = ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/chat"]

    def add(path, *, content="plain", stream=False, tools=False, disorder=None, expect=None, label=None):
        pool.append({"path": path, "content": content, "stream": stream, "tools": tools,
                     "disorder": disorder, "expect": expect,
                     "label": label or f"{path}{' stream' if stream else ''}"
                                       f"{'+tool' if tools else ''}{'+(' + disorder + ')' if disorder else ''}"
                                       f"+{content}"})

    for ep in eps:                                   # the clean answers, and the tool calls
        for ck in ("plain", "tool"):
            for stream in (False, True):
                add(ep, content=ck, stream=stream, tools=ck == "tool")
    add("/v1/completions", expect={"status": 404, "code": "ERR-5", "message": "not found"},
        label="/v1/completions (no such route)")

    no_role = {"/v1/chat/completions": "Unexpected message role.",
               "/v1/messages": "malformed request (KeyError: 'role')",
               "/v1/responses": "unsupported message role: None"}
    empty = {"/v1/chat/completions": "No messages provided.",
             "/v1/messages": "No messages provided.",
             "/v1/responses": "input must be a string or a nonempty array of input items"}
    for ep in no_role:                               # /api/chat answers these two leniently (a 200, not a 400):
        add(ep, disorder="no_role", expect={"status": 400, "code": "ERR-2", "message": no_role[ep]})
        add(ep, disorder="empty_messages", expect={"status": 400, "code": "ERR-2", "message": empty[ep]})
    for ep in eps:                                   #  its own refusal path is pinned by TemplateRefusalTest
        add(ep, disorder="wrong_type", expect={"status": 400, "code": "ERR-2", "message": "temperature: a number"})
    add("/v1/chat/completions", disorder="unknown_fields", content="plain",
        expect={"answer": True, "status": 200})       # ignored: the answer comes
    add("/v1/messages", disorder="unknown_fields", content="plain", expect={"answer": True, "status": 200})
    add("/api/chat", disorder="unknown_fields", content="plain", expect={"answer": True, "status": 200})
    add("/v1/responses", disorder="unknown_fields",
        expect={"status": 400, "code": "ERR-2", "message": "unsupported Responses parameter: bogus"})

    for ep in eps:                                   # the broken bodies: the JSON reader's 400, every endpoint
        add(ep, disorder="bad_json")
    add("/v1/chat/completions", disorder="half_fin")
    add("/v1/chat/completions", disorder="wrong_len")
    add("/v1/chat/completions", disorder="close_after_connect")
    add("/v1/chat/completions", disorder="half_rst")
    add("/v1/chat/completions", disorder="slow_read", stream=True)
    add("/v1/messages", disorder="close_midstream", stream=True)
    add("/v1/chat/completions", content="big", expect={"status": 400, "code": "ERR-1",
                                                       "contains": "exceeds the context"})
    return pool


CHAOS = ("none", "unload_midflight", "death", "unload_after", "switch")
DEFAULT_SEEDS = (11, 31, 37, 48, 53, 59, 74, 92, 105, 130)


def stress_round(seed, failures):
    """One seed, one server, one round: the drawn clients, the drawn chaos, and the round's holds - the FIFO
    empty, no thread beyond the server's own, the next plain request answered."""
    rng = random.Random(seed)
    pool = recipe_pool()
    drawn = rng.sample(pool, 6)
    chaos = CHAOS[seed % len(CHAOS)]
    if os.environ.get("SERVER_HUNT_TEST_PLANS"):
        print(f"[hunt] seed {seed}: chaos {chaos}; " + "; ".join(r["label"] for r in drawn))
    log = io.StringIO()
    tok = ByteTokenizer()
    eng = HuntEngine(tok)
    svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    svc.model_management = True
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        baseline = {t for t in threading.enumerate() if t.is_alive()}
        try:
            for i, recipe in enumerate(drawn):
                check(failures, f"seed {seed} #{i} {recipe['label']}",
                      run_recipe(port, recipe, f"n{seed}x{i}"), recipe)
            if chaos == "unload_midflight":
                slow = {"path": "/v1/chat/completions", "content": "slow", "stream": True}
                box = {}

                def run_slow():
                    box["res"] = run_recipe(port, slow, f"n{seed}s")

                t = threading.Thread(target=run_slow, daemon=True)
                t.start()
                deadline = time.monotonic() + SOCK_TIMEOUT_S
                while (time.monotonic() < deadline and not (svc.fifo.locked() or svc.active
                                                            or svc.status.get("busy") or svc.status.get("queued"))):
                    time.sleep(0.02)                 # (fire while the request holds the engine, not after it)
                res = post(port, "/models/unload", b"{}")
                check_envelope(failures, f"seed {seed} unload mid-flight", res, 409, "ERR-6")
                t.join(timeout=SOCK_TIMEOUT_S)
                if t.is_alive():
                    failures.append(f"seed {seed}: the mid-flight request never ended")
                else:
                    check_answer(failures, f"seed {seed} mid-flight request", box["res"], slow)
            elif chaos == "death":
                for ep, stream in (("/v1/chat/completions", False), ("/v1/chat/completions", True),
                                   ("/v1/messages", True), ("/v1/responses", True), ("/api/chat", True)):
                    die = {"path": ep, "content": "die", "stream": stream}
                    res = run_recipe(port, die, f"n{seed}d")
                    check_death(failures, f"seed {seed} death {ep}{' stream' if stream else ''}", res, ep, stream)
                if eng.dies < 1:
                    failures.append(f"seed {seed}: the planted death never reached the engine")
            elif chaos == "unload_after":
                state = _wait_idle_and_unload(port, svc, failures, f"seed {seed}")
                if state != "unloaded":
                    failures.append(f"seed {seed}: the idle unload answered {state!r}")
                elif eng.alive():
                    failures.append(f"seed {seed}: the engine is still alive after the unload")
            elif chaos == "switch":
                old = eng
                new = HuntEngine(tok)
                svc.engine, svc.model = new, "switched-model"
                try:
                    for i, ep in enumerate(("/v1/chat/completions", "/api/chat")):
                        rec = {"path": ep, "content": "plain"}
                        res = run_recipe(port, rec, f"n{seed}w{i}")
                        check_answer(failures, f"seed {seed} switched {ep}", res, rec)
                    if new.last_prompt == []:
                        failures.append(f"seed {seed}: the switched engine never wrote an answer")
                finally:
                    svc.engine, svc.model = old, "qwen3.8-flash-next"
            probe = {"path": "/v1/chat/completions", "content": "plain"}
            before = eng.restarts
            res = run_recipe(port, probe, f"n{seed}p")
            check_answer(failures, f"seed {seed} probe", res, probe)
            if chaos in ("death", "unload_after") and eng.restarts <= before:
                failures.append(f"seed {seed}: the probe did not restart the engine ({before} -> {eng.restarts})")
            if not _wait_idle(svc):
                failures.append(f"seed {seed}: the FIFO never went idle")
            leaked = _wait_drain(baseline)
            if leaked:
                failures.append(f"seed {seed}: threads left after the round: {leaked}")
        finally:
            httpd.shutdown()
            httpd.server_close()
    if log.getvalue().strip() and os.environ.get("SERVER_HUNT_TEST_LOG"):
        print(log.getvalue())


def _wait_idle(svc, timeout=SOCK_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not svc.fifo.locked() and svc.fifo.waiting() == 0 and not svc.status.get("busy") and not svc.active:
            return True
        time.sleep(IDLE_POLL_S)
    return False


def _wait_idle_and_unload(port, svc, failures, label, tries=40):
    """Wait for the FIFO to be idle, then unload: a request still running makes the unload a 409, and the round
    owes the idle unload its 200."""
    for _ in range(tries):
        if not _wait_idle(svc, timeout=0.25):
            continue
        res = post(port, "/models/unload", b"{}")
        if res.status == 200:
            return res.json().get("status", {}).get("value")
        if res.status != 409:
            return f"HTTP {res.status} {res.body[:120]!r}"
        time.sleep(IDLE_POLL_S)
    failures.append(f"{label}: the unload never got past a busy state")
    return "busy"


def _wait_drain(baseline, grace=DRAIN_S):
    """The server's per-request threads (a handler, a client-watch) end on their own; anything of theirs still
    alive after the grace is a leak.  `baseline` is the set of the server's own Thread objects: compared by
    identity, not by ident - an ident is reused once its thread ends, and a leaked thread that reuses one would
    otherwise read as the server's own."""
    deadline = time.monotonic() + grace
    leaked = set()
    while time.monotonic() < deadline:
        leaked = {t.name for t in threading.enumerate()
                  if t.is_alive() and t not in baseline and not t.name.startswith("ThreadPool")}
        if not leaked:
            return set()
        time.sleep(0.1)
    return leaked


def check_death(failures, label, res, ep, stream):
    """The engine died mid-answer: the non-stream 503 ERR-14 (engine_crashed), or the stream's own error - then
    the stream still ends as its API says."""
    if not stream:
        check_envelope(failures, label, res, 503, "ERR-14", contains="the next request restarts it")
        return
    text = res.body.decode(errors="replace")
    if ep == "/v1/chat/completions":
        lines = data_lines(res.body)
        if not any('"saguaro_code": "ERR-9"' in ln for ln in lines):
            failures.append(f"{label}: no ERR-9 envelope in the stream ({lines[:2]})")
        if not lines or lines[-1] != "data: [DONE]":
            failures.append(f"{label}: the error stream does not end with data: [DONE] (tail {lines[-2:]})")
    elif ep == "/v1/messages":
        events = [e for e, _ in sse_events(res.body) if e]
        if not events or events[-1] != "error":
            failures.append(f"{label}: the error stream does not end with event: error (tail {events[-2:]})")
        elif '"type": "api_error"' not in text:
            failures.append(f"{label}: the error event is not an api_error ({text[:160]!r})")
    elif ep == "/v1/responses":
        events = [e for e, _ in sse_events(res.body) if e]
        if not events or events[-1] != "response.failed":
            failures.append(f"{label}: the error stream does not end with event: response.failed "
                             f"(tail {events[-2:]})")
    elif ep == "/api/chat":
        lines = data_lines(res.body)
        if not lines or '"saguaro_code": "ERR-9"' not in lines[-1]:
            failures.append(f"{label}: the error stream does not end with an ERR-9 envelope "
                             f"(tail {lines[-1:]})")
        elif json.loads(lines[-1]).get("done"):
            failures.append(f"{label}: the failed answer still says done")
    if res.timeout:
        failures.append(f"{label}: the read timed out")


class ServerHuntStressTest(unittest.TestCase):
    """The seeded rounds: every seed is a round on its own server, and the round must hold.  The seeds are the
    fixed set (SERVER_HUNT_TEST_STRESS_SEEDS replaces them); two seeds per chaos, so every chaos runs at least
    twice and none of them is a one-off the suite would never draw."""

    def test_stress_rounds(self):
        seeds_env = os.environ.get("SERVER_HUNT_TEST_STRESS_SEEDS")
        seeds = tuple(int(s) for s in seeds_env.split(",")) if seeds_env else DEFAULT_SEEDS
        failures = []
        for seed in seeds:
            stress_round(seed, failures)
        self.assertEqual(failures, [], "\n".join(failures))


class PlantedFaultTest(unittest.TestCase):
    """The proof that the hunt can fail: three faults planted in the server's own code paths - an anthropic stream
    that never says message_stop, an error envelope that lost its saguaro_code, a client-watch thread that never
    ends.  Each is shown caught by the very check the round makes with it, with a passing control beside it (the
    check is quiet when the fault is not planted, so a green here means the catch works, not that nothing ran).
    The envelope fault is also shown through a whole round: seed 130's own drawn requests, with the fault in, come
    back failed."""

    @contextlib.contextmanager
    def server(self):
        log = io.StringIO()
        tok = ByteTokenizer()
        eng = HuntEngine(tok)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.model_management = True
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            httpd = serve(svc, port=0)
            try:
                yield httpd.server_address[1], svc, eng
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_anthropic_stream_that_never_says_message_stop(self):
        recipe = {"path": "/v1/messages", "content": "plain", "stream": True}
        body = json.dumps(build_body(recipe, "n1")).encode()
        with self.server() as (port, svc, eng):
            f = []
            check_answer(f, "control", post(port, "/v1/messages", body), recipe)
            self.assertEqual(f, [], f"the control failed - the harness is broken: {f}")
            orig = server_mod.anthropic_events

            def without_message_stop(*a, **kw):
                for item in orig(*a, **kw):
                    if not (item is not None and item[0] == "message_stop"):
                        yield item

            with mock.patch.object(server_mod, "anthropic_events", without_message_stop):
                f = []
                check_answer(f, "planted", post(port, "/v1/messages", body), recipe)
            self.assertTrue(f, "the harness did not catch the stream without its message_stop")
            self.assertIn("message_stop", f[0])

    def test_envelope_that_lost_its_saguaro_code(self):
        body = json.dumps({"messages": []}).encode()
        orig = errors_mod.envelope

        def without_saguaro_code(kind, message, **extra):
            out = orig(kind, message, **extra)
            out.get("error", {}).pop("saguaro_code", None)
            return out

        with self.server() as (port, svc, eng):
            f = []
            check_envelope(f, "control", post(port, "/v1/chat/completions", body), 400, "ERR-2")
            self.assertEqual(f, [], f"the control failed - the harness is broken: {f}")
            with mock.patch.object(errors_mod, "envelope", without_saguaro_code):
                f = []
                check_envelope(f, "planted", post(port, "/v1/chat/completions", body), 400, "ERR-2")
            self.assertTrue(f, "the harness did not catch the envelope without its saguaro_code")
            self.assertIn("saguaro_code", f[0])
        # the same fault through a whole round: seed 130's drawn requests come back failed
        failures = []
        with mock.patch.object(errors_mod, "envelope", without_saguaro_code):
            stress_round(130, failures)
        self.assertTrue(failures, "a whole round did not notice the envelope without its saguaro_code")
        self.assertTrue(any("saguaro_code" in x for x in failures), failures)

    def test_client_watch_thread_that_never_ends(self):
        recipe = {"path": "/v1/chat/completions", "content": "plain"}
        body = json.dumps(build_body(recipe, "n1")).encode()
        stop = threading.Event()

        def leaking(handler, cancel, every=0.5):
            threading.Thread(target=stop.wait, name="client-watch", daemon=True).start()

        try:
            with self.server() as (port, svc, eng):
                baseline = {t for t in threading.enumerate() if t.is_alive()}
                f = []
                check_answer(f, "control", post(port, "/v1/chat/completions", body), recipe)
                self.assertEqual(f, [], f"the control failed - the harness is broken: {f}")
                self.assertEqual(_wait_drain(baseline, grace=3.0), set(),
                                 "the control round left a thread of its own behind")
                with mock.patch.object(server_mod, "watch_client", leaking):
                    f = []
                    check_answer(f, "planted", post(port, "/v1/chat/completions", body), recipe)
                    self.assertEqual(f, [], f"the leak broke the answer itself: {f}")
                    leaked = _wait_drain(baseline, grace=1.5)
                self.assertTrue(leaked, "the harness did not catch the watch thread that never ends")
        finally:
            stop.set()


if __name__ == "__main__":
    unittest.main()