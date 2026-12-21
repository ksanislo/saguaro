"""serve/test_mistral5_encoding.py - NemoChonk (Mistral 5 Nano) in the frontend and the server: Mistral's v15
chat template detected and rendered at every level a client names (low / high / max by the template's own
names, the default high, "thinking off" low - there is no "off"), the port at serve/mistral5_encoding.py
rendering exactly what the pinned jinja renders - the [SYSTEM_PROMPT] header, the tools and their calling
instructions, every effort, multi-message turns, media, the late system turn, and its own refusals in its own
words - the answers (<|think|> reasoning, [TOOL_CALLS]name[ARGS]{json} calls) read into reasoning, answer and
tool calls however the stream is cut, with Basalt #3201's in-string markers read as the argument's text, a
required call's prefill opened in the prompt with the body read from the stream, tool_choice none leaving the
prompt tool-free, the end of turn a stop, and the family's own numbers (the stops, the model card's sampling,
the efforts) where the server's branches reach through.

    python -m unittest serve.test_mistral5_encoding

Offline, no GPU: the template is tools/mistral5/chat_template.jinja (the pin - authored to the published
spec, its README says so), the tokenizer a small stand-in with the template's marks as single tokens, the
engine a scripted one.
"""
from __future__ import annotations

import hashlib
import json
import threading
import unittest
import urllib.request
from pathlib import Path

from serve import server
from serve import mistral5_encoding as M
from serve.families import mistral5 as family
from serve.frontend import ChatTemplate, OutputParser, anthropic_to_messages, effort_kwargs, openai_to_messages
from serve.server import ByteTokenizer, Service

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "mistral5" / "chat_template.jinja"
PUBLIC_SHA256 = "8a731f597bcac465af105334c782462e495ebeaf44a270ceb01aef87c31a2ab7"
MARKS = ["<|begin_of_text|>", "<|end_of_text|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>",
         "<|think|>", "<|/think|>", "[TOOL_CALLS]", "[ARGS]", "<|image|>", "<|video|>"]
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "The weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]
ASK = [{"role": "user", "content": "Weather in Paris?"}]
TOOL_ROUND_ARGS = {"city": "Paris & \"x\" <y>", "days": 2, "opts": {"a": [1, {"b": None}]},
                    "flag": True}


def public() -> ChatTemplate:
    return ChatTemplate(PUBLIC)


def call_line(name="get_weather", args=None) -> str:
    """A tool call line as the model writes it."""
    return "[TOOL_CALLS]" + name + "[ARGS]" + json.dumps(args if args is not None else {"city": "Paris"},
                                                         ensure_ascii=False)


class Mistral5Tok(ByteTokenizer):
    """ByteTokenizer with the template's marks as one token each; its eos the end of text."""
    SPECIALS = ByteTokenizer.SPECIALS + MARKS
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": special_tokens["<|end_of_text|>"]}


class Scripted:
    """Request k's answer is scripts[k] (the last one again after that), then the end of text.  Records every
    prompt.  Like maya-ik2: no logprobs, no logit bias, one conversation."""

    def __init__(self, tok, *scripts):
        self.tok, self.max_context, self.scripts = tok, 32768, scripts
        self.prompts, self.sampling = [], []
        self.info = {"engine": "nc", "engine_kind": "nc"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.sampling.append(dict(sampling or {}))
        text = self.scripts[min(len(self.prompts), len(self.scripts)) - 1]
        for t in (self.tok.encode(text, parse_special=True) + [self.tok.special_tokens["<|end_of_text|>"]])[:max_new]:
            yield t


def service(*scripts):
    tok = Mistral5Tok()
    eng = Scripted(tok, *scripts)
    return Service(eng, tok, public()), eng, tok


def answer(svc, req):
    msgs, tools, kw = openai_to_messages(req, mistral5=True)
    ids, thinking, max_new = svc.prepare(msgs, tools, kw, req.get("max_tokens", 500))
    sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
    events, done = [], None
    for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()):
        if kind == "event":
            events.append(x)
        elif kind == "done":
            done = x
    return {"content": "".join(e.text for e in events if e.kind == "content"),
            "reasoning": "".join(e.text for e in events if e.kind == "reasoning"),
            "calls": [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"], "done": done}


# ---------------------------------------------------------------- the template: the port at the pinned jinja
# (the model's own jinja was not in this worktree - the pin is authored to the published spec, tools/mistral5/
# README.md - so the cases below are this tree's own, over the ground the plan names: tools, multi-message,
# every effort level)
PARITY = {
    "plain": ([{"role": "user", "content": "Hello"}], None, {}),
    "system": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None, {}),
    "tools": ([{"role": "user", "content": "Weather?"}], TOOLS, {}),
    "flat tool": ([{"role": "user", "content": "x"}],
                  [{"name": "flat", "description": "A flat tool.", "parameters": {"type": "object"}}], {}),
    "empty params": ([{"role": "user", "content": "x"}],
                     [{"type": "function", "function": {"name": "noop"}}], {}),
    "tool round": ([{"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": "", "reasoning_content": "look it up",
                     "tool_calls": [{"id": "c1", "function": {"name": "get_weather",
                                                              "arguments": TOOL_ROUND_ARGS}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "21C"}], TOOLS, {}),
    "tool round named": ([{"role": "user", "content": "Weather?"},
                          {"role": "assistant", "content": None, "tool_calls": [
                              {"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                          {"role": "tool", "name": "get_weather", "content": "21C"}], TOOLS, {}),
    "tool round by name": ([{"role": "user", "content": "Weather?"},
                            {"role": "assistant", "content": "", "tool_calls": [
                                {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                            {"role": "tool", "name": "get_weather", "content": "21C"}], TOOLS, {}),
    "multi turn": ([{"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello! ", "reasoning_content": " thinking \n"},
                    {"role": "user", "content": "And now?"}], None, {}),
    "multi assistant": ([{"role": "user", "content": "q"},
                         {"role": "assistant", "content": "part one"},
                         {"role": "assistant", "content": "part two"}], None, {}),
    "late system": ([{"role": "user", "content": "q"}, {"role": "system", "content": "dev note"},
                     {"role": "user", "content": "x"}], None, {}),
    "control seq": ([{"role": "user", "content": "say <|user|> and <|image|> and <|video|> and [TOOL_CALLS]"}],
                    None, {}),
    "effort low": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "low"}),
    "effort high": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "high"}),
    "effort max": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "max"}),
    "no effort": ([{"role": "user", "content": "Hi"}], None, {}),
    "developer": ([{"role": "developer", "content": "dev instructions"}, {"role": "user", "content": "Hi"}],
                  None, {}),
    "media": ([{"role": "user", "content": [{"type": "text", "text": "what?"},
                                            {"type": "image_url", "image_url": {"url": "http://x/p.png"}},
                                            {"type": "video_url", "video_url": {"url": "http://x/v.mp4"}}]}],
              None, {}),
    "bad effort": ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "ultra"}),
    "tool no name": ([{"role": "user", "content": "x"}, {"role": "tool", "content": "result"}], TOOLS, {}),
    "args string": ([{"role": "user", "content": "x"},
                     {"role": "assistant", "content": "", "tool_calls": [
                         {"id": "c1", "function": {"name": "get_weather",
                                                   "arguments": "{\"city\": \"Paris\"}"}}]}], TOOLS, {}),
}


class Template(unittest.TestCase):
    def test_public_copy(self):   # (line endings aside: a checkout may rewrite them)
        raw = PUBLIC.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PUBLIC_SHA256)

    def test_detected(self):
        t = public()
        self.assertTrue(t.mistral5)
        self.assertFalse(t.glimmer or t.inkling or t.minimax or t.deepseek or t.glm_effort or t.forced_thinking)

    def test_other_templates_are_not(self):
        for path in ("serve/chat_template.jinja", "serve/glm5_chat_template.jinja", "tools/mm3/chat_template.jinja",
                     "tools/ds4/chat_template.jinja", "tools/ik2/chat_template.jinja",
                     "tools/glimmer/chat_template.jinja"):
            self.assertFalse(ChatTemplate(ROOT / path).mistral5, path)

    def test_levels(self):
        # low / high / max by the template's own names; the default high; "thinking off" is low (there is no
        # "off"); medium and xhigh reach the template by the server's map; auto is the model's own default
        t = public()
        self.assertIn("Reasoning effort: high.", t.render(ASK))          # (nothing named: the template's default)
        for word, said in ((None, "high"), ("auto", "high"), ("none", "low"), (False, "low"), ("low", "low"),
                           ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max")):
            with self.subTest(word=word):
                out = t.render(ASK, **effort_kwargs(word))
                self.assertIn("Reasoning effort: " + said + ".", out)

    def test_port_parity(self):
        # the Python port renders what the pinned jinja renders, case for case - its refusals in its own words
        # (the jinja raises through raise_exception, the port through Mistral5TemplateError: same message)
        t = public()
        for name, (messages, tools, kw) in PARITY.items():
            with self.subTest(case=name):
                try:
                    j = t.template.render(messages=messages, tools=tools, add_generation_prompt=True, **kw)
                    jexc = None
                except Exception as e:      # noqa: BLE001 - the point is the message, not the class
                    j, jexc = None, str(e)
                try:
                    p = M.render(messages, tools=tools, add_generation_prompt=True, **kw)
                    pexc = None
                except M.Mistral5TemplateError as e:
                    p, pexc = None, str(e)
                if jexc is not None:
                    self.assertEqual(pexc, jexc, name)
                else:
                    self.assertIsNone(pexc, name)
                    self.assertEqual(p, j, name)

    def test_port_refusal_is_its_own(self):
        with self.assertRaises(M.Mistral5TemplateError):
            M.render([{"role": "user", "content": "Hi"}], reasoning_effort="ultra")


# ---------------------------------------------------------------- the answer: however the stream is cut
PARSER = {
    "reasoning+answer": ("<|think|>Let me think.<|/think|>Hi there!", "Let me think.", "Hi there!", []),
    "reasoning+call": ("<|think|>Need weather.<|/think|>" + call_line(), "Need weather.", "",
                       [("get_weather", {"city": "Paris"})]),
    "two calls": (call_line("a", {}) + "\n" + call_line("get_weather", {"city": "Rome", "days": 3}), "", "",
                  [("a", {}), ("get_weather", {"city": "Rome", "days": 3})]),
    # Basalt #3201's bug: the marks written inside the arguments' JSON strings are the argument's text
    "marker in string": (call_line("get_weather", {"city": "[TOOL_CALLS] Paris [ARGS]"}), "", "",
                         [("get_weather", {"city": "[TOOL_CALLS] Paris [ARGS]"})]),
    "marker in a nested string": (call_line("get_weather", {"opts": {"q": "[ARGS][TOOL_CALLS]"}}), "", "",
                                  [("get_weather", {"opts": {"q": "[ARGS][TOOL_CALLS]"}})]),
    # a string value's quotes, newlines and marks escape as they stream, so the call's arguments are the value
    "escaped string": (call_line("get_weather", {"city": 'line1\nline2 "quoted" <not|a|mark>'}), "", "",
                       [("get_weather", {"city": 'line1\nline2 "quoted" <not|a|mark>'})]),
    "integer value": (call_line("get_weather", {"days": 3}), "", "", [("get_weather", {"days": 3})]),
    "json values": (call_line("get_weather", {"days": 3, "flag": True, "none": None, "opts": {"a": [1, 2]}}),
                    "", "", [("get_weather", {"days": 3, "flag": True, "none": None, "opts": {"a": [1, 2]}})]),
    # a think block after an answer part reopens the reasoning in the same answer
    "think reopen": ("<|think|>one<|/think|>answer<|think|>two<|/think|>done", "onetwo", "answerdone", []),
    # off shape: the text that is not a call goes out as the answer's, and the stream resyncs
    "off shape": ("[TOOL_CALLS]not a call at all\nreal answer", "",
                  "[TOOL_CALLS]not a call at all\nreal answer", []),
    "prose": ("<|think|>thinking<|/think|>Just words.", "thinking", "Just words.", []),
}


class Parser(unittest.TestCase):
    def feed(self, text, step):
        p, events = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                 mistral5=True), []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])

    def test_however_cut(self):
        for name, (text, reasoning, content, calls) in PARSER.items():
            for step in (1, 2, 3, 5, 7, 13, 1000):
                with self.subTest(name=name, step=step):
                    self.assertEqual(self.feed(text, step), (reasoning, content, calls))

    def test_split_at_every_byte(self):
        # (the plan's "the streaming parser on split chunks": every two-piece cut of every case, on top of the
        # cuts above)
        for name, (text, reasoning, content, calls) in PARSER.items():
            for cut in range(len(text) + 1):
                with self.subTest(name=name, cut=cut):
                    p = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                     mistral5=True)
                    events = p.feed(text[:cut]) + p.feed(text[cut:]) + p.finish()
                    self.assertEqual(("".join(e.text for e in events if e.kind == "reasoning"),
                                      "".join(e.text for e in events if e.kind == "content"),
                                      [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]),
                                     (reasoning, content, calls))

    def test_a_call_cut_off_by_max_tokens(self):
        # (the answer cut inside a streamed call: the pieces a client has are the call's, closed by OutputParser's
        # finish the way it ends any model's - the final event carries no parsed arguments: OutputParser's own way)
        text = "<|think|>x<|/think|>[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa"
        for step in (1, 5, 1000):
            with self.subTest(step=step):
                p = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                 mistral5=True)
                events = []
                for i in range(0, len(text), step):
                    events += p.feed(text[i:i + step])
                events += p.finish()
                self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")),
                                 {"city": "Pa"})
                self.assertEqual([e.call.name for e in events if e.kind == "tool_call"], ["get_weather"])

    def test_reasoning_never_reaches_the_answer(self):
        # (the plan's rule: <|think|> ... <|/think|> is the reasoning whatever the cut; a think block between
        # answer parts is still the reasoning, and the answer is the text outside the blocks alone)
        text = "<|think|>secret plan<|/think|>working<|think|>more planning<|/think|>done"
        for step in (1, 3, 7, 1000):
            with self.subTest(step=step):
                reasoning, content, _ = self.feed(text, step)
                self.assertEqual((reasoning, content), ("secret planmore planning", "workingdone"))
                self.assertNotIn("secret", content)
                self.assertNotIn("planning", content)


# ---------------------------------------------------------------- the server
class Serving(unittest.TestCase):
    def test_stop(self):
        svc, _, tok = service("x")
        eos = tok.special_tokens["<|end_of_text|>"]
        self.assertIn(eos, svc.stop_ids)
        self.assertEqual(svc.eos_ids, {eos})

    def test_thinking_and_answer(self):
        svc, eng, tok = service("<|think|>Thinking.<|/think|>Hello.")
        got = answer(svc, {"messages": ASK})
        self.assertEqual((got["reasoning"], got["content"], got["calls"]), ("Thinking.", "Hello.", []))
        self.assertTrue(tok.decode(eng.prompts[0]).endswith("<|assistant|>\n"))

    def test_effort(self):
        svc, eng, tok = service("<|think|>ok<|/think|>Hi.")
        answer(svc, {"messages": ASK})                                    # (nothing named: the default high)
        for word in ("low", "medium", "high", "xhigh", "max"):
            answer(svc, {"messages": ASK, "reasoning_effort": word})
        answer(svc, {"messages": ASK, "chat_template_kwargs": {"enable_thinking": False}})   # (thinking off: low)
        said = [tok.decode(p) for p in eng.prompts]
        for text, level in zip(said, ("high", "low", "high", "high", "max", "max", "low")):
            self.assertIn("Reasoning effort: " + level + ".", text)

    def test_default_effort(self):
        svc, eng, _ = service("<|think|>ok<|/think|>Hi.")
        svc.default_effort = "high"                    # (the run config's level: maya_quants' mistral5 row)
        answer(svc, {"messages": ASK})
        self.assertIn("Reasoning effort: high.", eng.tok.decode(eng.prompts[0]))

    def test_tool_call(self):
        svc, _, _ = service("<|think|>Look it up.<|/think|>" + call_line())
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris"})])
        self.assertEqual(got["reasoning"], "Look it up.")
        self.assertEqual(got["content"], "")

    def test_tool_call_marker_in_string(self):
        # (Basalt #3201's bug end to end: the marks written inside the arguments are the argument's text)
        svc, _, _ = service(call_line("get_weather", {"city": "[TOOL_CALLS] Paris [ARGS]"}))
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual(got["calls"], [("get_weather", {"city": "[TOOL_CALLS] Paris [ARGS]"})])

    def test_required_call_named(self):
        # (the prefill opens the call line in the prompt; the model writes the JSON object)
        svc, eng, tok = service(json.dumps({"city": "Rome"}))
        got = answer(svc, {"messages": ASK, "tools": TOOLS,
                           "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        self.assertTrue(tok.decode(eng.prompts[0]).endswith("[TOOL_CALLS]get_weather[ARGS]"))
        self.assertEqual(got["calls"], [("get_weather", {"city": "Rome"})])
        self.assertEqual(got["content"], "")

    def test_required_call_any_tool(self):
        # (no name: the prefill is the marker alone and the model names the tool itself)
        svc, eng, tok = service("get_weather[ARGS]" + json.dumps({"city": "Paris"}))
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "required"})
        self.assertTrue(tok.decode(eng.prompts[0]).endswith("[TOOL_CALLS]"))
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris"})])
        self.assertEqual(got["content"], "")

    def test_required_call_nothing_written(self):
        # (the degenerate answer: the prefill is the prompt's, never the answer's - nothing goes out)
        svc, _, _ = service("")
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "required"})
        self.assertEqual((got["content"], got["calls"], got["reasoning"]), ("", [], ""))

    def test_tool_choice_none(self):
        # (none leaves the prompt tool-free - the model cannot call, and nothing is forced)
        svc, eng, tok = service("<|think|>none<|/think|>I cannot call tools.")
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "none"})
        self.assertEqual(got["content"], "I cannot call tools.")
        self.assertEqual(got["calls"], [])
        self.assertNotIn("get_weather", tok.decode(eng.prompts[0]))

    def test_tool_round_trip(self):
        # (the adapters keep a call's id and a result's name: the template names the result by them)
        call = {"id": "c1", "type": "function", "function": {"name": "get_weather",
                                                             "arguments": '{"city": "Paris"}'}}
        req = {"messages": ASK + [{"role": "assistant", "content": None, "tool_calls": [call]},
                                  {"role": "tool", "tool_call_id": "c1", "content": "21C"}],
               "tools": TOOLS}
        msgs, tools, kw = openai_to_messages(req, mistral5=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "c1")
        self.assertEqual(msgs[2]["tool_call_id"], "c1")
        prompt = public().render(msgs, tools=tools, **kw)
        self.assertIn("<|tool|>\nget_weather\n21C", prompt)

    def test_anthropic_round_trip(self):
        req = {"max_tokens": 100, "tools": [{"name": "get_weather", "description": "Weather.",
                                             "input_schema": TOOLS[0]["function"]["parameters"]}],
               "messages": [{"role": "user", "content": "Weather in Paris?"},
                            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1",
                                                               "name": "get_weather", "input": {"city": "Paris"}}]},
                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                                          "content": "21C"}]}]}
        msgs, tools, kw = anthropic_to_messages(req, mistral5=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "toolu_1")
        self.assertEqual(msgs[2]["tool_call_id"], "toolu_1")
        prompt = public().render(msgs, tools=tools, **kw)
        self.assertIn("<|tool|>\nget_weather\n21C", prompt)


class ServingHttp(unittest.TestCase):
    """The fake engine end to end through the server's APIs: a tool call comes back on /v1/chat/completions."""

    def setUp(self):
        self.svc, self.eng, self.tok = service(call_line())
        self.httpd = server.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def test_chat_completions_tool_call(self):
        out = self.post("/v1/chat/completions", {"messages": ASK, "tools": TOOLS})
        msg = out["choices"][0]["message"]
        self.assertEqual(msg.get("content") or "", "")
        calls = msg["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})


# ---------------------------------------------------------------- the family's own numbers
class Family(unittest.TestCase):
    def test_the_pins(self):
        self.assertEqual((ROOT / family.TEMPLATE).resolve(), PUBLIC)
        self.assertEqual(hashlib.sha256(PUBLIC.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), PUBLIC_SHA256)
        # (the fixture's ids - tools/test_mistral5_tokenizer.py's vocabulary; the release's GGUF replaces them)
        self.assertEqual(family.SPECIALS["bos"], 265)
        self.assertEqual(family.SPECIALS["eos"], 266)
        self.assertEqual(family.SPECIALS["user"], 268)
        self.assertEqual(family.SPECIALS["think"], 271)
        self.assertEqual(family.SPECIALS["tool_calls"], 273)
        self.assertEqual(family.SPECIALS["args"], 274)

    def test_the_numbers(self):
        self.assertEqual(family.stops(), ("<|end_of_text|>",))
        self.assertEqual(family.sampling(), {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertEqual(family.effort_for(None), "low")         # ("thinking off" is low; there is no "off")
        self.assertEqual(family.effort_for("low"), "low")
        self.assertEqual(family.effort_for("medium"), "high")
        self.assertEqual(family.effort_for("high"), "high")
        self.assertEqual(family.effort_for("xhigh"), "max")
        self.assertEqual(family.effort_for("max"), "max")
        self.assertEqual(family.effort_for("ultra"), "high")     # (the default)
        self.assertEqual(family.parser_kwargs(), {"mistral5": True})
        self.assertEqual(M.ANSWER_RESERVE, 32768)
        self.assertEqual(M.PRE_TOKENIZER, "tekken")

    def test_force_prefill(self):
        self.assertEqual(family.force_prefill("get_weather"), "[TOOL_CALLS]get_weather[ARGS]")
        self.assertEqual(family.force_prefill(""), "[TOOL_CALLS]")

    def test_maya_quants(self):
        Q = server.maya_quants
        cfg = {"exe": "/saguaro/bin/saguaro-mistral5", "args": ["--model", "/models/NemoChonk-Nano.gguf"],
               "model_name": "NemoChonk-Nano-95B-A7B-Preview"}
        self.assertEqual(Q.family_of(cfg), "mistral5")
        self.assertEqual(Q.family_of({"installer": {"family": "mistral5"}}), "mistral5")
        self.assertEqual(Q.model_defaults(cfg), ({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, "high"))


if __name__ == "__main__":
    unittest.main()