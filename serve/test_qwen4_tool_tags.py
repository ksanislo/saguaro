"""serve/test_qwen4_tool_tags.py - Qwen4's <tool_call> / </tool_call> read by token id (basalt 617815d5): the server
writes the model's call tokens as marks (frontend.CALL_MARK), and OutputParser(call_marks=True) opens and closes a call
only at them, so a reply that spells the tag as text (prose about tool calling) keeps it as text; a mark left in the
reasoning or in a call that does not parse goes out as the tag's text; a forced call's prefill is the token's mark.

    python -m unittest serve.test_qwen4_tool_tags

Offline, no GPU: test_qwen4_frontend's byte tokenizer (the tags as single tokens) and scripted engine.
"""
from __future__ import annotations

import threading
import unittest

from serve.frontend import CALL_MARK, CALL_MARK_END, OutputParser, openai_to_messages, unmark
from serve.test_qwen4_frontend import Q4Tok, Scripted, TOOLS, template
from serve.server import Service

CALL = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
PROSE = "Write <tool_call> then the function, then </tool_call>."


def parse(text: str, step: int = 0, thinking: bool = False) -> list:
    p = OutputParser(thinking=thinking, tools=TOOLS, stream_tools=True, call_marks=True, token_only_end=True)
    pieces = [text[i:i + step] for i in range(0, len(text), step)] if step else [text]
    evs = [e for s in pieces for e in p.feed(s)] + p.finish()
    return evs


def summary(evs) -> dict:
    return {"content": "".join(e.text for e in evs if e.kind == "content"),
            "reasoning": "".join(e.text for e in evs if e.kind == "reasoning"),
            "calls": [[e.call.name, e.call.arguments] for e in evs if e.kind == "tool_call"]}


class Parser(unittest.TestCase):
    def test_prose_spelling_the_tag_is_text(self):
        got = summary(parse(PROSE))
        self.assertEqual((got["content"], got["calls"]), (PROSE, []))

    def test_a_marked_call_parses(self):
        got = summary(parse("Checking.\n\n" + CALL_MARK + "\n" + CALL + CALL_MARK_END))
        self.assertEqual(got["content"], "Checking.")
        self.assertEqual(got["calls"], [["get_weather", {"city": "Paris"}]])

    def test_streamed_as_whole(self):
        text = PROSE + "\n" + CALL_MARK + "\n" + CALL + CALL_MARK_END
        whole = summary(parse(text))
        for step in (1, 3, 7):
            self.assertEqual(summary(parse(text, step)), whole, step)
        self.assertEqual(whole["calls"], [["get_weather", {"city": "Paris"}]])

    def test_a_call_while_thinking_stays_reasoning_as_tags(self):
        got = summary(parse(CALL_MARK + "\n" + CALL + CALL_MARK_END, thinking=True))
        self.assertEqual((got["calls"], got["reasoning"]), ([], "<tool_call>\n" + CALL + "</tool_call>"))

    def test_a_call_that_does_not_parse_goes_out_as_tags(self):
        # (test_server's #613 body; not streamed, so never announced: the text as the model wrote it)
        bad = "write<arg_key>path</arg_key>oops<arg_value>PLAN.md</arg_value>"
        tools = [{"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
        p = OutputParser(thinking=False, tools=tools, call_marks=True)
        got = summary(p.feed("Writing." + CALL_MARK + bad + CALL_MARK_END + " Then more.") + p.finish())
        self.assertEqual((got["calls"], p.malformed), ([], [bad]))
        self.assertIn("<tool_call>" + bad + "</tool_call>", got["content"])
        self.assertNotIn(CALL_MARK, got["content"])

    def test_an_unclosed_call_ends_as_tags(self):
        p = OutputParser(thinking=False, tools=TOOLS, call_marks=True)
        got = summary(p.feed("Hm. " + CALL_MARK + "\n<function=x>") + p.finish())
        self.assertEqual(got["content"], "Hm. <tool_call>\n<function=x>")

    def test_text_parser_unchanged(self):
        # (a template without call tokens: the tag as text still opens a call)
        p = OutputParser(thinking=False, tools=TOOLS)
        got = summary(p.feed("<tool_call>\n" + CALL + "</tool_call>") + p.finish())
        self.assertEqual(got["calls"], [["get_weather", {"city": "Paris"}]])

    def test_unmark(self):
        self.assertEqual(unmark("a" + CALL_MARK + "b" + CALL_MARK_END), "a<tool_call>b</tool_call>")
        self.assertEqual(unmark("plain"), "plain")


class ProseEngine(Scripted):
    """Scripted, but each script's spans in `plain` are bytes - the tag written as ordinary text, not the token."""

    def __init__(self, tok, script, plain):
        super().__init__(tok, script)
        self.plain = plain

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        out = self.tok.encode(self.scripts[0], parse_special=True, plain=self.plain)
        for t in (out + [self.tok.special_tokens["<|im_end|>"]])[:max_new]:
            yield t


def run(svc, req):
    msgs, tools, kw = openai_to_messages(req)
    ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2000)
    sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
    evs = [x for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()) if kind == "event"]
    return summary(evs)


REQ = {"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS, "reasoning_effort": "none"}


class Serving(unittest.TestCase):
    def test_marks_on_for_qwen4_only(self):
        tok = Q4Tok()
        svc = Service(Scripted(tok, "x"), tok, template())
        self.assertEqual(set(svc.call_marks.values()), {CALL_MARK, CALL_MARK_END})
        self.assertEqual(svc.call_marks[tok.special_tokens["<tool_call>"]], CALL_MARK)

    def test_call_token_is_a_call(self):
        tok = Q4Tok()
        svc = Service(Scripted(tok, "<tool_call>\n" + CALL + "</tool_call>"), tok, template())
        got = run(svc, REQ)
        self.assertEqual(got["calls"], [["get_weather", {"city": "Paris"}]])

    def test_tag_as_text_is_text(self):
        tok = Q4Tok()
        text = "Use " + "<tool_call>" + " to call a tool."
        a = text.index("<tool_call>")
        svc = Service(ProseEngine(tok, text, [(a, a + len("<tool_call>"))]), tok, template())
        got = run(svc, REQ)
        self.assertEqual((got["content"], got["calls"]), (text, []))

    def test_required_call_prefill(self):
        tok = Q4Tok()
        svc = Service(Scripted(tok, CALL[len("<function=get_weather>\n"):] + "</tool_call>"), tok, template())
        req = {**REQ, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}
        got = run(svc, req)
        self.assertEqual(got["calls"], [["get_weather", {"city": "Paris"}]])


if __name__ == "__main__":
    unittest.main()
