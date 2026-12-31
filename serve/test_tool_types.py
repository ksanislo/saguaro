"""Tool-call arguments by their schema's type, also when the model writes them as Python (Qwen4: `False` for a boolean),
in Qwen's form and GLM's, whole and streamed.    python -m unittest serve.test_tool_types"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import OutputParser, arg_value, parse_tool_call  # noqa: E402

T = lambda *t: {"type": list(t) if len(t) > 1 else t[0]}   # noqa: E731
ANY = lambda *t: {"anyOf": [{"type": x} for x in t]}       # noqa: E731
CASES = [   # schema, what the model wrote, what the client gets
    (T("boolean"), "False", False), (T("boolean"), "True", True), (T("boolean"), "false", False), (T("boolean"), "TRUE", True),
    (T("boolean"), '"False"', False), (T("boolean"), "off", "off"), (ANY("boolean", "null"), "False", False),
    (ANY("boolean", "null"), "None", None), (T("string", "null"), "None", None), (T("integer"), "5", 5), (T("integer"), '"5"', 5),
    (T("number"), "-2.5", -2.5), (T("integer", "null"), "None", None), (T("integer"), "None", "None"),
    (T("array"), "['a', True, None]", ["a", True, None]), (T("array"), '["a", 1]', ["a", 1]), (T("array"), "('a', 'b')", ["a", "b"]),
    (T("object"), "{'on': False, 'n': 3}", {"on": False, "n": 3}), (T("object"), '{"on": false}', {"on": False}),
    (T("object"), "{1, 2}", "{1, 2}"), (T("array"), "[open('x')]", "[open('x')]"),
    (T("string"), "False", "False"), (T("string"), "123", "123"), (T("string"), "None", "None"), (ANY("string", "null"), "123", "123"),
    (T("string", "integer"), "7", 7), (T("string"), "{'a': 1}", "{'a': 1}"), ({}, "False", "False"), ({}, "3", 3), (None, "true", True),
]
QWEN = "<tool_call>\n<function=t>\n<parameter=p>\n%s\n</parameter>\n</function>\n</tool_call>"
GLM = "<tool_call>t\n<arg_key>p</arg_key>\n<arg_value>%s</arg_value>\n</tool_call>"


def streamed(text, tools, step):
    p = OutputParser(thinking=False, tools=tools, stream_tools=True)
    ev = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])] + list(p.finish())
    return json.loads("".join(e.text for e in ev if e.kind == "tool_args")), [e.call.arguments for e in ev if e.kind == "tool_call"]


class ToolTypes(unittest.TestCase):
    def same(self, got, want, note):
        self.assertEqual((type(got), got), (type(want), want), note)

    def test_every_type_every_way(self):
        for prop, wrote, want in CASES:
            tool = {"name": "t", "parameters": {"type": "object", "properties": {"p": prop} if prop is not None else {}}}
            self.same(arg_value(wrote, prop), want, (prop, wrote))
            for form in (QWEN, GLM):
                text = form % wrote
                body = text[len("<tool_call>"):-len("</tool_call>")]
                self.same(parse_tool_call(body, tool).arguments["p"], want, (prop, wrote, "whole"))
                for step in (1, 7, 1000):
                    args, calls = streamed(text, [tool], step)
                    self.same(args["p"], want, (prop, wrote, form[:20], "streamed", step))
                    self.same(calls[0]["p"], want, (prop, wrote, form[:20], "the call", step))

    def test_the_lamp(self):
        tool = {"name": "light_set", "parameters": {"type": "object", "required": ["room", "on"],
                                                    "properties": {"room": T("string"), "on": T("boolean")}}}
        text = ("<tool_call>\n<function=light_set>\n<parameter=room>\nkitchen\n</parameter>\n<parameter=on>\nFalse\n"
                "</parameter>\n</function>\n</tool_call>")
        self.assertEqual(streamed(text, [tool], 3)[0], {"room": "kitchen", "on": False})


if __name__ == "__main__":
    unittest.main()
