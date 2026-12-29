"""serve/test_host_turn_reuse.py - PLAN-turn-reuse-families-144: the model host's next turn does not read the last
answer again, for every family whose chat template keeps an earlier turn's reasoning.

serve/model_host.py remembers a finished answer's tokens (serve/qfn_engine.py's TurnReuse - the qfn driver's, in use
there since c648f3bfb1) for the families whose template renders a past turn's reasoning: GLM, Ling, NemoChonk,
Inkling 2, MiniMax-M3.1 and Muse Glimmer (and qfn).  A client that sends our reply back without its thinking - or
with a tool call's arguments in another order, or its whitespace folded - gets the engine's own tokens back between
the history and the new turn, and the prompt's prefix holds to its last one.  DeepSeek and Hy4-flash are not here:
their templates expect the earlier thinking gone (REPORT-turn-reuse-families-144.md's table asks).

The turns below are each family's own template's recorded shapes (the pinned files under tools/ and serve/), as
test_qfn_turn_reuse.py's are for Qwen's.  CPU only: no GPU, no engine - the splice is Service.prepare's, over the
real templates and the byte tokenizer, and the pictures ride the family's own prepare branch as its picture tests
do.
"""
import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.qfn_engine import TurnReuse, reply_carried  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402

SYS = "You are a coding agent. Answer with the tools you have."
TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "Run a command.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"},
                                                     "workdir": {"type": "string"}},
                   "required": ["command"]}}}]
ANSWER = "Here are the files: app.py, README.md"
CALL_ARGS = {"command": "ls", "workdir": "."}
CALL_BACK = {"role": "assistant", "content": "",
             "tool_calls": [{"type": "function", "id": "c1",
                             "function": {"name": "bash",
                                          "arguments": {"workdir": ".", "command": "ls"}}}]}   # the arguments in another order

# family: (template file, the openai_to_messages flags, the answer in the family's notation - reasoning included,
# the call reply in the family's notation)
FAMILIES = {
    "glm": ("serve/glm5_chat_template.jinja", {},
            "<think>Let me look.</think>" + ANSWER,
            "<think>Let me look.</think><tool_call>bash<arg_key>command</arg_key><arg_value>ls</arg_value>"
            "<arg_key>workdir</arg_key><arg_value>.</arg_value></tool_call>"),
    "ling": ("tools/ling/chat_template.jinja", {},
             "<think>Let me look.</think>" + ANSWER,
             "<think>Let me look.</think>\n<tool_call>bash\n<arg_key>command</arg_key>\n<arg_value>ls</arg_value>\n"
             "<arg_key>workdir</arg_key>\n<arg_value>.</arg_value>\n</tool_call>"),
    "nemochonk": ("tools/mistral5/chat_template.jinja", {"mistral5": True},
                  "[THINK]Let me look.[/THINK]" + ANSWER,
                  '[THINK]Let me look.[/THINK][TOOL_CALLS]bash[ARGS]{"command": "ls", "workdir": "."}'),
    "ik2": ("tools/ik2/chat_template.jinja", {"inkling": True},
            "<|content_thinking|>Let me look.<|end_message|><|content_text|>" + ANSWER +
            "<|end_message|><|content_model_end_sampling|>",
            '<|content_thinking|>Let me look.<|end_message|><|message_model|>bash<|content_invoke_tool_json|>'
            '{"name":"bash","args":{"command":"ls","workdir":"."}}<|end_message|><|content_model_end_sampling|>'),
    "mm3": ("tools/mm3/chat_template.jinja", {},
            "<mm:think>Let me look.</mm:think>" + ANSWER,
            '<mm:think>Let me look.</mm:think>]<]minimax[>[<tool_call>]\n]<]minimax[>[<invoke name="bash">\n'
            ']<]minimax[>[<command>ls</command>]<]minimax[>[<workdir>.</workdir>]<]minimax[>[</invoke>\n'
            ']<]minimax[>[</tool_call>'),
    "glimmer": ("tools/glimmer/chat_template.jinja", {"glimmer": True},
                "<|start|>assistant to=self<|message|>Let me look.<|eom|>"
                "<|start|>assistant to=user<|message|>" + ANSWER + "<|eot|>",
                '<|start|>assistant to=self<|message|>Let me look.<|eom|><|start|>assistant to=bash<|message|>'
                '<atem:function_calls>\n<atem:invoke name="bash">\n<atem:parameter name="command">ls</atem:parameter>\n'
                '<atem:parameter name="workdir">.</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n<|eot|>'),
}


class StubEngine:
    """An engine with a TurnReuse and nothing else prepare() needs."""

    def __init__(self):
        self.turn_reuse = TurnReuse()
        self.max_context = 262144


class ReplyCarriedPerFamily(unittest.TestCase):
    """The guard's reading of each family's own spelling (serve/qfn_engine.py's reply_carried): the reasoning out
    whatever the family's notation, the arguments in any order, an edit refused."""

    def test_the_answer_without_its_reasoning_is_carried(self):
        for fam, (path, flags, wrote, call) in FAMILIES.items():
            with self.subTest(fam):
                self.assertTrue(reply_carried({"role": "assistant", "content": ANSWER}, wrote))
                self.assertFalse(reply_carried({"role": "assistant", "content": ANSWER + " and more"}, wrote))

    def test_a_call_answer_is_carried_whatever_order_its_arguments_came_in(self):
        for fam, (path, flags, wrote, call) in FAMILIES.items():
            with self.subTest(fam):
                self.assertTrue(reply_carried(CALL_BACK, call))
                edited = {"role": "assistant", "content": "",
                          "tool_calls": [{"type": "function", "id": "c1",
                                          "function": {"name": "bash", "arguments": {"command": "rm -rf /"}}}]}
                self.assertFalse(reply_carried(edited, call))

    def test_text_after_the_last_call_is_another_reply(self):
        # (REVIEW-RESULT F1: text after the last call is another reply - a client that strips it must not be taken
        #  for the engine's own, in every family's notation, as the qwen tag path's text[last_close:] does)
        tail = " and also read README"
        for fam, (path, flags, wrote, call) in FAMILIES.items():
            with self.subTest(fam):
                with_tail = call + tail
                kept = {"role": "assistant", "content": tail, "tool_calls": CALL_BACK["tool_calls"]}
                self.assertTrue(reply_carried(kept, with_tail))
                self.assertFalse(reply_carried(CALL_BACK, with_tail))


class PrepareSplicesPerFamily(unittest.TestCase):
    """The real Service.prepare() over each family's pinned template and the byte tokenizer: a reply the client
    sends back without its thinking is answered with the engine's own tokens."""

    def _turn1(self, fam, reply, tools=False):
        path, flags, _, _ = FAMILIES[fam]
        tok = ByteTokenizer()
        eng = StubEngine()
        svc = Service(eng, tok, ChatTemplate(ROOT / path))
        body = {"messages": [{"role": "system", "content": SYS},
                             {"role": "user", "content": "list the files in this folder"}], "max_tokens": 32000}
        if tools:
            body["tools"] = TOOLS
        msgs, schemas, kw = openai_to_messages(body, **flags)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            ids, _, _ = svc.prepare(msgs, schemas, kw, 32000)
        tail = kw.get("_gen_tail") or 0
        gen = tok.encode(reply)
        eng.turn_reuse.remember(ids, gen, tail, kw.get("_turn"))   # the Turn prepare rode on the messages, as the driver's
        return svc, eng, msgs, ids, gen, schemas

    def _turn2(self, svc, msgs1, back, schemas=None, question="thanks"):
        msgs = msgs1 + [back, {"role": "user", "content": question}]
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            ids, _, _ = svc.prepare(msgs, schemas, {}, 32000)
        return ids, said.getvalue()

    def test_the_reply_without_its_thinking_splices(self):
        for fam, (path, flags, wrote, call) in FAMILIES.items():
            with self.subTest(fam):
                svc, eng, msgs, ids, gen, schemas = self._turn1(fam, wrote)
                back = {"role": "assistant", "content": ANSWER}
                ids2, said = self._turn2(svc, msgs, back, schemas)
                self.assertEqual(eng.turn_reuse.figures()["hits"], 1)
                self.assertEqual(ids2[:len(ids) + len(gen)], ids + gen)   # the engine's own tokens, in order
                self.assertIn(f"for the {len(gen)} the engine wrote", said)
                self.assertNotEqual(ids2, svc.render_ids(msgs + [back, {"role": "user", "content": "thanks"}],
                                                         schemas, {}))

    def test_a_tool_call_reply_splices_whatever_order_its_arguments_came_in(self):
        for fam, (path, flags, wrote, call) in FAMILIES.items():
            with self.subTest(fam):
                svc, eng, msgs, ids, gen, schemas = self._turn1(fam, call, tools=True)
                ids2, _ = self._turn2(svc, msgs, CALL_BACK, schemas)
                self.assertEqual(eng.turn_reuse.figures()["hits"], 1)
                self.assertEqual(ids2[:len(ids) + len(gen)], ids + gen)

    def test_an_edited_reply_stays_edited(self):
        for fam, (path, flags, wrote, call) in FAMILIES.items():
            with self.subTest(fam):
                svc, eng, msgs, ids, gen, schemas = self._turn1(fam, wrote)
                back = {"role": "assistant", "content": "Here are the files: app.py and README.md"}
                ids2, _ = self._turn2(svc, msgs, back, schemas)
                self.assertEqual(eng.turn_reuse.figures()["hits"], 0)
                self.assertEqual(eng.turn_reuse.figures()["missed"].get("the reply was edited"), 1)
                self.assertEqual(ids2, svc.render_ids(msgs + [back, {"role": "user", "content": "thanks"}],
                                                      schemas, {}))

    def test_text_after_the_last_call_keeps_the_edit(self):
        # (REVIEW-RESULT F1, at the prepare level: the engine wrote a call with prose after it; a client that sent
        #  the bare call back - the prose dropped - gets its own prompt, not the splice)
        tail = " and also read README"
        for fam, (path, flags, wrote, call) in FAMILIES.items():
            with self.subTest(fam):
                svc, eng, msgs, ids, gen, schemas = self._turn1(fam, call + tail, tools=True)
                ids2, _ = self._turn2(svc, msgs, CALL_BACK, schemas)
                self.assertEqual(eng.turn_reuse.figures()["hits"], 0)
                self.assertEqual(eng.turn_reuse.figures()["missed"].get("the reply was edited"), 1)
                self.assertEqual(ids2, svc.render_ids(msgs + [CALL_BACK, {"role": "user", "content": "thanks"}],
                                                      schemas, {}))

    def test_a_history_that_moved_before_the_reply_falls_back(self):
        for fam, (path, flags, wrote, call) in FAMILIES.items():
            with self.subTest(fam):
                svc, eng, msgs, ids, gen, schemas = self._turn1(fam, wrote)
                moved = [{"role": "system", "content": "You are a different agent."}] + msgs[1:]
                ids2, _ = self._turn2(svc, moved, {"role": "assistant", "content": ANSWER}, schemas)
                self.assertEqual(eng.turn_reuse.figures()["hits"], 0)
                self.assertEqual(ids2, svc.render_ids(moved + [{"role": "assistant", "content": ANSWER},
                                                               {"role": "user", "content": "thanks"}], schemas, {}))


class PictureTok(ByteTokenizer):
    """ByteTokenizer with the NemoChonk template's picture marker as one token (as test_nemochonk_pictures' is)."""
    SPECIALS = ByteTokenizer.SPECIALS + ["[IMG]"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}


class PicturesKeepTheirPlace(unittest.TestCase):
    """(PLAN-turn-reuse-families-144 step 3) a chat with pictures behaves as before: the splice still hits, the
    picture's span is where the tower will read it, and the IMG1 blob carries it - NemoChonk's prepare branch,
    over the template's own [IMG] marker."""

    def test_a_picture_chat_splices_and_keeps_its_picture(self):
        import base64
        import io as _io
        from PIL import Image
        from serve import img1
        png = _io.BytesIO()
        Image.new("RGB", (56, 56), (10, 20, 30)).save(png, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode("ascii")
        tok = PictureTok()
        mark = tok.special_tokens["[IMG]"]
        eng = MockEngine(tok, "x", max_context=32768)
        eng.images = True
        eng.turn_reuse = TurnReuse()
        svc = Service(eng, tok, ChatTemplate(ROOT / "tools/mistral5/chat_template.jinja"))
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                        and Path(svc.embeddings.path).unlink(missing_ok=True))
        msgs, tools, kw = openai_to_messages(
            {"messages": [{"role": "system", "content": SYS},
                          {"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                                        {"type": "image_url", "image_url": {"url": url}}]}],
             "max_tokens": 32000}, mistral5=True)
        ids1, _, _ = svc.prepare(msgs, tools, kw, 32000)
        wrote = "[THINK]Let me look.[/THINK]" + ANSWER
        gen = tok.encode(wrote)
        tail = kw.get("_gen_tail") or 0
        eng.turn_reuse.remember(ids1, gen, tail, kw.get("_turn"))   # the Turn prepare rode on the messages, as the driver's
        # the answer is remembered with the marker in it: the record is the prompt before the pictures' expansion
        rec = eng.turn_reuse.ring[-1]
        self.assertEqual(rec["ids"].count(mark), 1)
        back = {"role": "assistant", "content": ANSWER}
        msgs2 = msgs + [back, {"role": "user", "content": "thanks"}]
        ids2, _, _ = svc.prepare(msgs2, tools, {}, 32000)
        self.assertEqual(eng.turn_reuse.figures()["hits"], 1)
        # the picture's span is in the history where the marker was, and the blob carries it
        self.assertEqual(ids2.count(mark), 4)                       # the tower's rows at 56 x 56
        blob = Path(svc.embeddings.path)
        self.assertTrue(blob.is_file())
        heads = img1.read_headers(blob.read_bytes())
        self.assertEqual(len(heads), 1)
        self.assertEqual((heads[0].width, heads[0].height), (56, 56))
        self.assertEqual(heads[0].start, ids2.index(mark))
        # and the engine's own tokens are the reply's: right after the remembered prompt (one marker widened
        # into the span, so three tokens wider)
        at = len(rec["ids"]) + 3
        self.assertEqual(ids2[at:at + len(gen)], gen)


if __name__ == "__main__":
    unittest.main()
