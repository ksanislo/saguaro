"""serve/mistral5_encoding.py - NemoChonk (Mistral 5 Nano)'s v15 chat format: the prompt renderer, the
streaming answer parser, and the family's own numbers (PLAN-nc-n1-5-server-family, N1.5).

The prompt: Mistral's v15 chat template (the pin at tools/mistral5/chat_template.jinja - authored to the
published spec, the model's own file not in this worktree; serve/test_mistral5_encoding.py checks the port
against the jinja case for case) rendered in Python, so the server can check it against the jinja and the
engine can read it without Jinja.  A prompt is a "[SYSTEM_PROMPT]" block (the first system / developer
message, then [AVAILABLE_TOOLS] with each tool's JSON line and the calling instructions, then "Reasoning
effort: low / high / max"), then the turns - <|system|> / <|user|> / <|assistant|> / <|tool|> each opening
with its mark - the assistant's reasoning inside <|think|> ... <|/think|>, its tool calls as
"[TOOL_CALLS]name[ARGS]{json}" lines (one line per call).  No BOS in the text: the engine adds the
vocabulary's <|begin_of_text|> itself.

The answer: `Mistral5Rewriter` reads the model's stream as it arrives - <|think|> ... <|/think|> is the
reasoning (the parser is in its reasoning state to start: NemoChonk always thinks, "thinking off" is effort
low), a "[TOOL_CALLS]" line closes the reasoning and opens a call, which becomes GLM-form tool-call markup
for OutputParser - however the stream is cut.  The arguments are one JSON object the scanner reads character
by character with its string state tracked, so a [TOOL_CALLS] or [ARGS] written inside one of the arguments'
strings is the argument's text and never a mark - Basalt #3201's bug, the in-string marker.

The numbers: the stops (the EOS, <|end_of_text|> - the turn's end), the model card's sampling (temperature
1.0, top_p 1.0, min_p 0.005 - the plan's N1.5 row), the reasoning efforts (low / high / max, the default
high, "thinking off" low - there is no "off"), answer_reserve 32K (the plan's ModelSpec: the tokens a
reasoning run leaves for the answer) and the tokenizer's pre-tokenizer name (`tekken`, through
tools/strata_tokenizer.py).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import json
import re

# ---------------------------------------------------------------- the vocabulary's marks
THINK_OPEN, THINK_CLOSE = "<|think|>", "<|/think|>"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
SYSTEM_MARK, USER_MARK, ASSISTANT_MARK, TOOL_MARK = "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>"
IMAGE_MARK, VIDEO_MARK = "<|image|>", "<|video|>"      # the template's media placeholders (N1.6's vision path swaps them)

# The marks the scanner holds while they may still be arriving whole
_TEXT_MARKS = (THINK_OPEN, THINK_CLOSE, CALLS)
_NAME_MARKS = (ARGS, THINK_OPEN, THINK_CLOSE, CALLS)
_WS = " \t\r\n"
_NAME_MAX = 256                 # a function's name is one line and never this long: past it, off shape
_STR = re.compile(r'"(?:[^"\\]|\\.)*"')   # a complete JSON string (a key, or a value's start)

# The ids that end generation: the EOS.  <|user|> and the other turn marks are stops where the vocabulary has
# them as single tokens (the server's stop_ids carries them the way it carries GLM's); the family adds the EOS.
STOP_TOKENS = ("<|end_of_text|>",)

# ---------------------------------------------------------------- the reasoning efforts
EFFORT = {"low": 1024, "high": 8192, "max": 32768}   # the template's reasoning_effort_map
DEFAULT_EFFORT = "high"
OFF_EFFORT = "low"             # "thinking off" = low; there is no "off" (the model always thinks a little)
ANSWER_RESERVE = 32768         # the plan's ModelSpec: the tokens a reasoning run leaves for the answer

# the model card's sampling (PLAN-nemochonk's N1.5 row: temperature 1.0 / top_p 1.0 / min_p 0.005)
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}

PRE_TOKENIZER = "tekken"       # the GGUF's tokenizer.ggml.pre (tools/strata_tokenizer.py knows it)

# ---------------------------------------------------------------- the answer's markup (what OutputParser reads)
THINK_END = "</think>"
THINK_AGAIN = "\x00think\x00"
CALL_START, CALL_END = "<tool_call>", "</tool_call>"
ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"
ARG_VAL, ARG_VAL_END = "<arg_value>", "</arg_value>"


class Mistral5TemplateError(ValueError):
    """The template's own refusals, in its own words (the jinja raises through raise_exception)."""


def _tojson(value) -> str:
    """The server Jinja environment's tojson (serve/frontend.py's override), so the port and the jinja agree."""
    return json.dumps(value, ensure_ascii=False)


def _esc(value) -> str:
    return str(value).replace("<|", "< |")


def _render_content(content) -> str:
    if isinstance(content, str):
        return _esc(content)
    if content is None:
        return ""
    out = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type", "")
        if kind in ("image", "input_image", "image_url"):
            out.append(IMAGE_MARK)
        elif kind in ("video", "input_video", "video_url"):
            out.append(VIDEO_MARK)
        elif kind in ("text", "input_text", "output_text"):
            out.append(_esc(part.get("text", "")))
    return "".join(out)


def _tool_line(tool) -> str:
    """One tool's JSON line, as the training renderer prints it: name, description and parameters (an absent or
    empty schema the explicit empty object, so the model always sees the shape)."""
    fn = (tool.get("function") if isinstance(tool, dict) and isinstance(tool.get("function"), dict) else tool)
    if not isinstance(fn, dict):
        fn = {}
    params = fn.get("parameters") or {"type": "object", "properties": {}}
    return ('{"name": ' + _tojson(fn.get("name")) + ', "description": ' + _tojson(fn.get("description") or "")
            + ', "parameters": ' + _tojson(params) + '}')


def effort_for(level) -> str:
    """A client's reasoning level -> the template's reasoning_effort: thinking off is low (there is no "off"),
    low / high / max by their names, the server's other words by the map (medium is high's, xhigh and maximum
    max's), anything unknown the default high."""
    if level is None or level is False or level in ("", "none", "off", "no_think", "disabled", "minimal"):
        return OFF_EFFORT
    if isinstance(level, str):
        low = level.strip().lower()
        if low in EFFORT:
            return low
        if low in ("maximum", "xhigh"):
            return "max"
        if low == "medium":
            return "high"
    return DEFAULT_EFFORT


def force_prefill(name: str = "") -> str:
    """A required tool call's opening, as the template writes one: [TOOL_CALLS], the tool's name and [ARGS]
    when there is one (the model writes the JSON object after it); with no name (any tool) the marker alone
    and the model names the tool itself."""
    return CALLS + name + (ARGS if name else "")


def render(messages, tools=None, add_generation_prompt: bool = False,
           reasoning_effort=DEFAULT_EFFORT) -> str:
    """NemoChonk's v15 chat template, rendered as the pinned jinja (tools/mistral5/chat_template.jinja)
    renders it.  `tools`: OpenAI function tools (wrapped or flat); a tool call's `function.arguments` must be
    a dict (the jinja refuses a JSON string, and so does this)."""
    if not reasoning_effort:
        reasoning_effort = DEFAULT_EFFORT
    if not (isinstance(reasoning_effort, str) and reasoning_effort in EFFORT):
        raise Mistral5TemplateError("Unsupported reasoning_effort: " + str(reasoning_effort)
                                    + ". Expected one of: low, high, max.")
    out = ["[SYSTEM_PROMPT]\n"]
    instructions, rest = None, messages
    if messages and messages[0].get("role") in ("system", "developer"):
        instructions = _render_content(messages[0].get("content"))
        rest = messages[1:]
    if instructions:
        out.append(instructions + "\n\n")
    if tools:
        out.append("[AVAILABLE_TOOLS]\n")
        for tool in tools:
            out.append(_esc(_tool_line(tool)) + "\n")
        out.append('\nTo call a tool, write one line per call:\n'
                   + CALLS + 'tool_name' + ARGS + '{"parameter": "value"}\n'
                   "The arguments are one JSON object. To call several tools, write one such line per call.\n\n")
    out.append("Reasoning effort: " + str(reasoning_effort) + ".\n\n")
    for message in rest:
        role = message["role"]
        if role in ("system", "developer"):
            out.append(SYSTEM_MARK + "\n" + _render_content(message.get("content")) + "\n")
        elif role == "user":
            out.append(USER_MARK + "\n" + _render_content(message.get("content")) + "\n")
        elif role == "tool":
            tname = message.get("name")
            if not tname:
                tcid = message.get("tool_call_id")
                tname = ""
                for m in messages:
                    for tc in (m.get("tool_calls") or []):
                        if tcid is not None and tc.get("id") == tcid:
                            tname = (tc.get("function") or {}).get("name") or ""
            if not tname:
                raise Mistral5TemplateError("tool message has no name and no matching tool_call_id")
            out.append(TOOL_MARK + "\n" + _esc(tname) + "\n" + _render_content(message.get("content")) + "\n")
        elif role == "assistant":
            out.append(ASSISTANT_MARK + "\n")
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if reasoning:
                out.append(THINK_OPEN + "\n" + _esc(reasoning) + "\n" + THINK_CLOSE + "\n")
            body = _render_content(message.get("content"))
            if body:
                out.append(body + "\n")
            for tc in message.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if not isinstance(args, dict):
                    raise Mistral5TemplateError(
                        "This chat template requires tool_call.function.arguments to be a dict (mapping). The jinja "
                        "sandbox has no JSON parser, so deserialize the arguments string before calling "
                        "apply_chat_template.")
                out.append(CALLS + _esc(fn.get("name") or "") + ARGS + _esc(_tojson(args)) + "\n")
    if add_generation_prompt:
        out.append(ASSISTANT_MARK + "\n")
    return "".join(out)


# ---------------------------------------------------------------- the streaming answer parser
class Mistral5Rewriter:
    """NemoChonk's v15 output rewritten, as it streams, into what OutputParser reads (the DeepSeek / MiniMax /
    Inkling / Glimmer path: GLM's tool-call form with JSON values).  The model reasons inside <|think|> ...
    <|/think|> (the parser starts in its reasoning state - NemoChonk always thinks, "thinking off" is effort
    low), and writes a tool call as one line: [TOOL_CALLS], the function's name, [ARGS], one JSON object of
    its arguments - which becomes `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`:
    the call is announced (`<tool_call>NAME`) when the object's opening brace is there, a string parameter
    streams piece by piece as it is written (OutputParser's jstr path, DsmlRewriter's rule), any other value
    goes whole once it is complete, and the object is read character by character with its string state
    tracked - so a [TOOL_CALLS] or [ARGS] written inside one of the arguments' strings is the argument's text
    and never a mark (Basalt #3201's bug).  Several calls are several such lines: the whitespace between a
    finished call and the next marker is structure (dropped before another call, the answer's before prose).
    A mark split across deltas is held until it is whole; off-shape call text goes out as the answer's as it
    is consumed (the announced call closed with what streamed); a call that is open at the end is left open
    for OutputParser.finish, which ends it the way it ends any model's."""

    def __init__(self):
        self.buf = ""
        self.mode = "text"          # text | name | args | ws
        self.open = True            # the parser starts in its reasoning state (NemoChonk always thinks)
        self.name = ""
        self.announced = False      # <tool_call>NAME has gone out: the call is being streamed
        self.ast = "none"           # the arguments' scan: brace -> akey -> acolon -> aval -> astr -> ...
        self.akey = ""
        self.esc = False
        self.ws_hold = ""           # the whitespace after a finished call (see the class docstring)
        self._defer = ""            # output held to the next feed (see _safe)
        self._closed = False        # a </think> went out in the feed being scanned

    def feed(self, text: str) -> str:
        self._closed = False
        self.buf += text
        return self._safe(self._scan())

    def _safe(self, out: str) -> str:
        """OutputParser drops a THINK_AGAIN that arrives while it is not in its content state - and it drops it
        before it reads a </think> earlier in the same piece, so a piece carrying both (a close and a reopening
        inside one delta) would lose the reopening and write the reasoning into the answer.  From the
        THINK_AGAIN on, such a piece is held to the next feed (finish's included), by which time the parser is
        in its content state and the mark opens the reasoning again."""
        if self._defer:
            out = self._defer + out
            self._defer = ""
        if self._closed and THINK_AGAIN in out:
            self._defer, out = out[out.index(THINK_AGAIN):], out[:out.index(THINK_AGAIN)]
        return out

    def finish(self) -> str:
        self._closed = False
        out = []
        if self.mode == "text":
            # a partial mark held at the end was never a whole one: it stays in (the protocol's, not the answer's)
            held = self._hold(self.buf, _TEXT_MARKS)
            out.append(self.buf[:len(self.buf) - held])
        elif self.mode == "args":
            pass                    # (the announced call is OutputParser.finish's to end; the held pieces are the call's)
        # (name: a partial call is protocol, not the answer - it stays in.  ws: the held break is trailing.)
        self.buf = ""
        return self._safe("".join(out))

    # -------------------------------------------------------------- the scan
    def _scan(self) -> str:
        out = []
        while True:
            if self.mode == "text":
                i, m = self._first_mark(_TEXT_MARKS)
                if i < 0:
                    held = self._hold(self.buf, _TEXT_MARKS)
                    out.append(self.buf[:len(self.buf) - held])
                    self.buf = self.buf[len(self.buf) - held:]
                    break
                if i:
                    out.append(self.buf[:i])
                self.buf = self.buf[i + len(m):]
                out += self._mark(m)
                continue
            if self.mode == "name":
                i, m = self._first_mark(_NAME_MARKS)
                nl = self.buf.find("\n")
                if i >= 0 and (nl < 0 or i <= nl):
                    if m == ARGS:
                        name, self.buf = self.buf[:i].strip(), self.buf[i + len(ARGS):]
                        if not name:
                            out += self._break_call(CALLS)      # ([TOOL_CALLS][ARGS]: no name - the marker is text's)
                        else:
                            self.name, self.mode, self.ast = name, "args", "brace"
                        continue
                    out += self._break_call(CALLS + self.buf[:i])
                    self.buf = self.buf[i:]                     # (the mark: re-read in the text state)
                    continue
                if nl >= 0:
                    out += self._break_call(CALLS + self.buf[:nl])
                    self.buf = self.buf[nl:]                    # (the newline: the text state reads it)
                    continue
                if len(self.buf) > _NAME_MAX:
                    out += self._break_call(CALLS + self.buf)
                    self.buf = ""
                break                                           # (the name may still be arriving)
            if self.mode == "ws":
                i, m = self._first_mark((CALLS, THINK_OPEN, THINK_CLOSE))
                pre = self.buf[:i] if i >= 0 else self.buf
                held = 0 if i >= 0 else self._hold(self.buf, (CALLS, THINK_OPEN, THINK_CLOSE))
                lead = pre[:len(pre) - held]
                if lead and not lead.isspace():
                    out.append(self.ws_hold + lead)             # (prose after a call: the break goes out with it)
                    self.ws_hold, self.mode = "", "text"
                    self.buf = self.buf[i:] if i >= 0 else self.buf[len(lead):]
                    continue
                self.ws_hold += lead
                if i < 0:
                    self.buf = self.buf[len(lead):]
                    break
                if m == CALLS:
                    self.buf, self.ws_hold = self.buf[i + len(m):], ""   # (structure between two calls)
                    self.mode, self.name = "name", ""
                else:
                    self.buf = self.buf[i:]                         # (the mark: the text state re-reads it)
                    out.append(self.ws_hold)                        # (a think mark: the break is the answer's)
                    self.ws_hold = ""
                    self.mode = "text"
                continue
            # the arguments' JSON object
            if self.ast == "brace":
                j = 0
                while j < len(self.buf) and self.buf[j] in _WS:
                    j += 1
                if j >= len(self.buf):
                    break                                       # (still arriving)
                if self.buf[j] != "{":
                    out += self._break_call(CALLS + self.name + ARGS + self.buf[:j + 1])
                    self.buf = self.buf[j + 1:]
                    continue
                self.buf = self.buf[j + 1:]
                out.append(CALL_START + self.name)
                self.announced = True
                self.ast = "akey"
                continue
            if self.ast == "akey":
                while self.buf and (self.buf[0] in _WS or self.buf[0] == ","):
                    self.buf = self.buf[1:]
                if not self.buf:
                    break
                if self.buf[0] == "}":
                    self.buf = self.buf[1:]
                    out.append(CALL_END)
                    self.announced, self.ast, self.mode, self.ws_hold = False, "none", "ws", ""
                    continue
                m = _STR.match(self.buf)
                if m is None:
                    if self.buf[0] == '"':
                        break                                   # (the key is still arriving)
                    out += self._break_call()
                    continue
                try:
                    key = json.loads(m.group())
                except ValueError:
                    out += self._break_call()
                    continue
                self.akey, self.buf, self.ast = key, self.buf[m.end():], "acolon"
                continue
            if self.ast == "acolon":
                while self.buf and self.buf[0] in _WS:
                    self.buf = self.buf[1:]
                if not self.buf:
                    break
                if self.buf[0] != ":":
                    out += self._break_call()
                    continue
                self.buf, self.ast = self.buf[1:], "aval"
                continue
            if self.ast == "aval":
                while self.buf and self.buf[0] in _WS:
                    self.buf = self.buf[1:]
                if not self.buf:
                    break
                head = ARG_KEY + self.akey + ARG_KEY_END + ARG_VAL
                if self.buf[0] == '"':
                    out.append(head + '"')
                    self.buf, self.ast, self.esc = self.buf[1:], "astr", False
                    continue
                try:
                    v, e = json.JSONDecoder().raw_decode(self.buf)
                except ValueError:
                    break                                       # (a number or a literal may still grow: 1500 -> 1500.5)
                j = e
                while j < len(self.buf) and self.buf[j] in _WS:
                    j += 1
                if j >= len(self.buf) or self.buf[j] not in ",}":
                    break                                       # (the member's end has not arrived)
                out.append(head + json.dumps(v, ensure_ascii=False).replace("<", "\\u003c") + ARG_VAL_END)
                self.buf, self.ast = self.buf[e:], "akey"
                continue
            if self.ast == "astr":
                j, esc = 0, self.esc
                while j < len(self.buf):
                    c = self.buf[j]
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        break
                    j += 1
                # "<" only ever stands in a string: as \u003c it can never be read as the start of a tag
                out.append(self.buf[:j].replace("<", "\\u003c"))
                self.esc = esc
                if j >= len(self.buf):
                    self.buf = ""
                    break
                out.append('"' + ARG_VAL_END)
                self.buf, self.ast = self.buf[j + 1:], "akey"
                continue
            break
        return "".join(out)

    def _mark(self, m: str) -> list:
        if m == THINK_OPEN:
            if self.open:
                return []
            self.open = True
            return [THINK_AGAIN]
        if m == THINK_CLOSE:
            if self.open:
                self.open = False
                self._closed = True
                return [THINK_END]
            return []
        # [TOOL_CALLS]: the reasoning closes, the call's line opens
        self.mode, self.name, self.ast, self.announced = "name", "", "none", False
        if self.open:
            self.open = False
            self._closed = True
            return [THINK_END]
        return []

    def _break_call(self, junk: str = "") -> list:
        """The call went off shape: an announced call is closed (its streamed pieces are the call's), the text
        (what is there of it) goes out as the answer's, and the stream resyncs - the caller leaves any mark in
        the buffer for the text state to re-read."""
        out = []
        if self.announced:
            out.append(CALL_END)
            self.announced = False
        self.mode, self.name, self.ast = "text", "", "none"
        if junk:
            out.append(junk)
        return out

    def _first_mark(self, marks):
        hits = [(i, m) for m in marks for i in (self.buf.find(m),) if i >= 0]
        if not hits:
            return -1, None
        return min(hits)

    @staticmethod
    def _hold(text: str, marks) -> int:
        """The longest suffix of `text` that is a proper prefix of one of `marks`."""
        best = 0
        for tag in marks:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best