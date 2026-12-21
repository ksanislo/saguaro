"""serve/families/mistral5.py - NemoChonk's piece of serve/families/, beside serve/mistral5_encoding.py.

The v15 format itself lives in serve/mistral5_encoding.py: Mistral's v15 chat template ported to Python (the
pin at tools/mistral5/chat_template.jinja renders identically - checked by serve/test_mistral5_encoding.py),
the streaming answer parser (Mistral5Rewriter, with Basalt #3201's in-string marker rule), and the family's
own numbers - the stops (the EOS), the model card's sampling (temperature 1.0, top_p 1.0, min_p 0.005), the
reasoning efforts (low / high / max, the default high, "thinking off" low) and answer_reserve 32K.  What is
NemoChonk's alone on the server's side is gathered here, as serve/families/glimmer.py is Glimmer's: the
required call's opening, the parser's flag, the stops and the sampling the server's branches reach through.
The prompt goes the ordinary way (render_ids -> ChatTemplate.render's mistral5 branch); the engine is N1.1's,
not this job's.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

from serve import mistral5_encoding as M

FAMILY = "mistral5"
NAME = "NemoChonk-Nano-95B-A7B-Preview"     # the model's own name (mistralai/NemoChonk-Nano-95B-A7B-Preview)
TEMPLATE = "tools/mistral5/chat_template.jinja"   # the pin: authored to the published spec (the README says so)
# The fixture's ids (tools/test_mistral5_tokenizer.py's vocabulary, the marks after the byte alphabet and the
# merge chain): the release's GGUF replaces them; the server resolves the marks through the loaded tokenizer
# either way (its stop_ids and specials), so nothing here is load-bearing until the real vocabulary lands.
SPECIALS = {"bos": 265, "eos": 266, "system": 267, "user": 268, "assistant": 269, "tool": 270,
            "think": 271, "think_end": 272, "tool_calls": 273, "args": 274, "image": 275, "video": 276}


def force_prefill(name: str = "") -> str:
    """A required tool call's opening: [TOOL_CALLS], the tool's name and [ARGS] when there is one (the model
    writes the JSON object after it).  With no name (any tool) the marker alone and the model names the tool
    itself."""
    return M.force_prefill(name)


def parser_kwargs() -> dict:
    """OutputParser's kwargs for a NemoChonk answer (its [TOOL_CALLS] lines go through Mistral5Rewriter)."""
    return {"mistral5": True}


def stops() -> tuple:
    """The marker texts that end a turn server-side: the EOS (<|end_of_text|>).  The turn marks (<|user|> and
    the rest) are stops where the vocabulary has them as single tokens - the server's stop_ids carries them
    the way it carries GLM's - so the family adds the EOS."""
    return M.STOP_TOKENS


def sampling() -> dict:
    """The model card's sampling (PLAN-nemochonk's N1.5 row: temperature 1.0 / top_p 1.0 / min_p 0.005)."""
    return dict(M.SAMPLING)


def effort_for(level) -> str:
    """A client's reasoning level -> the template's reasoning_effort; see serve.mistral5_encoding.effort_for."""
    return M.effort_for(level)
