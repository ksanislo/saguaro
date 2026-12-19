"""serve/families/glimmer.py - Muse Glimmer's piece of serve/families/, beside serve/glimmer_encoding.py.

The ATEM format itself lives in serve/glimmer_encoding.py: Meta's chat template ported to Python (the pinned
jinja at tools/glimmer/chat_template.jinja renders identically - checked by serve/test_glimmer_encoding.py),
the streaming answer parser (AtemRewriter), and the family's own numbers - the stops (the GGUF's 200001 /
200008), the generation_config's sampling (temperature 1.0, top_p 0.95, top_k 64), the reasoning efforts
(Q13: the default xhigh, "thinking off" low, llama.cpp #35191) and answer_reserve 32K.  What is Glimmer's
alone on the server's side is gathered here, as serve/families/qwen4.py is Qwen4's: the required call's
opening, the parser's flag, the stops and the sampling the server's branches reach through.  The prompt goes
the ordinary way (render_ids -> ChatTemplate.render's glimmer branch); the engine is GL1.1's, not this job's.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

from serve import glimmer_encoding as G

FAMILY = "glimmer"
NAME = "Muse-Glimmer-1.5-30B"        # the model's own name (meta-models/Muse-Glimmer-1.5-30B)
TEMPLATE = "tools/glimmer/chat_template.jinja"   # pinned: Meta's, rev 4bc2b4050e6e (the GGUF rev 916bf4e6737f carries it)
SPECIALS = {"bos": G.BOS_ID, "eos": G.EOS_ID, "eom": G.EOM_ID, "eot": G.EOT_ID,
            "start": G.START_ID, "message": G.MESSAGE_ID, "image": G.IMAGE_ID, "video": G.VIDEO_ID,
            "mask": G.MASK_ID}


def force_prefill(name: str = "") -> str:
    """A required tool call's opening: the message header to the tool - the model writes the
    <atem:function_calls> block after it.  With no name (any tool) the header ends at "to=" and the model
    names the tool itself."""
    return G.force_prefill(name)


def parser_kwargs() -> dict:
    """OutputParser's kwargs for a Glimmer answer (its ATEM stream goes through AtemRewriter)."""
    return {"glimmer": True}


def stops() -> tuple:
    """The marker texts that end a turn server-side: the GGUF's stops, EOS (200001) and the end of turn
    (200008).  <|eom|> (200007) ends a message inside a turn, never the turn, so it is not among them."""
    return G.STOP_TOKENS


def sampling() -> dict:
    """The generation_config.json's sampling (meta-models/Muse-Glimmer-1.5-30B rev 4bc2b4050e6e)."""
    return dict(G.SAMPLING)


def effort_for(level) -> str:
    """A client's reasoning level -> the template's reasoning_effort (Q13); see serve.glimmer_encoding.effort_for."""
    return G.effort_for(level)