"""serve/families/__init__.py - the shared part of serve/families/, out of serve/server.py
(PLAN-p11-server-split-c; ref/ARCH-16-server-split.md's serve/families/ line: templates, tokens, tool parsing).

The family work that is no family's - the prompt rendering and tokenizing every template goes through - as
functions of the Service: `render_ids` (the template rendered for messages and tools and tokenized, the
special literals of the vocabulary kept as text), `chat_prompt` (a request's template messages, tools and
kwargs as prepare() gets them), `tokenize` / `detokenize` (the /tokenize and /detokenize endpoints),
`count_tokens` (the context meter's count), `anthropic_prompt` / `count_tokens_anthropic` (the same over an
Anthropic Messages request: POST /v1/messages/count_tokens), `collapse` (the loop guard's conversation
collapse) and `opens_thinking` (whether a rendered prompt ends in an open thinking block).  serve/server.py's
Service methods are the thin delegators - move-only, no behaviour changed.

The family-specific pieces live beside this in their own files (serve/families/qwen.py,
serve/families/qwen4.py); `prepare` stays serve/server.py's for now (the p3 branches edit it).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import jinja2

from serve import loop_guard, mm3_vision
from serve.frontend import (anthropic_to_messages, deepseek_effort_kwargs, deepseek_images, effort_kwargs,
                            mark_literals, media_of, openai_to_messages, unmark_literals)


def render_ids(svc, messages, tools, kwargs, suffix="") -> list[int]:
    """The template rendered for `messages` and `tools` (+ `suffix`, text the server appends to the prompt) and
    tokenized.  A special token's text inside a message or a tool is encoded as that text; only the literals the
    template (or the suffix) writes are special tokens."""
    if getattr(svc.template, "qwen4", False):
        ids = svc._qwen4_ids(messages, tools, kwargs, suffix)
        if ids is not None:
            return ids
    marked, marked_tools, changed = mark_literals(messages, tools, svc.literals)
    try:
        prompt = svc.template.render(marked, tools=marked_tools, **kwargs)
    except jinja2.exceptions.TemplateError as e:
        # (the template's own refusals - "No messages provided.", "Unexpected message role." - are the client's
        #  wrong shape: a ValueError here is the 400 ERR-2 every endpoint already answers with the exception's
        #  words, where the TemplateError itself passes do_POST's except clauses, socketserver drops the
        #  connection, and the client gets no answer at all - server-hunt-144)
        raise ValueError(str(e)) from None
    if kwargs.get("enable_thinking") is False and prompt.endswith("<think>"):
        # GLM-5.3's template opens the thinking block whatever it is told (no enable_thinking, and an effort it
        # does not know means 'max'): with thinking off the answer was written inside an open <think>.  Close
        # it empty, the form the same template writes for a past turn that did not think.
        prompt += "</think>"
    if not changed:
        return svc.tok.encode(prompt + suffix, parse_special=True)
    prompt, plain = unmark_literals(prompt, svc.literals)
    return svc.tok.encode(prompt + suffix, parse_special=True, plain=plain)


def chat_prompt(svc, req: dict):
    """A chat request's template messages, tools and kwargs as prepare() gets them (the run config's thinking
    level included), for measuring its prompt without running it."""
    messages, tools, kw = openai_to_messages(req, deepseek=getattr(svc.template, "deepseek", False),
                                             inkling=getattr(svc.template, "inkling", False),
                                             glimmer=getattr(svc.template, "glimmer", False),
                                             mistral5=getattr(svc.template, "mistral5", False))
    kw = {k: v for k, v in kw.items() if k != "_force_tool"}
    if req.get("strata_mcp") is True and svc.mcp is not None:
        own = {t.get("name") for t in tools or []}
        tools = (tools or []) + svc.mcp.template_tools(exclude=own) or None
    if svc.default_effort and "reasoning_effort" not in kw and "enable_thinking" not in kw:
        kw = {**kw, **(deepseek_effort_kwargs(svc.default_effort) if getattr(svc.template, "deepseek", False)
                              else effort_kwargs(svc.default_effort))}
    return messages, tools, kw


def tokenize(svc, req: dict) -> dict:
    """POST /tokenize (llama.cpp's and vLLM's): the ids of `content` (llama.cpp's name) or `prompt` (vLLM's), or
    of a chat request's whole prompt (`messages`, with its `tools`: chat_prompt, as /api/tokens counts it - a
    picture as its marker).  A special token's text in the text is that token unless parse_special is false;
    add_special (or add_special_tokens) puts the tokenizer's BOS first."""
    if "messages" in req:
        messages, tools, kw = svc.chat_prompt(req)
        ids = svc.render_ids(messages, tools, kw)
    else:
        text = req.get("content", req.get("prompt"))
        if not isinstance(text, str):
            raise ValueError("tokenize needs content (or prompt) as a string, or messages")
        ids = svc.tok.encode(text, parse_special=req.get("parse_special", True) is not False)
        bos = (getattr(svc.tok, "special_ids", None) or {}).get("bos")
        if (req.get("add_special") or req.get("add_special_tokens")) and bos is not None:
            ids = [bos] + ids
    return {"tokens": ids, "count": len(ids), "max_model_len": svc.engine.max_context}


def detokenize(svc, req: dict) -> dict:
    """POST /detokenize: the text of `tokens`, as `content` (llama.cpp's name) and `prompt` (vLLM's)."""
    ids = req.get("tokens")
    if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids):
        raise ValueError("detokenize needs tokens as a list of token ids")
    text = svc.tok.decode(ids)
    return {"content": text, "prompt": text}


def count_tokens(svc, req: dict) -> dict:
    """POST /api/tokens: how many tokens this chat request's prompt takes - the same template, thinking level,
    tools and tokenizer as prepare(), with nothing run (no image encoder: a picture or a video counts as its
    marker, so the count is approximate then).  The web app's context meter."""
    return counted(svc, *svc.chat_prompt(req))


def counted(svc, messages, tools, kw) -> dict:
    """The count itself, over a request's template messages, tools and kwargs as chat_prompt or anthropic_prompt
    parsed them: rendered and tokenized as prepare() renders them, with nothing run (no image encoder: a picture
    or a video counts as its marker, so the count is approximate then - unless the engine's own vision tower
    knows the picture's real span)."""
    from serve.server import ENGINE_VISION   # (it stays serve/server.py's; lazy: it imports this module)
    if getattr(svc.template, "deepseek", False) or isinstance(svc.vision, mm3_vision.Vision):
        # (DeepSeek, MiniMax: the engine's own vision tower - a picture's span is its resize's)
        sources = (deepseek_images(messages) if getattr(svc.template, "deepseek", False)
                   else [src for kind, src in media_of(messages) if kind == "image"])
        n, approximate = len(svc.render_ids(messages, tools, kw)), bool(sources)
        if sources and isinstance(svc.vision, ENGINE_VISION):
            try:
                n += sum(svc.vision.picture(src).tokens - 1 for src in sources)
                approximate = False
            except (ValueError, OSError):
                pass
        return {"tokens": n, "images": len(sources), "approximate": approximate,
                "max_context": svc.engine.max_context}
    media = media_of(messages)
    return {"tokens": len(svc.render_ids(messages, tools, kw)), "images": len(media),
            "approximate": bool(media), "max_context": svc.engine.max_context}


def anthropic_prompt(svc, req: dict):
    """An Anthropic Messages request's template messages, tools and kwargs as /v1/messages' own route's prepare()
    gets them (frontend.anthropic_to_messages; a required call's thinking off, the run config's thinking level),
    for measuring its prompt without running it.  No MCP tools: that route adds none."""
    messages, tools, kw = anthropic_to_messages(req, deepseek=getattr(svc.template, "deepseek", False),
                                                inkling=getattr(svc.template, "inkling", False),
                                                glimmer=getattr(svc.template, "glimmer", False),
                                                mistral5=getattr(svc.template, "mistral5", False))
    force = kw.get("_force_tool")
    kw = {k: v for k, v in kw.items() if k != "_force_tool"}
    if force is not None and tools:
        kw["enable_thinking"] = False
    if svc.default_effort and "reasoning_effort" not in kw and "enable_thinking" not in kw:
        kw = {**kw, **(deepseek_effort_kwargs(svc.default_effort) if getattr(svc.template, "deepseek", False)
                              else effort_kwargs(svc.default_effort))}
    return messages, tools, kw


def count_tokens_anthropic(svc, req: dict) -> dict:
    """POST /v1/messages/count_tokens (Anthropic's counter): {"input_tokens": n} - the same template as the real
    /v1/messages request renders (anthropic_prompt), nothing run, a picture by its real size where known."""
    return {"input_tokens": counted(svc, *anthropic_prompt(svc, req))["tokens"]}


def collapse(svc, messages):
    """A conversation that carries a loop across turns (loop_guard.collapse): its prompt without what the model
    already wrote - only that prompt changes."""
    c = loop_guard.collapse(messages)
    if c is None:
        return messages
    print(f"[saguaro] loop guard: the conversation repeats itself - left out of the prompt: {c.paragraphs} pieces "
          f"of the model's own text it had written before, {c.rounds} tool rounds that repeat earlier ones",
          flush=True)
    with svc.status_lock:
        svc.loop_guard_counts["collapsed"] += 1
    return c.messages


def opens_thinking(svc, prompt: str) -> bool:
    """Whether a rendered prompt ends in an open thinking block (Hy4-flash's is its suffixed <think:..>)."""
    opens = getattr(svc.template, "opens_thinking", None)
    return bool(opens(prompt)) if callable(opens) else prompt.rstrip().endswith("<think>")
