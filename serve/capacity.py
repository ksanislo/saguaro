"""serve/capacity.py - the pure halves of GET /capacity and of GET /v1/models?installed=1
(PLAN-serve-capacity-145; the contract is ref/CHOLLA-API.md, and where its prose differs from the plan the
contract wins): the shapes and the rules as functions - no engine, no files, no locks - so the server and the
tests read one implementation.  A value that is not known is LEFT OUT, never guessed; times are Unix seconds,
durations seconds, sizes bytes; no chat text, no paths, no keys.

CPU only, no engine, no GPU.  python -m unittest serve.test_capacity runs the tests.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from serve import model_api

FORMAT = 1        # 1 = the first: a field changing meaning or going away lifts it; new fields may come at any time

# ------------------------------------------------------------------ the numbers


def median(values):
    """The median of a list of numbers, None when there is none (nothing measured yet: the field is left out).
    Booleans are not numbers here (True is not 1 for a measurement)."""
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return statistics.median(vals) if vals else None


def valid_int(v, lo=1):
    """v as a usable positive int, None when it is not one (a bad "advise" type is left out, never guessed)."""
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v if v >= lo else None


# ------------------------------------------------------------------ the owner's advice


def advise_facts(slots_total, per_chat, total, advise, backed=None) -> dict:
    """{"slots": n, "context": n} - what slots.advised and context.advised say (PLAN-serve-capacity-145).

    slots.advised: the owner's "advise": {"slots": n} when it is a usable number, else the real slot count -
    never above the real values.  context.advised: the largest context one chat gets when slots.advised chats
    have it at once - min(per_chat, total / advised slots) - with the owner's "advise": {"context": n} applied
    on top (never above per_chat), and lowered to what the host can back when it cannot back the set context
    (`backed`: the fraction of the set context the host can back, _context_unbacked's room over need; None:
    not known, no lowering).  A figure that is not known is left out of the dict."""
    adv = advise if isinstance(advise, dict) else {}
    slots = valid_int(adv.get("slots"))
    if slots is None:
        slots = slots_total
    if slots and slots_total:
        slots = min(slots, slots_total)                 # (never above the real places - clamped BEFORE the share)
    ctx = valid_int(adv.get("context"))
    if slots and per_chat and total:
        share = max(1, int(total // slots))
        ctx = share if ctx is None else min(ctx, share)
        if ctx and backed is not None and backed < 1:
            ctx = min(ctx, max(0, int(per_chat * backed)))   # (the host cannot back more than this)
    if ctx and per_chat:
        ctx = min(ctx, per_chat)
    out = {}
    if slots and slots_total:
        out["slots"] = slots
    if ctx:
        out["context"] = ctx
    return out


# ------------------------------------------------------------------ GET /v1/models?installed=1's entries


def installed_entries(rows, loaded_aliases=None, advised_seen=None, loaded_advised=None, engine_alive=None,
                      error=None, abilities=None, speeds=None) -> list:
    """The ?installed=1 entries (ref/CHOLLA-API.md's shape), one per installed model - the loaded one first, then
    the most recently used; a config whose files or engine are missing is LEFT OUT; two configs with the same model
    name are ONE entry (the loaded one, else the most recent - the rows come most recently used first).  "id" is
    the name a request must send: the config's own model_name, its file's stem only where the config names none -
    never the file's name where they differ (the plan's pin; match_name takes both, the listing says the one the
    model card and /capacity's "model" use).  Every figure comes from the config ITSELF (N1: a config that names
    no context gets no context_length, never the page's default 32768).  Aliases ride in their model's entry,
    never an entry of their own.  context_advised only where it is lower than context_length (PLAN-capacity-facts-
    145 step 1): the last known advised of this model ON THIS MACHINE - `advised_seen`, {model name: figure} the
    server remembers beside the remembered load times (a changed config of that model drops it) - for the loaded
    row the figure /capacity just computed (loaded_advised - the one source).  A model never loaded on this
    machine gets none (left out, never guessed from the config's rule).  "loaded" is the host's model with its
    engine running - engine_alive False (the idle unload ended it, a load failed) leaves every entry loaded false
    while the entries themselves stay steady, and the loading page says True (the config being loaded is on its
    way).  "error" (the last load's failure, the one source /capacity's error comes from) rides on the host's
    model's entry and is gone after the next good load.
    "abilities": the loaded model's own (the full dict /capacity just answered - the one source), the others what
    their config alone says (images).  The measured figures (load_s, read_tps, write_tps, bytes_per_token) ride on
    their model's entry from `speeds` - {model name: {"load_s", "write", "read", "bpt"}} the server's per-model
    facts - only where known.  The display-only figures come last: "size_bytes" (the files the config really
    loads, the row's own figure), "params" and "params_active" from the model's name, "family" the config's own.
    A figure that is not known is LEFT OUT, never guessed."""
    out, seen = [], set()
    for r in sorted(rows or (), key=lambda r: (not r.get("running"), -(r.get("used") or 0))):
        if not r.get("ok"):
            continue                               # (its engine or model files are not on this PC)
        st = r.get("static") or {}
        name = str(r.get("model") or "").strip() or model_api.public_name(Path(r.get("file") or ""))
        key = model_api.name_key(name)
        if not key or key in seen:
            continue                               # (one entry per model name)
        seen.add(key)
        e = {"id": name, "object": "model",
             "loaded": bool(r.get("running")) and engine_alive is not False}
        aliases = loaded_aliases if r.get("running") else r.get("aliases")
        aliases = [str(a).strip() for a in (aliases or ())
                   if str(a or "").strip() and model_api.name_key(a) != key]
        if aliases:
            e["aliases"] = aliases
        ctx = st.get("per_chat")
        if ctx:
            e["context_length"] = int(ctx)
        advised = loaded_advised if r.get("running") else (advised_seen or {}).get(name)
        if ctx and advised and int(advised) < int(ctx):
            e["context_advised"] = int(advised)
        if st.get("slots"):
            e["slots"] = int(st["slots"])
        e["images"] = bool(st.get("images"))
        if r.get("quant"):
            e["quant"] = str(r["quant"])
        ab = abilities if r.get("running") and abilities else static_abilities(st.get("images"))
        if ab:
            e["abilities"] = dict(ab)
        f = (speeds or {}).get(name)
        if f:
            if f.get("load_s"):
                e["load_s"] = f["load_s"]
            rt = median(f.get("read") or ())
            if rt:
                e["read_tps"] = round(rt, 1)
            wt = median(f.get("write") or ())
            if wt:
                e["write_tps"] = round(wt, 1)
            bpt = median(f.get("bpt") or ())
            if bpt:
                e["bytes_per_token"] = round(bpt, 1)
        if error and r.get("running"):
            e["error"] = dict(error)           # (the host's model: the last load's failure, gone after a good load)
        # (the display-only figures, last in order - the router's Models page shows them beside every model;
        #  a value that is not known is left out, never guessed)
        if r.get("size_bytes"):
            e["size_bytes"] = int(r["size_bytes"])
        total, active = params_of(name)
        if total:
            e["params"] = total
        if active:
            e["params_active"] = active
        if r.get("family"):
            e["family"] = str(r["family"])
        out.append(e)
    return out


# ------------------------------------------------------------------ bytes_per_token's numerator


_PICTURE_TYPES = ("image", "image_url", "input_image", "video", "input_video", "audio", "input_audio")


def wire_prompt_bytes(messages, tools):
    """The UTF-8 bytes of a request's messages and tools as sent, pictures not counted (the contract's
    bytes_per_token).  A content part that carries a picture, a video or an audio clip is dropped - its base64
    is not text and the contract says pictures are not counted - everything else stands as it came.  None when
    there is nothing to count or the blob will not serialise."""
    def kept(content):
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return [p for p in content
                    if not (isinstance(p, dict) and str(p.get("type") or "").lower() in _PICTURE_TYPES)]
        return content
    msgs = [({**m, "content": kept(m.get("content"))} if isinstance(m, dict) else m) for m in messages or ()]
    if not msgs and not tools:
        return None
    try:
        blob = json.dumps({"messages": msgs, "tools": tools or None}, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return None
    return len(blob.encode("utf-8"))


# ------------------------------------------------------------------ params, from the name only


_TOTAL_PARAMS = re.compile(r"\d+(?:\.\d+)?B\b", re.IGNORECASE)
_ACTIVE_PARAMS = re.compile(r"A(\d+(?:\.\d+)?)B\b", re.IGNORECASE)


def params_of(name) -> tuple:
    """("35B", "3B") from a model's name ("Qwen4-35B-A3B-UD-Q4_K_XL"): the total parameters and, on a MoE's,
    the active ones as the model card writes them (the "A" of "A3B" dropped - the contract's "3B").
    (None, None) when the name says neither - never guessed from the family, the file size or the config."""
    s = str(name or "")
    m, a = _TOTAL_PARAMS.search(s), _ACTIVE_PARAMS.search(s)
    return (m.group(0) if m else None, f"{a.group(1)}B" if a else None)


# ------------------------------------------------------------------ abilities, from the template's own rules


def abilities_of(template, images: bool, video: bool) -> dict:
    """What the LOADED model can do (the contract's "abilities"), from the chat template's own rules:
    images - the config says (never guessed); video - the vision encoder the /v1/models listing shows;
    tools - every template this server renders tools for and parses calls from, so every model has them;
    thinking - "always" when the template forces it, "switchable" when it has a think block to switch,
    "none" when it has neither; thinking_levels - the words this template really tells apart, lowest first,
    as reasoning_effort sends them, only where there are named ones.  Unknown = left out, never guessed.

    (The least a request can ask for, as PLAN-serve-capacity-145 allows until job small-limit-answer-145's
    own function is merged; REPORT-serve-capacity-145.md says so.)"""
    out = {"images": bool(images), "video": bool(video), "tools": True}
    forced = bool(getattr(template, "forced_thinking", False))
    think = forced or "<think" in str(getattr(template, "source", "") or "")
    out["thinking"] = "always" if forced else "switchable" if think else "none"
    levels = _thinking_levels(template)
    if levels:
        out["thinking_levels"] = levels
    return out


def _thinking_levels(template):
    """The words a request may send as reasoning_effort that this template really tells apart, lowest first -
    /health's thinking_levels is Hy4's alone; the Qwen templates' own effort words join it here.  None when
    the template has no named levels of its own."""
    if getattr(template, "hy4", False):
        return list(template.thinking_levels() or []) or None      # (["none", "high"])
    if getattr(template, "qwen4", False):
        return ["low", "high", "xhigh"]                            # (QWEN4_EFFORT's values, lowest first)
    if getattr(template, "forced_thinking", False):
        return ["low", "medium", "xhigh"]                          # (a Qwen3.x template's QWEN_EFFORT values)
    return None


def static_abilities(images) -> dict:
    """What a config alone says of a model's abilities (the installed list's other entries): images only -
    the rest needs the loaded model's own template, and a value that is not known is left out."""
    out = {}
    if images is not None:
        out["images"] = bool(images)
    return out