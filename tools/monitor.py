#!/usr/bin/env python3
"""tools/monitor.py - the Saguaro monitor on a terminal of its own (P126a).

`./saguaro.sh monitor [--url http://127.0.0.1:8080] [--key FILE]`: a refreshing btop-style view of what the web
Monitor shows - the reads / answers with their live rates, the conversations and their priority, the places the
engine's slots offer, memory (RAM, the VRAM of every GPU, the expert cache), the GPUs (use, power, heat) and the
savings line - all from the server's own GET /metrics (serve/server.py's Service.metrics).  It NEVER wakes an
unloaded model: it asks only /metrics and - when the URL runs under llama-swap's /upstream/<model>/ proxy -
llama-swap's own GET <root>running, which loads nothing; while its answer says the model is off the card the
monitor shows "not loaded" and keeps asking only that (serve/web/server.js' swapState gate, the same rule: an
older llama-swap without /running, a key that refuses it, or an answer that is not its shape is no gate).

STYLE: 256 colour with braille-dot graphs when the terminal takes them, falling back step by step:
truecolor -> 256 -> 16 colours (COLORTERM / TERM / NO_COLOR say which) and braille -> block -> half-block ->
ASCII (the locale's encoding says dots or ASCII; --charset picks a middle rung) - plain VT100 too: no colour,
ASCII graphs, only the cursor
codes of a VT100 (home, clear-to-EOL), so it runs on a vintage terminal too.  --plain forces that floor and
--charset tells a stubborn terminal which rung of the ladder it is on.  Nothing beyond the Python standard
library.

The tests (tools/test_monitor.py) drive the detection and every renderer against a fixed /metrics sample
(serve/testdata/metrics-sample.json); no network.
"""
from __future__ import annotations

import argparse
import json
import locale
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# --------------------------------------------------------------------------------------------- what the terminal takes


def color_depth(env=None, tty=True, plain=False) -> str:
    """How many colours this terminal answers with: "truecolor", "256", "16" or "none" (plain VT100).
    COLORTERM says truecolor (xterm, kitty, iTerm, Windows Terminal all set it); TERM says the rest; NO_COLOR
    and a not-a-terminal (a pipe, a log) take them away (NO_COLOR counts when non-empty, as its convention
    says - an empty one is ignored); --plain and TERM=dumb are the floor."""
    env = os.environ if env is None else env
    if plain or not tty or env.get("NO_COLOR") or env.get("TERM", "") in ("", "dumb"):
        return "none"
    if env.get("COLORTERM", "").lower() in ("truecolor", "24bit"):
        return "truecolor"
    return "256" if "256color" in env.get("TERM", "").lower() else "16"


def charset(env=None, enc=None, plain=False, override=None) -> str:
    """Which graph alphabet to draw with: "braille", "blocks", "halfblock" or "ascii".  Detection only knows
    the encoding: a UTF-8 locale carries the dots (braille) and anything else draws ASCII; the middle rungs of
    the ladder - blocks and half-block, for a terminal with no dots - are what --charset picks, and --plain is
    the ASCII floor over everything."""
    if plain:
        return "ascii"
    if override:
        return override
    env = os.environ if env is None else env
    text = (enc or env.get("PYTHONIOENCODING") or env.get("LC_ALL") or env.get("LC_CTYPE") or env.get("LANG")
            or locale.getpreferredencoding(False) or "")
    return "braille" if "utf" in text.lower().replace("-", "") else "ascii"


# --------------------------------------------------------------------------------------------- the graph alphabets
BLOCKS = "▁▂▃▄▅▆▇█"                                   # eighth blocks: one sample per character, eight levels
HALF = " ▁▄█"                                          # the same idea at four levels
ASCII = " .:-=+*#%@"                                   # and again with nothing but ASCII
DOT_L = (0x01, 0x02, 0x04, 0x40)                       # braille dots per row, top to bottom: left column ...
DOT_R = (0x08, 0x10, 0x20, 0x80)                       # ... and right column (dots 7/8 sit below 3/6)


def _resample(values, n):
    """The series stretched or cut to exactly n samples (nearest index, nothing beyond the last reading)."""
    v = [0.0 if x is None else float(x) for x in values]
    if not v:
        return [0.0] * n
    if len(v) >= n:
        return v[-n:]
    return [v[round(i * (len(v) - 1) / (n - 1))] if n > 1 else v[-1] for i in range(n)]


def spark(values, width, gamut):
    """A graph of the series.  The braille rung answers with 2 character lines (4 dot rows tall, two samples per
    character - the btop look); the others draw one line of shade characters.  [] when every value is 0: a flat
    zero line is no activity, and the card says so instead, as the web Monitor's sparkline does."""
    vals = _resample(values or [], width * 2 if gamut == "braille" else width)
    if not any(vals):
        return []
    top = max(max(vals), 1e-9)
    if gamut == "braille":
        cell_top, cell_bot = [0] * width, [0] * width      # (a character carries dot rows 0/1 over its two
        for c, val in enumerate(vals):                     #  columns, and rows 2/3 in its bottom line)
            if val <= 0:
                continue
            j, right = c // 2, c % 2
            col = DOT_R if right else DOT_L
            for k in range(max(1, min(4, math.ceil(val / top * 4)))):    # (dots light up from the bottom)
                row = 3 - k
                (cell_top if row < 2 else cell_bot)[j] |= col[row]
        return ["".join(chr(0x2800 | b) if b else " " for b in cell_top),
                "".join(chr(0x2800 | b) if b else " " for b in cell_bot)]
    alpha = {"blocks": BLOCKS, "halfblock": HALF, "ascii": ASCII}[gamut]
    lv = len(alpha) - 1
    return ["".join(" " if v <= 0 else alpha[max(1, min(lv, math.ceil(v / top * lv)))] for v in vals)]


def bar(frac, width, gamut):
    """A 0..1 fraction as a bar: block shades on a UTF-8 terminal, '#' and '.' on the plain floor."""
    n = int(round(max(0.0, min(1.0, frac or 0.0)) * width))
    return ("\u2588" * n + "\u2591" * (width - n)) if gamut != "ascii" else ("#" * n + "." * (width - n))


BOX = {g: {"h": "\u2500", "v": "\u2502", "tl": "\u250c", "tr": "\u2510", "bl": "\u2514", "br": "\u2518"}
       for g in ("braille", "blocks", "halfblock")}
BOX["ascii"] = {"h": "-", "v": "|", "tl": "+", "tr": "+", "bl": "+", "br": "+"}
ARROW = {"braille": "\u25b8", "blocks": "\u25b8", "halfblock": "\u25b8", "ascii": ">"}


class Caps:
    """What the monitor draws with: the colour depth, the graph rung, and the helpers built from them."""

    def __init__(self, color="none", gamut="ascii"):
        self.color, self.gamut = color, gamut
        self.box, self.arrow = BOX[gamut], ARROW[gamut]
        self.theme = Theme(color)

    def spark(self, values, width):
        return spark(values, width, self.gamut)

    def bar(self, frac, width):
        return bar(frac, width, self.gamut)


# --------------------------------------------------------------------------------------------- colours
PAL = {  # style -> (r, g, b, xterm-256, VT100 code): btop's palette, told in three dialects
    "def": (211, 216, 207, 252, 37), "dim": (116, 115, 105, 243, 90), "title": (180, 180, 180, 145, 36),
    "acc": (42, 161, 152, 37, 36), "blue": (52, 139, 210, 39, 34), "green": (80, 183, 136, 114, 32),
    "yellow": (233, 187, 59, 214, 33), "red": (220, 90, 80, 196, 31), "magenta": (179, 98, 168, 175, 35),
}


class Theme:
    """Paints a word in one of the palette's styles, in the dialect the terminal answers - and in nothing at all
    on the plain floor: the text stays, the escapes are simply never emitted."""

    def __init__(self, depth):
        self.depth = depth

    def paint(self, text, style="def", bold=False):
        if self.depth == "none":
            return text
        r, g, b, x256, sgr = PAL.get(style, PAL["def"])
        code = (f"38;2;{r};{g};{b}" if self.depth == "truecolor" else
                f"38;5;{x256}" if self.depth == "256" else str(sgr))
        return "\x1b[" + ";".join((["1"] if bold else []) + [code]) + "m" + text + "\x1b[0m"


# --------------------------------------------------------------------------------------------- small figures
def fmt(n, d=0):
    """A number as the Monitor writes it: thousands separated, `d` decimals; None is the dash."""
    return "-" if n is None else f"{n:,.{d}f}"


def gib(b):
    return "-" if b is None else f"{b / 2 ** 30:,.1f}"


def ago(s):
    """Seconds as "12 s" / "4 min" / "2 h"."""
    if s is None:
        return ""
    s = max(0.0, s)
    return f"{s:.0f} s" if s < 90 else (f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.0f} h")


def clip(text, width):
    """Text cut to `width` VISIBLE characters: escape codes count for nothing, never get cut in half, and the
    ones after the cut still ride along - a colour opened in the kept part must be closed again."""
    out, n, i = [], 0, 0
    while i < len(text):
        j = text.find("m", i) if text[i] == "\x1b" else -1
        if j != -1:                                           # (an ESC with no later m is no escape: a malformed
            out.append(text[i:j + 1])                         #  server string must not restart the loop forever)
            i = j + 1
            continue
        if n < width:
            out.append(text[i])
            n += 1
        i += 1
    return "".join(out)


def gpu_name(name):
    return ((name or "").replace("NVIDIA ", "").replace("GeForce ", "").replace("AMD ", "").replace("Radeon ", ""))


# --------------------------------------------------------------------------------------------- the cards
def section(title, lines, caps, width):
    """A btop card: the title in the top border, the lines between, every row `width` cells wide."""
    b = caps.box
    t = (f" {title} ")[:max(0, width - 3)]          # (a title longer than the card is cut, never wider than it:
    out = [b["tl"] + b["h"] + caps.theme.paint(t, "title", bold=True)   #  the border keeps its corners + 1)
           + b["h"] * max(0, width - len(t) - 3) + b["tr"]]
    out += [b["v"] + " " + clip(line, width - 4) + " " + b["v"] for line in lines]
    out.append(b["bl"] + b["h"] * (width - 2) + b["br"])
    return out


def render_header(m, url, caps, width):
    eng = m.get("engine") or {}
    name = eng.get("model_name_pretty") or eng.get("model_label") or eng.get("model") or "the model"
    if eng.get("model_quant"):
        name += f" {eng['model_quant']}"
    clock = time.strftime("%H:%M:%S", time.gmtime(m.get("time") or time.time()))
    line = (caps.theme.paint("Saguaro monitor", "green", bold=True) + "  " + caps.theme.paint(url, "dim") + "  "
            + caps.theme.paint(name, "def", bold=True)
            + (f" ctx {eng['max_context'] // 1024}K" if eng.get("max_context") else "") + "  "
            + caps.theme.paint(f"{clock} UTC", "dim"))
    return [clip(line, width)]


def state_line(m, caps):
    """One sentence for the headline: what the engine is doing right now, with the live rate."""
    live = m.get("live") or {}
    last = (m.get("requests") or [None])[0]
    if live.get("state") == "reading":
        hb = (live.get("read_states") or [{}])[0]
        reused, new = hb.get("reused") or 0, hb.get("new") or 0
        if reused and reused > new:                     # most of the prompt comes back from the cache, not a read
            detail = f"restoring {fmt(reused)} cached - reading {fmt(new)} new"
        elif live.get("prompt_total"):
            detail = (f"{fmt(live.get('prompt_read'))} / {fmt(live.get('prompt_total'))} prompt tokens"
                      + (f" - {fmt(live.get('prefill_tok_s'))} tok/s" if live.get("prefill_tok_s") else ""))
        else:
            detail = f"{fmt(live.get('prompt_tokens'))} prompt tokens"
        return caps.theme.paint(caps.arrow + " Reading ", "blue", bold=True) + detail
    if live.get("state") == "generating":
        detail = (f"{fmt(live.get('generated'))} tokens - "
                  + caps.theme.paint(f"{fmt(live.get('tok_s'), 1)} tok/s", "acc", bold=True)
                  + f" - {ago(live.get('elapsed_s'))}")
        if live.get("active", 0) > 1:
            detail += f" - {fmt(live['active'])} answers at once"
        return caps.theme.paint(caps.arrow + " Writing ", "acc", bold=True) + detail
    if last:
        return (caps.theme.paint("- Idle ", "dim", bold=True)
                + f"last answer: {fmt(last.get('output_tokens'))} tokens in {ago(last.get('duration_s'))}"
                + (f" - {fmt(last.get('decode_tok_s'), 1)} tok/s" if last.get("decode_tok_s") else ""))
    return caps.theme.paint("- Idle ", "dim", bold=True) + "waiting for a request"


def render_now(m, caps, width):
    """Right now: every chat with its own rate and priority tag, the conversations, and the places (slots)."""
    live = m.get("live") or {}
    lines = [state_line(m, caps)]
    chats = live.get("chats") or []
    for c in chats[:6]:
        tag = f" {c['priority']}" if c.get("priority") in ("high", "low") else ""
        paused = " (waits for a higher one)" if c.get("paused_for_priority") else ""
        who = c.get("label") or f"chat {c['conv'] if c.get('conv') is not None else c.get('id')}"
        st = c.get("state")
        if st == "reading":
            fig = (f"{fmt(c.get('prompt_read'))} / {fmt(c.get('prompt_total'))} prompt"
                   if c.get("prompt_total") else f"{fmt(c.get('prompt_tokens'))} prompt")
            if c.get("prefill_tok_s"):
                fig += f" - {fmt(c['prefill_tok_s'])} tok/s"
        elif st == "queued":
            fig = f"waiting - {fmt(c.get('prompt_tokens'))} prompt"
        else:
            fig = f"{fmt(c.get('generated'))} tok" + (f" - {fmt(c['tok_s'], 1)} tok/s" if c.get("tok_s") else "")
        e = ago(c.get("elapsed_s"))                          # (no elapsed figure: no dangling " - " either)
        fig += (f" - {e}" if e else "") + paused
        tone = {"queued": "dim", "reading": "blue", "thinking": "acc", "writing": "acc",
                "tool": "yellow"}.get(st, "def")
        lines.append(who + " " + caps.theme.paint(f"[{st}{tag}]", tone) + " " + fig)
    if len(chats) > 6:
        lines.append(caps.theme.paint(f"+{len(chats) - 6} more", "dim"))
    convs = live.get("conversations") or []
    if convs:
        busy = sum(1 for c in convs if c.get("state") != "idle")
        lines.append(caps.theme.paint("conversations", "title") + f": {len(convs)} ({busy} active"
                     + (f", {len(convs) - busy} idle" if len(convs) > busy else "") + ")")
    C = m.get("context") or {}
    cap, used = C.get("capacity") or {}, C.get("used") or {}
    if cap.get("tokens"):
        pk = (C.get("parked") or {}).get("conversations")
        lines.append(caps.theme.paint("places", "title") + f": {fmt(cap.get('slots'))} slots x "
                     f"{fmt(cap.get('max_context'))} - {fmt(used.get('tokens'))} / {fmt(cap['tokens'])} positions"
                     + (f" - {fmt(pk)} parked" if pk else ""))
    elif (m.get("engine") or {}).get("max_context"):
        lines.append("context: " + fmt(m["engine"]["max_context"]) + " tokens")
    return section("Right now", lines, caps, width)


def render_speed(m, caps, width):
    """The two rates with their peaks, each over a graph of the last minute (the web Monitor's Throughput)."""
    live, h = m.get("live") or {}, m.get("history") or {}
    tot = m.get("totals") or {}
    last = (m.get("requests") or [None])[0]
    tn = (m.get("tiers") or {}).get("now") or {}
    if live.get("state") == "generating":
        dec = live.get("tok_s")
    elif live.get("writing"):                             # (several answers: the engine total, the graph's newest)
        dec = (h.get("tok_s") or [None])[-1]
    else:
        dec = last.get("decode_tok_s") if last else None
    peak = (tot.get("peak_decode") or {}).get("tok_s")
    pre = live.get("prefill_tok_s") if live.get("reading_n") else (last.get("prefill_tok_s") if last else None)
    ppeak = (tot.get("peak_prefill") or {}).get("tok_s")
    ms = tn.get("ms_tok") or (1000.0 / dec if dec else None)
    lines = [
        caps.theme.paint("Decode  ", "title")
        + (caps.theme.paint(fmt(dec, 1), "acc", bold=True) + " tok/s"
           + caps.theme.paint(f"  peak {fmt(peak, 1)}", "dim") if dec is not None else "waiting for a request"),
        caps.theme.paint("Prefill  ", "title")
        + (caps.theme.paint(fmt(pre), "magenta", bold=True) + " tok/s"
           + caps.theme.paint(f"  peak {fmt(ppeak)}", "dim") if pre else "not reading"),
    ]
    lines += [caps.theme.paint(x, "acc") for x in caps.spark(h.get("tok_s"), width - 4)] \
        or [caps.theme.paint("(no decode in the last minute)", "dim")]
    lines += [caps.theme.paint(x, "magenta") for x in caps.spark(h.get("prefill_tok_s"), width - 4)] \
        or [caps.theme.paint("(no read in the last minute)", "dim")]
    lines.append(caps.theme.paint("time/token ", "title") + f"{fmt(ms, 1)} ms"
                 + caps.theme.paint("   hit ", "title")
                 + (f"{100 * tn['vram_hit']:.0f}%" if tn.get("vram_hit") is not None else "-")
                 + caps.theme.paint("   served ", "title") + fmt(tot.get("requests")))
    return section("Speed", lines, caps, width)


def render_memory(m, caps, width):
    """RAM with a bar, every GPU's VRAM with its own, and the expert cache's live figures."""
    hw, eng = m.get("hardware") or {}, m.get("engine") or {}
    tn = (m.get("tiers") or {}).get("now") or {}
    lines = []
    if hw.get("ram_total"):
        frac = (hw.get("ram_used") or 0) / hw["ram_total"]
        lines.append(caps.theme.paint("RAM ", "title") + " " + caps.bar(frac, 14)
                     + f" {gib(hw.get('ram_used'))} / {gib(hw['ram_total'])} GB"
                     + caps.theme.paint(f"   cpu {fmt(hw.get('cpu'))}%", "dim"))
    cards = m.get("gpu_map") or ([{"name": (m.get("hardware_static") or {}).get("gpu_name"),
                                   "total": hw.get("gpu_mem_total"), "used": hw.get("gpu_mem_used")}]
                                 if hw.get("gpu_mem_total") else [])
    for i, g in enumerate(cards):
        if not g.get("total"):
            continue
        used = g.get("used")                              # (gpu_map.view() sends total + free and no used: the web
        if used is None and g.get("free") is not None:    #  Monitor's math too - serve/web/monitor.js' total - free)
            used = g["total"] - g["free"]
        frac = (used or 0) / g["total"]
        tag = "" if len(cards) == 1 else f" {g.get('index', i)}"
        lines.append(caps.theme.paint(f"VRAM{tag}", "title") + " " + caps.bar(frac, 14)
                     + f" {gib(used)} / {gib(g.get('total'))} GB"
                     + caps.theme.paint(f"   {gpu_name(g.get('name'))[:24]}", "dim"))
    if tn:
        seg = [caps.theme.paint("cache hit ", "title")
               + (f"{100 * tn['vram_hit']:.0f}%" if tn.get("vram_hit") is not None else "-")]
        if tn.get("vram_used") is not None and (tn.get("vram_slots") or eng.get("expert_slots")):
            slots = int(tn.get("vram_slots") or eng.get("expert_slots") or 0)
            seg.append(caps.theme.paint(" slots ", "title") + f"{int(tn['vram_used'])}/{slots}")
        if tn.get("ram_fetch") is not None:
            seg.append(caps.theme.paint(" from RAM ", "title") + fmt(tn["ram_fetch"], 2) + "/tok")
        if tn.get("disk"):
            seg.append(caps.theme.paint(" from SSD ", "title") + fmt(tn["disk"], 2) + "/tok")
        if tn.get("promo") is not None:
            seg.append(caps.theme.paint(" promoted ", "title") + fmt(tn["promo"], 2) + "/tok")
        lines.append("".join(seg))
    if not lines:
        lines = [caps.theme.paint("no memory readings", "dim")]
    return section("Memory", lines, caps, width)


def render_gpus(m, caps, width):
    """Every GPU: its use as a graph of the last minute, its power against its cap, its heat, its PCIe link."""
    hw, h = m.get("hardware") or {}, m.get("history") or {}
    names = ((m.get("hardware_static") or {}).get("gpu_name") or "").split(" + ")
    gpus = list(hw.get("gpus") or [])
    if not gpus and any(hw.get(k) is not None for k in ("gpu_util", "gpu_power", "gpu_temp")):
        # (a one-card box keeps its readings FLAT - gpu_util/gpu_power/...: serve/telemetry.py:1030-1046 puts a
        #  per-card "gpus" list only when there is more than one card) - and cpu/ram alone are no GPU readings
        gpus = [{k[4:]: v for k, v in hw.items() if k.startswith("gpu_")}]
    lines = []
    for i, g in enumerate(x for x in gpus if x):
        util, power, plim, temp = g.get("util"), g.get("power"), g.get("power_limit"), g.get("temp")
        heat = "red" if (temp or 0) >= 87 else "yellow" if (temp or 0) >= 80 else "def"
        link = g.get("pcie_gen_max") or g.get("pcie_gen")
        lines.append(caps.theme.paint(f"GPU{g.get('index', i)}", "title", bold=True) + " "
                     + caps.theme.paint(gpu_name(names[i] if i < len(names) else ""), "dim") + "  use "
                     + caps.theme.paint(f"{fmt(util)}%", "green" if (util or 0) < 90 else "yellow")
                     + (f"  {fmt(power, 1)}" + (f"/{fmt(plim)}" if plim else "") + " W" if power is not None else "")
                     + ("  " + caps.theme.paint(f"{fmt(temp)} C", heat) if temp is not None else "")
                     + (f"  Gen{link}" + (f" x{g['pcie_width']}" if g.get("pcie_width") else "") if link else ""))
    if lines:                                     # (the use graph is the history's one series: the cards' total -
        graph = caps.spark(h.get("gpu_util"), width - 14)   #  serve/telemetry.py sums or means the cards' readings)
        for k, row in enumerate(graph):
            lines.append((caps.theme.paint(" use 1 min ", "dim") if k == 0 else " " * 11)
                         + caps.theme.paint(row, "green"))
    if not lines:
        lines = [caps.theme.paint("no GPU readings", "dim")]
    return section("GPUs", lines, caps, width)


def render_savings(m, caps, width):
    """The savings line: the tokens and what they cost against the reference API prices (serve/savings.py)."""
    s, tot = m.get("savings"), m.get("totals") or {}
    line = (caps.theme.paint("tokens", "title") + f": {fmt(tot.get('prompt_tokens'))} read,"
            + f" {fmt(tot.get('output_tokens'))} written")
    if s and s.get("priced"):
        line += ("   " + caps.theme.paint("saved ", "title")
                 + caps.theme.paint(f"${s.get('usd', 0):,.2f}", "green", bold=True) + " vs API prices ("
                 + caps.theme.paint(f"${s.get('start_usd', 0):,.2f}", "green") + " this start)")
    elif s:
        line += "   " + caps.theme.paint("saved ", "title") + "no reference price yet"
    return [clip(line, width)]


def render_screen(m, url, caps, width, height=None):
    """The whole view, top to bottom: header, Right now, Speed, Memory, GPUs, the savings line."""
    lines = (render_header(m, url, caps, width) + render_now(m, caps, width) + render_speed(m, caps, width)
             + render_memory(m, caps, width) + render_gpus(m, caps, width) + render_savings(m, caps, width))
    lines.append(clip(caps.theme.paint("Ctrl+C quits - this view only ever asks /metrics (and llama-swap's"
                                       " /running): a model off the card stays off", "dim"), width))
    if height:
        lines = lines[:height]
    return "\n".join(lines)


def render_unloaded(url, state, model, caps, width):
    """The quiet card of a model llama-swap has swapped out: nothing was asked but /running, nothing woke it."""
    lines = [caps.theme.paint(model, "def", bold=True)
             + (" is loading" if state == "loading" else " is off the card")
             + f" ({caps.theme.paint('llama-swap', 'dim')}).",
             caps.theme.paint("loading" if state == "loading" else "not loaded", "yellow", bold=True)
             + " - the monitor asks only " + caps.theme.paint("<root>running", "dim")
             + ": waking the model is never this view's doing.",
             caps.theme.paint("it watches, and shows the numbers the moment the model is back", "dim")]
    return "\n".join(render_header({"time": time.time()}, url, caps, width)
                     + section("Saguaro monitor", lines, caps, width))


def render_error(url, err, caps, width):
    lines = [caps.theme.paint("the server did not answer", "red", bold=True), f"{url}",
             caps.theme.paint(str(err), "dim")]
    return "\n".join(render_header({"time": time.time()}, url, caps, width)
                     + section("Saguaro monitor", lines, caps, width))


# --------------------------------------------------------------------------------------------- the server's endpoints
class MonitorError(Exception):
    pass


def read_key(path):
    """The API key from its file: the file's first line, whitespace gone."""
    try:
        with open(path, encoding="utf-8") as f:
            key = f.readline().strip()
    except OSError as e:
        raise MonitorError(str(e)) from None
    if not key:
        raise MonitorError(f"{path}: the file holds no key")
    return key


def http_get(url, key=None, timeout=5.0):
    """GET `url` -> (status, text).  The key rides in the one header name the server checks first:
    Authorization: Bearer (serve/server.py's _authorized)."""
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:                       # (a 401 with a wrong key is an answer, not a crash)
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:                                     # noqa: BLE001
            body = ""
        return e.code, body
    except (OSError, ValueError) as e:                        # (URLError is an OSError; its reason is the story)
        raise MonitorError(f"{url}: {getattr(e, 'reason', e)}") from None


def get_json(url, key=None, timeout=5.0):
    """GET `url` -> (status, parsed-or-None)."""
    status, body = http_get(url, key, timeout)
    try:
        return status, json.loads(body)
    except ValueError:
        return status, None


def swap_probe(url):
    """(running_url, model_id) when `url` runs under llama-swap's /upstream/<model>/ proxy - serve/web/server.js'
    swapAt rule; None on a plain server, whose /metrics asks the model directly and loads nothing new."""
    parts = urllib.parse.urlsplit(url)
    m = re.match(r"^(.*/)?upstream/([^/]+)/?", parts.path or "")
    if not m:
        return None
    root = urllib.parse.urlunsplit((parts.scheme, parts.netloc, m.group(1) or "/", "", ""))
    return root + "running", urllib.parse.unquote(m.group(2))


def swap_state(rep, model_id):
    """llama-swap's {"running": [{model, state}]} as the gate: "ready", "loading", "off" - or None for no gate
    (an older llama-swap without /running, a key that refuses it, another proxy's answer: poll as usual)."""
    if not isinstance(rep, dict) or not isinstance(rep.get("running"), list):
        return None
    x = next((e for e in rep["running"] if isinstance(e, dict) and e.get("model") == model_id), None)
    return "off" if x is None else ("ready" if x.get("state") == "ready" else "loading")


def metrics_url(url):
    """The /metrics beside `url`, joined on the PATH: a --url carrying a query string still answers
    (/metrics?...) where a plain rstrip("/") + "/metrics" built the nonsense '.../?a=b/metrics'."""
    p = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((p.scheme, p.netloc, p.path.rstrip("/") + "/metrics", p.query, p.fragment))


def endpoints(url, gate):
    """The requests one cycle asks - kept a pure function because what it must NEVER contain is the metrics URL
    while the gate says the model is off the card: every request under /upstream/ is what loads it.  With no
    gate it asks the metrics too, exactly as cycle() does: the web's 'no gate: poll as today'."""
    probe = swap_probe(url)
    urls = [probe[0]] if probe else []
    if probe is None or gate not in ("off", "loading"):
        urls.append(metrics_url(url))
    return urls


# --------------------------------------------------------------------------------------------- the loop
def cycle(url, key, caps, width, height, interval, gate=None):
    """One reading: the gate first (when the URL is a llama-swap proxy), then /metrics - or the card that says
    why there are no numbers.  Returns (screen, seconds to wait, the gate as it now stands, and why the server
    did not answer or None - the answer of the gate alone counts as an answer, as does 'not loaded')."""
    probe = swap_probe(url)
    if probe:
        try:                                                  # (/running loads nothing: it may be asked freely)
            status, rep = get_json(probe[0], key)
            if status == 200:
                gate = swap_state(rep, probe[1])              # (None: an answer that is not llama-swap's shape)
            elif status in (401, 403, 404):
                gate = None                                   # (an older swap, a key refusing it: no gate)
        except MonitorError:
            pass                                              # (a blip keeps the last answer: a cycle opening on
        if gate in ("off", "loading"):                        #  a 404 alone must never wake a swapped-out model)
            return render_unloaded(url, gate, probe[1], caps, width), 5.0, gate, None
    try:
        status, m = get_json(metrics_url(url), key)
    except MonitorError as e:
        return render_error(url, e, caps, width), 3.0, gate, str(e)
    if status == 401:
        return render_error(url, "the server asks for an API key: add --key FILE (the file holds it)",
                            caps, width), 3.0, gate, "HTTP 401: the server asks for an API key"
    if status != 200 or not isinstance(m, dict):
        return render_error(url, f"HTTP {status} - is this a Saguaro server?", caps, width), 3.0, gate, \
            f"HTTP {status} - is this a Saguaro server?"
    return render_screen(m, url, caps, width, height), interval, gate, None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="saguaro.sh monitor",
                                 description="a refreshing terminal view of the Saguaro Monitor (stdlib only)")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="the server to watch (its /metrics is read)")
    ap.add_argument("--key", metavar="FILE", help="a file holding the API key, when the server asks for one")
    ap.add_argument("--plain", action="store_true", help="the floor: no colour, ASCII graphs, VT100 only")
    ap.add_argument("--charset", choices=("braille", "blocks", "halfblock", "ascii"),
                    help="the graph alphabet, when the terminal is not to be trusted")
    ap.add_argument("--interval", type=float, default=1.0, metavar="S",
                    help="seconds between readings (llama-swap's gate always waits 5)")
    ap.add_argument("--once", action="store_true",
                    help="one reading, print, exit (for pipes and scripts: a non-zero code says the server"
                         " did not answer)")
    a = ap.parse_args(argv)
    try:
        key = read_key(a.key) if a.key else None
    except MonitorError as e:
        print(f"monitor: {e}", file=sys.stderr)
        return 2
    caps = Caps(color_depth(tty=sys.stdout.isatty(), plain=a.plain),
                charset(plain=a.plain, override=a.charset))
    if caps.gamut != "ascii":                                 # (the dots need a UTF-8 stdout; if it cannot, ASCII)
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            caps = Caps(caps.color, "ascii")
    live = sys.stdout.isatty() and not a.once                 # (a pipe, or --once: plain text, no screen control)
    out = sys.stdout
    if live:
        out.write("\x1b[?25l\x1b[2J")                        # hide the cursor, clear - VT100 codes, no colour
    gate = None
    try:
        while True:
            w, h = shutil.get_terminal_size((100, 32))
            started = time.time()
            screen, wait, gate, err = cycle(a.url, key, caps, w, h, a.interval, gate)
            lines = screen.split("\n")
            if live:
                out.write("\x1b[H")                           # (home; every line clears to EOL and the LAST one
                for line in lines[:-1]:                       #  gets no newline: a full-height frame must not
                    out.write(line + "\x1b[K\n")              #  scroll its header into scrollback - and the ESC[J
                out.write(lines[-1] + "\x1b[K\x1b[J")         #  erases the lines a shorter frame leaves below)
            else:
                for line in lines:
                    out.write(line + "\n")
            out.flush()
            if a.once:
                return 1 if err else 0                    # (for pipes and scripts: the exit code says whether
            time.sleep(max(0.05, wait - (time.time() - started)))   #  the server answered this screen)
    except KeyboardInterrupt:
        pass
    finally:
        if live:
            out.write("\x1b[0m\x1b[?25h")
        out.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
