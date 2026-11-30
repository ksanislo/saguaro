"""The dashboard on Saguaro's screen once it runs (setup_tui.py) - and the same dashboard standalone, attached to a
running server (tools/saguaro_top/main.py: `./saguaro.sh monitor`).  Its sections follow the web Monitor's structure
and wording (serve/web/monitor.js, read from the server's GET /metrics once a second): a numbers card (the decode
and prefill speeds big, per chat against the engine total, the drafts kept and the cache hit), NOW (what every
running request is doing, with its priority), the Conversations and Recent requests tables (one row a conversation,
live / parked / on disk, context used, reused %, took m:ss), the Context card (used against the ceiling, the K/V
split VRAM / RAM, parked), the Experts card (where the tiers live, per engine), the GPUs and the system strip.
Fixed-width slots, nothing jumps; in binsider's boxes and the dashboard's desert colours (setup_look.py).  While the
model loads, a box of its own instead: how far the start is (the engine log's warm-up of each GPU's experts), which
GPU, how long."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from datetime import datetime

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Horizontal, Vertical, VerticalScroll
from textual.widgets import Static

from setup_bridge import LoadWatch
from setup_look import (ACCENT, ACCENT_TEXT, DANGER, EDGE, FAINT, INFO_TEXT, INK, INK_SOFT, LINE, MUTED, OK,
                        QUADRANTS, SCREEN_VARS, THEME, WARN, Card, bar, clock, gradient, hints, serving_card, title)

# font8x8's digits (public domain, as the logo's letters), for the throughput in big
DIGITS = {"0": (0x3E, 0x63, 0x73, 0x7B, 0x6F, 0x67, 0x3E, 0x00), "1": (0x0C, 0x0E, 0x0C, 0x0C, 0x0C, 0x0C, 0x3F, 0x00),
          "2": (0x1E, 0x33, 0x30, 0x1C, 0x06, 0x33, 0x3F, 0x00), "3": (0x1E, 0x33, 0x30, 0x1C, 0x30, 0x33, 0x1E, 0x00),
          "4": (0x38, 0x3C, 0x36, 0x33, 0x7F, 0x30, 0x78, 0x00), "5": (0x3F, 0x03, 0x1F, 0x30, 0x30, 0x33, 0x1E, 0x00),
          "6": (0x1C, 0x06, 0x03, 0x1F, 0x33, 0x33, 0x1E, 0x00), "7": (0x3F, 0x33, 0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x00),
          "8": (0x1E, 0x33, 0x33, 0x1E, 0x33, 0x33, 0x1E, 0x00), "9": (0x1E, 0x33, 0x33, 0x3E, 0x30, 0x18, 0x0E, 0x00),
          ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00), "-": (0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x00),
          "%": (0x00, 0x63, 0x33, 0x18, 0x0C, 0x66, 0x63, 0x00)}
BLOCKS = "▁▂▃▄▅▆▇█"
TIERS = (("ram_fetch", "From RAM", INFO_TEXT, "/tok"), ("disk", "From SSD", WARN, "/tok"),
         ("promo", "Promoted", ACCENT, "/tok"))   # per token
# DeepSeek's (maya-ds4): experts the CPU lane computed, MB the storage read (Linux), the cache's moves, the n-gram
# memory's (Engram) read time - each a token
TIERS_DS4 = (("cpu", "On the CPU", INFO_TEXT, "/tok"), ("disk_mb", "Disk reads", WARN, " MB/tok"),
             ("promo", "Promoted", ACCENT, "/tok"), ("engram_ms", "N-gram memory", ACCENT, " ms/tok"))
# MiniMax's (maya-mm3): GLM's keys, but the experts VRAM does not hold are computed on the CPU from pinned RAM
TIERS_MM3 = (("ram_fetch", "On the CPU", INFO_TEXT, "/tok"), ("disk", "From SSD", WARN, "/tok"),
             ("promo", "Promoted", ACCENT, "/tok"))
# Hy4-Flash's (saguaro-hy4): the experts VRAM does not hold are computed on the CPU from RAM; its n-gram table's read
TIERS_HY4 = (("cpu", "On the CPU", INFO_TEXT, "/tok"), ("engram_ms", "N-gram memory", ACCENT, " ms/tok"))
# Qwen3.8-Flash-Next's (saguaro-qfn, the web monitor.js qfn set): the CPU computes the experts VRAM does not hold,
# from RAM or read from the model file
TIERS_QFN = (("promo", "Promoted", ACCENT, "/tok"), ("ram_fetch", "From RAM", INFO_TEXT, "/tok"),
             ("disk", "From SSD", WARN, "/tok"))
TIPS = {   # the Monitor's advice under the tiers, said shorter as the box narrows (one line: the longest that fits)
    "disk": ("Many experts are read from the SSD for every token: more RAM, a smaller model or a shorter context "
             "makes answers faster.", "Many experts come from the SSD: more RAM or a shorter context is faster.",
             "Experts come from the SSD: more RAM helps."),
    "ram": ("Most misses come from RAM over PCIe: more VRAM (or a second GPU) keeps more experts on the card.",
            "Most misses come from RAM: more VRAM keeps more experts on the GPU.",
            "Misses come from RAM: more VRAM helps."),
    "ds4_disk": ("Much of every token is read from the SSD: more RAM keeps more of the model's experts cached, and "
                 "answers get faster.", "Much of every token comes from the SSD: more RAM is faster.",
                 "Reads from the SSD: more RAM helps."),
    "ds4_cpu": ("Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card.",
                "Most experts run on the CPU: more VRAM keeps more on the GPU.", "CPU-bound: more VRAM helps.")}
FINISH = {"stop": ("Done", OK), "length": ("Max tokens", INK_SOFT), "cancel": ("Stopped", WARN),
          "disconnect": ("Closed", WARN), "error": ("Error", DANGER)}
API = {"web": "Chat", "openai": "OpenAI", "anthropic": "Anthropic"}


def num(n):
    """A number from /metrics - the engine's INFO facts come as text ("107.8") - else None."""
    try:
        return None if n is None or isinstance(n, bool) else float(n)
    except (TypeError, ValueError):
        return None


def fmt(n, d: int = 0) -> str:
    n = num(n)
    return "–" if n is None else f"{n:,.{d}f}"


def kfmt(n) -> str:
    return "–" if n is None else f"{n / 1000:,.{0 if n >= 10000 else 1}f}k" if n >= 1000 else fmt(n)


def ctxfmt(n) -> str:
    return f"{n // 1024}K" if n and n % 1024 == 0 else kfmt(n)


def gb(b, d: int = 1) -> str:                           # binary GB, as the web Monitor shows memory
    return "–" if b is None else fmt(b / 2**30, d)


def compact(n) -> str:                                  # token counts at 3 significant figures (the web compact())
    if n is None:
        return "–"
    n = float(n)
    neg, a = n < 0, abs(float(n))
    for scale, unit in ((1e6, "M"), (1e3, "k")):
        if a >= scale:
            v = a / scale
            s = f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")
            if len(s) > 4:
                s = "999"
            return ("-" + s if neg else s) + unit
    s = f"{n:.0f}"
    return s if len(s) <= 5 else "-999M" if neg else "999M"


def dur(s) -> str:                                      # durations m:ss / h:mm:ss (the web clock())
    if s is None:
        return "–"
    s = int(round(s))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def ago_s(s) -> str:                                    # ages compact: 45s, 2m, 1h 34m (the web agoShort())
    if s is None:
        return "–"
    s = int(s)
    return f"{s}s" if s < 60 else f"{s // 60}m" if s < 3600 else f"{s // 3600}h {(s % 3600) // 60}m"


# the priority badge (the web PRIO, task f1): H / N / L in one cell; "set here" gets the dot
PRIO = {"high": ("H", ACCENT_TEXT), "normal": ("N", INK_SOFT), "low": ("L", MUTED)}
# the state words of a running chat / conversation (the web CHAT_STATES / CONV_STATES)
STATE = {"queued": ("Queued", MUTED), "waiting": ("Waiting", MUTED), "reading": ("Reading", INFO_TEXT),
         "thinking": ("Thinking", ACCENT_TEXT), "writing": ("Writing", ACCENT_TEXT), "tool": ("Tool call", WARN)}
PAUSED = ("Paused", WARN)


# the same three levels in their Monitor words (the web badge is H / N / L with the words only in its tooltip, which a
# terminal has no way to show): the Conversations table's column says High / Normal / Low, "–" when the row has none
PRIO_WORD = {"high": "High", "normal": "Normal", "low": "Low"}
PRIO_W = 8                                              # (the column's fixed width: "Normal" and its dot fit in it)


def prio_tag(p, set_here: bool = False) -> str:         # the priority badge (the web PRIO, task f1): H / N / L in
    x = PRIO.get(p)                                      # a fixed 2-cell slot ("set here" gets the dot)
    return "– " if not x else x[0] + ("•" if set_here else " ")


def prio_word(p, set_here: bool = False) -> str:        # the priority spelled out in the web's words, in the fixed
    w = PRIO_WORD.get(p)                                 # PRIO_W-cell slot ("set here" gets the same dot, and a row
    return ("–" if not w else w + ("•" if set_here else "")).ljust(PRIO_W)   # with none keeps its dash)


def prio_role(p) -> str:
    return PRIO.get(p, ("", MUTED))[1]


def meter(frac, width: int, role: str) -> Text:         # a progress meter (the web .nmeter): accent on a faint track
    done = round(min(max(frac or 0.0, 0.0), 1.0) * width)
    return Text.assemble(("█" * done, role), ("░" * (width - done), LINE))


def seg_bar(segs, total, width: int) -> Text:
    """One bar of exactly `width` cells split by the segment's share (the web .sbar); what no segment claims draws
    as the track."""
    segs = [(max(0.0, float(v or 0.0)), role) for v, role in segs]
    whole = max(float(total or 0.0), sum(v for v, _ in segs))
    if width <= 0:
        return Text("")
    if whole <= 0 or not any(v > 0 for v, _ in segs):
        return Text("░" * width, LINE)
    floats = [(v / whole) * width for v, _ in segs]
    counts = [int(f) for f in floats]
    left = width - sum(counts)
    for i in sorted(range(len(segs)), key=lambda k: floats[k] - int(floats[k]), reverse=True):
        if left <= 0:
            break
        counts[i] += 1
        left -= 1
    out = [("█" * c, role) for c, (_, role) in zip(counts, segs)]
    if left > 0:
        out.append(("░" * left, LINE))
    return Text.assemble(*out)


def big(s: str) -> list:
    """`s` (digits, ".", "-") in font8x8, 2 x 2 pixels to a character; a "." keeps only its own two columns."""
    rows = [""] * 4
    for c in s:
        px = [[DIGITS[c][r] >> b & 1 for b in range(8)] for r in range(8)]
        cells = range(1, 2) if c == "." else range(4)
        for i, r in enumerate(range(0, 8, 2)):
            rows[i] += "".join(QUADRANTS[px[r][2 * x] | px[r][2 * x + 1] << 1 | px[r + 1][2 * x] << 2 |
                                         px[r + 1][2 * x + 1] << 3] for x in cells)
    return rows


def spark(values, width: int, top=None, color: str | None = None) -> Text:
    """A sparkline of the last minute, one character a column (the newest on the right); nothing to draw: a faint
    baseline."""
    v = [0.0 if x is None else float(x) for x in (values or [])]
    if len(v) > width:                                  # (more samples than columns: each column's peak)
        step = len(v) / width
        v = [max(v[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]) for i in range(width)]
    hi = max([top or 0.0, *v, 1e-9])
    t = Text(" " * (width - len(v)))
    for i, x in enumerate(v):
        level = min(len(BLOCKS) - 1, int(x / hi * (len(BLOCKS) - 1) + 0.5)) if x > 0 else -1
        t.append(BLOCKS[max(level, 0)], FAINT if level < 0 else color or ACCENT)   # (the web sparkline: accent)
    return t


def prefill_rate(r: dict):
    """A request's prefill: the server's figure, else (as the web Monitor) the tokens it read over its prompt time."""
    if r.get("prefill_tok_s") is not None:
        return r["prefill_tok_s"]
    read = (r.get("prompt_tokens") or 0) - (r.get("reused") or 0)
    return read / (r["prompt_ms"] / 1000) if (r.get("prompt_ms") or 0) > 0 and read > 0 else None


def clip(s: str, width: int) -> str:
    return s if len(s) <= width else s[:max(0, width - 1)] + "…"


def _rate(v) -> str:                                    # a tok/s in a 6-cell slot (the web .slot.w5)
    if v is None:
        return "–"
    s = f"{float(v):.1f}"
    return s if len(s) <= 6 else compact(v)


def _words(c) -> str:                                   # a conversation's first words, as the web shows them
    w = (c or {}).get("words") or ""
    return w[1:] if w.startswith('"') else w


def label(k: str, v, unit: str = "", width: int = 0) -> Text:
    return Text.assemble((f"{k}  ".ljust(width), MUTED), (v if isinstance(v, str) else fmt(v), f"bold {INK}"),
                         (unit if unit == "%" else f" {unit}" if unit else "", MUTED))


def shape(content):
    """What decides a box's height, without drawing it: the lines of a text, the rows of a table, the parts of a group
    (None: not known - the box is laid out)."""
    if isinstance(content, Text):
        return content.plain.count("\n")
    if isinstance(content, Table):
        return ("table", content.row_count)
    if isinstance(content, Group):
        parts = tuple(shape(r) for r in content.renderables)
        return None if None in parts else parts
    return None


def speed(m: dict, width: int):
    """The Throughput card (the web Monitor's m1): the decode speed in big - the engine's total while several chats
    write, one answer's own otherwise, the last answer's when idle - prefill beside it, both with their last minute,
    and four fixed KPIs. The labels never change; the state's wording lives in the Now card."""
    live, h, eng, totals = m.get("live") or {}, m.get("history") or {}, m.get("engine") or {}, m.get("totals") or {}
    last = (m.get("requests") or [None])[0]
    tn = (m.get("tiers") or {}).get("now")
    gen, many = live.get("state") == "generating", (live.get("active") or 0) > 1
    rate = (h["tok_s"][-1] if many and h.get("tok_s") else live.get("tok_s") if gen
            else last and last.get("decode_tok_s"))
    reading_n = live.get("reading_n") or 0
    prefill = (live.get("prefill_tok_s") if reading_n else last and prefill_rate(last)) or None
    pk = {k: (totals.get(k) or {}).get("tok_s") for k in ("peak_decode", "peak_prefill",
                                                          "peak_decode_engine", "peak_prefill_engine")}
    chats = live.get("writing") if live.get("writing") is not None else (live.get("active") or 0)
    digits = big(fmt(rate, 1).replace(",", "") if rate is not None else "-")
    p_d, p_e = fmt(pk["peak_decode"], 1) if pk["peak_decode"] else "–", \
        fmt(pk["peak_decode_engine"], 1) if pk["peak_decode_engine"] else None
    both = f"{chats} chats" if gen or many else f"last {fmt(rate, 1) if rate is not None else '–'}"
    budget = width - 2                                  # (a full box line each: fixed templates, never a wrap)
    d_sub = Text.assemble((both, MUTED), (" · peak ", MUTED), (p_d, INK))
    if p_e and len(f"{both} · peak {p_d} · all chats {p_e}") <= budget:   # the engine total when there is room
        d_sub.append_text(Text.assemble((" · all chats ", MUTED), (p_e, INK)))
    p_p = fmt(pk["peak_prefill"]) if pk["peak_prefill"] else "–"
    last_t = f"{reading_n} chats" if reading_n else "last " + (fmt(prefill) if prefill else "–")
    pre = Text.assemble(("prefill ", MUTED), (fmt(prefill) if prefill else "–", f"bold {INK}"), (" tok/s", MUTED))
    if len(f"prefill {fmt(prefill)} tok/s · {last_t} · peak {p_p}") <= budget:
        pre.append_text(Text.assemble((f" · {last_t}", MUTED)))
    pre.append_text(Text.assemble((" · peak ", MUTED), (p_p, INK)))
    lines = [Text.assemble(gradient(row, "bold"), "   ", Text("tok/s", f"bold {MUTED}") if not i else "")
             for i, row in enumerate(digits)]
    lines += [d_sub, pre]
    lines.append(spark(h.get("tok_s"), width, color=ACCENT))
    lines.append(spark(h.get("prefill_tok_s"), width, color=INFO_TEXT))
    fresh = bool(tn and tn.get("time") and time.time() - tn["time"] <= 30)
    ms = tn.get("ms_tok") if (gen and tn and tn.get("ms_tok")) else (1000 / rate if rate else None)
    hit = tn.get("vram_hit") if fresh else last and last.get("hit_rate")
    acc, off = ((tn.get("draft_acc"), tn.get("draft_off")) if (fresh and tn and tn.get("draft_off"))
                else (last and last.get("drafts_accepted"), last and last.get("drafts_offered")))
    spec_off = live.get("spec_off") if gen or reading_n else bool(last and last.get("spec_off"))
    kept = "off" if spec_off else f"{100 * acc / off:.0f}%" if (acc is not None and off) else "–"
    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_row(label("Time/token", fmt(ms, 1), "ms"), label("VRAM hit", fmt(hit and 100 * hit, 1), "%"))
    grid.add_row(label("Drafts kept", kept), label("Requests", totals.get("requests")))
    return Group(*lines, grid)


def now(m: dict, width: int):
    """The Now card (the web Monitor's m2): the Writing / Reading / Queued counters and one fixed-column row per
    running request - what it is doing (reading N of M, thinking, writing, a tool call), its priority, its
    progress. Nothing running: the last answer in the same box."""
    live = m.get("live") or {}
    words = {c.get("id"): _words(c) for c in live.get("conversations") or []}
    chats = sorted(live.get("chats") or [], key=lambda c: -(c.get("elapsed_s") or 0))   # oldest start first
    n = {"writing": 0, "reading": 0, "queued": 0}
    for c in chats:
        n[c.get("state") if c.get("state") in ("queued", "reading") else "writing"] += 1
    cnt = [("Writing", live.get("writing") if live.get("writing") is not None else n["writing"]),
           ("Reading", live.get("reading_n") if live.get("reading_n") is not None else n["reading"]),
           ("Queued", live.get("queued") if live.get("queued") is not None else n["queued"])]
    out = [Text.assemble(*sum(([("  " + k + " ", MUTED), (f"{v:>2}", f"bold {INK}" if v else FAINT)]
                               for k, v in cnt), []))]
    for c in chats:
        paused = bool(c.get("paused_for_priority"))
        word, tone = PAUSED if paused else STATE.get(c.get("state") or "", (c.get("state") or "idle", MUTED))
        reading, queued = c.get("state") == "reading", c.get("state") == "queued"
        who = f"#{c['conv']} " if c.get("conv") is not None else ""
        words_s = words.get(c.get("conv")) or API.get(c.get("label"), c.get("label") or "")
        rate = None if paused else (c.get("prefill_tok_s") if reading else c.get("tok_s"))
        frac = ((c.get("prompt_read") or 0) / max(1, c.get("prompt_total") or 1) if reading
                else None if queued else (c.get("generated") or 0) / max(1, c.get("max_tokens") or 1))
        if c.get("read_new") is not None:
            meta = ("staging · " if c.get("read_stage") == "stage" else "") + compact(c.get("read_done") or 0)
            dim = f" / {compact(c.get('read_new'))}"
        elif reading and c.get("prompt_total"):
            meta, dim = compact(c.get("prompt_read") or 0), f" / {compact(c.get('prompt_total'))}"
        elif queued:
            meta, dim = compact(c.get("prompt_tokens")) if c.get("prompt_tokens") else "–", \
                " in line" if c.get("prompt_tokens") else ""
        elif reading:
            meta, dim = compact(c.get("prompt_tokens")), ""
        else:
            meta = compact(c.get("generated") or 0)
            dim = f" / {compact(c.get('max_tokens'))}" if c.get("max_tokens") else ""
        meta2 = clip(meta + (dim.replace(" / ", "/") if dim.startswith(" /") else dim), 14)
        show_meta, show_meter, show_words = width >= 44, width >= 55, width >= 70
        cid = clip(str(c["conv"]) if c.get("conv") is not None else "–", 4)
        vw = width - 34 - (len(meta2) + 1 if show_meta else 0) - (11 if show_meter else 0)
        parts = [(f" {word:<8}", tone), " ",
                 (prio_tag(c.get("priority")), prio_role(c.get("priority"))), " ",
                 (f"#{cid:<5}", INK if c.get("conv") is not None else MUTED)]
        if show_words:
            parts.append((clip(words_s or who, max(vw, 4)), INK))
        parts.append((f" {_rate(rate):>6}", tone if not paused else MUTED))
        if show_meter:
            parts += [" ", meter(frac, 10, INFO_TEXT if reading else WARN if paused else ACCENT)]
        if show_meta:
            parts.append((f" {meta2}", INK))
        parts.append((f" {dur(c.get('elapsed_s')):>6}", MUTED))
        out.append(Text.assemble(*parts))
    if not chats:
        last = (m.get("requests") or [None])[0]
        out.append(Text(f"  Nothing running" + (f" · last answer {fmt(last.get('output_tokens'))} tokens · "
                                                f"{fmt(last.get('decode_tok_s'), 1)} tok/s · "
                                                f"{dur(last.get('duration_s'))}" if last else " · no request yet"),
                        MUTED))
    return Group(*out)


def _conv_row(c, vw: int) -> Text:
    """One Conversations row: the state (turn / idle / on disk), priority, context used, cache, took m:ss."""
    t = c.get("turn") or {}
    active = bool(t.get("state"))
    if t:
        word, tone = PAUSED if t.get("paused_for_priority") else STATE.get(t.get("state"), (t.get("state"), MUTED))
    else:
        word, tone = (("On disk", WARN) if c.get("state") == "on_disk" else ("Idle", MUTED))
    speed_ = (None if not active or t.get("paused_for_priority")
              else t.get("prefill_tok_s") if word == "Reading" else t.get("tok_s"))
    out = t.get("generated") if active else c.get("out_last")
    out_s = "–" if out is None else f"{fmt(out)} out" if not active else compact(out)
    cache = ((c.get("cache_vram_bytes") or 0) + (c.get("cache_ram_bytes") or 0)) or None
    time_s = dur(t.get("elapsed_s")) if active else ago_s(c.get("idle_s"))
    turns = str(c.get("turns")) if c.get("turns") is not None else "–"
    prio = c.get("priority_set") and c.get("priority") or t.get("priority") or c.get("priority")
    return Text.assemble((f" {word:<8}", tone), " ",
                         (prio_word(prio, bool(c.get("priority_set"))), prio_role(prio)), " ",
                         (f"#{clip(str(c.get('id', '–')), 4):<5}", INK),
                         (clip(_words(c), vw), INK if active else MUTED),
                         (f" {clip(turns, 5):>5}", INK),
                         (f" {clip(compact(c.get('context_used')), 6):>6}", INK),
                         (f" {clip((gb(cache) + ' GB') if cache else '–', 7):>7}", INK),
                         (f" {clip(out_s, 9):>9}", INK if active else MUTED),
                         (f" {_rate(speed_):>6}", tone if active else MUTED),
                         (f" {clip(time_s, 6):>6}", MUTED))


def convs(m: dict, width: int):
    """The Conversations table (the web Monitor's m3): one row per conversation - live, parked in RAM, on disk -
    five at most, active first; the resting idle ones fold behind 'N more idle'.  Its priority column spells the
    level out (High / Normal / Low, "–" when the row carries none) in a fixed PRIO_W cells: a terminal has no
    tooltip for the web badge's H / N / L, and the column never changes width."""
    allc = (m.get("live") or {}).get("conversations") or []
    if not allc:
        return Text("No conversations yet: they show here as chats open.", MUTED)
    run = [c for c in allc if c.get("turn")]
    idle = [c for c in allc if not c.get("turn")]
    shown = run + idle[:max(0, 5 - len(run))]
    more = allc[len(shown):]
    # the slots beside the words: the priority column took the badge's two cells; a narrow box shortens the words'
    # header word (never a slot), so a whole row still fits the 80 columns the screen folds at
    vw = max(width - 72, 4)
    wc = "CONVERSATION" if vw >= 12 else "CONV"
    out = [Text(f" {'STATE':<8} {'PRIORITY':<{PRIO_W}} {'#ID':<5} {wc:<{vw}} {'TURNS':>5} {'CTX':>6}"
                f" {'CACHE GB':>8} {'OUT':>9} {'TOK/S':>6} {'TIME':>6}", f"bold {MUTED}")]
    out.extend(_conv_row(c, vw) for c in shown)
    if more:
        out.append(Text(f"  {sum(1 for c in more if not c.get('turn'))} more idle", FAINT))
    return Group(*out)


def ctx(m: dict, width: int):
    """The Context card (the web Monitor's m5): the engine's context in use over the ceiling it is under, the K/V
    split between VRAM and RAM, the conversations parked in RAM. Without the engine's own lines, the newest
    request's positions over the model's context."""
    eng, live = m.get("engine") or {}, m.get("live") or {}
    maxc = eng.get("max_context") or 0
    if not maxc:
        return Text("The engine tells its context when it reports its sizes.", f"italic {MUTED}")
    C = m.get("context") or {}
    if C.get("capacity"):
        cap, cu, pk, free = C["capacity"], C.get("used") or {}, C.get("parked") or {}, C.get("free") or 0
        cap_tok = cap.get("tokens") or 1
        used, pct = cu.get("tokens") or 0, 100 * (cu.get("tokens") or 0) / cap_tok
        limit = (f"limit memory ({cap.get('which') or 'the engine'})" if cap.get("kind") == "memory"
                 else f"limit {fmt(cap.get('slots'))} × {ctxfmt(cap.get('max_context'))} positions")
        rows = []
        for lbl, k, b, tone, chats_n in [("In VRAM", cu.get("vram_tokens"), cu.get("vram_bytes"), ACCENT, None),
                                         ("Streamed in RAM", cu.get("ram_tokens"), cu.get("ram_bytes"),
                                          INFO_TEXT, None),
                                         ("Parked in RAM", pk.get("tokens"), pk.get("bytes"), WARN,
                                          pk.get("conversations")),
                                         ("Free", free, None, MUTED, None)]:
            extra = f" · {fmt(chats_n)} chats" if chats_n else ""
            rows.append(Text.assemble((("■ " if tone != MUTED else "· "), tone), (f"{lbl:<16}", MUTED),
                                      (f"{compact(k):>6}", INK),
                                      (f" · {gb(b)} GB" if b else ("" if lbl == "Free" else " · –"), MUTED),
                                      (extra, MUTED)))
        head = Text.assemble((compact(used), f"bold {INK}"), (f" / {compact(cap_tok)} tokens", MUTED),
                             (f"   {pct:.1f}%", f"bold {INK}"))
        if len(head.plain) + len(limit) + 2 <= width:            # (fixed lines: the limit note, or nothing)
            head.append_text(Text.assemble(("  ", MUTED), (limit, f"italic {FAINT}")))
        return Group(head, seg_bar([(cu.get("vram_tokens"), ACCENT), (cu.get("ram_tokens"), INFO_TEXT),
                                    (pk.get("tokens"), WARN)], cap_tok, width), *rows)
    running = live.get("state") in ("reading", "generating")
    last = (m.get("requests") or [None])[0]
    if running:
        prompt, reused, written = (live.get("prompt_tokens") or 0), live.get("prompt_reused"), \
            live.get("generated") or 0
        what = "the newest of the answers being written" if (live.get("active") or 0) > 1 else "the request answered"
    elif last:
        prompt, reused, written = last.get("prompt_tokens") or 0, last.get("reused"), last.get("output_tokens") or 0
        what = "the last request"
    else:
        prompt, reused, written, what = 0, None, 0, ""
    r = None if reused is None else min(reused, prompt)
    used, free = min(maxc, prompt + written), max(0, maxc - prompt - written)
    win = eng.get("kv_resident") or 0
    segs = ([("Reused", r, INFO_TEXT)] if r else []) + \
           [("Read new", prompt - (r or 0), ACCENT), ("Written", written, ACCENT_TEXT)]
    head = Text.assemble((compact(used), f"bold {INK}"), (f" / {ctxfmt(maxc)} tokens", MUTED),
                         (f"   {100 * used / maxc:.1f}%", f"bold {INK}"),
                         (f"  {what}" + (f" · VRAM window {ctxfmt(win)}" if 0 < win < maxc else ""),
                          f"italic {FAINT}"))
    legend = Text.assemble(*sum([[("■ ", tone), (f"{lbl} ", MUTED), (compact(k), INK), ("   ", MUTED)]
                                 for lbl, k, tone in segs], []))
    legend.append(Text.assemble(("· Free ", MUTED), (compact(free), INK)))
    return Group(head, seg_bar([(k, tone) for _, k, tone in segs], maxc, width), legend)


def tiers(m: dict, width: int):
    """Where the experts live (the GLM engine's STAT lines): the bar, how many each tier holds, what a token takes
    from RAM and the SSD - and the Monitor's advice when the numbers call for it."""
    t, eng = m.get("tiers") or {}, m.get("engine") or {}
    n, h = t.get("now"), t.get("history") or {}
    if not n:
        if eng.get("engine_kind") == "ik2":            # (saguaro-ik2 writes no STAT lines: nothing comes later)
            return Text("Inkling 2's engine reports no expert counts: on two cards they are all in VRAM, on one 16 GB "
                        "card the rest is streamed from RAM.", f"italic {MUTED}")
        return Text("The engine tells where its experts live while it writes an answer.", f"italic {MUTED}")
    ds4 = eng.get("engine_kind") == "ds4"
    hy4 = eng.get("engine_kind") == "hy4"
    tier = ds4 and int(eng.get("ram_experts") or 0) > 0
    if hy4:   # Hy4-Flash: the experts in VRAM (INFO vram_slots), the others in RAM for the CPU lane - none on the SSD
        vu = int(eng.get("vram_slots") or 0)
        total = max(1, int(eng.get("experts") or 0), vu)
        ru, disk = total - vu, 0
    elif ds4:   # DeepSeek: the VRAM slots, the RAM tier's (when on), the rest read in place from the model's files
        vu = int(eng.get("expert_slots") or 0)
        ru = int(eng.get("ram_experts") or 0) if tier else int(eng.get("cpu_experts") or 0)
        disk = max(0, int(eng.get("cpu_experts") or 0) - ru) if tier else 0
        total = max(1, vu + ru + disk)
    else:
        vu, ru = n.get("vram_used") or 0, n.get("ram_used") or 0
        total = eng.get("experts") or max(1, vu + ru)
        disk = max(0, total - vu - ru)
    whole = max(total, vu + ru)                         # (the RAM tier can hold experts VRAM has too: never wider)
    cols = [round(width * vu / whole)]
    cols.append(min(width - cols[0], round(width * ru / whole)))
    line = Text.assemble(("█" * cols[0], ACCENT), ("█" * cols[1], INFO_TEXT),
                         ("█" * max(0, width - sum(cols)), WARN))
    legend = Table.grid(padding=(0, 1))
    parts = ((ACCENT, "VRAM", vu, ""), (INFO_TEXT, "RAM (run on the CPU)", ru, "")) if hy4 else \
        (((ACCENT, "VRAM", vu, ""), (INFO_TEXT, "Pinned RAM", ru, ""), (WARN, "SSD only", disk, "")) if tier else
             ((ACCENT, "VRAM", vu, ""), (INFO_TEXT, "RAM cache / SSD (in place)", ru, ""))) if ds4 else \
        ((ACCENT, "VRAM", vu, f" · {fmt(n.get('vram_gb'), 1)} GB"),
         (INFO_TEXT, "Pinned RAM", ru, f" · {fmt(n.get('ram_gb'), 1)} GB"), (WARN, "SSD only", disk, ""))
    for color, what, k, extra in parts:
        legend.add_row(Text("■", color), Text(what, MUTED), Text(fmt(k), f"bold {INK}"), Text("experts" + extra, MUTED))
    rows = Table.grid(padding=(0, 2))
    mm3 = eng.get("engine_kind") in ("mm3", "qfn")   # (MiniMax and QFN: the CPU computes the others)
    qfn = eng.get("engine_kind") == "qfn"
    for key, name, color, unit in (TIERS_HY4 if hy4 else TIERS_DS4 if ds4 else TIERS_QFN if qfn
                                   else TIERS_MM3 if mm3 else TIERS):
        rows.add_row(Text(name, MUTED), Text.assemble((fmt(n.get(key), 2), f"bold {INK}"), (unit, MUTED)),
                     spark(h.get(key), max(8, width - 32), color=color))
    stale = time.time() - (n.get("time") or 0) > 30
    if hy4:
        tips = () if stale or (n.get("vram_hit") or 1) >= 0.5 else TIPS["ds4_cpu"]
    elif ds4:
        tips = () if stale else TIPS["ds4_disk"] if (n.get("disk_mb") or 0) >= 500 else \
            TIPS["ds4_cpu"] if (n.get("vram_hit") or 1) < 0.5 else ()
    elif mm3:
        tips = () if stale else TIPS["disk"] if (n.get("disk") or 0) >= 3 else \
            TIPS["ds4_cpu"] if (n.get("vram_hit") or 1) < 0.5 else ()
    else:
        tips = () if stale else TIPS["disk"] if (n.get("disk") or 0) >= 3 else \
            TIPS["ram"] if (n.get("vram_hit") or 1) < 0.85 and (n.get("ram_fetch") or 0) >= 4 else ()
    tip = next((t for t in tips if len(t) <= width), tips[-1] if tips else "")   # (one line: the longest that fits)
    return Group(line, legend, Text(""), rows,
                 *([Text(tip, f"italic {INK_SOFT}", no_wrap=True, overflow="ellipsis")] if tip else []))


def tiers_sub(m: dict) -> Text:
    n, eng = (m.get("tiers") or {}).get("now"), m.get("engine") or {}
    if not n:
        return Text("")
    age = time.time() - (n.get("time") or 0)
    return Text(f"last reading {clock(age)} ago" if age > 30 else f"live · {fmt(eng.get('experts'))} routed experts",
                f"italic {FAINT}")


def gpus(m: dict) -> Table:
    """One row a GPU: its load, memory, power, temperature and PCIe link (the Monitor's GPUs table)."""
    hw, st = m.get("hardware") or {}, m.get("hardware_static") or {}
    cards = hw.get("gpus") or ([{"index": "", **{k[4:]: v for k, v in hw.items() if k.startswith("gpu_")}}]
                               if hw.get("gpu_mem_total") else [])   # (one card: the server sends its gpu_* only)
    names = (st.get("gpu_name") or "").split(" + ")
    t = Table(box=None, expand=True, padding=(0, 1), header_style=f"bold {MUTED}", pad_edge=False)
    for col, right in (("GPU", False), ("Load", False), ("VRAM", True), ("Power", True), ("Temp", True),
                       ("PCIe", True)):
        t.add_column(col, justify="right" if right else "left", no_wrap=True)
    for i, g in enumerate(cards):
        name = names[i] if len(names) == len(cards) else ""
        name = name.replace("NVIDIA ", "").replace("GeForce ", "").replace("AMD ", "").replace("Radeon ", "")
        util, temp = g.get("util"), g.get("temp")
        gen = g.get("pcie_gen_max") or g.get("pcie_gen")
        rx = g.get("pcie_rx_mb")
        t.add_row(Text.assemble((f"{g.get('index')} ", f"bold {INK}"), (name, MUTED)),
                  Text.assemble(bar((util or 0) / 100, 10), (f" {fmt(util):>3}%", INK)),
                  Text.assemble((gb(g.get("mem_used")), INK), (f" / {gb(g.get('mem_total'), 0)} GB", MUTED)),
                  Text.assemble((fmt(g.get("power")), INK), (f" / {fmt(g.get('power_limit'))} W", MUTED)),
                  Text(f"{fmt(temp)} °C", DANGER if (temp or 0) >= 87 else WARN if (temp or 0) >= 80 else INK),
                  Text.assemble((f"Gen{gen}" if gen else "–", INK),
                                (f" x{g.get('pcie_width')}" if g.get("pcie_width") else "", MUTED),
                                (f" · {fmt(rx, 1 if rx < 10 else 0)} MB/s" if rx is not None else "", MUTED)))
    if not cards:
        t.add_row(Text("no GPU readings (nvidia-smi / NVML did not answer)", MUTED), "", "", "", "", "")
        return t
    def agg(key, how):                                      # the web "All" row: what the GPU tiles used to carry
        v = [g.get(key) for g in cards if g.get(key) is not None]
        if not v:
            return None
        return sum(v) / len(v) if how == "avg" else max(v) if how == "max" else sum(v)
    util = hw.get("gpu_util") if hw.get("gpu_util") is not None else agg("util", "avg")
    temp = hw.get("gpu_temp") if hw.get("gpu_temp") is not None else agg("temp", "max")
    pw, plim = (hw.get("gpu_power"), hw.get("gpu_power_limit"))
    pw = pw if pw is not None else agg("power", "sum")
    plim = plim if plim is not None else agg("power_limit", "sum")
    rx = hw.get("gpu_pcie_rx_mb") if hw.get("gpu_pcie_rx_mb") is not None else agg("pcie_rx_mb", "sum")
    gen = hw.get("gpu_pcie_gen_max") or hw.get("gpu_pcie_gen")
    t.add_row(Text("All", f"bold {INK}"),
              Text.assemble(bar((util or 0) / 100, 10), (f" {fmt(util):>3}%", INK), (" mean", MUTED)),
              Text.assemble((gb(hw.get("gpu_mem_used")), INK), (f" / {gb(hw.get('gpu_mem_total'), 0)} GB", MUTED)),
              Text.assemble((fmt(pw), INK), (f" / {fmt(plim)} W", MUTED)),
              Text(f"{fmt(temp)} °C", DANGER if (temp or 0) >= 87 else WARN if (temp or 0) >= 80 else INK),
              Text.assemble((f"Gen{gen}" if gen else "–", INK),
                            (f" · {fmt(rx, 1 if rx and rx < 10 else 0)} MB/s" if rx is not None else "", MUTED)))
    return t


def hardware(m: dict, width: int) -> Table:
    """The System strip: the GPUs together (load, memory, the hottest, power, PCIe), then the CPU, RAM and disk -
    each with its last minute. The web Monitor dropped the VRAM and temperature tiles here (the GPU table carries
    them per card and in its totals row); this screen keeps all eight, so nothing it showed before is lost."""
    hw, st, h, eng = (m.get(k) or {} for k in ("hardware", "hardware_static", "history", "engine"))

    def rate(mb):
        return "–" if mb is None else f"{mb / 1024:.1f} GB/s" if mb >= 1000 else f"{mb:,.{1 if mb < 10 else 0}f} MB/s"
    n = len(hw.get("gpus") or [])
    tiles = [("GPU load", fmt(hw.get("gpu_util")), "%", f"mean of {n} cards" if n > 1 else "", h.get("gpu_util"), 100),
             ("VRAM", gb(hw.get("gpu_mem_used")), f"/ {gb(hw.get('gpu_mem_total'), 0)} GB",
              f"{fmt(eng.get('expert_slots'))} experts cached" if eng.get("expert_slots") else "",
              h.get("gpu_mem_used"), hw.get("gpu_mem_total")),
             ("Temperature", fmt(hw.get("gpu_temp")), "°C", "the hottest card" if n > 1 else "", h.get("gpu_temp"), 90),
             ("Power", fmt(hw.get("gpu_power")), "W", f"of {fmt(hw.get('gpu_power_limit'))} W" if
              hw.get("gpu_power_limit") else "", h.get("gpu_power"), hw.get("gpu_power_limit")),
             ("PCIe", f"Gen{hw.get('gpu_pcie_gen_max') or hw.get('gpu_pcie_gen') or '?'}",
              f"x{hw.get('gpu_pcie_width')}" if hw.get("gpu_pcie_width") else "",
              f"to GPU {rate(hw.get('gpu_pcie_rx_mb'))}", h.get("gpu_pcie_rx_mb"), None),
             ("CPU", fmt(hw.get("cpu")), "%", f"{st.get('cores')} cores · {st.get('threads')} threads"
              if st.get("threads") else "", h.get("cpu"), 100),
             ("RAM", gb(hw.get("ram_used")), f"/ {gb(hw.get('ram_total'), 0)} GB",
              f"{fmt(eng.get('ram_gb'), 1)} GB pinned for experts" if eng.get("ram_gb") else "", h.get("ram_used"),
              hw.get("ram_total")),
             ("Disk read", rate(hw.get("disk_read_mb")), "", f"write {fmt(hw.get('disk_write_mb'), 1)} MB/s"
              if hw.get("disk_write_mb") is not None else "", h.get("disk_read_mb"), None)]
    per_row = 4 if width >= 96 else 2
    cell = max(10, width // per_row - 3)
    grid = Table.grid(expand=True, padding=(0, 3))
    for _ in range(per_row):
        grid.add_column(ratio=1)
    cells = [Text("\n").join([Text(k, MUTED), label("", v, u)[2:], Text(clip(sub or " ", cell), FAINT),
                              spark(hist, cell, top)]) for k, v, u, sub, hist, top in tiles]
    for i in range(0, len(cells), per_row):
        grid.add_row(*cells[i:i + per_row])
        if i + per_row < len(cells):
            grid.add_row(*([Text("")] * per_row))
    return grid


def requests(m: dict, width: int, rows: int = 8):
    """The last requests, the newest first (the web Requests table: Prio | Time | Status | API | Prompt | Reused |
    Prefill | Output | Decode | VRAM hit | Took), and the totals strip since the start."""
    reqs, t = m.get("requests") or [], m.get("totals") or {}
    if not reqs:
        return Text("No requests yet: they show here as the dashboard's chat and the API send them.", MUTED)
    table = Table(box=None, expand=True, padding=(0, 1), header_style=f"bold {MUTED}", pad_edge=False)
    wide = width >= 90
    for col in ("P", "Time", "Status", *(("API",) if wide else ()), "Prompt", "Reused",
                *(("Prefill",) if wide else ()), "Output", "Decode", "VRAM hit", "Took"):
        table.add_column(col, justify="left" if col in ("Time", "Status", "API") else "right", no_wrap=True)
    for r in reqs[:rows]:
        status, tone = FINISH.get(r.get("finish"), (r.get("finish") or "–", INK))
        pre, hit, pr = prefill_rate(r), r.get("hit_rate"), r.get("priority")
        reused = (f"{100 * r['reused'] / r['prompt_tokens']:.1f}%"
                  if r.get("reused") is not None and r.get("prompt_tokens") else "–")
        table.add_row(Text(prio_tag(pr), prio_role(pr)),
                      Text(datetime.fromtimestamp(r.get("time") or 0).strftime("%H:%M:%S"), MUTED),
                      Text(status, tone),
                      *((Text(API.get(r.get("api"), r.get("api") or ""), MUTED),) if wide else ()),
                      fmt(r.get("prompt_tokens")), reused,
                      *((fmt(pre),) if wide else ()),
                      fmt(r.get("output_tokens")), Text(fmt(r.get("decode_tok_s"), 1), f"bold {INK}"),
                      "–" if hit is None else f"{100 * hit:.1f}%", dur(r.get("duration_s")))
    out = [table]
    if t.get("requests"):
        out.append(totals_strip(m))
    return Group(*out)


def totals_strip(m: dict) -> Text:
    """The Requests footer (the web totalsStrip): "Since Sat 15:31 · Read 798k at 241 tok/s · Reused 115M ·
    Written 441k at 51.0 tok/s" - and the loop guard's count when it saw anything."""
    t, lg = m.get("totals") or {}, m.get("loop_guard") or {}
    read = (t.get("prompt_tokens") or 0) - (t.get("reused") or 0)
    read_s = t.get("read_s") if t.get("read_s") is not None else (t.get("prompt_ms") or 0) / 1000
    write_s = t.get("decode_s") if t.get("decode_s") is not None else (t.get("decode_ms") or 0) / 1000
    since = datetime.fromtimestamp(t.get("since") or 0).strftime("%a %H:%M")
    parts = [Text("Since ", MUTED), Text(since, INK), Text(" · Read ", MUTED), Text(compact(read), INK)]
    if read_s > 0 and read > 0:
        parts += [Text(" at ", MUTED), Text(fmt(read / read_s), INK), Text(" tok/s", MUTED)]
    parts += [Text(" · Reused ", MUTED), Text(compact(t.get("reused")), INK),
              Text(" · Written ", MUTED), Text(compact(t.get("output_tokens")), INK)]
    if write_s > 0 and t.get("output_tokens"):
        parts += [Text(" at ", MUTED), Text(fmt(t["output_tokens"] / write_s, 1), INK), Text(" tok/s", MUTED)]
    if lg.get("tool_repeats"):
        parts += [Text(" · Loop guard ", MUTED), Text(fmt(lg["tool_repeats"]), INK),
                  Text(" repeated tool call" + ("" if lg["tool_repeats"] == 1 else "s"), MUTED)]
    elif lg.get("detected"):
        parts += [Text(" · Loop guard ", MUTED), Text(fmt(lg["detected"]), INK), Text(" loops seen", MUTED)]
    return Text.assemble(*parts)


def banners(m: dict, fails: int) -> Text:
    """What the Monitor puts above everything: a reload, a hot GPU, a server that stopped answering."""
    out = []
    rl = m.get("reload") or {}
    if rl.get("state") in ("waiting", "running"):
        out.append((f"Reloading the model with a {ctxfmt(rl.get('to'))} context: requests wait until it is back.",
                    INFO_TEXT))
    for g in (m.get("hardware") or {}).get("gpus") or []:
        if (g.get("temp") or 0) >= 87:
            out.append((f"GPU {g.get('index')} is at {fmt(g['temp'])} °C: it may slow itself down to cool off.", WARN))
    if fails >= 3:
        out.append(("The server does not answer: these numbers are from before.", DANGER))
    return Text("\n").join(Text.assemble(("! ", f"bold {tone}"), (msg, tone)) for msg, tone in out)


def loading(w: LoadWatch, width: int):
    """The box while the model loads: the share in big, what the engine does now, the time, and each GPU's part."""
    frac, took = w.fraction(), time.monotonic() - w.t0
    n, parts = len(w.gpus), w.parts

    def gpu(k):
        return f"GPU {w.gpus[k]}" if k < n else f"part {k + 1}"
    now = [k for k in sorted(parts) if parts[k][0] < parts[k][1]]   # (the GPU warming now; before it starts: the next)
    if w.path is None:                                   # (the attached viewer: no engine log, only the server)
        what = "waiting for the server - the model may still be loading"
    elif not parts:
        what = "reading the model's weights"
    elif len(parts) >= n and not now:
        what = "the engine's last checks - almost ready"
    else:
        k = now[-1] if now else max(parts) + 1
        what = f"warming the experts on {gpu(k)}" + (f" (part {k + 1} of {n})" if n > 1 else "")
    left = f" · about {clock(took * (1 - frac) / frac)} left" if frac and 0.03 < frac < 1 and took > 10 else ""
    warm, (total, known) = sum(done for done, _ in parts.values()), w.total()
    of = f"{fmt(total, 1)}" if known else f"about {fmt(total)}"
    side = [Text(f"{fmt(warm, 1)} of {of} GB of experts warm" if total else "Starting the engine",
                 f"bold {INK}"), Text(what[:1].upper() + what[1:], INK_SOFT),
            Text(f"{clock(took)} so far{left}", MUTED), Text("")]
    if frac is None:                                    # (no engine log: the time only)
        return Group(*side[:3])
    lines = [Text.assemble(gradient(row, "bold"), "    ", s) for row, s in zip(big(f"{round(frac * 100)}%"), side)]
    rows = Table.grid(padding=(0, 2))
    for k in range(max(n, len(parts))):
        done, whole = parts.get(k, (0.0, 0.0))
        state = Text("waiting", FAINT) if k not in parts else \
            Text.assemble(("✓ ", OK), (f"{fmt(whole, 1)} GB", INK)) if done >= whole else \
            Text(f"{fmt(done, 1)} of {fmt(whole, 1)} GB", INK)
        rows.add_row(Text(gpu(k), INK if k in parts else MUTED), bar(done / whole if whole else 0.0, 24), state)
    return Group(*lines, Text(""), bar(frac, width), Text(""), rows, Text(""),
                 Text("The engine reads the experts into RAM and VRAM: the PC can be slow until the model is ready.",
                      f"italic {MUTED}"))


class Dashboard(VerticalScroll):
    """The boxes above, filled from GET /metrics once a second while they show."""

    SCOPED_CSS = False                                  # (.narrow is the screen's: the top boxes stack on 80 columns)
    DEFAULT_CSS = """
    Dashboard { height: 1fr; scrollbar-size-vertical: 1; scrollbar-color: $maya-edge;
                scrollbar-background: $background; }
    Dashboard Static { height: auto; }
    #dash-banner { margin-bottom: 1; }
    #dash-load { width: 90; max-width: 100%; border: solid $maya-line; padding: 1 2; margin-bottom: 1;
                 border-title-align: center; }
    #dash-card { width: 76; max-width: 100%; height: auto; border: solid $maya-line; padding: 0 1; margin-bottom: 1; }
    #dash-row, #dash-row2 { height: auto; }
    #dash-speed, #dash-now, #dash-convs, #dash-context, #dash-tiers, #dash-gpus, #dash-hw, #dash-reqs {
                 border: solid $maya-line; padding: 0 1; margin-bottom: 1; border-title-align: center;
                 border-subtitle-align: right; }
    #dash-speed, #dash-now, #dash-context, #dash-tiers { width: 1fr; }
    #dash-speed, #dash-context { margin-right: 1; }
    .narrow #dash-row, .narrow #dash-row2 { layout: vertical; }
    .narrow #dash-speed, .narrow #dash-context { margin-right: 0; }
    """

    def compose(self) -> ComposeResult:
        yield Static(id="dash-banner")
        with Center():
            yield Card(id="dash-card")
        with Center():
            yield Static(id="dash-load")
        with Horizontal(id="dash-row"):                  # the numbers and NOW, as the web mon__top
            yield Static(id="dash-speed")
            yield Static(id="dash-now")
        yield Static(id="dash-convs")                    # the conversations: one row per conversation
        with Horizontal(id="dash-row2"):                 # context and experts, as the web row2
            yield Static(id="dash-context")
            yield Static(id="dash-tiers")
        yield Static(id="dash-gpus")
        yield Static(id="dash-hw")
        yield Static(id="dash-reqs")

    def on_mount(self) -> None:
        self.metrics, self.fails, self.drawn, self.load = None, 0, None, LoadWatch(None, [])
        self.noted = None                               # the banner's notes as drawn
        self.shapes, self.puts = {}, {}                 # each box's shape as drawn (put), and how often it was drawn
        for box, name in (("load", "Loading the model"), ("speed", "Throughput"), ("now", "Now"),
                          ("convs", "Conversations"), ("context", "Context"), ("tiers", "Experts"),
                          ("gpus", "GPUs"), ("hw", "System"), ("reqs", "Recent requests")):
            self.query_one(f"#dash-{box}").border_title = title(name)
        self.query_one("#dash-banner").display = False
        self.set_interval(1.0, self.draw)

    def follow(self, url: str, key: str = "", log=None, gpus=(), vram=None) -> None:
        """GET /metrics once a second from now on, in a thread: the screen never waits for the server.  log, gpus, vram:
        the engine log, the start's GPUs and their VRAM, for the loading box (LoadWatch)."""
        self.load = LoadWatch(log, gpus, vram)

        def poll():
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
            while True:
                try:
                    with urllib.request.urlopen(req, timeout=3) as r:
                        self.metrics, self.fails = json.loads(r.read()), 0
                except (OSError, ValueError):
                    self.fails += 1
                time.sleep(1)
        threading.Thread(target=poll, name="dashboard", daemon=True).start()

    def draw(self) -> None:
        if not self.display:
            return
        starting = (getattr(self.app, "serving", None) or {}).get("state") != "ready"   # (no numbers before it is)
        for box in ("#dash-row", "#dash-convs", "#dash-row2", "#dash-gpus", "#dash-hw", "#dash-reqs"):
            self.query_one(box).display = not starting
        self.query_one("#dash-load").display = starting
        if starting:
            self.load.read()
            self.query_one("#dash-banner").display = False
            width = min(84, self.size.width - 12)
            self.query_one("#dash-load", Static).update(loading(self.load, width))
            return
        m = self.metrics
        if m is None or (m is self.drawn and self.fails < 3):
            return
        self.drawn = m
        try:
            self.fill(m)
        except Exception as e:                         # noqa: BLE001 - numbers it cannot show never stop the screen
            self.noted = None
            self.query_one("#dash-banner", Static).update(Text(f"! the dashboard could not show these numbers ({e})",
                                                               DANGER))
            self.query_one("#dash-banner").display = True

    def fill(self, m: dict) -> None:
        half = (self.size.width - 1) // (1 if self.screen.has_class("narrow") else 2) - 4
        full = self.size.width - 5
        note = banners(m, self.fails)
        if note != self.noted:                          # (the same notes, or none, every second: nothing to lay out)
            self.noted = note
            self.query_one("#dash-banner", Static).update(note)
            self.query_one("#dash-banner").display = bool(note.plain)
        self.put("#dash-speed", speed(m, half))
        self.put("#dash-now", now(m, half))
        slots = ((m.get("context") or {}).get("capacity") or {}).get("slots")
        self.query_one("#dash-now").border_subtitle = Text(f"{fmt(slots)} slots" if slots else "", f"italic {FAINT}")
        self.put("#dash-convs", convs(m, full))
        allc = (m.get("live") or {}).get("conversations") or []
        n_run = sum(1 for c in allc if c.get("turn"))
        self.query_one("#dash-convs").border_subtitle = Text(
            f"{fmt(n_run) if n_run else 'none'} active · {fmt(len(allc))} in slots or parked" if allc else "",
            f"italic {FAINT}")
        self.put("#dash-context", ctx(m, half))
        self.put("#dash-tiers", tiers(m, half))
        self.query_one("#dash-tiers").border_subtitle = tiers_sub(m)
        gpu_count = len((m.get("hardware") or {}).get("gpus") or [])
        self.query_one("#dash-gpus").border_subtitle = Text(f"{gpu_count} cards" if gpu_count > 1 else "",
                                                            f"italic {FAINT}")
        self.put("#dash-gpus", gpus(m))
        self.put("#dash-hw", hardware(m, full))
        self.put("#dash-reqs", requests(m, full))

    def put(self, box: str, content) -> None:
        """A box's new numbers.  The screen is laid out again only when the box's shape changed (the lines of its text,
        the rows of its table, its width): a new reading of the same boxes - once a second, all day - only draws them,
        and the layout of the whole screen was most of an idle dashboard's CPU.  Every tenth reading is laid out all
        the same, so a line that wrapped differently never stays wrong for long."""
        w = self.query_one(box, Static)
        key = (shape(content), w.content_size.width)
        n = self.puts.get(box, 0) + 1
        self.puts[box] = n
        same = key[0] is not None and self.shapes.get(box) == key and n % 10 != 0
        self.shapes[box] = key
        w.update(content, layout=not same)


class MonitorApp(App):
    """`./saguaro.sh monitor`: the Dashboard above as an app of its own, attached to a running server - the same
    look as Saguaro's screen and the same one-second poll of its GET /metrics (the model is never woken: both
    /health and /metrics answer from the server's bookkeeping).  The loading box shows while the attached server
    still has no numbers; q quits."""

    CSS = """
    Screen { background: $background; }
    #frame { height: 1fr; border: solid $maya-edge; border-title-align: center; border-subtitle-align: center;
             padding: 0 1; }
    """
    BINDINGS = [Binding("q", "quit", show=False), Binding("ctrl+c", "quit", show=False, priority=True)]
    ENABLE_COMMAND_PALETTE = False
    TITLE = "saguaro-monitor"

    def __init__(self, base: str, key: str = "", interval: float = 1.0):
        super().__init__()
        self.base, self.key = base.rstrip("/"), key
        self.interval = max(0.2, interval)
        self.serving = {"state": "Loading the model", "since": time.monotonic(), "speed": None, "model": "",
                        "name": None, "quant": None, "context": None, "dashboard": self.base + "/",
                        "api": self.base + "/v1"}

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **SCREEN_VARS}

    def compose(self) -> ComposeResult:
        with Vertical(id="frame"):
            yield Dashboard(id="dash")

    def on_mount(self) -> None:
        self.register_theme(THEME)
        self.theme = "desert"
        frame = self.query_one("#frame")
        frame.border_title = Text.assemble(("│", EDGE), ("saguaro-monitor", f"bold {INK}"),
                                           ("│", EDGE))
        frame.border_subtitle = hints(("q", "Quit"), ("↑↓", "Scroll"))
        self.query_one(Dashboard).follow(self.base + "/metrics", self.key)
        self.set_interval(self.interval, self.tick)

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(event.size.width < 100, "narrow")

    def tick(self) -> None:
        """The card above the boxes, from the newest reading: the model, the dashboard and API URLs, the state -
        the same card the foreground screen draws (setup_look.serving_card)."""
        m = self.query_one(Dashboard).metrics
        s = self.serving
        if m is not None:
            eng = m.get("engine") or {}
            last = (m.get("requests") or [None])[0]
            s.update(model=eng.get("model") or s["model"], name=eng.get("model_name_pretty") or s.get("name"),
                     quant=eng.get("model_quant") or s.get("quant"),
                     context=eng.get("max_context") or s.get("context"),
                     state="ready", speed=(f"{last['output_tokens']} tokens at {last['decode_tok_s']} tok/s"
                                           if last and last.get("output_tokens") and last.get("decode_tok_s")
                                           else s["speed"]))
        self.query_one("#dash-card", Card).show(serving_card(s, "●"))
