"""tools/saguaro_top/view.py - the frame: the Monitor's figures in a terminal grid (CLI1 step 4).

The field choices and the layout discipline follow ref/PROPOSAL.md / ref/ADDENDUM.md: every live
number sits in a fixed-width slot, one unit and one precision per slot (MB/s 0 dp with thousands
separators, GB 1 dp, percentages fixed, durations m:ss / h:mm:ss), '-' in the same slot when a
value does not apply, rows never appear or disappear on state changes, status colour only in the
badge, temperatures at 80 C and up in danger red, and no sentences - labels are short and static.
Colours come from one palette (render.py) and graphs from graphs.py, so the frame looks right from
truecolor braille down to a plain VT100 in ASCII.
"""
from __future__ import annotations

from . import graphs
from .render import Renderer

PRIO = {"high": ("H", "accent"), "normal": ("N", "ink_soft"), "low": ("L", "ink_muted")}


# ---- formatters: one unit, one precision, fixed slots (PROPOSAL.md #2-3) -------------------------

def compact(n) -> str:
    """Token counts at 3 significant figures: 334k, 1.62M."""
    if n is None:
        return "-"
    n = float(n)
    for scale, unit in ((1e6, "M"), (1e3, "k")):
        if abs(n) >= scale:
            v = n / scale
            s = f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")
            return s + unit
    return f"{n:.0f}"


def mbps(v) -> str:
    """Always MB/s, 0 decimals, thousands separators."""
    return "-" if v is None else f"{v:,.0f}"


def gb(b, digits: int = 1) -> str:
    return "-" if b is None else f"{b / 2**30:.{digits}f}"


def pct(frac, digits: int = 1) -> str:
    return "-" if frac is None else f"{100.0 * frac:.{digits}f}"


def num(v, digits: int = 1) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def clock(s) -> str:
    """Durations as m:ss, or h:mm:ss past an hour."""
    if s is None:
        return "-"
    s = int(round(s))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def ago(s) -> str:
    """Ages compact: 45s, 2m, 1h 34m."""
    if s is None:
        return "-"
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    return f"{s // 3600}h {(s % 3600) // 60}m"


def _txt(rend: Renderer, s: str, role: str | None = None, bold: bool = False) -> str:
    return rend.text(s, role, bold)


def _lbl(rend: Renderer, s: str) -> str:
    return rend.text(s, "ink_muted")


# ---- the frame -----------------------------------------------------------------------------------

def build(metrics: dict | None, health: dict | None, rend: Renderer, graph: str,
          width: int, height: int, error: str | None = None) -> list[str]:
    """Up to `height` styled lines for a `width`-column terminal.  metrics None (or `error` set)
    keeps the header and shows the disconnect in place: the layout does not move."""
    uni = graph != "ascii"                                  # braille/blocks came from UTF-8 stdout
    m = metrics or {}
    eng = m.get("engine") or {}
    live = m.get("live") or {}
    tiers = m.get("tiers") or {}
    now = tiers.get("now") or {}
    hist = m.get("history") or {}
    hard = m.get("hardware") or {}
    static = m.get("hardware_static") or {}
    ctx = m.get("context") or {}
    totals = m.get("totals") or {}
    gone = error is not None

    lines: list[tuple[str, str]] = []        # (kind, text); kind picks what to drop when short

    # header: name · version · model · quant · 4 x Tesla T4 · PCIe - all static, one place only
    sv = (health or {}).get("version") or eng.get("saguaro_version") or "-"
    model = eng.get("model_name_pretty") or (health or {}).get("model_name_pretty") or "-"
    quant = eng.get("model_quant") or (health or {}).get("model_quant") or ""
    parts = _gpu_names(static.get("gpu_name"), static.get("gpu_count"))
    pcie = ""
    if static:
        g, w_ = hard.get("gpu_pcie_gen"), hard.get("gpu_pcie_width")
        if g and w_:
            pcie = f"PCIe Gen{g} x{w_}"
    head = _txt(rend, "saguaro-top", "accent", True) + " " + _lbl(rend, f"Saguaro {sv}")
    model_line = " \u00b7 ".join(p for p in (model, quant, parts, pcie) if p and p != "-")
    state = _pill(rend, live, gone, error)
    lines.append(("head", _fit(head, max(width - len(state) - 1, 1)) + " " + state))
    lines.append(("head", _lbl(rend, model_line)))

    # throughput: two hero numbers, units in the labels, one fixed sub-line each, then the chart
    dec = live.get("tok_s") if not gone else live.get("tok_s")
    pf = live.get("prefill_tok_s") or 0.0
    peak_d = (totals.get("peak_decode_engine") or {}).get("tok_s")
    mean = hard.get("tok_s_mean")
    peak_p = (totals.get("peak_prefill_engine") or {}).get("tok_s")
    cols = max(width - 2, 20)
    half = max(cols // 2, 10)
    lines.append(("keep", _lbl(rend, f"{'DECODE \u00b7 TOK/S':<{half}}PREFILL \u00b7 TOK/S")))
    lines.append(("keep", " " + _txt(rend, num(dec, 1).ljust(half - 1), "accent", True)
                  + _txt(rend, num(pf, 1).ljust(7), "info", True)))
    chats_n = live.get("writing") or live.get("active") or 0
    sub_d = f"{chats_n} chats \u00b7 peak {num(peak_d, 1)} \u00b7 all chats {num(mean, 1)}"
    sub_p = f"last {num(live.get('prefill_tok_s_mean'), 1)} \u00b7 peak {compact(peak_p)}"
    lines.append(("keep", " " + _lbl(rend, f"{sub_d:<{half}}{sub_p}")))
    chart = graphs.spark((tiers.get("history") or {}).get("tok_s") or hist.get("tok_s") or [],
                         cols, graph)
    lines.append(("keep", " " + _txt(rend, chart, "accent")))

    # KPI strip: four fixed label/value pairs
    drafter = (eng.get("drafting") or "mtp").upper()
    kpi = (f"{_lbl(rend, 'Time/token')} {num(now.get('ms_tok'), 1):>5} ms   "
           f"{_lbl(rend, 'VRAM hit')} {pct(now.get('vram_hit')):>5}%   "
           f"{_lbl(rend, drafter + ' kept')} {int(now.get('draft_acc') or 0):>3}/{int(now.get('draft_off') or 0):<3}  "
           f"{_lbl(rend, 'Requests')} {totals.get('requests', 0):>5}")
    lines.append(("keep", kpi))

    # now: counters in fixed slots; the rows under them only cost screen height
    w_r, w_q = live.get("reading_n") or 0, live.get("queued") or 0
    lines.append(("keep", f"{_lbl(rend, 'Writing')} {_txt(rend, f'{chats_n:>3}', 'ink', bool(chats_n))}"
                  f"  {_lbl(rend, 'Reading')} {_txt(rend, f'{w_r:>3}', 'ink', bool(w_r))}"
                  f"  {_lbl(rend, 'Queued')} {_txt(rend, f'{w_q:>3}', 'ink', bool(w_q))}"))
    for c in (live.get("chats") or [])[:4]:
        badge = _state_badge(rend, c.get("state"))
        pr = PRIO.get(c.get("priority") or "normal", PRIO["normal"])
        row = (f" {badge} {rend.text(pr[0], pr[1])} #{c.get('conv', 0):<4}"
               f"{(c.get('label') or '')[:6]:<6} "
               + f"{_txt(rend, num(c.get('tok_s'), 1), 'accent'):>5}"
               + _lbl(rend, " tok/s ")
               + f"{compact(c.get('generated')):>5}/{compact(c.get('max_tokens')):<5}"
               + _lbl(rend, "  ") + clock(c.get("elapsed_s")))
        lines.append(("chat", row))

    # context: headline, fixed pct slot, one segmented bar (bar carries the proportion)
    cap = ((ctx.get("capacity") or {}).get("tokens")) or 0
    used = (ctx.get("used") or {}).get("tokens")
    lines.append(("keep", f"{_lbl(rend, 'Context ')}{compact(used):>6} / {compact(cap):<6} tok"
                  f"  {pct((used or 0) / cap, 1) if cap else '-':>5}%  "
                  + graphs.bar(used, 0, cap or 1, min(max(cols - 34, 10), 40), graph)))
    parked = ctx.get("parked") or {}
    if parked.get("bytes"):
        lines.append(("sys", _lbl(rend, f"          parked {gb(parked.get('bytes'))} GB"
                      f" \u00b7 {parked.get('conversations', 0)} conversations")))

    # GPU rows: one header, numbers only, '-' for what the card cannot report (ADDENDUM #8)
    gpus = hard.get("gpus") or []
    deg = "\u00b0C" if uni else "C"
    lines.append(("keep", _lbl(rend, f"GPU   {'MEMORY':<11}{'USED GB':>8}  {'LOAD':>4}  "
                                     f"{'POWER W':>9}  {'TEMP':>5}  {'PCIe MB/s':>9}")))
    for gpu, sm in _zip_gpu_map(gpus, m.get("slot_memory") or []):
        i = gpu.get("index", 0)
        tot, mu = gpu.get("mem_total"), gpu.get("mem_used")
        frac = (mu / tot) if (mu is not None and tot) else None
        util, temp = gpu.get("util"), gpu.get("temp")
        pw, lim = gpu.get("power"), gpu.get("power_limit")
        rx = gpu.get("pcie_rx_mb")
        temp_s = "-" if temp is None else f"{temp}{deg}"
        temp_role = "danger" if (temp is not None and temp >= 80) else "ink"
        lines.append(("keep",
                      f"{_txt(rend, f'GPU {i:<2}', 'ink_soft')}  "
                      + graphs.bar(frac, 0.0, 1.0, 11, graph)
                      + f" {('-' if mu is None else gb(mu, 1)):>7}  "
                      + _txt(rend, f"{('-' if util is None else f'{util:>3}%'):>4}", "ink")
                      + f"  {num(pw, 0) if pw is not None else '-':>4}/{num(lim, 0) if lim else '-':<4}"
                      f"  {_txt(rend, f'{temp_s:>5}', temp_role)}"
                      f"  {mbps(rx):>9}"))
    if gpus:
        lines.append(("keep", _lbl(rend, f"{'All':<6}  {'':<11}")
                      + f"{gb(hard.get('gpu_mem_used')):>7}  "
                      + f"{num(hard.get('gpu_util'), 0):>4}%  "
                      + f"{num(hard.get('gpu_power'), 0):>4}/{num(hard.get('gpu_power_limit'), 0):<4}"
                      + f"  {(str(hard.get('gpu_temp')) + deg if hard.get('gpu_temp') else '-'):>5}"
                      + f"  {mbps(hard.get('gpu_pcie_rx_mb')):>9}"))

    # system: one quiet line per row of figures
    lines.append(("sys", f"{_lbl(rend, 'CPU')} {num(hard.get('cpu'), 0):>4}%  "
                  f"{_lbl(rend, 'RAM')} {gb(hard.get('ram_used')):>7}/{gb(hard.get('ram_total'), 0):<7} GB  "
                  f"{_txt(rend, _lbl(rend, 'Disk r'), 'warn')} {mbps(hard.get('disk_read_mb')):>7} MB/s  "
                  f"{_lbl(rend, 'GPU')} {num(hard.get('gpu_power'), 0):>4}/{num(hard.get('gpu_power_limit'), 0)} W"))

    # footer: totals strip, fixed pairs, loop-guard count only
    since = totals.get("since")
    since_s = "-"
    if since:
        import time as _t
        since_s = _t.strftime("%a %H:%M", _t.localtime(since))
    lines.append(("foot", _lbl(rend, f"Since {since_s} \u00b7 Read {compact(totals.get('prompt_tokens'))}"
                  f" \u00b7 Reused {compact(totals.get('reused'))} \u00b7 Written {compact(totals.get('output_tokens'))}"
                  f" \u00b7 Loop guard {(m.get('loop_guard') or {}).get('tool_repeats', 0)}")))

    # fill to height, drop the droppable kinds until it fits
    for _ in range(height + 8):
        if len(lines) <= height:
            break
        for kind in ("chat", "sys", "foot"):
            for i in range(len(lines) - 1, -1, -1):
                if lines[i][0] == kind:
                    del lines[i]
                    break
            else:
                continue
            break
    out = [t for _, t in lines]
    out += [""] * (height - len(out))
    return out[:height]


def _fit(s: str, n: int) -> str:
    from .render import visible_width
    return s if visible_width(s) <= n else s[:n]


def _gpu_names(name, count) -> str:
    if not name:
        return ""
    uniq = list(dict.fromkeys(p.strip() for p in name.split("+")))
    if len(uniq) == 1 and (count or 1) > 1:
        return f"{count} \u00d7 {uniq[0]}"
    return f"{count} \u00d7 " + ", ".join(uniq) if count else name


def _pill(rend: Renderer, live: dict, gone: bool, error: str | None) -> str:
    if gone:
        short = (error or "").split(": ", 1)[-1][:26]      # the reason, not the whole URL
        return _txt(rend, f"[ disconnected{' (' + short + ')' if short else ''} ]", "danger", True)
    nw, nr = live.get("writing") or 0, live.get("reading_n") or 0
    if nw:
        word, n, role = "Writing", nw, "accent"
    elif nr:
        word, n, role = "Reading", nr, "info"
    else:
        word, n, role = "Idle", 0, "ink_muted"
    pill = f"[ {word:<8}{' \u00b7 ' + str(n) + (' chats' if n != 1 else ' chat') if n else '':<9}]"
    return _txt(rend, pill, role, True)


def _state_badge(rend: Renderer, state: str | None) -> str:
    word = {"thinking": "thinking", "writing": "writing", "reading": "reading"}.get(state or "",
                                                                                   state or "idle")
    role = {"writing": "accent", "reading": "info"}.get(word, "ink_muted")
    return _txt(rend, f"{word:<8}", role)


def _zip_gpu_map(gpus, slot_memory):
    by_dev = {s.get("device"): s for s in slot_memory}
    return [(g, by_dev.get(g.get("index"))) for g in gpus]
