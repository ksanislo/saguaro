#!/usr/bin/env python3
"""tools/qfn/decode_branches.py - the decode window's independent branches' share of the step, from a run's own logs
(p9-branch-decode-measure: the ceiling step of plans/later/p9-parallel-branch-decode, ref/idea.md - PR #22's side
mixer general form: which of a decode window's ops are independent of each other, and how much of the step they are,
per window width, before any of them is moved to a parallel stream).

The four branches idea.md names, and where the engine times each (all lines the engine already prints; the per-window-
width stage split on the serve path is the one this plan added, behind SAGUARO_VERIFY_PROFILE like the rest):

  gate projections      the window profiler's "ab" (the GDN a/b gates), "z" (the GDN gate projection) and "gate"
                        (the QSA output gate) stage times - the "per window width" blocks and the ms/window lines
  attention indexer /   the "q8+kv-idx" (indexer key projection), "q+q-idx" (the query chain + indexer query),
  block scores          "scores+topk" (the block scores and the top-k) and "kv-resolve" stage times.  The "kv+idx
                        append" stage mixes the K/V append (main path) with the indexer's append and is printed
                        separately, never summed into a branch
  the MTP head          the drafter's own round time, outside the window: the decode-timing line's draft figure
                        (SAGUARO_DECODE_TIMING=1), the "mtp" line's ms/round (generate), the batch lines' drafts ms
  conversation-cache    the park/restore copies, outside the window: the "conversation cache: parked ... in X ms"
  copies                and "elastic idle: ... parked in X ms" lines (and their INFO sess_event=parked twins) for
                        the save, the PP line's stage_ms for the restore's K/V staging

    tools/qfn/decode_branches.py LOG [LOG ...] [--rows 1,2,4] [--json OUT]

LOG files are the engine's stderr log and (optionally) its stdout protocol log - the lines are told apart by their
text, so a merged 2>&1 capture works too.  Each file is reported on its own (no merging across files: a T4 pair run
and a P40 run are different configs).  Per window width the table gives the branches' ms and their share of the GPU
stage time, and - when the log carries a per-window wall time (SAGUARO_DECODE_TIMING's decode-timing line, or
SAGUARO_SPEC_T_CYCLE's "window cost (ms/round)") - their share of the whole step.  The MTP head and the
conversation-cache copies are per-round / per-event figures and are reported beside the table.  Pure stdlib, CPU
only, no engine run: point it at the logs the manager's runs wrote.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

GATE_STAGES = ("ab", "z", "gate")
INDEXER_STAGES = ("q8+kv-idx", "q+q-idx", "scores+topk", "kv-resolve")
MIXED_STAGE = "kv+idx append"

VALUE = re.compile(r"^\d+\.\d+$")

RE_BY_T_LINE = re.compile(r"^T(\d+) \(n=(\d+)\):(.*)$")
RE_TOTAL_SUFFIX = re.compile(r"\|\s*total\s+(\d+\.\d+)\s*ms.*$")
RE_BY_T_MARK = re.compile(r"(?:\|\s*)?(GDN|QSA)\s*\[")
RE_STAGE_MARK = re.compile(r"(?:\|\s*)?(GDN|QSA)\s+layers:")
RE_BY_ROWS = re.compile(r"saguaro batch: stage (\d+) by rows:(.*)$")
RE_BY_ROWS_ITEM = re.compile(r"(\d+)r:([0-9]+(?:\.[0-9]+)?)ms\(x(\d+)\)")
RE_DEC_TIMING = re.compile(
    r"saguaro decode timing: (\d+) windows, avg T (\d+\.\d+), (\d+\.\d+) tokens/window, (\d+\.\d+) ms/window = "
    r"verify (\d+\.\d+) \(GPU-reach wait (\d+\.\d+) \+ per-layer host (\d+\.\d+) \[plan (\d+\.\d+) actq (\d+\.\d+) "
    r"jobs (\d+\.\d+) CPU (\d+\.\d+)\] \+ stage (\d+\.\d+)\) \+ commit/emit (\d+\.\d+) \+ draft (\d+\.\d+)")
RE_MTP = re.compile(r"^(mtp|dmtp|dflash2)\s+(\d+\.\d+) ms/round drafting \((\d+) rounds\)")
RE_WINDOW_COST = re.compile(r"window cost \(ms/round\)(.*)$")
RE_WINDOW_COST_ITEM = re.compile(r"T(\d+):(\d+\.\d+)\(n=(\d+)\)")
RE_SPECULATION = re.compile(r"^speculation\s+(\d+) rounds of (\d+), drafts accepted (\d+) of (\d+) \((\d+\.\d+)\), "
                            r"(\d+\.\d+) tokens per round")
RE_PARK = re.compile(r"saguaro serve: conversation cache: (parked|skipped) (\d+) tokens in (\d+\.\d+) ms;")
RE_SESS_PARKED = re.compile(r"sess_event=parked sess_tokens=(\d+) sess_bytes=(\d+) sess_ms=(\d+)")
RE_ELASTIC_PARK = re.compile(r"elastic idle: slot \d+ idle \d+ s \([^)]*\): its (\d+) tokens parked in (\d+) ms")
RE_ELASTIC_GIVEBACK = re.compile(r"elastic idle: slot \d+ idle \d+ s \([^)]*\): its (\d+) tokens given back")
RE_PP = re.compile(r"^PP \d+ \d+ \d+(?:\.\d+)? \d+(?:\.\d+)? new_read=\d+ read_ms=(\d+(?:\.\d+)?) rid=\d+ "
                   r"stage_ms=(\d+(?:\.\d+)?)")
RE_BATCH_SUMMARY = re.compile(r"saguaro batch \(pipelined, (\d+) groups of (\d+)\): (\d+) group-steps, (\d+) rows in "
                              r"(\d+) ms = (\d+\.\d+) rows/s")
RE_BATCH_MTP = re.compile(r"MTP proposals accepted (\d+) of (\d+) \((\d+\.\d+)%\); (\d+) windows of (\d+\.\d+) rows "
                          r"avg, (\d+\.\d+) ms launch to picks, drafts (\d+\.\d+) ms after; (\d+\.\d+) tokens per window")
RE_BATCH_MS_WINDOW = re.compile(r"saguaro batch: ms/window: launch to picks (\d+\.\d+) \(.*?\), drafts (\d+\.\d+), "
                                r"to the next launch (\d+\.\d+)")


def _pairs(text: str) -> dict:
    """The " name value" pairs of one profile segment: a token matching a bare float is a value, the tokens since
    the previous value (joined, stripped) are its name.  The engine prints every stage as " %s %.2f/%.3f", so the
    walk is exact; tokens that are neither (brackets, separators) are skipped."""
    out = {}
    name = []
    for tok in text.split():
        if VALUE.match(tok):
            key = " ".join(name).strip()
            if key:
                out[key] = float(tok)
            name = []
        else:
            name.append(tok)
    return out


def _split_sections(text: str, mark_re) -> dict:
    """A profile body's " GDN[...] ... | QSA[...] ..." (or " GDN layers: ... | QSA layers: ...") into
    {kind: {stage: ms}}.  mark_re carries one capture group (the kind); re.split keeps it, so the parts alternate
    pre, kind, body, kind, body."""
    parts = re.split(mark_re, text)
    out = {}
    i = 1
    while i + 1 <= len(parts):
        if i >= len(parts):
            break
        kind = parts[i]
        body = parts[i + 1] if i + 1 < len(parts) else ""
        if kind in ("GDN", "QSA"):
            out[kind] = _pairs(body)
        i += 2
    return out


def _merge_stage(slot: dict, kind: str, stages: dict, weight: float) -> None:
    for stage, ms in stages.items():
        slot[kind].setdefault(stage, 0.0)
        slot[kind][stage] += ms * weight


def parse_text(text: str) -> dict:
    """Every line of one log this tool knows, as one dict (all lists, nothing computed)."""
    rec = {
        "by_t": {},          # rows -> {"n": windows, "total": sum ms*n, "GDN": {stage: sum ms*n}, "QSA": {...}}
        "stage_ms": {},      # "all" -> the same shape over the ms/window lines (every width mixed)
        "by_rows": {},       # stage k -> {rows: (sum ms*n, n)}
        "dec_timings": [],   # per decode-timing line: the figures the table can use
        "mtp": [],           # per mtp/dmtp/dflash2 line: (kind, ms_per_round, rounds)
        "window_cost": {},   # rows -> (ms, n)
        "speculation": None,
        "parks": [],         # per "conversation cache:" line: (tokens, ms, parked|skipped)
        "parks_sess": [],    # per INFO sess_event=parked line: the same event when only the stdout log is given
        "elastic_parks": [],  # per elastic-idle line: (tokens, ms)
        "elastic_givebacks": 0,
        "stage_ms_pp": [],   # per PP line: (read_ms, stage_ms)
        "batch_summary": None,
        "batch_mtp": None,
        "batch_ms_window": None,
        "headers": [],       # which report headers this log carries (for the JSON's record)
    }
    pending_by_t = False     # a "per window width" header was seen: the T lines that follow belong to it
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        m = RE_BY_T_LINE.match(line)
        if m and pending_by_t:
            rows, n, body = int(m.group(1)), int(m.group(2)), m.group(3)
            total_m = RE_TOTAL_SUFFIX.search(body)
            total = float(total_m.group(1)) if total_m else 0.0
            segments = _split_sections(body.split("| total")[0], RE_BY_T_MARK)
            slot = rec["by_t"].setdefault(rows, {"n": 0, "total": 0.0, "GDN": {}, "QSA": {}})
            slot["n"] += n
            slot["total"] += total * n
            for kind in ("GDN", "QSA"):
                _merge_stage(slot, kind, segments.get(kind, {}), n)
            continue
        if "per window width" in line:
            pending_by_t = True
            rec["headers"].append(line.strip())
            continue
        pending_by_t = False
        m = RE_BY_ROWS.search(line)
        if m:
            slot = rec["by_rows"].setdefault(int(m.group(1)), {})
            for rows, ms, n in RE_BY_ROWS_ITEM.findall(m.group(2)):
                r = int(rows)
                prev_ms, prev_n = slot.get(r, (0.0, 0))
                slot[r] = (prev_ms + float(ms) * int(n), prev_n + int(n))
            continue
        m = RE_DEC_TIMING.search(line)
        if m:
            g = m.groups()
            rec["dec_timings"].append({
                "windows": int(g[0]), "avg_T": float(g[1]), "tokens_per_window": float(g[2]),
                "ms_per_window": float(g[3]), "verify": float(g[4]), "wait": float(g[5]), "host": float(g[6]),
                "plan": float(g[7]), "actq": float(g[8]), "jobs": float(g[9]), "cpu": float(g[10]),
                "stage": float(g[11]), "commit": float(g[12]), "draft": float(g[13]),
            })
            continue
        m = RE_MTP.match(line)
        if m:
            rec["mtp"].append((m.group(1), float(m.group(2)), int(m.group(3))))
            continue
        m = RE_WINDOW_COST.search(line)
        if m:
            for rows, ms, n in RE_WINDOW_COST_ITEM.findall(m.group(1)):
                rec["window_cost"][int(rows)] = (float(ms), int(n))
            continue
        m = RE_SPECULATION.match(line)
        if m:
            rec["speculation"] = {"rounds": int(m.group(1)), "spec": int(m.group(2)), "accepted": int(m.group(3)),
                                  "offered": int(m.group(4)), "accept_rate": float(m.group(5)),
                                  "tokens_per_round": float(m.group(6))}
            continue
        m = RE_PARK.search(line)
        if m:
            rec["parks"].append((int(m.group(2)), float(m.group(3)), m.group(1)))
            continue
        m = RE_SESS_PARKED.search(line)
        if m:
            rec["parks_sess"].append((int(m.group(1)), float(m.group(3)), "parked"))
            continue
        m = RE_ELASTIC_PARK.search(line)
        if m:
            rec["elastic_parks"].append((int(m.group(1)), float(m.group(2))))
            continue
        if RE_ELASTIC_GIVEBACK.search(line):
            rec["elastic_givebacks"] += 1
            continue
        m = RE_PP.match(line)
        if m:
            rec["stage_ms_pp"].append((float(m.group(1)), float(m.group(2))))
            continue
        m = RE_BATCH_SUMMARY.search(line)
        if m:
            rec["batch_summary"] = {"groups": int(m.group(1)), "slots": int(m.group(2)), "steps": int(m.group(3)),
                                    "rows": int(m.group(4)), "wall_ms": float(m.group(5)), "rows_s": float(m.group(6))}
            continue
        m = RE_BATCH_MTP.search(line)
        if m:
            rec["batch_mtp"] = {"accepted": int(m.group(1)), "offered": int(m.group(2)), "rate": float(m.group(3)),
                                "windows": int(m.group(4)), "avg_rows": float(m.group(5)),
                                "launch_ms": float(m.group(6)), "draft_ms": float(m.group(7)),
                                "tokens_per_window": float(m.group(8))}
            continue
        m = RE_BATCH_MS_WINDOW.search(line)
        if m:
            rec["batch_ms_window"] = {"launch": float(m.group(1)), "draft": float(m.group(2)),
                                      "gap": float(m.group(3))}
            continue
        for marker in ("saguaro decode GPU stages", "saguaro batch GPU stages"):
            if marker in line and "per window width" not in line:
                rec["headers"].append(line.strip())
                body = line.split(":", 1)[1] if ":" in line else ""
                total_m = RE_TOTAL_SUFFIX.search(body)
                windows = 0
                wm = re.search(r"over (\d+) windows", body)
                if wm:
                    windows = int(wm.group(1))
                segments = _split_sections(body.split("| total")[0], RE_STAGE_MARK)
                slot = rec["stage_ms"].setdefault("all", {"n": 0, "total": 0.0, "GDN": {}, "QSA": {}})
                slot["n"] += windows
                if total_m:
                    slot["total"] += float(total_m.group(1)) * windows
                for kind in ("GDN", "QSA"):
                    _merge_stage(slot, kind, segments.get(kind, {}), windows)
                break
    return rec


def _pooled(slot: dict) -> dict:
    """One merged profile slot back into ms/window figures: every stage's sum-of-ms*n over the window count."""
    n = max(slot["n"], 1)
    out = {"windows": slot["n"], "total": slot["total"] / n, "GDN": {}, "QSA": {}}
    for kind in ("GDN", "QSA"):
        for stage, ms_n in slot[kind].items():
            out[kind][stage] = ms_n / n
    return out


def _sum_stages(pooled: dict, stages) -> float:
    return sum(pooled["GDN"].get(s, 0.0) + pooled["QSA"].get(s, 0.0) for s in stages)


def analyze(rec: dict, rows_asked) -> dict:
    """The table's figures: per asked window width the branches' ms and shares, the MTP head's and the
    conversation-cache copies' shares, and the notes on what the log did not carry."""
    notes = []
    out = {"rows": {}, "mtp": None, "conv_cache": None, "by_rows": rec["by_rows"], "notes": notes}

    per_t = {}
    have_by_t = bool(rec["by_t"])
    for rows in rows_asked:
        if rows in rec["by_t"]:
            per_t[rows] = _pooled(rec["by_t"][rows])
        elif not have_by_t and "all" in rec["stage_ms"]:
            per_t[rows] = _pooled(rec["stage_ms"]["all"])
        else:
            notes.append(f"T={rows}: no per-window-width windows in this log"
                         + ("" if have_by_t else " and no GPU stage profile at all")
                         + " (SAGUARO_VERIFY_PROFILE=1 prints it; the per-window-width lines come from the serve "
                           "decode-timing block - SAGUARO_DECODE_TIMING=1 - or a pipelined batch; several window "
                           "widths in one run fill every T)")
    if not have_by_t and "all" in rec["stage_ms"]:
        notes.append("the all-widths GPU stage line is shown for every T; its stages mix every window width the "
                     "run used")

    wall = {}
    if rec["dec_timings"]:
        d = rec["dec_timings"][-1]
        wall = {"ms_per_window": d["ms_per_window"], "draft": d["draft"], "source": "decode timing"}
    elif rec["batch_ms_window"]:
        b = rec["batch_ms_window"]
        total = b["launch"] + b["draft"] + b["gap"]
        if total > 0:
            wall = {"ms_per_window": total, "draft": b["draft"], "source": "batch ms/window"}
    wall_by_rows = {r: v[0] for r, v in rec["window_cost"].items()}

    for rows in rows_asked:
        if rows not in per_t:
            continue
        pooled = per_t[rows]
        gates = _sum_stages(pooled, GATE_STAGES)
        indexer = _sum_stages(pooled, INDEXER_STAGES)
        total = pooled["total"]
        wall_ms = wall_by_rows.get(rows, wall.get("ms_per_window"))
        out["rows"][rows] = {
            "windows": pooled["windows"], "total_ms": total,
            "gates_ms": gates, "indexer_ms": indexer, "indep_ms": gates + indexer,
            "gates_pct": 100.0 * gates / total if total > 0 else 0.0,
            "indexer_pct": 100.0 * indexer / total if total > 0 else 0.0,
            "indep_pct": 100.0 * (gates + indexer) / total if total > 0 else 0.0,
            "wall_ms": wall_ms,
            "gates_pct_step": 100.0 * gates / wall_ms if wall_ms else None,
            "indexer_pct_step": 100.0 * indexer / wall_ms if wall_ms else None,
            "indep_pct_step": 100.0 * (gates + indexer) / wall_ms if wall_ms else None,
            "ops": {s: pooled["GDN"].get(s, 0.0) + pooled["QSA"].get(s, 0.0)
                    for s in GATE_STAGES + INDEXER_STAGES + (MIXED_STAGE,)},
        }

    mtp = None
    if rec["dec_timings"]:
        d = rec["dec_timings"][-1]
        if d["ms_per_window"] > 0:
            mtp = {"ms_per_round": d["draft"], "source": "the decode-timing line's draft",
                   "pct_step": 100.0 * d["draft"] / d["ms_per_window"], "rounds": None}
    elif rec["mtp"]:
        kind, ms_round, rounds = rec["mtp"][-1]
        mtp = {"ms_per_round": ms_round, "source": f"the {kind} line", "rounds": rounds, "pct_step": None}
        for rows, (cost_ms, _n) in rec["window_cost"].items():
            if cost_ms > 0:
                mtp.setdefault("pct_by_rows", {})[rows] = 100.0 * ms_round / cost_ms
    elif rec["batch_mtp"]:
        b = rec["batch_mtp"]
        mtp = {"ms_per_round": b["draft_ms"], "source": "the batch MTP line (drafts ms after)", "rounds": b["windows"],
               "pct_step": 100.0 * b["draft_ms"] / b["launch_ms"] if b["launch_ms"] > 0 else None}
    out["mtp"] = mtp
    if mtp is None:
        notes.append("no MTP head figure in this log (SAGUARO_DECODE_TIMING=1 for the decode-timing line, or a run "
                     "with --mtp / --batch-mtp for the drafts lines)")

    cc = [p for p in rec["parks"] if p[2] != "skipped"]
    parks, park_source = cc, "the conversation cache lines"
    if not parks and rec["parks_sess"]:
        parks, park_source = rec["parks_sess"], "the INFO sess_event=parked lines"
    if not parks and rec["elastic_parks"]:
        parks, park_source = rec["elastic_parks"], "the elastic idle lines"
    conv = None
    decode_ms = None
    if rec["dec_timings"]:
        d = rec["dec_timings"][-1]
        decode_ms = d["ms_per_window"] * d["windows"]
    elif rec["batch_summary"]:
        decode_ms = rec["batch_summary"]["wall_ms"]
    if parks or rec["stage_ms_pp"]:
        conv = {"source": park_source if parks else None,
                "parks": len(parks), "park_ms": sum(p[1] for p in parks),
                "parked_tokens": sum(p[0] for p in parks),
                "park_ms_per_token": (sum(p[1] for p in parks) / sum(p[0] for p in parks))
                if any(p[0] for p in parks) else None,
                "restores": len(rec["stage_ms_pp"]),
                "restore_stage_ms": sum(s for _r, s in rec["stage_ms_pp"]),
                "decode_ms": decode_ms}
        if decode_ms and decode_ms > 0:
            conv["park_pct_step"] = 100.0 * conv["park_ms"] / decode_ms
            conv["restore_pct_step"] = 100.0 * conv["restore_stage_ms"] / decode_ms
        else:
            conv["park_pct_step"] = None
            conv["restore_pct_step"] = None
    out["conv_cache"] = conv
    if conv is None:
        notes.append("no conversation-cache copy figure in this log (the park lines come with a conversation that "
                     "leaves its slot; the PP line's stage_ms with a restored request)")
    if rec["elastic_givebacks"]:
        notes.append(f"{rec['elastic_givebacks']} elastic-idle give-back(s): slots given back with nothing copied "
                     f"(already saved) - no copies to count")
    if rec["speculation"]:
        out["speculation"] = rec["speculation"]
    out["headers"] = rec["headers"]
    return out


def _fmt(x, nd=2):
    return "     -  " if x is None else f"{x:.{nd}f}"


def render(path: str, res: dict) -> str:
    lines = [f"=== {path} ==="]
    rows = sorted(res["rows"])
    if rows:
        lines.append("")
        lines.append("per decode window (the run's own GPU stage profiler; gates = ab+z+gate, indexer = the four "
                     "indexer/block-score stages):")
        lines.append(f"{'rows':>4} {'wins':>7} {'GPU ms':>8} {'gates':>7} {'indexer':>8} {'indep':>7} "
                     f"{'gates%':>7} {'index%':>7} {'indep%':>7} {'wall ms':>8} {'indep%step':>10}")
        for r in rows:
            v = res["rows"][r]
            lines.append(f"{r:>4} {v['windows']:>7} {_fmt(v['total_ms']):>8} {_fmt(v['gates_ms']):>7} "
                         f"{_fmt(v['indexer_ms']):>8} {_fmt(v['indep_ms']):>7} {_fmt(v['gates_pct']):>7} "
                         f"{_fmt(v['indexer_pct']):>7} {_fmt(v['indep_pct']):>7} {_fmt(v['wall_ms']):>8} "
                         f"{_fmt(v['indep_pct_step']):>10}")
        ops = res["rows"][rows[0]]["ops"]
        lines.append("")
        lines.append(f"per-op ms/window at T={rows[0]}: " + "  ".join(f"{k} {v:.3f}" for k, v in ops.items()))
    else:
        lines.append("no GPU stage profile found (SAGUARO_VERIFY_PROFILE=1 prints it; the per-window-width lines "
                     "need the serve decode-timing block - SAGUARO_DECODE_TIMING=1 - or a pipelined batch)")
    lines.append("")
    m = res["mtp"]
    if m:
        extra = f", {m['rounds']} rounds" if m.get("rounds") else ""
        pct = f" = {_fmt(m['pct_step'])} % of the step" if m.get("pct_step") is not None else ""
        by_rows = m.get("pct_by_rows")
        if by_rows:
            pct += " (per rows: " + ", ".join(f"T{r} {p:.1f}%" for r, p in sorted(by_rows.items())) + ")"
        lines.append(f"MTP head: {_fmt(m['ms_per_round'], 3)} ms/round{extra} ({m['source']}){pct}")
    else:
        lines.append("MTP head: not in this log")
    c = res["conv_cache"]
    if c:
        lines.append(f"conversation-cache copies ({c['source'] or 'none'}): {c['parks']} parks, "
                     f"{_fmt(c['park_ms'], 1)} ms total ({_fmt(c['park_ms_per_token'], 2)} ms/parked token, "
                     f"{c['parked_tokens']} tokens); {c['restores']} restores staged {_fmt(c['restore_stage_ms'], 1)} ms"
                     + (f"; of {_fmt(c['decode_ms'], 0)} ms decode: parks {_fmt(c['park_pct_step'])} %, "
                        f"restores {_fmt(c['restore_pct_step'])} %" if c["decode_ms"] else ""))
    else:
        lines.append("conversation-cache copies: not in this log")
    if res["by_rows"]:
        parts = []
        for stage in sorted(res["by_rows"]):
            items = ", ".join(f"{r}r {_fmt(ms / n, 1)}" for r, (ms, n) in sorted(res["by_rows"][stage].items()))
            parts.append(f"stage {stage}: {items}")
        lines.append("by rows (pipelined stage wall, ms/window): " + "; ".join(parts))
    if res.get("speculation"):
        s = res["speculation"]
        lines.append(f"speculation: {s['rounds']} rounds of {s['spec']}, drafts accepted {s['accepted']} of "
                     f"{s['offered']} ({s['accept_rate']:.3f}), {s['tokens_per_round']:.2f} tokens per round")
    if res["notes"]:
        lines.append("")
        lines.append("notes:")
        lines.extend(f"  - {n}" for n in res["notes"])
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", help="the engine's log file(s): stderr log, stdout protocol log, or a "
                                            "merged capture - the lines are told apart by their text")
    ap.add_argument("--rows", default="1,2,4", help="the window widths (rows) to report (default 1,2,4)")
    ap.add_argument("--json", help="write the parsed figures and the table's numbers here as JSON")
    a = ap.parse_args(argv)
    try:
        rows_asked = [int(x) for x in a.rows.split(",") if x.strip()]
    except ValueError:
        print("decode_branches: --rows wants comma-separated integers (1,2,4)", file=sys.stderr)
        return 2
    results = {}
    for name in a.logs:
        p = Path(name)
        try:
            text = p.read_text(errors="replace")
        except OSError as e:
            print(f"decode_branches: cannot read {name}: {e}", file=sys.stderr)
            return 2
        results[name] = analyze(parse_text(text), rows_asked)
    for name in a.logs:
        print(render(name, results[name]))
        print()
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())