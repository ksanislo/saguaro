#!/usr/bin/env python3
"""tools/card_tests/park_beside_stream.py - the streaming client and the reader behind park_beside.sh (T4).

The card test asks whether a decoding chat KEEPS STREAMING while another conversation gets parked beside it
(S7/S8 moved a conversation's park/restore off the serve thread; ref/REPORT-s7*, ref/REPORT-s8*).  This helper
is the part park_beside.sh cannot do in bash: it streams conversation B's long answer over SSE while the clock
runs, sends conversation C's request the moment B's 50th token lands (that switch is where the engine must set
A aside), and afterwards turns B's token arrival times plus the engine's log lines into the numbers the card
reads back.  park_beside.sh owns the server, the arms and the folder layout; this owns the timings.

Modes (one per process, so park_beside.sh can re-run any half against already-written files):

  stream   --body-b F --body-c F --out TIMINGS.json [--port 8093] [--trigger 50] [--max-tokens 600]
           POSTs F as a stream, records time.time() per chunk that carried answer text; when the trigger-th
           token arrives it POSTs the C body (non-stream) from its own thread and notes send / answer times.
           Writes {"token_times": [...], "b_start", "b_end", "c_sent", "c_done", "c_ok", "c_err", ...}.

  stats    --timings TIMINGS.json [--out KEY=FILE] [--json KEY=FILE]
           Inter-token gaps overall, before the park window (before C's request was sent) and during it
           (from c_sent to B's last token): max and p99 (nearest-rank) of each.  Prints the human lines,
           writes the key=value ones, and with --json also the whole dict for the test suite.

  evidence --engine ds4|mm3 --logs FILE [FILE ...] [--from N [N ...]]
           Greps the arm's log slice for the lines that prove which path ran: the off-thread park evidence
           (ds4: a park still landing when the conversation was asked back / conversations set aside with
           their card reads queued; mm3: the pool NOTE naming the off-serve-thread park), the park NOTE
           ("saved a ... conversation") and A's restore ("took back a ... conversation" / "read back a
           saved conversation of N tokens", reused = asked - new for ds4).  Prints the matches, writes the
           flag lines offthread=/park_note=/restore=/restore_reused=.

  verdict  --on ON.stats --off OFF.stats --restored 0|1 [--gap-ratio 0.6] [--engine KIND]
           PASS = the on arm's max inter-token gap is well below the off arm's (under gap-ratio times it)
           AND A restored; FAIL = A never restored; CHECK otherwise.  Both arms' numbers print either way.

The parsing is testable with no GPU and no server: tools/card_tests/test_park_beside.py feeds parse_sse fake
SSE lines, stats() fake timings and evidence() a fake log.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.request

DEFAULT_PORT = 8093


# ---- the streaming client -----------------------------------------------------------------------------

def parse_sse(line: str):
    """One SSE line -> None (a comment, a blank, anything unparseable), "done" for `data: [DONE]`, or the
    chunk's answer text ("" when the chunk carried none: role-only, usage-only, reasoning-only)."""
    line = line.strip()
    if not line or not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if payload == "[DONE]":
        return "done"
    try:
        obj = json.loads(payload)
    except ValueError:
        return None
    for ch in obj.get("choices") or []:
        delta = ch.get("delta") or {}
        text = delta.get("content")
        if isinstance(text, str) and text:
            return text
    return ""


def post_chat(port: int, body: dict, timeout: float = 3600.0) -> tuple[int, str]:
    """One non-stream POST to /v1/chat/completions: (HTTP code, body text).  Raises on a transport error."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def stream_chat(port: int, body: dict, timeout: float = 3600.0):
    """Yields (wall_time, text) per chunk of a streamed answer, until the stream ends."""
    body = {**body, "stream": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            ev = parse_sse(raw.decode("utf-8", "replace"))
            if ev == "done":
                return
            if isinstance(ev, str) and ev:
                yield time.time(), ev


def collect(port: int, body_b: dict, body_c: dict | None, trigger: int, timeout: float) -> dict:
    """Stream B, fire C from a side thread at the trigger-th token, return the timings dict (absolute times)."""
    times: list[float] = []
    chars = 0
    state = {"c_sent": None, "c_done": None, "c_ok": False, "c_err": ""}

    def send_c():
        state["c_sent"] = time.time()
        try:
            code, text = post_chat(port, {**body_c, "stream": False}, timeout)
            state["c_ok"] = code == 200
            if not state["c_ok"]:
                state["c_err"] = f"HTTP {code}: {text[:300]}"
        except Exception as e:                                   # a refused/reset request is the test's finding
            state["c_err"] = f"{type(e).__name__}: {e}"
        state["c_done"] = time.time()

    b_start = time.time()
    th = None
    b_err = ""
    try:
        for t, text in stream_chat(port, body_b, timeout):
            times.append(t)
            chars += len(text)
            if th is None and body_c is not None and len(times) == trigger:
                th = threading.Thread(target=send_c, daemon=True)
                th.start()
    except Exception as e:
        b_err = f"{type(e).__name__}: {e}"
    b_end = time.time()
    if th is not None:
        th.join(timeout=timeout)
    out = {"b_start": b_start, "b_end": b_end, "token_times": times, "content_chars": chars,
           "trigger": trigger, "c_fired": th is not None}
    out.update(state)
    if b_err:
        out["b_err"] = b_err
    return out


# ---- the gap stats ------------------------------------------------------------------------------------

def p99(values: list[float]) -> float | None:
    """Nearest-rank 99th percentile; None for an empty list."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(0.99 * len(s)) - 1)]


def stats(timings: dict) -> dict:
    """B's inter-token gaps overall and split at the park window: before = the gap landed before C's request
    was sent, during = from c_sent to B's last token.  No c_sent (the trigger never fired) -> all "before"."""
    ts = [float(t) for t in timings.get("token_times") or []]
    gaps = [(ts[i], ts[i] - ts[i - 1]) for i in range(1, len(ts))]
    c_sent = timings.get("c_sent")
    before = [g for t, g in gaps if c_sent is None or t < c_sent]
    during = [g for t, g in gaps if c_sent is not None and t >= c_sent]
    all_g = before + during
    f = lambda xs: {"n": len(xs), "max": max(xs) if xs else None, "p99": p99(xs)}
    return {"n_tokens": len(ts), "seconds": (ts[-1] - ts[0]) if ts else 0.0,
            "c_sent": c_sent, "all": f(all_g), "before": f(before), "during": f(during)}


def stats_lines(s: dict) -> list[str]:
    """The key=value lines park_beside.sh reads back (and verdict compares): gaps in seconds, "" for none."""
    def v(part, key):
        x = s[part][key]
        return "" if x is None else f"{x:.3f}"
    return [f"n_tokens={s['n_tokens']}", f"seconds={s['seconds']:.1f}",
            f"max_gap={v('all', 'max')}", f"p99_gap={v('all', 'p99')}",
            f"before_max_gap={v('before', 'max')}", f"before_p99_gap={v('before', 'p99')}",
            f"during_max_gap={v('during', 'max')}", f"during_p99_gap={v('during', 'p99')}",
            f"during_n={s['during']['n']}"]


def print_stats(s: dict) -> None:
    def part(name, d):
        if not d["n"]:
            print(f"  {name}: no inter-token gaps in this window")
            return
        print(f"  {name}: {d['n']} gaps, max {d['max']:.3f} s, p99 {d['p99']:.3f} s")
    print(f"B streamed {s['n_tokens']} tokens in {s['seconds']:.1f} s")
    part("before the park window", s["before"])
    part("during the park window", s["during"])
    part("whole stream        ", s["all"])


# ---- the log evidence ---------------------------------------------------------------------------------

PATTERNS = {
    "ds4": {
        # S8: the stderr line counting conversations set aside with their card reads queued, and the one timed
        # wait ("waited N ms for a park still landing") - ref/REPORT-s8-ds4-park-offthread.md.
        "offthread": [r"for a park still landing", r"card reads queued", r"set aside\b[^\n]*\bqueued\b"],
        "park_note": [r"saved a \d+-token conversation"],
        "restore": [r"took back a (\d+)-token conversation(?:[^\n]*?; (\d+) new tokens to read)?"],
    },
    "mm3": {
        # S7: the start-up NOTE naming the pool, and the background park's NOTE landing at the next request -
        # ref/REPORT-s7-mm3-park-offthread.md.
        "offthread": [r"set aside off the serve thread"],
        "park_note": [r"saved a conversation of (\d+) tokens"],
        "restore": [r"read back a saved conversation of (\d+) tokens"],
    },
}


def scan_logs(paths: list[str], engine: str, starts: list[int] | None = None) -> dict:
    """Which park/restore lines the arm's log slice carries: {flag: [matched lines]} plus restore_reused_max.
    starts[i] is the 1-based line park_beside.sh saw when the arm started (its slice of paths[i])."""
    pats = PATTERNS[engine]
    hits = {"offthread": [], "park_note": [], "restore": []}
    reused_max = 0
    for i, path in enumerate(paths):
        frm = (starts[i] if starts and i < len(starts) else 1)
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                for n, line in enumerate(fh, 1):
                    if n < frm:
                        continue
                    line = line.rstrip()
                    for flag, rxs in pats.items():
                        if any(re.search(rx, line) for rx in rxs) and line not in hits[flag]:
                            hits[flag].append(line)
                    if engine == "ds4":
                        m = re.search(r"took back a (\d+)-token conversation[^\n]*?(\d+) new tokens to read", line)
                        if m:
                            reused_max = max(reused_max, int(m.group(1)) - int(m.group(2)))
                    elif engine == "mm3":
                        m = re.search(r"read back a saved conversation of (\d+) tokens", line)
                        if m:
                            reused_max = max(reused_max, int(m.group(1)))
        except OSError:
            continue
    return {"hits": hits, "restore_reused_max": reused_max}


def evidence_lines(engine: str, scan: dict) -> list[str]:
    """The key=value flags park_beside.sh reads back: a restore counts when it reused at least one token."""
    hits = scan["hits"]
    restore = 1 if (hits["restore"] and scan["restore_reused_max"] > 0) else 0
    return [f"offthread={1 if hits['offthread'] else 0}",
            f"park_note={1 if hits['park_note'] else 0}",
            f"restore={restore}",
            f"restore_reused={scan['restore_reused_max']}"]


def print_evidence(scan: dict) -> None:
    for flag in ("offthread", "park_note", "restore"):
        lines = scan["hits"][flag]
        print(f"  {flag}: {'found' if lines else 'NOT found'} ({len(lines)} line(s))")
        for l in lines[:8]:
            print(f"    | {l}")
    print(f"  restore reused at most {scan['restore_reused_max']} tokens")


# ---- the verdict ----------------------------------------------------------------------------------------

def read_kv(path: str) -> dict:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            k, _, v = line.strip().partition("=")
            if k and v:
                out[k] = v
    return out


def verdict(on: dict, off: dict, restored: int, gap_ratio: float) -> tuple[str, list[str]]:
    """PASS / CHECK / FAIL and the lines that say why: the on arm's max inter-token gap against the off arm's,
    and A's restore.  The gap test only compares when both arms have gaps at all."""
    out = []
    def show(name, kv):
        out.append(f"  {name:4} arm: max gap {kv.get('max_gap') or '?'} s, p99 {kv.get('p99_gap') or '?'} s, "
                   f"during-window max {kv.get('during_max_gap') or '-'} s ({kv.get('during_n', '0')} gaps)")
    show("on", on)
    show("off", off)
    if int(restored) < 1:
        out.append("VERDICT FAIL - conversation A never restored (no reused tokens in the arm's log lines)")
        return "FAIL", out
    try:
        on_max, off_max = float(on["max_gap"]), float(off["max_gap"])
    except (KeyError, ValueError):
        out.append("VERDICT CHECK - an arm streamed no tokens: no gaps to compare (see the logs)")
        return "CHECK", out
    out.append(f"  on max gap {on_max:.3f} s vs off max gap {off_max:.3f} s "
               f"(PASS wants on below {gap_ratio:.2f} x off, A restored: yes)")
    if on_max < gap_ratio * off_max:
        out.append("VERDICT PASS - the decoding stream's worst stall is well below the inline park's, and A restored")
        return "PASS", out
    out.append("VERDICT CHECK - the on arm's max gap is not well below the off arm's: the park may not have "
               "landed beside the stream (a solo engine parks at the switch, watch the during-window column and "
               "the evidence lines), or the off-thread park is not what moved the number")
    return "CHECK", out


# ---- the CLI ---------------------------------------------------------------------------------------------

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="park_beside_stream.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("stream", help="stream B, fire C at the trigger-th token, write the timings")
    s.add_argument("--body-b", required=True)
    s.add_argument("--body-c", default="")
    s.add_argument("--out", required=True)
    s.add_argument("--port", type=int, default=int(__import__("os").environ.get("PORT", DEFAULT_PORT)))
    s.add_argument("--trigger", type=int, default=50)
    s.add_argument("--max-tokens", type=int, default=600)
    s.add_argument("--timeout", type=float, default=3600.0)

    st = sub.add_parser("stats", help="gap numbers from a timings file")
    st.add_argument("--timings", required=True)
    st.add_argument("--out", default="", help="write the key=value lines here")
    st.add_argument("--json", default="", help="write the whole stats dict here (for the test suite)")

    ev = sub.add_parser("evidence", help="which park/restore lines the logs carry")
    ev.add_argument("--engine", required=True, choices=sorted(PATTERNS))
    ev.add_argument("--logs", nargs="+", required=True)
    ev.add_argument("--from", dest="starts", nargs="*", type=int, default=[])
    ev.add_argument("--out", default="")

    vd = sub.add_parser("verdict", help="compare the two arms")
    vd.add_argument("--on", required=True)
    vd.add_argument("--off", required=True)
    vd.add_argument("--restored", type=int, default=0)
    vd.add_argument("--gap-ratio", type=float, default=0.6)

    a = ap.parse_args(argv)
    if a.mode == "stream":
        body_b = json.load(open(a.body_b, encoding="utf-8"))
        body_b["max_tokens"] = a.max_tokens
        body_c = json.load(open(a.body_c, encoding="utf-8")) if a.body_c else None
        t = collect(a.port, body_b, body_c, a.trigger, a.timeout)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(t, fh, indent=1)
        n = len(t["token_times"])
        err = f" ({t['b_err']})" if t.get("b_err") else ""
        print(f"park_beside: B streamed {n} tokens over {t['b_end'] - t['b_start']:.1f} s, "
              f"C sent={t['c_sent'] is not None} ok={t['c_ok']}{err} -> {a.out}")
        return 0 if n else 1
    if a.mode == "stats":
        stt = stats(json.load(open(a.timings, encoding="utf-8")))
        print_stats(stt)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write("\n".join(stats_lines(stt)) + "\n")
        if a.json:
            with open(a.json, "w", encoding="utf-8") as fh:
                json.dump(stt, fh, indent=1)
        return 0
    if a.mode == "evidence":
        scan = scan_logs(a.logs, a.engine, a.starts or None)
        print_evidence(scan)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write("\n".join(evidence_lines(a.engine, scan)) + "\n")
        return 0
    kind, lines = verdict(read_kv(a.on), read_kv(a.off), a.restored, a.gap_ratio)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
