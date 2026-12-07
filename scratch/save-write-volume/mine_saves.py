#!/usr/bin/env python3
"""Mine a Saguaro server log for --session-dir save/read volume (PLAN-save-write-volume step 1).

The engine's session-dir machinery says what it does in two channels, both in the server log:
  - engine stderr lines, "saguaro serve: session dir: ..." (session_dir.cpp's say()),
  - machine-readable "INFO sess_event=<what> sess_tokens=N sess_bytes=B sess_ms=M sess_why=<why...>"
    lines (note_locked / the parked and restored prints), which carry the exact byte counts.

This script reads one or more such logs and reports, per day and in total:
  - turn saves (SAGUARO_TURN_SAVE): count, MiB written / already in its file / hashed, split
    delta vs whole capture and append (some reuse) vs whole-file rewrite ("0 MiB already in
    its file" - the plan's marker);
  - background whole-image writes: appended vs wrote, and the compaction rewrites
    ("its file was rewritten whole to drop replaced chunks");
  - direct writes ("wrote (directly, low RAM)" / "wrote (straight to disk, at exit)") and the
    exit-save lines;
  - deletions by reason (superseded / age / lru / unreadable / stray / foreign) with their bytes;
  - reads back (sess_event=read, request + prefetch) - bytes written vs bytes ever read, i.e.
    what fraction of the written bytes is used again;
  - the interval from one turn save to the next at the same place (main / slotN): most agent
    turns return in seconds, and a save whose place's next turn comes right away is pure NVMe
    wear while the RAM/VRAM copy still stands.  (The log carries no conversation id on these
    lines, so the place is the correlation; a slot can change conversations underneath.)

Byte accounting prefers the sess_event lines (exact); the human lines classify (whole capture,
compacted, dropped-older counts).  Days are the log's own local dates (optional leading
"YYYY-MM-DD HH:MM:SS.mmm" timestamp; lines without one are reported under "?").

Usage:
  python3 mine_saves.py LOG [LOG ...]          # the report
  python3 mine_saves.py --selftest             # parse synthetic lines of every format, check

CPU only, stdlib only.  The production logs live outside the worktree (the run rules keep this
script from reading them); run it on the box that has them, e.g.
  python3 mine_saves.py /opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log
"""
from __future__ import annotations

import argparse
import datetime
import re
import sys
from collections import defaultdict

# ---------------------------------------------------------------- line patterns

TS = r"^(?:\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?\s*)?"

# engine stderr, session_dir.cpp:568 - the turn save's own line
RE_TURN_SAVE = re.compile(
    TS + r"saguaro serve: session dir: turn save \((?P<label>[^)]*)\): (?P<tokens>\d+) tokens, "
    r"(?P<written>\d+) MiB written, (?P<reused>\d+) MiB already in its file, (?P<hashed>\d+) MiB "
    r"hashed, (?P<ms>\d+) ms in the background; the capture took the serve thread (?P<capture>\d+) ms"
    r"(?P<whole> \(whole capture\))?")
# engine stderr, session_dir.cpp:536 / :582 - a turn save that did not land
RE_TURN_SKIPPED = re.compile(TS + r"saguaro serve: session dir: turn save \((?P<label>[^)]*)\) (skipped|failed): ")
# engine stderr, session_dir.cpp:575 - the verify switch's complaint
RE_TURN_VERIFY = re.compile(TS + r"saguaro serve: session dir: turn save VERIFY: (?P<n>\d+) chunk")
# engine stderr, session_dir.cpp:620 - a background write that appended
RE_APPENDED = re.compile(
    TS + r"saguaro serve: session dir: appended (?P<tokens>\d+) tokens: (?P<written>\d+) MiB written, "
    r"(?P<reused>\d+) MiB already in its file \((?P<file>\d+) MiB\) in (?P<s>[\d.]+) s "
    r"\((?P<dropped>\d+) older file\(s\) of it dropped\)")
# engine stderr, session_dir.cpp:625-627 - a background write that did not append, and the
# direct writes (write_now: "wrote (directly, low RAM)" / "wrote (straight to disk, at exit)")
RE_WROTE = re.compile(
    TS + r"saguaro serve: session dir: wrote(?: \((?P<kind>directly, low RAM|straight to disk, at exit)\))? "
    r"(?P<tokens>\d+) tokens, (?P<mib>\d+) MiB in (?P<s>[\d.]+) s "
    r"\((?P<dropped>\d+) older file\(s\) of it dropped\)"
    r"(?P<compacted>; its file was rewritten whole to drop replaced chunks)?")
# engine stderr, session_dir.cpp:1105 - a file deleted
RE_DELETED = re.compile(TS + r"saguaro serve: session dir: deleted (?P<name>\S+) \((?P<why>[^)]*)\)")
# engine stderr, session_dir.cpp:1043-1045 - a read back (bytes come from the sess_event line)
RE_READ = re.compile(TS + r"saguaro serve: session dir: (pre-)?read (?P<tokens>\d+) tokens .* in (?P<s>[\d.]+) s")
# engine stderr, the exit-save lines (generate.cpp)
RE_EXIT_SAVE = re.compile(TS + r"saguaro serve: session dir: exit save")
RE_EXIT_STOPPED = re.compile(TS + r"saguaro serve: session save stopped at exit")
# the machine-readable channel (stdout): sess_event lines.  sess_why is the rest of the line.
RE_SESS = re.compile(
    TS + r"(?:INFO )?sess_event=(?P<what>\w+) sess_tokens=(?P<tokens>\d+) sess_bytes=(?P<bytes>\d+) "
    r"sess_ms=(?P<ms>[\d.]+) sess_why=(?P<why>.+?)\s*$")
# the server's own rephrasing (serve/qfn_engine.py session_event_text), for cross-checks
RE_SERVER_SUPERSEDED = re.compile(TS + r"\[saguaro\] sessions: replaced an older copy of ")

DAY_OF = re.compile(r"^(?P<day>\d{4}-\d{2}-\d{2}) ")
TS_OF = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?) ")


def day_of(line: str) -> str:
    m = DAY_OF.match(line)
    return m.group("day") if m else "?"


def ts_seconds(line: str):
    """The line's leading timestamp as epoch seconds, or None (lines without one cannot space intervals)."""
    m = TS_OF.match(line)
    if not m:
        return None
    try:
        return datetime.datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S.%f").timestamp()
    except ValueError:
        return None


# ---------------------------------------------------------------- aggregation

class Day:
    def __init__(self):
        # turn saves
        self.turn_n = 0
        self.turn_whole_n = 0          # "(whole capture)" on the line
        self.turn_rewrite_n = 0        # "0 MiB already in its file": nothing reused - whole-file rewrite
        self.turn_mib_written = 0
        self.turn_mib_reused = 0
        self.turn_mib_hashed = 0
        self.turn_skipped_n = 0
        self.turn_verify_chunks = 0
        # background writes (the parked images)
        self.appended_n = 0
        self.appended_mib_written = 0
        self.appended_dropped = 0      # older files dropped ("replaced an older copy")
        self.wrote_n = 0               # background, not appended
        self.wrote_mib = 0
        self.compacted_n = 0           # rewritten whole to drop replaced chunks
        # direct writes
        self.direct_lowram_n = 0
        self.direct_lowram_mib = 0
        self.direct_exit_n = 0
        self.direct_exit_mib = 0
        self.exit_save_lines = 0
        self.exit_stopped_lines = 0
        # deletions (engine line; its line carries no bytes): reason -> count
        self.deleted = defaultdict(int)
        self.server_superseded_n = 0
        # reads back (sess_event=read): bytes are exact there
        self.read_n = 0
        self.read_bytes = 0
        self.read_prefetch_n = 0
        # sess_event byte accounting (exact)
        self.sess_written = 0          # turn_saved + wrote (all kinds): bytes put on the disk
        self.sess_turn_saved = 0
        self.sess_wrote_appended = 0
        self.sess_wrote_background = 0
        self.sess_wrote_direct = 0
        self.sess_wrote_exit = 0
        self.sess_deleted = defaultdict(int)     # reason -> bytes
        self.sess_read = 0
        self.sess_parked = 0           # RAM, not disk - kept for context only
        self.sess_restored_disk = 0
        self.turn_times = defaultdict(list)      # place label -> [(epoch seconds or None, MiB written), ...]


# ---------------------------------------------------------------- feeding

class Report:
    def __init__(self):
        self.days = defaultdict(Day)
        self.lines = 0
        self.unparsed_interesting = 0

    def feed(self, line: str):
        self.lines += 1
        d = day_of(line)
        day = self.days[d]
        m = RE_TURN_SAVE.search(line)
        if m:
            day.turn_n += 1
            w, r, h = int(m.group("written")), int(m.group("reused")), int(m.group("hashed"))
            day.turn_mib_written += w
            day.turn_mib_reused += r
            day.turn_mib_hashed += h
            if m.group("whole"):
                day.turn_whole_n += 1
            if r == 0:
                day.turn_rewrite_n += 1
            day.turn_times[m.group("label")].append((ts_seconds(line), w))
            return True
        m = RE_TURN_SKIPPED.search(line)
        if m:
            day.turn_skipped_n += 1
            return True
        m = RE_TURN_VERIFY.search(line)
        if m:
            day.turn_verify_chunks += int(m.group("n"))
            return True
        m = RE_APPENDED.search(line)
        if m:
            day.appended_n += 1
            day.appended_mib_written += int(m.group("written"))
            day.appended_dropped += int(m.group("dropped"))
            return True
        m = RE_WROTE.search(line)
        if m:
            kind = m.group("kind")
            mib = int(m.group("mib"))
            day.appended_dropped += int(m.group("dropped"))   # a whole write's drops are supersessions too
            if kind == "directly, low RAM":
                day.direct_lowram_n += 1
                day.direct_lowram_mib += mib
            elif kind == "straight to disk, at exit":
                day.direct_exit_n += 1
                day.direct_exit_mib += mib
            else:
                day.wrote_n += 1
                day.wrote_mib += mib
                if m.group("compacted"):
                    day.compacted_n += 1
            return True
        m = RE_DELETED.search(line)
        if m:
            why = m.group("why")
            key = ("superseded" if "superseded" in why else "age" if "age limit" in why
                   else "lru" if "least recently used" in why else "unreadable" if "unreadable" in why
                   else "stray" if "stray" in why else "foreign" if "foreign" in why or "another model" in why
                   else why)
            day.deleted[key] += 1
            return True
        m = RE_EXIT_SAVE.search(line)
        if m:
            day.exit_save_lines += 1
            return True
        m = RE_EXIT_STOPPED.search(line)
        if m:
            day.exit_stopped_lines += 1
            return True
        m = RE_SERVER_SUPERSEDED.search(line)
        if m:
            day.server_superseded_n += 1
            return True
        m = RE_SESS.search(line)
        if m:
            self.sess_event(day, m)
            return True
        m = RE_READ.search(line)
        if m:
            day.read_n += 1
            if m.group(1):
                day.read_prefetch_n += 1
            return True
        return False

    def sess_event(self, day: Day, m):
        what, why = m.group("what"), m.group("why")
        tokens, nbytes = int(m.group("tokens")), int(m.group("bytes"))
        if what == "turn_saved":
            day.sess_turn_saved += nbytes
            day.sess_written += nbytes
        elif what == "wrote":
            day.sess_written += nbytes
            if why.startswith("appended"):
                day.sess_wrote_appended += nbytes
            elif why == "exit":
                day.sess_wrote_exit += nbytes
            elif why == "direct":
                day.sess_wrote_direct += nbytes
            else:
                day.sess_wrote_background += nbytes
        elif what == "read":
            day.sess_read += nbytes   # (read_n is counted from the engine's own line; the sess line gives the bytes)
        elif what == "deleted":
            key = why if why in ("superseded", "age", "lru", "unreadable", "stray", "foreign", "other") else why
            day.sess_deleted[key] += nbytes
        elif what == "parked":
            day.sess_parked += nbytes
        elif what == "restored":
            if why.startswith("disk"):
                day.sess_restored_disk += nbytes
        # turn_skipped / write_failed / write_cancelled / taken_back / opened / dropped: counted elsewhere


def gib(n):
    return f"{n / 1073741824.0:,.2f}"


def print_report(rep: Report):
    days = sorted(rep.days)
    tot = Day()
    print(f"lines read: {rep.lines}")
    hdr = (f"{'day':<12} {'turns':>7} {'rewr':>6} {'writ MiB':>10} {'reuse MiB':>10} {'hash MiB':>10} "
           f"{'appnd':>6} {'wrte':>5} {'cmpct':>5} {'direct':>6} {'dMIB':>8} {'del/supd':>8} "
           f"{'rd n':>6} {'rd GiB':>7} {'sessW GiB':>9} {'used %':>6}")
    print(hdr)
    for d in days:
        day = rep.days[d]
        for k, v in vars(day).items():
            if isinstance(v, int):
                setattr(tot, k, getattr(tot, k) + v)
        for k, v in day.deleted.items():
            tot.deleted[k] += v
        for k, v in day.sess_deleted.items():
            tot.sess_deleted[k] += v
        for k, v in day.turn_times.items():
            tot.turn_times[k].extend(v)
        rd_gib = day.sess_read / 1073741824.0
        w_gib = day.sess_written / 1073741824.0
        used = f"{100.0 * day.sess_read / day.sess_written:.1f}" if day.sess_written else "-"
        print(f"{d:<12} {day.turn_n:>7} {day.turn_rewrite_n:>6} {day.turn_mib_written:>10,} {day.turn_mib_reused:>10,} "
              f"{day.turn_mib_hashed:>10,} {day.appended_n:>6} {day.wrote_n:>5} {day.compacted_n:>5} "
              f"{day.direct_lowram_n + day.direct_exit_n:>6} {day.direct_lowram_mib + day.direct_exit_mib:>8,} "
              f"{sum(day.deleted.values()):>8} {day.read_n:>6} {rd_gib:>7.2f} {w_gib:>9.2f} {used:>6}")
    # totals block
    print()
    print("totals:")
    print(f"  turn saves:            {tot.turn_n:,}  (whole capture {tot.turn_whole_n:,}, "
          f"whole-file rewrite / 0 reuse {tot.turn_rewrite_n:,}; skipped {tot.turn_skipped_n:,}, "
          f"verify complaints {tot.turn_verify_chunks:,})")
    print(f"  turn save bytes:       written {tot.turn_mib_written:,} MiB, reused {tot.turn_mib_reused:,} MiB, "
          f"hashed {tot.turn_mib_hashed:,} MiB")
    print(f"  background writes:     appended {tot.appended_n:,} ({tot.appended_mib_written:,} MiB), "
          f"whole {tot.wrote_n:,} ({tot.wrote_mib:,} MiB), of which compacted rewrites {tot.compacted_n:,}")
    print(f"  direct writes:         low-RAM {tot.direct_lowram_n:,} ({tot.direct_lowram_mib:,} MiB), "
          f"at-exit {tot.direct_exit_n:,} ({tot.direct_exit_mib:,} MiB); "
          f"exit-save lines {tot.exit_save_lines:,}, stopped-at-exit {tot.exit_stopped_lines:,}")
    print(f"  older files dropped:   {tot.appended_dropped:,} (supersessions; server said "
          f"'replaced an older copy' {tot.server_superseded_n:,} times)")
    dels = ", ".join(f"{k} {v:,}" for k, v in sorted(tot.deleted.items())) or "none"
    print(f"  deleted (engine line): {dels}  (the engine's line carries no bytes; the sess_event line does)")
    sd = ", ".join(f"{k} {gib(v)} GiB" for k, v in sorted(tot.sess_deleted.items()) if v) or "none"
    print(f"  deleted (sess_event):  {sd}")
    print(f"  sess_event written:    {gib(tot.sess_written)} GiB "
          f"(turn_saved {gib(tot.sess_turn_saved)}, appended {gib(tot.sess_wrote_appended)}, "
          f"background {gib(tot.sess_wrote_background)}, direct {gib(tot.sess_wrote_direct)}, "
          f"exit {gib(tot.sess_wrote_exit)})")
    if tot.sess_written:
        print(f"  sess_event read back:  {gib(tot.sess_read)} GiB "
              f"({100.0 * tot.sess_read / tot.sess_written:.1f}% of what was written)")
    else:
        print("  sess_event read back:  0")
    print(f"  parked (RAM):          {gib(tot.sess_parked)} GiB; restored from disk: {gib(tot.sess_restored_disk)} GiB")
    # the plan's wear question: a save whose place's next turn comes right away is pure wear while the
    # RAM/VRAM copy still stands.  Per place, the gaps between consecutive turn saves (timestamped
    # lines only) and the bytes written by the saves whose next one followed within 10 s / 60 s.
    print()
    print("turn saves per place: gap to the next save at the same place (timestamped lines only; a slot")
    print("can change conversations underneath, so this is the place's rhythm, not one conversation's):")
    for label in sorted(tot.turn_times):
        pts = [(t, w) for (t, w) in tot.turn_times[label] if t is not None]
        if len(pts) < 2:
            continue
        pts.sort()
        gaps = [pts[i + 1][0] - pts[i][0] for i in range(len(pts) - 1)]
        gaps_sorted = sorted(gaps)
        mid = gaps_sorted[len(gaps_sorted) // 2]
        under = lambda lim: sum(1 for g in gaps if g < lim)
        wear = defaultdict(int)
        for i, (t, w) in enumerate(pts[:-1]):
            g = pts[i + 1][0] - t
            if g < 10:
                wear["10s"] += w
            if g < 60:
                wear["60s"] += w
        print(f"  {label:<8} {len(pts):>7,} saves  median gap {mid:>7.1f} s  <10 s {under(10):>7,}  "
              f"<60 s {under(60):>7,}  MiB written by saves followed <10 s: {wear['10s']:,}  "
              f"<60 s: {wear['60s']:,}")


# ---------------------------------------------------------------- selftest

SAMPLES = [
    # (line, checks) - one of every format the engine and the server say, values from the code's
    # own format strings (session_dir.cpp / generate.cpp / serve/qfn_engine.py)
    ("2026-12-07 03:00:01.123 saguaro serve: session dir: turn save (main): 120000 tokens, 640 MiB written, "
     "1200 MiB already in its file, 1300 MiB hashed, 812 ms in the background; the capture took the serve thread 350 ms",
     lambda r: (r.days["2026-12-07"].turn_n == 1 and r.days["2026-12-07"].turn_mib_written == 640
                and r.days["2026-12-07"].turn_mib_reused == 1200 and r.days["2026-12-07"].turn_rewrite_n == 0)),
    ("2026-12-07 03:00:05.000 saguaro serve: session dir: turn save (slot3): 5000 tokens, 900 MiB written, "
     "0 MiB already in its file, 900 MiB hashed, 400 ms in the background; the capture took the serve thread 200 ms (whole capture)",
     lambda r: (r.days["2026-12-07"].turn_rewrite_n == 1 and r.days["2026-12-07"].turn_whole_n == 1)),
    ("2026-12-07 03:00:06.000 saguaro serve: session dir: turn save (slot3) skipped: its file is gone or in use; "
     "the next one is written whole",
     lambda r: r.days["2026-12-07"].turn_skipped_n == 1),
    ("2026-12-07 03:00:07.000 saguaro serve: session dir: turn save VERIFY: 3 chunk(s) a delta would have left out "
     "differ from the file's",
     lambda r: r.days["2026-12-07"].turn_verify_chunks == 3),
    ("2026-12-07 03:00:08.000 saguaro serve: session dir: appended 120500 tokens: 12 MiB written, 1800 MiB already "
     "in its file (1812 MiB) in 0.4 s (1 older file(s) of it dropped)",
     lambda r: (r.days["2026-12-07"].appended_n == 1 and r.days["2026-12-07"].appended_dropped == 1)),
    ("2026-12-07 03:00:09.000 saguaro serve: session dir: wrote 130000 tokens, 1900 MiB in 2.1 s "
     "(0 older file(s) of it dropped); its file was rewritten whole to drop replaced chunks",
     lambda r: (r.days["2026-12-07"].wrote_n == 1 and r.days["2026-12-07"].compacted_n == 1)),
    ("2026-12-07 03:00:10.000 saguaro serve: session dir: wrote (directly, low RAM) 240000 tokens, 3600 MiB in 4.0 s "
     "(0 older file(s) of it dropped)",
     lambda r: (r.days["2026-12-07"].direct_lowram_n == 1 and r.days["2026-12-07"].direct_lowram_mib == 3600)),
    ("2026-12-07 03:00:11.000 saguaro serve: session dir: wrote (straight to disk, at exit) 240001 tokens, 3600 MiB "
     "in 4.0 s (0 older file(s) of it dropped)",
     lambda r: r.days["2026-12-07"].direct_exit_n == 1),
    ("2026-12-07 03:00:12.000 saguaro serve: session dir: deleted abc123.session (superseded)",
     lambda r: r.days["2026-12-07"].deleted["superseded"] == 1),
    ("2026-12-07 03:00:13.000 saguaro serve: session dir: deleted def456.session (least recently used, over the "
     "folder's cap)",
     lambda r: r.days["2026-12-07"].deleted["lru"] == 1),
    ("2026-12-07 03:00:14.000 saguaro serve: session dir: exit save: the live conversation (120000 tokens) on disk "
     "from its turn save; 2 batch slot(s) to write, 1 on disk already; about 7000 MiB to write at 900 MB/s (measured "
     "this run) = 8 s (auto)",
     lambda r: r.days["2026-12-07"].exit_save_lines == 1),
    ("2026-12-07 03:00:15.000 [saguaro] sessions: replaced an older copy of a 120,000-token conversation",
     lambda r: r.days["2026-12-07"].server_superseded_n == 1),
    ("2026-12-07 03:00:16.000 saguaro serve: session dir: read 120000 tokens for this request in 3.2 s",
     lambda r: r.days["2026-12-07"].read_n >= 1),
    ("2026-12-07 03:00:17.000 INFO sess_event=turn_saved sess_tokens=120000 sess_bytes=671088640 sess_ms=812 "
     "sess_why=main",
     lambda r: r.days["2026-12-07"].sess_turn_saved == 671088640),
    ("2026-12-07 03:00:18.000 INFO sess_event=wrote sess_tokens=130000 sess_bytes=12582912 sess_ms=400 "
     "sess_why=appended",
     lambda r: r.days["2026-12-07"].sess_wrote_appended == 12582912),
    ("2026-12-07 03:00:19.000 INFO sess_event=wrote sess_tokens=130000 sess_bytes=3758096384 sess_ms=4000 "
     "sess_why=direct",
     lambda r: r.days["2026-12-07"].sess_wrote_direct == 3758096384),
    ("2026-12-07 03:00:20.000 INFO sess_event=read sess_tokens=120000 sess_bytes=1932735283 sess_ms=3200 "
     "sess_why=request",
     lambda r: r.days["2026-12-07"].sess_read == 1932735283),
    ("2026-12-07 03:00:21.000 INFO sess_event=deleted sess_tokens=120000 sess_bytes=1879048192 sess_ms=0 "
     "sess_why=superseded",
     lambda r: r.days["2026-12-07"].sess_deleted["superseded"] == 1879048192),
    ("2026-12-07 03:00:22.000 INFO sess_event=parked sess_tokens=120000 sess_bytes=2516582400 sess_ms=900 "
     "sess_why=ram",
     lambda r: r.days["2026-12-07"].sess_parked == 2516582400),
    ("2026-12-07 03:00:23.000 INFO sess_event=restored sess_tokens=120000 sess_bytes=1932735283 sess_ms=3200 "
     "sess_why=disk",
     lambda r: r.days["2026-12-07"].sess_restored_disk == 1932735283),
    # no timestamp: reported under "?"
    ("saguaro serve: session dir: turn save (main): 10 tokens, 1 MiB written, 0 MiB already in its file, 1 MiB "
     "hashed, 1 ms in the background; the capture took the serve thread 1 ms",
     lambda r: r.days["?"].turn_rewrite_n == 1),
]


def selftest() -> int:
    rep = Report()
    for i, (line, check) in enumerate(SAMPLES):
        rep.feed(line)
        if not check(rep):
            print(f"selftest: sample {i} did not aggregate as expected: {line[:80]}...")
            return 1
    # the used% and the totals do not crash on the samples
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_report(rep)
    if "turn saves:" not in buf.getvalue():
        print("selftest: the report did not render")
        return 1
    print(f"selftest: {len(SAMPLES)} samples parsed and aggregated as expected; the report renders")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="*", help="server log file(s)")
    ap.add_argument("--selftest", action="store_true", help="parse synthetic lines of every format")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.logs:
        ap.error("give at least one log, or --selftest")
    rep = Report()
    for path in args.logs:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                rep.feed(line)
    print_report(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())