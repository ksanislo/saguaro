#!/usr/bin/env python3
"""PLAN-save-tuning step 1: an offline REPLAY harness for Saguaro's conversation saves (CPU only, stdlib only).

It does three things:

  1. RECONSTRUCT - from a Saguaro server log (the production logs, or a synthetic one from --synth),
     rebuild what the session-dir machinery did: every turn save (place, tokens, time, MiB written /
     already in its file, whole vs delta), every background write and compaction, every direct write,
     every deletion, every restore (RAM vs disk) and read back, the drops that left RAM unsaved, and
     the folder's state snapshots (sess_json).  The log carries no conversation id, so a conversation
     is reconstructed per place (main / slotN): a run of turn saves whose token counts keep growing
     (a small drop within a few minutes is a rewind of the same conversation, a big drop is a new
     one taking the place).  The reconstruction is a heuristic - said plainly on the report - and is
     exact on the counts that matter for a policy comparison (the turns, their times and sizes; the
     restores and their source).

  2. SIMULATE - save policies over the reconstructed timeline, each a switch (default = today):
       mode=turn|evict     save every finished turn (today, SAGUARO_TURN_SAVE) / only when a
                           conversation leaves the RAM cache and at the exit (SAGUARO_TURN_SAVE=0,
                           the setup's --session-saves evict; RAM park first)
       delay=D             write-behind: a turn's save is written only if the conversation stays away
                           D s - it is dropped when the conversation goes on in place or its place is
                           taken within D s (SAGUARO_TURN_SAVE_DELAY_S; skips the one-shot
                           compaction-summary requests, 120-170K tokens, 1 turn, never reused)
       min_tokens=N        a conversation of fewer tokens is not saved at its turns
                           (SAGUARO_TURN_SAVE_MIN_TOKENS; today: none - the setup's
                           --conversation-cache-min-tokens 1024 is the PARK's minimum)
       budget=G            the day's writes stop past G GiB: the oldest queued turn save goes first
                           (the conversation least likely to return: an active one's next turn queues
                           a new save), then new turn saves are refused (SAGUARO_WRITE_BUDGET_GIB)
       ckpt=N              checkpoints a disk save carries: 1 = the deepest alone (the code default,
                           what disk saves keep by default here), 2.6 = the box's spread set on
                           12-07 (SAGUARO_CKPT_SPREAD; ~118 MB each)
       exit=on|off         the exit save (SAGUARO_EXIT_SAVE)
       rewrite=append|whole  appending session files (today, SAGUARO_SESSION_APPEND) / whole rewrites
     and the hardware: --hw agent|chat|pc (16 slots and a RAM that keeps every park / one
     conversation and plenty of RAM / one conversation and a 16-32 GB PC's few GiB of park room -
     the rest is evicted, and an eviction writes).

     Per policy it reports: bytes written per day (turn saves / first captures / evictions /
     compactions / exit), the restores served from RAM/VRAM vs disk vs re-read from scratch, and the
     lost re-read seconds when a needed save was skipped - the crash-window figure (at a random
     moment, the tokens every conversation holds past its last landed save: what a crash would make
     its client re-read) plus the no-file figure (the log's own dropped-unsaved conversations, whose
     next request reads the prompt again).

     The byte model is FITTED to the log: a turn save's written bytes are state + checkpoints + the
     K/V delta, so the delta saves give the per-token K/V bytes (the slope) and the constant gives
     the state + checkpoints' share; the what-if policies then vary the checkpoints' count, the
     delay's skip rate and the budget on the log's own figures.  Without a log (--synth) the defaults
     are the Qwen4-35B-A3B figures the save-write-volume REPORT derived.

  3. VALIDATE - against the logged reality for the current policy, within ~10%: the fitted model
     driven by the reconstructed timeline must reproduce the log's own written bytes.  The production
     logs live outside the worktree (the run rules keep this run from reading them), so --synth
     generates a calibrated stand-in (mangonel-shaped: 16 slots, agent bursts, the plan's 1.3-1.6
     TiB/day) whose every byte is known, and --validate checks the reconstruction counts, the model's
     fit and the policy sanity on it; --selftest parses synthetic lines of every log format.  The
     manager runs this on the real logs on the box (the card script scratch/save-tuning/run.sh) for
     the measured columns.

Usage:
  replay.py LOG [LOG ...]                        # the log's own figures + the current-policy replay
  replay.py LOG --policies [--fit]               # the Pareto sweep over the log
  replay.py --synth [--seed S] [--hours H]       # write the calibrated synthetic log (scratch/)
  replay.py --synth --validate                   # the validation checks on it
  replay.py --selftest

Every log format is taken from the code that prints it (session_dir.cpp, generate.cpp's exit-save
and restore prints, serve/qfn_engine.py's session_event_text), the same sources as
scratch/save-write-volume/mine_saves.py.  Byte accounting prefers the sess_event= lines (exact);
the human lines classify.  Days are the log's own local dates.
"""
from __future__ import annotations

import argparse
import datetime
import json
import random
import re
import sys
from collections import defaultdict

# ---------------------------------------------------------------- the byte model (save-write-volume REPORT)
#
# A steady-state turn save of a conversation that stays where it is: the live running state (whole,
# the GDN recurrence moves every byte), the checkpoints the file carries (each the same ~118 MB of
# state), the K/V delta (new tokens only, page-aligned), commit+meta.  The file's named bytes grow
# with its tokens (the K/V of every token it holds); garbage (the replaced state/checkpoint chunks)
# past max(garbage_min, named) rewrites the file whole.  The defaults are the Qwen4-35B-A3B figures
# the save-write-volume REPORT derived (plan.hpp's 117.7 MB, the 1812 MiB / 120500-token file of the
# miner's own sample line); the fit refits them from a log's own turn-save lines.

MIB = 1 << 20
STATE_MIB = 112            # the live running state per save (117,669,888 B at the Qwen4 geometry)
CKPT_MIB = 112             # one checkpoint's state (~118 MB; the plan's "~118 MB each")
CKPT_BOX = 2.6             # checkpoints a turn save carries on the 12-07 box (spread on; the plan's ADDED)
KV_PER_TOKEN = 13800       # B of file per token it holds (K/V + ids; fitted: (1812-224) MiB / 120500 tok)
GARBAGE_MIN_MIB = 512      # session_log.cpp's garbage_min: a rewrite past max(this, named)
PREFILL_TOK_S = 800.0      # a re-read's tokens per second on the box (100K+ tokens = minutes, per USING.md)


class Model:
    """The per-turn byte model, calibratable from a log (the fit)."""

    def __init__(self, ckpt=CKPT_BOX, kv_per_token=KV_PER_TOKEN, state_mib=STATE_MIB, ckpt_mib=CKPT_MIB,
                 const_mib=None):
        self.ckpt = ckpt
        self.kv_per_token = kv_per_token
        self.state_mib = state_mib
        self.ckpt_mib = ckpt_mib
        self.const_mib = const_mib   # fitted: the constant share a delta save writes (None: derive)

    def constant_mib(self):
        return self.const_mib if self.const_mib is not None else self.state_mib + self.ckpt * self.ckpt_mib + 1.0

    def turn_save_mib(self, tokens, new_tokens, first):
        """What a turn save of a conversation of `tokens` tokens with `new_tokens` since the last one writes."""
        kv = (tokens if first else new_tokens) * self.kv_per_token / MIB
        const = self.constant_mib() if not first else self.state_mib + self.ckpt * self.ckpt_mib + 1.0
        return const + kv

    def file_mib(self, tokens):
        """A conversation's file's named bytes at `tokens` tokens."""
        return self.state_mib + self.ckpt * self.ckpt_mib + tokens * self.kv_per_token / MIB


def fit_model(log: "Log", ckpt=CKPT_BOX):
    """Fit the per-token K/V bytes and the constant share from the log's own delta turn saves:
    written ~= const + kv_per_token * new_tokens (a delta save's new tokens are the gap to the place's
    previous save).  None when there is too little to fit."""
    pts = []
    last_at_place = {}
    for d in log.turn_saves:
        place = d["label"]
        prev = last_at_place.get(place)
        last_at_place[place] = d["tokens"]
        if prev is None or d["whole"] or d["tokens"] <= prev:
            continue   # a first save / a rewind: the whole capture, not the delta's line
        pts.append((d["tokens"] - prev, d["written"]))
    if len(pts) < 20:
        return None
    n = sum(x for x, _ in pts)
    b = sum(x * y for x, y in pts) / n if n else KV_PER_TOKEN / MIB
    a = sum(y - b * x for x, y in pts) / len(pts)
    if b <= 0 or a <= 0:
        return None
    return Model(ckpt=ckpt, kv_per_token=b * MIB, const_mib=a)


# ---------------------------------------------------------------- line patterns (as mine_saves.py: the code that prints them)

TS = r"^(?:\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?\s*)?"

RE_TURN_SAVE = re.compile(
    TS + r"saguaro serve: session dir: turn save \((?P<label>[^)]*)\): (?P<tokens>\d+) tokens, "
    r"(?P<written>\d+) MiB written, (?P<reused>\d+) MiB already in its file, (?P<hashed>\d+) MiB "
    r"hashed, (?P<ms>\d+) ms in the background; the capture took the serve thread (?P<capture>\d+) ms"
    r"(?P<whole> \(whole capture\))?")
RE_TURN_SKIPPED = re.compile(TS + r"saguaro serve: session dir: turn save \((?P<label>[^)]*)\) (skipped|failed): ")
RE_APPENDED = re.compile(
    TS + r"saguaro serve: session dir: appended (?P<tokens>\d+) tokens: (?P<written>\d+) MiB written, "
    r"(?P<reused>\d+) MiB already in its file \((?P<file>\d+) MiB\) in (?P<s>[\d.]+) s "
    r"\((?P<dropped>\d+) older file\(s\) of it dropped\)")
RE_WROTE = re.compile(
    TS + r"saguaro serve: session dir: wrote(?: \((?P<kind>directly, low RAM|straight to disk, at exit)\))? "
    r"(?P<tokens>\d+) tokens, (?P<mib>\d+) MiB in (?P<s>[\d.]+) s "
    r"\((?P<dropped>\d+) older file\(s\) of it dropped\)"
    r"(?P<compacted>; its file was rewritten whole to drop replaced chunks)?")
RE_DELETED = re.compile(TS + r"saguaro serve: session dir: deleted (?P<name>\S+) \((?P<why>[^)]*)\)")
RE_READ = re.compile(TS + r"saguaro serve: session dir: (pre-)?read (?P<tokens>\d+) tokens .* in (?P<s>[\d.]+) s")
RE_EXIT_SAVE = re.compile(TS + r"saguaro serve: session dir: exit save")
RE_SERVER_READBACK = re.compile(TS + r"\[saguaro\] sessions: reading (?:a |an )?(?P<tokens>[\d,]+)-token conversation back from disk")
RE_SERVER_SWITCH_DISK = re.compile(TS + r"\[saguaro\] sessions: switched to (?:a |an )?(?P<tokens>[\d,]+)-token conversation from disk")
RE_SERVER_SWITCH_RAM = re.compile(TS + r"\[saguaro\] sessions: switched to (?:a |an )?(?P<tokens>[\d,]+)-token conversation parked in RAM")
RE_SERVER_SUPERSEDED = re.compile(TS + r"\[saguaro\] sessions: replaced an older copy of ")
RE_SESS = re.compile(
    TS + r"(?:INFO )?sess_event=(?P<what>\w+) sess_tokens=(?P<tokens>\d+) sess_bytes=(?P<bytes>\d+) "
    r"sess_ms=(?P<ms>[\d.]+) sess_why=(?P<why>.+?)\s*$")
RE_SESS_JSON = re.compile(TS + r"(?:INFO )?sess_json=(?P<json>\{.*\})\s*$")
TS_OF = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?) ")


def ts_seconds(line: str):
    m = TS_OF.match(line)
    if not m:
        return None
    try:
        return datetime.datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S.%f").timestamp()
    except ValueError:
        return None


def day_of(line: str) -> str:
    m = TS_OF.match(line)
    return m.group("ts")[:10] if m else "?"


# ---------------------------------------------------------------- the reconstruction

class Turn:
    __slots__ = ("t", "tokens", "place", "written_mib", "reused_mib", "whole", "new_tokens")

    def __init__(self, t, tokens, place, written_mib, reused_mib, whole, new_tokens):
        self.t = t
        self.tokens = tokens
        self.place = place
        self.written_mib = written_mib
        self.reused_mib = reused_mib
        self.whole = whole
        self.new_tokens = new_tokens   # tokens since the place's previous save (a first save: all of them)


class Conv:
    """A conversation as the log shows it: a run of turn saves at one place."""

    __slots__ = ("cid", "place", "turns", "first_t", "last_t", "first_tokens", "last_tokens",
                 "departed_at", "one_shot")

    def __init__(self, cid, place, t, tokens):
        self.cid = cid
        self.place = place
        self.turns = []
        self.first_t = t
        self.last_t = t
        self.first_tokens = tokens
        self.last_tokens = tokens
        self.departed_at = None     # when the place was taken by another conversation (approximate)
        self.one_shot = False       # (synth only: the compaction-summary shape - 1 turn, never reused)

    def add(self, turn):
        self.turns.append(turn)
        self.last_t = turn.t
        self.last_tokens = turn.tokens

    @property
    def turns_n(self):
        return len(self.turns)


class Log:
    """Everything the log says, parsed."""

    REWIND_DROP = 0.9      # a run's tokens dropping to under this fraction of its last is a new conversation
    REWIND_WINDOW = 900.0  # ... unless the drop comes within this many seconds (a rewind of the same one)

    def __init__(self):
        self.turn_saves = []        # dicts (label, tokens, written, reused, whole, t) in line order
        self.n = defaultdict(int)   # counts by kind
        self.mib = defaultdict(float)
        self.days = defaultdict(lambda: defaultdict(float))
        self.sess = defaultdict(lambda: defaultdict(float))   # sess_event -> field -> sum (bytes exact)
        self.json_states = []       # (t, files, bytes)
        self.lines = 0
        self.dropped_unsaved_tokens = 0   # the sess_event=dropped why=unsaved conversations' tokens

    def feed(self, line):
        self.lines += 1
        t = ts_seconds(line)
        day = day_of(line)
        m = RE_TURN_SAVE.search(line)
        if m:
            w, r = int(m.group("written")), int(m.group("reused"))
            self.turn_saves.append(dict(label=m.group("label"), tokens=int(m.group("tokens")), written=w,
                                        reused=r, whole=bool(m.group("whole")), t=t))
            self.n["turn_saves"] += 1
            self.mib["turn_written"] += w
            self.mib["turn_reused"] += r
            self.days[day]["turn_written"] += w
            return True
        m = RE_TURN_SKIPPED.search(line)
        if m:
            self.n["turn_skipped"] += 1
            return True
        m = RE_APPENDED.search(line)
        if m:
            self.n["appended"] += 1
            self.mib["appended_written"] += int(m.group("written"))
            self.days[day]["appended_written"] += int(m.group("written"))
            return True
        m = RE_WROTE.search(line)
        if m:
            kind = m.group("kind")
            mib = int(m.group("mib"))
            self.n["wrote"] += 1
            self.mib["wrote"] += mib
            self.days[day]["wrote"] += mib
            if kind == "directly, low RAM":
                self.n["direct_lowram"] += 1
                self.mib["direct_lowram"] += mib
                self.days[day]["direct_lowram"] += mib
            elif kind == "straight to disk, at exit":
                self.n["direct_exit"] += 1
                self.mib["direct_exit"] += mib
                self.days[day]["direct_exit"] += mib
            if m.group("compacted"):
                self.n["compacted"] += 1
                self.days[day]["compacted"] += 1
            return True
        m = RE_DELETED.search(line)
        if m:
            why = m.group("why")
            key = ("superseded" if "superseded" in why else "age" if "age limit" in why
                   else "lru" if "least recently used" in why else "unreadable" if "unreadable" in why
                   else "stray" if "stray" in why else "foreign" if "foreign" in why or "another model" in why
                   else why)
            self.n["deleted_" + key] += 1
            return True
        if RE_SERVER_READBACK.search(line):
            self.n["server_readback"] += 1
            return True
        if RE_SERVER_SWITCH_DISK.search(line):
            self.n["server_switch_disk"] += 1
            return True
        if RE_SERVER_SWITCH_RAM.search(line):
            self.n["server_switch_ram"] += 1
            return True
        if RE_SERVER_SUPERSEDED.search(line):
            self.n["server_superseded"] += 1
            return True
        m = RE_SESS_JSON.search(line)
        if m:
            try:
                j = json.loads(m.group("json"))
                self.json_states.append((t, int(j.get("files") or 0), int(j.get("bytes") or 0)))
            except ValueError:
                pass
            return True
        m = RE_SESS.search(line)
        if m:
            what, why = m.group("what"), m.group("why")
            tokens, nbytes = int(m.group("tokens")), int(m.group("bytes"))
            self.n["sess_" + what] += 1
            self.sess[what]["bytes"] += nbytes
            self.sess[what]["n"] += 1
            self.days[day]["sess_" + what + "_bytes"] += nbytes
            if what == "restored":
                self.sess["restored_" + why.split()[0]]["n"] += 1
            elif what == "dropped" and why.startswith("unsaved"):
                self.dropped_unsaved_tokens += tokens
            return True
        if RE_READ.search(line):
            self.n["reads"] += 1
            return True
        if RE_EXIT_SAVE.search(line):
            self.n["exit_save_lines"] += 1
            return True
        return False

    def reconstruct(self):
        """[(Conv)] - one per run of turn saves at a place.  Heuristic, said on the report: the log
        carries no conversation id.  A run continues while its token counts grow (a drop of at most
        10% within REWIND_WINDOW s is a rewind); a drop past that is a new conversation taking the
        place, and the run before it departs (departed_at: the newcomer's first turn)."""
        runs = defaultdict(list)
        convs = []
        cid = 0
        for d in sorted(self.turn_saves, key=lambda x: (x["t"] is None, x["t"] or 0.0)):
            place, t = d["label"], d["t"]
            cur = runs.get(place)
            last = cur[-1] if cur else None
            new = True
            if last is not None and t is not None and last.last_t is not None:
                gap = t - last.last_t
                if d["tokens"] >= last.last_tokens * self.REWIND_DROP or (
                        d["tokens"] < last.last_tokens and gap < self.REWIND_WINDOW
                        and d["tokens"] >= last.last_tokens * 0.5):
                    new = False
            if new:
                if cur:
                    cur[-1].departed_at = t
                cid += 1
                last = Conv(cid, place, t, d["tokens"])
                convs.append(last)
                runs[place].append(last)
            prev = last.turns[-1].tokens if last.turns else 0
            new_tokens = max(0, d["tokens"] - prev) if not d["whole"] else d["tokens"]
            last.add(Turn(t if t is not None else 0.0, d["tokens"], place, d["written"], d["reused"],
                          d["whole"], new_tokens))
        return convs

    def total_written_mib(self):
        """What the log itself says went to disk (the sess_event bytes where they exist, else the MiB lines)."""
        s = self.sess["turn_saved"]["bytes"] + self.sess["wrote"]["bytes"]
        if s:
            return s / MIB
        return self.mib["turn_written"] + self.mib["appended_written"] + self.mib["wrote"]


# ---------------------------------------------------------------- the simulator

class Policy:
    """The switches, all at today's defaults unless set."""

    def __init__(self, **kw):
        self.mode = kw.get("mode", "turn")        # turn | evict
        self.delay = float(kw.get("delay", 0.0))  # write-behind seconds (0: today)
        self.min_tokens = int(kw.get("min_tokens", 0))
        self.budget_gib = float(kw.get("budget", 0.0))
        self.ckpt = float(kw.get("ckpt", CKPT_BOX))
        self.exit_save = kw.get("exit", "on") != "off"
        self.rewrite = kw.get("rewrite", "append")
        self.name = kw.get("name") or "today"

    @staticmethod
    def parse(s):
        kw = {}
        for part in s.split(","):
            if not part:
                continue
            k, _, v = part.partition("=")
            kw[k.strip()] = v.strip()
        return Policy(**kw)

    def __str__(self):
        return (f"{self.name}: mode={self.mode} delay={self.delay:g}s min={self.min_tokens} "
                f"budget={self.budget_gib:g}GiB ckpt={self.ckpt:g} exit={'on' if self.exit_save else 'off'} "
                f"rewrite={self.rewrite}")


class Hw:
    """The box: slots and the RAM the parked conversations may hold."""

    def __init__(self, slots=16, park_mib=1 << 40, name="mangonel"):
        self.slots = slots
        self.park_mib = park_mib
        self.name = name

    @staticmethod
    def named(name):
        if name == "agent":      # mangonel: 4x T4, 16 slots, the RAM keeps every parked conversation
            return Hw(16, 1 << 40, "agent")
        if name == "chat":       # a single chat user: one conversation at a time, plenty of RAM
            return Hw(1, 1 << 40, "chat")
        if name == "pc":         # a small PC: 16/32 GB, the parked cache is a few GiB
            return Hw(1, 4096, "pc")
        raise SystemExit(f"--hw: unknown {name} (agent|chat|pc)")


class Result:
    def __init__(self, policy, hw):
        self.policy = policy
        self.hw = hw
        self.written_mib = 0.0
        self.by_cause = defaultdict(float)     # turn / first / evict / compact / exit
        self.turns_saved = 0
        self.turns_skipped = 0
        self.stolen = 0                        # turn saves the delay dropped (went on / went away)
        self.budget_drops = 0
        self.restores = defaultdict(int)       # ram | disk | reread
        self.lost_reread_s = 0.0               # the crash window: seconds a crash would make re-read
        self.lost_reread_nofile_s = 0.0        # the log's dropped-unsaved conversations' re-reads
        self._days = 1.0


def _lands(pol, turn, next_t, departed_at):
    """Did this turn's save land under the policy?  (the one rule, for both the walk and the crash window)"""
    if pol.mode == "evict":
        return False
    if pol.min_tokens > 0 and turn.tokens < pol.min_tokens:
        return False
    if pol.delay > 0:
        away = (next_t - turn.t) if next_t is not None else float("inf")
        if departed_at is not None:
            away = min(away, departed_at - turn.t)
        if away < pol.delay:
            return False
    return True


def simulate(log: Log, convs, pol: Policy, hw: Hw, model: Model) -> Result:
    """The policies over the reconstructed timeline.  One span is simulated (the log's); the figures
    are per day.  The model:

      - a conversation occupies its place from its first turn; when another conversation's first turn
        takes the place, the first departs: it parks in RAM while the parked cache has room (a park
        writes nothing under mode=turn; under mode=evict leaving the cache IS its save), else it is
        evicted - and an eviction always writes (the engine's keep_unsaved: a conversation leaves
        RAM only once its file is complete).
      - a turn save writes unless the policy skips it (the delay: the conversation goes on or away
        within `delay`; min_tokens; budget).  A first save writes the whole capture.
      - compaction: a conversation's file grows; garbage past max(garbage_min, named) rewrites it
        whole (the named bytes written again).
      - the crash window: at a random moment every conversation holds the tokens past its last landed
        save; a crash makes its client re-read them (the file resumes at the last save, the re-sent
        prompt diverges there).  The no-file figure is the log's own dropped-unsaved conversations.
    """
    r = Result(pol, hw)
    if not convs:
        return r
    ts = [c.first_t for c in convs if c.first_t is not None] + [c.last_t for c in convs if c.last_t is not None]
    span = max(ts) - min(ts) if ts else 0.0
    r._days = max(span / 86400.0, 1e-9)

    parked_mib = 0.0
    day_mib = 0.0

    def write(mib, cause):
        nonlocal day_mib
        r.written_mib += mib
        r.by_cause[cause] += mib
        day_mib += mib

    class File:
        __slots__ = ("covered", "garbage", "exists")

        def __init__(self):
            self.covered = 0
            self.garbage = 0.0
            self.exists = False

    files = {c.cid: File() for c in convs}
    behind_integral = 0.0   # token-seconds of crash window

    for c in convs:
        f = files[c.cid]
        first = True
        last_saved = 0
        n = len(c.turns)
        for i, turn in enumerate(c.turns):
            next_t = c.turns[i + 1].t if i + 1 < n else None
            # the crash window: the tokens this turn leaves past the last landed save, until the next turn
            dur = (next_t - turn.t) if next_t is not None else max(0.0, (c.departed_at or turn.t) - turn.t)
            behind_integral += (turn.tokens - last_saved) * dur
            if pol.min_tokens > 0 and turn.tokens < pol.min_tokens:
                r.turns_skipped += 1
                continue
            if pol.mode == "evict":
                continue   # no turn saves: the save is the departure (below) and the exit
            if not _lands(pol, turn, next_t, c.departed_at):
                r.turns_skipped += 1
                r.stolen += 1
                continue
            if pol.budget_gib > 0 and day_mib >= pol.budget_gib * 1024.0:
                r.turns_skipped += 1
                r.budget_drops += 1
                continue
            if pol.rewrite == "whole":
                mib = model.file_mib(turn.tokens)
            elif first:
                mib = model.turn_save_mib(turn.tokens, turn.tokens, True)
            else:
                mib = model.turn_save_mib(turn.tokens, max(0, turn.tokens - last_saved), False)
            write(mib, "first" if first else "turn")
            r.turns_saved += 1
            f.covered = turn.tokens
            f.exists = True
            last_saved = turn.tokens
            if not first and pol.rewrite == "append" and i > 0:
                # the garbage this save adds: the replaced state + checkpoint chunks; past the limit
                # the file is rewritten whole (the named bytes written again, the garbage reclaimed)
                f.garbage += model.state_mib + pol.ckpt * model.ckpt_mib
                limit = max(GARBAGE_MIN_MIB, model.file_mib(turn.tokens))
                if f.garbage > limit:
                    write(model.file_mib(turn.tokens), "compact")
                    f.garbage = 0.0
            first = False
        # the departure: park (RAM first) or evict (a write)
        if c.departed_at is not None:
            size_mib = model.file_mib(c.last_tokens)
            if pol.mode == "evict" or parked_mib + size_mib > hw.park_mib:
                if not f.exists or f.covered < c.last_tokens:
                    mib = model.turn_save_mib(c.last_tokens, max(0, c.last_tokens - f.covered), not f.exists)
                    write(mib, "evict")
                    f.covered = c.last_tokens
                    f.exists = True
            else:
                parked_mib += size_mib
    # the exit save: the conversations still held whose last turn did not land
    if pol.exit_save:
        for c in convs:
            f = files[c.cid]
            if c.departed_at is None and (not f.exists or f.covered < c.last_tokens):
                mib = model.turn_save_mib(c.last_tokens, max(0, c.last_tokens - f.covered), not f.exists)
                write(mib, "exit")
                f.covered = c.last_tokens
                f.exists = True

    # the restores: the log's own events are the returns' count and source; the policies add no
    # no-file returns of their own (every departure writes - keep_unsaved), so the no-file figure is
    # the log's dropped-unsaved ones, unchanged by the policies (said on the report).
    r.restores["disk"] = int(log.sess["restored_disk"]["n"] or log.n["server_switch_disk"])
    r.restores["ram"] = int(log.sess["restored_ram"]["n"] or log.n["server_switch_ram"])
    r.restores["reread"] = 0
    if log.dropped_unsaved_tokens:
        r.lost_reread_nofile_s = log.dropped_unsaved_tokens / PREFILL_TOK_S
    if span > 0:
        r.lost_reread_s = (behind_integral / span) / PREFILL_TOK_S
    return r


# ---------------------------------------------------------------- the report

def gib(mib):
    return mib / 1024.0


def print_log_report(log: Log):
    print(f"lines read: {log.lines}")
    print("the log's own figures (the sess_event bytes where they exist):")
    for k in sorted(log.n):
        print(f"  {k:<24} {log.n[k]:>10,}")
    print("MiB by kind (the human lines):")
    for k in sorted(log.mib):
        print(f"  {k:<24} {log.mib[k]:>12,.0f}")
    tot = log.total_written_mib()
    print(f"  written total:          {gib(tot):>12,.1f} GiB  ({gib(tot) / max(1, len(log.days)):,.1f} GiB/day"
          f" over {len(log.days)} day(s))")


def print_sim_report(r: Result):
    d = r._days or 1.0
    print(f"policy: {r.policy}")
    print(f"  written:        {gib(r.written_mib) / d:>10,.1f} GiB/day")
    for k in ("turn", "first", "evict", "compact", "exit"):
        if r.by_cause.get(k):
            print(f"    {k:<10}     {gib(r.by_cause[k]) / d:>10,.1f} GiB/day")
    print(f"  turn saves:     {r.turns_saved:>10,} landed, {r.turns_skipped:,} skipped "
          f"({r.stolen:,} by the delay, {r.budget_drops:,} by the budget)")
    rr = r.restores
    print(f"  restores:       ram {rr['ram']:,} / disk {rr['disk']:,} / re-read {rr['reread']:,} "
          f"(the log's own events)")
    print(f"  lost re-read:   {r.lost_reread_s / d:,.0f} s/day at a crash (the window past the last "
          f"landed save); {r.lost_reread_nofile_s / d:,.0f} s/day no-file (the log's dropped-unsaved)")


def pareto(log: Log, convs, model: Model, hw: Hw, policies):
    print()
    print(f"{'policy':<64} {'GiB/day':>9} {'landed':>7} {'skip':>7} {'crash s':>9} {'nofile s':>9}")
    out = []
    for pol in policies:
        r = simulate(log, convs, pol, hw, model)
        d = r._days or 1.0
        print(f"{str(pol):<64} {gib(r.written_mib) / d:>9,.1f} {r.turns_saved:>7,} {r.turns_skipped:>7,} "
              f"{r.lost_reread_s / d:>9,.0f} {r.lost_reread_nofile_s / d:>9,.0f}")
        out.append((gib(r.written_mib) / d, r.lost_reread_s / d, pol))
    return out


# ---------------------------------------------------------------- the synthetic log (the calibration stand-in)

class Synth:
    """A mangonel-shaped day the generator knows every byte of: 16 slots, agent bursts, the plan's
    1.3-1.6 TiB/day of turn saves, ~2.6 checkpoints a save (spread on), disk restores mostly '(live)'
    with a few '(checkpoint)' and the odd rewind, the one-shot compaction summaries, the compactions
    and the odd direct write.  Every event is emitted in the log's own formats."""

    def __init__(self, seed=7, hours=24, slots=16, ckpt=CKPT_BOX, day="2026-12-07"):
        self.rng = random.Random(seed)
        self.hours = hours
        self.slots = slots
        self.ckpt = ckpt
        self.day = day
        self.t0 = datetime.datetime.strptime(day + " 00:00:00.000", "%Y-%m-%d %H:%M:%S.%f").timestamp()
        self.lines = []
        self.truth = defaultdict(float)
        self.model = Model(ckpt=ckpt)

    def stamp(self, t):
        dt = datetime.datetime.fromtimestamp(self.t0 + t)
        return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"

    def emit(self, t, s):
        self.lines.append(self.stamp(t) + " " + s)

    def turn_save_line(self, t, place, tokens, written, reused, whole):
        self.emit(t, f"saguaro serve: session dir: turn save ({place}): {tokens} tokens, {written} MiB written, "
                     f"{reused} MiB already in its file, {int(written * 2)} MiB hashed, {self.rng.randint(200, 900)} ms "
                     f"in the background; the capture took the serve thread {self.rng.randint(100, 400)} ms"
                     + (" (whole capture)" if whole else ""))
        self.emit(t, f"INFO sess_event=turn_saved sess_tokens={tokens} sess_bytes={int(written * MIB)} "
                     f"sess_ms=500 sess_why={place}")
        self.truth["turn_saves"] += 1
        self.truth["written_mib"] += written

    def run(self):
        rng = self.rng
        # calibrated to the plan's 1.3-1.6 TiB/day: ~0.4 conv/hour/slot, 2-5 bursts of 1-6 turns,
        # 500-2500 new tokens a turn, first captures 20-150K tokens, ~6% one-shot compaction summaries
        n_convs = max(8, int(self.hours * self.slots * 0.4))
        arrivals = []
        for _ in range(n_convs):
            slot = rng.randrange(self.slots)
            one_shot = rng.random() < 0.06
            arrivals.append((rng.uniform(0, self.hours * 3600 * 0.9), slot, one_shot))
        arrivals.sort()
        for (ta, slot, one_shot) in arrivals:
            place = f"slot{slot}"
            first_tokens = rng.randint(120000, 170000) if one_shot else rng.randint(20000, 150000)
            self.truth["convs"] += 1
            if one_shot:
                self.truth["one_shots"] += 1
            events = []            # (t, tokens, new, first): the main-burst turns
            tokens = first_tokens
            tt = ta
            n_bursts = 1 if one_shot else rng.randint(2, 5)
            for b in range(n_bursts):
                k = 1 if one_shot else rng.randint(1, 6)
                for i in range(k):
                    new = rng.randint(500, 2500)
                    tokens += new
                    events.append((tt, tokens, new, not events))
                    tt += rng.uniform(2, 30)
                if not one_shot and b + 1 < n_bursts:
                    tt += rng.uniform(30, 600)
            post = []              # the turns after a restore (the same conversation continuing)
            if not one_shot and rng.random() < 0.55:
                rewind = rng.random() < 0.002
                back = tt + rng.uniform(60, 3600)
                if rng.random() < 0.75:
                    self.emit(back, f"[saguaro] sessions: switched to a {tokens:,}-token conversation from disk "
                                    f"({rng.uniform(1, 4):.1f} s onto the GPU)")
                    self.emit(back, f"INFO sess_event=restored sess_tokens={tokens} sess_bytes={int(tokens * 15000)} "
                                    f"sess_ms=2000 sess_why=disk")
                    self.truth["disk_restores"] += 1
                    kind = "checkpoint" if rewind else "live"
                    self.emit(back, f"saguaro serve: conversation cache: restored {tokens} tokens ({kind}) "
                                    f"in 2000.0 ms; parked=0 bytes=0;")
                    self.truth["ckpt_ckpt" if rewind else "ckpt_live"] += 1
                    if rewind:
                        self.truth["rewinds"] += 1
                else:
                    self.emit(back, f"[saguaro] sessions: switched to a {tokens:,}-token conversation parked in RAM "
                                    f"({rng.uniform(0.1, 0.5):.1f} s)")
                    self.emit(back, f"INFO sess_event=restored sess_tokens={tokens} sess_bytes={int(tokens * 15000)} "
                                    f"sess_ms=300 sess_why=ram")
                    self.truth["ram_restores"] += 1
                rt = back
                for i in range(rng.randint(1, 4)):
                    new = rng.randint(500, 2500)
                    tokens += new
                    post.append((rt, tokens, new, False))
                    rt += rng.uniform(2, 30)
            # the turn saves in time order, the compactions inline at the simulator's own garbage rule
            # (the replaced state + checkpoint chunks past max(garbage_min, named) rewrite it whole),
            # so the generator's bytes and the simulator's agree by construction
            garbage = 0.0
            for (te, tok, new, first) in sorted(events + post, key=lambda e: e[0]):
                written = int(self.model.turn_save_mib(tok, tok if first else new, first) * rng.uniform(0.9, 1.1))
                reused = int(max(0, self.model.file_mib(tok) - written) * rng.uniform(0.8, 1.0))
                self.turn_save_line(te, place, tok, written, reused, first)
                if not first:
                    garbage += self.model.state_mib + self.ckpt * self.model.ckpt_mib
                    limit = max(GARBAGE_MIN_MIB, self.model.file_mib(tok))
                    if garbage > limit:
                        mib = int(self.model.file_mib(tok) * rng.uniform(0.95, 1.05))
                        self.emit(te, f"saguaro serve: session dir: wrote {tok} tokens, {mib} MiB in "
                                      f"{mib / 900:.1f} s (0 older file(s) of it dropped); its file was rewritten "
                                      f"whole to drop replaced chunks")
                        self.emit(te, f"INFO sess_event=wrote sess_tokens={tok} sess_bytes={int(mib * MIB)} "
                                      f"sess_ms=1000 sess_why=background")
                        self.truth["written_mib"] += mib
                        self.truth["compactions"] += 1
                        garbage = 0.0
        self.emit(self.hours * 3600 * 0.5, "saguaro serve: session dir: wrote (directly, low RAM) 240000 tokens, "
                                            "3600 MiB in 4.0 s (0 older file(s) of it dropped)")
        self.truth["written_mib"] += 3600
        self.emit(self.hours * 3600 - 1, "saguaro serve: session dir: exit save: the live conversation (120000 tokens) "
                                          "on disk from its turn save; 2 batch slot(s) to write, 1 on disk already; "
                                          "about 7000 MiB to write at 900 MB/s (measured this run) = 8 s (auto)")
        return self

    def text(self):
        return "\n".join(self.lines) + "\n"


# ---------------------------------------------------------------- validation

def validate(seed=7, hours=24, slots=16):
    """--synth --validate: the generator's ground truth vs the parser's counts (exact), the fitted
    byte model's fit to the log's own written bytes (within ~10%), and the policy sanity (the delay
    and the evict mode cut the writes)."""
    s = Synth(seed=seed, hours=hours, slots=slots).run()
    log = Log()
    for line in s.text().splitlines():
        log.feed(line)
    ok = True

    def want(label, got, exp, exact=True):
        nonlocal ok
        good = got == exp if exact else abs(got - exp) <= 0.1 * max(1.0, abs(exp))
        print(f"  {'OK ' if good else 'BAD'} {label}: got {got:,.0f}" + ("" if exact else f", expected {exp:,.0f} +-10%"))
        ok = ok and good

    print(f"synth validation (seed {seed}, {hours} h, {slots} slots):")
    want("turn saves parsed", log.n["turn_saves"], int(s.truth["turn_saves"]))
    want("disk restores", log.sess["restored_disk"]["n"], int(s.truth["disk_restores"]))
    want("ram restores", log.sess["restored_ram"]["n"], int(s.truth["ram_restores"]))
    convs = log.reconstruct()
    want("reconstructed turns", sum(c.turns_n for c in convs), int(s.truth["turn_saves"]))
    model = fit_model(log, ckpt=s.ckpt) or Model(ckpt=s.ckpt)
    r = simulate(log, convs, Policy(name="today"), Hw(slots=slots, name="agent"), model)
    want("model written vs logged (within 10%)", r.written_mib, log.total_written_mib(), exact=False)
    base = gib(r.written_mib) / r._days
    # sanity: every switch can only cut (or keep) the writes; min=1024 skips nothing here (every
    # synthetic conversation starts past 20K tokens), so it must come out equal, not lower
    for pol, strictly in ((Policy(delay=120, name="delay=120"), True),
                          (Policy(mode="evict", name="evict"), True),
                          (Policy(ckpt=1, name="ckpt=1"), True),
                          (Policy(min_tokens=1024, name="min=1024"), False)):
        rp = simulate(log, convs, pol, Hw(slots=slots, name="agent"), model)
        g = gib(rp.written_mib) / rp._days
        print(f"  {str(pol):<64} {g:>9,.1f} GiB/day  ({100 * g / base:.0f}% of today)")
        ok = ok and (g < base * 0.999 if strictly else g <= base * 1.001)
    print("validate:", "OK" if ok else "FAILED")
    return 0 if ok else 1


# ---------------------------------------------------------------- selftest

SAMPLES = [
    ("2026-12-07 03:00:01.123 saguaro serve: session dir: turn save (main): 120000 tokens, 640 MiB written, "
     "1200 MiB already in its file, 1300 MiB hashed, 812 ms in the background; the capture took the serve thread 350 ms",
     lambda l: l.n["turn_saves"] == 1 and l.mib["turn_written"] == 640),
    ("2026-12-07 03:00:02.000 saguaro serve: session dir: turn save (slot3): 5000 tokens, 900 MiB written, "
     "0 MiB already in its file, 900 MiB hashed, 400 ms in the background; the capture took the serve thread 200 ms "
     "(whole capture)",
     lambda l: l.turn_saves[-1]["whole"] is True),
    ("2026-12-07 03:00:03.000 saguaro serve: session dir: turn save (slot3) skipped: its file is gone or in use; "
     "the next one is written whole",
     lambda l: l.n["turn_skipped"] == 1),
    ("2026-12-07 03:00:04.000 saguaro serve: session dir: appended 120500 tokens: 12 MiB written, 1800 MiB already "
     "in its file (1812 MiB) in 0.4 s (1 older file(s) of it dropped)",
     lambda l: l.n["appended"] == 1 and l.mib["appended_written"] == 12),
    ("2026-12-07 03:00:05.000 saguaro serve: session dir: wrote 130000 tokens, 1900 MiB in 2.1 s "
     "(0 older file(s) of it dropped); its file was rewritten whole to drop replaced chunks",
     lambda l: l.n["wrote"] == 1 and l.n["compacted"] == 1),
    ("2026-12-07 03:00:06.000 saguaro serve: session dir: wrote (directly, low RAM) 240000 tokens, 3600 MiB in 4.0 s "
     "(0 older file(s) of it dropped)",
     lambda l: l.n["direct_lowram"] == 1 and l.mib["direct_lowram"] == 3600),
    ("2026-12-07 03:00:07.000 saguaro serve: session dir: wrote (straight to disk, at exit) 240001 tokens, 3600 MiB "
     "in 4.0 s (0 older file(s) of it dropped)",
     lambda l: l.n["direct_exit"] == 1),
    ("2026-12-07 03:00:08.000 saguaro serve: session dir: deleted abc123.sessionlog (superseded)",
     lambda l: l.n["deleted_superseded"] == 1),
    ("2026-12-07 03:00:09.000 [saguaro] sessions: reading a 120,000-token conversation back from disk (1.8 GiB, 3.2 s)",
     lambda l: l.n["server_readback"] == 1),
    ("2026-12-07 03:00:10.000 [saguaro] sessions: switched to a 120,000-token conversation from disk (3.2 s onto the GPU)",
     lambda l: l.n["server_switch_disk"] == 1),
    ("2026-12-07 03:00:11.000 [saguaro] sessions: switched to a 120,000-token conversation parked in RAM (0.2 s)",
     lambda l: l.n["server_switch_ram"] == 1),
    ("2026-12-07 03:00:12.000 [saguaro] sessions: replaced an older copy of a 120,000-token conversation",
     lambda l: l.n["server_superseded"] == 1),
    ("2026-12-07 03:00:13.000 INFO sess_event=turn_saved sess_tokens=120000 sess_bytes=671088640 sess_ms=812 sess_why=main",
     lambda l: l.sess["turn_saved"]["bytes"] == 671088640),
    ("2026-12-07 03:00:14.000 INFO sess_event=wrote sess_tokens=130000 sess_bytes=12582912 sess_ms=400 sess_why=appended",
     lambda l: l.sess["wrote"]["bytes"] == 12582912),
    ("2026-12-07 03:00:15.000 INFO sess_event=restored sess_tokens=120000 sess_bytes=1932735283 sess_ms=3200 sess_why=disk",
     lambda l: l.sess["restored"]["n"] == 1 and l.sess["restored_disk"]["n"] == 1),
    ("2026-12-07 03:00:16.000 INFO sess_event=restored sess_tokens=120000 sess_bytes=1932735283 sess_ms=300 sess_why=ram",
     lambda l: l.sess["restored_ram"]["n"] == 1),
    ("2026-12-07 03:00:17.000 INFO sess_event=deleted sess_tokens=120000 sess_bytes=1879048192 sess_ms=0 sess_why=superseded",
     lambda l: l.sess["deleted"]["bytes"] == 1879048192),
    ("2026-12-07 03:00:18.000 INFO sess_event=dropped sess_tokens=150000 sess_bytes=2100000000 sess_ms=0 sess_why=unsaved",
     lambda l: l.dropped_unsaved_tokens == 150000),
    ("2026-12-07 03:00:19.000 INFO sess_json={\"files\":3,\"bytes\":5368709120,\"max_bytes\":68719476736}",
     lambda l: l.json_states and l.json_states[-1][1] == 3),
    ("2026-12-07 03:00:20.000 saguaro serve: session dir: read 120000 tokens for this request in 3.2 s",
     lambda l: l.n["reads"] == 1),
    ("2026-12-07 03:00:21.000 saguaro serve: session dir: exit save: the live conversation (120000 tokens) on disk",
     lambda l: l.n["exit_save_lines"] == 1),
]


def selftest():
    log = Log()
    for i, (line, check) in enumerate(SAMPLES):
        log.feed(line)
        if not check(log):
            print(f"selftest: sample {i} did not parse as expected: {line[:80]}...")
            return 1
    s = Synth(seed=3, hours=2, slots=2).run()
    log2 = Log()
    for line in s.text().splitlines():
        log2.feed(line)
    convs = log2.reconstruct()
    if not convs or sum(c.turns_n for c in convs) != log2.n["turn_saves"]:
        print("selftest: the reconstruction lost turns")
        return 1
    model = fit_model(log2, ckpt=s.ckpt) or Model(ckpt=s.ckpt)
    r = simulate(log2, convs, Policy(), Hw(slots=2), model)
    if r.written_mib <= 0:
        print("selftest: the simulator wrote nothing")
        return 1
    print(f"selftest: {len(SAMPLES)} samples parsed; the reconstruction kept every turn "
          f"({sum(c.turns_n for c in convs)}); the simulator runs")
    return 0


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="*", help="server log file(s)")
    ap.add_argument("--policies", action="store_true", help="the Pareto sweep over the log")
    ap.add_argument("--synth", action="store_true", help="generate the calibrated synthetic log instead of reading")
    ap.add_argument("--validate", action="store_true", help="with --synth: the validation checks")
    ap.add_argument("--selftest", action="store_true", help="parse synthetic lines of every format")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--hw", default="agent", help="agent|chat|pc (the box's shape)")
    ap.add_argument("--ckpt", type=float, default=CKPT_BOX, help="checkpoints a disk save carries (the box's)")
    ap.add_argument("--fit", action="store_true", help="fit the byte model to the log's own turn-save lines")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.synth:
        s = Synth(seed=args.seed, hours=args.hours, slots=args.slots, ckpt=args.ckpt).run()
        if args.validate:
            return validate(seed=args.seed, hours=args.hours, slots=args.slots)
        out = "scratch/save-tuning/synth.log"
        with open(out, "w", encoding="utf-8") as f:
            f.write(s.text())
        print(f"synth: {len(s.lines)} lines -> {out}  (truth: {dict(s.truth)})")
        return 0
    if not args.logs:
        ap.error("give at least one log, or --synth / --selftest")
    log = Log()
    for path in args.logs:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                log.feed(line)
    print_log_report(log)
    convs = log.reconstruct()
    model = (fit_model(log, ckpt=args.ckpt) if args.fit else None) or Model(ckpt=args.ckpt)
    if args.fit:
        print(f"model fitted to the log: kv_per_token={model.kv_per_token:.0f} B, "
              f"const={model.constant_mib():.0f} MiB, ckpt={model.ckpt:g}")
    hw = Hw.named(args.hw)
    print()
    print(f"reconstructed: {len(convs)} conversation run(s) at {len({c.place for c in convs})} place(s), "
          f"{sum(c.turns_n for c in convs)} turn(s) - the log carries no conversation id, so a run is "
          f"a conversation as far as the log shows (a place's token counts growing; a small quick "
          f"drop is a rewind)")
    r = simulate(log, convs, Policy(name="today"), hw, model)
    print_sim_report(r)
    if args.policies:
        policies = [
            Policy(name="today (mode=turn, delay=0, ckpt=2.6)"),
            Policy(delay=30, name="delay=30"),
            Policy(delay=60, name="delay=60"),
            Policy(delay=120, name="delay=120"),
            Policy(delay=300, name="delay=300"),
            Policy(mode="evict", name="evict only (RAM park first)"),
            Policy(ckpt=1, name="ckpt=1 (deepest alone - the proposed default)"),
            Policy(ckpt=1, delay=120, name="ckpt=1 + delay=120"),
            Policy(min_tokens=1024, name="min_tokens=1024"),
            Policy(budget=500, name="budget=500 GiB/day"),
            Policy(exit="off", name="exit save off"),
            Policy(rewrite="whole", name="rewrite whole every time"),
        ]
        pareto(log, convs, model, hw, policies)
    return 0


if __name__ == "__main__":
    sys.exit(main())