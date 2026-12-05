#!/usr/bin/env python3
"""tools/qwen4/restore_check.py - displaced conversations on the Qwen4 runtime driver (the q36 engine behind saguaro-qfn),
on the cards: a restore from disk must not stop the other conversations, a displaced one comes back from RAM, the
text is the same.  Greedy, the engine protocol straight (--serve --batch N, BGEN slots), SAGUARO_Q36_FIXED_SLOTS=1.

Items (one PASS / FAIL line each; the answers into <work>/answers.json for --compare):
  beside  --conversation-cache-mib 0 (displacement = disk only): long conversations A and B read into slots 0 / 1,
          then displaced by short ones; 4 short conversations decode in slots 2-5; A's next turn comes in on slot 0 -
          it is read back from --session-dir (ctx_source=disk) while slots 2-5 keep emitting tokens: PASS when the
          short slots' longest silence during the restore stays under --max-gap s (the old build: the whole read)
  ram     --conversation-cache-mib auto: A (from the same folder) into slot 0, displaced by a short one (parked in RAM),
          A's next turn on slot 6: ctx_source=ram and the engine's "restored ... in X ms" under --ram-ms
  alone   a fresh engine, A's next turn with nothing else running (read back from disk in line): its answer, and the
          other items' answers to the same prompt, recorded
  many    F10: --many conversations (default 6) saved - built one at a time with the cache off, so each displaced
          one goes straight to --session-dir - then the engine is RESTARTED and all of their next turns are sent at
          once: their files read together on the folder's reader pool while the serve loop is elsewhere.  Reported
          per conversation: ctx source, time to its context line, first token, its read's time (prefetch or inline),
          and the cards' idle seconds (every card under 10 %).  PASS: all resumed from disk and the window from the
          first send to the last context line under --many-ratio of the total read time - serialized reads give
          ~1.0, reads together well under it (the reference box, six serialized: first tokens 26 -> 288 s, the cards
          under 10 % for 249 of 368 s).  The six answers go into answers.json as M<k>_next_disk_many, for --compare
          against the old build's run

    restore_check.py --model SHARD1.gguf --exe build-q36r/saguaro-qfn [--gpu 0,1,2,3] [--parallel 8] [--long 110000]
                     [--engine-args '--split-gpus 4 --kv-resident 32768 --mtp 3'] [--items beside,ram,alone,many]
                     [--work DIR] [--many 6] [--many-ratio 0.75]
    restore_check.py --compare OLD/answers.json NEW/answers.json     (identical text: every answer, first difference)

SAGUARO_Q36_RESTORE_BESIDE=0 in the environment runs the old in-line read on the new build (the stall, for contrast).
Exit 0 when every item passes.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import saves_check as SC   # noqa: E402  (Engine, turn_prompts, first_diff, ok)

IM_END, NL = SC.IM_END, SC.NL


def long_prompt(start: list, body: list, n: int, head: list) -> list:
    ids = list(start)
    while len(ids) < n:
        ids += body
    return ids[:n] + [IM_END, NL] + head


class Run:
    def __init__(self, eng: SC.Engine, log: pathlib.Path):
        self.e, self.log = eng, log
        self.bt: dict = {}         # slot -> [times]
        self.out: dict = {}        # slot -> tokens
        self.done: set = set()
        self.done_t: dict = {}     # slot -> when its BDONE came

    def log_mark(self) -> int:
        return self.log.stat().st_size

    def log_since(self, mark: int) -> str:
        with open(self.log, "rb") as f:
            f.seek(mark)
            return f.read().decode(errors="replace")

    def line(self, timeout=1800.0):
        ln = self.e.get(timeout)
        if ln is None:
            raise SystemExit("the engine ended")
        f = ln.split()
        if f and f[0] == "BT":
            s = int(f[1])
            self.bt.setdefault(s, []).append(time.time())
            self.out.setdefault(s, []).append(int(f[2]))
        elif f and f[0] == "BDONE":
            self.done.add(int(f[1]))
            self.done_t[int(f[1])] = time.time()
        elif f and f[0] == "ERR":
            raise SystemExit(f"engine: {ln}")
        return ln, f

    def admit(self, slot: int, ids: list, n: int) -> dict:
        """BGEN <slot>: to its BADM; the ctx line (where the context came from) and when it came."""
        self.done.discard(slot)
        self.out[slot] = []
        t0 = time.time()
        self.e.send(f"BGEN {slot} {n} " + ",".join(map(str, ids)))
        r = {"t0": t0, "src": None, "reused": 0, "t_ctx": None}
        n_info = len(self.e.info)
        while True:
            ln, f = self.line()
            for i in self.e.info[n_info:]:
                m = re.search(r"ctx_source=(\S+) ctx_reused=(\d+)", i)
                if m and r["src"] is None:
                    r["src"], r["reused"], r["t_ctx"] = m.group(1), int(m.group(2)), time.time()
            n_info = len(self.e.info)
            if f and f[0] == "T":
                self.out[slot] = [int(f[1])]
            if f and f[0] == "BADM":
                r["cont"] = f[2] == "1"
                if not r["cont"]:
                    self.done.add(slot)
                r["t_badm"] = time.time()
                return r

    def until_done(self, slots: set, timeout=3600.0):
        end = time.time() + timeout
        while not slots <= self.done:
            if time.time() > end:
                raise SystemExit("slots did not finish")
            self.line()


def max_gap(times: list, a: float, b: float) -> float:
    """The longest stretch in [a, b] without a token."""
    pts = [a] + [t for t in times if a < t < b] + [b]
    return max(y - x for x, y in zip(pts, pts[1:]))


class GpuIdle:
    """nvidia-smi utilization of the cards, one sample per second, for the idle-seconds metric (F10's "many":
    the cards must not sit idle while the restores read).  Without nvidia-smi the metric is None (n/a)."""

    def __init__(self, gpus: str, below: int = 10):
        self.ids = [g.strip() for g in gpus.split(",") if g.strip()]
        self.below = below
        self.samples: list = []        # (t, every card under `below`)
        self.ok = bool(self.ids)
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        q = f"--query-gpu=utilization.gpu --format=csv,noheader,nounits -i {','.join(self.ids)}"
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", q], capture_output=True, text=True, timeout=10).stdout
            except Exception:                                    # (no nvidia-smi on this box: the metric is n/a)
                self.ok = False
                return
            try:
                us = [int(x.strip()) for x in out.strip().split("\n") if x.strip()]
            except ValueError:
                us = []
            if len(us) == len(self.ids):
                self.samples.append((time.time(), all(u < self.below for u in us)))
            self._stop.wait(1.0)

    def start(self):
        if self.ok:
            self.th.start()

    def stop(self):
        self._stop.set()
        if self.ok:
            self.th.join(timeout=15)

    def idle_s(self, a: float, b: float):
        """Seconds within [a, b] when every card was under the threshold (1 s samples; None without samples)."""
        s = [x for x in self.samples if a <= x[0] <= b]
        if len(s) < 2:
            return None
        tot = 0.0
        for (t0, low), (t1, _) in zip(s, s[1:]):
            if low:
                tot += min(t1, b) - max(t0, a)
        t_last, low_last = s[-1]
        if low_last and b > t_last:
            tot += b - t_last
        return tot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path)
    ap.add_argument("--exe", type=pathlib.Path)
    ap.add_argument("--gpu", default="0,1,2,3")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--long", type=int, default=110000, help="tokens of each long conversation")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--short-n", type=int, default=3000, help="tokens the short conversations decode")
    ap.add_argument("--n", type=int, default=48, help="tokens of the long conversations' answers")
    ap.add_argument("--engine-args", default="--split-gpus 4 --kv-resident 32768 --mtp 3")
    ap.add_argument("--items", default="beside,ram,alone")
    ap.add_argument("--max-gap", type=float, default=2.0)
    ap.add_argument("--ram-ms", type=float, default=1000.0)
    ap.add_argument("--many", type=int, default=6, help="conversations the 'many' item saves and resumes at once")
    ap.add_argument("--many-ratio", type=float, default=0.75,
                    help="'many' passes under this share of the total read time as its window (serialized: ~1.0)")
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--load-timeout", type=float, default=1200.0)
    ap.add_argument("--compare", nargs=2, type=pathlib.Path)
    a = ap.parse_args()
    if a.compare:
        x, y = (json.loads(p.read_text()) for p in a.compare)
        good = True
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y:
                print(f"SKIP {k}: only in one file")
                continue
            d = SC.first_diff(x[k], y[k])
            print(f"{'PASS' if d < 0 else 'FAIL'} {k}: " + ("identical" if d < 0 else f"first difference at token {d}"))
            good = good and d < 0
        return 0 if good else 1
    if not a.model or not a.exe:
        ap.error("--model and --exe (or --compare)")
    work = a.work or pathlib.Path(f"/data/llm/logs/restore-check-{time.strftime('%Y%m%d-%H%M%S')}")
    work.mkdir(parents=True, exist_ok=True)
    sess = work / "sessions"
    sess.mkdir(exist_ok=True)
    env = dict(os.environ, SAGUARO_NO_LARGEPAGES="1", SAGUARO_Q36_FIXED_SLOTS="1", SAGUARO_Q36_MTP_BATCH_MAX="0")
    env["CUDA_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"] = a.gpu
    items = set(a.items.split(","))
    u_long, u_prose, u_code, head = SC.turn_prompts()
    body = u_long[3:-2]
    A = long_prompt(u_long[:-2], body, a.long, head)
    B = long_prompt(u_code[:-2], body, a.long, head)
    shorts = [u_prose + head, u_code + head, SC.history([u_prose, u_code], [[NL]], head), u_long + head,
              SC.history([u_code, u_prose], [[NL]], head), SC.history([u_long, u_prose], [[NL]], head)]
    answers, results = {}, []
    log = work / "engine.log"
    base = ["--native", str(a.model), "--max-context", str(a.ctx), "--batch", str(a.parallel), "--session-dir", str(sess),
            "--conversation-cache-min-tokens", "1024"] + a.engine_args.split()

    def nxt(prompt: list, ans: list) -> list:   # the conversation's next turn
        return prompt + [t for t in ans if t not in SC.EOS] + [IM_END, NL] + u_prose + head

    a_ans = None
    if items & {"beside", "ram"}:
        eng = SC.Engine(str(a.exe), base + ["--conversation-cache-mib", "0"], env, log, a.load_timeout)
        r = Run(eng, log)
        print(f"reading A and B ({a.long} tokens each) ...", flush=True)
        r.admit(0, A, a.n)
        r.until_done({0})
        a_ans = list(r.out[0])
        answers["A_first"] = a_ans
        r.admit(1, B, a.n)
        r.until_done({1})
        r.admit(0, shorts[0], 4)   # A and B displaced: with the cache off, only on disk now
        r.admit(1, shorts[1], 4)
        r.until_done({0, 1})
        time.sleep(5.0)            # (the writer: the folder holds both)
        for s in range(2, 6):
            r.admit(s, shorts[s], a.short_n)
        time.sleep(3.0)
        while eng.q.qsize():
            r.line()
        mark = r.log_mark()
        live = [s for s in range(2, 6) if s not in r.done]   # (decoding when the restore was asked for)
        ra = r.admit(0, nxt(A, a_ans), a.n)
        t_end = ra["t_ctx"] or ra["t_badm"]
        # each slot's silence up to the restore's end, or its own end when it finished meanwhile (EOS)
        gaps = {s: max_gap(r.bt.get(s, []), ra["t0"], min(t_end, r.done_t.get(s, t_end))) for s in live}
        toks = {s: sum(1 for t in r.bt.get(s, []) if ra["t0"] < t < t_end) for s in range(2, 6)}
        lg = r.log_since(mark)
        m = re.search(r"read a saved conversation back in ([\d.]+) s beside (\d+) decode windows", lg)
        m2 = re.search(r"read back a saved conversation of (\d+) tokens \(continued at (\d+)\) in ([\d.]+) s", lg)
        took = t_end - ra["t0"]
        worst = max(gaps.values()) if gaps else float("inf")
        if not live:
            print("NOTE beside: no short slot was decoding when the restore came (raise --short-n)")
        SC.ok("beside", ra["src"] == "disk" and worst < a.max_gap,
              f"ctx_source={ra['src']} reused={ra['reused']}; the restore took {took:.1f} s to its context line"
              f" ({m2.group(0) if m2 else 'no read-back line'}; {m.group(0) if m else 'read in line'}); the short slots"
              f" wrote {toks} tokens meanwhile, longest silence {worst:.2f} s (max {a.max_gap}; per slot"
              f" { {k: round(v, 2) for k, v in gaps.items()} }, a slot that ended counted to its end)", results)
        r.until_done({0})
        answers["A_next_disk_beside"] = list(r.out[0])
        for s in range(2, 6):
            if s not in r.done:
                eng.send(f"BSTOP {s}")
        r.until_done(set(range(2, 6)))
        eng.quit()
    if "ram" in items:
        eng = SC.Engine(str(a.exe), base + ["--conversation-cache-mib", "auto"], env, log, a.load_timeout)
        r = Run(eng, log)
        if a_ans is None:
            r.admit(0, A, a.n)
            r.until_done({0})
            a_ans = list(r.out[0])
            answers["A_first"] = a_ans
        else:
            r.admit(0, A, a.n)     # (from the folder: quick)
            r.until_done({0})
        mark = r.log_mark()
        r.admit(0, shorts[0], 4)   # A displaced: parked in RAM
        r.until_done({0})
        parked = re.search(r"conversation cache: parked (\d+) tokens in ([\d.]+) ms", r.log_since(mark))
        budget = re.search(r"conversation cache: (\d+) MiB \(auto: [^\n]*", r.log_since(0))
        mark = r.log_mark()
        rb = r.admit(6 % a.parallel, nxt(A, a_ans), a.n)
        r.until_done({6 % a.parallel})
        lg = r.log_since(mark)
        m = re.search(r"conversation cache: restored (\d+) tokens \(live\) in ([\d.]+) ms[^\n]*", lg)
        ms = float(m.group(2)) if m else float("inf")
        SC.ok("ram", rb["src"] == "ram" and ms < a.ram_ms,
              f"ctx_source={rb['src']} reused={rb['reused']}; {m.group(0) if m else 'no restore line'} (max {a.ram_ms:.0f} ms);"
              f" {parked.group(0) if parked else 'no park line'}; {budget.group(0) if budget else 'no budget line'}", results)
        answers["A_next_ram"] = list(r.out[6 % a.parallel])
        eng.quit()
    if "alone" in items:
        eng = SC.Engine(str(a.exe), base + ["--conversation-cache-mib", "0"], env, log, a.load_timeout)
        r = Run(eng, log)
        if a_ans is None:
            r.admit(0, A, a.n)
            r.until_done({0})
            a_ans = list(r.out[0])
            answers["A_first"] = a_ans
        ra = r.admit(0, nxt(A, a_ans), a.n)
        r.until_done({0})
        answers["A_next_disk_alone"] = list(r.out[0])
        SC.ok("alone", ra["src"] == "disk", f"ctx_source={ra['src']} reused={ra['reused']}", results)
        eng.quit()
    if "many" in items:
        # F10: --many conversations saved (built one at a time, cache off: a displaced one goes straight to disk),
        # the engine restarted, and all of their next turns sent at once - their files read together on the
        # folder's reader pool.  Every conversation has its own prompt length (ctx_prompt) and its own saved token
        # count (sess_tokens), so each context line and each read is attributed to its conversation.
        if a.parallel < a.many:
            raise SystemExit(f"many: --parallel {a.parallel} < --many {a.many}: each conversation needs its own slot")

        def rot(lst: list, k: int) -> list:
            k %= len(lst)
            return lst[k:] + lst[:k]

        starts = [u_long[:-2], u_code[:-2], u_prose[:-2]]
        many_ids = [long_prompt(rot(starts, k), rot(body, k * 1013), a.long - k * 997, head) for k in range(a.many)]
        slot_of = {k: k % a.parallel for k in range(a.many)}
        log1 = work / "engine-many-save.log"
        print(f"many: saving {a.many} conversations ...", flush=True)
        eng = SC.Engine(str(a.exe), base + ["--conversation-cache-mib", "0"], env, log1, a.load_timeout)
        r = Run(eng, log1)
        ans: dict = {}
        for k in range(a.many):
            s = slot_of[k]
            r.admit(s, many_ids[k], a.n)
            r.until_done({s})
            ans[k] = list(r.out[s])
            r.admit(s, shorts[k % len(shorts)], 4)   # displaced: with the cache off, straight to disk
            r.until_done({s})
            time.sleep(5.0)                          # (the writer: the folder holds it)
        eng.quit()
        # the restart: every conversation comes back from the folder, nothing is held in RAM
        log2 = work / "engine-many-reload.log"
        eng = SC.Engine(str(a.exe), base + ["--conversation-cache-mib", "0"], env, log2, a.load_timeout)
        r = Run(eng, log2)
        gpu = GpuIdle(a.gpu)
        gpu.start()
        n_info = len(eng.info)
        res: dict = {}
        for k in range(a.many):
            s = slot_of[k]
            r.done.discard(s)
            r.out[s] = []
            res[s] = {"k": k, "t0": time.time(), "src": None, "reused": None, "t_ctx": None}
            eng.send(f"BGEN {s} {a.n} " + ",".join(map(str, nxt(many_ids[k], ans[k]))))
        t_first = min(v["t0"] for v in res.values())
        exp_prompt = {slot_of[k]: len(nxt(many_ids[k], ans[k])) for k in range(a.many)}
        ctx_disk = 0
        while not set(slot_of.values()) <= r.done:
            ln, f = r.line()
            for i in eng.info[n_info:]:
                m = re.search(r"ctx_source=(\S+) ctx_reused=(\d+) ctx_prompt=(\d+)", i)
                if m:
                    if m.group(1) == "disk":
                        ctx_disk += 1
                    pr = int(m.group(3))
                    open_s = [s for s in res if res[s]["t_ctx"] is None]
                    hit = min(open_s, key=lambda s: abs(exp_prompt[s] - pr), default=None)
                    if hit is not None and abs(exp_prompt[hit] - pr) <= 64:   # (the six differ by >= 997)
                        res[hit]["src"], res[hit]["reused"], res[hit]["t_ctx"] = m.group(1), int(m.group(2)), time.time()
            n_info = len(eng.info)
            if f and f[0] == "BADM" and len(f) > 2 and int(f[1]) in res and f[2] != "1":
                r.done.add(int(f[1]))   # refused: it re-reads from 0, not a restore - the item fails on src below
        gpu.stop()
        t_ctxs = [v["t_ctx"] for v in res.values() if v["t_ctx"] is not None]
        span = (max(t_ctxs) - t_first) if t_ctxs else float("inf")
        t_win = max(t_ctxs) if t_ctxs else t_first
        # the folder's read events, attributed by the saved token count
        reads = []
        for i in eng.info:
            m = re.search(r"sess_event=read sess_tokens=(\d+) sess_bytes=(\d+) sess_ms=(\d+) sess_why=(\w+)", i)
            if m:
                reads.append({"tokens": int(m.group(1)), "ms": int(m.group(3)), "why": m.group(4), "conv": None})
        exp_tokens = {len(many_ids[k]) + len(ans[k]): k for k in range(a.many)}
        for rd in reads:
            ks = [k for t, k in exp_tokens.items() if abs(t - rd["tokens"]) <= 300]
            if len(ks) == 1:
                rd["conv"] = ks[0]
        read_secs = sum(rd["ms"] for rd in reads) / 1000.0
        pre = sum(1 for rd in reads if rd["why"] == "prefetch")
        ratio = span / read_secs if read_secs > 0 else float("inf")
        idle = gpu.idle_s(t_first, t_win)
        disk = sum(1 for v in res.values() if v["src"] == "disk")
        parts = []
        for v in sorted(res.values(), key=lambda v: v["k"]):
            rd = next((x for x in reads if x["conv"] == v["k"]), None)
            ts = r.bt.get(slot_of[v["k"]])
            to_ctx = "?" if v["t_ctx"] is None else "%.1fs" % (v["t_ctx"] - v["t0"])
            ttft = "?" if not ts else "%.1fs" % (ts[0] - v["t0"])
            rd_s = "-" if rd is None else "%.1fs %s" % (rd["ms"] / 1000.0, rd["why"])
            parts.append("M%d slot %d: src=%s reused=%s to-ctx=%s ttft=%s read=%s"
                         % (v["k"], slot_of[v["k"]], v["src"], v["reused"], to_ctx, ttft, rd_s))
        SC.ok("many", disk == a.many and ratio < a.many_ratio,
              "%d/%d resumed from disk (ctx_source=disk lines: %d); the %d sent at once: first send to last context"
              " line %.1f s over %.1f s of reads (ratio %.2f, passes under %.2f; serialized reads give ~1.00); %d of"
              " %d read(s) on the pool; cards all under 10 %% for %s; %s"
              % (disk, a.many, ctx_disk, a.many, span, read_secs, ratio, a.many_ratio, pre, len(reads),
                 "n/a" if idle is None else "%.0f of %.0f s" % (idle, t_win - t_first), "; ".join(parts)), results)
        for k in range(a.many):
            answers["M%d_next_disk_many" % k] = list(r.out.get(slot_of[k], []))
        eng.quit()
    for k in ("A_next_disk_beside", "A_next_ram"):
        if k in answers and "A_next_disk_alone" in answers:
            d = SC.first_diff(answers[k], answers["A_next_disk_alone"])
            print(f"{'SAME' if d < 0 else 'DIFF'} {k} vs A_next_disk_alone: "
                  + ("identical" if d < 0 else f"first difference at token {d} (batch shape: other slots decoding)"))
    (work / "answers.json").write_text(json.dumps(answers))
    print(f"answers: {work / 'answers.json'}; engine log: {log}")
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
