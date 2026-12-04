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

    restore_check.py --model SHARD1.gguf --exe build-q36r/saguaro-qfn [--gpu 0,1,2,3] [--parallel 8] [--long 110000]
                     [--engine-args '--split-gpus 4 --kv-resident 32768 --mtp 3'] [--items beside,ram,alone] [--work DIR]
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
import sys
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
