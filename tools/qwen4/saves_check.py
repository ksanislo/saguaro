#!/usr/bin/env python3
"""tools/qwen4/saves_check.py - saved conversations, restore points and pause / priority on the Qwen4 runtime driver (the
q36 engine behind saguaro-qfn / strata-q36), on a card.  Greedy throughout; one PASS / FAIL line an item.

Engine items (the engine protocol straight, one engine at a time on --gpu):
  points    one engine: turn 1, then turn 2 whose history renders the reply otherwise (its <think></think> dropped, as
            chat templates do): turn 2 goes on from turn 1's restore point (the DONE's reuse = the turn boundary)
  restart   engine A (--session-dir D): turns 1 and 2, QUIT (the saves flushed); engine B (same D): turn 3 - the
            conversation read back from disk, turn 3's answer token-identical to an unbroken engine C's (turns 1-3, no
            folder); prefix reuse: B's restore + read time vs a cold read of turn 3 whole
  pause     on engine C: an answer PAUSEd after --cut tokens and continued (prompt + what it wrote) = the unbroken answer
  pause-dropped  the server's continuation: the token written after the cut dropped, the prompt = the held conversation
            exactly - nothing read (the kept logits go on), identical
  park      on engine C: an answer cut, another conversation in between (its session parks the first in RAM, its kept
            logits with it), the first continued the server's way - identical, from RAM, nothing read
Served items (--served: serve/server.py on --port, the setup's config shape, "parallel" --parallel (default 1); the
solo references go through the same server and batch width; the expert slots fixed - said on an INFO line):
  priority  a low-priority long answer, a high-priority question sent while it runs: the question finishes first, the long
            answer then finishes token-identical to its solo run (the cut, the park and the restore all on the way)
  fair      two normal answers at once with SAGUARO_FAIR_SLICE_S=2: both progress in turns, both identical to solo
  disk      a conversation over the API, the server restarted, the next turn: the request line says "from disk"

    saves_check.py --model SHARD1.gguf [--exe build-t4/saguaro-qfn] [--gpu 0] [--ctx 16384] [--n 96] [--cut 24]
                   [--items points,restart,pause,park] [--engine-args '--kv-resident 4096 --split-gpus 2'] [--served --port 8091 --tokenizer DIR] [--mtp 3] [--dry-run]

SAGUARO_Q36_FIXED_SLOTS=1 is set for every engine here: a model that does not fit the card runs hybrid, and expert slots
that move with the traffic change the arithmetic (CPU vs GPU experts) - an unbroken and a restored run must place the
experts alike to be compared token for token.  Exit 0 when every item passes.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROMPTS = pathlib.Path(__file__).with_name("mtp_check_prompts.json")
IM_START, IM_END, NL, ASSISTANT, THINK, UNTHINK, NLNL = 248045, 248046, 198, 74455, 248068, 248069, 271
EOS = {248046, 248044}


class Engine:
    """One engine process on the line protocol (READY / GEN / T / DONE / PAUSE / QUIT)."""

    def __init__(self, exe: str, args: list, env: dict, log: pathlib.Path, timeout: float):
        self.log = open(log, "a")
        self.p = subprocess.Popen([exe, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, text=True, bufsize=1, env=env)
        self.q: queue.Queue = queue.Queue()
        self.info: list = []
        threading.Thread(target=self._pump, daemon=True).start()
        end = time.time() + timeout
        while True:
            line = self.get(max(1.0, end - time.time()))
            if line is None:
                raise SystemExit(f"the engine ended before READY (see {log})")
            if line.startswith("READY"):
                self.ready = line.split()
                break

    def _pump(self):
        for line in self.p.stdout:
            line = line.rstrip("\n")
            if line.startswith("INFO "):
                self.info.append(line)
                continue
            self.q.put(line)
        self.q.put(None)

    def get(self, timeout: float = 900.0):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            raise SystemExit("the engine said nothing for %.0f s" % timeout)

    def send(self, line: str):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def gen(self, ids: list, n: int, pause_after: int | None = None, word: str = "PAUSE") -> dict:
        mark = len(self.info)
        self.send(f"GEN {n} " + ",".join(map(str, ids)))
        out, resume, sent = [], None, False
        while True:
            line = self.get()
            if line is None:
                raise SystemExit("the engine ended mid-request")
            if line.startswith("ERR"):
                raise SystemExit(f"engine: {line}")
            if line.startswith("RESUME "):
                resume = int(line.split()[1])
            elif line.startswith("T "):
                out.append(int(line.split()[1]))
                if pause_after is not None and len(out) >= pause_after and not sent:
                    self.send(word)
                    sent = True
            elif line.startswith("DONE "):
                f = line.split()
                return {"tokens": out, "finish": f[5], "prompt_ms": float(f[3]), "decode_ms": float(f[4]),
                        "reuse": int(f[8]), "resume": resume, "info": self.info[mark:]}

    def quit(self, timeout: float = 120.0):
        try:
            self.send("STOP")
            self.send("QUIT")
            self.p.wait(timeout=timeout)
        except Exception:   # noqa: BLE001
            self.p.kill()
            self.p.wait()
        self.log.close()


def turn_prompts() -> tuple:
    """Three user turns (chat-template ids, thinking off) from mtp_check's prompts: ~2.6K tokens of docs, prose, code."""
    d = json.loads(PROMPTS.read_text())

    def user(ids):   # [<|im_start|> user \n ... <|im_end|> \n]
        end = ids.index(IM_END)
        return ids[:end + 2]
    head = [IM_START, ASSISTANT, NL, THINK, NLNL, UNTHINK, NLNL]   # the generation prompt, thinking off
    return user(d["long"]), user(d["prose"]), user(d["code"]), head


def history(users: list, answers: list, head: list) -> list:
    """The prompt of turn len(answers) + 1 as a chat template renders it: past replies WITHOUT their <think></think>
    (the reply the engine wrote held them: the next turn diverges at the reply's start - a restore point's case)."""
    ids = []
    for i, u in enumerate(users[:len(answers) + 1]):
        ids += u
        if i < len(answers):
            body = [t for t in answers[i] if t not in EOS]
            ids += [IM_START, ASSISTANT, NL] + body + [IM_END, NL]
    return ids + head


def ok(name: str, good: bool, why: str, results: list):
    results.append(good)
    print(f"{'PASS' if good else 'FAIL'} {name}: {why}", flush=True)


def first_diff(a: list, b: list) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def engine_items(a, env, work: pathlib.Path, results: list):
    items = set(a.items.split(","))
    if not items & {"points", "restart", "pause", "park"}:
        return
    base = ["--native", str(a.model), "--max-context", str(a.ctx), "--conversation-cache-mib", "4096"]
    if a.mtp:
        base += ["--mtp", a.mtp]
    base += a.engine_args.split()
    users_all = turn_prompts()
    users, head = list(users_all[:3]), users_all[3]
    log = work / "engine.log"

    def start(extra):
        return Engine(str(a.exe), base + extra, env, log, a.load_timeout)

    # ---- C: the unbroken reference (no folder): turns 1..3, then pause and park on the same engine
    t0 = time.time()
    C = start([])
    print(f"engine C ready in {time.time() - t0:.0f} s ({' '.join(C.ready)})", flush=True)
    ans = []
    refs = []
    for k in range(3):
        r = C.gen(history(users, ans, head), a.n)
        refs.append(r)
        ans.append(r["tokens"])
    if "points" in items:
        p2 = history(users, ans[:1], head)
        turn_at = max(i for i in range(len(history(users, [], head))) if history(users, [], head)[i] == IM_START)
        r2 = refs[1]
        good = r2["reuse"] == turn_at
        ok("points", good, f"turn 2 went on from {r2['reuse']} of {len(p2)} prompt tokens (turn 1's restore point is at "
           f"{turn_at}; the reply's start renders otherwise); read {r2['prompt_ms']:.0f} ms", results)
    if "pause" in items:
        prompt = history(users, [], head)
        whole = C.gen(prompt, a.n)["tokens"]
        cut = C.gen(prompt, a.n, pause_after=a.cut)
        rest = C.gen(prompt + cut["tokens"], a.n - len(cut["tokens"])) if cut["finish"] == "cancel" else {"tokens": [], "reuse": 0}
        joined = cut["tokens"] + rest["tokens"]
        d = first_diff(joined, whole)
        good = cut["finish"] == "cancel" and d < 0 and rest["reuse"] == len(prompt) + len(cut["tokens"]) - 1
        ok("pause", good, f"paused at {len(cut['tokens'])} tokens ({cut['finish']}), continued with "
           f"{rest['reuse']} reused of {len(prompt) + len(cut['tokens'])}; joined answer "
           f"{'identical' if d < 0 else f'differs at token {d}'} ({len(joined)} tokens)", results)
    if "pause" in items:
        # the server's way: what the engine wrote after the cut is dropped, the continuation is prompt + the kept
        # tokens - exactly the conversation the engine holds (nothing to read: the kept logits go on)
        prompt = history(users, [], head)
        whole = C.gen(prompt, a.n)["tokens"]
        cut = C.gen(prompt, a.n, pause_after=a.cut, word="STOP")
        kept = cut["tokens"][:-1]
        rest = C.gen(prompt + kept, a.n - len(kept)) if cut["finish"] == "cancel" else {"tokens": [], "reuse": 0, "prompt_ms": 0}
        joined = kept + rest["tokens"]
        d = first_diff(joined, whole)
        good = cut["finish"] == "cancel" and d < 0 and rest["reuse"] == len(prompt) + len(kept)
        ok("pause-dropped", good, f"cut at {len(cut['tokens'])}, continued with the last token dropped: reused "
           f"{rest['reuse']} of {len(prompt) + len(kept)} (read {rest['prompt_ms']:.0f} ms); joined answer "
           f"{'identical' if d < 0 else f'differs at token {d}'}", results)
    if "park" in items:
        prompt = history(users, [], head)
        whole = C.gen(prompt, a.n)["tokens"]
        cut = C.gen(prompt, a.n, pause_after=a.cut, word="STOP")
        # another conversation takes the session: the first one parks (with --batch N every free session first: N others)
        import re as _re
        nb = int(_re.search(r"--batch\s+(\d+)", a.engine_args).group(1)) if _re.search(r"--batch\s+(\d+)", a.engine_args) else 1
        # (each with its own first token: a shared prefix would continue in one session - every one must take another)
        others = [C.gen(([1000 + k] if k else []) + users[2] + head, 16) for k in range(max(1, nb))]
        other = {"info": [x for o in others for x in o["info"]]}
        kept = cut["tokens"][:-1]                # (as the server continues a cut answer: its last token dropped)
        rest = C.gen(prompt + kept, a.n - len(kept))
        joined = kept + rest["tokens"]
        d = first_diff(joined, whole)
        parked = any("sess_event=parked" in x for x in other["info"])
        back = [x for x in rest["info"] if "sess_event=restored" in x and "sess_why=ram" in x]
        good = d < 0 and parked and bool(back) and rest["reuse"] == len(prompt) + len(kept)
        ok("park", good, f"cut at {len(cut['tokens'])}, parked={parked}, restored from RAM={bool(back)} "
           f"({back[0].split('sess_ms=')[1].split()[0] + ' ms' if back else '-'}), reused {rest['reuse']}; joined answer "
           f"{'identical' if d < 0 else f'differs at token {d}'}", results)
    C.quit()
    if "restart" not in items:
        return
    # ---- A: turns 1 and 2 into a folder, QUIT; B: the same folder, turn 3
    sdir = work / "sessions"
    shutil.rmtree(sdir, ignore_errors=True)
    A = start(["--session-dir", str(sdir)])
    ansA = []
    for k in range(2):
        ansA.append(A.gen(history(users, ansA, head), a.n)["tokens"])
    A.quit()
    same12 = ansA == ans[:2]
    files = sorted(p.name for p in sdir.glob("*.q36log"))
    B = start(["--session-dir", str(sdir)])
    p3 = history(users, ans[:2], head)
    r3 = B.gen(p3, a.n)
    B.quit()
    back = [x for x in r3["info"] if "sess_event=restored" in x and "sess_why=disk" in x]
    src = [x for x in r3["info"] if "ctx_source=" in x]
    d = first_diff(r3["tokens"], refs[2]["tokens"])
    good = d < 0 and bool(back) and r3["reuse"] > 0 and same12
    ok("restart", good, f"folder {files}; turn 3 after the restart: {src[0] if src else 'no ctx line'}, reused "
       f"{r3['reuse']} of {len(p3)}, answer {'identical' if d < 0 else f'differs at token {d}'} to the unbroken run"
       f"{'' if same12 else ' (turns 1-2 of engine A differ from engine C: the placement is not fixed?)'}", results)
    # prefix reuse timing: the restore + read of turn 3 against a cold read of the whole prompt
    D = start([])
    cold = D.gen(p3, 1)
    D.quit()
    rest_ms = float(back[0].split("sess_ms=")[1].split()[0]) if back else float("nan")
    print(f"INFO prefix reuse: turn 3 ({len(p3)} tokens) after the restart: read back {rest_ms:.0f} ms + read "
          f"{r3['prompt_ms']:.0f} ms ({len(p3) - r3['reuse']} new tokens); cold, whole: {cold['prompt_ms']:.0f} ms", flush=True)


# ------------------------------------------------------------------------------------------------ served
def post(port: int, body: dict, timeout: float = 900.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "off"}
LONG_Q = "Write a detailed, numbered list of 30 practical tips for keeping a vegetable garden healthy."
LONG_Q2 = "Write a detailed, numbered list of 30 practical tips for writing clear technical documentation."
SHORT_Q = "What is the capital of Italy? One word."


def stream(port: int, q: str, n: int, prio: str | None, marks: list, tag: str) -> str:
    body = {"model": "qwen4", "messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": n,
            "stream": True, **THINK_OFF}
    if prio:
        body["priority"] = prio
    text = ""
    with post(port, body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ch = json.loads(line[5:])["choices"]
            if ch:
                piece = (ch[0].get("delta") or {}).get("content") or ""
                if piece:
                    text += piece
                    marks.append((time.time(), tag, len(text)))
    marks.append((time.time(), tag + ":end", len(text)))
    return text


def served_items(a, env, work: pathlib.Path, results: list):
    tok = a.tokenizer or work / "tokenizer"
    if a.tokenizer is None:
        subprocess.run([sys.executable, str(ROOT / "tools" / "strata_tokenizer.py"), "--gguf", str(a.model), "--out",
                        str(work)], check=True, cwd=str(ROOT))
        tpl = ROOT / "tools" / "qwen4" / "chat_template.jinja"
        if tpl.exists():
            shutil.copy(tpl, tok / "chat_template.jinja")
    sdir = work / "served-sessions"
    shutil.rmtree(sdir, ignore_errors=True)
    args = ["--native", str(a.model), "--max-context", str(a.ctx), "--session-dir", str(sdir),
            "--conversation-cache-mib", "4096"]
    if a.mtp:
        args += ["--mtp", a.mtp]
    args += a.engine_args.split()
    cfg = {"exe": str(a.exe), "args": args, "env": {k: env[k] for k in ("SAGUARO_NO_LARGEPAGES", "SAGUARO_Q36_FIXED_SLOTS")},
           "cwd": str(ROOT / "engines" / "qfn"), "tokenizer": str(tok), "model_name": "Qwen4-saves-check",
           "arch": "qwen4exp", "gpu": [int(x) for x in a.gpu.split(",")], "port": a.port, "log": str(work / "server.log")}
    if a.parallel > 1:   # (the solo references go through the same batch width as the arms)
        cfg["parallel"] = a.parallel
    cfg_path = work / "qwen4-saves.json"
    log = work / "server.log"

    def log_mark() -> int:
        return log.stat().st_size if log.exists() else 0

    def continuations(mark: int) -> str:
        """What the engine read for each request since `mark` (a cut answer's continuation must read nothing: its
        prompt is the conversation it left, the kept logits go on); and whether the expert slots were fixed."""
        text = log.read_text(errors="replace")[mark:] if log.exists() else ""
        reads = re.findall(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read", text)
        reads += [(m[0], m[1], m[2]) for m in re.findall(r"takes a prompt of (\d+) tokens = (\d+) reused \+ (\d+) read", text)]
        return " ".join(f"{n}={u}+{r}" for n, u, r in reads)
    cfg_path.write_text(json.dumps(cfg, indent=1))

    def up(extra_env=None):
        e = dict(os.environ, **(extra_env or {}))
        out = open(work / "server.out", "a")
        p = subprocess.Popen([sys.executable, str(ROOT / "serve" / "server.py"), "--config", str(cfg_path), "--port",
                              str(a.port), "--host", "127.0.0.1"], cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True, env=e)
        t0 = time.time()
        while time.time() - t0 < a.load_timeout:
            if p.poll() is not None:
                raise SystemExit(f"the server exited ({p.returncode}); see {work / 'server.out'}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5) as r:
                    if r.status == 200:
                        return p, out
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(2)
        raise SystemExit("the server was not ready in time")

    def down(p, out):
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=90)
        except Exception:   # noqa: BLE001
            os.killpg(p.pid, signal.SIGKILL)
        out.close()

    items = set(a.items.split(","))
    p, out = up({"SAGUARO_FAIR_SLICE_S": "2"})
    try:
        solo_long = stream(a.port, LONG_Q, 300, None, [], "solo")
        solo_long2 = stream(a.port, LONG_Q2, 300, None, [], "solo")
        solo_short = stream(a.port, SHORT_Q, 32, None, [], "solo")
        fixed = "slots stay as placed" in log.read_text(errors="replace") if log.exists() else False
        print(f"INFO served: expert slots fixed: {fixed}; parallel {a.parallel}", flush=True)
        if "priority" in items:
            m0 = log_mark()
            marks: list = []
            res = {}
            th = threading.Thread(target=lambda: res.__setitem__("long", stream(a.port, LONG_Q, 300, "low", marks, "long")))
            th.start()
            while not any(m[1] == "long" for m in marks):
                time.sleep(0.1)
            time.sleep(2.0)
            res["short"] = stream(a.port, SHORT_Q, 32, "high", marks, "short")
            th.join()
            short_end = next(m[0] for m in marks if m[1] == "short:end")
            long_end = next(m[0] for m in marks if m[1] == "long:end")
            good = short_end < long_end and res["long"] == solo_long and res["short"] == solo_short
            ok("priority", good, f"the high question ended {long_end - short_end:.1f} s before the low answer; low answer "
               f"{'identical' if res['long'] == solo_long else 'DIFFERENT at char ' + str(first_diff(res['long'], solo_long))}"
               f" to its solo run, high answer {'identical' if res['short'] == solo_short else 'DIFFERENT'}; engine reads "
               f"(prompt=reused+read): {continuations(m0)}", results)
        if "fair" in items:
            m0 = log_mark()
            marks = []
            res = {}
            qs = {"a": LONG_Q, "b": LONG_Q2}
            ths = [threading.Thread(target=lambda k=k: res.__setitem__(k, stream(a.port, qs[k], 300, None, marks, k)))
                   for k in ("a", "b")]
            for t in ths:
                t.start()
                time.sleep(0.5)
            for t in ths:
                t.join()
            # both progressed before either ended: a fair slice let the second one in
            ends = {k: next(m[0] for m in marks if m[1] == k + ":end") for k in ("a", "b")}
            first_end = min(ends.values())
            both = all(any(m[1] == k and m[0] < first_end for m in marks) for k in ("a", "b"))
            good = both and res["a"] == solo_long and res["b"] == solo_long2
            ok("fair", good, f"both answers moved before the first ended: {both}; identical to solo: "
               f"{res['a'] == solo_long} ({first_diff(res['a'], solo_long)}), {res['b'] == solo_long2} "
               f"({first_diff(res['b'], solo_long2)}); engine reads (prompt=reused+read): {continuations(m0)}", results)
        if "disk" in items:
            msgs = [{"role": "user", "content": "Name three rivers in Europe, one line."}]
            with post(a.port, {"model": "qwen4", "messages": msgs, "temperature": 0, "max_tokens": 64, **THINK_OFF}) as r:
                first = json.loads(r.read())["choices"][0]["message"]["content"]
            msgs += [{"role": "assistant", "content": first}, {"role": "user", "content": "And three in Asia?"}]
    finally:
        down(p, out)
    if "disk" in items:
        mark = (work / "server.out").stat().st_size
        p, out = up()
        try:
            with post(a.port, {"model": "qwen4", "messages": msgs, "temperature": 0, "max_tokens": 64, **THINK_OFF}) as r:
                second = json.loads(r.read())["choices"][0]["message"]["content"]
        finally:
            down(p, out)
        text = (work / "server.out").read_text(errors="replace")[mark:]
        hit = [x for x in text.splitlines() if "from disk" in x]
        ok("disk", bool(hit) and bool(second), f"after the server restart: {hit[0].strip() if hit else 'no from-disk line'}",
           results)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, required=True, help="the Qwen4 GGUF (shard 1)")
    ap.add_argument("--exe", type=pathlib.Path, default=ROOT / "build-t4" / "saguaro-qfn", help="saguaro-qfn (or strata-q36)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--n", type=int, default=96, help="tokens an answer")
    ap.add_argument("--cut", type=int, default=24, help="the pause / park cut after this many tokens")
    ap.add_argument("--mtp", default=None, help="drafting (3, or the MTP GGUF): the identity items stay greedy")
    ap.add_argument("--engine-args", default="", help="more engine flags, e.g. '--kv-resident 4096' (the spill), "
                    "'--split-gpus 2' (with --gpu 0,1), '--batch 2'")
    ap.add_argument("--items", default="points,restart,pause,park,priority,fair,disk")
    ap.add_argument("--served", action="store_true", help="also the served items (serve/server.py on --port)")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--parallel", type=int, default=1, help="served: the config's \"parallel\" (the engine's --batch)")
    ap.add_argument("--tokenizer", type=pathlib.Path, default=None)
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    work = a.work or pathlib.Path(tempfile.mkdtemp(prefix="qwen4-saves-"))
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SAGUARO_NO_LARGEPAGES="1", SAGUARO_Q36_FIXED_SLOTS="1")
    if a.gpu:
        env["CUDA_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"] = a.gpu
    users_all = turn_prompts()
    print(f"work {work}; prompts: turn 1 {len(history(list(users_all[:3]), [], users_all[3]))} tokens; "
          f"exe {a.exe}; items {a.items}{' + served' if a.served else ''}", flush=True)
    if a.dry_run:
        return 0
    results: list = []
    engine_items(a, env, work, results)
    if a.served:
        served_items(a, env, work, results)
    print(f"saves check: {'PASS' if results and all(results) else 'FAIL'} ({sum(results)}/{len(results)}; logs in {work})")
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
