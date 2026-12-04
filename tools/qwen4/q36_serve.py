"""tools/qwen4/q36_serve.py - a client of the runtime driver's engine protocol (strata-q36 / saguaro-qfn --serve), for the
card scripts: one engine process, requests alone (GEN: the solo path, speculative steps) or in batch slots (BGEN: the
decode windows every active slot shares), every token line timed on arrival.

    eng = Engine([exe, "--model", gguf, "--serve", "--batch", "4", "--mtp", "3"], env)
    r = eng.solo(ids, max_new)                      # {"tokens", "times", "accepted", "offered", "decode_ms"}
    rs = eng.batch([ids0, ids1], max_new)           # per slot: {"tokens", "times"}; plus the engine's acceptance lines
    eng.close()
"""
from __future__ import annotations

import queue
import re
import subprocess
import threading
import time


class Engine:
    def __init__(self, cmd: list, env: dict, ready_timeout: float = 900.0):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  env=env, bufsize=1)
        self.q: queue.Queue = queue.Queue()
        self.err: list = []
        threading.Thread(target=self._read, args=(self.p.stdout, self.q), daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()
        t0 = time.time()
        while True:
            line = self.get(ready_timeout - (time.time() - t0))
            if line.startswith("READY"):
                break
        self.ready_s = time.time() - t0

    @staticmethod
    def _read(f, q):
        for line in f:
            q.put((time.time(), line.rstrip("\n")))
        q.put((time.time(), None))

    def _read_err(self):
        for line in self.p.stderr:
            self.err.append(line.rstrip("\n"))

    def get(self, timeout: float) -> str:
        try:
            _, line = self.q.get(timeout=max(1.0, timeout))
        except queue.Empty:
            raise SystemExit("the engine went silent:\n" + "\n".join(self.err[-40:]))
        if line is None:
            raise SystemExit("the engine exited:\n" + "\n".join(self.err[-60:]))
        return line

    def get_t(self, timeout: float):
        try:
            t, line = self.q.get(timeout=max(1.0, timeout))
        except queue.Empty:
            raise SystemExit("the engine went silent:\n" + "\n".join(self.err[-40:]))
        if line is None:
            raise SystemExit("the engine exited:\n" + "\n".join(self.err[-60:]))
        return t, line

    def send(self, line: str):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def solo(self, ids: list, max_new: int, keys: str = "", timeout: float = 1800.0) -> dict:
        """A request alone (GEN): its tokens, their arrival times, the DONE line's drafts accepted / offered."""
        self.send(f"GEN {max_new} {keys + ' ' if keys else ''}{','.join(map(str, ids))}")
        toks, times = [], []
        while True:
            t, line = self.get_t(timeout)
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
                times.append(t)
            elif line.startswith("DONE"):
                f = line.split()
                return {"tokens": toks, "times": times, "decode_ms": float(f[4]), "finish": f[5],
                        "accepted": int(f[6]), "offered": int(f[7])}
            elif line.startswith("ERR"):
                raise SystemExit(line)

    def batch(self, prompts: list, max_new: int, keys: str = "", timeout: float = 1800.0) -> dict:
        """Every prompt in its own batch slot (BGEN 0, 1, ..), sent at once; the slots decode together until each is done.
        Returns {"slots": [{"tokens", "times", "finish"}], "acc": {slot: (accepted, offered)}}."""
        n = len(prompts)
        n_err = len(self.err)
        for s, ids in enumerate(prompts):
            self.send(f"BGEN {s} {max_new} {keys + ' ' if keys else ''}{','.join(map(str, ids))}")
        out = [{"tokens": [], "times": [], "finish": None} for _ in range(n)]
        admitted, done = 0, 0
        while done < n:
            t, line = self.get_t(timeout)
            f = line.split()
            if not f:
                continue
            if f[0] == "T" and admitted < n:      # a slot's first token (its prompt's last logits), before its BADM
                out[admitted]["tokens"].append(int(f[1]))
                out[admitted]["times"].append(t)
            elif f[0] == "BADM":
                if f[2] == "0":                    # done at once (an end token or max_new 1)
                    out[int(f[1])]["finish"] = "at once"
                    done += 1
                admitted += 1
            elif f[0] == "BT":
                s = int(f[1])
                out[s]["tokens"].append(int(f[2]))
                out[s]["times"].append(t)
            elif f[0] == "BDONE":
                out[int(f[1])]["finish"] = f[3]
                done += 1
            elif f[0] == "ERR":
                raise SystemExit(line)
        time.sleep(0.3)   # (the acceptance lines come on stderr right after BDONE)
        acc = {}
        for l in self.err[n_err:]:
            m = re.search(r"slot (\d+): (\d+) of (\d+) (?:MTP proposals|drafts) accepted", l)
            if m:
                acc[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
        return {"slots": out, "acc": acc}

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
            self.p.wait()


def together_rate(slots: list) -> tuple:
    """(tokens per second of all slots together, per slot) over the span every slot was decoding: from the last slot's
    first token to the first slot's last token."""
    live = [s for s in slots if len(s["times"]) >= 2]
    if not live:
        return 0.0, 0.0
    t0 = max(s["times"][0] for s in live)
    t1 = min(s["times"][-1] for s in live)
    if t1 <= t0:
        return 0.0, 0.0
    n = sum(sum(1 for t in s["times"] if t0 < t <= t1) for s in live)
    return n / (t1 - t0), n / (t1 - t0) / len(live)


def solo_rate(r: dict) -> float:
    """Decode tokens per second of a request alone (after its first token)."""
    ts = r["times"]
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) >= 2 and ts[-1] > ts[0] else 0.0
