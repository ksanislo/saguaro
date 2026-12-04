#!/usr/bin/env python3
"""tools/qwen4/readpipe_check.py - the pipelined prompt read (q36 on --split-gpus) on the cards: exact, faster, and the
decoding slots beside it.  One binary, its switches as arms:

  old   SAGUARO_Q36_READ_PIPE=0 SAGUARO_Q36_MMQ_SYNC=1 SAGUARO_Q36_READ_SHARE=0   (the serial read of 1.2.13)
  new   defaults                                                                  (pipelined, no per-layer sync)

  exact   a --prompt-tokens read of real text + --forced teacher-forced rows, every row's logits dumped: old vs new at the
          same chunk must be BITWISE identical (and the greedy text with it)
  speed   --bench-pp for each read length x chunk x arm (nvidia-smi dmon runs beside: the cards busy together)
  beside  --serve --batch 4: three slots decode long answers, then a fourth slot reads a long prompt; the slots' tok/s
          before (their steady speed: --warm tokens after the admissions, then a --before-s window) and during the read,
          the read's own tok/s, and each slot's tokens against the first arm's; per --arms entry (old, between - the
          windows between chunks, per SAGUARO_Q36_READ_SHARE / _GAP_MS - beside: the decode twins, beside-eager)

    readpipe_check.py --model .../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --exe build-rp/saguaro-qfn \\
        [--extra "--split-gpus 4 --mtp 3 --kv-resident 32768"] [--only exact,speed,beside] [--out DIR]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kv_check import kl_stats, spill_ids  # noqa: E402
from q36_serve import Engine  # noqa: E402

OLD = {"SAGUARO_Q36_READ_PIPE": "0", "SAGUARO_Q36_MMQ_SYNC": "1", "SAGUARO_Q36_READ_SHARE": "0",
       "SAGUARO_Q36_READ_BESIDE": "0"}
NEW: dict = {}


def run(cmd, env, log):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    log.write_text(p.stdout + p.stderr)
    return p


def exact(a, base, env0, out) -> bool:
    ok = True
    ids = spill_ids(a.model, max(a.exact_tokens) + a.forced)
    for n in a.exact_tokens:
        (out / f"prompt{n}.txt").write_text(",".join(map(str, ids[:n])))
        (out / f"forced{n}.txt").write_text(",".join(map(str, ids[n:n + a.forced])))
        for chunk in a.chunks:
            files = {}
            for arm, sw in (("old", OLD), ("new", NEW)):
                f = out / f"logits-{n}-c{chunk}-{arm}.f32"
                t0 = time.time()
                p = run(base + ["--tokens", f"@{out / f'prompt{n}.txt'}", "--force", f"@{out / f'forced{n}.txt'}",
                                "--dump-full-logits", str(f)], dict(env0, SAGUARO_Q36_CHUNK=str(chunk), **sw),
                        out / f"logits-{n}-c{chunk}-{arm}.log")
                if p.returncode != 0:
                    print(f"exact {n} chunk {chunk} {arm}: FAILED ({p.returncode}), see the .log")
                    return False
                files[arm] = f
                print(f"exact {n} chunk {chunk} {arm}: {time.time() - t0:.1f} s (load included)")
            same = files["old"].read_bytes() == files["new"].read_bytes()
            k = kl_stats(files["old"], files["new"])
            print(f"exact {n} chunk {chunk}: new vs old {'BITWISE identical' if same else 'DIFFERS'}; KL max {k['max']:.2e}, "
                  f"top-1 {k['top1'] * 100:.1f} % over {k['rows']} rows")
            ok = ok and same
    return ok


def speed(a, base, env0, out):
    for n in a.speed_tokens:
        for chunk in a.chunks:
            for arm, sw in (("old", OLD), ("new", NEW)):
                tag = f"pp{n}-c{chunk}-{arm}"
                dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "u", "-d", "1"], stdout=open(out / f"dmon-{tag}.txt", "w"),
                                        stderr=subprocess.DEVNULL)
                try:
                    p = run(base + ["--bench-pp", str(n), "--bench-tg", "0"], dict(env0, SAGUARO_Q36_CHUNK=str(chunk), **sw),
                            out / f"bench-{tag}.log")
                finally:
                    dmon.terminate()
                    dmon.wait()
                reps = re.findall(r"bench \d+: pp\d+ ([\d.]+) tok/s", p.stdout)
                print(f"speed {tag}: {' / '.join(reps) or 'FAILED'} tok/s   (dmon: {out / f'dmon-{tag}.txt'}; "
                      f"{busy_together(out / f'dmon-{tag}.txt')})")


def busy_together(path) -> str:
    """dmon's sm% rows (one row a card a second): the mean number of cards over 50 % busy in the same second, over the
    seconds any card was."""
    samples, cur, first = [], [], None
    for ln in pathlib.Path(path).read_text().splitlines():
        f = ln.split()
        if len(f) < 2 or f[0].startswith("#") or not f[0].isdigit():
            continue
        if first is None:
            first = f[0]
        if f[0] == first and cur:
            samples.append(cur)
            cur = []
        cur.append(int(f[1]) if f[1].isdigit() else 0)
    if cur:
        samples.append(cur)
    rows = [sum(1 for s in v if s > 50) for v in samples if any(s > 50 for s in v)]
    return f"{sum(rows) / len(rows):.2f} cards busy together on average" if rows else "no busy seconds"


def steady_rate(times: dict, t_from: float, warm: int, window_s: float, t_end: float):
    """The slots' steady decode rate before t_end: per slot tok/s over the last window_s seconds before t_end, counted
    only once every slot has `warm` tokens after t_from (the admissions done, its first windows behind it).  (rate a slot,
    the window's start) - None until the slots were warm for the whole window.  (1.2.14's counted the 5 s before a read
    sent after the first 60 tokens: ~20 tokens a slot over 5 s, ~4 tok/s whatever the slots' speed.)"""
    warm_at = []
    for v in times.values():
        after = [x for x in v if x > t_from]
        if len(after) < warm:
            return None
        warm_at.append(after[warm - 1])
    lo = t_end - window_s
    if max(warm_at) > lo:
        return None
    n = sum(1 for v in times.values() for x in v if lo < x <= t_end)
    return n / len(times) / (t_end - lo), lo


def first_diff(a: list, b: list):
    """The first index where two token lists differ over their common length (None: the same)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


BESIDE_ARMS = {
    "old": ("1.2.13: serial read, 1 window a chunk, chunk 1024", dict(OLD, SAGUARO_Q36_CHUNK="1024")),
    "between": ("1.2.14: pipelined read, windows between its chunks", {"SAGUARO_Q36_READ_BESIDE": "0"}),
    "beside": ("decode twins beside the read", {}),
    "beside-eager": ("decode twins beside the read, no CUDA graphs", {"SAGUARO_Q36_BESIDE_GRAPHS": "0"}),
}


def beside(a, base, env0, out):
    ids = spill_ids(a.model, a.beside_tokens + 3 * 600)
    prompts = [ids[i * 600:(i + 1) * 600] for i in range(3)]
    long_ids = ids[1800:1800 + a.beside_tokens]
    arms = []
    for arm in a.arms:
        name, sw = BESIDE_ARMS[arm]
        if arm == "between":   # (its windows' share and gap: the switches that still steer it)
            for share in a.shares:
                for gap in a.gaps:
                    arms.append((f"{arm} share {share} gap {gap} ms", dict(sw, SAGUARO_Q36_READ_SHARE=share,
                                                                         SAGUARO_Q36_READ_GAP_MS=gap)))
        else:
            arms.append((f"{arm} ({name})", sw))
    tokens_of = {}
    for name, sw in arms:
        eng = Engine(base + ["--serve", "--batch", "4"], dict(env0, **sw))
        try:
            for s, p in enumerate(prompts):
                eng.send(f"BGEN {s} {a.answer} {','.join(map(str, p))}")
            times = {0: [], 1: [], 2: []}
            toks = {0: [], 1: [], 2: []}
            admitted, t_adm3, ended = 0, None, []
            t_read0 = t_read1 = None
            read_ms = None
            base_rate = None
            while True:
                t, line = eng.get_t(1800)
                f = line.split()
                if not f:
                    continue
                if f[0] == "BADM":
                    admitted += 1
                    if admitted == 3:
                        t_adm3 = t
                    if admitted == 4:
                        t_read1 = t
                        break
                if f[0] == "BDONE" and int(f[1]) in times and t_read0 is not None:
                    ended.append(int(f[1]))
                if f[0] == "BT" and int(f[1]) in times:
                    times[int(f[1])].append(t)
                    toks[int(f[1])].append(int(f[2]))
                    if t_adm3 is not None and t_read0 is None:
                        r = steady_rate(times, t_adm3, a.warm, a.before_s, t)
                        if r is not None:   # the read, once the slots decode at their steady speed
                            base_rate = r[0]
                            eng.send(f"BGEN 3 1 {','.join(map(str, long_ids))}")
                            t_read0 = time.time()
                if f[0] == "RDONE":
                    m = re.search(r"ms=([\d.]+)", line)
                    read_ms = float(m.group(1)) if m else None
            per = [sum(1 for x in times[s] if t_read0 < x <= t_read1) / max(1e-9, t_read1 - t_read0) for s in times]
            during = sum(per) / len(per)
            wall = t_read1 - t_read0
            print(f"beside [{name}]: the read {a.beside_tokens} tokens in {wall:.1f} s = {a.beside_tokens / wall:.0f} tok/s "
                  f"(engine read_ms {read_ms}); each slot {base_rate:.1f} tok/s before (steady, {a.before_s:.0f} s after "
                  f"{a.warm} tokens), {during:.1f} during ({100 * during / max(1e-9, base_rate):.0f} %; slowest "
                  f"{100 * min(per) / max(1e-9, base_rate):.0f} %)" + (f"; slots {ended} ENDED during the read: "
                                                                      "raise --answer" if ended else ""))
            beside_lines = [x for x in eng.err if "beside the read" in x or "decode beside a read" in x]
            for x in beside_lines[-2:]:
                print(f"    {x}")
            tokens_of[name] = toks
        finally:
            for s in range(4):
                eng.send(f"BSTOP {s}")
            eng.close()
    ref = arms[0][0]
    for name, _ in arms[1:]:
        for s in range(3):
            d = first_diff(tokens_of[ref][s], tokens_of[name][s])
            n = min(len(tokens_of[ref][s]), len(tokens_of[name][s]))
            print(f"beside tokens slot {s}: [{name}] vs [{ref}]: " +
                  (f"the same over {n} tokens" if d is None else f"DIFFER from token {d} of {n} (the batch-shape floor?)"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", default="build-rp/saguaro-qfn")
    ap.add_argument("--gpu", default="0,1,2,3", help="CUDA_VISIBLE_DEVICES")
    ap.add_argument("--extra", default="--split-gpus 4 --mtp 3 --kv-resident 32768")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--only", default="exact,speed,beside")
    ap.add_argument("--exact-tokens", default="8192,65536")
    ap.add_argument("--speed-tokens", default="8192,65536")
    ap.add_argument("--chunks", default="1024,4096,8192")
    ap.add_argument("--forced", type=int, default=32)
    ap.add_argument("--beside-tokens", type=int, default=65536)
    ap.add_argument("--answer", type=int, default=8000, help="max_new of the three decoding slots")
    ap.add_argument("--arms", default="old,between,beside", help="beside arms: " + ",".join(BESIDE_ARMS))
    ap.add_argument("--warm", type=int, default=64, help="beside: tokens each slot decodes after the admissions first")
    ap.add_argument("--before-s", type=float, default=8.0, help="beside: the steady-speed window before the read")
    ap.add_argument("--shares", default="0.25", help="beside, the between arm: SAGUARO_Q36_READ_SHARE values")
    ap.add_argument("--gaps", default="0", help="beside, the between arm: SAGUARO_Q36_READ_GAP_MS values")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.exact_tokens = [int(x) for x in a.exact_tokens.split(",")]
    a.speed_tokens = [int(x) for x in a.speed_tokens.split(",")]
    a.chunks = [int(x) for x in a.chunks.split(",")]
    a.shares = a.shares.split(",")
    a.gaps = a.gaps.split(",")
    a.arms = a.arms.split(",")
    bad = [x for x in a.arms if x not in BESIDE_ARMS]
    if bad:
        ap.error(f"--arms: unknown {bad} (known: {', '.join(BESIDE_ARMS)})")
    out = pathlib.Path(a.out or tempfile.mkdtemp(prefix="readpipe-", dir="/data/llm/logs"))
    out.mkdir(parents=True, exist_ok=True)
    base = [a.exe, "--model", a.model, "--max-context", str(a.ctx)] + shlex.split(a.extra)
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu, SAGUARO_QWEN4_PATH="runtime")
    ok = True
    only = set(a.only.split(","))
    if "exact" in only:
        ok = exact(a, base, env0, out) and ok
    if "speed" in only:
        speed(a, base, env0, out)
    if "beside" in only:
        beside(a, base, env0, out)
    print(f"files: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
