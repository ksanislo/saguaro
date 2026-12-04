#!/usr/bin/env python3
"""tools/qwen4/split_check.py - a Qwen4 MoE on one card against the same file split across 2 and 4 (--split-gpus N),
on the runtime driver (strata-q36). A card test for the manager: it uses the GPUs it is given (CUDA_VISIBLE_DEVICES).

Per card count:
  greedy  - --tokens <a fixed prompt> --n GEN with the full logits dumped: the split's greedy text against the one-card
            run's, near-tie aware (crosscheck.draft_same: a first split where the one-card run's top two are closer
            than the rows' rounding so far is a near-tie - GPU vs CPU expert rounding differs - not an error)
  solo    - --bench-pp READ --bench-tg TG: the READ-token prompt read and the decode tok/s (median of the 3 reps)
  chats   - --batch 2 --bench-batch 2: two conversations decoding together (tok/s in all) and session 0 batched vs alone
  experts - the share of the routed experts in VRAM (the engine's "split experts" / "hybrid experts" lines) and the
            share of the batch entries the GPUs computed (its exit line)

    split_check.py --model /opt/llm/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \\
        [--exe build-t4/strata-q36] [--gpus 0,1,2,3] [--cards 1,2,4] [--ctx 16384] [--gen 64] [--read 8192] [--dry-run]

Exit 0: every split's greedy text equals the one-card text up to a near-tie and every run finished.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shlex
import statistics
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from crosscheck import draft_same  # noqa: E402

PROMPT = [int(x) for x in np.random.default_rng(7).integers(1000, 150000, 200)]


def run(cmd: list, env: dict, timeout: float, dry: bool) -> tuple[int, str, str]:
    print("$ " + " ".join(f"{k}={v}" for k, v in env.items() if k == "CUDA_VISIBLE_DEVICES") + " " + shlex.join(cmd),
          flush=True)
    if dry:
        return 0, "", ""
    p = subprocess.run(cmd, env={**os.environ, **env}, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        print(p.stderr[-3000:], file=sys.stderr)
    return p.returncode, p.stdout, p.stderr


def expert_share(err: str) -> str:
    """The engine's own lines: the VRAM share of the experts, and the batch entries the GPUs computed."""
    out = []
    m = re.search(r"split experts: ([\d.]+) of ([\d.]+) GiB in VRAM \((\d+)%\)", err)
    if m:
        out.append(f"experts in VRAM {m.group(3)}% ({m.group(1)} of {m.group(2)} GiB)")
    elif "every routed expert in VRAM" in err:
        out.append("experts in VRAM 100%")
    else:
        m = re.search(r"hybrid experts: (\d+) of (\d+) per layer in VRAM", err)
        if m:
            out.append(f"experts in VRAM {100 * int(m.group(1)) / int(m.group(2)):.0f}% ({m.group(1)} of {m.group(2)} a layer)")
    m = re.findall(r"hybrid experts: \d+ of \d+ batch entries on the GPU \(([\d.]+)%\)", err)
    if m:
        out.append(f"entries on the GPUs {m[-1]}%, the rest on the CPU pool")
    plan = re.findall(r"split GPU (\d+) \(.*?\): layers (\d+) \.\. (\d+)", err)
    if plan:
        out.append("layers " + " | ".join(f"GPU{g}: {a}-{b}" for g, a, b in plan))
    return "; ".join(out) or "-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", default=str(ROOT / "build-t4" / "strata-q36"))
    ap.add_argument("--gpus", default="0,1,2,3", help="the cards to use, in order (the first n for n cards)")
    ap.add_argument("--cards", default="1,2,4", help="card counts to run (the first is the reference)")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--read", type=int, default=8192, help="the prompt read's tokens (--bench-pp)")
    ap.add_argument("--tg", type=int, default=128, help="decode tokens of the speed runs")
    ap.add_argument("--extra", default="", help="more engine args for every run")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    counts = [int(c) for c in a.cards.split(",")]
    if max(counts) > len(gpus):
        ap.error(f"--cards {a.cards} needs {max(counts)} GPUs, --gpus gives {len(gpus)}")
    flag = "--model" if pathlib.Path(a.exe).name.startswith("strata-q36") else "--native"
    base = [a.exe, flag, a.model, "--max-context", str(a.ctx)] + shlex.split(a.extra)
    work = pathlib.Path(tempfile.mkdtemp(prefix="split_check-"))
    vocab, ref, ok, rows = None, None, True, []
    for n in counts:
        env = {"CUDA_VISIBLE_DEVICES": ",".join(gpus[:n]), "SAGUARO_QWEN4_PATH": "runtime"}
        split = ["--split-gpus", str(n)] if n > 1 else []
        dump = work / f"logits-{n}.f32"
        rc, out, err = run(base + split + ["--tokens", ",".join(map(str, PROMPT)), "--n", str(a.gen),
                                           "--dump-full-logits", str(dump)], env, a.timeout, a.dry_run)
        r = {"n": n, "greedy": "-", "solo": "-", "read": "-", "chats": "-", "batch": "-", "experts": expert_share(err)}
        if rc != 0:
            ok = False
            r["greedy"] = f"FAILED (exit {rc})"
        elif not a.dry_run:
            gen = [int(t) for t in re.search(r"gen:(.*)", out).group(1).split()]
            raw = np.fromfile(dump, dtype="<f4")
            vocab = vocab or raw.size // len(gen)
            lg = raw.reshape(-1, vocab)
            if ref is None:
                ref = (gen, lg)
                r["greedy"] = "reference"
            else:
                same, note = draft_same(ref[1], lg)
                equal = gen == ref[0]
                r["greedy"] = "identical" if equal else (("near-tie" if same else "DIFFERS") + note)
                ok = ok and same
        rc, out, err2 = run(base + split + ["--bench-pp", str(a.read), "--bench-tg", str(a.tg)], env, a.timeout,
                            a.dry_run)
        if rc == 0 and not a.dry_run:
            reps = re.findall(r"bench \d+: pp\d+ ([\d.]+) tok/s, tg\d+ ([\d.]+) tok/s", out)
            if reps:
                r["read"] = f"{statistics.median(float(p) for p, _ in reps):.0f}"
                r["solo"] = f"{statistics.median(float(t) for _, t in reps):.1f}"
            r["experts"] = expert_share(err2) if r["experts"] == "-" else r["experts"]
        elif rc != 0:
            ok = False
        rc, out, _ = run(base + split + ["--batch", "2", "--bench-batch", "2", "--bench-pp", "256", "--bench-tg",
                                         str(a.tg)], env, a.timeout, a.dry_run)
        if rc == 0 and not a.dry_run:
            m = re.search(r"bench batch \d+: tg\d+ ([\d.]+) tok/s in all", out)
            c = re.search(r"bench batch check: session 0 batched vs alone: (\w+) \((\d+) of (\d+)", out)
            r["chats"] = m.group(1) if m else "?"
            r["batch"] = f"{c.group(1)} ({c.group(2)}/{c.group(3)})" if c else "?"
        elif rc != 0:
            ok = False
        rows.append(r)
        print(f"  {n} card(s): greedy {r['greedy']}; decode solo {r['solo']} tok/s, 2 chats {r['chats']} tok/s in all "
              f"(batched vs alone: {r['batch']}); {a.read}-token read {r['read']} tok/s; {r['experts']}", flush=True)
    print("\n| cards | greedy vs 1 card | decode solo | 2 chats (all) | read " + str(a.read) + " | experts |")
    print("| :-: | :-- | --: | --: | --: | :-- |")
    for r in rows:
        print(f"| {r['n']} | {r['greedy']} | {r['solo']} | {r['chats']} | {r['read']} | {r['experts']} |")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
