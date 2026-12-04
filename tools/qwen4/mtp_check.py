#!/usr/bin/env python3
"""tools/qwen4/mtp_check.py - Qwen4 MTP drafting on the runtime driver (strata-q36 / saguaro-qfn), on a card.

Per prompt (tools/qwen4/mtp_check_prompts.json: prose, code, a ~2.6K-token read) the greedy text without drafts and with
D drafts a step.  The no-draft reference keeps the MTP block loaded (--spec 0: the same VRAM, prompt chunk and expert
slots as the drafting runs), so the texts must be identical; a difference is looked up in the reference's logits at its
first position and called a near-tie when the reference's top-2 gap there is below --tie (else FAIL).  Each drafting run
prints its acceptance and decode tok/s against the reference's; the "no block" arm (the config without --mtp) gives the
plain decode speed users get today.

    mtp_check.py --model SHARD1.gguf [--mtp 3 | --mtp MTP.gguf] [--drafts 1,2,3,4] [--n 256] [--prompts prose,code,long]
                 [--exe build-t4/strata-q36] [--gpu 0] [--ctx 8192] [--no-plain] [--dry-run]

Exit 0 when every drafting run's text is identical (or a near-tie) and reported its acceptance.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROMPTS = pathlib.Path(__file__).with_name("mtp_check_prompts.json")
EOS = {248046, 248044}   # <|im_end|>, <|endoftext|> (the text after one is still compared: the CLI decodes --n tokens)


def run(cmd: list, env: dict) -> dict:
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise SystemExit(f"{' '.join(cmd[:3])} ... failed ({p.returncode}):\n{p.stderr[-3000:]}")
    gen = [int(x) for line in p.stdout.splitlines() if line.startswith("gen:") for x in re.findall(r"-?\d+", line)]
    acc = re.findall(r"MTP \d+ drafts: (\d+) of (\d+) accepted", p.stderr)
    tps = re.findall(r"generated in ([\d.]+) ms \(([\d.]+) tok/s\)", p.stderr)
    return {"gen": gen, "acc": (int(acc[-1][0]), int(acc[-1][1])) if acc else None,
            "tps": float(tps[-1][1]) if tps else 0.0, "wall": time.time() - t0, "err": p.stderr}


def top2(path: pathlib.Path, row: int, vocab: int) -> tuple:
    """(top-1 id, its logit, top-2 id, its logit) of row `row` of a --dump-full-logits file."""
    with open(path, "rb") as f:
        f.seek(row * vocab * 4)
        v = struct.unpack(f"<{vocab}f", f.read(vocab * 4))
    i1 = max(range(vocab), key=v.__getitem__)
    i2 = max((i for i in range(vocab) if i != i1), key=v.__getitem__)
    return i1, v[i1], i2, v[i2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the Qwen4 GGUF (shard 1)")
    ap.add_argument("--mtp", default="3", help="3: the model file's block (blk.40); or the MTP GGUF's path")
    ap.add_argument("--drafts", default="3", help="draft counts to try, e.g. 1,2,3,4 (the best one is the setup's)")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--prompts", default="prose,code,long")
    ap.add_argument("--exe", default=str(ROOT / "build-t4" / "strata-q36"), help="strata-q36, or saguaro-qfn")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES for the runs")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--tie", type=float, default=0.05, help="a difference is a near-tie below this top-2 logit gap")
    ap.add_argument("--no-plain", action="store_true", help="skip the arm without the MTP block (speed only)")
    ap.add_argument("--extra", default="", help="more engine args, space-separated")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    prompts = json.loads(PROMPTS.read_text())
    env = dict(os.environ)
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"] = a.gpu
    flag = "--model" if pathlib.Path(a.exe).name.startswith("strata-q36") else "--native"
    drafts = [int(x) for x in a.drafts.split(",") if x.strip()]
    ok = True
    rows = []
    for name in a.prompts.split(","):
        ids = ",".join(str(t) for t in prompts[name])
        head = [a.exe, flag, a.model, "--tokens", ids, "--max-context", str(a.ctx)] + a.extra.split()
        base = head + ["--n", str(a.n)]
        ref_cmd = base + ["--mtp", a.mtp, "--spec", "0"]
        arms = [(f"D={d}", base + ["--mtp", a.mtp, "--spec", str(d)]) for d in drafts]
        if a.dry_run:
            print(f"[{name}, {len(prompts[name])} prompt tokens]")
            print("  reference: " + " ".join(ref_cmd[:4]) + " <ids> " + " ".join(ref_cmd[5:]))
            if not a.no_plain:
                print("  no block: ... " + " ".join(base[5:]))
            for lab, cmd in arms:
                print(f"  {lab}: ... " + " ".join(cmd[5:]))
            continue
        ref = run(ref_cmd, env)
        eos = next((i for i, t in enumerate(ref["gen"]) if t in EOS), None)
        line = f"[{name}] {len(prompts[name])} prompt tokens, {len(ref['gen'])} generated (first end of answer at " \
               f"{eos if eos is not None else '-'}); no drafts (block loaded): {ref['tps']:.1f} tok/s"
        if not a.no_plain:
            plain = run(base, env)
            same = plain["gen"] == ref["gen"]
            line += f"; no block: {plain['tps']:.1f} tok/s, text {'identical' if same else 'differs (another chunk / slots: not a drafting fault)'}"
        print(line, flush=True)
        for lab, cmd in arms:
            r = run(cmd, env)
            gen = r["gen"]
            first = next((i for i, (x, y) in enumerate(zip(gen, ref["gen"])) if x != y), None)
            if first is None and len(gen) != len(ref["gen"]):
                first = min(len(gen), len(ref["gen"]))
            verdict = "identical"
            if first is not None:
                verdict = f"FIRST DIFFERENCE at token {first}"
                with tempfile.TemporaryDirectory() as t:
                    dump = pathlib.Path(t) / "logits.bin"
                    run(head + ["--n", str(first + 1), "--mtp", a.mtp, "--spec", "0", "--dump-full-logits", str(dump)], env)
                    vocab = dump.stat().st_size // 4 // (first + 1)
                    i1, l1, i2, l2 = top2(dump, first, vocab)
                gap = l1 - l2
                tie = gap < a.tie and first < len(gen) and gen[first] == i2
                verdict += f": reference {i1} ({l1:.4f}) vs {i2} ({l2:.4f}), gap {gap:.4f}, drafted run took {gen[first] if first < len(gen) else '-'}" \
                           f" -> {'near-tie' if tie else 'NOT a near-tie'}"
                ok = ok and tie
            if r["acc"] is None:
                ok = False
                accs = "acceptance NOT REPORTED (drafting off? see the engine's lines)"
            else:
                acc, off = r["acc"]
                accs = f"{acc} of {off} drafts accepted ({100.0 * acc / max(1, off):.0f}%)"
            speed = f"{r['tps']:.1f} tok/s ({r['tps'] / ref['tps']:.2f}x)" if ref["tps"] else f"{r['tps']:.1f} tok/s"
            print(f"  {lab}: {accs}, {speed}; text {verdict}", flush=True)
            rows.append((name, lab, r["acc"], r["tps"], ref["tps"]))
            if r["acc"] is None:
                tail = "\n".join(l for l in r["err"].splitlines() if "MTP" in l or "draft" in l)[-1500:]
                print("    " + tail.replace("\n", "\n    "))
    if a.dry_run:
        return 0
    if len(drafts) > 1:   # the speed-up per draft count, averaged over the prompts
        print("draft count: mean speed-up over the prompts")
        for d in drafts:
            xs = [t / r for (_, lab, _, t, r) in rows if lab == f"D={d}" and r]
            print(f"  D={d}: {sum(xs) / len(xs):.2f}x" if xs else f"  D={d}: -")
    print("MTP check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
