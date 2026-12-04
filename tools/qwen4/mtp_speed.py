#!/usr/bin/env python3
"""tools/qwen4/mtp_speed.py - Qwen4 MTP drafting speed on the runtime driver (strata-q36 / saguaro-qfn), on a card: decode
tok/s and draft acceptance with and without drafting, a conversation alone and 2 / 4 decoding together, short (~25
tokens, tools/qwen4/mtp_check_prompts.json's prose / code) and long (its ~2.6K-token read) prompts.  What it prints picks
the defaults: the drafts per step, and drafting on or off by default on this card family.

Every arm is one engine (--serve --batch 4, the MTP block loaded in all of them, so VRAM, prompt chunk and expert slots
are the same):
  off      --mtp N --spec 0: the block loaded, no drafts (today's speed beside others; alone too)
  D=d      --mtp N --spec d: drafting, d drafts a step alone; in a batch the engine's cost rule picks per window
           (SAGUARO_Q36_MTP_BATCH_DRAFTS=d with --fixed: d drafts every window, no cost rule)
Per arm and prompt kind: alone (GEN: the server's solo path), then 2 and 4 conversations in batch slots (BGEN) sent
together; a batch's tok/s is all slots' tokens over the span every slot was decoding (and per conversation).  Greedy
unless --temp (the served default for Qwen4 is temperature 1.0: --temp 1 measures what users get).

    mtp_speed.py --model SHARD1.gguf [--mtp 3 | --mtp MTP.gguf] [--drafts 1,2,3] [--n 256] [--chats 1,2,4]
                 [--kinds short,long] [--exe build-t4/strata-q36] [--gpu 0] [--ctx 16384] [--temp 0] [--fixed]
                 [--repeat 2] [--extra "..."] [--dry-run]

Run on an idle machine (no other GPU or CPU load: the hybrid mode's CPU experts make CPU contention a decode-speed
effect).  Arms run in turn, --repeat rounds in rotated order (the box drifts over a session; docs/BENCHMARKING.md).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from q36_serve import Engine, solo_rate, together_rate  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROMPTS = pathlib.Path(__file__).with_name("mtp_check_prompts.json")


def prompts_of(kind: str, n: int, P: dict) -> list:
    """n prompts of a kind, each its own conversation (a different last user token run, so no slot reuses another's)."""
    base = [P["prose"], P["code"]] if kind == "short" else [P["long"]]
    out = []
    for i in range(n):
        ids = list(base[i % len(base)])
        if i >= len(base):   # a variant: the same prompt with a newline more before the assistant turn's start
            k = len(ids) - 1 - ids[::-1].index(248045) if 248045 in ids else len(ids)
            ids = ids[:k] + [198] * (i // len(base)) + ids[k:]
        out.append(ids)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default="3", help="3: the model file's block (blk.40); or the MTP GGUF's path")
    ap.add_argument("--drafts", default="1,2,3")
    ap.add_argument("--n", type=int, default=256, help="tokens to generate per conversation")
    ap.add_argument("--chats", default="1,2,4")
    ap.add_argument("--kinds", default="short,long")
    ap.add_argument("--exe", default=str(ROOT / "build-t4" / "strata-q36"))
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--temp", type=float, default=0.0, help="> 0: sampled requests (temperature, top_k 20, top_p 0.95)")
    ap.add_argument("--fixed", action="store_true", help="in a batch: d drafts every window (no cost rule)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--extra", default="")
    ap.add_argument("--json", default="", help="write every measurement here")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    P = json.loads(PROMPTS.read_text())
    flag = "--model" if pathlib.Path(a.exe).name.startswith("strata-q36") else "--native"
    chats = [int(x) for x in a.chats.split(",")]
    kinds = a.kinds.split(",")
    keys = f"temperature={a.temp} top_k=20 top_p=0.95 seed=7" if a.temp > 0 else ""
    arms = [("off", ["--spec", "0"], {})] + [
        (f"D={d}", ["--spec", str(d)], {"SAGUARO_Q36_MTP_BATCH_DRAFTS": str(d)} if a.fixed else {})
        for d in (int(x) for x in a.drafts.split(","))]
    base_env = dict(os.environ)
    if a.gpu is not None:
        base_env["CUDA_VISIBLE_DEVICES"] = base_env["HIP_VISIBLE_DEVICES"] = a.gpu
    base_env["SAGUARO_Q36_MTP_BATCH_LOG"] = "1"
    results = []
    for rnd in range(a.repeat):
        order = arms[rnd % len(arms):] + arms[:rnd % len(arms)]
        for lab, args, env_add in order:
            cmd = [a.exe, flag, a.model, "--serve", "--batch", str(max(chats + [2])), "--max-context", str(a.ctx),
                   "--mtp", a.mtp] + args + a.extra.split()
            if a.dry_run:
                print(f"{lab}: {' '.join(cmd)}" + (f"  (env {env_add})" if env_add else ""))
                continue
            eng = Engine(cmd, {**base_env, **env_add})
            print(f"[round {rnd + 1}] {lab}: engine ready in {eng.ready_s:.0f} s", flush=True)
            for kind in kinds:
                for n in chats:
                    pr = prompts_of(kind, n, P)
                    if n == 1:
                        r = eng.solo(pr[0], a.n, keys)
                        tps, per = solo_rate(r), solo_rate(r)
                        acc = (r["accepted"], r["offered"])
                    else:
                        b = eng.batch(pr, a.n, keys)
                        tps, per = together_rate(b["slots"])
                        acc = (sum(v[0] for v in b["acc"].values()), sum(v[1] for v in b["acc"].values()))
                    rate = f"{100.0 * acc[0] / acc[1]:.0f}%" if acc[1] else "-"
                    print(f"  {kind:5s} {n} chat{'s' if n > 1 else ' '}: {tps:7.1f} tok/s in all ({per:6.1f} a chat), "
                          f"drafts accepted {acc[0]} of {acc[1]} ({rate})", flush=True)
                    results.append({"round": rnd, "arm": lab, "kind": kind, "chats": n, "tps": tps, "per_chat": per,
                                    "accepted": acc[0], "offered": acc[1]})
            tail = [l for l in eng.err if "drafting windows" in l]
            if tail:
                print("    " + tail[-1])
            eng.close()
            time.sleep(3)
    if a.dry_run:
        return 0
    print("\nmean tok/s in all (x the 'off' arm):")
    for kind in kinds:
        for n in chats:
            def mean(lab):
                xs = [r["tps"] for r in results if r["arm"] == lab and r["kind"] == kind and r["chats"] == n]
                return sum(xs) / len(xs) if xs else 0.0
            off = mean("off")
            cells = [f"off {off:.1f}"] + [f"{lab} {mean(lab):.1f} ({mean(lab) / off:.2f}x)" if off else f"{lab} {mean(lab):.1f}"
                                         for lab, _, _ in arms[1:]]
            print(f"  {kind:5s} {n} chat{'s' if n > 1 else ' '}: " + ", ".join(cells))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
