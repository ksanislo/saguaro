#!/usr/bin/env python3
"""tools/qwen4/metal_mtp_check.py - MTP drafting on the Mac engine (saguaro-qwen4-metal --serve), engine level.

Per arm (off: no --mtp; D: --mtp D, the model file's block; or --mtp-gguf FILE with --spec D) one engine, the same
prompts in turn as requests alone (GEN): code, prose and chat, thinking off and on (Qwen4's chat template), and with
--long tools/qwen4/mtp_check_prompts.json's ~2.6K-token read.  Prints each answer's decode tok/s and the drafts
accepted / offered (DONE's fields 6 / 7), then whether every drafting arm's greedy text is the "off" arm's.

    metal_mtp_check.py --model SHARD1.gguf [--arms off,1,2,3] [--n 256] [--ctx 262144] [--long] [--mtp-gguf FILE]
                       [--keys "temperature=1.0 top_p=0.95 top_k=20 seed=7"] [--exe build-metal/qwen4/saguaro-qwen4-metal]

Take the Mac's GPU lock first (one model at a time).  Exit 0 when every greedy drafting arm's text is identical to off.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
sys.path.insert(0, str(ROOT / "tools"))
from q36_serve import Engine, solo_rate  # noqa: E402

PROMPTS = {
    "code": "Write a Python function that merges overlapping intervals in a list of (start, end) tuples, with type hints, "
            "a docstring and a few unit tests using unittest.",
    "prose": "Write a short story (about 400 words) about a lighthouse keeper who finds a message in a bottle.",
    "chat": "Hey! I'm trying to decide between learning Rust or Go for backend work. What would you suggest and why? "
            "Keep it friendly.",
}


def chat_ids(tok, text: str, think: bool) -> list:
    """Qwen4's chat template, one user turn; thinking off closes an empty think block."""
    s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n" if think else "<think>\n\n</think>\n\n")
    return tok.encode(s, parse_special=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", default=str(ROOT / "build-metal" / "qwen4" / "saguaro-qwen4-metal"))
    ap.add_argument("--tokenizer", default=None, help="the tokenizer folder (default: saguaro-qwen4/tokenizer by the model)")
    ap.add_argument("--arms", default="off,1,2,3")
    ap.add_argument("--mtp-gguf", default=None, help="draft from the MTP GGUF (--spec D per arm)")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--ctx", default="262144")
    ap.add_argument("--kv", default="q8_0")
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--keys", default="", help="request keys (sampled runs: the texts are not compared)")
    ap.add_argument("--json", default=None, help="write every answer here")
    a = ap.parse_args()
    import strata_tokenizer as ST
    tdir = pathlib.Path(a.tokenizer) if a.tokenizer else pathlib.Path(a.model).resolve().parents[1] / "saguaro-qwen4" / "tokenizer"
    tok = ST.Tokenizer.from_dir(tdir)
    prompts = [(f"{k}-think{int(th)}", chat_ids(tok, PROMPTS[k], th)) for th in (False, True) for k in PROMPTS]
    if a.long:
        prompts.append(("long", json.loads((ROOT / "tools" / "qwen4" / "mtp_check_prompts.json").read_text())["long"]))
    res: dict = {}
    for arm in a.arms.split(","):
        cmd = [a.exe, "--serve", "--native", a.model, "--max-context", a.ctx, "--kv", a.kv]
        if arm != "off":
            cmd += ["--mtp", a.mtp_gguf, "--spec", arm] if a.mtp_gguf else ["--mtp", arm]
        e = Engine(cmd, dict(os.environ))
        e.solo(prompts[0][1][:8], 4)   # (the first decode makes the kernels)
        tot_t = tot_s = tot_a = tot_o = 0
        for name, ids in prompts:
            r = e.solo(ids, a.n, a.keys)
            rate = solo_rate(r)
            res.setdefault(arm, {})[name] = {"tokens": r["tokens"], "tps": rate, "acc": r["accepted"], "off": r["offered"]}
            tot_t += len(r["tokens"]) - 1
            tot_s += (len(r["tokens"]) - 1) / rate if rate else 0
            tot_a += r["accepted"]
            tot_o += r["offered"]
            print(f"{arm:>4} {name:14} {len(r['tokens']):4} tokens {rate:6.1f} tok/s  drafts accepted {r['accepted']} of "
                  f"{r['offered']}", flush=True)
        e.close()
        print(f"{arm:>4} all            {tot_t / tot_s if tot_s else 0:6.1f} tok/s  drafts accepted {tot_a} of {tot_o} "
              f"({100.0 * tot_a / tot_o if tot_o else 0:.0f}%)", flush=True)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res))
    if a.keys or "off" not in res:
        return 0
    bad = 0
    for arm, rows in res.items():
        if arm == "off":
            continue
        for name, r in rows.items():
            ref = res["off"][name]["tokens"]
            if r["tokens"] != ref:
                i = next((k for k, (x, y) in enumerate(zip(ref, r["tokens"])) if x != y), min(len(ref), len(r["tokens"])))
                print(f"DIFF {arm} {name}: first at token {i} of {len(ref)}")
                bad += 1
    print("greedy identity: " + ("PASS (every drafting arm's text is the off arm's)" if not bad else f"FAIL ({bad})"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
