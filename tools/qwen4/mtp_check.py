#!/usr/bin/env python3
"""tools/qwen4/mtp_check.py - Qwen4 MTP drafting on the runtime driver: the same prompt greedily without drafts, with
the model file's own MTP block (--mtp N) and with the MTP GGUF (--mtp-gguf FILE); the texts must match (a near-tie
flip is reported with its position, not hidden) and each drafting run's acceptance rate is printed.

    mtp_check.py --model SHARD1.gguf [--mtp-gguf MTP.gguf] [--drafts 3] [--n 200] [--prompt-ids ID,ID,...] [--dry-run]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
# llama.cpp master's tokens of: user "Write a short paragraph about the history of the bicycle.", assistant, thinking off
PROMPT = ("248045,846,198,7734,264,2716,13901,883,279,3712,314,279,33828,13,248046,198,248045,74455,198,248068,271,"
          "248069,271")


def run(cmd: list) -> tuple[list, str]:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"{' '.join(cmd[:3])} ... failed ({p.returncode}):\n{p.stderr[-2000:]}")
    gen = [int(x) for line in p.stdout.splitlines() if line.startswith("gen:") for x in re.findall(r"-?\d+", line)]
    m = re.findall(r"MTP \d+ drafts: (\d+) of (\d+) accepted", p.stderr)
    return gen, (f"{m[-1][0]} of {m[-1][1]} accepted ({100.0 * int(m[-1][0]) / max(1, int(m[-1][1])):.0f}%)" if m else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp-gguf", default=None)
    ap.add_argument("--q36", default=str(ROOT / "build-mtp-sm75" / "strata-q36"))
    ap.add_argument("--drafts", type=int, default=3)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--prompt-ids", default=PROMPT)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    base = [a.q36, "--model", a.model, "--tokens", a.prompt_ids, "--n", str(a.n), "--max-context", str(a.ctx)]
    arms = [("plain", base), ("in-file MTP block", base + ["--mtp", str(a.drafts)])]
    if a.mtp_gguf:
        arms.append(("MTP GGUF", base + ["--mtp", str(a.drafts), "--mtp-gguf", a.mtp_gguf]))
    if a.dry_run:
        for name, cmd in arms:
            print(f"{name}: {' '.join(cmd)}")
        return 0
    ref, _ = run(arms[0][1])
    print(f"plain: {len(ref)} tokens")
    ok = True
    for name, cmd in arms[1:]:
        gen, acc = run(cmd)
        same = gen == ref
        first = next((i for i, (x, y) in enumerate(zip(gen, ref)) if x != y), None)
        ok = ok and same and bool(acc)
        print(f"{name}: drafts {acc or 'NOT REPORTED'}; text {'identical' if same else f'differs from token {first}'}")
    print("MTP check:", "PASS" if ok else "FAIL (a near-tie flip shows as a late first difference; look at both texts)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
