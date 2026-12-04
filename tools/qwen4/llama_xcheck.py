#!/usr/bin/env python3
"""tools/qwen4/llama_xcheck.py - a real Qwen4 GGUF through the runtime driver (strata-q36) and through llama.cpp master
(CPU, tools/llm_logits_dump.cpp: every position's logits in one ubatch), teacher-forced on the same ids, and the rows
compared (KL, top-1, largest logit difference). The release-day correctness check: llama.cpp's qwen4exp graph is the
reference implementation.

    llama_xcheck.py --model FIRST_SHARD.gguf [--lens 64,2600] [--forced 15] [--work DIR] [--dry-run]

q36 reads prompt P greedily then --force F (rows: after P, after each forced token); llama.cpp's rows P-1 .. P-1+F are
the same positions. Exit 0 when every length's mean KL <= 0.02 and top-1 agreement >= 0.95.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shlex
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import crosscheck  # noqa: E402

LLAMA = pathlib.Path("/data/llm/llama.cpp-qwen4/build-cpu/bin/llm_logits_dump")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, required=True, help="the GGUF (first shard of a split)")
    ap.add_argument("--q36", type=pathlib.Path, default=ROOT / "build-q4-sm75" / "strata-q36")
    ap.add_argument("--llama", type=pathlib.Path, default=LLAMA, help="llm_logits_dump built against llama.cpp master")
    ap.add_argument("--lens", default="64,2600", help="prompt lengths (one past 2051 runs the QSA selection)")
    ap.add_argument("--forced", type=int, default=15, help="teacher-forced tokens after the prompt")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    work = a.work or pathlib.Path(tempfile.mkdtemp(prefix="qwen4-llama-xcheck-"))
    work.mkdir(parents=True, exist_ok=True)
    ok = True
    for n in [int(x) for x in a.lens.split(",") if x]:
        toks = crosscheck.ids(n + a.forced, n)
        prompt, forced = toks[:n], toks[n:]
        q_out, l_out = work / f"q36-{n}.f32", work / f"llama-{n}.f32"
        ctx = str(max(4096, n + a.forced + 64))
        q36 = [str(a.q36), "--model", str(a.model), "--tokens", ",".join(map(str, prompt)), "--force",
               ",".join(map(str, forced)), "--dump-full-logits", str(q_out), "--max-context", ctx, "--no-graph"]
        llama = [str(a.llama), str(a.model), str(l_out)] + [str(t) for t in toks]
        short = lambda c: shlex.join([x if len(x) < 100 else x[:50] + "..." for x in c[:12]]) + (" ..." if len(c) > 12 else "")
        print(f"== prompt {n} + {a.forced} forced\n  runtime: {short(q36)}\n  llama:   {short(llama)}")
        if a.dry_run:
            continue
        subprocess.run(q36, check=True, env=dict(os.environ, SAGUARO_QWEN4_PATH="runtime"), stdout=subprocess.DEVNULL)
        subprocess.run(llama, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdout=subprocess.DEVNULL)
        r = np.fromfile(q_out, dtype="<f4").reshape(-1, a.vocab)
        lr = np.fromfile(l_out, dtype="<f4").reshape(-1, a.vocab)[n - 1:n - 1 + len(r)]
        kls, top1, mx = [], 0, 0.0
        for x, y in zip(r.astype(np.float64), lr.astype(np.float64)):
            px = np.exp(x - x.max()); px /= px.sum()
            py = np.exp(y - y.max()); py /= py.sum()
            kls.append(float(np.sum(py * (np.log(py + 1e-30) - np.log(px + 1e-30)))))
            top1 += int(np.argmax(x) == np.argmax(y))
            mx = max(mx, float(np.max(np.abs(x - y))))
        agree = top1 / max(1, len(kls))
        good = float(np.mean(kls)) <= 0.02 and agree >= 0.95
        ok = ok and good
        print(f"  {len(kls)} rows: KL(llama || q36) mean {np.mean(kls):.5f} max {np.max(kls):.5f}, top-1 {agree:.3f}, "
              f"max |dlogit| {mx:.3f} -> {'AGREE' if good else 'DIFFER'}")
    if not a.dry_run:
        print("llama.cpp cross-check:", "PASS" if ok else "FAIL", f"(logits in {work})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
