#!/usr/bin/env python3
"""tools/qwen4/read_check.py - the prompt read's kernels against the old ones in the same binary, on a card.

Arms (environment switches of one strata-q36):
  old   SAGUARO_Q36_SEL_PER_HEAD=1 SAGUARO_Q36_GDN_RG=16   (a block per query head; GDN 16 row groups)
  sel   SAGUARO_Q36_SEL_TC=0 SAGUARO_Q36_GDN_RG=16         (the FP32 KV-head blocks: must be BITWISE old)
  gdn   SAGUARO_Q36_SEL_TC=0                               (+ GDN in one wave where the card needs it: KL vs old)
  new   defaults                                           (+ the tensor-core selected-cell attention, sm_70+: KL)

A --prompt-token read of real text (docs/*.md, the model's tokenizer; past the indexer's 2048-cell budget, so the
selected-cell attention runs in the prompt chunks), then --forced teacher-forced tokens; every forced row's logits
dumped.  With --bench: --bench-pp 2048 and 8192 for old and new, SAGUARO_Q36_PROFILE=1 (the stage table on stderr is
saved next to the logits).

    read_check.py --model .../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf [--exe build-t4/strata-q36] [--gpu 0]
                  [--extra "--split-gpus 4"] [--bench]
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kv_check import kl_stats, spill_ids  # noqa: E402

ARMS = {"old": {"SAGUARO_Q36_SEL_PER_HEAD": "1", "SAGUARO_Q36_GDN_RG": "16"},
        "sel": {"SAGUARO_Q36_SEL_TC": "0", "SAGUARO_Q36_GDN_RG": "16"},
        "gdn": {"SAGUARO_Q36_SEL_TC": "0"},
        "new": {}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", default="build-t4/strata-q36")
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES")
    ap.add_argument("--extra", default="", help="more engine arguments (e.g. --split-gpus 4)")
    ap.add_argument("--prompt-tokens", type=int, default=6144)
    ap.add_argument("--forced", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = pathlib.Path(a.out or tempfile.mkdtemp(prefix="read_check-"))
    out.mkdir(parents=True, exist_ok=True)
    ids = spill_ids(a.model, a.prompt_tokens + a.forced)
    (out / "prompt.txt").write_text(",".join(map(str, ids[:a.prompt_tokens])))
    (out / "forced.txt").write_text(",".join(map(str, ids[a.prompt_tokens:a.prompt_tokens + a.forced])))
    base = [a.exe, "--model", a.model, "--max-context", str(a.ctx)] + shlex.split(a.extra)
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu, SAGUARO_QWEN4_PATH="runtime")
    for arm, sw in ARMS.items():
        cmd = base + ["--tokens", f"@{out / 'prompt.txt'}", "--force", f"@{out / 'forced.txt'}",
                      "--dump-full-logits", str(out / f"logits-{arm}.f32")]
        p = subprocess.run(cmd, capture_output=True, text=True, env=dict(env0, **sw))
        (out / f"logits-{arm}.log").write_text(p.stderr)
        if p.returncode != 0:
            print(f"{arm}: FAILED ({p.returncode}), see {out / f'logits-{arm}.log'}")
            return 1
        m = re.search(r"prompt (\d+) tokens in ([\d.]+) ms", p.stderr)
        print(f"{arm}: prompt read {m.group(2) if m else '?'} ms")
    ok = True
    for arm in ("sel", "gdn", "new"):
        same = (out / "logits-old.f32").read_bytes() == (out / f"logits-{arm}.f32").read_bytes()
        k = kl_stats(out / "logits-old.f32", out / f"logits-{arm}.f32")
        print(f"{arm} vs old: {'BITWISE identical' if same else 'differs'}; KL mean {k['mean']:.2e} p99 {k['p99']:.2e} "
              f"max {k['max']:.2e}, top-1 {k['top1'] * 100:.1f} % over {k['rows']} rows")
        if arm == "sel" and not same:
            ok = False
    if a.bench:
        for arm in ("old", "new"):
            for pp in (2048, 8192):
                p = subprocess.run(base + ["--bench-pp", str(pp), "--bench-tg", "0"], capture_output=True, text=True,
                                   env=dict(env0, SAGUARO_Q36_PROFILE="1", **ARMS[arm]))
                (out / f"bench-{arm}-pp{pp}.log").write_text(p.stdout + p.stderr)
                reps = re.findall(r"bench \d+: pp\d+ ([\d.]+) tok/s", p.stdout)
                print(f"bench {arm} pp{pp}: {' / '.join(reps) or 'FAILED'} tok/s  (stage table: {out}/bench-{arm}-pp{pp}.log)")
    print(f"files: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
