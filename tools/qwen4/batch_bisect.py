#!/usr/bin/env python3
"""tools/qwen4/batch_bisect.py - two conversations at once on the runtime driver (--serve --batch 2, BGEN slots), the
engine driven straight (no server), under switches that turn the merged pieces off one at a time.  Per arm: both
prompts sent at once, then a staggered pair (the second BGEN while the first decodes: its read beside a decode
window); PASS when both finish within --timeout, else HANG (the engine is killed; its stderr tail is printed - with
the `trace` arm the watchdog names the stage still running).

    batch_bisect.py --model SHARD1.gguf [--exe build-hip/qfn/saguaro-qfn] [--gpu 0] [--arms base,kvf32,...] [--n 64]

Arms: base (as served_smoke writes it), kvf32 (SAGUARO_Q36_KV=f32 + SAGUARO_Q36_KV_VMM=0: 1.2.9's K/V), novmm
(SAGUARO_Q36_KV_VMM=0 only), nopark (--conversation-cache-mib 0: the saves' RAM parking off; no --session-dir is
given anyway), nomtpb (SAGUARO_Q36_MTP_BATCH_MAX=0), rw0 (SAGUARO_Q36_READ_WINDOWS=0: no decode windows between a
read's chunks), fixed (SAGUARO_Q36_FIXED_SLOTS=1: no expert-slot moves), nograph (--no-graph), spill
(--kv-resident 4096 at --ctx), noturn (SAGUARO_Q36_TURN_POINT=0: the saves' read is not split at the
turn boundary for a restore point), all (kvf32 + nopark + nomtpb), trace (SAGUARO_Q36_MTP_TRACE=2 --no-graph: every
layer's stage synchronized and named, a watchdog after 10 s).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import random
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import q36_serve as QS   # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARMS = {
    "base": ({}, []),
    "kvf32": ({"SAGUARO_Q36_KV": "f32", "SAGUARO_Q36_KV_VMM": "0"}, []),
    "novmm": ({"SAGUARO_Q36_KV_VMM": "0"}, []),
    "nopark": ({}, ["--conversation-cache-mib", "0"]),
    "nomtpb": ({"SAGUARO_Q36_MTP_BATCH_MAX": "0"}, []),
    "rw0": ({"SAGUARO_Q36_READ_WINDOWS": "0"}, []),
    "fixed": ({"SAGUARO_Q36_FIXED_SLOTS": "1"}, []),
    "nograph": ({}, ["--no-graph"]),
    "spill": ({}, ["--kv-resident", "4096"]),
    "all": ({"SAGUARO_Q36_KV": "f32", "SAGUARO_Q36_KV_VMM": "0", "SAGUARO_Q36_MTP_BATCH_MAX": "0",
             "SAGUARO_Q36_TURN_POINT": "0"},
            ["--conversation-cache-mib", "0"]),
    "noturn": ({"SAGUARO_Q36_TURN_POINT": "0"}, []),
    "trace": ({"SAGUARO_Q36_MTP_TRACE": "2"}, ["--no-graph"]),
}


def with_timeout(fn, timeout: float):
    box = {}

    def run():
        try:
            box["r"] = fn()
        except BaseException as e:   # noqa: BLE001 - reported
            box["e"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return box, t.is_alive()


def staggered(eng: QS.Engine, prompts: list, n: int, timeout: float) -> dict:
    """BGEN 0, its first BT, then BGEN 1 (its read beside slot 0's decode windows); both to their BDONE."""
    eng.send(f"BGEN 0 {n} {','.join(map(str, prompts[0]))}")
    done, sent1, toks = 0, False, [0, 0]
    t0 = time.time()
    while done < 2:
        line = eng.get(timeout - (time.time() - t0))
        f = line.split()
        if not f:
            continue
        if f[0] == "BT":
            toks[int(f[1])] += 1
            if not sent1:
                eng.send(f"BGEN 1 {n} {','.join(map(str, prompts[1]))}")
                sent1 = True
        elif f[0] == "BADM" and f[2] == "0":
            done += 1
        elif f[0] == "BDONE":
            done += 1
        elif f[0] == "ERR":
            raise SystemExit(line)
    return {"tokens": toks}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--exe", default=str(ROOT / "build-t4" / "saguaro-qfn"))
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--prompt", type=int, default=600, help="prompt tokens (random ids)")
    ap.add_argument("--extra", default="", help="more engine args for every arm, e.g. \"--split-gpus 4\"")
    ap.add_argument("--arms", default="base,noturn,kvf32,novmm,nopark,nomtpb,rw0,fixed,nograph,all")
    ap.add_argument("--timeout", type=float, default=120.0)
    a = ap.parse_args()
    rng = random.Random(7)
    # (a chat's shape: the last <|im_start|> 3 tokens from the end - the saves' turn-boundary restore point splits the
    #  read there, as a served chat request's does)
    prompts = [[rng.randrange(1000, 150000) for _ in range(a.prompt - 3)] + [248045, 77091, 198] for _ in range(4)]
    summary = []
    for arm in a.arms.split(","):
        envx, extra = ARMS[arm]
        env = dict(os.environ, SAGUARO_NO_LARGEPAGES="1", **envx)
        if a.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"] = a.gpu
        cmd = [a.exe, "--serve", "--native", a.model, "--max-context", str(a.ctx), "--batch", "2"] + extra + a.extra.split()
        print(f"== {arm}: {' '.join(f'{k}={v}' for k, v in envx.items())} {' '.join(cmd)}", flush=True)
        eng = QS.Engine(cmd, env)
        res = []
        for kind, fn in (("together", lambda: eng.batch(prompts[:2], a.n, timeout=a.timeout)),
                         ("staggered", lambda: staggered(eng, prompts[2:], a.n, a.timeout))):
            t0 = time.time()
            box, hung = with_timeout(fn, a.timeout + 5)
            if hung or "e" in box:
                why = "HANG" if hung else f"ERROR {box['e']}"
                print(f"   {kind}: {why} after {time.time() - t0:.0f} s; engine stderr tail:", flush=True)
                for line in eng.err[-25:]:
                    print(f"     {line}")
                res.append(f"{kind} {why.split()[0]}")
                break
            print(f"   {kind}: PASS in {time.time() - t0:.1f} s", flush=True)
            res.append(f"{kind} PASS")
        try:
            eng.p.kill()
            eng.p.wait(timeout=30)
        except Exception:   # noqa: BLE001
            pass
        summary.append(f"{arm}: {', '.join(res)}")
        time.sleep(3)
    print("\n".join(["summary:"] + summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
