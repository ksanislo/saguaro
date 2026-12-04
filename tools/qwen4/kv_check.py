#!/usr/bin/env python3
"""tools/qwen4/kv_check.py - the runtime driver's int8 K/V cache against its fp32 reference, on a card.

strata-q36 / saguaro-qfn keep Qwen4's attention K/V in int8 (a float scale per 64 values of a head row; the QSA
indexer's raw keys the same) and back it as a conversation fills; SAGUARO_Q36_KV=f32 runs the fp32 reference with the
same binary.  Every arm runs with the same expert placement (--expert-slots, SAGUARO_Q36_KV_HOLD=0) so only the cache
differs.  Four parts (--parts, any subset):

  kl      the ~2.6K-token read of mtp_check_prompts.json ("long"), its first --split tokens as the prompt and the
          rest teacher-forced (--force): mean / p99 / max KL(fp32 || int8) over every forced position, and the top-1
          agreement; with --floor a second fp32 run gives the run-to-run floor.  Target: mean KL <= 0.002.
  greedy  prose and code, --n tokens greedy in both caches: identical, or the first difference a near-tie (the fp32
          run's top-2 gap there below --tie).
  vram    the same short conversation at --max-context 65536 / 262144 / 1048576: the K/V it backed and the VRAM left
          (growth on demand: the free VRAM must not move with the context), and the load's "VRAM kept" line at each
          context with the default hold (what the experts get).
  speed   decode tok/s (llama-bench shapes: --bench-pp N --bench-tg 128) at 2K and ~32K filled, int8 vs fp32 at the
          same placement, and int8 at the setup's default (262144, default hold).

    kv_check.py --model /opt/llm/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \\
                [--exe build-t4/strata-q36] [--gpu 0] [--parts kl,greedy,vram,speed] [--slots 96] [--floor]

Exit 0 when the KL is within --kl-max and greedy is identical or near-ties.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROMPTS = pathlib.Path(__file__).with_name("mtp_check_prompts.json")


def run(cmd: list, env: dict) -> dict:
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise SystemExit(f"{' '.join(cmd[:3])} ... failed ({p.returncode}):\n{p.stderr[-3000:]}")
    gen = [int(x) for line in p.stdout.splitlines() if line.startswith("gen:") for x in re.findall(r"-?\d+", line)]
    kv = re.findall(r"K/V backed ([\d.]+) GiB \((\d+) cells, (\w+)\), ([\d.]+) GiB of VRAM free", p.stderr)
    hold = re.findall(r"K/V (int8|fp32), ([\d.]+) KB a cell.*VRAM kept for (\d+) cells \(([\d.]+) GiB", p.stderr)
    bench = re.findall(r"bench \d+: pp(\d+) ([\d.]+) tok/s, tg(\d+) ([\d.]+) tok/s", p.stdout)
    slots = re.findall(r"hybrid[^\n]*", p.stderr)
    return {"gen": gen, "kv": kv[-1] if kv else None, "hold": hold[-1] if hold else None, "bench": bench,
            "wall": time.time() - t0, "err": p.stderr, "slots": slots[:1]}


def kl_stats(ref_path: pathlib.Path, q_path: pathlib.Path, vocab_hint: int = 0, cut: int = 0) -> dict:
    import numpy as np
    a = np.memmap(ref_path, dtype=np.float32, mode="r")
    b = np.memmap(q_path, dtype=np.float32, mode="r")
    n = min(a.size, b.size)
    vocab = vocab_hint or 248320
    rows = n // vocab
    kls, agree = [], 0
    for r in range(rows):
        x = np.asarray(a[r * vocab:(r + 1) * vocab], dtype=np.float64)
        y = np.asarray(b[r * vocab:(r + 1) * vocab], dtype=np.float64)
        lp = x - x.max()
        lp -= np.log(np.exp(lp).sum())
        lq = y - y.max()
        lq -= np.log(np.exp(lq).sum())
        kls.append(float((np.exp(lp) * (lp - lq)).sum()))
        agree += int(x.argmax() == y.argmax())
    head, tail = kls[:cut], kls[cut:]
    first = kls[0] if kls else 0.0
    kls.sort()
    return {"rows": rows, "mean": sum(kls) / max(1, rows), "first": first,
            "dense": sum(head) / max(1, len(head)), "sel": sum(tail) / max(1, len(tail)), "p99": kls[min(rows - 1, int(0.99 * rows))] if rows else 0.0,
            "max": kls[-1] if rows else 0.0, "top1": agree / max(1, rows)}


def top2_gap(path: pathlib.Path, row: int, vocab: int) -> tuple:
    import numpy as np
    v = np.memmap(path, dtype=np.float32, mode="r")[row * vocab:(row + 1) * vocab]
    o = np.argsort(v)[::-1][:2]
    return int(o[0]), float(v[o[0]]), int(o[1]), float(v[o[1]])


def spill_ids(model: str, n: int) -> list:
    """n tokens of real text (the repo's docs/*.md, in name order) by the model's own tokenizer."""
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer as ST
    tk = ST.Tokenizer.from_gguf(model)
    text, ids = "", []
    for f in sorted((ROOT / "docs").glob("*.md")):
        text += f.read_text(encoding="utf-8", errors="replace") + "\n\n"
        if len(text) > n * 4:
            ids = tk.encode(text)
            if len(ids) >= n:
                break
    ids = ids or tk.encode(text)
    if len(ids) < n:
        raise SystemExit(f"spill: only {len(ids)} tokens of text in docs/ ({n} asked)")
    return ids


def spill_part(a, cmd, env, run_spill) -> bool:
    """--kv-resident: the spilled cache must give the resident cache's logits bit for bit (the same int8 records, read
    back from the host copy), keep its VRAM flat across contexts, and cost little decode speed."""
    import numpy  # noqa: F401  (kl_stats)
    need = a.spill_prompt + a.spill_forced
    ids = spill_ids(a.model, need)
    p, f = ids[:a.spill_prompt], ids[a.spill_prompt:need]
    ctx = max(65536, need + 256)
    ok = True
    with tempfile.TemporaryDirectory(dir=os.environ.get("KV_CHECK_TMP")) as t:
        dumps = {}
        for lab, more in (("resident", []), ("spill", ["--kv-resident", str(a.spill_resident)])):
            path = pathlib.Path(t) / f"{lab}.bin"
            r = run_spill(cmd(p, ctx, "--force", ",".join(str(x) for x in f), "--dump-full-logits", str(path), *more),
                          env("int8"))
            dumps[lab] = path
            kv = r["kv"]
            sp = [ln.split("saguaro q36: ")[-1] for ln in r["err"].splitlines() if "K/V spill" in ln]
            host = re.findall(r"host copy ([\d.]+) GiB", r["err"])
            pp = re.findall(r"prompt (\d+) tokens in ([\d.]+) ms", r["err"])
            print(f"spill: {lab} arm in {r['wall']:.0f} s: VRAM K/V {kv[0] if kv else '?'} GiB, host copy "
                  f"{host[-1] if host else '0'} GiB, {kv[3] if kv else '?'} GiB free at the end"
                  + (f"; prompt {pp[-1][0]} tokens in {float(pp[-1][1]) / 1000:.1f} s" if pp else "")
                  + (f"; {sp[0]}" if sp else ""), flush=True)
        vocab = dumps["resident"].stat().st_size // 4 // (len(f) + 1)
        st = kl_stats(dumps["resident"], dumps["spill"], vocab)
        same = dumps["resident"].read_bytes() == dumps["spill"].read_bytes()
        print(f"spill: {len(p)}-token prompt + {len(f)} forced: resident vs spill (--kv-resident {a.spill_resident}) "
              f"{'BIT-IDENTICAL logits' if same else 'logits differ'}: KL mean {st['mean']:.6f}, max {st['max']:.6f}, "
              f"top-1 {100 * st['top1']:.2f}%", flush=True)
        good = same or st["mean"] <= 1e-4
        print(f"spill: {'PASS' if good else 'FAIL'} (the same records from the host copy: identical, or KL <= 1e-4)", flush=True)
        ok = ok and good
    for c in (65536, 262144, 1048576):   # the spilled cache's VRAM must not move with the context
        r = run_spill(cmd(p[:40000], c, "--n", "16", "--kv-resident", "32768"), env("int8"))
        kv = r["kv"]
        host = re.findall(r"host copy ([\d.]+) GiB", r["err"])
        print(f"spill vram: --max-context {c}, a 40000-token conversation, --kv-resident 32768: VRAM K/V "
              f"{kv[0] if kv else '?'} GiB, {kv[3] if kv else '?'} GiB free at the end, host copy {host[-1] if host else '?'} GiB",
              flush=True)
    for fill in (32768, 131072):
        line = f"spill speed: {fill} filled:"
        for lab, more in (("resident", []), ("--kv-resident 8192", ["--kv-resident", "8192"]),
                          ("--kv-resident 32768", ["--kv-resident", "32768"])):
            if lab.endswith("32768") and fill <= 32768:
                continue
            r = run_spill([a.exe, "--model" if pathlib.Path(a.exe).name.startswith("strata-q36") else "--native", a.model,
                           "--max-context", "262144", "--expert-slots", str(a.slots), "--bench-pp", str(fill), "--bench-tg",
                           str(a.tg), *more] + a.extra.split(), env("int8"))
            tg = [float(b[3]) for b in r["bench"]]
            pp_ = [float(b[1]) for b in r["bench"]]
            line += f" {lab} tg {max(tg) if tg else 0:.1f} tok/s (pp {max(pp_) if pp_ else 0:.0f});"
        print(line, flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the Qwen4 GGUF (shard 1)")
    ap.add_argument("--exe", default=str(ROOT / "build-t4" / "strata-q36"), help="strata-q36, or saguaro-qfn")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES for the runs")
    ap.add_argument("--parts", default="kl,greedy,vram,speed", help="any of kl,greedy,vram,speed,spill")
    ap.add_argument("--slots", type=int, default=96, help="--expert-slots of every pinned arm (the same placement)")
    ap.add_argument("--split", type=int, default=1536, help="kl: prompt tokens; the rest of the read is forced")
    ap.add_argument("--n", type=int, default=128, help="greedy: tokens generated")
    ap.add_argument("--ctx", type=int, default=8192, help="kl / greedy: --max-context")
    ap.add_argument("--tie", type=float, default=0.05)
    ap.add_argument("--kl-max", type=float, default=0.002, help="kl: the gate without a placement-floor arm")
    ap.add_argument("--floor-x", type=float, default=1.5, help="kl: int8 passes at <= this x the placement floor")
    ap.add_argument("--floor", action="store_true", help="kl: a second fp32 run, the run-to-run floor")
    ap.add_argument("--kl-arms", default="f32:s32,int8,k16",
                    help="kl: the arms against fp32, comma-separated: f32:sN (fp32 at --expert-slots N: the placement "
                         "floor the gate compares to), int8, int8:g32, int8:g16, int8:idxf32 (indexer keys "
                         "fp32), f32q (fp32 rows rounded through int8: the rounding without the int8 read path), k16 (K fp16, V int8)")
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--fills", default="2048,32768", help="speed: prompt lengths before the decode")
    ap.add_argument("--extra", default="", help="more engine args, space-separated")
    ap.add_argument("--spill-prompt", type=int, default=60000, help="spill: prompt tokens (real text: the repo's docs)")
    ap.add_argument("--spill-forced", type=int, default=512, help="spill: tokens forced after it (the KL rows)")
    ap.add_argument("--spill-resident", type=int, default=8192, help="spill: --kv-resident of the spilled arms")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    prompts = json.loads(PROMPTS.read_text())
    base_env = dict(os.environ)
    if a.gpu is not None:
        base_env["CUDA_VISIBLE_DEVICES"] = base_env["HIP_VISIBLE_DEVICES"] = a.gpu
    flag = "--model" if pathlib.Path(a.exe).name.startswith("strata-q36") else "--native"
    parts = set(a.parts.split(","))

    def env(kv: str, hold: str | None = "0") -> dict:
        e = dict(base_env, SAGUARO_Q36_KV=kv)
        if hold is None:
            e.pop("SAGUARO_Q36_KV_HOLD", None)
        else:
            e["SAGUARO_Q36_KV_HOLD"] = hold
        return e

    ids_dir = tempfile.mkdtemp(prefix="kv_check_ids_")

    def cmd(ids: list, ctx: int, *more, pinned: bool = True) -> list:
        arg = ",".join(str(t) for t in ids)
        if len(arg) > 64000:   # (one argument holds 128 KiB: a long prompt goes through a file)
            path = pathlib.Path(ids_dir) / f"ids-{len(ids)}-{abs(hash(arg)) % 10 ** 8}.txt"
            path.write_text(arg)
            arg = "@" + str(path)
        c = [a.exe, flag, a.model, "--tokens", arg, "--max-context", str(ctx)]
        return c + (["--expert-slots", str(a.slots)] if pinned else []) + list(more) + a.extra.split()

    if a.dry_run:
        long_ = prompts["long"]
        print("kl:    SAGUARO_Q36_KV=f32|int8 SAGUARO_Q36_KV_HOLD=0 " + " ".join(cmd(["<%d ids>" % a.split], a.ctx)[:3]) +
              f" ... --force <{len(long_) - a.split} ids> --dump-full-logits F")
        print("vram:  ... --max-context 65536|262144|1048576 --n 32 (pinned, hold 0), then default hold")
        print(f"speed: ... --bench-pp {a.fills} --bench-tg {a.tg} (pinned f32 / int8; int8 at 262144 default hold)")
        return 0
    ok = True
    vocab = 0
    if "kl" in parts:
        long_ = prompts["long"]
        p, f = long_[:a.split], long_[a.split:]
        with tempfile.TemporaryDirectory(dir=os.environ.get("KV_CHECK_TMP")) as t:
            dumps = {}
            arms = [("f32", "fp32")] + ([("f32", "fp32 again")] if a.floor else []) + \
                [(x, x) for x in a.kl_arms.split(",") if x]
            cut = max(0, 2051 - len(p))   # (forced rows from here see more cells than the selection budget)
            results = {}
            print("kl: the prompt: mtp_check_prompts.json 'long' (a chat request over ~2.6K tokens of docs/SETUP.md, real "
                  f"text), its first {len(p)} tokens read, the next {len(f)} forced", flush=True)
            for kv, lab in arms:
                path = pathlib.Path(t) / f"{lab.replace(' ', '_').replace(':', '_')}.bin"
                e = env(kv.split(":")[0])
                slots = a.slots
                for opt in kv.split(":")[1:]:
                    if opt.startswith("s"):
                        slots = int(opt[1:])
                    elif opt.startswith("g"):
                        e["SAGUARO_Q36_KV_GROUP"] = opt[1:]
                    elif opt == "idxf32":
                        e["SAGUARO_Q36_KV_IDX"] = "f32"
                if kv != "f32":
                    e["SAGUARO_Q36_KV_CHECK"] = "1"
                c = cmd(p, a.ctx, "--force", ",".join(str(x) for x in f), "--dump-full-logits", str(path))
                c[c.index("--expert-slots") + 1] = str(slots)
                r = run(c, e)
                vocab = vocab or path.stat().st_size // 4 // (len(f) + 1)
                dumps[lab] = path
                print(f"kl: {lab} arm done in {r['wall']:.0f} s ({r['kv'][0] if r['kv'] else '?'} GiB K/V)", flush=True)
                for line in r["err"].splitlines():
                    if "KV CHECK" in line:
                        print("   " + line.split("saguaro q36: ")[-1], flush=True)
                if lab == "fp32":
                    continue
                st = kl_stats(dumps["fp32"], path, vocab, cut)
                print(f"kl: fp32 vs {lab}: {len(p)}-token prompt + {len(f)} forced, {st['rows']} positions: mean "
                      f"{st['mean']:.5f} (after the prompt {st['first']:.5f}, dense rows {st['dense']:.5f}, selected rows "
                      f"{st['sel']:.5f}), p99 {st['p99']:.5f}, max {st['max']:.5f}; top-1 {100 * st['top1']:.2f}%", flush=True)
                results[lab] = st["mean"]
            floor = next((v for k, v in results.items() if k.startswith("f32:s")), None)
            for lab, v in results.items():
                if not (lab.startswith("int8") or lab.startswith("k16")) or lab != next(
                        (x for x in results if x.startswith(("int8", "k16"))), None):
                    continue
                limit = a.floor_x * floor if floor is not None else a.kl_max
                good = v <= limit
                print(f"kl: {lab}: {'PASS' if good else 'FAIL'} (mean {v:.5f} against "
                      + (f"{a.floor_x} x the placement floor {floor:.5f} = {limit:.5f})" if floor is not None else
                         f"{a.kl_max})"), flush=True)
                ok = ok and good
    if "greedy" in parts:
        for name in ("prose", "code"):
            ids = prompts[name]
            r32 = run(cmd(ids, a.ctx, "--n", str(a.n)), env("f32"))
            r8 = run(cmd(ids, a.ctx, "--n", str(a.n)), env("int8"))
            first = next((i for i, (x, y) in enumerate(zip(r32["gen"], r8["gen"])) if x != y), None)
            if first is None:
                print(f"greedy [{name}]: {len(r8['gen'])} tokens identical", flush=True)
                continue
            with tempfile.TemporaryDirectory() as t:
                dump = pathlib.Path(t) / "ref.bin"
                run(cmd(ids, a.ctx, "--n", str(first + 1), "--dump-full-logits", str(dump)), env("f32"))
                v = dump.stat().st_size // 4 // (first + 1)
                i1, l1, i2, l2 = top2_gap(dump, first, v)
            tie = (l1 - l2) < a.tie and r8["gen"][first] == i2
            print(f"greedy [{name}]: first difference at token {first}: fp32 {i1} ({l1:.4f}) vs {i2} ({l2:.4f}), gap "
                  f"{l1 - l2:.4f}, int8 took {r8['gen'][first]} -> {'near-tie' if tie else 'NOT a near-tie'}", flush=True)
            ok = ok and tie
    if "vram" in parts:
        ids = prompts["prose"]
        for ctx in (65536, 262144, 1048576):
            r = run(cmd(ids, ctx, "--n", "32"), env("int8"))
            d = run(cmd(ids, ctx, "--n", "32", pinned=False), env("int8", None))
            kv, hold = r["kv"], d["hold"]
            print(f"vram: --max-context {ctx}: pinned placement: K/V backed {kv[0]} GiB for {kv[1]} cells, {kv[3]} GiB "
                  f"free at the end | default hold: {hold[2] if hold else '?'} cells ({hold[3] if hold else '?'} GiB) kept, "
                  f"{d['kv'][3] if d['kv'] else '?'} GiB free at the end; {(d['slots'] or ['all experts in VRAM'])[0][:120]}",
                  flush=True)
    if "spill" in parts:
        ok = spill_part(a, cmd, env, run_spill=run) and ok
    if "speed" in parts:
        for fill in [int(x) for x in a.fills.split(",")]:
            ctx = max(65536, fill + a.tg + 64)
            line = f"speed: {fill} filled:"
            for kv in ("f32", "int8"):
                r = run([a.exe, flag, a.model, "--max-context", str(ctx), "--expert-slots", str(a.slots), "--bench-pp",
                         str(fill), "--bench-tg", str(a.tg)] + a.extra.split(), env(kv))
                tg = [float(b[3]) for b in r["bench"]]
                line += f" {kv} (pinned) tg {max(tg) if tg else 0:.1f} tok/s (pp {max(float(b[1]) for b in r['bench']):.0f});"
            r = run([a.exe, flag, a.model, "--max-context", "262144", "--bench-pp", str(fill), "--bench-tg", str(a.tg)] +
                    a.extra.split(), env("int8", None))
            tg = [float(b[3]) for b in r["bench"]]
            line += f" int8 at 262144, default hold: tg {max(tg) if tg else 0:.1f} tok/s"
            print(line, flush=True)
    print("KV check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
