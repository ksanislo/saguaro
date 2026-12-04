#!/usr/bin/env python3
"""tools/qwen4/llama_xcheck.py - a real Qwen4 GGUF through the runtime driver (strata-q36) and through llama.cpp master
(CPU, tools/llm_logits_dump.cpp: every position's logits in one ubatch), teacher-forced on the same ids, and the rows
compared (KL, top-1, largest logit difference). The release-day correctness check: llama.cpp's qwen4exp graph is the
reference implementation.

    llama_xcheck.py --model FIRST_SHARD.gguf [--lens 64,2600] [--forced 15] [--work DIR] [--dry-run]
    llama_xcheck.py --model FIRST_SHARD.gguf --text [--exact] [--only q36|llama|exact] --work DIR

q36 reads prompt P greedily then --force F (rows: after P, after each forced token); llama.cpp's rows P-1 .. P-1+F are
the same positions. Random ids (default): exit 0 when every length's mean KL <= 0.02 and top-1 agreement >= 0.95.
--text: real text instead (a chat answer, code, a document; P + F tokens of it by our tokenizer). --exact adds
exact_ref.py's float64 forward and judges q36 against llama.cpp's own distance from it: PASS when q36's mean KL to
the exact rows is at most 1.5x llama.cpp's (+0.002). --only runs one stage (q36 on a card, the others on the CPU);
the comparison uses whatever logits the work dir holds.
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
CHAT = ("<|im_start|>user\nWhat is the capital of France, and why has it mattered so much in European history?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nThe capital of France is Paris. It has been the political, cultural "
        "and economic centre of the country for most of the last thousand years. The Capetian kings made it their seat in "
        "the tenth century, and by the Middle Ages it was one of the largest cities in Europe, home to the University of "
        "Paris and to a royal court whose fashions the rest of the continent copied. The Revolution of 1789 began there, "
        "and the ideas argued in its clubs and assemblies spread across Europe within a generation.")
TEXTS = [("chat", 64, None), ("code", 500, "engines/qfn/src/qwen35/q4_kernels.cuh"), ("doc", 2600, "docs/SETTINGS.md")]


def text_ids(name, n, path, need):
    """need ids of a real text by our tokenizer (tools/strata_tokenizer.py, from the GGUF)."""
    if path is None:
        body = CHAT
    else:
        body = (ROOT / path).read_text(encoding="utf-8")
        if name == "doc":
            body = ("<|im_start|>user\nRead this settings reference and tell me which settings matter for a two-card "
                    "machine.\n\n" + body)
    ids = text_ids.tok.encode(body, parse_special=True)
    if len(ids) < need:
        raise SystemExit(f"llama_xcheck: {path or name} gives {len(ids)} tokens, {need} needed")
    return ids[:need]


def kl_rows(ref, x):
    """per row KL(ref || x), top-1 agreement, max |dlogit|."""
    kls, top1, mx = [], 0, 0.0
    for y, z in zip(ref.astype(np.float64), x.astype(np.float64)):
        py = np.exp(y - y.max()); py /= py.sum()
        pz = np.exp(z - z.max()); pz /= pz.sum()
        kls.append(float(np.sum(py * (np.log(py + 1e-30) - np.log(pz + 1e-30)))))
        top1 += int(np.argmax(y) == np.argmax(z))
        mx = max(mx, float(np.max(np.abs(y - z))))
    return float(np.mean(kls)), float(np.max(kls)), top1 / max(1, len(kls)), mx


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
    ap.add_argument("--text", action="store_true", help="real text (chat, code, a document) instead of random ids")
    ap.add_argument("--exact", action="store_true", help="also the float64 reference (exact_ref.py, CPU, slow)")
    ap.add_argument("--only", choices=["q36", "llama", "exact"], default=None, help="run one stage, then compare")
    a = ap.parse_args()
    work = a.work or pathlib.Path(tempfile.mkdtemp(prefix="qwen4-llama-xcheck-"))
    work.mkdir(parents=True, exist_ok=True)
    if a.text:
        sys.path.insert(0, str(ROOT / "tools"))
        import strata_tokenizer  # noqa: E402
        text_ids.tok = strata_tokenizer.Tokenizer.from_gguf(str(a.model))
        cases = [(name, n, path) for name, n, path in TEXTS if not a.lens or a.lens == "64,2600" or str(n) in a.lens.split(",")]
    else:
        cases = [(f"ids{n}", int(n), None) for n in a.lens.split(",") if n]
    ok = True
    for name, n, path in cases:
        toks = text_ids(name, n, path, n + a.forced) if a.text else crosscheck.ids(n + a.forced, n)
        prompt, forced = toks[:n], toks[n:]
        tag = f"{name}-{n}" if a.text else str(n)
        q_out, l_out, e_out = work / f"q36-{tag}.f32", work / f"llama-{tag}.f32", work / f"exact-{tag}.f32"
        (work / f"ids-{tag}.txt").write_text(",".join(map(str, toks)) + "\n")
        ctx = str(max(4096, n + a.forced + 64))
        q36 = [str(a.q36), "--model", str(a.model), "--tokens", ",".join(map(str, prompt)), "--force",
               ",".join(map(str, forced)), "--dump-full-logits", str(q_out), "--max-context", ctx, "--no-graph"]
        llama = [str(a.llama), str(a.model), str(l_out)] + [str(t) for t in toks]
        exact = [sys.executable, "-I", str(HERE / "exact_ref.py"), "--model", str(a.model), "--tokens",
                 "@" + str(work / f"ids-{tag}.txt"), "--rows", str(n - 1), "--out", str(e_out)]
        short = lambda c: shlex.join([x if len(x) < 100 else x[:50] + "..." for x in c[:12]]) + (" ..." if len(c) > 12 else "")
        print(f"== {tag}: prompt {n} + {a.forced} forced\n  runtime: {short(q36)}\n  llama:   {short(llama)}"
              + (f"\n  exact:   {short(exact)}" if a.exact else ""))
        if a.dry_run:
            continue
        if a.only in (None, "q36"):
            subprocess.run(q36, check=True, env=dict(os.environ, SAGUARO_QWEN4_PATH="runtime"), stdout=subprocess.DEVNULL)
        if a.only in (None, "llama"):
            subprocess.run(llama, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdout=subprocess.DEVNULL)
        if a.exact and a.only in (None, "exact"):
            subprocess.run(exact, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        rows = a.forced + 1
        got = {}
        if q_out.exists():
            got["q36"] = np.fromfile(q_out, dtype="<f4").reshape(-1, a.vocab)[:rows]
        if l_out.exists():
            got["llama"] = np.fromfile(l_out, dtype="<f4").reshape(-1, a.vocab)[n - 1:n - 1 + rows]
        if e_out.exists():
            got["exact"] = np.fromfile(e_out, dtype="<f4").reshape(-1, a.vocab)[:rows]
        res = {}
        for ref, x in (("llama", "q36"), ("exact", "q36"), ("exact", "llama")):
            if ref in got and x in got:
                k = min(len(got[ref]), len(got[x]))
                res[(ref, x)] = kl_rows(got[ref][:k], got[x][:k])
                m, mxk, agree, mx = res[(ref, x)]
                print(f"  {k} rows: KL({ref} || {x}) mean {m:.5f} max {mxk:.5f}, top-1 {agree:.3f}, max |dlogit| {mx:.3f}")
        if ("exact", "q36") in res and ("exact", "llama") in res:
            mq, ml = res[("exact", "q36")][0], res[("exact", "llama")][0]
            good = mq <= 1.5 * ml + 0.002
            print(f"  q36 vs exact {mq:.5f}, llama.cpp vs exact {ml:.5f} -> {'PASS' if good else 'FAIL'}")
        elif ("llama", "q36") in res:
            m, _, agree, _ = res[("llama", "q36")]
            good = m <= 0.02 and agree >= 0.95
            print(f"  -> {'AGREE' if good else 'DIFFER'}")
        else:
            good = True
            print("  (not all logits present yet)")
        ok = ok and good
    if not a.dry_run:
        print("llama.cpp cross-check:", "PASS" if ok else "FAIL", f"(logits in {work})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
