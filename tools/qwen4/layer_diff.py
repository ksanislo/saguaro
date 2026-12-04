#!/usr/bin/env python3
"""tools/qwen4/layer_diff.py - strata-q36's SAGUARO_Q4_DUMP against llama.cpp's eval-callback dump (llm_logits_dump with
LLM_CB_DIR), the last token of the same prompt: per tensor, in graph order, the relative L2 error and the cosine; the
first tensor past --bar is where the two implementations part.

    layer_diff.py Q36_DIR LLAMA_DIR [--bar 0.02] [--hc 4]
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np


def load(p: pathlib.Path):
    return np.fromfile(p, dtype="<f4") if p.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("q36", type=pathlib.Path)
    ap.add_argument("llama", type=pathlib.Path)
    ap.add_argument("--bar", type=float, default=0.02)
    ap.add_argument("--hc", type=int, default=4)
    ap.add_argument("--layers", type=int, default=40)
    a = ap.parse_args()
    # (ours, llama's, scale applied to ours): llama's hc_mixed / hc_inject of a layer are its FFN mixer's (written last)
    pairs = [("embd", "model.input_embed", 1.0), ("hc_init", "hc_init", 1.0)]
    for l in range(a.layers):
        s = f"-{l}"
        pairs += [("ple_gate" + s, "ple_gate" + s, 1.0), ("attn_output" + s, "attn_output" + s, 1.0),
                  ("linear_attn_out" + s, "linear_attn_out" + s, 1.0), ("hc_ffn_mixed" + s, "hc_mixed" + s, 1.0),
                  ("ffn_out" + s, "ffn_out" + s, 1.0), ("l_last" + s, "l_last" + s, 1.0)]
    pairs += [("result_norm", "result_norm", 1.0)]
    first = None
    for ours, theirs, scale in pairs:
        x, y = load(a.q36 / f"{ours}.f32"), load(a.llama / f"{theirs}.f32")
        if x is None or y is None:
            continue
        if x.size != y.size:
            y = y[-x.size:] if y.size > x.size and y.size % x.size == 0 else y   # (llama's last row of a batch)
        if x.size != y.size:
            print(f"{ours:28s} size {x.size} vs {y.size} ({theirs})")
            continue
        x = x.astype(np.float64) * scale
        y = y.astype(np.float64)
        rel = float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30))
        cos = float(np.dot(x, y) / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-30))
        flag = "" if rel <= a.bar else "  <-- past the bar"
        if rel > a.bar and first is None:
            first = ours
        print(f"{ours:28s} rel {rel:9.5f}  cos {cos:.6f}  |ours| {np.linalg.norm(x):10.4f} |llama| {np.linalg.norm(y):10.4f}{flag}")
    print("first past the bar:", first or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
