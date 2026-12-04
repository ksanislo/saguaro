#!/usr/bin/env python3
"""tools/qwen4/detok.py - token ids (strata-q36's "gen: ..." line, or ids) to text with the GGUF's own byte-level vocab.

    strata-q36 ... | python3 tools/qwen4/detok.py --model FIRST_SHARD.gguf
"""
import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "engines" / "qfn" / "tools"))
from gguf_reader import GGUFFile  # noqa: E402


def byte_decoder() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("ids", nargs="*", help="ids (default: the 'gen:' line on stdin)")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids] if a.ids else [int(x) for line in sys.stdin if line.startswith("gen:")
                                                     for x in re.findall(r"-?\d+", line)]
    toks = GGUFFile(pathlib.Path(a.model)).metadata["tokenizer.ggml.tokens"]
    dec = byte_decoder()
    out = bytearray()
    for i in ids:
        t = toks[i]
        if t.startswith("<|") or t in ("<think>", "</think>"):
            out += t.encode()
        else:
            out += bytes(dec.get(c, ord("?")) for c in t)
    print(ids)
    print(out.decode("utf-8", "replace"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
