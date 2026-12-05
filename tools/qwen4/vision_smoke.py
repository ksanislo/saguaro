#!/usr/bin/env python3
"""tools/qwen4/vision_smoke.py - Qwen4 pictures through the normal server, end to end: a test config (the setup's shape
for a runtime-path Qwen4 with pictures: saguaro-qfn --native GGUF --vision, a resident vision-qfn with the mmproj),
serve/server.py on a spare port, then OpenAI requests with synthetic PNGs made here, one PASS / FAIL line each:

  digits      a picture of a big "42": "what number is written" -> 42
  shape       a red circle: "what shape and colour" -> red + circle
  describe    describe the red circle picture freely -> mentions red or circle, a sentence or more
  followup    the "42" conversation continued in text ("add 8 to it") -> 50 (the text position after the picture)
  text        a plain text question beside the pictures still answers (Paris)

and, with --saves (a config with --session-dir), a picture conversation saved and read back:

  disk        a long picture conversation ("42" after a filler system message), the server restarted, the follow-up
              ("add 8"): the log's read-back from disk, nearly all of it reused, 50; the same follow-up with another
              picture ("24") reuses nothing past the picture's start
  save        the engine's own SAVE / RESTORE on its line protocol (vision-qfn's rows, the tokenizer's ids): the
              conversation SAVEd, a new engine RESTOREs it - another picture reuses nothing past it, the same one
              nearly all, and the answer stays right

and, with --xcheck (after the server has stopped, the card free again), the logits cross-check against llama.cpp
master on CPU: tools/qwen4/llm_mtmd_logits_dump.cpp reads the "42" picture with llama.cpp's mtmd, decodes the prompt
and N greedy tokens and writes the prompt ids, the picture's rows and its logits; strata-q36 then reads the same ids
and rows (--emb, --vision) teacher-forced on llama.cpp's tokens, and the rows are compared (KL, top-1).  The llama.cpp
half runs on the CPU only and is cached in --xcheck-work (--xcheck-llama-only runs just that half, no GPU).

    vision_smoke.py --gguf SHARD1.gguf --mmproj mmproj-F16.gguf [--gpu 0] [--port 8092] [--vision-exe vision-qfn]
                    [--vision-gpu N] [--xcheck] [--q36 build/strata-q36] [--dry-run]
    vision_smoke.py --config saguaro-qwen4-35b-a3b-ud-iq3_xxs-metal.json [--port 8092] [--saves]
                    (a setup-written config as it is - the Mac's saguaro-qwen4-metal with its vision-qfn - on the
                    spare port, its log and saved conversations in the work folder)

Exit 0 when every item passes.
"""
from __future__ import annotations

import argparse
import base64
import re
import json
import os
import pathlib
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "off"}
LLAMA = pathlib.Path("/data/llm/llama.cpp-qwen4")
XCHECK_PROMPT = ("<|im_start|>user\n{marker}What number is written in this picture? Answer with the number only."
                 "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

# ---------------------------------------------------------------------------------------------- synthetic pictures
FONT = {   # 5 x 7 bitmaps
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
}


def png(w: int, h: int, px) -> bytes:
    """A truecolour PNG from px(x, y) -> (r, g, b)."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(px(x, y))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)  # noqa: E731
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def digits_png(text: str = "42", cell: int = 40) -> bytes:
    """Black blocky digits on white, each 5 x 7 cells of `cell` px, a margin of two cells."""
    m = 2 * cell
    w = m * 2 + len(text) * 5 * cell + (len(text) - 1) * cell
    h = m * 2 + 7 * cell

    def px(x, y):
        gx, gy = (x - m), (y - m)
        if gx < 0 or gy < 0 or gy >= 7 * cell:
            return (255, 255, 255)
        k, r = divmod(gx, 6 * cell)
        if k >= len(text) or r >= 5 * cell:
            return (255, 255, 255)
        return (0, 0, 0) if FONT[text[k]][gy // cell][r // cell] == "1" else (255, 255, 255)
    return png(w, h, px)


def circle_png(size: int = 384) -> bytes:
    c, r2 = size / 2, (size * 0.36) ** 2
    return png(size, size, lambda x, y: (220, 20, 20) if (x - c) ** 2 + (y - c) ** 2 <= r2 else (255, 255, 255))


def data_url(b: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(b).decode()


# ---------------------------------------------------------------------------------------------- requests
def post(port: int, body: dict, timeout: float = 900.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def chat(port: int, messages: list, **kw) -> dict:
    with post(port, {"model": "qwen4", "messages": messages, "temperature": 0, **kw}) as r:
        return json.loads(r.read())


def with_picture(img: bytes, q: str) -> dict:
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(img)}},
                                        {"type": "text", "text": q}]}


def answer(r: dict) -> str:
    return (r["choices"][0]["message"].get("content") or "").strip()


def check_digits(port: int, ctx: dict):
    q = with_picture(digits_png(), "What number is written in this picture? Answer with the number only.")
    a = answer(chat(port, [q], max_tokens=64, **THINK_OFF))
    ctx["digits"] = (q, a)
    return "42" in a, repr(a)


def check_shape(port: int, ctx: dict):
    a = answer(chat(port, [with_picture(circle_png(), "What shape is in this picture, and what colour is it? "
                                                      "Answer in a few words.")], max_tokens=64, **THINK_OFF))
    low = a.lower()
    return "red" in low and "circle" in low, repr(a)


def check_describe(port: int, ctx: dict):
    a = answer(chat(port, [with_picture(circle_png(), "Describe this picture.")], max_tokens=256, **THINK_OFF))
    low = a.lower()
    return ("red" in low or "circle" in low) and len(a) > 20, repr(a[:200])


def check_followup(port: int, ctx: dict):
    if "digits" not in ctx:
        return False, "no digits answer to continue"
    q, a0 = ctx["digits"]
    msgs = [q, {"role": "assistant", "content": a0}, {"role": "user", "content": "Add 8 to that number. Answer with "
                                                                                 "the number only."}]
    a = answer(chat(port, msgs, max_tokens=64, **THINK_OFF))
    return "50" in a, repr(a)


def check_text(port: int, ctx: dict):
    a = answer(chat(port, [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
                    max_tokens=64, **THINK_OFF))
    return "Paris" in a, repr(a)


# ---------------------------------------------------------------------------------------------- saved picture conversations
FILLER = ("You are a careful assistant who reads pictures closely. " + " ".join(
    f"Note {i}: answers are short, exact and in plain words; numbers are written as digits, never spelled out."
    for i in range(1, 61)))
ASK_NUM = "What number is written in this picture? Answer with the number only."
ASK_ADD = "Add 8 to that number. Answer with the number only."
READS = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read")


def pic_conv(img: bytes, first: str | None = None) -> list:
    msgs = [{"role": "system", "content": FILLER}, with_picture(img, ASK_NUM)]
    if first is not None:
        msgs += [{"role": "assistant", "content": first}, {"role": "user", "content": ASK_ADD}]
    return msgs


def reads_after(log: pathlib.Path, anchor: str, start: int = 0, wait_s: float = 15.0) -> tuple:
    """The engine's (prompt, reused, read) of each request after `anchor` (from `start`) in its log, and where the
    text ends; waits for one at least (the engine writes its line after the answer went out)."""
    end = time.time() + wait_s
    while True:
        text = log_since(log, 0)
        at = text.find(anchor, start) if anchor else start
        got = [tuple(map(int, m)) for m in READS.findall(text[at:])] if at >= 0 else []
        if got or time.time() > end:
            return got, len(text)
        time.sleep(0.5)


def log_since(log: pathlib.Path, mark: int) -> str:
    data = log.read_bytes() if log.exists() else b""
    return (data[mark:] if len(data) >= mark else data).decode("utf-8", "replace")


def tokenizer(cfg: dict):
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer as ST
    return ST.Tokenizer.from_dir(cfg["tokenizer"])


def pic_start(tok) -> int:
    """The picture's first cell in pic_conv's prompt (the system turn, then the user turn's <|vision_start|>)."""
    return len(tok.encode(f"<|im_start|>system\n{FILLER}<|im_end|>\n<|im_start|>user\n<|vision_start|>",
                          parse_special=True))


def check_disk(a, cfg: dict, start, stop, log: pathlib.Path) -> tuple:
    """Turn 1 on a running server, its restart, then the follow-ups (same picture, another)."""
    first = answer(chat(a.port, pic_conv(digits_png()), max_tokens=32, **THINK_OFF))
    time.sleep(3)   # (the turn's save is written in the background)
    stop()
    t0 = time.time()
    start()
    load_s = time.time() - t0
    t1 = time.time()
    same = answer(chat(a.port, pic_conv(digits_png(), first), max_tokens=32, **THINK_OFF))
    same_s = time.time() - t1
    # (the restarted server may begin its log again: from its read-back line on)
    # (the read-back line: the runtime driver's, or QFN's compiled engine's "... conversation back from disk")
    text = log_since(log, 0)
    anchor = max(("read back a saved conversation", "conversation back from disk"), key=text.rfind)
    at = text.rfind(anchor)   # (the last one: an earlier item's conversation may have come back from disk too)
    r1, mark2 = reads_after(log, anchor, max(at, 0))
    text = log_since(log, 0)
    back = [text[at:].splitlines()[0].strip()] if at >= 0 else []
    t2 = time.time()
    other = answer(chat(a.port, pic_conv(digits_png("24"), first), max_tokens=32, **THINK_OFF))
    other_s = time.time() - t2
    r2, _ = reads_after(log, "", mark2)
    pic_at = pic_start(tokenizer(cfg))
    ok = ("42" in first and "50" in same and bool(back) and len(r1) == 1 and r1[0][1] >= r1[0][0] - 64
          and len(r2) == 1 and r2[0][1] <= pic_at and bool(other))
    return ok, (f"turn 1 {first!r}; restart {load_s:.0f} s; {back[0] if back else 'NO read-back line'}; same picture: "
                f"prompt {r1[0][0] if r1 else '?'} = {r1[0][1] if r1 else '?'} reused + {r1[0][2] if r1 else '?'} read, "
                f"{same!r} ({same_s:.1f} s); another picture: {r2[0][1] if r2 else '?'} reused (picture at {pic_at}), "
                f"{other!r} ({other_s:.1f} s)")


class LineEngine:
    """saguaro-qwen4-metal on its line protocol: GENI, SAVE / RESTORE, QUIT."""

    def __init__(self, cfg: dict, log: pathlib.Path, timeout: float):
        args, env = list(cfg["args"]), dict(os.environ, **(cfg.get("env") or {}))
        if len(cfg.get("gpu") or []) > 1:   # (a layer split: the server's own args and cards, e.g. the compiled path's)
            sys.path.insert(0, str(ROOT))
            from serve import qfn_engine as QE
            args, env = QE.engine_args(cfg), QE.child_env(cfg)
        if "--session-dir" in args[:-1]:   # (SAVE / RESTORE alone: no folder)
            i = args.index("--session-dir")
            del args[i:i + 2]
        self.log = open(log, "a")
        self.p = subprocess.Popen([cfg["exe"], "--serve", *args], cwd=cfg.get("cwd") or None, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1, env=env)
        end = time.time() + timeout
        while time.time() < end:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"the engine ended before READY (see {log})")
            if line.startswith("READY"):
                return
        raise RuntimeError("no READY in time")

    def cmd(self, line: str, want: tuple) -> list:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        out = []
        while True:
            x = self.p.stdout.readline()
            if not x:
                raise RuntimeError("the engine ended")
            out.append(x.rstrip("\n"))
            if x.startswith(want) or x.startswith(("ERR", "SERR")):
                return out

    def geni(self, sve: pathlib.Path, ids: list, n: int = 24) -> tuple:
        out = self.cmd(f"GENI {n} {sve} " + ",".join(map(str, ids)), ("DONE",))
        if not out[-1].startswith("DONE"):
            raise RuntimeError(out[-1])
        toks = [int(x.split()[1]) for x in out if x.startswith("T ")]
        return toks, int(out[-1].split()[8])

    def quit(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=120)
        except Exception:   # noqa: BLE001
            self.p.kill()
            self.p.wait()
        self.log.close()


def check_save(a, cfg: dict, work: pathlib.Path) -> tuple:
    """SAVE in one engine, RESTORE in the next: the pictures decide what is reused."""
    tok = tokenizer(cfg)
    v = cfg["vision"]
    vargs = [v["exe"], "--mmproj", v["mmproj"], "--model", v["model"]] + (["--gpu"] if v.get("gpu") else []) + \
        ["--max-tokens", str(v.get("max_tokens", 1024))] + (["--no-pad-resize"] if v.get("no_pad_resize") else [])
    sves = {}
    with open(work / "vision.log", "a") as vlog:
        vp = subprocess.Popen(vargs, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=vlog, text=True, bufsize=1)
        try:
            while not (vp.stdout.readline() or "READY").startswith("READY"):
                pass
            for name in ("42", "24"):
                png_path, sve = work / f"digits-{name}.png", work / f"digits-{name}.sve"
                png_path.write_bytes(digits_png(name))
                vp.stdin.write(f"ENC {png_path} {sve}\n")
                vp.stdin.flush()
                r = vp.stdout.readline().split()
                if not r or r[0] != "OK":
                    raise RuntimeError(f"vision-qfn: {' '.join(r)}")
                sves[name] = (sve, int(r[1]))
        finally:
            vp.stdin.write("QUIT\n")
            vp.stdin.flush()
            vp.wait(timeout=60)

    def prompt(n_pad: int, first: str | None = None) -> list:
        pic = "<|vision_start|>" + "<|image_pad|>" * n_pad + "<|vision_end|>"
        t = f"<|im_start|>system\n{FILLER}<|im_end|>\n<|im_start|>user\n{pic}{ASK_NUM}<|im_end|>\n"
        if first is not None:
            t += f"<|im_start|>assistant\n{first}<|im_end|>\n<|im_start|>user\n{ASK_ADD}<|im_end|>\n"
        return tok.encode(t + "<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)

    sve42, n42 = sves["42"]
    sve24, n24 = sves["24"]
    if n42 != n24:
        raise RuntimeError(f"the two pictures differ in size ({n42} vs {n24} rows)")
    p1 = prompt(n42)
    pad = tok.encode("<|image_pad|>", parse_special=True)[0]
    pic_at = p1.index(pad)
    path = work / "pic-conv.q4mconv"
    log = work / "engine.log"
    e = LineEngine(cfg, log, a.load_timeout)
    try:
        t1, _ = e.geni(sve42, p1)
        first = tok.decode([t for t in t1 if t not in (248046, 248044)]).strip()
        t0 = time.time()
        saved = e.cmd(f"SAVE {path}", ("SAVED",))[-1]
        save_s = time.time() - t0
    finally:
        e.quit()
    e = LineEngine(cfg, log, a.load_timeout)
    try:
        p2 = prompt(n42, first)
        restored = e.cmd(f"RESTORE {path}", ("RESTORED",))[-1]
        _, reuse_other = e.geni(sve24, p2)
        restored2 = e.cmd(f"RESTORE {path}", ("RESTORED",))[-1]
        t0 = time.time()
        t2, reuse_same = e.geni(sve42, p2)
        same_s = time.time() - t0
        second = tok.decode([t for t in t2 if t not in (248046, 248044)]).strip()
    finally:
        e.quit()
    held = int(saved.split()[1]) if saved.startswith("SAVED") else -1
    ok = (saved.startswith("SAVED") and restored.startswith("RESTORED") and restored2.startswith("RESTORED") and
          "42" in first and reuse_other <= pic_at and reuse_same >= max(pic_at + n42, len(p2) - 64) and "50" in second)
    return ok, (f"turn 1 {first!r}, {saved} ({save_s:.1f} s); new engine: {restored}; another picture reused "
                f"{reuse_other} (picture at {pic_at}); {restored2}; same picture reused {reuse_same} of {len(p2)} "
                f"(held {held}), {second!r} ({same_s:.1f} s)")


# ---------------------------------------------------------------------------------------------- the llama.cpp cross-check
def build_dump(work: pathlib.Path, llama: pathlib.Path) -> pathlib.Path:
    """llm_mtmd_logits_dump against llama.cpp's CPU build (llama/build-cpu/bin: libmtmd, libllama, libggml*)."""
    exe = work / "llm_mtmd_logits_dump"
    src = HERE / "llm_mtmd_logits_dump.cpp"
    if exe.exists() and exe.stat().st_mtime > src.stat().st_mtime:
        return exe
    b = llama / "build-cpu" / "bin"
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wno-deprecated-declarations", "-I", str(llama / "include"),
                    "-I", str(llama / "ggml" / "include"), "-I", str(llama / "tools" / "mtmd"), str(src), "-o", str(exe),
                    "-L", str(b), "-lmtmd", "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{b}"], check=True)
    return exe


def xcheck_llama(a, work: pathlib.Path) -> pathlib.Path:
    """The llama.cpp half (CPU): <work>/x.{ids,sve,gen,f32}; kept when already there."""
    pre = work / "x"
    if all((work / f"x.{e}").exists() for e in ("ids", "sve", "gen", "f32")):
        print(f"  llama.cpp half: cached in {work}")
        return pre
    img = work / "digits-42.png"
    img.write_bytes(digits_png())
    exe = build_dump(work, a.llama)
    cmd = [str(exe), str(a.gguf), str(a.mmproj), str(img), XCHECK_PROMPT.format(marker="<__media__>"), str(a.xcheck_n),
           str(pre)]
    print("  llama.cpp: " + shlex.join(cmd[:4]) + " ... " + shlex.join(cmd[5:]), flush=True)
    subprocess.run(cmd, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    return pre


def xcheck(a, work: pathlib.Path, vocab: int = 248320) -> bool:
    import numpy as np
    work.mkdir(parents=True, exist_ok=True)
    pre = xcheck_llama(a, work)
    if a.xcheck_llama_only:
        return True
    ids = (work / "x.ids").read_text().strip()
    gen = (work / "x.gen").read_text().strip().split(",")
    out = work / "q36.f32"
    cmd = [str(a.q36), "--model", str(a.gguf), "--tokens", ids, "--force", ",".join(gen[:-1]), "--vision", "--emb",
           str(pre) + ".sve", "--dump-full-logits", str(out), "--max-context", "8192", "--no-graph"]
    print("  runtime: " + shlex.join([x if len(x) < 80 else x[:40] + "..." for x in cmd]), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, SAGUARO_QWEN4_PATH="runtime", CUDA_VISIBLE_DEVICES=a.gpu.split(",")[0]))
    r = np.fromfile(out, dtype="<f4").reshape(-1, vocab).astype(np.float64)
    lr = np.fromfile(str(pre) + ".f32", dtype="<f4").reshape(-1, vocab).astype(np.float64)[:len(r)]
    kls, top1 = [], 0
    for x, y in zip(r, lr):
        px = np.exp(x - x.max()); px /= px.sum()
        py = np.exp(y - y.max()); py /= py.sum()
        kls.append(float(np.sum(py * (np.log(py + 1e-30) - np.log(px + 1e-30)))))
        top1 += int(np.argmax(x) == np.argmax(y))
    agree = top1 / max(1, len(kls))
    ok = len(kls) == len(gen) and float(np.mean(kls)) <= 0.02 and agree >= 0.95
    print(f"{'PASS' if ok else 'FAIL'} xcheck: {len(kls)} rows after a {len(ids.split(','))}-id picture prompt: "
          f"KL(llama || q36) mean {np.mean(kls):.5f} max {np.max(kls):.5f}, top-1 {agree:.3f} (logits in {work})")
    return ok


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=ROOT)
    ap.add_argument("--gguf", type=pathlib.Path, default=None)
    ap.add_argument("--mmproj", type=pathlib.Path, default=None)
    ap.add_argument("--config", type=pathlib.Path, default=None, help="a setup-written config (with its vision entry)")
    ap.add_argument("--exe", type=pathlib.Path, default=None, help="saguaro-qfn (default: ROOT/build-q4-sm75/saguaro-qfn)")
    ap.add_argument("--vision-exe", type=pathlib.Path, default=None,
                    help="vision-qfn (default: ROOT/build-vision-qfn/bin/vision-qfn)")
    ap.add_argument("--vision-gpu", default=None, help="a spare card for the reader (else it reads on the CPU)")
    ap.add_argument("--python", default=sys.executable, help="the server's Python (the setup's venv)")
    ap.add_argument("--tokenizer", type=pathlib.Path, default=None)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--xcheck", action="store_true", help="also the llama.cpp logits cross-check (after the server)")
    ap.add_argument("--xcheck-only", action="store_true", help="the cross-check alone, no server")
    ap.add_argument("--xcheck-llama-only", action="store_true", help="only the llama.cpp half of it (CPU, no GPU)")
    ap.add_argument("--xcheck-work", type=pathlib.Path, default=None)
    ap.add_argument("--xcheck-n", type=int, default=8, help="greedy tokens compared after the prompt")
    ap.add_argument("--q36", type=pathlib.Path, default=None, help="strata-q36 (default: ROOT/build-q4-sm75/strata-q36)")
    ap.add_argument("--llama", type=pathlib.Path, default=LLAMA, help="llama.cpp master with a CPU build in build-cpu")
    ap.add_argument("--write-pngs", type=pathlib.Path, default=None, help="write the test pictures there and stop")
    ap.add_argument("--saves", action="store_true",
                    help="also the saved picture conversation items (disk, save): a --config with --session-dir")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.config is None and (a.gguf is None or a.mmproj is None):
        ap.error("--gguf and --mmproj, or --config")
    root = a.root.resolve()
    if a.write_pngs:
        a.write_pngs.mkdir(parents=True, exist_ok=True)
        (a.write_pngs / "digits-42.png").write_bytes(digits_png())
        (a.write_pngs / "red-circle.png").write_bytes(circle_png())
        print(f"wrote {a.write_pngs}/digits-42.png, red-circle.png")
        return 0
    a.q36 = a.q36 or root / "build-q4-sm75" / "strata-q36"
    work = a.work or pathlib.Path(tempfile.mkdtemp(prefix="qwen4-vision-"))
    work.mkdir(parents=True, exist_ok=True)
    xwork = a.xcheck_work or work / "xcheck"
    if a.xcheck_only or a.xcheck_llama_only:
        if a.dry_run:
            print(f"xcheck work {xwork}")
            return 0
        return 0 if xcheck(a, xwork) else 1
    exe = a.exe or root / "build-q4-sm75" / "saguaro-qfn"
    vexe = a.vision_exe or root / "build-vision-qfn" / "bin" / "vision-qfn"
    tok = a.tokenizer or work / "tokenizer"
    tok_cmd = [a.python, str(root / "tools" / "strata_tokenizer.py"), "--gguf", str(a.gguf), "--out", str(work)]
    vision = {"exe": str(vexe), "mmproj": str(a.mmproj), "model": str(a.gguf), "gpu": a.vision_gpu is not None,
              "max_tokens": 1024 if a.vision_gpu is not None else 576, "no_pad_resize": True}
    if a.vision_gpu is not None:
        vision["cuda_device"] = int(a.vision_gpu)
    cfg = {"exe": str(exe), "args": ["--native", str(a.gguf), "--max-context", str(a.ctx), "--vision"],
           "env": {"SAGUARO_NO_LARGEPAGES": "1"}, "cwd": str(root / "engines" / "qfn"), "tokenizer": str(tok),
           "model_name": "Qwen4-35B-A3B-vision-smoke", "arch": "qwen4exp", "gpu": [int(x) for x in a.gpu.split(",")],
           "port": a.port, "log": str(work / "server.log"), "vision": vision}
    if a.config is not None:   # (the setup's config: only the port, the log and the saved conversations moved)
        cfg = json.loads(a.config.read_text(encoding="utf-8"))
        cfg.update(port=a.port, log=str(work / "server.log"))
        if "--session-dir" in cfg["args"][:-1]:
            cfg["args"][cfg["args"].index("--session-dir") + 1] = str(work / "sessions")
        a.tokenizer = pathlib.Path(cfg["tokenizer"])
    cfg_path = work / "qwen4-vision-smoke.json"
    server = [a.python, str(root / "serve" / "server.py"), "--config", str(cfg_path), "--port", str(a.port),
              "--host", "127.0.0.1"]
    print(f"work {work}\ntokenizer: {' '.join(tok_cmd)}\nconfig: {json.dumps(cfg)}\nserver: {' '.join(server)}")
    if a.dry_run:
        return 0
    if a.tokenizer is None:
        subprocess.run(tok_cmd, check=True, cwd=str(root))
        tpl = root / "tools" / "qwen4" / "chat_template.jinja"
        if tpl.exists() and not (tok / "chat_template.jinja").exists():
            shutil.copy(tpl, tok / "chat_template.jinja")
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    if a.saves and "--session-dir" not in cfg["args"][:-1]:
        print("FAIL saves: the config has no --session-dir")
        return 1
    log = open(work / "server.out", "w")
    srv: dict = {}

    def start():
        """serve/server.py up and healthy (SystemExit-free: a RuntimeError says why)."""
        p = subprocess.Popen(server, cwd=str(root), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             env=dict(os.environ, SAGUARO_NO_BROWSER="1"))
        srv["p"] = p
        t0 = time.time()
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"the server exited ({p.returncode}); see {work / 'server.out'}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - t0 > a.load_timeout:
                raise RuntimeError(f"not ready in {a.load_timeout:.0f} s; see {work / 'server.out'}")
            time.sleep(2)

    def stop():
        p = srv.pop("p", None)
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=90)
        except Exception:   # noqa: BLE001
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()

    results = []
    try:
        t0 = time.time()
        try:
            start()
        except RuntimeError as e:
            print(f"FAIL load: {e}")
            return 1
        print(f"PASS load: ready in {time.time() - t0:.0f} s")
        ctx: dict = {}
        items = [("digits", check_digits), ("shape", check_shape), ("describe", check_describe),
                 ("followup", check_followup), ("text", check_text)]
        if a.saves:
            items += [("disk", lambda port, c: check_disk(a, cfg, start, stop, work / "server.log")),
                      ("save", lambda port, c: (stop(), check_save(a, cfg, work))[1])]
        for name, fn in items:
            t1 = time.time()
            try:
                ok, why = fn(a.port, ctx)
            except Exception as e:   # noqa: BLE001 - one item's failure must not hide the others
                ok, why = False, f"{type(e).__name__}: {e}"
            results.append(ok)
            print(f"{'PASS' if ok else 'FAIL'} {name}: {why} ({time.time() - t1:.1f} s)", flush=True)
    finally:
        stop()
        log.close()
    if a.xcheck:
        try:
            results.append(xcheck(a, xwork))
        except Exception as e:   # noqa: BLE001
            print(f"FAIL xcheck: {type(e).__name__}: {e}")
            results.append(False)
    print(f"vision smoke: {'PASS' if all(results) else 'FAIL'} ({sum(results)}/{len(results)}; logs in {work})")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
