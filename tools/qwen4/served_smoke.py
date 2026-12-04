#!/usr/bin/env python3
"""tools/qwen4/served_smoke.py - Qwen4 through the normal server, end to end: a test config (the shape the setup writes
for a runtime-path Qwen4: saguaro-qfn --native GGUF, no pack), serve/server.py on a spare port, then OpenAI requests,
one PASS / FAIL line each:

  answer      a plain question (thinking off) answers correctly and stops at the end token (finish_reason stop)
  stream      the same streamed: deltas, a stop, [DONE]
  thinking    thinking on: reasoning comes back apart from the answer, the answer is right
  tool        a tool call: get_weather with the city
  parallel    two conversations at once (config "parallel": 2 -> the engine's --batch 2), both right
  drafting    with --mtp SPEC (3: the model file's MTP block; or the MTP GGUF's path): a longer answer, right, and the
              engine's "drafts accepted A of O" line with O > 0 (the acceptance rate printed); it runs alone, after "parallel"
  saves       saved conversations: covered by tools/qwen4/saves_check.py (save, restart, restore; pause; priority)

    served_smoke.py --root CHECKOUT --gguf SHARD1.gguf [--gpu 0] [--port 8091] [--ctx 16384] [--dry-run]
                    [--gpu 0,1 --split-gpus 2 --mtp 3]   (drafting across a layer split)

CHECKOUT is a tree with the engine branch (saguaro/opus-qwen4-engine) and the front-end branch
(saguaro/opus-qwen4-frontend) merged and built (its saguaro-qfn at --exe). The tokenizer folder is written from the
GGUF with the checkout's tools/strata_tokenizer.py (the qwen4 pre-tokenizer) unless --tokenizer names one.
Exit 0 when every item passes.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "off"}


def post(port: int, body: dict, timeout: float = 600.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def chat(port: int, messages: list, **kw) -> dict:
    with post(port, {"model": "qwen4", "messages": messages, "temperature": 0, **kw}) as r:
        return json.loads(r.read())


def ask(q: str) -> list:
    return [{"role": "user", "content": q}]


def check_answer(port: int):
    r = chat(port, ask("What is the capital of France? Answer in one short sentence."), max_tokens=128, **THINK_OFF)
    c = r["choices"][0]
    text = c["message"].get("content") or ""
    return "Paris" in text and c.get("finish_reason") == "stop", f"{text!r} finish={c.get('finish_reason')}"


def check_stream(port: int):
    body = {"model": "qwen4", "messages": ask("What is the capital of Germany? Answer in one short sentence."),
            "temperature": 0, "max_tokens": 128, "stream": True, **THINK_OFF}
    text, finish, done, chunks = "", None, False, 0
    with post(port, body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            ch = json.loads(data)["choices"]
            if ch:
                chunks += 1
                text += (ch[0].get("delta") or {}).get("content") or ""
                finish = ch[0].get("finish_reason") or finish
    return "Berlin" in text and finish == "stop" and done and chunks > 1, f"{chunks} chunks {text!r} finish={finish} done={done}"


def check_thinking(port: int):
    r = chat(port, ask("What is 17 * 23? Reply with the number."), max_tokens=4096,
             chat_template_kwargs={"enable_thinking": True})
    m = r["choices"][0]["message"]
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    text = m.get("content") or ""
    ok = "391" in text and len(reasoning) > 0 and "<think>" not in text and "</think>" not in text
    return ok, f"reasoning {len(reasoning)} chars, answer {text[-80:]!r}"


def check_tool(port: int):
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "The current weather in a city",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                              "required": ["city"]}}}]
    r = chat(port, ask("What is the weather in Paris right now? Use the tool."), tools=tools, max_tokens=512, **THINK_OFF)
    c = r["choices"][0]
    calls = c["message"].get("tool_calls") or []
    ok = bool(calls) and calls[0]["function"]["name"] == "get_weather" and \
        "paris" in json.loads(calls[0]["function"].get("arguments") or "{}").get("city", "").lower()
    return ok, f"tool_calls {json.dumps(calls)[:160]} finish={c.get('finish_reason')}"


def check_parallel(port: int):
    qs = [("What is the capital of Japan? Answer in one short sentence.", "Tokyo"),
          ("What is the capital of Italy? Answer in one short sentence.", "Rome")]
    out = [None, None]
    t0 = time.time()

    def run(i):
        try:
            out[i] = chat(port, ask(qs[i][0]), max_tokens=128, **THINK_OFF)["choices"][0]["message"].get("content") or ""
        except Exception as e:   # noqa: BLE001 - reported below
            out[i] = f"ERROR {e}"
    th = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    ok = all(want in (got or "") for (_, want), got in zip(qs, out))
    return ok, f"{out[0]!r} | {out[1]!r} in {time.time() - t0:.1f} s"


def check_drafting(port: int, logs: list):
    r = chat(port, ask("List the first ten prime numbers, separated by commas, and nothing else."), max_tokens=256,
             **THINK_OFF)
    text = r["choices"][0]["message"].get("content") or ""
    import re
    acc = []
    for f in logs:
        try:
            acc += re.findall(r"drafts accepted (\d+) of (\d+)", pathlib.Path(f).read_text(errors="replace"))
        except OSError:
            pass
    a, o = (int(acc[-1][0]), int(acc[-1][1])) if acc else (0, 0)
    ok = "2, 3, 5, 7, 11, 13, 17, 19, 23, 29" in text.replace("\n", " ") and o > 0
    return ok, f"{text[:80]!r}; drafts accepted {a} of {o} ({100.0 * a / o if o else 0:.0f}%)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--gguf", type=pathlib.Path, required=True)
    ap.add_argument("--exe", type=pathlib.Path, default=None, help="saguaro-qfn (default: ROOT/build-q4-sm75/saguaro-qfn)")
    ap.add_argument("--python", default=sys.executable, help="the server's Python (the setup's venv)")
    ap.add_argument("--tokenizer", type=pathlib.Path, default=None)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--mtp", default=None, help="drafting: 3 (the model file's MTP block) or the MTP GGUF's path")
    ap.add_argument("--split-gpus", type=int, default=0, help="N: the layers split over the first N --gpu cards (as the setup)")
    ap.add_argument("--engine-args", default="", help="more engine args in the config (e.g. --split-layers 18,22)")
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = a.root.resolve()
    exe = a.exe or root / "build-q4-sm75" / "saguaro-qfn"
    work = a.work or pathlib.Path(tempfile.mkdtemp(prefix="qwen4-served-"))
    work.mkdir(parents=True, exist_ok=True)
    tok = a.tokenizer or work / "tokenizer"
    tok_cmd = [a.python, str(root / "tools" / "strata_tokenizer.py"), "--gguf", str(a.gguf), "--out", str(work)]
    cfg = {"exe": str(exe), "args": ["--native", str(a.gguf), "--max-context", str(a.ctx)],
           "env": {"SAGUARO_NO_LARGEPAGES": "1"}, "cwd": str(root / "engines" / "qfn"), "tokenizer": str(tok),
           "model_name": "Qwen4-35B-A3B-smoke", "arch": "qwen4exp", "gpu": [int(x) for x in a.gpu.split(",")],
           "port": a.port, "log": str(work / "server.log")}
    if a.split_gpus > 1:   # (a MoE split: the MTP block on its last card)
        cfg["args"] += ["--split-gpus", str(a.split_gpus)]
    if a.engine_args:
        cfg["args"] += a.engine_args.split()
    if a.mtp:   # (as the setup writes it; with "parallel" > 1 a conversation drafts while it decodes alone)
        cfg["args"] += ["--mtp", a.mtp]
    if a.parallel > 1:
        cfg["parallel"] = a.parallel
    cfg_path = work / "qwen4-smoke.json"
    server = [a.python, str(root / "serve" / "server.py"), "--config", str(cfg_path), "--port", str(a.port),
              "--host", "127.0.0.1"]
    print(f"work {work}\ntokenizer: {' '.join(tok_cmd)}\nconfig: {json.dumps(cfg)}\nserver: {' '.join(server)}")
    if a.dry_run:
        return 0
    if a.tokenizer is None:
        subprocess.run(tok_cmd, check=True, cwd=str(root))
        tpl = root / "tools" / "qwen4" / "chat_template.jinja"   # (the front end's template, when the checkout has it)
        if tpl.exists():
            shutil.copy(tpl, tok / "chat_template.jinja")
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    log = open(work / "server.out", "w")
    p = subprocess.Popen(server, cwd=str(root), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    results = []
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None:
                print(f"FAIL load: the server exited ({p.returncode}); see {work / 'server.out'}")
                return 1
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - t0 > a.load_timeout:
                print(f"FAIL load: not ready in {a.load_timeout:.0f} s; see {work / 'server.out'}")
                return 1
            time.sleep(2)
        print(f"PASS load: ready in {time.time() - t0:.0f} s")
        checks = [("answer", check_answer), ("stream", check_stream), ("thinking", check_thinking), ("tool", check_tool)]
        if a.parallel > 1:
            checks.append(("parallel", check_parallel))
        if a.mtp:
            checks.append(("drafting", lambda port: check_drafting(port, [work / "server.out", work / "server.log"])))
        for name, fn in checks:
            try:
                ok, why = fn(a.port)
            except Exception as e:   # noqa: BLE001 - one item's failure must not hide the others
                ok, why = False, f"{type(e).__name__}: {e}"
            results.append(ok)
            print(f"{'PASS' if ok else 'FAIL'} {name}: {why}", flush=True)
        print("NOTE saves: saved conversations, restore points, pause and priority: tools/qwen4/saves_check.py")
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=60)
        except Exception:   # noqa: BLE001
            os.killpg(p.pid, signal.SIGKILL)
        log.close()
    print(f"served smoke: {'PASS' if all(results) else 'FAIL'} ({sum(results)}/{len(results)}; logs in {work})")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
