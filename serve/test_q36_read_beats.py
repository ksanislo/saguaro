"""Qwen4 (q36): the live prompt-read rate while a read runs.  A q36 chunk is 4096 tokens on a split (seconds of work):
the engine reports the read between its PP lines with RHB beats (`RHB rid=0 stage=read done= new= reused= pass=i/n
ms= stage_ms=0 pos0= chunk=`, QFN's heartbeat format), so the Monitor's row, /metrics' live.prefill_tok_s and the
server's "reading the prompt" log line carry a rate during the read - not 0 / nothing until the first chunk ends.

The real QFN driver + the real Service, against a fake engine speaking q36's lines (BGEN admission, RHB, PP, RDONE)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import qfn_engine as QE  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, _qfn_engine_class, serve  # noqa: E402

FAKE = r'''import sys, threading, queue, time, random
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
CH, CHUNK_S, LAYERS = 2048, 1.6, 40
lines = queue.Queue()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l == "STOP" or l.startswith(("BSTOP", "BYIELD")):
            continue
        lines.put(l)
    lines.put("QUIT")
threading.Thread(target=reader, daemon=True).start()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
while True:
    line = lines.get()
    if line == "QUIT":
        break
    f = line.split()
    if not f or f[0] not in ("BGEN", "GEN"):
        continue
    ids = [int(x) for x in f[-1].split(",")]
    adm = f[0] == "BGEN"
    s = int(f[1]) if adm else 0
    print(f"INFO ctx_source=none ctx_reused=0 ctx_prompt={len(ids)}", flush=True)
    print("RESUME 0", flush=True)
    fresh, got, t0 = len(ids), 0, time.time()
    while got < fresh:
        T = min(CH, fresh - got)
        for i in range(1, 7):                       # beats inside the chunk: its layers passed so far
            time.sleep(CHUNK_S / 7)
            ms = (time.time() - t0) * 1000
            print(f"RHB rid=0 stage=read done={got} new={fresh} reused=0 pass={i * LAYERS // 7}/{LAYERS} ms={ms:.0f} "
                  f"stage_ms=0 pos0={got} chunk={T}", flush=True)
        time.sleep(CHUNK_S / 7)
        got += T
        ms = (time.time() - t0) * 1000
        print(f"PP {got} {fresh} {ms:.0f} {got / max(ms, 1e-3) * 1000:.1f} new_read={got} read_ms={ms:.1f} rid=0", flush=True)
    print(f"RDONE rid=0 new={got} ms={(time.time() - t0) * 1000:.1f}", flush=True)
    if not adm:
        print("T 11", flush=True)
        print(f"DONE 1 {len(ids)} 5.0 1.0 length 0 0 0 0 0 0 0 0.0 {got} 0", flush=True)
        continue
    print("T 11", flush=True)
    print(f"DONE 1 {len(ids)} 5.0 1.0 length 0 0 0 0 0 0 0 0.0 {got} 0", flush=True)
    print(f"BADM {s} 0", flush=True)
'''


class Qwen4LiveReadRate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_q36.py"
        script.write_text(FAKE, encoding="utf-8")
        real = QE.subprocess.Popen
        env = mock.patch.dict(os.environ, {"SAGUARO_SLOT_SOLO": "0", "SAGUARO_SLOT_KEEP": "0"})
        env.start()
        self.addCleanup(env.stop)
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = _qfn_engine_class()("saguaro-qfn", ["--batch", "4"])
        tok = ByteTokenizer()
        self.eng.tokenizer = tok
        self.svc = Service(self.eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.fifo.set_capacity(4)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.eng.unload()
        self.tmp.cleanup()

    def test_rate_shows_inside_the_first_chunk_and_in_the_log_line(self):
        body = json.dumps({"model": "m", "max_tokens": 1, "temperature": 0,
                           "messages": [{"role": "user", "content": "abcdefgh" * 520}]}).encode()   # ~4.2K tokens: 3 chunks
        out = io.StringIO()
        reply = {}

        def post():
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            reply["r"] = urllib.request.urlopen(req, timeout=60).read()

        with contextlib.redirect_stdout(out):
            th = threading.Thread(target=post)
            th.start()
            seen = []
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.5:          # inside the first chunk (1.6 s): no PP line yet
                time.sleep(0.1)
            m = json.loads(urllib.request.urlopen(self.base + "/metrics", timeout=10).read())
            live = m["live"]
            rows = [c for c in live.get("chats", []) if c.get("state") == "reading"]
            seen.append((live.get("prefill_tok_s"), [c.get("prefill_tok_s") for c in rows]))
            th.join(60)
        self.assertIn("r", reply)
        rate, row_rates = seen[0]
        self.assertTrue(rate and rate > 0, seen)           # the engine-total live figure inside chunk 1
        self.assertTrue(row_rates and row_rates[0] and row_rates[0] > 0, seen)   # and the chat's own row
        lines = [ln for ln in out.getvalue().splitlines() if "reading the prompt:" in ln]
        self.assertTrue(lines, out.getvalue()[-2000:])
        self.assertTrue(any(" tok/s, " in ln for ln in lines), lines)   # the log line carries the rate

    def test_the_engine_speaks_it(self):
        src = (ROOT / "engines/qfn/src/qwen35/q36_engine.cu").read_text(encoding="utf-8")
        self.assertIn('"RHB rid=0 stage=read done=%lld new=%lld reused=%zu pass=%d/%d ms=%.0f stage_ms=0 pos0=%lld chunk=%d\\n"',
                      src)


if __name__ == "__main__":
    unittest.main()
