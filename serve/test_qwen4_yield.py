"""Qwen4 (q36): a long prompt read gives way to a much shorter request (BYIELD <slot> -> YIELDED <slot> <tokens>),
so the short one is answered during the long read and the long read goes on from where it stopped.

The real QFN driver (serve/qfn_engine.py) runs against a fake engine speaking q36's lines (PP per chunk with new_read=,
RDONE, DONE cancel, BADM, BT, BDONE)."""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import qfn_engine as QE

FAKE = r'''import sys, threading, queue, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
lines, yield_to = queue.Queue(), [None]
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l.startswith("BYIELD "):
            yield_to[0] = int(l.split()[1])
        elif l not in ("STOP",) and not l.startswith("BSTOP"):
            lines.put(l)
    lines.put("QUIT")
threading.Thread(target=reader, daemon=True).start()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
held = {}                                    # session -> the prompt prefix it holds
REPLY = [11, 12, 257]
CH = 128
while True:
    line = lines.get()
    if line == "QUIT":
        break
    f = line.split()
    ids = [int(x) for x in f[-1].split(",")]
    adm = f[0] == "BGEN"
    s = int(f[1]) if adm else 0
    reuse = max((len(h) for h in held.values() if h == ids[:len(h)]), default=0)
    note(f"{f[0]} {s} {len(ids)} reused={reuse}")
    print(f"INFO ctx_source={'gpu' if reuse else 'none'} ctx_reused={reuse} ctx_prompt={len(ids)}", flush=True)
    print(f"RESUME {reuse}", flush=True)
    fresh, got, t0, yielded = len(ids) - reuse, 0, time.time(), None
    yield_to[0] = None
    while got < fresh:
        got = min(fresh, got + CH)
        time.sleep(0.03)
        ms = (time.time() - t0) * 1000
        print(f"PP {got} {fresh} {ms:.0f} {got / max(ms, 1e-3) * 1000:.1f} new_read={got} read_ms={ms:.1f} rid=0", flush=True)
        ys = yield_to[0]
        yield_to[0] = None
        if ys is not None and got < fresh and fresh - got > CH:
            yielded = ys
            break
    held[yielded if yielded is not None else s] = ids[:reuse + got]
    print(f"RDONE rid=0 new={got} ms={(time.time() - t0) * 1000:.1f}", flush=True)
    if yielded is not None:
        note(f"YIELDED {yielded} {reuse + got}")
        print(f"YIELDED {yielded} {reuse + got}", flush=True)
        print(f"DONE 0 {len(ids)} 5.0 0.0 cancel 0 0 {reuse} 0 0 0 0 0.0 {got} 0", flush=True)
        if adm:
            print(f"BADM {s} 0", flush=True)
        continue
    if not adm:
        for t in REPLY:
            print(f"T {t}", flush=True)
        print(f"DONE {len(REPLY)} {len(ids)} 5.0 1.0 stop 0 0 {reuse} 0 0 0 0 0.0 {got} 0", flush=True)
        continue
    print(f"T {REPLY[0]}", flush=True)
    print(f"DONE 1 {len(ids)} 5.0 1.0 length 0 0 {reuse} 0 0 0 0 0.0 {got} 0", flush=True)
    print(f"BADM {s} 1", flush=True)
    for t in REPLY[1:]:
        print(f"BT {s} {t}", flush=True)
    print(f"BDONE {s} {len(REPLY)} stop 1.0", flush=True)
'''


class Qwen4GivesWay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_q36.py"
        script.write_text(FAKE, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(self.log)])

    def tearDown(self):
        self.eng.unload()
        self.tmp.cleanup()

    def run(self, result=None):
        with mock.patch.dict(os.environ, {"SAGUARO_SLOT_SOLO": "0", "SAGUARO_SLOT_KEEP": "0"}):
            return super().run(result)

    def test_a_short_request_goes_in_during_a_long_read(self):
        long_ids = [1000 + i % 90 for i in range(12800)]      # 100 chunks of 128 at 30 ms: about 3 s of reading
        short_ids = [2000 + i % 90 for i in range(200)]
        done = {}

        def ask(name, ids):
            out = [t for t in self.eng.generate_batched(list(ids), 8, {}, threading.Event()) if t is not None]
            done[name] = (time.monotonic(), out)

        a = threading.Thread(target=ask, args=("long", long_ids))
        a.start()
        deadline = time.monotonic() + 10
        while not (self.log.exists() and "GEN 0 12800" in self.log.read_text()) and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.3)                                       # the long read is under way
        b = threading.Thread(target=ask, args=("short", short_ids))
        b.start()
        a.join(30)
        b.join(30)
        self.assertEqual(done["long"][1], [11, 12, 257])
        self.assertEqual(done["short"][1], [11, 12, 257])
        self.assertLess(done["short"][0], done["long"][0])    # answered during the long read
        log = self.log.read_text().splitlines()
        y = [ln for ln in log if ln.startswith("YIELDED")]
        self.assertEqual(len(y), 1, log)
        slot, at = int(y[0].split()[1]), int(y[0].split()[2])
        resend = [ln for ln in log if ln.startswith(f"BGEN {slot} 12800")]
        self.assertTrue(resend, log)
        self.assertEqual(int(resend[-1].split("reused=")[1]), at)   # it went on where it gave way, nothing re-read


    def test_the_engine_speaks_it(self):
        src = (Path(__file__).resolve().parents[1] / "engines/qfn/src/qwen35/q36_engine.cu").read_text(encoding="utf-8")
        self.assertIn('std::printf("YIELDED %d %lld\\n", yielded, (long long) (reuse + got));', src)
        self.assertIn("if (ctl_req.load()) yield_want.store(std::atoi(it->c_str() + 6));", src)   # (poll_control)


if __name__ == "__main__":
    unittest.main()
