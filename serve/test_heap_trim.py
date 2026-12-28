"""serve/test_heap_trim.py - long-soak-toy-144 (1.4.4): the server's own heap trim.

The 20,000-request soak (PLAN-long-soak-toy-144.md) measured the server's RSS growing ~1 KB per request while
every figure the server keeps itself stayed flat, and the growth sat in glibc's per-thread arena tops - HTTP/1.0
gives every request its own connection thread, and the server had no way to hand the heap's freed pages back.
The host does (app/model_host/host_ram.hpp:49, QFN's heap_trim_beside, engines/qfn/include/saguaro_qfn/core/
idle_host_ram.hpp:125); this is that port for the server: at most one malloc_trim(0) per interval, on a thread
of its own, behind SAGUARO_SERVER_HEAP_TRIM ("0": off), one line at load that says it is on.

    python -m unittest serve.test_heap_trim -v
"""
import contextlib
import io
import os
import subprocess
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path[:0] = [ROOT]

from serve import server as SV  # noqa: E402


class HeapTrimmerTest(unittest.TestCase):
    def test_trims_at_most_once_per_interval(self):
        calls = []
        t = SV.HeapTrimmer(every_s=60.0, trim=lambda: calls.append(1) or True)
        self.assertTrue(t.maybe_trim(now=1000.0))     # (the first one goes)
        self.assertFalse(t.maybe_trim(now=1030.0))    # (inside the interval: not again)
        self.assertTrue(t.maybe_trim(now=1061.0))     # (past it: again)
        self.assertEqual(len(calls), 2)

    def test_switch_off_starts_nothing_and_says_nothing(self):
        with mock.patch.dict(os.environ, {"SAGUARO_SERVER_HEAP_TRIM": "0"}):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertIsNone(SV.start_heap_trim())
        self.assertEqual(out.getvalue(), "")

    def test_switch_on_starts_one_thread_and_logs_one_line(self):
        with mock.patch.dict(os.environ, {"SAGUARO_SERVER_HEAP_TRIM": "1"}):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                th = SV.start_heap_trim()
        self.assertIsNotNone(th)
        self.assertTrue(th.daemon)
        self.assertIn("heap trim is on", out.getvalue())
        # (the singleton: a second serve() in the same process starts nothing more and says nothing more)
        with mock.patch.dict(os.environ, {"SAGUARO_SERVER_HEAP_TRIM": "1"}):
            out2 = io.StringIO()
            with contextlib.redirect_stdout(out2):
                self.assertIsNone(SV.start_heap_trim())
        self.assertEqual(out2.getvalue(), "")

    def test_trim_returns_the_freed_heap(self):
        # 600 x 64 KiB blocks sit under glibc's mmap threshold, so they live on the brk heap; freed, glibc keeps
        # the pages until a trim hands them back.  The child says how much RSS the one trim gave back.
        code = (
            "import gc, sys\n"
            f"sys.path.insert(0, {ROOT!r})\n"
            "from serve import server as SV\n"
            "def rss():\n"
            "    for line in open('/proc/self/status'):\n"
            "        if line.startswith('VmRSS'):\n"
            "            return int(line.split()[1])\n"
            "bufs = [bytearray(65536) for _ in range(600)]\n"
            "for b in bufs:\n"
            "    b[0] = 1\n"
            "del bufs\n"
            "gc.collect()\n"
            "before = rss()\n"
            "assert SV.heap_trim_now()\n"
            "gc.collect()\n"
            "after = rss()\n"
            "print(before - after)\n"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        dropped_kb = int(r.stdout.strip().splitlines()[-1])
        self.assertGreaterEqual(dropped_kb, 16 * 1024,
                                f"the trim gave back only {dropped_kb} KB of the ~37 MB freed")


if __name__ == "__main__":
    unittest.main()