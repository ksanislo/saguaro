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
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path[:0] = [ROOT]

from serve import server as SV  # noqa: E402


def _stop(p: subprocess.Popen) -> None:
    """End a started server child (test cleanup): asked with SIGTERM - main() handles it and ends - then killed if it
    stands; the output pipe is closed after, as test_stop's Proc.close does.  Never leaves a server (or its port)."""
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)
    if p.stdout is not None:
        try:
            p.stdout.close()
        except (OSError, ValueError):
            pass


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

    @unittest.skipUnless(sys.platform.startswith("linux"), "glibc's malloc_trim")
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

    @unittest.skipUnless(sys.platform.startswith("linux"), "glibc's malloc_trim")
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

    @unittest.skipUnless(sys.platform.startswith("linux"), "glibc's malloc_trim")
    def test_production_start_starts_the_trim(self):
        # (The review's HIGH finding: production never calls serve() - main() serves through serve_loading()/take_over()
        #  - so the trim has to start from main() too, or the fix is inert on the path the soak measured.  This runs the
        #  real entry point (python -m serve.server --engine mock) and waits for its one load line.  Before the wiring
        #  the line never comes and the child's "ready:" line ends the wait, so the test fails in about a second.)
        with tempfile.TemporaryDirectory() as tmpd:
            e = dict(os.environ, SAGUARO_SERVER_HEAP_TRIM="1", SAGUARO_SERVER_LOG="0", SAGUARO_NOTES_DIR=tmpd)
            for k in ("SAGUARO_SUPERVISOR", "SAGUARO_RESTART_ON_UPDATE", "SAGUARO_SWITCH"):
                e.pop(k, None)
            p = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine", "mock", "--port", "0"],
                                 env=e, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1)
            self.addCleanup(_stop, p)
            lines = queue.Queue()

            def pump():
                try:
                    for line in p.stdout:
                        lines.put(line)
                except (OSError, ValueError):    # (the pipe closed under us at cleanup: the child has ended)
                    pass
                finally:
                    lines.put(None)

            threading.Thread(target=pump, daemon=True).start()
            seen = []
            found = False
            end = time.monotonic() + 30
            while time.monotonic() < end:
                try:
                    line = lines.get(timeout=max(0.05, end - time.monotonic()))
                except queue.Empty:
                    break
                if line is None:                      # (the child ended: its whole output is in `seen`)
                    break
                seen.append(line)
                if "heap trim is on" in line:
                    found = True
                    break
                if "ready: http://" in line:          # (the server is fully up: a load line, if it came, came before)
                    break
            self.assertTrue(found, "main() came up but the heap-trim load line never did - the production start path "
                                   "does not start the trim:\n" + "".join(seen[-25:]))


if __name__ == "__main__":
    unittest.main()
