"""serve/logctx.py's RotatingLog and open_log: the run's log file's size cap (PLAN-log-size-145).

At the cap ("log_max_mb", default 100 MiB, 0 = no limit) the log moves to <name>.log.1 - one older file kept -
and a new file starts: between whole lines, without losing a line, without stopping the engine (its lines go on
through the pump thread into the new file).  An existing big log moves once at the next start, never deleted.
The readers (the crash page's tail, the Monitor's figures) go on across the move.

CPU only, no engine, no card.  Run: python3 -m unittest serve.test_log_rotation
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from serve import logctx


class RotatingLogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="saguaro-logrot-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)   # (RULES: every file the test makes goes)

    def path(self, name="run.log"):
        return os.path.join(self.tmp, name)

    def lines_in(self, p):
        return Path(p).read_text(encoding="utf-8").splitlines() if os.path.exists(p) else []

    def test_past_the_cap_the_log_moves_and_one_older_file_is_kept(self):
        log = logctx.RotatingLog(self.path(), max_bytes=200)
        written = [f"line {i:03d} " + "x" * 20 for i in range(40)]     # 30 bytes each: the cap passes several times
        for s in written:
            log.write(s + "\n")
        log.close()
        self.assertTrue(os.path.exists(self.path() + ".1"))
        old, new = self.lines_in(self.path() + ".1"), self.lines_in(self.path())
        self.assertTrue(old and new)
        every = old + new                                              # (the move keeps the tail whole: no line torn,
        self.assertEqual(every, written[-len(every):])                 #  none said twice, the older file replaced)
        self.assertLessEqual(os.path.getsize(self.path() + ".1"), 230)   # (the older file stays near the cap)

    def test_the_second_move_replaces_the_one_older_file(self):
        log = logctx.RotatingLog(self.path(), max_bytes=500)
        for i in range(20):
            log.write(f"round {i} " + "y" * 32 + "\n")
        log.close()
        self.assertTrue(os.path.exists(self.path() + ".1"))
        for i in range(20):
            log.write(f"again {i} " + "z" * 32 + "\n")
        log.close()
        now = self.lines_in(self.path() + ".1") + self.lines_in(self.path())
        self.assertTrue(now)
        self.assertTrue(all(x.startswith("again") for x in now))   # (one older file kept: the first was replaced)
        self.assertEqual(len(now), len(set(now)))                  # (no line said twice across the two files)

    def test_a_line_longer_than_the_cap_goes_whole_into_one_file(self):
        log = logctx.RotatingLog(self.path(), max_bytes=64)
        long_line = "L" * 300 + "\n"
        log.write("short\n")
        log.write(long_line)
        log.write("after\n")
        log.close()
        for p in (self.path(), self.path() + ".1"):
            for ln in self.lines_in(p):
                self.assertIn(ln, ("short", "after", "L" * 300))        # (no half line in either file)

    def test_zero_is_no_limit(self):
        log = logctx.RotatingLog(self.path(), max_bytes=0)
        for i in range(50):
            log.write("z" * 40 + "\n")
        log.close()
        self.assertFalse(os.path.exists(self.path() + ".1"))
        self.assertGreater(os.path.getsize(self.path()), 100)

    def test_an_existing_big_log_moves_once_at_the_open_never_deleted(self):
        big = "old line\n" * 50                                        # (the 1.2 GB production log's shape, small)
        Path(self.path()).write_text(big, encoding="utf-8")
        log = logctx.open_log(self.path(), max_bytes=200)
        log.write("fresh\n")
        log.close()
        self.assertEqual(self.lines_in(self.path() + ".1"), ["old line"] * 50)   # (moved, not deleted)
        self.assertEqual(self.lines_in(self.path()), ["fresh"])
        self.assertFalse(os.path.exists(self.path() + ".2"))

    def test_one_handle_per_path_for_the_whole_process(self):
        a = logctx.open_log(self.path(), max_bytes=100)
        b = logctx.open_log(self.path(), max_bytes=100)
        self.assertIs(a, b)                                            # (the tee, the engine and the vision encoder
        a.write("one\n")                                               #  share the handle: the size is counted once)
        a.close()
        a.write("two\n")                                               # (a write after close reopens: the next
        a.close()                                                      #  start and the server's tee go on)
        self.assertEqual(self.lines_in(self.path()), ["one", "two"])
        c = logctx.open_log(self.path(), max_bytes=100)
        c.close()

    def test_set_log_limit_reads_the_config_key(self):
        default = logctx.LOG_MAX_BYTES_DEFAULT
        try:
            logctx.set_log_limit(None)
            self.assertEqual(logctx.log_limit(), default)
            logctx.set_log_limit("0")
            self.assertEqual(logctx.log_limit(), 0)
            logctx.set_log_limit(0)
            self.assertEqual(logctx.log_limit(), 0)
            logctx.set_log_limit("256")
            self.assertEqual(logctx.log_limit(), 256 << 20)
            logctx.set_log_limit("not a number")
            self.assertEqual(logctx.log_limit(), default)
            logctx.set_log_limit(-5)
            self.assertEqual(logctx.log_limit(), 0)
        finally:
            logctx.set_log_limit(None)

    def test_needs_pipe_only_when_a_capped_log_moves_its_file(self):
        capped = logctx.RotatingLog(self.path(), max_bytes=100)
        self.assertTrue(logctx.needs_pipe(capped))
        capped.close()
        free = logctx.RotatingLog(self.path("free.log"), max_bytes=0)
        self.assertFalse(logctx.needs_pipe(free))
        free.close()
        self.assertFalse(logctx.needs_pipe(None))
        with open(os.devnull, "ab") as devnull:
            self.assertFalse(logctx.needs_pipe(devnull))

    def test_a_capped_log_writes_bytes_and_text_alike(self):
        log = logctx.RotatingLog(self.path(), max_bytes=0)
        log.write("text line\n")
        log.write(b"byte line\n")
        log.close()
        self.assertEqual(self.lines_in(self.path()), ["text line", "byte line"])


class ReadersGoOnAcrossTheMoveTest(unittest.TestCase):
    """The readers the plan names (the crash page's tail, the Monitor's figures) keep working after the move."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="saguaro-logrot-read-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.log = os.path.join(self.tmp, "run.log")

    def test_the_crash_pages_tail_reads_the_new_file_after_the_move(self):
        from serve.qfn_engine import start_log_tail
        Path(self.log).write_text("before the move\n" * 10, encoding="utf-8")
        offset = os.path.getsize(self.log)                 # where an engine start began
        log = logctx.RotatingLog(self.log, max_bytes=100)  # the move happens at the next write past the cap
        log.write("after the move\n")
        log.close()
        tail = start_log_tail(self.log, offset)            # (the offset is past the new file's end)
        self.assertIn("after the move", tail)

    def test_the_hint_readers_read_the_new_file_after_the_move(self):
        """Finding 3 of REVIEW-RESULT-log-size-145: the clamp-to-EOF readers (the start hint / marks / stage / cost
        readers) clamped `min(offset, size)`, so after a move - the offset past the new file's end - they read from
        the new file's END, i.e. nothing.  They now reset to the new file's start, like the tail readers above."""
        from serve.qfn_engine import start_log_marks, start_log_text
        Path(self.log).write_text("before the move\n" * 10, encoding="utf-8")
        offset = os.path.getsize(self.log)                 # where an engine start began
        log = logctx.RotatingLog(self.log, max_bytes=100)  # the file is past the cap: it moves at the open
        log.write("hsa_exception during start\n")          # the new file's content, past the old offset
        log.close()
        self.assertIn("hsa_exception", start_log_text(self.log, offset))   # (reads the new file, not nothing)
        self.assertIn("hsa_exception", start_log_marks(self.log, offset))

    def test_the_momitors_engine_log_figures_restart_on_the_new_file(self):
        from serve.engine_stats import EngineLog
        Path(self.log).write_text("[saguaro] decode expert cache hit rate: 50.0% (5 hits / 10 lookups)\n",
                                  encoding="utf-8")
        el = EngineLog()
        first = el.poll(self.log, 0)["counts"]
        self.assertEqual(first["hits"], 5)
        with open(self.log, "ab") as f:                    # (more lines land first: the reader's place moves on)
            f.write(b"[saguaro] some other engine line\n" * 5)
        el.poll(self.log, 0)
        log = logctx.RotatingLog(self.log, max_bytes=10)   # the move: the old lines went to .log.1
        log.write("[saguaro] decode expert cache hit rate: 100.0% (2 hits / 2 lookups)\n")
        log.close()
        second = el.poll(self.log, 0)["counts"]            # (the file shrank under the reader: it goes on)
        self.assertEqual(second["hits"], 7)                # (5 from before + the 2 the new file holds)

    def test_the_load_pages_progress_reads_the_new_file(self):
        from serve.server import engine_log_tail
        Path(self.log).write_text("older start\n" * 5, encoding="utf-8")
        offset = os.path.getsize(self.log)
        log = logctx.RotatingLog(self.log, max_bytes=50)
        log.write("the engine's last line\n")
        log.close()
        self.assertIn("the engine's last line", engine_log_tail(self.log, offset))


class VisionEncoderGoesOnAcrossTheMoveTest(unittest.TestCase):
    """Finding 1 of REVIEW-RESULT-log-size-145: the server's own Vision encoder (every non-elastic `"vision"`
    config, server.py's Vision._start) must not inherit the capped log's descriptor: its stderr goes through the
    pump thread into the shared handle, so its lines go on into the new file across a move - none land in
    .log.1 past the cap, and none are lost when .log.1 is replaced (an inherited descriptor would keep writing
    the moved file, then the unlinked one).  A fake encoder stands in for the real one (the pattern of
    test_batch_admit_fallback's fake engine: sys.executable + a script, the real Popen below it)."""

    FAKE = """\
import sys
n = 0
sys.stdout.write("READY\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
    sys.stderr.write("ENC line %03d\\n" % n)
    sys.stderr.flush()
    sys.stdout.write("WROTE %03d\\n" % n)
    sys.stdout.flush()
    n += 1
"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="saguaro-logrot-vision-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)   # (RULES: every file the test makes goes)
        self.log = os.path.join(self.tmp, "run.log")
        self.script = os.path.join(self.tmp, "fake_vision.py")
        Path(self.script).write_text(self.FAKE, encoding="utf-8")

    def lines_in(self, p):
        return Path(p).read_text(encoding="utf-8").splitlines() if os.path.exists(p) else []

    def wait_for_line(self, text, timeout=10.0):
        """The pump thread's write of the encoder's line has landed (the file says so) before the test moves on."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if any(text in ln for p in (self.log, self.log + ".1") for ln in self.lines_in(p)):
                return
            time.sleep(0.05)
        self.fail("the encoder's line never reached the log: " + text)

    def force_move(self, vlog):
        """One filler line at a time until the log moves: its size falls back (the new file starts empty).  The
        pump is drained (wait_for_line) whenever this runs, so the filler is the only writer between moves."""
        prev = os.path.getsize(self.log)
        vlog.write("P" * 40 + "\n")
        return os.path.getsize(self.log) < prev

    def test_the_encoder_lines_go_on_into_the_new_file(self):
        from unittest import mock
        from serve import server
        real = subprocess.Popen

        def popen(cmd, **kw):
            return real([sys.executable, self.script, *cmd[1:]], **kw)

        cap = 400        # (big enough that no move happens by itself between the encoder's lines: the test's
                         #  filler writes are the only ones that move the log, at known points)
        vlog = logctx.RotatingLog(self.log, max_bytes=cap)
        self.addCleanup(vlog.close)
        cfg = {"exe": "saguaro-vision-fake", "mmproj": os.path.join(self.tmp, "fake.mmproj")}
        with mock.patch.object(server.subprocess, "Popen", popen):
            vision = server.Vision(cfg, log=vlog)
        self.addCleanup(shutil.rmtree, str(vision.dir), True)   # (picture_dir's folder: the test's own, not atexit's)
        self.addCleanup(vision._stop)

        def go():
            """One line from the encoder: the fake writes it to its stderr (the pump takes it) and confirms on
            stdout, so the test knows the line is in the pipe before it forces the next move."""
            vision.proc.stdin.write("GO\n")
            vision.proc.stdin.flush()
            return vision.proc.stdout.readline().strip()

        self.assertEqual(go(), "WROTE 000")
        self.wait_for_line("ENC line 000")
        while not self.force_move(vlog):
            pass                                 # move #1: ENC 000 and the filler go to .log.1
        for i in range(1, 12):
            self.assertEqual(go(), "WROTE %03d" % i)
            self.wait_for_line("ENC line %03d" % i)
        # the encoder's lines went through the shared handle, counted against the cap: .log.1 stays near the cap
        self.assertLessEqual(os.path.getsize(self.log + ".1"), cap + 64)
        while not self.force_move(vlog):
            pass                                 # move #2: .log.1 is replaced - an inherited descriptor would
                                                 #  point at the unlinked inode from here, losing every line
        moved = self.lines_in(self.log + ".1")
        for i in range(1, 12):
            self.assertEqual(moved.count("ENC line %03d" % i), 1)   # every line after the first move is whole
                                                 #  and said once, in the file the move kept
        for p in (self.log, self.log + ".1"):
            for ln in self.lines_in(p):
                self.assertRegex(ln, r"^(ENC line \d{3}|P{40})$")   # (no torn line in either file)


if __name__ == "__main__":
    unittest.main()