"""serve/logctx.py's RotatingLog and open_log: the run's log file's size cap (PLAN-log-size-145).

At the cap ("log_max_mb", default 100 MiB, 0 = no limit) the log moves to <name>.log.1 - one older file kept -
and a new file starts: between whole lines, without losing a line, without stopping the engine (its lines go on
through the pump thread into the new file).  An existing big log moves once at the next start, never deleted.
The readers (the crash page's tail, the Monitor's figures) go on across the move.

CPU only, no engine, no card.  Run: python3 -m unittest serve.test_log_rotation
"""
import os
import shutil
import tempfile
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


if __name__ == "__main__":
    unittest.main()