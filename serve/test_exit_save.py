"""issue #4: the engine's exit save - its budget, the config key, the supervisor's stop timeout and close()'s waits.

    python -m unittest serve.test_exit_save
"""
from __future__ import annotations

import io
import subprocess
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

from serve import qfn_engine as QE


class Budget(unittest.TestCase):
    def test_the_engines_rule(self):
        self.assertEqual(QE.exit_save_budget_s(0), QE.EXIT_SAVE_MIN_S)
        self.assertAlmostEqual(QE.exit_save_budget_s(7.57e9, 1.5e9), 7.57 / 1.5 * 1.5 + 5.0)   # NVMe, measured
        self.assertAlmostEqual(QE.exit_save_budget_s(7.57e9), 7.57e9 / 100e6 * 1.5 + 5.0)        # assumed 100 MB/s
        self.assertEqual(QE.exit_save_budget_s(1e13), QE.EXIT_SAVE_MAX_S)

    def test_release(self):
        self.assertEqual(QE.release_budget_s(0), QE.RELEASE_BASE_S)
        self.assertAlmostEqual(QE.release_budget_s(20 * 2**30), QE.RELEASE_BASE_S + 20 * QE.RELEASE_S_PER_GIB)
        self.assertEqual(QE.release_budget_s(1 << 50), QE.RELEASE_MAX_S)


class ConfigKey(unittest.TestCase):
    def test_auto_and_seconds(self):
        self.assertEqual(QE.exit_save_timeout_arg({"args": []}), [])
        self.assertEqual(QE.exit_save_timeout_arg({"args": [], "exit_save_timeout_s": "auto"}), [])
        self.assertEqual(QE.exit_save_timeout_arg({"args": [], "exit_save_timeout_s": 90}),
                         ["--session-dir-exit-s", "90"])
        self.assertEqual(QE.exit_save_timeout_arg({"args": [], "exit_save_timeout_s": "45.5"}),
                         ["--session-dir-exit-s", "45.5"])
        # the args' own flag wins; a bad value is auto, said once
        self.assertEqual(QE.exit_save_timeout_arg({"args": ["--session-dir-exit-s", "5"], "exit_save_timeout_s": 90}),
                         [])
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(QE.exit_save_timeout_arg({"args": [], "exit_save_timeout_s": "soon"}), [])
        self.assertIn("exit_save_timeout_s", out.getvalue())

    def test_engine_args_carry_it(self):
        a = QE.engine_args({"args": ["--pack", "p"], "exit_save_timeout_s": 120})
        self.assertEqual(a[a.index("--session-dir-exit-s") + 1], "120")
        self.assertNotIn("--session-dir-exit-s", QE.engine_args({"args": ["--pack", "p"]}))


class Supervisor(unittest.TestCase):
    def test_spans(self):
        self.assertEqual(QE.parse_systemd_span("2min"), 120.0)
        self.assertEqual(QE.parse_systemd_span("1min 30s"), 90.0)
        self.assertEqual(QE.parse_systemd_span("90"), 90.0)
        self.assertEqual(QE.parse_systemd_span("500ms"), 0.5)
        self.assertEqual(QE.parse_systemd_span("infinity"), float("inf"))
        self.assertIsNone(QE.parse_systemd_span(""))
        self.assertIsNone(QE.parse_systemd_span("2 fortnights"))

    def test_note_when_too_short(self):
        # Qwen4 at 1M: ~13.8 KB a token -> 14.5 GB at the assumed rate = 222 s, + 30 GiB freed = 40 s
        info = {"kv_bytes_token": "13824", "context": "1048576"}
        note = QE.stop_time_note(info, 30 * 2**30, found=("llama-swap.service", 120.0))
        self.assertIn("llama-swap.service's stop timeout (TimeoutStopSec, 120 s)", note)
        self.assertIn("TimeoutStopSec=300", note)
        self.assertIsNone(QE.stop_time_note(info, 30 * 2**30, found=("saguaro.service", 600.0)))
        self.assertIsNone(QE.stop_time_note(info, 30 * 2**30, found=("saguaro.service", float("inf"))))
        self.assertIsNone(QE.stop_time_note({}, 0, found=("saguaro.service", 1.0)))   # (nothing to judge by)
        with mock.patch.object(QE, "systemd_stop_timeout", return_value=None):          # (not under systemd)
            self.assertIsNone(QE.stop_time_note(info, 0))


class FakeProc:
    """An engine that ends `quit_s` after QUIT, or (never) - and `reap_s` after SIGKILL."""

    def __init__(self, quit_s=None, reap_s=0.0, on_quit=None):
        self.quit_s, self.reap_s, self.on_quit = quit_s, reap_s, on_quit
        self.t_quit = self.t_kill = None
        self.pid = 999999999
        self.returncode = None
        self.killed = False
        outer = self

        class In(io.StringIO):
            def flush(self):
                if "QUIT" in self.getvalue() and outer.t_quit is None:
                    outer.t_quit = time.monotonic()
                    if outer.on_quit:
                        outer.on_quit()

            def close(self):
                pass

        self.stdin, self.stdout = In(), io.StringIO()

    def poll(self):
        now = time.monotonic()
        if self.t_kill is not None and now >= self.t_kill + self.reap_s:
            self.returncode = -9
        elif self.t_quit is not None and self.quit_s is not None and now >= self.t_quit + self.quit_s:
            self.returncode = 0
        return self.returncode

    def wait(self, timeout=None):
        end = time.monotonic() + (timeout or 0)
        while self.poll() is None:
            if time.monotonic() >= end:
                raise subprocess.TimeoutExpired("engine", timeout)
            time.sleep(0.01)
        return self.returncode

    def kill(self):
        self.killed = True
        self.t_kill = time.monotonic()


def engine(proc):
    e = QE.StrataEngine.__new__(QE.StrataEngine)
    e.proc, e.pump, e.log = proc, None, None
    return e


class Close(unittest.TestCase):
    def run_close(self, e, shutdown="0.3", kill_wait=0.3, rss=0):
        with mock.patch.dict("os.environ", {"SAGUARO_SHUTDOWN_S": shutdown}), \
                mock.patch.object(QE, "ENGINE_KILL_WAIT_S", kill_wait), \
                mock.patch.object(QE, "RELEASE_BASE_S", 0.0), \
                mock.patch.object(QE, "process_rss_bytes", return_value=rss), \
                redirect_stdout(io.StringIO()) as out:
            try:
                e.close()
                err = None
            except QE.EngineStuck as x:
                err = x
        return out.getvalue(), err

    def test_the_save_note_extends_the_grace(self):
        # the engine saves for 0.8 s (past the 0.3 s grace) after saying a 2 s budget: waited for, not killed
        proc = FakeProc(quit_s=0.8)
        e = engine(proc)
        proc.on_quit = lambda: setattr(e, "exit_save", {"s": 2.0, "bytes": 7_570_000_000, "at": time.monotonic()})
        out, err = self.run_close(e)
        self.assertIsNone(err)
        self.assertFalse(proc.killed)
        self.assertIn("the engine ended on QUIT", out)
        self.assertIn("its save (2 s)", out)
        self.assertIsNone(e.proc)

    def test_no_note_kills_after_the_grace(self):
        proc = FakeProc(quit_s=None, reap_s=0.1)
        e = engine(proc)
        out, err = self.run_close(e)
        self.assertIsNone(err)
        self.assertTrue(proc.killed)
        self.assertIn("killed and reaped", out)

    def test_a_slow_release_after_the_kill_is_waited_for_by_its_size(self):
        # 0.5 s to reap: the 0.3 s floor alone would give up; 1 GiB at 1 s a GiB covers it
        proc = FakeProc(quit_s=None, reap_s=0.5)
        e = engine(proc)
        out, err = self.run_close(e, rss=2**30)
        self.assertIsNone(err)
        self.assertIn("killed and reaped", out)

    def test_still_running_is_one_line_and_engine_stuck(self):
        proc = FakeProc(quit_s=None, reap_s=60.0)
        e = engine(proc)
        out, err = self.run_close(e)
        self.assertIsInstance(err, QE.EngineStuck)
        self.assertIn("still runs", out)
        self.assertNotIn("Traceback", out)


if __name__ == "__main__":
    unittest.main()
