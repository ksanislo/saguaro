"""serve/test_model_host.py - the model host end to end on CPU: `saguaro-model-toy` (the host over the toy family,
app/model_host/tests) driven by serve/model_host.py, then the whole server (serve/server.py) in front of it.

MODEL_HOST_TEST_TOY names the binary (ctest sets it: host_e2e_py); without it the tests skip.
Checked: greedy equals the toy's reference (toy_greedy, mirrored below), with drafting too; two requests at once;
a cancel ends its request and the host goes on; a continuation reuses the history; park + restore (resident 1);
the session dir across a restart; the server's chat completions, streaming and not, equal, two at once, and an
early-closed stream; and - driver-hunt-144 - a seeded random stress of the driver under disorder (clients that
leave at any moment, a full queue, a host unloaded, ended or writing half a line), with the three driver faults
the stress must see (HostStressFaultTest).
"""
from __future__ import annotations

import atexit
import contextlib
import http.client
import io
import json
import math
import queue
import random
import os
import socket
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import model_host  # noqa: E402

TOY = os.environ.get("MODEL_HOST_TEST_TOY")
try:
    import jinja2  # noqa: F401  (the server's templates: the server half skips in a Python without it)
    HAVE_SERVER = True
except ImportError:
    HAVE_SERVER = False
M64 = (1 << 64) - 1


def mix(h: int, tok: int) -> int:
    h ^= (tok + 0x9E3779B97F4A7C15 + ((h << 6) & M64) + (h >> 2)) & M64
    h = (h * 0xff51afd7ed558ccd) & M64
    return h ^ (h >> 33)


def toy_greedy(prompt, n, stop=()):
    h = 0
    for t in prompt:
        h = mix(h, t)
    out = []
    for _ in range(n):
        t = (h >> 17) % 256
        out.append(t)
        if t in stop:
            break
        h = mix(h, t)
    return out


def run(engine, ids, n, sampling=None, cancel=None):
    ev = cancel or threading.Event()
    return [t for t in engine.generate(ids, n, sampling or {}, ev) if t is not None]


class HostArgsTest(unittest.TestCase):
    def test_test_switches(self):
        base = {"exe": "saguaro-model", "pack": "p.gguf"}
        self.assertNotIn("--draft-fixed", model_host.host_args({**base, "draft_fixed": False}))
        args = model_host.host_args({**base, "draft_fixed": True, "pick": "check"})
        self.assertIn("--draft-fixed", args)
        self.assertEqual(args[args.index("--pick") + 1], "check")
        self.assertNotIn("--root-doc", model_host.host_args({**base, "root_doc": False}))
        self.assertIn("--root-doc", model_host.host_args({**base, "root_doc": True}))


class SamplingKvTest(unittest.TestCase):
    """driver-hunt-144: the request's sampling as the bgen's kv, the penalty window as llama.cpp's and the docs
    promise it (docs/SETTINGS.md: no window the last 64, -1 the whole context, the engine counts at most 4096)."""

    def test_penalty_last_n_window(self):
        pen = {"frequency_penalty": 0.5}
        # -1 ("the whole context") goes out as the engine's window, not the 64 default it fell to before
        kv = model_host._sampling_kv({**pen, "penalty_last_n": -1}, ())
        self.assertEqual(kv["penalty_last_n"], model_host.PENALTY_WINDOW_MAX)
        self.assertEqual(kv["penalty_freq"], 0.5)
        # a window the request names goes out as itself; a request that names none gets the engine's default
        self.assertEqual(model_host._sampling_kv({**pen, "penalty_last_n": 5}, ())["penalty_last_n"], 5)
        self.assertEqual(model_host._sampling_kv(pen, ())["penalty_last_n"], 64)
        # and a request with no penalty sends no window at all
        self.assertNotIn("penalty_last_n", model_host._sampling_kv({"penalty_last_n": -1}, ()))


@unittest.skipIf(sys.platform == "win32", "a shell script as the host")
class OlderHostTest(unittest.TestCase):
    """--update kept 1.4.0's engine: the server starts it without the flags it does not know."""

    def host(self, usage):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        p = root / "saguaro-model"
        p.write_text(f"#!/bin/sh\necho '{usage}' >&2\nexit 2\n")
        p.chmod(0o755)
        return str(p)

    def test_new_flags_only_to_a_host_that_knows_them(self):
        old = self.host("usage: saguaro-model --pack <gguf> [--turn-token N] [--draft D]")
        new = self.host("usage: saguaro-model --pack <gguf> " + " ".join(f"[{f}]" for f in model_host.NEW_FLAGS))
        rest = ["--serve", "--turn-token", "7"]
        extra = ["--root-token", "7", "--decode-share", "0.5", "--draft-fixed"]
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(model_host.known_args([old] + extra + rest), [old] + rest)
        self.assertIn("--root-token, --decode-share, --draft-fixed", said.getvalue())
        self.assertEqual(model_host.known_args([new] + extra + rest), [new] + extra + rest)
        gone = "/nowhere/saguaro-model"
        self.assertEqual(model_host.known_args([gone] + extra), [gone] + extra)

    def test_the_143_flags_come_off_an_older_host(self):
        # gl-pictures-141's --vision-exe and shared-openings-gl-142's --root-doc are newer than 1.4.2's host:
        # a host that does not name them is started without them, --vision-exe's path off with it (a host ends
        # at an argument it does not know - hunt-serve-143)
        old = self.host("usage: saguaro-model --pack <gguf> [--mmproj <gguf>] [--draft-fixed] [--serve]")
        args = model_host.host_args({"exe": old, "pack": "p.gguf", "vision_exe": "/nowhere/vision-glimmer",
                                     "root_doc": True})
        self.assertIn("--vision-exe", args)
        self.assertIn("--root-doc", args)
        with contextlib.redirect_stdout(io.StringIO()):
            kept = model_host.known_args(args)
        self.assertNotIn("--vision-exe", kept)
        self.assertNotIn("/nowhere/vision-glimmer", kept)
        self.assertNotIn("--root-doc", kept)
        self.assertIn("--serve", kept)
        # and a host that knows them keeps both
        new = self.host("usage: saguaro-model --pack <gguf> [--vision-exe <path>] [--root-doc] [--serve]")
        args2 = model_host.host_args({"exe": new, "pack": "p.gguf", "vision_exe": "/nowhere/vision-glimmer",
                                      "root_doc": True})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(model_host.known_args(args2), args2)

    def test_the_real_host_names_every_new_flag(self):
        text = (Path(__file__).resolve().parents[1] / "app" / "model_host" / "host_main.cpp").read_text(encoding="utf-8")
        usage = text[text.index("usage: saguaro-model"):text.index("return 2;")]
        for flag in model_host.NEW_FLAGS:
            self.assertIn(flag, usage)


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class HostEngineTest(unittest.TestCase):
    def engine(self, turn_token=None, root_token=None, **kw):
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 2, "draft": 3}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        self.addCleanup(shutil.rmtree, self.log.parent, ignore_errors=True)
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), turn_token=turn_token,
                                       root_token=root_token)
        self.addCleanup(e.close)
        return e

    def test_greedy_drafting_two_cancel_continue(self):
        # (cancel-test-145) the "hold" pack: the toy holds a row once its state reaches kHoldAt tokens, so this
        # test's cancel (set at the 5th token) lands at a point the host has provably not passed - the answer cannot
        # run to the context's end ("length") before the cancel arrives, which is the race this test used to hit on
        # a loaded machine.  Every other request here answers whole and stays far below kHoldAt, so the hold bites
        # only the cancel.  No sleep, no longer answer: the cancel ends the held row (bdone "cancel").
        e = self.engine(pack="toy-hold")
        self.assertEqual(e.multi, 2)
        self.assertEqual(e.family, "toy")
        p1, p2 = list(range(10, 40)), list(range(100, 117))
        self.assertEqual(run(e, p1, 40), toy_greedy(p1, 40))
        self.assertEqual(e.last["finish"], "length")
        self.assertGreater(e.last["drafts_accepted"], 0)
        out = {}
        th = [threading.Thread(target=lambda k, p: out.__setitem__(k, run(e, p, 60)), args=(k, p))
              for k, p in ((0, p1 + [7]), (1, p2))]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
        self.assertEqual(out[0], toy_greedy(p1 + [7], 60))
        self.assertEqual(out[1], toy_greedy(p2, 60))
        # a cancel: the request ends early, the host goes on
        cancel = threading.Event()
        got = []
        for t in e.generate(p2 + [1], 100000, {}, cancel):
            if t is not None:
                got.append(t)
            if len(got) == 5:
                cancel.set()
        # (caught-up-tests-144) the toy's own stop token can end the request before the cancel lands, so
        # assertLess on its own passed with the cancel path broken: the finish says the cancel ended it
        self.assertEqual(e.last["finish"], "cancel", "the cancel ended the request, not the stop token")
        self.assertLess(len(got), 100000)
        self.assertEqual(got, toy_greedy(p2 + [1], len(got)))
        # a generator left early: the slot drains, the next request is clean
        g = e.generate(p1, 50, {}, threading.Event())
        next(t for t in g if t is not None)
        g.close()
        # the continuation: the history is reused
        reply = run(e, p1, 12)
        nxt = p1 + reply + [3, 4, 5]
        self.assertEqual(run(e, nxt, 9), toy_greedy(nxt, 9))
        self.assertEqual(e.last["reused"], len(p1) + len(reply) - 1)
        self.assertEqual(e.last["mode"], "continue")
        # a regenerate (the same prompt again): the reply-start checkpoint serves all but its last token
        run(e, nxt, 9, {"temperature": 0.7, "seed": 5})
        self.assertEqual(e.last["reused"], len(nxt) - 1)
        # sampled + seeded: repeats
        s = {"temperature": 0.8, "seed": 42}
        self.assertEqual(run(e, p2, 20, s), run(e, p2, 20, s))

    def test_logprobs_of_every_written_token(self):
        # host-logprobs-142, end to end on the real host: every written token - drafted ones included - comes
        # with its row: its logprob and the alternatives over the toy's known logits at the state after every
        # token before it (the same oracle as the C++ host_loop_test's lp_cases), and an answer that does not
        # ask stays plain
        e = self.engine()
        p = list(range(10, 30))
        got = run(e, p, 12, {"logprobs": True, "top_logprobs": 3})
        self.assertEqual([int(t) for t in got], toy_greedy(p, 12))
        h = 0
        for t in p:
            h = mix(h, t)
        for t in got:
            row = [((h >> (v % 48)) & 7) * 0.125 for v in range(256)]
            row[(h >> 17) % 256] = 10.0
            mx = max(row)
            lse = mx + math.log(sum(math.exp(x - mx) for x in row))
            self.assertIsInstance(t, model_host.LpToken)
            self.assertAlmostEqual(t.lp[0], row[int(t)] - lse, places=5)
            order = sorted(range(256), key=lambda v: (-row[v], v))[:3]
            self.assertEqual([i for i, _ in t.lp[1]], order)
            for (_, v), expect in zip(t.lp[1], order):
                self.assertAlmostEqual(v, row[expect] - lse, places=5)
            h = mix(h, int(t))
        plain = run(e, p, 12)
        self.assertEqual(plain, toy_greedy(p, 12))
        for t in plain:
            self.assertIs(type(t), int)

    def test_park_restore_and_session_dir(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        e = self.engine(parallel=1, resident=1, session_dir=d)
        h = [list(range(1, 20)), list(range(50, 81))]
        for turn in range(3):
            for c in range(2):
                r = run(e, h[c], 8)
                self.assertEqual(r, toy_greedy(h[c], 8))
                if turn:
                    self.assertGreater(e.last["reused"], 0)
                h[c] = h[c] + r + [9, 9]
        e.close()
        log = self.log.read_text()
        self.assertRegex(log, r"[1-9]\d* parked, [1-9]\d* restored")
        self.assertTrue(any(Path(d).glob("*.sgcv")))
        # a restart: the conversations come back from the session dir
        e2 = self.engine(parallel=1, resident=1, session_dir=d)
        self.assertEqual(run(e2, h[0], 6), toy_greedy(h[0], 6))
        self.assertEqual(e2.last["reused"], len(h[0]) - 3)


    def test_stop_signal_and_turn_save_keep_conversations(self):
        # F8: a SIGTERM ends the host cleanly (its exit save runs); a turn is saved once idle (--save-delay), so
        # even a kill -9 after it keeps the conversation
        import signal
        for how in ("term", "kill"):
            d = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, d, ignore_errors=True)
            e = self.engine(parallel=1, session_dir=d, save_delay=(0 if how == "kill" else 600))
            p1 = list(range(3, 40))
            reply = run(e, p1, 8)
            if how == "term":
                e.proc.send_signal(signal.SIGTERM)
                self.assertEqual(e.proc.wait(timeout=30), 0)
            else:
                end = time.monotonic() + 10
                while not any(Path(d).glob("*.sgcv")) and time.monotonic() < end:
                    time.sleep(0.05)
                e.proc.kill()
                e.proc.wait(timeout=30)
            self.assertTrue(any(Path(d).glob("*.sgcv")), how)
            e2 = self.engine(parallel=1, session_dir=d)
            nxt = p1 + reply + [5, 6]
            self.assertEqual(run(e2, nxt, 4), toy_greedy(nxt, 4))
            self.assertEqual(e2.last["reused"], len(p1) + len(reply) - 1, how)

    def test_exit_save_says_its_time(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        e = self.engine(parallel=1, session_dir=d, session_keep_free_gb=0)
        self.assertIn("--session-keep-free-gb", e.args)
        run(e, list(range(3, 40)), 8)
        e.QUIT_S = 5.0
        e.close()
        self.assertGreaterEqual(e.exit_save[1], 10)
        self.assertEqual(e.proc.returncode, 0)
        self.assertTrue(any(Path(d).glob("*.sgcv")))

    def test_a_long_exit_save_is_waited_for(self):
        # the host's word (exit_save_s) stretches the quit's grace; without it the grace alone ends the wait
        import subprocess
        import sys
        for said, ends in ((None, False), (10.0, True)):
            e = model_host.ModelHostEngine.__new__(model_host.ModelHostEngine)
            e.proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
            self.addCleanup(e.proc.wait)
            e.exit_save = said and (time.monotonic(), said)
            if ends:
                e._wait_exit(0.2)
                self.assertEqual(e.proc.returncode, 0)
            else:
                self.assertRaises(subprocess.TimeoutExpired, e._wait_exit, 0.2)

    def test_a_memory_end_is_said_in_the_answer(self):
        inner = model_host.ModelHostEngine._on_message

        def as_memory(eng, name, f):
            return inner(eng, name, dict(f, finish="memory") if name == "bdone" else f)
        with mock.patch.object(model_host.ModelHostEngine, "_on_message", as_memory):
            e = self.engine(parallel=1)
        p1 = list(range(3, 40))
        self.assertEqual(run(e, p1, 8), toy_greedy(p1, 8))
        self.assertEqual(e.last["finish"], "memory")
        self.assertIn("no memory", e.last["memory_end"])

    def test_placement_timeout_stops_cleanly(self):
        # F14: a placement that times out ends the host by quit (its exit save runs, exit 0), never SIGKILL first
        class Died(RuntimeError):
            pass
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 1, "session_dir": d}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), died=Died)
        self.addCleanup(e.close)
        p1 = list(range(3, 40))
        run(e, p1, 8)
        class Late(queue.Queue):             # (the bplace never in time, however busy the PC: a tiny PLACE_S lost that race)
            def get(self, *a, **kw):
                raise queue.Empty
        e._placed = Late()
        e.PLACE_S = 0.1
        with self.assertRaises(Died):
            run(e, p1 + [1, 2], 4)
        self.assertEqual(e.proc.returncode, 0)
        self.assertTrue(any(Path(d).glob("*.sgcv")))

    def test_slow_consumer_keeps_its_own_tokens(self):
        # F1: the host frees a handle at its bdone; a consumer that has not read its tail yet must not share a queue
        # with the next request placed there (QE's per-placement queue)
        e = self.engine()
        p1, p2 = list(range(10, 40)), list(range(100, 117))
        g = e.generate(p1, 6, {}, threading.Event())
        first = next(t for t in g if t is not None)
        time.sleep(0.5)                      # the host ends p1 and frees its handle; its tail waits unread
        out2 = run(e, p2, 30)
        rest = [t for t in g if t is not None]
        self.assertEqual([first] + rest, toy_greedy(p1, 6))
        self.assertEqual(out2, toy_greedy(p2, 30))

    def test_slow_consumer_across_a_handle_wrap(self):
        # F1 / F2 with the handles coming round: a consumer holds its reply while 300 other requests pass (all 256
        # handles placed again) - its tail and bdone stay its own, and nobody else reads them
        e = self.engine(draft=0)
        p1 = list(range(10, 40))
        g = e.generate(p1, 6, {}, threading.Event())
        first = next(t for t in g if t is not None)
        time.sleep(0.3)
        bad = 0
        for i in range(300):
            p = [(i + j) % 200 for j in range(5)]
            bad += run(e, p, 3) != toy_greedy(p, 3)
        rest = [t for t in g if t is not None]
        self.assertEqual(bad, 0)
        self.assertEqual([first] + rest, toy_greedy(p1, 6))

    def test_turn_token_rerendered_turn(self):
        # F5 with a turn token: the previous turn re-rendered without the generation prompt's <think> reuses the
        # history up to its last turn start; a regenerate reuses up to the prompt's last turn start
        e = self.engine(parallel=1, turn_token=248)
        u = [248, 1] + list(range(10, 60)) + [249, 10]
        p1 = u + [248, 2, 3, 4]                              # the assistant header + <think>
        r = run(e, p1, 8)
        p2 = u + [248, 2] + r + [249, 10] + [248, 1, 7, 7, 249, 10] + [248, 2, 3, 4]
        self.assertEqual(run(e, p2, 6), toy_greedy(p2, 6))
        self.assertEqual(e.last["reused"], len(u))
        self.assertEqual(run(e, p2, 6), toy_greedy(p2, 6))
        self.assertEqual(e.last["reused"], len(p2) - 4)

    def test_new_chat_takes_the_shared_opening(self):
        # two chats with one system prompt: the second reads only its own part; root_token alone finds the opening
        for kw in ({"turn_token": 248}, {"root_token": 248}):
            with self.subTest(**kw):
                e = self.engine(prompt_cache_root=32, **kw)
                sys_ = [248, 1] + [(i * 7) % 200 for i in range(60)] + [249, 10]
                a, b = (sys_ + [248, 2] + [(i * k) % 200 for i in range(20)] + [249, 10, 248, 3] for k in (3, 5))
                self.assertEqual(run(e, a, 8), toy_greedy(a, 8))
                self.assertEqual(e.last["reused"], 0)
                self.assertEqual(run(e, b, 8), toy_greedy(b, 8))
                self.assertEqual(e.last["reused"], len(sys_))

    def test_figures_of_an_answer_left_at_its_stop_token(self):
        # the server closes the generator at the stop token, before the bdone: its figures are the request's all
        # the same (they were lost: every answer that ended by itself reported 0 cached tokens)
        e = self.engine()
        p = list(range(10, 60))
        r = run(e, p, 6)
        p2 = p + r + [1, 2]
        before = e.last
        g = e.generate(p2, 40, {}, threading.Event())
        got = [t for t, _ in zip((t for t in g if t is not None), range(3))]
        self.assertIs(e.last, before)
        g.close()
        self.assertIsNot(e.last, before)
        self.assertEqual((e.last["prompt_tokens"], e.last["reused"]), (len(p2), len(p) + len(r) - 1))
        self.assertEqual(got, toy_greedy(p2, 3))

    def test_a_cut_answer_hands_over_its_tail(self):
        # QFN's collect_tail / take_spill: what the host wrote past the consumer's last token, so the next pass goes
        # on from the kept state
        e = self.engine()
        p = list(range(10, 60))
        g = e.generate(p, 40, {}, threading.Event())
        got = [next(t for t in g if t is not None)]
        e.collect_tail()
        g.close()
        spill = e.take_spill()
        self.assertIsNone(e.take_spill())
        got += spill
        self.assertEqual(got, toy_greedy(p, len(got)))
        p2 = p + got + [1, 2]
        self.assertEqual(run(e, p2, 4), toy_greedy(p2, 4))
        self.assertGreaterEqual(e.last["reused"], len(p) + len(got) - 1)

    def test_a_cut_answer_hands_over_its_logprob_rows(self):
        # pause-logprobs-145: the tokens a cut leaves the host writing ahead of the consumer come back from
        # the driver's drain with their blp rows (the drain pairs them the way the loop above does), so a paused
        # answer keeps every token's entry.  An early cut (3 tokens read) and a late one (50): the spill's rows
        # are the toy oracle's at each position - one per token, in order, none twice - and the resume continues
        # the sequence from the kept state.  (The host-logprobs-142 pairing, over the cut path.)
        for read, p in ((3, list(range(10, 30))), (50, list(range(40, 60)))):
            with self.subTest(read=read):
                e = self.engine()
                g = e.generate(p, 200, {"logprobs": True, "top_logprobs": 3}, threading.Event())
                consumed = [next(t for t in g if t is not None) for _ in range(read)]
                time.sleep(0.5)                   # (the host runs to its max_new while the consumer waits: the
                e.collect_tail()                  #  whole written-ahead tail is in the queue for the drain)
                g.close()
                spill = e.take_spill()
                self.assertIsNotNone(spill)
                self.assertGreater(len(spill), 0)
                toks = list(consumed) + list(spill)
                self.assertTrue(all(isinstance(t, model_host.LpToken) for t in toks))
                ids = [int(t) for t in toks]
                self.assertEqual(ids, toy_greedy(p, len(ids)))
                h = 0
                for t in p:
                    h = mix(h, t)
                for t in toks:
                    row = [((h >> (v % 48)) & 7) * 0.125 for v in range(256)]
                    row[(h >> 17) % 256] = 10.0
                    mx = max(row)
                    lse = mx + math.log(sum(math.exp(x - mx) for x in row))
                    self.assertAlmostEqual(t.lp[0], row[int(t)] - lse, places=5)
                    order = sorted(range(256), key=lambda v: (-row[v], v))[:3]
                    self.assertEqual([i for i, _ in t.lp[1]], order)
                    h = mix(h, int(t))
                p2 = p + ids                      # (the server's resume: prompt + every token written)
                self.assertEqual([int(t) for t in run(e, p2, 6, {"logprobs": True, "top_logprobs": 3})],
                                 toy_greedy(p2, 6))

    def test_a_read_reports_its_progress(self):
        e = self.engine(chunk=8)
        seen, p = [], [(i * 3) % 200 for i in range(50)]
        e._tls.on_read = lambda n, rate=None, exact=False, prov=False, ms=None: seen.append((n, exact))
        run(e, p, 4)
        self.assertTrue(e._tls.own_pp and e._tls.own_pp[0][1] == len(p), e._tls.own_pp)
        self.assertEqual(seen[-1], (len(p), True))
        steps = [n for n, exact in seen if not exact]
        self.assertGreater(len(steps), 2)
        self.assertEqual(steps, sorted(steps))

    def test_late_stop_spares_the_next_request(self):
        # F2: a request that leaves after its bdone is out (before reading it) sends no bstop the host would apply
        # to the next request on that handle
        e = self.engine(pack="toy-slow")
        p1, p2 = list(range(10, 40)), list(range(100, 117))
        g = e.generate(p1, 4, {}, threading.Event())
        next(t for t in g if t is not None)
        time.sleep(0.5)                      # p1 is done on the host; its consumer has not read the bdone
        res = {}

        def second():
            res["out"] = run(e, p2, 150)
            res["finish"] = e.last["finish"]
        th = threading.Thread(target=second)
        th.start()
        time.sleep(0.15)                     # p2 placed and decoding
        g.close()                            # p1 leaves early
        th.join(60)
        self.assertEqual(res.get("finish"), "length")
        self.assertEqual(res.get("out"), toy_greedy(p2, 150))

    def test_refusals_carry_their_kind(self):
        # F7 / F11: the host's context refusal is the server's ContextOverflow kind; a banned token does not come
        class Died(RuntimeError):
            pass

        class Overflow(ValueError):
            pass
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 1}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), died=Died, overflow=Overflow)
        self.addCleanup(e.close)
        with self.assertRaises(Overflow) as cm:
            run(e, [5] * (e.max_context + 4), 4)
        self.assertIn(f"maximum context length is {e.max_context}", str(cm.exception))
        want = toy_greedy([5, 6], 4)
        self.assertEqual(run(e, [5, 6], 4), want)
        self.assertNotEqual(run(e, [5, 6], 4, {"logit_bias": {want[0]: -100.0}})[0], want[0])   # (a ban holds)
        self.assertTrue(e.alive())
        e.proc.kill()
        e.proc.wait()
        with self.assertRaises(Died):
            run(e, [5, 6], 4)
        self.assertFalse(e.alive())
        e.restart()                          # the Service's restart of a dead host
        self.assertEqual(run(e, [5, 6], 4), toy_greedy([5, 6], 4))


# The model host's stand-in (host-logprobs-142): a script speaking wire-3 that answers one bgen with four
# tokens.  MODE says what its blps do - "ok": each asked token its row, as a correct host writes them;
# "missing": none at all; "wrong": another token's - the pairing every asked token's logprob rides on, broken
# on purpose.  A blp goes only to a request that asked (the bgen's sampling carrying logprobs), as the host's.
FAKE_HOST = r'''#!@PY@
import struct
import sys

sys.path.insert(0, "@ROOT@")
from serve import wire
from serve.wire import handshake

MODE = "@MODE@"


def read_frame():
    head = sys.stdin.buffer.read(4)
    if len(head) < 4:
        raise EOFError
    (n,) = struct.unpack("<I", head)
    data = sys.stdin.buffer.read(n)
    if len(data) < n:
        raise EOFError
    return head + data                        # (the whole frame, as decode_frame takes it)


out = sys.stdout.buffer
out.write(handshake.engine_hello("toy", "0", "fake"))
out.flush()
read_frame()                                    # (the hello_ack)
if MODE == "refuse":                            # (the cards are not free: it ends during its load)
    print("saguaro-model: card 0 is short by 4.84 GiB", file=sys.stderr, flush=True)
    sys.exit(1)
out.write(wire.encode("info", {"entries": {"family": "toy", "multi": 1, "logprobs": 20}}))
out.write(wire.encode("ready", {"max_context": 8192, "stop": True}))
out.flush()
while True:
    try:
        name, f = wire.decode_frame(read_frame())
    except EOFError:
        break
    if name == "quit":
        break
    if name != "bgen":
        continue
    asked = "logprobs" in (f.get("sampling") or {})
    out.write(wire.encode("bplace", {"slot": 0, "mode": "new", "tier": "none"}))
    for i in range(4):
        tok = 100 + i
        if asked and MODE == "ok":
            out.write(wire.encode("blp", {"slot": 0, "lp": "%d -0.25 %d:-0.25 7:-1.5" % (tok, tok)}))
        elif asked and MODE == "wrong":
            out.write(wire.encode("blp", {"slot": 0, "lp": "%d -0.25" % (900 + i)}))
        out.write(wire.encode("batch_token", {"req": 0, "tokens": [tok], "flags": 0}))
    out.write(wire.encode("bdone", {"slot": 0, "produced": 4, "finish": "length", "ms": 1.0}))
    out.flush()
'''


class FakeHostTest(unittest.TestCase):
    """The blp pairing at the driver (host-logprobs-142 step 3): an asked token comes with its row, an unasked
    answer stays plain, and a host that writes a token without its row - or another token's - is refused with a
    clear sentence, never answered with a missing entry."""

    def engine_args(self, mode):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        script = d / "fake_host"
        script.write_text(FAKE_HOST.replace("@PY@", sys.executable).replace("@ROOT@", str(ROOT)).replace("@MODE@", mode))
        script.chmod(0o755)
        return [str(script)]

    def engine(self, mode):
        script = Path(self.engine_args(mode)[0])
        d = script.parent
        cfg = {"engine": "model-host", "exe": str(script), "pack": "toy", "family": "toy"}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(d / "host.log"))
        self.addCleanup(e.close)
        return e

    def test_an_asked_token_comes_with_its_row(self):
        e = self.engine("ok")
        got = run(e, [5, 6], 4, {"logprobs": True, "top_logprobs": 2})
        self.assertEqual([int(t) for t in got], [100, 101, 102, 103])
        for t in got:
            self.assertIsInstance(t, model_host.LpToken)
            self.assertEqual(t.lp, (-0.25, [(int(t), -0.25), (7, -1.5)]))

    def test_an_unasked_answer_stays_plain(self):
        e = self.engine("ok")
        got = run(e, [5, 6], 4)
        self.assertEqual(got, [100, 101, 102, 103])
        for t in got:
            self.assertIs(type(t), int)

    def test_a_token_without_its_row_is_refused(self):
        e = self.engine("missing")
        with self.assertRaises(ValueError) as cm:
            run(e, [5, 6], 4, {"logprobs": True})
        self.assertIn("did not write the logprobs", str(cm.exception))
        self.assertTrue(e.alive())               # (the refusal is this request's: the host goes on)

    def test_a_failed_restart_keeps_the_context(self):
        # (mangonel, 12-31: killed, the restart found the cards not free yet - and every request after it got "the
        #  model is starting" for ever, because the context was gone and no request reached the next start)
        e = self.engine("ok")
        n = e.max_context
        self.assertGreater(n, 0)
        good, e.args = e.args, self.engine_args("refuse")
        e.proc.kill()
        with self.assertRaises(RuntimeError):
            e.restart()
        self.assertEqual((e.max_context, e.known_ctx), (0, n))
        self.assertFalse(e.alive())
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, Service
        svc = Service(e, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        ids, _, _ = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 8)    # (no 503: it goes to the start)
        self.assertTrue(ids)
        with self.assertRaises(RuntimeError):
            svc.ensure_engine()
        svc._start_failure = None                                    # (START_RETRY_S later, the cards free)
        e.args = good
        svc.ensure_engine()
        self.assertEqual((e.alive(), e.max_context), (True, n))

    def test_qwen_s_finished_answers_are_remembered(self):
        # (a client sends the reply back without its thinking: the next prompt takes the engine's own tokens, serve/qfn_engine.py's TurnReuse)
        self.assertIsNone(getattr(self.engine("ok"), "turn_reuse", None))   # (other families: as before)
        real = model_host.ModelHostEngine._start

        def as_qwen(e):
            real(e)
            e.info["family"] = "qfn"
            if e.family != "qfn":
                from serve.qfn_engine import TurnReuse
                e.family, e.turn_reuse = "qfn", TurnReuse()
        with mock.patch.object(model_host.ModelHostEngine, "_start", as_qwen):
            e = self.engine("ok")
        turn = [{"role": "user", "content": "hi"}]
        run(e, [5, 6, 7], 4, {})
        self.assertFalse(e.turn_reuse.ready())              # (no messages with the request: nothing to compare later)
        run(e, [5, 6, 7], 4, {"_turn": turn, "_gen_tail": 1})
        rec = e.turn_reuse.ring[-1]
        self.assertEqual((rec["ids"], rec["gen"], rec["history"]), ([5, 6, 7], [100, 101, 102, 103], [5, 6]))
        e.stop_ids = [102]
        it = e.generate([8, 9], 4, {"_turn": turn, "_gen_tail": 0}, threading.Event())
        for t in it:
            if t == 102:
                break
        it.close()                                          # (the server leaves at the stop token)
        self.assertEqual(e.turn_reuse.ring[-1]["gen"], [100, 101, 102])
        n, cancel = len(e.turn_reuse.ring), threading.Event()
        it = e.generate([8, 9], 4, {"_turn": turn, "_gen_tail": 0}, cancel)
        next(t for t in it if t is not None)
        cancel.set()
        it.close()
        self.assertEqual(len(e.turn_reuse.ring), n)         # (a cancelled answer is none)

    def engine_of_family(self, family):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        script = d / "fake_host"
        script.write_text(FAKE_HOST.replace("@PY@", sys.executable).replace("@ROOT@", str(ROOT))
                          .replace("@MODE@", "ok").replace('"family": "toy"', '"family": "%s"' % family))
        script.chmod(0o755)
        cfg = {"engine": "model-host", "exe": str(script), "pack": "toy", "family": family}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(d / "host.log"))
        self.addCleanup(e.close)
        return e

    def test_the_reuse_families_remember_and_the_others_do_not(self):
        # (PLAN-turn-reuse-families-144: the gate at the host's load - the families whose chat template keeps a
        # past turn's reasoning remember a finished answer's tokens (serve/qfn_engine.py's TurnReuse, as qfn has
        # since c648f3bfb1); DeepSeek and Hy4-flash expect the earlier thinking gone, so they are not in it)
        from serve import model_host as mh
        for family in sorted(mh.TURN_REUSE_FAMILIES):
            self.assertIsNotNone(self.engine_of_family(family).turn_reuse, family)
        for family in ("ds4", "hy4", "toy"):
            self.assertIsNone(getattr(self.engine_of_family(family), "turn_reuse", None), family)

    def test_another_token_s_row_is_refused(self):
        e = self.engine("wrong")
        with self.assertRaises(ValueError) as cm:
            run(e, [5, 6], 4, {"logprobs": True})
        self.assertIn("did not write the logprobs", str(cm.exception))
        self.assertTrue(e.alive())


# host-slow-read-144: a long read call is not a dead engine.  A wire-3 stand-in whose first request's
# prompt read runs for a while, beating (brp) the whole time - the sign of a read under way - while a
# second request waits for its place.  A reader thread takes the frames in (as the real host's does), so
# a bstop for the reading request lands while its read runs: the read ends at its next beat and the
# waiting request is placed after.  CPU only: no card, no model.
LIVE_FAKE_HOST = r'''#!@PY@
import queue, struct, sys, threading, time
sys.path.insert(0, "@ROOT@")
from serve import wire
from serve.wire import handshake

READ_S = float("@READ_S@")
BEAT_S = 0.05

inp, out = sys.stdin.buffer, sys.stdout.buffer
wlock = threading.Lock()
reqs, cancels = queue.Queue(), queue.Queue()


def reader():
    try:
        while True:
            head = inp.read(4)
            if len(head) < 4:
                break
            (n,) = struct.unpack("<I", head)
            data = inp.read(n)
            if len(data) < n:
                break
            name, f = wire.decode_frame(head + data)
            if name in ("bgen", "bgeni"):
                reqs.put((name, f))
            elif name == "bstop":
                cancels.put(int(f.get("slot", 0)))
            elif name == "quit":
                reqs.put((None, None))
    except (EOFError, OSError, ValueError):
        pass
    reqs.put((None, None))


def say(name, **f):
    with wlock:
        out.write(wire.encode(name, f))
        out.flush()


def read_frame():
    head = inp.read(4)
    if len(head) < 4:
        raise EOFError
    (n,) = struct.unpack("<I", head)
    data = inp.read(n)
    if len(data) < n:
        raise EOFError
    return head + data


out.write(handshake.engine_hello("toy", "0", "fake"))
out.flush()
read_frame()                                          # (the hello_ack)
say("info", entries={"family": "toy", "multi": "2"})
say("ready", max_context=1024, stop=True)
threading.Thread(target=reader, daemon=True).start()

slot = 0
while True:
    name, f = reqs.get()
    if name is None:
        break
    if slot == 0:                                     # (the reading request: a long read that beats)
        say("bplace", slot=0, mode="new", tier="none")
        t0, pos, total, stopped = time.monotonic(), 0, 1024, False
        while time.monotonic() - t0 < READ_S:
            try:                                      # (a bstop for this slot ends the read at its next beat)
                if cancels.get_nowait() == 0:
                    stopped = True
                    break
            except queue.Empty:
                pass
            pos += 64
            el = (time.monotonic() - t0) * 1000.0
            say("brp", slot=0, pos=pos, total=total, mib=0.0, ms=el, new_read=64, read_ms=el)
            time.sleep(BEAT_S)
        say("bdone", slot=0, produced=0, finish="cancel" if stopped else "length",
            ms=(time.monotonic() - t0) * 1000.0)
    else:                                             # (the waiting request: placed once the read ended)
        say("bplace", slot=slot, mode="new", tier="none")
        for i in range(2):
            say("batch_token", req=0, tokens=[100 + i], flags=slot)
        say("bdone", slot=slot, produced=2, finish="length", ms=1.0)
    slot += 1
'''


@unittest.skipIf(sys.platform == "win32", "a shell script as the host")
class HostSlowReadTest(unittest.TestCase):
    """host-slow-read-144: a request that waits for its place while another's prompt read runs is not a
    dead engine's victim - it keeps waiting while the host shows a sign of life (the read's brp beats), and
    only a host with no sign of life at all is ended.  A cancel during the read ends it at its next beat;
    the waiting request is then placed and answered whole, and the host never ends (no restart, no reload)."""

    def engine(self, read_s, place_s=0.4):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        script = d / "fake_host"
        script.write_text(LIVE_FAKE_HOST.replace("@PY@", sys.executable).replace("@ROOT@", str(ROOT))
                          .replace("@READ_S@", str(read_s)))
        script.chmod(0o755)
        cfg = {"engine": "model-host", "exe": str(script), "pack": "toy", "family": "toy"}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(d / "host.log"))
        e.PLACE_S = place_s
        self.addCleanup(e.close)
        return e

    def test_a_wait_outlives_a_slow_read(self):
        # the first request's read beats for 1.5 s while the second waits for its place: PLACE_S is 0.4 s,
        # so the old fixed wait would have ended the host at 0.4 s.  The beats are the sign of life: the
        # wait keeps going, both answers end right, and the host never ends.
        e = self.engine(read_s=1.5)
        res = {}

        def take(key, ids):
            try:
                res[key] = [int(t) for t in e.generate(ids, 4, {}, threading.Event()) if t is not None]
            except Exception as exc:                   # noqa: BLE001 - the test asserts on it
                res[key] = exc

        t1 = threading.Thread(target=take, args=("a", [5, 6]))
        t1.start()
        time.sleep(0.3)                                # (the read is under way when the second arrives)
        t2 = threading.Thread(target=take, args=("b", [7, 8]))
        t2.start()
        t1.join(30)
        t2.join(30)
        self.assertIsNone(e.proc.poll(), "the host ended under a waiting request")
        self.assertNotIsInstance(res.get("a"), Exception, res.get("a"))
        self.assertNotIsInstance(res.get("b"), Exception, res.get("b"))
        self.assertEqual(res["b"], [100, 101])

    def test_a_cancel_ends_the_read_and_the_wait_goes_on(self):
        # a cancel during the read ends it at its next beat (the host's stop flag between pieces); the
        # waiting request - already waiting on the read's beats - is then placed and answered whole, and
        # the host goes on (no restart).  READ_S is long: only the cancel ends the read, so a broken cancel
        # shows as finish "length" and a join that runs to the read's end.
        e = self.engine(read_s=30.0)
        cancel = threading.Event()
        res = {}

        def read_req():
            try:
                res["a"] = [int(t) for t in e.generate([5, 6], 4, {}, cancel) if t is not None]
                res["a_finish"] = e.last.get("finish")
            except Exception as exc:                   # noqa: BLE001
                res["a"] = exc

        t1 = threading.Thread(target=read_req)
        t1.start()
        time.sleep(0.3)                                # (the read is under way)
        t2 = threading.Thread(target=lambda: res.__setitem__(
            "b", [int(t) for t in e.generate([7, 8], 4, {}, threading.Event()) if t is not None]))
        t2.start()                                    # (the second waits for its place beside the read)
        time.sleep(0.3)
        cancel.set()                                   # (the client leaves: a bstop for the reading slot)
        t1.join(30)
        t2.join(30)
        self.assertIsNone(e.proc.poll(), "the host ended")
        self.assertEqual(res.get("a_finish"), "cancel", "the cancel ended the read, not its length")
        self.assertEqual(res.get("b"), [100, 101])


# place-wait-cancel-144 (L2): a client that leaves while its request waits for a place leaves nothing
# behind.  A wire stand-in whose first request's read beats for a while (the sign of life the wait reads)
# while a second request waits for its place: the stand-in answers a bplace, then holds the request the
# way the host's queue holds one - a bstop for it drops it unread (bdone "cancel", the chat's record
# standing), otherwise it reads and answers.  Every event is written to a mark file the test watches, so
# a close "at the very moment the place comes" is deterministic: the close lands after the stand-in's
# bplace and while the generator waits at its heartbeat.  CPU only: no card, no model.
PLACE_WAIT_FAKE_HOST = r'''#!@PY@
import queue, struct, sys, threading, time
sys.path.insert(0, "@ROOT@")
from serve import wire
from serve.wire import handshake

BLOCK_S = float("@BLOCK_S@")
DROP_S = float("@DROP_S@")
BEAT_S = 0.05
MARK = "@MARK@"

inp, out = sys.stdin.buffer, sys.stdout.buffer
wlock = threading.Lock()
reqs, cancels = queue.Queue(), queue.Queue()
record = {}


def note(s):
    with open(MARK, "a") as f:
        f.write(s + "\n")


def reader():
    try:
        while True:
            head = inp.read(4)
            if len(head) < 4:
                break
            (n,) = struct.unpack("<I", head)
            data = inp.read(n)
            if len(data) < n:
                break
            name, f = wire.decode_frame(head + data)
            if name in ("bgen", "bgeni"):
                reqs.put((name, f))
            elif name == "bstop":
                cancels.put(int(f.get("slot", 0)))
            elif name == "quit":
                reqs.put((None, None))
    except (EOFError, OSError, ValueError):
        pass
    reqs.put((None, None))


def say(name, **f):
    with wlock:
        out.write(wire.encode(name, f))
        out.flush()


def read_frame():
    head = inp.read(4)
    if len(head) < 4:
        raise EOFError
    (n,) = struct.unpack("<I", head)
    data = inp.read(n)
    if len(data) < n:
        raise EOFError
    return head + data


out.write(handshake.engine_hello("toy", "0", "fake"))
out.flush()
read_frame()                                          # (the hello_ack)
say("info", entries={"family": "toy", "multi": "2"})
say("ready", max_context=1024, stop=True)
threading.Thread(target=reader, daemon=True).start()


def cancelled(slot):
    try:
        return cancels.get_nowait() == slot
    except queue.Empty:
        return False


slot = 0
while True:
    name, f = reqs.get()
    if name is None:
        break
    prompt = [int(t) for t in f.get("tokens") or ()]
    chat = prompt[0] if prompt else -1
    s = slot
    slot += 1
    if chat == 5:                                     # (the blocking read: it beats for BLOCK_S)
        say("bplace", slot=s, mode="new", tier="none")
        note("placed %d" % s)
        t0 = time.monotonic()
        while time.monotonic() - t0 < BLOCK_S and not cancelled(s):
            el = (time.monotonic() - t0) * 1000.0
            say("brp", slot=s, pos=int(el / 5), total=1024, mib=0.0, ms=el, new_read=64, read_ms=el)
            time.sleep(BEAT_S)
        say("batch_token", req=0, tokens=[100, 101], flags=s)
        say("bdone", slot=s, produced=2, finish="length", ms=1.0)
        record[chat] = prompt + [100, 101]
        note("answered %d" % s)
    else:                                             # (a waiting request: placed, then held the way the
        say("bplace", slot=s, mode="new", tier="none")  #  host's queue holds one - DROP_S for its bstop,
        note("placed %d" % s)                         #  which drops it unread; else it is read and answered)
        end, hit = time.monotonic() + DROP_S, False
        while time.monotonic() < end:
            try:
                if cancels.get(timeout=0.05) == s:
                    hit = True
                    break
            except queue.Empty:
                pass
        if hit:
            say("bdone", slot=s, produced=0, finish="cancel", ms=1.0)
            note("dropped %d" % s)                    # (never read: the chat's record stands as before)
        else:
            kept = record.get(chat, [])
            reused = 0
            while reused < len(kept) and reused < len(prompt) and kept[reused] == prompt[reused]:
                reused += 1
            say("bra", slot=s, ok=True, prompt=len(prompt), reused=reused, read_ms=1.0, wait_ms=0.0)
            say("batch_token", req=0, tokens=[200, 201], flags=s)
            say("bdone", slot=s, produced=2, finish="length", ms=1.0)
            record[chat] = prompt + [200, 201]
            note("answered %d" % s)
'''


@unittest.skipIf(sys.platform == "win32", "a shell script as the host")
class HostPlaceWaitCancelTest(unittest.TestCase):
    """place-wait-cancel-144 (L2): a close or a cancel during the wait for a place stops the request at
    the host through the main loop's own _stop path - dropped unread where it has no place yet, so the
    slot is free again and the conversation's record stands as before the request; the next request of
    the same chat reads only its own new tokens."""

    def engine(self, block_s, drop_s=0.8):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        self.mark = d / "mark"
        script = d / "fake_host"
        script.write_text(PLACE_WAIT_FAKE_HOST.replace("@PY@", sys.executable).replace("@ROOT@", str(ROOT))
                          .replace("@BLOCK_S@", str(block_s)).replace("@DROP_S@", str(drop_s))
                          .replace("@MARK@", str(self.mark)))
        script.chmod(0o755)
        cfg = {"engine": "model-host", "exe": str(script), "pack": "toy", "family": "toy"}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(d / "host.log"))
        self.addCleanup(e.close)
        return e

    def marks(self):
        try:
            return self.mark.read_text().splitlines()
        except OSError:
            return []

    def wait_mark(self, line, timeout=30.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if line in self.marks():
                return True
            time.sleep(0.02)
        return False

    def test_a_close_during_the_wait_stops_the_request_and_leaves_nothing_behind(self):
        # the client closes the waiting generator while the blocking read runs: the wait runs to the
        # place without yielding again, the request is stopped there, and the stand-in drops it unread -
        # the next request of the same chat finds the record as before it (reused 0, its own tokens read).
        e = self.engine(block_s=2.5)
        res = {}
        t1 = threading.Thread(target=lambda: res.__setitem__("a", run(e, [5, 6], 4)))
        t1.start()
        time.sleep(0.3)                                # (the read is under way)
        it = e.generate([7, 8], 4, {}, threading.Event())
        self.assertIsNone(next(it))                    # (the wait's first heartbeat: still waiting)
        it.close()                                     # (the client leaves: the close lands in the wait)
        t1.join(30)
        self.assertEqual(res.get("a"), [100, 101])
        self.assertTrue(self.wait_mark("dropped 1"), self.marks())
        self.assertNotIn("answered 1", self.marks())
        self.assertIsNone(e.proc.poll(), "the host ended")
        self.assertEqual(run(e, [7, 8], 4), [200, 201])
        self.assertEqual(e.last.get("reused"), 0, "the dropped request left tokens in the chat's record")

    def test_a_cancel_during_the_wait_stops_the_request(self):
        # a cancel during the wait ends the heartbeats and the main loop's first turn stops the request
        # at its place; the stand-in drops it unread and the next request of the same chat reads only
        # its own new tokens.
        e = self.engine(block_s=2.0)
        res, cancel = {}, threading.Event()

        def take():
            try:
                res["b"] = [int(t) for t in e.generate([7, 8], 4, {}, cancel) if t is not None]
                res["b_finish"] = e.last.get("finish")
            except Exception as exc:                   # noqa: BLE001 - the test asserts on it
                res["b"] = exc

        t1 = threading.Thread(target=lambda: res.__setitem__("a", run(e, [5, 6], 4)))
        t1.start()
        time.sleep(0.3)                                # (the read is under way)
        t2 = threading.Thread(target=take)
        t2.start()                                     # (the second waits for its place beside the read)
        time.sleep(0.3)
        cancel.set()                                   # (the client leaves: a cancel during the wait)
        t1.join(30)
        t2.join(30)
        self.assertIsNone(e.proc.poll(), "the host ended")
        self.assertEqual(res.get("b"), [], "a cancelled waiting request answered tokens")
        self.assertEqual(res.get("b_finish"), "cancel")
        self.assertTrue(self.wait_mark("dropped 1"), self.marks())
        self.assertNotIn("answered 1", self.marks())
        self.assertEqual(run(e, [7, 8], 4), [200, 201])
        self.assertEqual(e.last.get("reused"), 0, "the cancelled request left tokens in the chat's record")

    def test_a_close_at_the_moment_the_place_comes(self):
        # the close lands after the stand-in's bplace and while the generator waits at its heartbeat:
        # the caught close stops the request through the same path, the stand-in drops it unread, and
        # the next request of the same chat reads only its own new tokens.
        e = self.engine(block_s=1.5)
        res = {}
        t1 = threading.Thread(target=lambda: res.__setitem__("a", run(e, [5, 6], 4)))
        t1.start()
        time.sleep(0.3)                                # (the read is under way)
        it = e.generate([7, 8], 4, {}, threading.Event())
        self.assertIsNone(next(it))                    # (the wait's first heartbeat: still waiting)
        self.assertTrue(self.wait_mark("placed 1"), self.marks())   # (the place comes ...)
        it.close()                                     # (... and the client leaves at that moment)
        t1.join(30)
        self.assertEqual(res.get("a"), [100, 101])
        self.assertTrue(self.wait_mark("dropped 1"), self.marks())
        self.assertNotIn("answered 1", self.marks())
        self.assertIsNone(e.proc.poll(), "the host ended")
        self.assertEqual(run(e, [7, 8], 4), [200, 201])
        self.assertEqual(e.last.get("reused"), 0, "the dropped request left tokens in the chat's record")

    def test_two_waiting_and_the_first_leaves(self):
        # two requests wait behind the read (the second at the intake, the first in the wait); the
        # first one's client leaves and its request is dropped unread - the second still waits, is
        # placed and answered whole, and the first one's chat's record stands as before it.
        e = self.engine(block_s=1.5)
        res = {}
        t1 = threading.Thread(target=lambda: res.__setitem__("a", run(e, [5, 6], 4)))
        t1.start()
        time.sleep(0.3)                                # (the read is under way)
        it1 = e.generate([7, 8], 4, {}, threading.Event())
        self.assertIsNone(next(it1))                   # (the first waits for its place)
        t2 = threading.Thread(target=lambda: res.__setitem__("b2", run(e, [9, 10], 4)))
        t2.start()                                     # (the second arrives: it waits at the intake)
        time.sleep(0.2)
        it1.close()                                    # (the first one's client leaves)
        t1.join(30)
        t2.join(30)
        self.assertEqual(res.get("a"), [100, 101])
        self.assertEqual(res.get("b2"), [200, 201], "the second waiting request lost its answer")
        self.assertTrue(self.wait_mark("dropped 1"), self.marks())
        self.assertTrue(self.wait_mark("answered 2"), self.marks())
        self.assertIsNone(e.proc.poll(), "the host ended")
        self.assertEqual(run(e, [7, 8], 4), [200, 201])
        self.assertEqual(e.last.get("reused"), 0, "the dropped request left tokens in the chat's record")


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class HostPicturesTest(unittest.TestCase):
    """host-pictures-141 step 1, the driver's half: a picture request is the wire's bgeni - bgen's form
    with the IMG1 blob's path - and the host's picture step answers it like any request's.  The toy family
    with "pic" in its pack name carries the synthetic tower (app/model_host/tests/toy_family.hpp): the
    rows the tower answers change no token the toy mixes, so the greedy answer is toy_greedy() over the
    whole prompt - which is what makes the driver's half checkable on CPU."""

    def engine(self, **kw):
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy-pic", "mmproj": "toy-mmproj", "family": "toy",
               "parallel": 2, "draft": 0}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        self.addCleanup(shutil.rmtree, self.log.parent, ignore_errors=True)
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log))
        self.addCleanup(e.close)
        return e

    @staticmethod
    def write_img1(path, pics):
        """An IMG1 blob (serve/img1.py's layout): pics is [(start, w, h, rgb), ...]."""
        import struct
        with open(path, "wb") as f:
            f.write(struct.pack("<4si", b"IMG1", len(pics)))
            for start, w, h, rgb in pics:
                f.write(struct.pack("<qii", start, w, h))
                f.write(rgb)

    def test_picture_request_and_text_right_behind_it(self):
        e = self.engine()
        self.assertTrue(e.images, "the host did not announce its pictures (caps images)")
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        blob = d / "pic.img1"
        self.write_img1(blob, [(10, 2, 2, bytes([77]) * 12)])
        prompt = list(range(10, 20)) + [250] * 4 + list(range(30, 35))   # the picture's span at 10..13
        out = [t for t in e.generate(prompt, 6, {}, threading.Event(), embeddings=str(blob))
               if t is not None]
        self.assertEqual(out, toy_greedy(prompt, 6))
        self.assertEqual(e.last["finish"], "length")
        # a text request right behind it: it answers, the picture's rows changed nothing of it
        p2 = list(range(60, 80))
        self.assertEqual(run(e, p2, 5), toy_greedy(p2, 5))
        # the same picture again: the same answer (the tower is deterministic)
        out2 = [t for t in e.generate(prompt, 6, {}, threading.Event(), embeddings=str(blob))
                if t is not None]
        self.assertEqual(out2, out)
        # and a text request still answers after both
        self.assertEqual(run(e, p2, 5), toy_greedy(p2, 5))

    def test_two_picture_requests_at_once(self):
        e = self.engine()
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        b1, b2 = d / "a.img1", d / "b.img1"
        self.write_img1(b1, [(10, 2, 2, bytes([11]) * 12)])
        self.write_img1(b2, [(10, 2, 2, bytes([22]) * 12)])
        prompt = list(range(10, 20)) + [250] * 4 + list(range(30, 35))
        outs = {}

        def go(name, blob):
            outs[name] = [t for t in e.generate(prompt, 5, {}, threading.Event(), embeddings=str(blob))
                          if t is not None]

        th = [threading.Thread(target=go, args=(n, b)) for n, b in (("a", b1), ("b", b2))]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
        self.assertEqual(outs["a"], toy_greedy(prompt, 5))
        self.assertEqual(outs["b"], toy_greedy(prompt, 5))

    def test_a_host_that_ends_before_its_hello_says_why(self):
        # (its own line from the log, of this start and no earlier one; without one its exit code and last lines)
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        log, exe = d / "host.log", d / "host"
        log.write_text("saguaro-model: an earlier start's reason\n")
        for says, code, want in (("saguaro-model: no such card", 1, "did not start: no such card"),
                                 ("Segmentation fault", 139, "ended during its load (exit 139)")):
            exe.write_text(f"#!/bin/sh\necho '{says}' >&2\nexit {code}\n")
            exe.chmod(0o755)
            with self.assertRaises(RuntimeError) as cm:
                model_host.ModelHostEngine({"engine": "model-host", "exe": str(exe), "pack": "toy"}, log_path=str(log))
            self.assertIn(want, str(cm.exception))
            self.assertEqual(getattr(cm.exception, "lines", [says]), [says])

    def test_a_picture_without_a_tower_is_refused(self):
        e = self.engine(pack="toy")
        self.assertFalse(e.images, "a family without a tower announced pictures")
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        blob = d / "pic.img1"
        self.write_img1(blob, [(2, 2, 2, bytes([9]) * 12)])
        with self.assertRaises(ValueError) as cm:
            [t for t in e.generate(list(range(3, 11)), 4, {}, threading.Event(), embeddings=str(blob))
             if t is not None]
        self.assertIn("serves no pictures", str(cm.exception))
        # the host goes on: a text request answers after the refusal
        self.assertEqual(run(e, list(range(3, 11)), 4), toy_greedy(list(range(3, 11)), 4))

    def test_the_picture_keys_decide_the_continuation(self):
        # (host-pictures-141 step 4) the request's picture keys ride as the sampling's strata_img_keys
        # (the driver sends them as the host's img_keys) and are the conversation's identity: the same
        # history with the same keys continues (the host reuses the state), and with another keys it is
        # another chat (the host reads the whole prompt anew) - either way the answer is the toy's greedy
        # one over the whole prompt (its rows change no token it mixes)
        e = self.engine()
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        blob = d / "pic.img1"
        self.write_img1(blob, [(10, 2, 2, bytes([77]) * 12)])
        prompt = list(range(10, 20)) + [250] * 4 + list(range(30, 35))   # the picture's span at 10..13
        first = [t for t in e.generate(prompt, 6, {"strata_img_keys": ["a" * 16]},
                                       threading.Event(), embeddings=str(blob)) if t is not None]
        self.assertEqual(first, toy_greedy(prompt, 6))
        # the same history, the same keys: the host continues the conversation - it reuses the state
        cont = prompt + first + list(range(40, 45))
        out = [t for t in e.generate(cont, 6, {"strata_img_keys": ["a" * 16]},
                                     threading.Event(), embeddings=str(blob)) if t is not None]
        self.assertEqual(out, toy_greedy(cont, 6))
        self.assertGreater(e.last["reused"], 0)
        # the same history, another keys: another chat - the host reads anew, no reuse
        out2 = [t for t in e.generate(cont, 6, {"strata_img_keys": ["b" * 16]},
                                      threading.Event(), embeddings=str(blob)) if t is not None]
        self.assertEqual(out2, toy_greedy(cont, 6))
        self.assertEqual(e.last["reused"], 0)

    def test_a_tower_the_config_does_not_name_is_not_announced(self):
        self.assertFalse(self.engine(mmproj="").images)

    def test_the_towers_loan_is_booked_in_the_plan(self):
        # (host-pictures-141 step 3: the loan is booked in the plan - D-031.  The toy family's "pic" spec
        # declares its tower (1 MiB at its maximum input, app/model_host/tests/toy_family.cpp), and the
        # host's --plan carries it in the pools; a pack without the tower books none)
        def plan(pack, *more):
            out = subprocess.run([TOY, "--pack", pack, "--family", "toy", "--plan", *more],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            return json.loads(out.stdout)

        mm = ("--mmproj", "toy-mmproj")
        self.assertEqual(plan("toy-pic-card", *mm)["pools"]["vision_loan_bytes"], 1 << 20)
        self.assertEqual(plan("toy-pic", *mm)["pools"]["vision_loan_bytes"], 0)      # the tower runs on the CPU
        self.assertEqual(plan("toy-pic-card")["pools"]["vision_loan_bytes"], 0)      # the config names no mmproj
        self.assertEqual(plan("toy")["pools"]["vision_loan_bytes"], 0)


# ---- driver-hunt-144: the server's side of the model host under a seeded random mix --------------------------
#
# host_stress_test.cpp stresses the host's loop from the inside; this stresses serve/model_host.py from the
# client's side: 1-16 clients over the toy host, streaming and not, each leaving at its moment (before the
# first token, in the middle, after the last), stops, a tool turn's continuation, pictures, a full queue, a
# host unloaded or ended while answers run, a slow host, a host that ends mid-answer or writes half a line.
# After every round: every request had exactly one end, a whole answer equals the toy's text (a leave's is a
# prefix of it), no thread or slot stays taken, and the next request works.  A failing seed prints its seed
# (MODEL_HOST_TEST_STRESS_SEEDS widens the fixed set); HostStressFaultTest proves the round sees the three
# driver faults (PLAN-driver-hunt-144 step 2).

STRESS_SEEDS = tuple(range(1, 10))     # the suite's fixed set, under 20 s; seed 9 is the leak's stage (below)
STRESS_DEADLINE_S = 10.0               # a client's join bound: one past it is a hung request, the round's first failure
STRESS_LEAK_SEED = 9                   # not drawn: the fixed set's leak stage (a slow host, one row, long tails)


def stress_seeds():
    """The seeds the suite runs: MODEL_HOST_TEST_STRESS_SEEDS names them ("12" or "1-40", off-suite runs)."""
    spec = os.environ.get("MODEL_HOST_TEST_STRESS_SEEDS")
    if not spec:
        return STRESS_SEEDS
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return tuple(out)


def stress_spec(label, prompt, max_new, behavior, stop_ids, k=0, stream=True, logprobs=False, conv=None,
                rank=None, blob=None, extra=(), max_new2=0):
    """One client's request as the round checks it: `behavior` says when the client leaves; `want` the toy's
    answer the round holds it to - whole for a client that stays (full / follow / close_after), a prefix for
    one that leaves mid-answer (cancel_early / cancel_mid / close_mid)."""
    stop = tuple(stop_ids)
    if behavior in ("full", "follow", "close_after"):
        kind, want = "full", toy_greedy(prompt, max_new, stop)
    else:
        kind, want = "prefix", toy_greedy(prompt, min(max_new, 1100), stop)
    return {"label": label, "prompt": list(prompt), "max_new": max_new, "behavior": behavior, "k": k,
            "stream": stream, "logprobs": logprobs, "conv": conv, "rank": rank, "blob": blob,
            "extra": list(extra), "max_new2": max_new2, "kind_check": kind, "want": want,
            "stop_ids": stop, "blob_path": None}


def _stress_blob(path, start, color):
    """An IMG1 blob (HostPicturesTest.write_img1's): one 2x2 picture of one colour at `start`."""
    import struct
    with open(path, "wb") as f:
        f.write(struct.pack("<4si", b"IMG1", 1))
        f.write(struct.pack("<qii", start, 2, 2))
        f.write(bytes([color]) * 12)


def draw_plan(rng, seed):
    """One seed's scenario: the engine's pack, the clients' mix and a mid-round disorder.  Every draw is a
    legitimate scenario - the round must hold for all of them."""
    if seed % 7 == 5:
        flavor = "fake-half" if seed % 2 else "fake-ends"
    else:
        slow, pic = seed % 4 == 3, seed % 5 == 2
        flavor = "toy-slow-pic" if slow and pic else "toy-slow" if slow else "toy-pic" if pic else "toy"
    chaos = None
    if not flavor.startswith("fake-"):
        r = rng.random()
        if r < 0.25:
            chaos = "unload"
        elif r < 0.5:
            chaos = "ends"
        if chaos:
            flavor = {"toy": "toy-slow", "toy-pic": "toy-slow-pic"}.get(flavor, flavor)
    fake = flavor.startswith("fake-")
    parallel = 1 if fake else rng.randint(1, 3)
    draft = 0 if flavor.endswith("pic") else rng.randint(0, 3)
    n = rng.randint(1, 3) if fake else rng.randint(1, 6) if flavor.startswith("toy-slow") else rng.randint(1, 16)
    draws = []
    for i in range(n):
        if flavor.endswith("pic") and rng.random() < 0.4:
            head = [rng.randrange(250) for _ in range(rng.randint(4, 12))]
            prompt = head + [250] * 4 + [rng.randrange(250) for _ in range(rng.randint(1, 8))]
            blob = {"start": len(head), "color": rng.randrange(1, 256)}
        else:
            prompt = [rng.randrange(250) for _ in range(rng.randint(4, 32))]
            blob = None
        behavior = rng.choices(("full", "follow", "cancel_mid", "close_mid", "cancel_early", "close_after"),
                               weights=(30, 15, 15, 15, 10, 15))[0]
        if behavior in ("full", "follow", "close_after"):
            max_new, k = rng.randint(1, 40), 0
        elif behavior == "cancel_early":
            max_new, k = rng.choice((rng.randint(1, 40), 1 << 20)), 0
        else:
            max_new = rng.choice((rng.randint(1, 40), rng.randint(100, 400), 1 << 20))
            k = rng.randint(1, min(max_new, 30))
        conv = (seed * 100 + i) if behavior == "follow" and rng.random() < 0.5 else None
        draws.append({"prompt": prompt, "blob": blob, "behavior": behavior, "max_new": max_new, "k": k,
                      "stream": rng.random() < 0.5, "conv": conv,
                      # (the fake hosts write no blp rows - a logprobs request against them is the driver's
                      #  refusal of a host that does not write its rows, tested in FakeHostTest, not here)
                      "logprobs": not flavor.startswith("fake-")
                      and behavior in ("full", "follow") and rng.random() < 0.15,
                      "extra": [rng.randrange(250) for _ in range(rng.randint(1, 4))],
                      "max_new2": rng.randint(1, 20)})
    stop_ids = ()
    if rng.random() < 0.4:
        # a stop token: often the first token of one client's answer (the stop lands at the answer's very
        # start), else a token from the vocabulary (the answer runs to its length, or the context's end)
        first = toy_greedy(draws[rng.randrange(n)]["prompt"], 1)[0]
        stop_ids = (first,) if rng.random() < 0.6 else (rng.randrange(250),)
    clients = [stress_spec(f"client{i}", dr["prompt"], dr["max_new"], dr["behavior"], stop_ids, k=dr["k"],
                           stream=dr["stream"], logprobs=dr["logprobs"], conv=dr["conv"],
                           rank=rng.randint(1, 9) if dr["conv"] else None, blob=dr["blob"],
                           extra=dr["extra"], max_new2=dr["max_new2"])
               for i, dr in enumerate(draws)]
    return {"flavor": flavor, "parallel": parallel, "draft": draft, "stop_ids": stop_ids,
            "chaos": chaos, "clients": clients}


def _stress_leak_plan():
    """The leak's stage (STRESS_LEAK_SEED): a slow host over one row and four clients that leave mid-answer
    with tails long enough to decode for seconds.  A driver that leaks a slot - no bstop on an early leave -
    holds each row for its whole tail, so the round's deadline sees them; healthy, each leave bstops at its
    token and the round passes in a fraction of a second."""
    clients = [stress_spec(f"client{i}", [(97 + i * 11 + j * 3) % 250 for j in range(8)], 1 << 20,
                           "cancel_mid", (), k=5)
               for i in range(4)]
    return {"flavor": "toy-slow", "parallel": 1, "draft": 0, "stop_ids": (), "chaos": None,
            "clients": clients}


STRESS_FAKE_HOST = r'''#!@PY@
# The stress's stand-in host (host-logprobs-142's FAKE_HOST's cousin): a script speaking wire-3 that ends
# mid-answer ("ends": two tokens, then the pipe closes with no bdone) or writes half a line ("half": a bdone
# whose length says more than the pipe gives).  The real host cannot be made to do either, and the driver
# must end every request exactly once against both.
import os
import struct
import sys

sys.path.insert(0, "@ROOT@")
from serve import wire
from serve.wire import handshake

MODE = "@MODE@"


def read_frame():
    head = sys.stdin.buffer.read(4)
    if len(head) < 4:
        raise EOFError
    (n,) = struct.unpack("<I", head)
    data = sys.stdin.buffer.read(n)
    if len(data) < n:
        raise EOFError
    return head + data


out = sys.stdout.buffer
out.write(handshake.engine_hello("toy", "0", "fake"))
out.flush()
read_frame()                                    # (the hello_ack)
out.write(wire.encode("info", {"entries": {"family": "toy", "multi": 1}}))
out.write(wire.encode("ready", {"max_context": 1024, "stop": True}))
out.flush()
while True:
    try:
        name, f = wire.decode_frame(read_frame())
    except EOFError:
        break
    if name == "quit":
        break
    if name not in ("bgen", "bgeni"):
        continue
    out.write(wire.encode("bplace", {"slot": 0, "mode": "new", "tier": "none"}))
    for i in range(2):
        out.write(wire.encode("batch_token", {"req": 0, "tokens": [100 + i], "flags": 0}))
    out.flush()
    if MODE == "ends":
        os._exit(0)                             # (the host ends mid-answer: no bdone, the pipe closes)
    m = wire.encode("bdone", {"slot": 0, "produced": 2, "finish": "length", "ms": 1.0})
    out.write(m[:8] + b"\x01\x02\x03\x04\x05")  # (a half-written frame: the length says more than the pipe gives)
    out.flush()
    os._exit(0)
'''


def _stress_engine(plan, d):
    """The round's engine: the real toy host over the plan's pack, or the fake host that ends or writes
    half a line.  A picture pack carries the synthetic tower (mmproj), as HostPicturesTest's does."""
    flavor = plan["flavor"]
    log = str(d / "host.log")
    if flavor.startswith("fake-"):
        script = d / f"fake-{flavor}"
        script.write_text(STRESS_FAKE_HOST.replace("@PY@", sys.executable).replace("@ROOT@", str(ROOT))
                          .replace("@MODE@", flavor[len("fake-"):]))
        script.chmod(0o755)
        return model_host.ModelHostEngine({"engine": "model-host", "exe": str(script), "pack": "toy",
                                           "family": "toy"}, stop_ids=plan["stop_ids"], log_path=log)
    cfg = {"engine": "model-host", "exe": TOY, "pack": flavor, "family": "toy",
           "parallel": plan["parallel"], "draft": 0 if flavor.endswith("pic") else plan["draft"]}
    if flavor.endswith("pic"):
        cfg["mmproj"] = "toy-mmproj"
    return model_host.ModelHostEngine(cfg, stop_ids=plan["stop_ids"], log_path=log)


def _stress_client(e, spec, recs, first_tok):
    """One client, as a thread: every request it makes gets exactly one end recorded - the round's first
    invariant.  `behavior` is when this client leaves: before its first token (cancel_early), in the middle
    (cancel_mid / close_mid), after the last (close_after), or not at all (full); follow makes the chat's
    next turn after the answer, as a tool turn's continuation does."""
    stop = tuple(spec["stop_ids"])
    cur = None

    def sampling():
        s = {}
        if spec["logprobs"]:
            s["logprobs"] = True
            s["top_logprobs"] = 2
        if spec["conv"] is not None:
            s["_conv_id"] = spec["conv"]
            s["_rank"] = spec["rank"]
        return s

    def new_rec(kind, want, label):
        nonlocal cur
        cur = {"kind": kind, "want": want, "tokens": [], "end": None, "exc": None, "died": False,
               "label": label}
        recs.append(cur)
        return cur

    def take(g, rec, cancel):
        """The generator's tokens into the record, to its one end; a mid-answer leave fires here."""
        for t in g:
            if t is not None:
                rec["tokens"].append(int(t))
                first_tok.set()
                if spec["behavior"] == "cancel_mid" and len(rec["tokens"]) == spec["k"]:
                    cancel.set()
                elif spec["behavior"] == "close_mid" and len(rec["tokens"]) == spec["k"]:
                    g.close()
                    break
        rec["end"] = "return"

    try:
        behavior = spec["behavior"]
        if behavior == "follow":
            rec = new_rec("full", spec["want"], spec["label"])
            take(e.generate(spec["prompt"], spec["max_new"], sampling(), threading.Event(),
                            embeddings=spec["blob_path"]), rec, None)
            prompt2 = spec["prompt"] + rec["tokens"] + spec["extra"]
            rec2 = new_rec("full", toy_greedy(prompt2, spec["max_new2"], stop), spec["label"] + " (turn 2)")
            take(e.generate(prompt2, spec["max_new2"], sampling(), threading.Event(),
                            embeddings=spec["blob_path"]), rec2, None)
            return
        rec = new_rec(spec["kind_check"], spec["want"], spec["label"])
        cancel = threading.Event()
        if behavior == "cancel_early":
            cancel.set()                       # (cancelled before its first token ever goes out)
        g = e.generate(spec["prompt"], spec["max_new"], sampling(), cancel, embeddings=spec["blob_path"])
        if behavior == "full" and not spec["stream"]:
            rec["tokens"] = [int(t) for t in g if t is not None]
            rec["end"] = "return"
            return
        take(g, rec, cancel)
    except BaseException as ex:
        if cur is not None and cur["end"] is None:
            cur["end"] = "raise"
            cur["exc"] = f"{type(ex).__name__}: {ex}"
            cur["died"] = isinstance(ex, e.Died)


def stress_round(seed, deadline_s=STRESS_DEADLINE_S, plan=None):
    """One seeded round: the plan's clients run against the plan's engine, each to its one end.  Checks the
    round's invariants - every request ended exactly once, a whole answer equals the toy's (a leave's is a
    prefix of it), no thread or slot stays taken, the next request works - and returns the failures, each
    naming the seed so a fault found out of the suite is replayable.  Empty means the round held."""
    rng = random.Random(seed)
    if plan is None:
        plan = _stress_leak_plan() if seed == STRESS_LEAK_SEED else draw_plan(rng, seed)
    d = Path(tempfile.mkdtemp(prefix="host-stress-"))
    atexit.register(shutil.rmtree, d, True)
    failures = []
    e = None
    threads = []
    client_recs = [[] for _ in plan["clients"]]
    try:
        e = _stress_engine(plan, d)
        for i, spec in enumerate(plan["clients"]):
            if spec["blob"] is not None:
                spec["blob_path"] = str(d / f"pic{i}.img1")
                _stress_blob(spec["blob_path"], spec["blob"]["start"], spec["blob"]["color"])
        first_tok = threading.Event()
        for i, spec in enumerate(plan["clients"]):
            threads.append(threading.Thread(target=_stress_client, daemon=True,
                                            args=(e, spec, client_recs[i], first_tok)))
        for t in threads:
            t.start()
        if plan["chaos"]:
            # (the disorder lands while answers run: the first token says one is under way)
            first_tok.wait(timeout=1.0)
            if plan["chaos"] == "unload":
                e.close()
            else:
                e.proc.kill()
                try:
                    e.proc.wait(timeout=5)     # (reaped: the engine is dead, not mid-kill - alive() must not
                except subprocess.TimeoutExpired:
                    pass                       #  race the kill and read the corpse as a live host)
        end = time.monotonic() + deadline_s
        for t in threads:
            t.join(max(0.0, end - time.monotonic()))
            if t.is_alive():
                failures.append(f"seed {seed}: a client thread was still running {deadline_s}s in (hung)")
        faulty = plan["flavor"].startswith("fake-")
        for recs in client_recs:
            for rec in recs:
                label = f"seed {seed}: {rec['label']}"
                if rec["end"] is None:
                    failures.append(f"{label} never ended (hung)")
                elif rec["end"] == "raise":
                    if not ((plan["chaos"] or faulty) and rec["died"]):
                        failures.append(f"{label} ended with {rec['exc']} with the host alive")
                elif rec["kind"] == "full":
                    if rec["tokens"] != rec["want"]:
                        failures.append(f"{label} answered {rec['tokens']} but the toy says {rec['want']}")
                elif rec["tokens"] != rec["want"][:len(rec["tokens"])]:
                    failures.append(f"{label} answered {rec['tokens']} which is not a prefix of the toy's "
                                    f"{rec['want']}")
        if e.alive() and not faulty:
            busy = [i for i, q in enumerate(e.slots) if q.qsize()]
            if busy:
                failures.append(f"seed {seed}: slot queues still hold frames after the round: {busy[:8]}")
        # (the next request works: the engine itself if it lives, a restart after the disorder - which ended
        # the host by design, however alive() reads it - a fresh host after a fake one that ended)
        if faulty:
            e.close()
            e = _stress_engine({"flavor": "toy", "parallel": 2, "draft": 0, "stop_ids": plan["stop_ids"],
                                "clients": [], "chaos": None}, d)
        elif plan["chaos"] or not e.alive():
            e.restart()
        p_next = [(seed * 13 + i * 5) % 250 for i in range(12)]
        got = [None, None]

        def nxt():
            try:
                got[0] = [int(t) for t in e.generate(p_next, 12, {}, threading.Event()) if t is not None]
            except BaseException as ex:
                got[1] = f"{type(ex).__name__}: {ex}"

        th = threading.Thread(target=nxt, daemon=True)
        th.start()
        th.join(deadline_s)
        want_next = toy_greedy(p_next, 12, tuple(e.stop_ids))
        if th.is_alive():
            failures.append(f"seed {seed}: the next request hung after the round")
        elif got[1] is not None:
            failures.append(f"seed {seed}: the next request failed after the round: {got[1]}")
        elif got[0] != want_next:
            failures.append(f"seed {seed}: the next request answered {got[0]} but the toy says {want_next}")
    finally:
        if e is not None:
            e.close()
        for t in threads:
            t.join(2.0)
        shutil.rmtree(d, ignore_errors=True)
    return failures


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class HostStressTest(unittest.TestCase):
    """driver-hunt-144: the server's side of the model host under a seeded random mix - see the block above.
    A seed that fails prints its seed; MODEL_HOST_TEST_STRESS_SEEDS widens the set for an off-suite run."""

    def test_seeded_rounds(self):
        for seed in stress_seeds():
            with self.subTest(seed=seed):
                self.assertEqual(stress_round(seed), [])


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class HostStressFaultTest(unittest.TestCase):
    """driver-hunt-144 step 2: a test that cannot fail counts as nothing.  Each of the three breaks below -
    drop a done, answer the wrong slot, leak a slot - makes the round fail within its deadline, while the
    same round without the break passes.  (The real mutations of serve/model_host.py are run the same way;
    REPORT-driver-hunt-144.md carries them.)"""

    META_DEADLINE_S = 2.0     # (the proofs' rounds are small: a healthy one passes in a fraction of this)

    @staticmethod
    def _simple():
        """Two whole answers on the fast host - the stage for the drop-a-done and wrong-slot proofs."""
        return {"flavor": "toy", "parallel": 2, "draft": 3, "stop_ids": (), "chaos": None,
                "clients": [stress_spec("client0", [11, 12, 13, 14, 15, 16], 10, "full", ()),
                            stress_spec("client1", [51, 52, 53, 54, 55, 56], 10, "full", ())]}

    def test_the_proof_rounds_pass_without_their_faults(self):
        # (a round that cannot pass proves nothing when it fails: the same deadline, the same plans, healthy)
        self.assertEqual(stress_round(9001, deadline_s=self.META_DEADLINE_S, plan=self._simple()), [])
        self.assertEqual(stress_round(9002, deadline_s=self.META_DEADLINE_S, plan=_stress_leak_plan()), [])

    def test_dropping_a_done_is_seen(self):
        orig = model_host.ModelHostEngine._on_message

        def drop(self, name, fields):
            return True if name == "bdone" else orig(self, name, fields)

        with mock.patch.object(model_host.ModelHostEngine, "_on_message", drop):
            failures = stress_round(9003, deadline_s=self.META_DEADLINE_S, plan=self._simple())
        self.assertTrue(failures, "the stress did not see the dropped done")
        self.assertTrue(any("never ended" in f or "hung" in f for f in failures), failures)

    def test_answering_the_wrong_slot_is_seen(self):
        orig = model_host.ModelHostEngine._on_message

        def wrong(self, name, fields):
            if name not in ("bplace", "conv_sent", "badm"):
                s = fields.get("slot")
                if isinstance(s, int) and not isinstance(s, bool) and 0 <= s < model_host.MAX_SLOTS:
                    fields = {**fields, "slot": (s + 1) % model_host.MAX_SLOTS}
            return orig(self, name, fields)

        with mock.patch.object(model_host.ModelHostEngine, "_on_message", wrong):
            failures = stress_round(9004, deadline_s=self.META_DEADLINE_S, plan=self._simple())
        self.assertTrue(failures, "the stress did not see the wrong slot")
        self.assertTrue(any("never ended" in f or "hung" in f or "prefix" in f or "but the toy says" in f
                            for f in failures), failures)

    def test_leaking_a_slot_is_seen(self):
        with mock.patch.object(model_host.ModelHostEngine, "_stop", lambda self, slot, q: None):
            failures = stress_round(9005, deadline_s=self.META_DEADLINE_S, plan=_stress_leak_plan())
        self.assertTrue(failures, "the stress did not see the leaked slot")
        self.assertTrue(any("never ended" in f or "hung" in f for f in failures), failures)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@unittest.skipUnless(TOY and Path(TOY).exists() and HAVE_SERVER,
                     "MODEL_HOST_TEST_TOY names no built saguaro-model-toy, or this Python has no jinja2")
class HostServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 2, "draft": 2,
               "tokenizer": "bytes", "model_name": "toy-64", "max_context": 8192,
               "log": str(cls.dir / "engine.log")}
        (cls.dir / "cfg.json").write_text(json.dumps(cfg))
        cls.port = free_port()
        env = dict(os.environ, SAGUARO_SERVER_LOG="0")
        cls.log_f = open(cls.dir / "server.log", "wb")
        cls.proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(cls.dir / "cfg.json"),
                                     "--port", str(cls.port)], stdout=cls.log_f,
                                    stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        end = time.time() + 60
        while time.time() < end:
            try:
                c = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=2)
                c.request("GET", "/health")
                body = json.loads(c.getresponse().read() or b"{}")
                if body.get("status") == "ok":
                    return
                if body.get("status") == "failed":
                    break
            except (OSError, ValueError):
                pass
            time.sleep(0.3)
        cls.tearDownClass()
        raise RuntimeError("the server did not come up: " + (cls.dir / "server.log").read_text()[-3000:])

    @classmethod
    def tearDownClass(cls):
        if cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(30)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
        cls.log_f.close()

    def test_pack_without_tokenizer_refused(self):
        # F16: a host config that does not say "tokenizer": "bytes" needs the pack's tokenizer (vocab.json) - never
        # a silent fall back to bytes
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "model_name": "toy-64",
               "tokenizer": str(d / "no-tokenizer"), "log": str(d / "engine.log")}
        (d / "cfg.json").write_text(json.dumps(cfg))
        p = subprocess.run([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                            "--port", str(free_port())], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, SAGUARO_SERVER_LOG="0"), cwd=str(ROOT))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("tokenizer is missing", p.stderr + p.stdout)

    def chat(self, text, stream=False, n=24, early=False):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        body = {"model": "toy-64", "messages": [{"role": "user", "content": text}], "max_tokens": n,
                "temperature": 0, "stream": stream}
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        if not stream:
            m = json.loads(r.read())["choices"][0]["message"]   # (the default template opens a thinking block:
            return (m.get("reasoning_content") or "") + (m.get("content") or "")   #  the toy writes into it)
        out = ""
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            for ch in d.get("choices") or ():
                dl = ch.get("delta") or {}
                out += (dl.get("reasoning_content") or "") + (dl.get("content") or "")
            if early and len(out) >= 3:
                c.close()
                return out
        return out

    def test_cached_tokens_of_an_answer_ended_by_a_stop(self):
        def ask(**kw):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            c.request("POST", "/v1/chat/completions", json.dumps(
                {"model": "toy-64", "messages": [{"role": "user", "content": "the cached figure"}], "max_tokens": 24,
                 "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, **kw}),
                {"Content-Type": "application/json"})
            r = json.loads(c.getresponse().read())
            m = r["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or ""), r["usage"]
        text, _ = ask()
        out, usage = ask(stop=[text[4:7]])
        self.assertLess(len(out), len(text))
        self.assertGreater((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, 0, usage)

    def test_a_streamed_two_turn_chat_with_tools_reports_its_reused_tokens(self):
        # the drain-path book (serve/model_host.py, 37f9e9e0bd): the server leaves at the stop token before the
        # bdone, so an answer that ends by itself is still booked from the bdone the drain reads - without that book
        # every streamed two-turn chat with tools reported 0 cached tokens for the turn that ended at a stop.
        def ask(messages, **kw):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            c.request("POST", "/v1/chat/completions", json.dumps(
                {"model": "toy-64", "messages": messages, "max_tokens": 24, "temperature": 0, "stream": True,
                 "tools": [{"type": "function", "function": {"name": "t", "description": "",
                                                            "parameters": {"type": "object", "properties": {}}}}],
                 "chat_template_kwargs": {"enable_thinking": False}, **kw}),
                {"Content-Type": "application/json"})
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            text, finish, usage = "", None, None
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                for ch in d.get("choices") or ():
                    dl = ch.get("delta") or {}
                    text += (dl.get("reasoning_content") or "") + (dl.get("content") or "")
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                if d.get("usage"):
                    usage = d["usage"]
            return text, finish, usage
        first, _, _ = ask([{"role": "user", "content": "the cached figure"}])
        second = [{"role": "user", "content": "the cached figure"},
                  {"role": "assistant", "content": first},
                  {"role": "user", "content": "and again"}]
        probe, _, _ = ask(second)                       # the same turn, left to run to its max_tokens
        out, finish, usage = ask(second, stop=[probe[4:7]])   # the turn ended at a stop, as the drain path sees it
        self.assertLess(len(out), len(probe))
        self.assertEqual(finish, "stop")
        self.assertGreater((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, 0, usage)

    def test_a_non_streamed_two_turn_chat_with_tools_reports_its_reused_tokens(self):
        # the non-streamed twin of the streamed one above (opencode's shape: tools in the request, the answer
        # collected whole): the same drain-path book (serve/model_host.py, 37f9e9e0bd) - without it the turn
        # that ended at a stop reported the previous request's figures, 0 cached tokens.
        def ask(messages, **kw):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            c.request("POST", "/v1/chat/completions", json.dumps(
                {"model": "toy-64", "messages": messages, "max_tokens": 24, "temperature": 0,
                 "tools": [{"type": "function", "function": {"name": "t", "description": "",
                                                            "parameters": {"type": "object", "properties": {}}}}],
                 "chat_template_kwargs": {"enable_thinking": False}, **kw}),
                {"Content-Type": "application/json"})
            r = json.loads(c.getresponse().read())
            m = r["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or ""), r["choices"][0]["finish_reason"], r["usage"]
        first, _, _ = ask([{"role": "user", "content": "the cached figure"}])
        second = [{"role": "user", "content": "the cached figure"},
                  {"role": "assistant", "content": first},
                  {"role": "user", "content": "and again"}]
        probe, _, _ = ask(second)                       # the same turn, left to run to its max_tokens
        out, finish, usage = ask(second, stop=[probe[4:7]])   # the turn ended at a stop, as the drain path sees it
        self.assertLess(len(out), len(probe))
        self.assertEqual(finish, "stop")
        self.assertGreater((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, 0, usage)

    def test_chat(self):
        a = self.chat("hello there")
        self.assertTrue(a)
        self.assertEqual(self.chat("hello there", stream=True), a)
        out = {}
        th = [threading.Thread(target=lambda k: out.__setitem__(k, self.chat(k)), args=(k,))
              for k in ("first chat", "second chat")]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
        self.assertEqual(out["first chat"], self.chat("first chat"))
        self.assertEqual(out["second chat"], self.chat("second chat"))
        self.chat("a long one", stream=True, n=700, early=True)
        self.assertEqual(self.chat("hello there"), a)

    def test_logprobs_over_a_real_host(self):
        # host-logprobs-142 end to end at the server: the toy host's blp frames become the answer's entries -
        # streamed and whole alike - and a chat that does not ask carries none (the server's own plumbing is
        # serve/test_logprobs.py's, over its fake engine)
        def ask(stream, **kw):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            body = {"model": "toy-64", "messages": [{"role": "user", "content": "hello there"}],
                    "max_tokens": 8, "temperature": 0, "stream": stream,
                    "chat_template_kwargs": {"enable_thinking": False}}
            body.update(kw)
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            if not stream:
                resp = json.loads(r.read())
                ch = resp["choices"][0]
                return ch.get("logprobs"), ch.get("finish_reason"), (resp.get("usage") or {}).get("completion_tokens")
            entries = []
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                for c2 in json.loads(line[5:]).get("choices") or ():
                    lp = c2.get("logprobs") or {}
                    entries += lp.get("content") or []
            return entries, None, None

        def check(entries, top):
            self.assertTrue(entries)
            for e in entries:
                self.assertIsInstance(e["logprob"], float)
                self.assertLessEqual(e["logprob"], 0.0)
                self.assertEqual(len(e["top_logprobs"]), top)
                # (greedy: the written token is the row's most likely, its logprob the row's; the list descends)
                self.assertEqual(e["top_logprobs"][0]["token"], e["token"])
                self.assertEqual(e["top_logprobs"][0]["logprob"], e["logprob"])
                self.assertEqual([t["logprob"] for t in e["top_logprobs"]],
                                 sorted((t["logprob"] for t in e["top_logprobs"]), reverse=True))

        whole, _, _ = ask(False, logprobs=True, top_logprobs=3)
        self.assertIsNotNone(whole)
        all_entries = whole["content"] + (whole.get("reasoning_content") or [])
        check(all_entries, 3)
        stream, _, _ = ask(True, logprobs=True, top_logprobs=3)
        check(stream, 3)
        self.assertEqual([e["token"] for e in stream], [e["token"] for e in all_entries])
        zero, _, _ = ask(False, logprobs=True)
        self.assertTrue(all(e["top_logprobs"] == [] for e in zero["content"] + (zero.get("reasoning_content") or [])))
        plain, _, _ = ask(False)
        self.assertIsNone(plain)


@unittest.skipUnless(TOY and Path(TOY).exists() and HAVE_SERVER,
                     "MODEL_HOST_TEST_TOY names no built saguaro-model-toy, or this Python has no jinja2")
class HostPauseLogprobsTest(unittest.TestCase):
    """pause-logprobs-145 end to end on CPU, over the real Service and the real model host: a low-priority
    logprobs answer that a normal request pauses keeps every token's entry.  The tokens the host wrote ahead of
    the cut come back from the driver's drain (serve/model_host.py) with their blp rows, so the answer's entries
    are one per token, in order, never twice, and usage.completion_tokens matches.  The toy writes every byte, so
    its 249/250 - the byte tokenizer's <|im_end|> / <|endoftext|>, in the server's stop set - end an answer within
    ~128 tokens, too short for a reliable pause window; the test clears the server's stop set (setup: the stops
    are orthogonal to the pause) so the answer runs long enough for the cut to land while the host is still
    writing.  (The joined entries equal the text on a real tokenizer - the 12-29 measurement; the byte tokenizer
    renders each high byte apart while the detokenizer combines them, so the toy's joined entries are longer than
    its text however correct - the count against completion_tokens is the toy's check, the rows' correctness is
    test_a_cut_answer_hands_over_its_logprob_rows's.)"""

    def setUp(self):
        from serve.frontend import ChatTemplate
        from serve.server import PRIORITY_LOW, PRIORITY_NORMAL, Service
        self.env = {k: os.environ.get(k) for k in ("SAGUARO_PRIORITY_IDLE_S", "SAGUARO_FAIR_SLICE_S")}
        os.environ["SAGUARO_PRIORITY_IDLE_S"] = "0"     # (the pause races cut and continue at once: no idle grace)
        os.environ.pop("SAGUARO_FAIR_SLICE_S", None)
        self.addCleanup(self._restore_env)
        self.LOW, self.NORMAL = PRIORITY_LOW, PRIORITY_NORMAL
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 1,
               "tokenizer": "bytes", "model_name": "toy-64", "max_context": 8192,
               "log": str(self.d / "engine.log")}
        self.e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.d / "engine.log"))
        self.addCleanup(self.e.close)
        self.svc = Service(self.e, model_host.ByteIdTokenizer(),
                           ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="toy-64")
        self.svc.stop_ids, self.svc.eos_ids, self.svc.stop_texts = set(), set(), []
        self.svc.loop_guard = False                     # (the toy's random bytes trip the guard's repetition detector)
        self.first, self.out = threading.Event(), {}
        orig = self.e.generate

        def watched(ids, max_new, sampling, cancel, **kw):
            for t in orig(ids, max_new, sampling, cancel, **kw):
                if t is not None and not self.first.is_set():
                    self.first.set()
                yield t
        self.e.generate = watched

    def _restore_env(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def ask(self, key, text, max_new, prio, want_lp):
        ids, thinking, mn = self.svc.prepare([{"role": "user", "content": text}], None,
                                             {"enable_thinking": False}, max_new)
        sampling = {"_priority": prio}
        if want_lp:
            sampling.update(logprobs=True, top_logprobs=3)
        text_out, entries, done = "", [], None
        for kind, val in self.svc.run(ids, thinking, None, mn, sampling, threading.Event()):
            if kind == "event" and val.kind in ("content", "reasoning"):
                text_out += val.text or ""
                entries.extend(val.logprobs or [])      # (the streamed view: each text event carries its tokens')
            elif kind == "done":
                done = val
        self.out[key] = (text_out, entries, done)

    class _Cap:                         # stdout capture the server's threads write to and this thread reads
        def __init__(self):
            self.buf, self.lock = [], threading.Lock()

        def write(self, s):
            with self.lock:
                self.buf.append(s)

        def flush(self):
            pass

        def get(self):
            with self.lock:
                return "".join(self.buf)

    def _wait_log(self, cap, marker, count=1, timeout=60.0):
        """Wait until the server log holds `marker` `count` times.  The pause / resume lines are printed by the
        answering thread, so the cut is watched on the log, not by A's text freezing - a pause can be a few ms."""
        end = time.time() + timeout
        while time.time() < end:
            if cap.get().count(marker) >= count:
                return True
            time.sleep(0.02)
        return False

    def race(self, max_new, second=False):
        """A low logprobs answer; a normal request at its first token and, with `second`, a second normal once the
        answer has resumed and is writing again.  Returns (text, entries, completion_tokens, server log)."""
        self.out = {}
        cap = self._Cap()
        with contextlib.redirect_stdout(cap):
            a = threading.Thread(target=self.ask, args=("A", "the long low one " * 3, max_new, self.LOW, True))
            a.start()
            self.assertTrue(self.first.wait(30), "the low answer never wrote a token")
            b = threading.Thread(target=self.ask, args=("B", "short", 8, self.NORMAL, False))
            b.start()
            if second:
                self.assertTrue(self._wait_log(cap, "a low answer paused at"), "the first pause never came")
                self.assertTrue(self._wait_log(cap, "the low answer continues"), "the answer never resumed")
                time.sleep(0.05)                       # (A writes the segment it resumed on: C cuts into it)
                c = threading.Thread(target=self.ask, args=("C", "second", 8, self.NORMAL, False))
                c.start()
            b.join(90)
            if second:
                c.join(90)
            a.join(150)
        text, entries, done = self.out["A"]
        return text, entries, (done or {}).get("completion_tokens"), cap.get()

    def assert_entries_kept(self, entries, ct, msg=""):
        # (the byte detokenizer holds trailing bytes that are no whole UTF-8 character: the answer's last few tokens
        #  give no text and so no entry - at most 12 in 40,000 simulated toy answers; the pause bug lost hundreds.
        #  One entry per token, in order: test_a_cut_answer_hands_over_its_logprob_rows.)
        self.assertLessEqual(ct - len(entries), 24, msg=msg)   # (no entry lost to the cut beyond the held tail)
        self.assertLessEqual(len(entries), ct, msg=msg)

    def test_an_early_pause_keeps_every_entry(self):
        text, entries, ct, log = self.race(2000)
        self.assertIn("a low answer paused at", log)    # (the cut landed while the host was writing ahead)
        self.assertIn("the low answer continues", log)
        self.assertEqual(ct, 2000)
        self.assert_entries_kept(entries, ct)           # (every token's entry survived the cut - the bug lost them)
        self.assertTrue(text)

    def test_a_second_pause_keeps_every_entry(self):
        # (the answer is long: the first cut's place varies with when the first normal request reaches the line,
        #  and the resumed segment must stay long enough for the second one to cut into it)
        text, entries, ct, log = self.race(6000, second=True)
        self.assertGreaterEqual(log.count("a low answer paused at"), 2, msg="\n" + log)   # (two cuts, two spills)
        self.assertGreaterEqual(log.count("the low answer continues"), 2)
        self.assertEqual(ct, 6000)
        self.assert_entries_kept(entries, ct)
        self.assertTrue(text)


# ---- NemoChonk TINY on a card (skips unless MODEL_HOST_TEST_BIN, MODEL_HOST_TEST_NC_PACK and MODEL_HOST_TEST_NC_RUN
# name the built saguaro-model, the tiny pack and nemochonk_model_run; the caller pins the card with
# CUDA_VISIBLE_DEVICES): the host's greedy equals nemochonk_model_run's on the same tokens.
HOST = os.environ.get("MODEL_HOST_TEST_BIN")
NC_PACK = os.environ.get("MODEL_HOST_TEST_NC_PACK")
NC_RUN = os.environ.get("MODEL_HOST_TEST_NC_RUN")


def nc_reference(prompt, n, draft=0):
    """nemochonk_model_run's greedy continuation (one read, then n decode tokens)."""
    with tempfile.NamedTemporaryFile("w", suffix=".tok", delete=False) as f:
        f.write(" ".join(str(t) for t in prompt))
    args = [NC_RUN, "--pack", NC_PACK, "--tokens", f.name, "--decode", str(n)]
    if draft:
        args += ["--draft", str(draft)]
    out = subprocess.run(args, capture_output=True, text=True, timeout=300)
    os.unlink(f.name)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    line = next(x for x in out.stdout.splitlines() if x.startswith("tokens:"))
    return [int(t) for t in line.split()[1:]]


@unittest.skipUnless(HOST and NC_PACK and NC_RUN, "no card run asked (MODEL_HOST_TEST_BIN / _NC_PACK / _NC_RUN)")
class HostNemoChonkTest(unittest.TestCase):
    def engine(self, **kw):
        cfg = {"engine": "model-host", "exe": HOST, "pack": NC_PACK, "devices": [0], "parallel": 2, "draft": 0}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        self.addCleanup(shutil.rmtree, self.log.parent, ignore_errors=True)
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log))
        self.addCleanup(e.close)
        return e

    P1 = [(i * 37 + 11) % 240 for i in range(48)]
    P2 = [(i * 53 + 5) % 240 for i in range(29)]

    def test_greedy_two_draft_cancel(self):
        ref1, ref2 = nc_reference(self.P1, 40), nc_reference(self.P2, 40)
        e = self.engine()
        self.assertEqual(e.family, "nemochonk")
        self.assertEqual(run(e, self.P1, 40), ref1, "solo greedy vs nemochonk_model_run")
        out = {}
        th = [threading.Thread(target=lambda k, p: out.__setitem__(k, run(e, p, 40)), args=(k, p))
              for k, p in ((1, self.P1), (2, self.P2))]
        for t in th:
            t.start()
        for t in th:
            t.join(120)
        self.assertEqual(out[1], ref1, "row 1 of two at once")
        self.assertEqual(out[2], ref2, "row 2 of two at once")
        cancel = threading.Event()
        got = []
        for t in e.generate(self.P2, 3000, {}, cancel):
            if t is not None:
                got.append(t)
            if len(got) == 6:
                cancel.set()
        self.assertEqual(e.last["finish"], "cancel")
        self.assertEqual(got[:6], ref2[:6])
        self.assertEqual(run(e, self.P1, 40), ref1, "after the cancel")
        e.close()
        d = self.engine(draft=3)
        self.assertEqual(run(d, self.P1, 40), nc_reference(self.P1, 40, draft=3), "drafting vs --draft 3")
        self.assertGreater(d.last["drafts_accepted"] or 0, 0)

    def test_continue_park_restore_save(self):
        sdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, sdir, ignore_errors=True)
        e = self.engine(parallel=1, resident=1, session_dir=sdir)
        h = [list(self.P1), list(self.P2)]
        for turn in range(2):
            for c in range(2):
                r = run(e, h[c], 12)
                self.assertEqual(r, nc_reference(h[c], 12), f"turn {turn} conversation {c}")
                if turn:
                    self.assertGreater(e.last["reused"], 0)
                h[c] = h[c] + r + [7, 8, 9]
        e.close()
        self.assertRegex(self.log.read_text(), r"[1-9]\d* parked, [1-9]\d* restored")
        e2 = self.engine(parallel=1, resident=1, session_dir=sdir)
        r = run(e2, h[0], 12)
        self.assertEqual(r, nc_reference(h[0], 12), "after a restart, from the session dir")
        self.assertEqual(e2.last["reused"], len(h[0]) - 4)


# ---- NemoChonk TINY on gpu::fake's cards (CPU build; ctest's host_fake_cards_py sets MODEL_HOST_TEST_FAKE = the built
# saguaro-model-fake, MODEL_HOST_TEST_FAKE_PACK = the tiny pack, MODEL_HOST_TEST_NC_RUN = nemochonk_model_run): the
# layer split over two and four fake cards through the host and its driver - greedy equals one card's and
# nemochonk_model_run's, two at once, drafting, park / restore, the session dir; a card too small refuses by name.
FAKE = os.environ.get("MODEL_HOST_TEST_FAKE")
FAKE_PACK = os.environ.get("MODEL_HOST_TEST_FAKE_PACK")


def fake_reference(prompt, n, draft=0):
    with tempfile.NamedTemporaryFile("w", suffix=".tok", delete=False) as f:
        f.write(" ".join(str(t) for t in prompt))
    args = [NC_RUN, "--pack", FAKE_PACK, "--tokens", f.name, "--decode", str(n)]
    if draft:
        args += ["--draft", str(draft)]
    out = subprocess.run(args, capture_output=True, text=True, timeout=300)
    os.unlink(f.name)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    line = next(x for x in out.stdout.splitlines() if x.startswith("tokens:"))
    return [int(t) for t in line.split()[1:]]


@unittest.skipUnless(FAKE and FAKE_PACK and NC_RUN and Path(FAKE).exists(),
                     f"saguaro-model-fake is not built: {FAKE}" if FAKE and not Path(FAKE).exists() else
                     "no fake-card run asked (MODEL_HOST_TEST_FAKE / _FAKE_PACK / _NC_RUN)")
class HostFakeCardsTest(unittest.TestCase):
    P1 = [(i * 37 + 11) % 240 for i in range(48)]
    P2 = [(i * 53 + 5) % 240 for i in range(29)]

    def engine(self, cards=2, mib=1024, **kw):
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": list(range(cards)),
               "numa": [d // 2 for d in range(cards)], "p2p": [[0, 1], [2, 3]], "parallel": 2, "draft": 0,
               "max_context": 4096}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        self.addCleanup(shutil.rmtree, self.log.parent, ignore_errors=True)
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS=str(max(cards, 1)), MODEL_HOST_TEST_FAKE_MIB=str(mib))
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(e.close)
        return e

    def test_split_greedy_two_draft(self):
        ref1, ref2 = fake_reference(self.P1, 32), fake_reference(self.P2, 32)
        one = self.engine(cards=1)
        self.assertEqual(run(one, self.P1, 32), ref1, "one fake card vs nemochonk_model_run")
        one.close()
        for cards in (2, 4):
            e = self.engine(cards=cards)
            log = self.log.read_text()
            self.assertIn("layer-split", log)
            for c in range(cards):
                self.assertIn(f"card {c} (node {c // 2})", log)
            self.assertEqual(run(e, self.P1, 32), ref1, f"{cards} cards: solo greedy")
            out = {}
            th = [threading.Thread(target=lambda k, p: out.__setitem__(k, run(e, p, 32)), args=(k, p))
                  for k, p in ((1, self.P1), (2, self.P2))]
            for t in th:
                t.start()
            for t in th:
                t.join(240)
            self.assertEqual(out.get(1), ref1, f"{cards} cards: row 1 of two")
            self.assertEqual(out.get(2), ref2, f"{cards} cards: row 2 of two")
            e.close()
        d = self.engine(cards=2, draft=3, draft_fixed=True)   # (else hopeless drafts are not verified)
        self.assertEqual(run(d, self.P1, 32), fake_reference(self.P1, 32, draft=3), "2 cards: drafting vs --draft 3")
        self.assertGreater(d.last["drafts_offered"] or 0, 0)   # the tiny pack's MTP head accepts none (the reference: 0 / 96)

    def test_split_park_restore_save(self):
        sdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, sdir, ignore_errors=True)
        e = self.engine(cards=2, parallel=1, resident=1, session_dir=sdir)
        h = [list(self.P1), list(self.P2)]
        for turn in range(2):
            for c in range(2):
                r = run(e, h[c], 10)
                self.assertEqual(r, fake_reference(h[c], 10), f"turn {turn} conversation {c}")
                if turn:
                    self.assertGreater(e.last["reused"], 0)
                h[c] = h[c] + r + [7, 8, 9]
        e.close()
        self.assertRegex(self.log.read_text(), r"[1-9]\d* parked, [1-9]\d* restored")
        e2 = self.engine(cards=2, parallel=1, resident=1, session_dir=sdir)
        self.assertEqual(run(e2, h[0], 10), fake_reference(h[0], 10), "2 cards, after a restart")

    def test_cards_hold_what_the_plan_booked(self):
        # every card's allocation (the fake cards count it as the card build allocates: the weights, the scratch
        # carve, each MoE layer's activation buffers, the MQA workspace, the state, the logits window) stays within
        # what the plan booked for it - at bind, and after a long read and two answers
        long = [(i * 29 + 3) % 240 for i in range(900)]
        for cards in (2, 4):
            e = self.engine(cards=cards)
            self.assertEqual(run(e, long, 8), fake_reference(long, 8), f"{cards} cards: the long read")
            run(e, self.P2, 8)
            e.close()
            log = self.log.read_text()
            for c in range(cards):
                self.assertRegex(log, rf"card {c}: allocated [0-9.]+ MiB at bind of [0-9.]+ MiB booked \(must")
                self.assertRegex(log, rf"card {c}: allocated [0-9.]+ MiB of [0-9.]+ MiB booked \(must \+")
            self.assertNotIn("PAST THE PLAN", log)

    def fake_json(self, mode, cards, env_extra=None, **flags):
        args = [FAKE, "--pack", FAKE_PACK, "--devices", ",".join(str(c) for c in range(cards)), "--numa",
                ",".join(str(c // 2) for c in range(cards)), "--p2p", "0-1", "--parallel", "2", "--max-context", "4096",
                f"--{mode}"]
        for k, v in flags.items():
            args += [f"--{k.replace('_', '-')}", str(v)]
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS=str(cards), **(env_extra or {}))
        out = subprocess.run(args, capture_output=True, text=True, env=env, timeout=120)
        return json.loads(out.stdout) if out.stdout.strip() else None, out.stderr

    def test_expert_cache_sized_from_the_room(self):
        # the routed experts are a cache (QFN's --expert-cache auto): the plan books the dense weights, buffers and
        # state, and each card's slots are what it has left; cards sized to hold half their experts answer as the
        # all-on-card reference (the residency's lane computes the rest from host RAM, bit for bit), the slots
        # are named per card, the allocation stays within the booking; below the floor the host refuses by card
        spec, _ = self.fake_json("describe", 2)
        cache = {d["dev"]: d for d in spec["placement"]["devices"]}
        self.assertTrue(all(d["cache_slots"] > 0 and d["cache_min_slots"] > 0 for d in cache.values()))
        plan, _ = self.fake_json("plan", 2)
        margin = (1024 << 20) - plan["devices"][0]["have_bytes"]
        t = max(range(2), key=lambda c: plan["devices"][c]["need_bytes"])   # (the cards are one size: the fuller one)
        def kib(frac):
            exp = cache[t]["cache_slots"] * cache[t]["cache_slot_bytes"]
            return str((margin + plan["devices"][t]["need_bytes"] + cache[t]["cache_stream_bytes"] + int(exp * frac))
                       // 1024 + 1)   # (a short card books its stream stage first)
        _, err = self.fake_json("plan", 2, {"MODEL_HOST_TEST_FAKE_KIB": kib(0.5)})
        m = re.search(rf"card {t}: expert cache (\d+) of (\d+) slots", err)
        self.assertTrue(m, err)
        self.assertLess(int(m.group(1)), int(m.group(2)), err)
        self.assertGreaterEqual(int(m.group(1)), cache[t]["cache_min_slots"])
        ref = fake_reference(self.P1, 32)
        env_kib = kib(0.5)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        self.addCleanup(shutil.rmtree, self.log.parent, ignore_errors=True)
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": [0, 1], "numa": [0, 0],
               "p2p": [[0, 1]], "parallel": 2, "draft": 0, "max_context": 4096}
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_KIB=env_kib)
        h = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(h.close)
        self.assertEqual(run(h, self.P1, 32), ref, "half the experts cached: greedy")
        long = [(i * 29 + 3) % 240 for i in range(300)]
        self.assertEqual(run(h, long, 8), fake_reference(long, 8), "half cached: a read past the stream width")
        h.close()
        log = self.log.read_text()
        m = re.search(rf"card {t}: expert cache (\d+) of (\d+) slots", log)
        self.assertTrue(m and int(m.group(1)) < int(m.group(2)), log)   # (the residency ran: the card short of some)
        self.assertNotIn("PAST THE PLAN", log)
        _, err = self.fake_json("plan", 2, {"MODEL_HOST_TEST_FAKE_KIB": kib(0.02)})
        self.assertRegex(err, r"card \d holds \d+ expert slots past its need, its floor is \d+")

    def test_stream_stage_only_on_a_short_card(self):
        # a card that holds every one of its experts books no stream stage (the read's misses' stage + its pinned
        # ring): its expert booking is its slots alone; a card short of its experts books the stage beside them
        spec, _ = self.fake_json("describe", 2)
        cache = {d["dev"]: d for d in spec["placement"]["devices"]}
        self.assertTrue(all(d["cache_stream_bytes"] > 0 for d in cache.values()))
        plan, err = self.fake_json("plan", 2)
        for i, d in enumerate(plan["devices"]):
            c = cache[i]
            self.assertEqual(d["expert_vram_bytes"], c["cache_slots"] * c["cache_slot_bytes"], err)
            self.assertRegex(err, rf"card {i}: expert cache .*every expert on the card")
        margin = (1024 << 20) - plan["devices"][0]["have_bytes"]
        t = max(range(2), key=lambda c: plan["devices"][c]["need_bytes"])
        exp = cache[t]["cache_slots"] * cache[t]["cache_slot_bytes"]
        kib = str((margin + plan["devices"][t]["need_bytes"] + cache[t]["cache_stream_bytes"] + exp // 2) // 1024 + 1)
        plan, err = self.fake_json("plan", 2, {"MODEL_HOST_TEST_FAKE_KIB": kib})
        m = re.search(rf"card {t}: expert cache (\d+) of (\d+) slots .*a stream stage of [\d.]+ GiB \((\d+) wide\)", err)
        self.assertTrue(m, err)
        # the stage only as wide as the card's shortfall (at least 8, at most the family's width)
        c = cache[t]
        w = int(m.group(3))
        self.assertTrue(8 <= w <= c["cache_stream_width"], err)
        turn = w * c["cache_stream_expert_bytes"]
        stage = c["cache_stream_fixed_bytes"] + c["cache_stream_turns"] * (turn + (-turn) % (2 << 20 if turn >= 1 << 20 else 512))
        self.assertLessEqual(stage, c["cache_stream_bytes"])
        booked = plan["devices"][t]["expert_vram_bytes"]
        slots = int(m.group(1)) * c["cache_slot_bytes"]
        self.assertGreaterEqual(booked, slots + stage, err)
        self.assertLess(booked, slots + stage + c["cache_slot_bytes"], err)

    def test_book_as_used_the_cache_gives_way(self):
        # book as used (QFN's give-way): the conversations start at --cells and grow; cards sized to hold every
        # expert beside the state at load (not at the full context) start with every expert in VRAM, the plan
        # names how many give way at the full context (checked against the floor there), and a read that grows
        # a conversation makes the cache give way - the answer the all-on-card reference's, within the booking
        flags = {"max_context": 1024, "cells": 64}
        def lines(kib):
            _, err = self.fake_json("plan", 2, {"MODEL_HOST_TEST_FAKE_KIB": str(kib)}, **flags)
            return err
        plan, _ = self.fake_json("plan", 2, **flags)
        lo, hi = plan["devices"][1]["need_bytes"] // 1024 - 2048, plan["devices"][1]["need_bytes"] // 1024 + 4096
        margin_kib = ((1024 << 20) - plan["devices"][0]["have_bytes"]) // 1024
        lo, hi = lo + margin_kib, hi + margin_kib
        full = re.compile(r"card 1: expert cache (\d+) of \1 slots at load")
        self.assertTrue(full.search(lines(hi)), lines(hi))
        while hi - lo > 1:   # the least room where card 1 holds every expert at load
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if full.search(lines(mid)) else (mid, hi)
        err = lines(hi)
        m = re.search(r"card 1: expert cache (\d+) of \1 slots at load.*at the full context (\d+) give way \((\d+) left\)",
                      err)
        self.assertTrue(m, err)
        self.assertGreater(int(m.group(2)), 0)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        self.addCleanup(shutil.rmtree, self.log.parent, ignore_errors=True)
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": [0, 1], "numa": [0, 0],
               "p2p": [[0, 1]], "parallel": 2, "draft": 0, **flags}
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_KIB=str(hi))
        h = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(h.close)
        long = [(i * 31 + 5) % 240 for i in range(900)]
        self.assertEqual(run(h, long, 8), fake_reference(long, 8), "a read that grows the state past the load's")
        self.assertEqual(run(h, self.P1, 16), fake_reference(self.P1, 16), "a second conversation beside it")
        h.close()
        log = self.log.read_text()
        self.assertRegex(log, r"card 1: mem\.give owner=expert cache bytes=\d+ \([\d.]+ MiB\) for_conv=\d+")
        self.assertNotIn("PAST THE PLAN", log)
        # the room back: one conversation kept (the grown one dropped for the next), the quiet point takes it back
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        self.addCleanup(shutil.rmtree, self.log.parent, ignore_errors=True)
        h = model_host.ModelHostEngine(dict(cfg, keep=1), stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(h.close)
        self.assertEqual(run(h, long, 8), fake_reference(long, 8))
        self.assertEqual(run(h, self.P1, 16), fake_reference(self.P1, 16))
        time.sleep(1.0)
        self.assertEqual(run(h, self.P2, 16), fake_reference(self.P2, 16), "after the cache took the room back")
        h.close()
        log = self.log.read_text()
        self.assertRegex(log, r"card 1: mem\.take_back owner=expert cache bytes=\d+ \([\d.]+ MiB\) for_conv=none", log)
        self.assertNotIn("PAST THE PLAN", log)

    def test_more_residents_than_rows_park_on_a_full_card(self):
        # F5: --resident keeps more idle conversations on the cards than the plan's rows book; on cards sized to
        # the plan a new conversation's state does not fit beside them - the idle ones park (least recent first)
        # and the request answers, as the all-room reference
        flags = {"max_context": 1024}
        plan, _ = self.fake_json("plan", 2, **flags)
        margin = (1024 << 20) - plan["devices"][0]["have_bytes"]
        kib = max(margin + d["need_bytes"] + d["expert_vram_bytes"] for d in plan["devices"]) // 1024 + 1
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        self.addCleanup(shutil.rmtree, self.log.parent, ignore_errors=True)
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": [0, 1], "numa": [0, 0],
               "p2p": [[0, 1]], "parallel": 2, "draft": 0, "resident": 12, "keep": 32, **flags}
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_KIB=str(kib))
        h = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(h.close)
        for i in range(10):
            p = [(i * 17 + j * 5 + 1) % 240 for j in range(40)]
            self.assertEqual(run(h, p, 6), fake_reference(p, 6), f"conversation {i}")
        h.close()
        log = self.log.read_text()
        m = re.search(r"(\d+) parked on a full card", log)
        self.assertTrue(m and int(m.group(1)) > 0, log)
        self.assertNotIn("PAST THE PLAN", log)

    def test_a_new_chat_over_a_shared_opening_answers_as_a_fresh_read(self):
        # the root holds the recurrent layers' state at its own length
        T = 201
        sys_ = [T, 1] + [(i * 29 + 3) % 200 for i in range(100)]
        a, b = (sys_ + [T, 2] + [(i * k + 7) % 200 for i in range(30)] + [T, 3] for k in (13, 17))
        for kw in ({}, {"kv_window": 48, "cells": 16, "chunk": 16}):
            with self.subTest(**kw):
                kw = {"prompt_cache_root": 32, **kw}
                fresh, both = self.chats([b], T, **kw), self.chats([a, b], T, **kw)
                self.assertEqual(fresh[0][1], 0)
                self.assertEqual(both[1], (fresh[0][0], len(sys_)))

    def chats(self, prompts, root_token, **kw):
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": [0], "parallel": 2,
               "draft": 0, "max_context": 2048, **kw}
        log_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, log_dir, ignore_errors=True)
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(log_dir / "host.log"),
                                       root_token=root_token,
                                       env=dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="1"))
        try:
            return [(run(e, p, 24), e.last["reused"]) for p in prompts]
        finally:
            e.close()

    def test_window_regenerate_and_edit_after_a_slide(self):
        # F1: a reply longer than half the window slides it past the reply-start checkpoint; a regenerate (the
        # same prompt) and an edited reply roll back below the slide - the window comes back from the host tier
        # (Store::unslide) and both answer as a fresh read of the same prompt, reusing what they can
        # (the edit's read resumes at the checkpoint in the window's 10-token chunks: the reference is the same
        # turns with every cell in VRAM and the same chunks - a fresh read cuts its GDP chunks elsewhere, and the
        # tiny model's chunked scan rounds differently at other cuts)
        out = {}
        for name, kw in (("window", {"kv_window": 24, "cells": 8}), ("vram", {"chunk": 10})):
            e = self.engine(cards=2, parallel=1, **kw)
            r = run(e, self.P1, 30)
            self.assertEqual(r, fake_reference(self.P1, 30))
            self.assertEqual(run(e, self.P1, 6), fake_reference(self.P1, 6), f"{name}: regenerate after the slide")
            self.assertGreater(e.last["reused"], 0)
            edited = self.P1 + [(r[0] + 1) % 240] + r[1:] + [7, 8]
            out[name] = run(e, edited, 6)
            self.assertGreater(e.last["reused"], 0, f"{name}: the edit reuses the checkpoint")
            e.close()
        self.assertEqual(out["window"], out["vram"], "an edited reply after the slide")

    def test_kv_window(self):
        # the K/V window (--kv-window, QFN's --kv-resident): 24 cells on the cards, the rest in the host tier - the
        # read chunks shrink to the window's half, the window slides while the prompt and the answer run, and the
        # stream is the reference's; drafting and a park / restore across the slide too
        ref1 = fake_reference(self.P1, 32)
        e = self.engine(cards=2, kv_window=24, cells=8)
        self.assertEqual(run(e, self.P1, 32), ref1, "2 cards, window 24: greedy")
        log = self.log.read_text()
        self.assertIn("K/V window: 24 of", log)
        self.assertIn("a read chunk stays within the K/V window's half", log)
        e.close()
        d = self.engine(cards=2, kv_window=24, cells=8, draft=3)
        self.assertEqual(run(d, self.P1, 32), fake_reference(self.P1, 32, draft=3), "window 24: drafting")
        d.close()
        p = self.engine(cards=2, kv_window=24, cells=8, parallel=1, resident=1)
        h = [list(self.P1), list(self.P2)]
        for turn in range(2):
            for c in range(2):
                r = run(p, h[c], 10)
                self.assertEqual(r, fake_reference(h[c], 10), f"window 24: turn {turn} conversation {c}")
                h[c] = h[c] + r + [7, 8, 9]
        p.close()
        self.assertRegex(self.log.read_text(), r"[1-9]\d* parked, [1-9]\d* restored")

    def test_rocm_pinned_host_tier_past_ttm_refuses(self):
        # F11: on a ROCm seat the windowed conversations' host tier is DMA-pinned (hipHostMalloc), at most TTM's
        # pages_limit: a plan past it refuses by name before any load; the same plan without the limit loads
        cfg = dict(cards=2, kv_window=24, cells=8, max_context=262144)
        os.environ["MODEL_HOST_TEST_FAKE_TTM_MIB"] = "1"
        try:
            with self.assertRaises(RuntimeError) as cm:
                self.engine(**cfg)
        finally:
            del os.environ["MODEL_HOST_TEST_FAKE_TTM_MIB"]
        msg = str(cm.exception)
        self.assertIn("the cards do not hold the model", msg)
        self.assertIn("pinned host memory", msg)
        self.assertIn("TTM pages_limit", msg)
        e = self.engine(**cfg)
        self.assertEqual(len(run(e, self.P1, 4)), 4)

    def test_small_card_refuses(self):
        with self.assertRaises(RuntimeError) as cm:
            self.engine(cards=2, mib=40)
        msg = str(cm.exception)
        self.assertIn("the cards do not hold the model", msg)
        self.assertRegex(msg, r"card [01] needs")
        self.assertIn("SHORT", self.log.read_text())

    def test_an_invisible_card_is_named_not_short(self):
        # a card this process cannot see (the config's "devices" names it, the machine has no such card - or
        # CUDA_VISIBLE_DEVICES, which the server's child_env writes from the config's "gpu", hides it): the host
        # says it is not visible, names the number and the setting, and stops - never "0.00 GiB room - SHORT".
        # The visibility settings are held out for the whole test: a box's ambient CUDA_VISIBLE_DEVICES="" (or
        # HIP's - a container that names no card) would otherwise be the setting named for the "no such card"
        # case below, which asks that neither is set, so the test pins them rather than inherit them.
        held = {k: os.environ.pop(k) for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") if k in os.environ}
        try:
            with self.assertRaises(RuntimeError) as cm:
                self.engine(cards=2, devices=[0, 2])
            msg = str(cm.exception)
            self.assertIn("the model host refused to load", msg)
            self.assertIn("card 2 is not visible", msg)
            self.assertIn("the machine has no such card", msg)
            self.assertNotIn("SHORT", self.log.read_text())
            # the setting that hides it, named: CUDA_VISIBLE_DEVICES=0,1 (the server's own writing from "gpu")
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
            try:
                with self.assertRaises(RuntimeError) as cm:
                    self.engine(cards=2, devices=[0, 2])
                msg = str(cm.exception)
                self.assertIn("card 2 is not visible", msg)
                self.assertIn("CUDA_VISIBLE_DEVICES=0,1", msg)
            finally:
                del os.environ["CUDA_VISIBLE_DEVICES"]
            # --plan says the same on its stderr and exits 1: no answer about a card that is not there, so no
            # verdict on stdout - and never the SHORT lines
            env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_MIB="1024")
            for pack in (FAKE_PACK, os.environ.get("MODEL_HOST_TEST_GLM_PACK")):
                if not pack:
                    continue
                args = [FAKE, "--pack", pack, "--devices", "0,2", "--numa", "0,0", "--p2p", "0-1", "--parallel", "2",
                        "--max-context", "4096", "--plan", "--json"]
                out = subprocess.run(args, capture_output=True, text=True, env=env, timeout=120)
                self.assertEqual((out.returncode, out.stdout), (1, ""), out.stderr)
                self.assertEqual(out.stderr, "saguaro-model: card 2 is not visible to this process: the machine has no "
                                             "such card\n")
        finally:
            os.environ.update(held)

    def test_plan_from_a_settings_file(self):
        # PLAN-model-host-plan-141: `--plan --settings-file <config> --json` - the check saguaro.py's
        # plan_verdict runs on the config the setup just wrote (a model host's config: the host's flags are
        # the config's top-level keys, not an args list).  The verdict is the JSON on stdout and --plan exits
        # 0 - its old contract, which the plan never asked to change (review F1 resolution b): the exit code
        # is not the verdict's.  Nothing loads - the device facts are
        # driver queries.  Three verdicts on the tiny pack and the fake cards: it fits; the cards do not
        # hold the model; and the context is too large for the pinned host memory - D-041's over-allocation
        # (every card holds what it must, the context's full depth in host RAM is short): the verdict warns,
        # it never refuses (D-020/D-041).
        def plan_cfg(**over):
            cfg = {"engine": "model-host", "exe": FAKE, "family": "nemochonk",
                   "model_name": "NemoChonk Nano", "pack": FAKE_PACK, "tokenizer": "gguf",
                   "parallel": 2, "max_context": 4096, "devices": [0, 1], "numa": [0, 0],
                   "p2p": [[0, 1]], "installer": {"family": "mistral5"}}
            cfg.update(over)
            root = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, root, ignore_errors=True)
            p = root / "cfg.json"
            p.write_text(json.dumps(cfg))
            return p

        def run_plan(cfg: Path, env_extra=None):
            env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_MIB="1024")
            env.update(env_extra or {})
            out = subprocess.run([FAKE, "--settings-file", str(cfg), "--plan", "--json"],
                                 capture_output=True, text=True, env=env, timeout=120)
            return (json.loads(out.stdout) if out.stdout.strip() else None), out.returncode, out.stderr

        # (1) fits: the config's keys are the host's flags - the verdict's guarantee is the config's pair,
        #     rc 0, every card ok.  The server's and the setup's keys (engine, exe, model_name, tokenizer,
        #     installer) are not the host's and are left to their consumers.
        v, rc, err = run_plan(plan_cfg())
        self.assertEqual(rc, 0, err)
        self.assertTrue(v["valid"], err)
        self.assertEqual(v["guarantee"], {"conversations": 2, "context": 4096})
        self.assertTrue(all(d["ok"] for d in v["devices"]), err)
        # (2) does not fit: the same config on 40 MiB cards - the weights alone are past a card, so the
        #     cards' lines are the short ones and the verdict is NOT the over-allocation-only shape (a card
        #     that cannot hold its weights still stops - D-041's other half).  --plan still exits 0 (the
        #     verdict, not the code, says it does not fit - review F1 resolution b).
        v, rc, err = run_plan(plan_cfg(), env_extra={"MODEL_HOST_TEST_FAKE_MIB": "40"})
        self.assertEqual(rc, 0, err)
        self.assertFalse(v["valid"], err)
        self.assertFalse(all(d["ok"] for d in v["devices"]), err)
        self.assertGreater(v["shortfall_bytes"], 0)
        self.assertTrue(v["largest_term"].startswith("device"), err)
        # (3) context too large: the windowed K/V's whole depth in pinned host RAM (a ROCm seat's TTM
        #     pages_limit less its margin) - every card holds what it must and the host line is short:
        #     overallocated with the devices all ok (plan_only_overallocated's shape - the setup's "keep"
        #     and the load's warn-and-go), the suggestions the planner's own.  --plan still exits 0 (the
        #     over-allocation warns and the load goes on - D-020/D-041; review F1 resolution b).
        cfg = plan_cfg(max_context=2097152, kv_window=24)
        v, rc, err = run_plan(cfg, env_extra={"MODEL_HOST_TEST_FAKE_TTM_MIB": "3072"})
        self.assertEqual(rc, 0, err)
        self.assertFalse(v["valid"], err)
        self.assertTrue(v.get("overallocated"), err)
        self.assertTrue(all(d["ok"] for d in v["devices"]), err)
        self.assertTrue(any(s["where"] == "host" and s["bytes"] > 0 for s in v.get("short_by", [])), err)
        self.assertGreater(v["pinned"]["need_bytes"], v["pinned"]["have_bytes"], err)
        self.assertGreater(v["suggestions"]["max_context"], 0, err)
        self.assertLess(v["suggestions"]["max_context"], 2097152, err)


# ---- Glimmer TINY over several (host-seat) cards on the CPU build: MODEL_HOST_TEST_GLM_BIN = the CPU saguaro-model,
# MODEL_HOST_TEST_GLM_PACK = the tiny pack.  The layer split and exec's TP2 x 2 answer as one card does.
GLM_BIN = os.environ.get("MODEL_HOST_TEST_GLM_BIN")
GLM_PACK = os.environ.get("MODEL_HOST_TEST_GLM_PACK")


@unittest.skipUnless(GLM_BIN and GLM_PACK and Path(GLM_BIN).exists(), "no CPU Glimmer run asked (MODEL_HOST_TEST_GLM_*)")
class HostGlimmerCardsTest(unittest.TestCase):
    P = [(i * 37 + 11) % 200 for i in range(40)]

    def answer(self, **kw):
        cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": GLM_PACK, "parallel": 2, "draft": 0,
               "max_context": 2048, **kw}
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        log = root / "host.log"
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(log))
        try:
            return run(e, self.P, 24), log.read_text()
        finally:
            e.close()

    def test_split_and_tp_equal_one_card(self):
        one, _ = self.answer(devices=[0])
        split, log = self.answer(devices=[0, 1], layout="layer-split")
        self.assertEqual(split, one, "layer split over two")
        self.assertIn("layer-split", log)
        tp, log = self.answer(devices=[0, 1, 2, 3], numa=[0, 0, 1, 1], p2p=[[0, 1], [2, 3]])
        self.assertEqual(tp, one, "exec's TP2 x 2 over four")
        self.assertIn("tp-stages", log)

    def test_growth_and_window_equal_one_card(self):
        # kv_global is block-major (a run a (layer, side)): the store grows it run by run - a conversation that
        # outgrows its first cells mid-read answers as one that never grew (it did not, before the runs), and
        # the K/V window slides it into the host tier the same way, on one card and on exec's TP2 x 2
        one, _ = self.answer(devices=[0])
        grown, _ = self.answer(devices=[0], cells=16, chunk=8)
        self.assertEqual(grown, one, "grown from 16 cells in 8-token chunks")
        win, log = self.answer(devices=[0], cells=16, kv_window=32)
        self.assertEqual(win, one, "window 32")
        self.assertIn("K/V window: 32 of ", log)
        tp, _ = self.answer(devices=[0, 1, 2, 3], numa=[0, 0, 1, 1], p2p=[[0, 1], [2, 3]], cells=16, kv_window=32)
        self.assertEqual(tp, one, "TP2 x 2, window 32")

    def test_window_regenerate_after_a_slide(self):
        # F1 on Glimmer's block-major kv_global: a 40-token reply past half a 32-cell window, then the same prompt
        # again - the window comes back over the checkpoint run by run and the answer is the first one's
        for devs in ([0], [0, 1, 2, 3]):
            extra = {"numa": [0, 0, 1, 1], "p2p": [[0, 1], [2, 3]]} if len(devs) == 4 else {}
            cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": GLM_PACK, "parallel": 1, "draft": 0,
                    "max_context": 2048, "devices": devs, "cells": 16, "kv_window": 32, **extra}
            log_dir = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, log_dir, ignore_errors=True)
            e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(log_dir / "host.log"))
            try:
                first = run(e, self.P, 40)
                again = run(e, self.P, 40)
                self.assertGreater(e.last["reused"], 0)
            finally:
                e.close()
            self.assertEqual(again, first, f"{devs}: the regenerate after the slide")



# ---- Glimmer served through the model host as a config names it (CPU saguaro-model, the tiny pack): the drafter as
# the config's second file ("mtp_pack" -> --mtp, as NemoChonk's MTP GGUF), and the server's start on that config -
# the family's own sampling defaults (its generation_config), the host's line, an answer.
@unittest.skipUnless(GLM_BIN and GLM_PACK and Path(GLM_BIN).exists(), "no CPU Glimmer run asked (MODEL_HOST_TEST_GLM_*)")
class HostGlimmerConfigTest(unittest.TestCase):
    P = [(i * 37 + 11) % 200 for i in range(40)]

    def alone(self) -> Path:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        shutil.copy(GLM_PACK, d / "tiny-glimmer.gguf")     # (no dflash-* beside it: only the config names one)
        return d / "tiny-glimmer.gguf"

    def test_the_drafter_as_the_second_file(self):
        pack = self.alone()
        drafter = str(Path(GLM_PACK).with_name("tiny-dflash.gguf"))
        got = {}
        for name, extra in (("alone", {}), ("named", {"mtp_pack": drafter})):
            cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": str(pack), "family": "glimmer", "parallel": 1,
                    "draft": 2, "max_context": 2048, **extra}
            log_dir = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, log_dir, ignore_errors=True)
            e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(log_dir / "host.log"))
            try:
                got[name] = (e.info.get("draft"), run(e, self.P, 16), e.last.get("drafts_accepted") or 0)
            finally:
                e.close()
        self.assertEqual(got["alone"][0], 0, "the pack alone carries no drafter")
        self.assertEqual(got["named"][0], 2, "the config's second file is the drafter")
        self.assertEqual(got["named"][1], got["alone"][1], "drafting answers as the plain decode does")

    def test_a_new_chat_over_a_shared_opening_answers_as_a_fresh_read(self):
        # the root holds the window layers' rings (and the drafter's) beside the global K/V
        T = 201
        sys_ = [T, 1] + [(i * 29 + 3) % 200 for i in range(100)]
        a, b = (sys_ + [T, 2] + [(i * k + 7) % 200 for i in range(30)] + [T, 3] for k in (13, 17))
        for kw in ({}, {"kv_window": 48, "cells": 16, "chunk": 16}, {"draft": 2}):
            with self.subTest(**kw):
                kw = {"prompt_cache_root": 32, **kw}
                fresh, both = self.chats([b], T, **kw), self.chats([a, b], T, **kw)
                self.assertEqual(fresh[0][1], 0)
                self.assertEqual(both[1], (fresh[0][0], len(sys_)))

    def chats(self, prompts, root_token, **kw):
        cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": GLM_PACK, "family": "glimmer", "parallel": 2,
               "draft": 0, "max_context": 2048, **kw}
        log_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, log_dir, ignore_errors=True)
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(log_dir / "host.log"),
                                       root_token=root_token)
        try:
            return [(run(e, p, 24), e.last["reused"]) for p in prompts]
        finally:
            e.close()

    def test_a_stray_mtp_file_is_not_the_drafter(self):
        # (review NIT) the host's mtp-<pack name> fallback is NemoChonk's rule; Glimmer finds its drafter by its
        # own dflash-* name, so an mtp-<name> beside a Glimmer pack is never handed to it
        pack = self.alone()
        shutil.copy(Path(GLM_PACK).with_name("tiny-dflash.gguf"), pack.with_name("mtp-" + pack.name))
        cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": str(pack), "family": "glimmer", "parallel": 1,
               "draft": 2, "max_context": 2048}
        log_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, log_dir, ignore_errors=True)
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(log_dir / "host.log"))
        try:
            self.assertEqual(e.info.get("draft"), 0, "a stray mtp-<name> is not Glimmer's drafter")
        finally:
            e.close()

    def test_the_setup_s_host_config_loads(self):
        # (review F6) the config the setup writes (tools/glimmer/setup.py host_config) for the tiny pack + its
        # drafter: the host plans it, loads it with the drafter as its second file, and answers
        from tools.glimmer import setup as GL
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        shutil.copy(GLM_PACK, d / "tiny-glimmer.gguf")
        shutil.copy(Path(GLM_PACK).with_name("tiny-dflash.gguf"), d / "tiny-dflash.gguf")
        cfg = GL.host_config(d, GLM_BIN, files={"model": "tiny-glimmer.gguf", "drafter": "tiny-dflash.gguf"},
                             parallel=1, max_context=2048)
        self.assertTrue(model_host.is_model_host(cfg))
        plan = subprocess.run([a for a in model_host.host_args(cfg) if a != "--serve"] + ["--plan"],
                              capture_output=True, text=True, timeout=300)
        # (--plan exits 0 - its old contract, which the plan never asked to change (review F1 resolution b):
        #  the verdict is the JSON on stdout, the format the setup's check reads.  On the CPU build the host
        #  seat knows no card's memory (mem_info says 0), so the per-card lines are invalid by construction -
        #  the verdict is still the JSON the check reads, and the note says why.  The device build the setup
        #  runs answers the config's real verdict.)
        verdict = json.loads(plan.stdout)
        self.assertFalse(verdict["valid"], plan.stderr[-2000:])
        self.assertEqual(plan.returncode, 0, plan.stderr[-2000:])
        self.assertIn("knows no card's memory", plan.stderr)
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(d / "host.log"))
        try:
            self.assertEqual(e.info.get("family"), "glimmer", e.info)
            self.assertGreater(e.info.get("draft") or 0, 0, "the setup's second file is the drafter")
            self.assertEqual(len(run(e, self.P, 8)), 8)
        finally:
            e.close()

    @unittest.skipUnless(HAVE_SERVER, "this Python has no jinja2")
    def test_the_server_on_a_glimmer_config(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": GLM_PACK, "family": "glimmer", "parallel": 1,
               "draft": 0, "max_context": 2048, "tokenizer": "bytes", "model_name": "glimmer-tiny",
               "log": str(d / "engine.log")}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0"), cwd=str(ROOT))
            try:
                health = {}
                end = time.time() + 120
                while time.time() < end and health.get("status") not in ("ok", "failed"):
                    try:
                        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                        c.request("GET", "/health")
                        health = json.loads(c.getresponse().read() or b"{}")
                    except (OSError, ValueError):
                        pass
                    time.sleep(0.3)
                self.assertEqual(health.get("status"), "ok", (d / "server.log").read_text()[-3000:])
                self.assertEqual({k: health["defaults"].get(k) for k in ("temperature", "top_p", "top_k")},
                                 {"temperature": 1.0, "top_p": 0.95, "top_k": 64}, "Glimmer's generation_config")
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
                body = {"model": "glimmer-tiny", "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 12, "temperature": 0}
                c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                self.assertEqual(r.status, 200)
                self.assertGreater(json.loads(r.read())["usage"]["completion_tokens"], 0)
            finally:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
        log = (d / "server.log").read_text()
        self.assertIn("model host: glimmer", log)
        self.assertIn("sampling defaults from the model: temperature=1.0", log)

if __name__ == "__main__":
    unittest.main()
