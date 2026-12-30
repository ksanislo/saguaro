#!/usr/bin/env python3
"""tools/gate/test_families.py - PLAN-gate-families-145 item 4: the families step's tests, against the TOY
ENGINE - serve/server.py --engine mock (the scripted engine: no card, no model, no GPU; MockEngine replays a
scripted answer) - and fake HTTP servers for the shapes the mock cannot make (a hanging request, an occupied
port).  Every PASS rule has its failing case, and the whole's PASS where it should pass:

  * the plan's numbers pinned: the 24K prompt bound, the 6 minutes a model, the four scenarios, small_ram's
    clock (chat-beside reuses its C_TURN1_S / C_PAUSE_S - turn 1 goes 2 s into the read, the test proves it);
  * the host-default constants read from the tree's own files (Ling True since 1.4.4, the others False, qfn
    carries no constant - never host-default, only nameable);
  * the selection: a host-default family's models are selected, --families adds theirs, a family named with
    --families that no installed model of it was found is skipped BY NAME;
  * answered: an empty answer FAILs the scenarios that meet it (the mock scripted to answer nothing);
  * cached: a save line with no restore line FAILs the restart (the turn re-read from 0 - the 12-28/29
    fault's shape); a save line with a restore line PASSes it with its note; an engine that saves nothing gets
    its NOTE and the answered rule judges; the restart's follow-up carries turn 1's history;
  * no error line: a stop line in the engine log FAILs the scenario that meets it;
  * no hang: a hanging request FAILs on its own timeout; a deadline over FAILs every scenario without starting
    one (the plan's 6 minutes a model);
  * the port (item 3): a port already answering /health is a FAIL naming it - the server on it is neither
    stopped nor used; the config on disk is never touched (the scenarios run derived copies).

The toy runs are the tool's own run_families with its launcher pointed at the mock (mock_server_cmd); the
wrapper launchers add a line to the engine's log (the save / restore / stop lines' shapes).  The test's
folders are removed however the test ends (the 12-28 rule).

    /opt/llm/saguaro/.venv/bin/python tools/gate/test_families.py    (or python3; the toy runs need the tree)
"""
from __future__ import annotations

import http.server
import json
import os
import pathlib
import shutil
import socket
import sys
import threading
import time
import unittest
import urllib.request
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(ROOT / "tools"), str(HERE), str(ROOT / "tools" / "qwen4")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# (the tree's root carries a families/ package: this test's tool - tools/gate/families.py - must win, and the
#  loop above skips HERE when it is already sys.path[0] (the script's own folder), leaving ROOT ahead of it)
sys.path.insert(0, str(HERE))
import families as FA  # noqa: E402
import small_ram as SR  # noqa: E402


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Folder(unittest.TestCase):
    """A folder of its own under the tree's scratch/ (never /tmp), removed however the test ends (the 12-28
    rule)."""

    def setUp(self):
        self.d = ROOT / "scratch" / f"families-tests-{os.getpid()}-{id(self)}"
        if self.d.exists():
            shutil.rmtree(self.d)
        self.d.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        # (the toy engine's byte tokenizer counts bytes as tokens: a 24K-token read would overflow the mock's
        #  32768-cell context - the verdicts do not need the size)
        patch = mock.patch.object(FA, "LONG_PROMPT_TOKENS", 2000)
        patch.start()
        self.addCleanup(patch.stop)
        # (small_ram's clock at its own numbers is pinned in test_small_ram; the runs here do not pay it -
        #  chat-beside's reuse of it is proven below by the patched turn-1 time)
        for name, value in (("C_TURN1_S", 0.2), ("C_PAUSE_S", 0.1)):
            patch = mock.patch.object(SR, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        # (the restart's waits at the test's pace: the save line's room and the restore evidence's poll)
        for name, value in (("SAVE_WAIT_S", 0.1), ("RESTORE_POLL_S", 0.5)):
            patch = mock.patch.object(FA, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def config(self, name: str = "toy.json", **over) -> pathlib.Path:
        cfg = {"model_name": "toy", "exe": "bin/saguaro-ling", "args": ["--model", "models/toy/toy.gguf"],
               "port": 0, "log": str(self.d / "server.log")}
        cfg.update(over)
        p = self.d / name
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def wrapper_launcher(self, line: str, tag: str):
        """The toy engine's start with one line added to its log (the save / restore / stop lines' shapes:
        small_ram's capped-start test's wrapper, its line the step's evidence)."""
        w = self.d / f"mock-with-{tag}.sh"
        w.write_text("#!/bin/sh\necho '%s'\nexec \"$@\"\n" % line, encoding="utf-8")
        w.chmod(0o755)

        def launcher(root, python, cfg_path, port):
            return ["sh", str(w), python, str(pathlib.Path(root) / "serve" / "server.py"),
                    "--engine", "mock", "--config", str(cfg_path), "--port", str(port), "--host", "127.0.0.1"]

        return launcher

    def run_toy(self, cfg: pathlib.Path, **kw) -> dict:
        kw.setdefault("deadline_s", 300)
        kw.setdefault("wait_s", 120)
        kw.setdefault("launcher", SR.mock_server_cmd)
        kw.setdefault("work", self.d / f"work-{free_port()}")
        return FA.run_families(cfg, ROOT, kw.pop("port", free_port()), out_dir=self.d / "out",
                               python=sys.executable, **kw)


# -------------------------------------------------------------------------------- the plan's numbers
class PlanNumbers(unittest.TestCase):
    def test_the_plan_s_numbers_and_scenarios(self):
        self.assertEqual(FA.MIN_PROMPT_TOKENS, 24000)                 # (the plan: a 24K-token first question)
        self.assertGreaterEqual(FA.LONG_PROMPT_TOKENS, FA.MIN_PROMPT_TOKENS)
        self.assertEqual(FA.DEADLINE_S, 360)                          # (the plan: at most 6 minutes a model)
        self.assertEqual(FA.SCENARIOS, ("shorts", "first-long", "chat-beside", "restart"))
        self.assertEqual((SR.C_TURN1_S, SR.C_PAUSE_S), (2.0, 3.0))    # (the clock chat-beside reuses)


# -------------------------------------------------------------------------------- the host-default constants
class HostDefaults(unittest.TestCase):
    def test_the_tree_s_own_constants(self):
        self.assertIs(FA.host_default_of("ling", ROOT), True)          # (1.4.4: the one constant that flipped)
        for fam in ("deepseek", "glm", "hy4", "minimax", "ik2"):
            self.assertIs(FA.host_default_of(fam, ROOT), False, fam)
        self.assertIsNone(FA.host_default_of("qfn", ROOT))             # (serve/qfn_host.py: SWITCH, no constant)
        self.assertIsNone(FA.host_default_of("no-such-family", ROOT))
        # (a tree without the module: None, never a crash)
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            self.assertIsNone(FA.host_default_of("ling", t))


# -------------------------------------------------------------------------------- the selection
class Selection(unittest.TestCase):
    def setUp(self):
        self.d = pathlib.Path(ROOT / "scratch" / f"families-sel-{os.getpid()}-{id(self)}")
        if self.d.exists():
            shutil.rmtree(self.d)
        self.d.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        # (the family constants are read from the install's own tree - a checkout carries serve/families/ -
        #  so the test's folder is a checkout's stand-in: its own constants, its own configs)
        (self.d / "serve" / "families").mkdir(parents=True)
        (self.d / "serve" / "families" / "ling.py").write_text("DEFAULT_HOST = True\n", encoding="utf-8")
        (self.d / "serve" / "families" / "glm.py").write_text("DEFAULT_HOST = False\n", encoding="utf-8")
        (self.d / "serve" / "families" / "ik2.py").write_text("HOST_DEFAULT = False\n", encoding="utf-8")

    def install(self, name: str, exe: str):
        p = self.d / name
        p.write_text(json.dumps({"exe": exe, "args": ["--model", f"models/{exe.split('-')[-1]}/m.gguf"]}),
                     encoding="utf-8")
        return p

    def test_the_host_default_family_is_selected_and_the_others_are_not(self):
        self.install("saguaro-ling.json", "bin/saguaro-ling")
        self.install("saguaro-glm.json", "bin/saguaro-glm")
        runs, skipped = FA.select_models(self.d)
        names = [r[0] for r in runs]
        self.assertIn("ling", names)                        # (the family's module: DEFAULT_HOST True; the name
        self.assertNotIn("glm", names)                      #  is the config's bare stem - CN.bare)
        self.assertEqual(skipped, [])
        self.assertEqual([r[3] for r in runs], ["ling"])    # (the family rides along)

    def test_the_families_flag_adds_their_models(self):
        self.install("saguaro-ling.json", "bin/saguaro-ling")
        self.install("saguaro-glm.json", "bin/saguaro-glm")
        self.install("saguaro-ik2.json", "bin/saguaro-ik2")
        runs, _ = FA.select_models(self.d, families=["glm"])
        names = [r[0] for r in runs]
        self.assertEqual(sorted(names), ["glm", "ling"])
        runs, _ = FA.select_models(self.d, families=["glm", "ik2"])
        self.assertEqual(sorted(r[0] for r in runs), ["glm", "ik2", "ling"])

    def test_a_named_family_with_no_installed_model_is_skipped_by_name(self):
        self.install("saguaro-ling.json", "bin/saguaro-ling")
        runs, skipped = FA.select_models(self.d, families=["minimax"])
        self.assertEqual([r[0] for r in runs], ["ling"])    # (the host-default one runs regardless)
        self.assertEqual([n for n, _ in skipped], ["minimax"])
        self.assertIn("no installed model", skipped[0][1])


# -------------------------------------------------------------------------------- the evidence lines
class EvidenceLines(unittest.TestCase):
    def test_the_save_lines_are_the_engines_own(self):
        text = ("sess_event=turn_saved sess_tokens=123 sess_ms=45\n"
                "saguaro ds4 slots: wrote a conversation to /var/sessions/x.json (1.2 s)\n"
                "glm slots: fast save 123 positions, 0.5 s\n"
                "glm slots: fast save 123 positions to RAM\n")       # (the RAM move is not a disk save)
        lines = FA._save_lines(text)
        self.assertEqual(len(lines), 3, lines)

    def test_the_restore_lines_are_release_gate_s_own(self):
        text = ("ctx_source=disk sess_tokens=123\n"
                "sess_event=restored sess_tokens=123\n"
                "conversation cache: restored 123 tokens\n"
                "glm slots: fast take 123 positions, 0.4 s\n"
                "glm slots: fast take 123 positions from RAM\n")      # (the RAM move is not a restore)
        lines = FA._restore_lines(text)
        self.assertEqual(len(lines), 4, lines)


# -------------------------------------------------------------------------------- the cached rule
class CachedVerdict(unittest.TestCase):
    def test_a_restore_line_passes_with_its_note(self):
        ok, why, note = FA.cached_verdict("sess_event=turn_saved sess_tokens=12\n",
                                          ["sess_event=restored sess_tokens=12"])
        self.assertTrue(ok)
        self.assertIsNone(why)
        self.assertIn("took the conversation back", note)

    def test_a_save_without_a_restore_line_fails(self):
        """The 12-28/29 fault's shape: the conversation was saved, the restarted server took nothing back -
        the turn re-read the prompt from 0."""
        ok, why, note = FA.cached_verdict("sess_event=turn_saved sess_tokens=12\n", [])
        self.assertFalse(ok)
        self.assertIn("no restore line", why)
        self.assertIn("from 0", why)
        self.assertIsNone(note)

    def test_an_engine_that_saves_nothing_gets_its_note(self):
        """The toy engine (a config without a session folder): the rule cannot be proved there - the note says
        so and the answered rule judges."""
        ok, why, note = FA.cached_verdict("nothing about sessions here\n", [])
        self.assertTrue(ok)
        self.assertIsNone(why)
        self.assertIn("not provable", note)


# -------------------------------------------------------------------------------- the verdicts (item 2)
class Verdicts(Folder):
    def test_an_engine_that_ended_fails_the_scenario_that_meets_it(self):
        dead = mock.Mock()
        dead.alive.return_value = False
        with mock.patch.object(SR, "ask", return_value=SR.Answer(error="Connection refused")):
            r = FA.scenario_shorts(dead, 1, str(self.d / "no-such-log"))
        self.assertFalse(r["ok"])
        self.assertIn("engine ended", r["why"])

    def test_a_hanging_request_fails_on_its_own_timeout(self):
        """No hang: a server that answers /health but never the request - the scenario fails on the request's
        own timeout (SHORT_TIMEOUT moved to the test's pace), not on a wait nobody bounds."""
        served = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                served.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def do_POST(self):
                served.append(self.path)
                time.sleep(30)                       # (hangs: the request's timeout is the verdict)

            def log_message(self, *args):
                pass

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        httpd.daemon_threads = True
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        self.addCleanup(httpd.server_close)
        port = httpd.server_address[1]
        srv = mock.Mock()
        srv.alive.return_value = True
        with mock.patch.object(FA, "SHORT_TIMEOUT", 0.5):
            r = FA.scenario_shorts(srv, port, str(self.d / "no-such-log"))
        self.assertFalse(r["ok"])
        self.assertIn("request failed", r["why"])

    def test_the_restart_turn_carries_the_first_turn_s_history(self):
        """The chat goes ON: the follow-up rides turn 1's question and answer - the history the engine's
        cached tokens belong to."""
        asks = []

        def fake_ask(port, messages, **kw):
            asks.append(messages)
            return SR.Answer(text="ok", finish="stop", ttft_s=0.1, n_tokens=4)

        (self.d / "r1.out").write_text("sess_event=turn_saved sess_tokens=12\n", encoding="utf-8")
        (self.d / "r2.out").write_text("sess_event=restored sess_tokens=12\n", encoding="utf-8")
        srv = mock.Mock()
        srv.alive.return_value = True
        srv.stop = mock.Mock()
        srv2 = mock.Mock()
        srv2.alive.return_value = True
        srv2.log_path = self.d / "r2.out"

        def start_second():
            return srv2, True, "ready"

        with mock.patch.object(SR, "ask", fake_ask):
            r = FA.scenario_restart(srv, 1, str(self.d / "r1.out"), start_second)
        self.assertTrue(r["ok"], r["why"])
        self.assertEqual(len(asks), 2)
        self.assertEqual([m["role"] for m in asks[1]], ["user", "assistant", "user"])
        self.assertIn("took the conversation back", r["why"])


# -------------------------------------------------------------------------------- the whole step on the toy
class WholeStepOnTheToy(Folder):
    def test_the_whole_step_passes_and_the_cached_rule_says_what_it_cannot_prove(self):
        cfg = self.config()
        r = self.run_toy(cfg)
        self.assertTrue(r["ok"], r["scenarios"])
        self.assertEqual(sorted(r["scenarios"]), sorted(FA.SCENARIOS))
        for key in FA.SCENARIOS:
            self.assertTrue(r["scenarios"][key]["ok"], (key, r["scenarios"][key]["why"]))
        # (the toy writes no saved conversation: the cached rule's NOTE, and the answered rule judged)
        self.assertIn("not provable", r["scenarios"]["restart"]["why"])
        # (chat-beside reuses small_ram's clock: turn 1 went C_TURN1_S (patched to 0.2) into the read)
        self.assertGreaterEqual(r["scenarios"]["chat-beside"]["speeds"]["turn1"]["at_s"], 0.15)
        # (the speeds are written, not judged: they are recorded beside the verdicts)
        self.assertIsNotNone(r["scenarios"]["shorts"]["speeds"]["short1"]["ttft_s"])
        self.assertIsNotNone(r["scenarios"]["first-long"]["speeds"]["prompt_chars"])

    def test_an_empty_answer_fails_the_step(self):
        """The mock scripted to answer nothing (the plan's answered rule's failing case): every scenario that
        asks FAILs on the empty answer."""
        cfg = self.config()

        def launcher(root, python, cfg_path, port):
            return [python, str(pathlib.Path(root) / "serve" / "server.py"), "--engine", "mock",
                    "--script", "", "--config", str(cfg_path), "--port", str(port), "--host", "127.0.0.1"]

        r = self.run_toy(cfg, launcher=launcher)
        self.assertFalse(r["ok"])
        for key in FA.SCENARIOS:
            self.assertIn("empty", r["scenarios"][key]["why"], (key, r["scenarios"][key]["why"]))

    def test_a_save_without_a_restore_line_fails_the_restart(self):
        """The cached rule's failing case on a live start: the engine's save line in the first server's log,
        none of the restore lines in the restarted one - the turn re-read from 0, and the step says so."""
        cfg = self.config()
        r = self.run_toy(cfg, launcher=self.wrapper_launcher(
            "sess_event=turn_saved sess_tokens=12", "save-only"))
        self.assertFalse(r["ok"])
        self.assertFalse(r["scenarios"]["restart"]["ok"])
        self.assertIn("no restore line", r["scenarios"]["restart"]["why"])
        # (the save line is no stop line: the other scenarios still pass)
        for key in ("shorts", "first-long", "chat-beside"):
            self.assertTrue(r["scenarios"][key]["ok"], (key, r["scenarios"][key]["why"]))

    def test_a_save_with_a_restore_line_passes_the_restart_with_its_note(self):
        cfg = self.config()
        r = self.run_toy(cfg, launcher=self.wrapper_launcher(
            "sess_event=turn_saved sess_tokens=12; echo 'sess_event=restored sess_tokens=12'", "save-restore"))
        self.assertTrue(r["ok"], r["scenarios"])
        self.assertIn("took the conversation back", r["scenarios"]["restart"]["why"])

    def test_a_stop_line_in_the_engine_log_fails_the_scenario(self):
        """No error line's failing case: the watchdog's line in the engine log - the scenario that meets it
        fails with the line, the engine's word."""
        cfg = self.config()
        r = self.run_toy(cfg, launcher=self.wrapper_launcher("no progress for 120 s", "stop-line"))
        self.assertFalse(r["ok"])
        self.assertFalse(r["scenarios"]["shorts"]["ok"])
        self.assertIn("stop line", r["scenarios"]["shorts"]["why"])
        self.assertIn("no progress for 120 s", r["scenarios"]["shorts"]["why"])

    def test_a_deadline_over_fails_every_scenario_without_starting_one(self):
        cfg = self.config()
        r = self.run_toy(cfg, deadline_s=0.0)          # (zero: the budget's check is over at once, deterministically)
        self.assertFalse(r["ok"])
        for key in FA.SCENARIOS:
            self.assertFalse(r["scenarios"][key]["ok"])
            self.assertIn("deadline is over", r["scenarios"][key]["why"])

    def test_an_occupied_port_is_a_fail_and_the_server_on_it_is_not_stopped(self):
        """The plan's item 3: no step stops a server it did not start - a port already answering /health is
        a FAIL naming it, and the server on it stands."""
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def log_message(self, *args):
                pass

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        self.addCleanup(httpd.server_close)
        port = httpd.server_address[1]
        cfg = self.config(f"occupied-{port}.json")
        with self.assertRaises(SystemExit) as cm:
            FA.run_families(cfg, ROOT, port, deadline_s=30, wait_s=10, launcher=SR.mock_server_cmd,
                            work=self.d / f"occupied-work-{port}")
        self.assertIn("did not start", str(cm.exception))
        self.assertIn("neither stopped nor used", str(cm.exception))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            self.assertEqual(r.status, 200)

    def test_the_config_on_disk_is_never_touched_and_the_scenarios_run_derived_copies(self):
        cfg = self.config()
        before = cfg.read_bytes()
        r = self.run_toy(cfg)
        self.assertTrue(r["ok"])
        self.assertEqual(cfg.read_bytes(), before)              # (the config on disk is never touched)
        found = list(self.d.glob("work-*/shorts.json"))
        self.assertTrue(found, "no derived config was written")
        sc = json.loads(found[0].read_text(encoding="utf-8"))
        self.assertIn("log", sc)                                # (the derived copy moves the log into the work folder)
        self.assertNotEqual(sc["log"], json.loads(before.decode())["log"])
        work = next(self.d.glob("work-*"))
        chat = json.loads((work / "chat-beside.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(int(chat.get("parallel") or 1), 2)   # (chat-beside needs two conversations at once)


if __name__ == "__main__":
    unittest.main(verbosity=2)