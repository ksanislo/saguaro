#!/usr/bin/env python3
"""tools/gate/test_small_ram.py - PLAN-gate-small-ram-144 item 4: the small-RAM step's tests, against the
TOY ENGINE - serve/server.py --engine mock (the scripted engine: no card, no model, no GPU; MockEngine replays
a scripted answer, SAGUARO_MOCK_TOK_S sets its speed) - and a fake HTTP server for the shapes the mock cannot
make (an occupied port).  Every step's FAIL is shown where it should fail, and the whole's PASS where it
should pass:

  * the plan's numbers pinned: (c)'s clock (2 s and 20 s into the read, 3 s between its turns), the 20K+
    prompt bound, the per-step bounds' shape;
  * the verdicts (item 2): an error, an empty or broken answer, an engine that ended, a first words past
    (c)'s bound, a decode under a step's bound - each FAILs; a healthy answer PASSes; texts are never
    compared for equality;
  * the cap (item b): worked out from the load's own figures (the RAM store line's ask, halved), the flag the
    config or the engine's --help names, the derived config carrying it - and the SKIP line where neither the
    figures nor the flag are there;
  * the budget and the port (item 3): a deadline over FAILs every scenario without starting one; a port
    already answering /health is a FAIL naming it - the server on it is neither stopped nor used;
  * the whole step on a healthy toy: PASS, (b) skipped with its line;
  * the stock start (d) runs the config unchanged (its bytes are the config's bytes after the run), the other
    scenarios run derived copies.

The toy runs are the tool's own run_model with its launcher pointed at the mock (mock_server_cmd); the
process-level starts (an engine that ends, a server that never comes up) are StartedServer's own.  The test's
folders are removed however the test ends (the 12-28 rule).

    /opt/llm/saguaro/.venv/bin/python tools/gate/test_small_ram.py    (or python3; the toy runs need the tree)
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
import unittest
import urllib.request
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(ROOT / "tools"), str(HERE), str(ROOT / "tools" / "qwen4")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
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
        self.d = ROOT / "scratch" / f"small-ram-tests-{os.getpid()}-{id(self)}"
        if self.d.exists():
            shutil.rmtree(self.d)
        self.d.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        # (the toy engine's byte tokenizer counts bytes as tokens: a 26K-token read would overflow the mock's
        #  32768-cell context - the verdicts do not need the size)
        patch = mock.patch.object(SR, "LONG_PROMPT_TOKENS", 2000)
        patch.start()
        self.addCleanup(patch.stop)
        # (c)'s clock at the plan's numbers is pinned below; the runs here do not pay it
        for name, value in (("C_TURN1_S", 0.2), ("C_TURN2_S", 0.5), ("C_PAUSE_S", 0.1)):
            patch = mock.patch.object(SR, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def config(self, name: str = "toy.json", **over) -> pathlib.Path:
        cfg = {"model_name": "toy", "exe": "bin/saguaro-toy", "args": ["--model", "models/toy/toy.gguf"],
               "port": 0, "log": str(self.d / "server.log")}
        cfg.update(over)
        p = self.d / name
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def run_toy(self, cfg: pathlib.Path, **kw) -> dict:
        kw.setdefault("deadline_s", 300)
        kw.setdefault("wait_s", 120)
        kw.setdefault("launcher", SR.mock_server_cmd)
        kw.setdefault("work", self.d / f"work-{free_port()}")
        return SR.run_model(cfg, ROOT, kw.pop("port", free_port()), out_dir=self.d / "out",
                            python=sys.executable, **kw)


# -------------------------------------------------------------------------------- the plan's numbers
class PlanNumbers(unittest.TestCase):
    def test_the_plan_s_clock_and_bounds(self):
        self.assertEqual((SR.C_TURN1_S, SR.C_TURN2_S, SR.C_PAUSE_S), (2.0, 20.0, 3.0))
        self.assertEqual(SR.MIN_PROMPT_TOKENS, 20000)
        self.assertGreaterEqual(SR.LONG_PROMPT_TOKENS, SR.MIN_PROMPT_TOKENS)
        self.assertEqual(set(SR.BOUNDS), {"a", "b", "c", "d"})
        self.assertIn("max_first_s", SR.BOUNDS["c"])       # (c) is the chat-beside-a-read step: its own bound
        self.assertNotIn("max_first_s", SR.BOUNDS["a"])


# -------------------------------------------------------------------------------- the verdicts (item 2)
class Verdicts(unittest.TestCase):
    def v(self, **kw):
        return SR.answer_verdict(SR.Answer(**kw), "x", **{k: v for k, v in kw.items()
                                                          if k in ("min_tok_s", "max_first_s", "engine_alive")})

    def test_a_healthy_answer_passes(self):
        self.assertIsNone(self.v(text="ok", tok_s=30.0, ttft_s=0.5, finish="stop"))

    def test_an_error_fails(self):
        self.assertIn("request failed", self.v(text="", error="HTTP 500: boom"))

    def test_an_empty_answer_fails(self):
        self.assertIn("empty", self.v(text="   ", error=None))

    def test_a_broken_answer_fails(self):
        self.assertIn("broken", self.v(text="part of an answer", broken=True, finish=None))

    def test_an_engine_that_ended_fails(self):
        self.assertIn("engine ended", self.v(text="ok", tok_s=30.0, engine_alive=False))

    def test_a_slow_decode_fails_past_its_bound(self):
        self.assertIn("under the", self.v(text="ok", tok_s=1.0, min_tok_s=2.0))
        self.assertIsNone(self.v(text="ok", tok_s=3.0, min_tok_s=2.0))

    def test_a_chat_that_stood_still_fails_past_its_bound(self):
        self.assertIn("stood still", self.v(text="ok", tok_s=5.0, ttft_s=200.0, max_first_s=180.0))
        self.assertIsNone(self.v(text="ok", tok_s=5.0, ttft_s=3.0, max_first_s=180.0))

    def test_the_text_is_never_compared(self):
        # (the plan's item 2: greedy texts are never compared for equality - two different texts both pass)
        self.assertIsNone(self.v(text="Paris", tok_s=30.0))
        self.assertIsNone(self.v(text="Lyon", tok_s=30.0))


# -------------------------------------------------------------------------------- the cap (item b)
class Cap(unittest.TestCase):
    def test_the_cap_is_worked_out_from_the_load_s_own_figures(self):
        line = ("[host]   experts not on a card: RAM store up to 8.00 GiB of 8.00 GiB asked for, "
                "read cache of the drive 0.05 GiB")
        self.assertEqual(SR.ram_store_asked(line), 8.0)
        self.assertEqual(SR.ram_cap_from(line), 4.0)          # half stays in the RAM store, the rest from the drive
        self.assertEqual(SR.ram_cap_from("RAM store up to 1.00 GiB of 2.00 GiB asked for"), 1.0)
        self.assertEqual(SR.ram_cap_from("RAM store up to 0.50 GiB of 0.50 GiB asked for"), 1.0)
        self.assertIsNone(SR.ram_cap_from("no line here"))

    def test_the_last_line_wins(self):
        text = ("RAM store up to 4.00 GiB of 4.00 GiB asked for\n"
                "RAM store up to 8.00 GiB of 16.00 GiB asked for")
        self.assertEqual(SR.ram_store_asked(text), 16.0)
        self.assertEqual(SR.ram_cap_from(text), 8.0)

    def test_the_flag_the_config_already_carries(self):
        self.assertEqual(SR.cap_flag_for({"args": ["--ram-cap-gib", "12"]}, "."), "--ram-cap-gib")
        self.assertEqual(SR.cap_flag_for({"args": ["--expert-ram-gib", "4"]}, "."), "--expert-ram-gib")
        self.assertEqual(SR.cap_flag_for({"expert_ram_gib": 8}, "."), "--expert-ram-gib")

    def test_the_flag_the_engine_s_own_help_knows(self):
        cfg = {"exe": "bin/saguaro-model"}
        self.assertEqual(SR.cap_flag_for(cfg, ".", probe=lambda exe: "usage: ...\n --expert-ram-gib N\n"),
                         "--expert-ram-gib")
        self.assertIsNone(SR.cap_flag_for(cfg, ".", probe=lambda exe: "usage: saguaro-qfn\n"))
        self.assertIsNone(SR.cap_flag_for({}, "."))            # (no engine named: no cap to try)

    def test_the_capped_config_carries_the_cap_and_the_original_is_untouched(self):
        cfg = {"args": ["--model", "m.gguf"]}
        out = SR.capped_cfg(cfg, "--expert-ram-gib", 4.0)
        self.assertEqual(out["args"], ["--model", "m.gguf", "--expert-ram-gib", "4"])
        self.assertEqual(cfg["args"], ["--model", "m.gguf"])   # (a copy: the config on disk is never touched)
        out = SR.capped_cfg({"args": ["--ram-cap-gib", "12"]}, "--ram-cap-gib", 6.0)
        self.assertEqual(out["args"], ["--ram-cap-gib", "6"])
        out = SR.capped_cfg({"expert_ram_gib": 8}, "--expert-ram-gib", 3.0)
        self.assertEqual(out["expert_ram_gib"], 3.0)


# -------------------------------------------------------------------------------- the model list
class ModelList(Folder):
    def test_the_install_s_configs_plus_the_tree_s_inkling(self):
        (self.d / "configs").mkdir()
        (self.d / "saguaro-toy.json").write_text(json.dumps(
            {"exe": "bin/saguaro-toy", "args": ["--model", "models/toy/toy.gguf"]}), encoding="utf-8")
        (self.d / "configs" / "Inkling-2-Mini-UD-Q4_K_XL.json").write_text(json.dumps(
            {"exe": "bin/saguaro-ik2", "gpu": [2, 3],
             "args": ["--model", "models/Inkling/Inkling.gguf"]}), encoding="utf-8")
        (self.d / "configs" / "Inkling-2-Mini-UD-Q4_K_XL.1card.json").write_text(json.dumps(
            {"exe": "bin/saguaro-ik2", "gpu": [0],
             "args": ["--model", "models/Inkling/Inkling.gguf"]}), encoding="utf-8")
        plan = SR.model_list(self.d, cards=1)
        names = [name for name, _, _ in plan]
        self.assertIn("toy", names)
        self.assertEqual(names.count("Inkling-2-Mini"), 1)     # (the two variants are one model: deduped by path)
        chosen = next(c for name, c, _ in plan if name == "Inkling-2-Mini")
        self.assertTrue(chosen.endswith(".1card.json"))        # (the one-card host takes the one-card variant)
        plan4 = SR.model_list(self.d, cards=4)
        chosen4 = next(c for name, c, _ in plan4 if name == "Inkling-2-Mini")
        self.assertFalse(chosen4.endswith(".1card.json"))      # (a four-card host takes the two-card reference)

    def test_model_path_of_reads_the_family_s_flag(self):
        self.assertEqual(SR.model_path_of({"args": ["--model", "m.gguf"]}, "/r"), pathlib.Path("/r/m.gguf"))
        self.assertEqual(SR.model_path_of({"args": ["--gguf", "/abs/m.gguf"]}, "/r"), pathlib.Path("/abs/m.gguf"))
        self.assertEqual(SR.model_path_of({"args": ["--pack", "p"]}, "/r"), pathlib.Path("/r/p"))
        self.assertIsNone(SR.model_path_of({"args": ["--max-context", "4"]}, "/r"))

    def test_the_dedup_by_model_path(self):
        (self.d / "saguaro-toy.json").write_text(json.dumps(
            {"exe": "bin/e", "args": ["--model", "models/toy/toy.gguf"]}), encoding="utf-8")
        (self.d / "configs").mkdir()
        (self.d / "configs" / "Inkling-2-Mini-UD-Q4_K_XL.json").write_text(json.dumps(
            {"exe": "bin/e", "args": ["--model", "models/toy/toy.gguf"]}), encoding="utf-8")
        plan = SR.model_list(self.d)
        self.assertEqual(len(plan), 1)                         # (the same model under two configs: once)


# -------------------------------------------------------------------------------- the starts (item 3)
class Starts(Folder):
    def test_a_server_that_never_comes_up_fails_the_start_and_is_reaped(self):
        port = free_port()
        srv = SR.StartedServer([sys.executable, "-c", "import time; time.sleep(60)"], ".",
                               self.d / f"never-{port}.out", port, 3.0)
        try:
            ok, why = srv.start()
            self.assertFalse(ok)
            self.assertIn("did not come up", why)
            self.assertIsNotNone(srv.p.poll())                 # (the start it made is down: stop() reaped it)
        finally:
            srv.stop()

    def test_a_server_that_ends_fails_the_start_with_its_word(self):
        port = free_port()
        log = self.d / f"dies-{port}.out"
        srv = SR.StartedServer([sys.executable, "-c", "raise SystemExit(7)"], ".", log, port, 10.0)
        try:
            ok, why = srv.start()
            self.assertFalse(ok)
            self.assertIn("exited (7)", why)
        finally:
            srv.stop()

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
        cfg = self.d / f"occupied-{port}.json"
        cfg.write_text(json.dumps({"model_name": "toy", "exe": "bin/e", "args": []}), encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            SR.run_model(cfg, ROOT, port, deadline_s=30, wait_s=10, launcher=SR.mock_server_cmd,
                         work=self.d / f"occupied-work-{port}")
        self.assertIn("did not start", str(cm.exception))
        self.assertIn("neither stopped nor used", str(cm.exception))
        # (the server on the port stands: it answers still)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            self.assertEqual(r.status, 200)


# -------------------------------------------------------------------------------- the budget (item 3)
class Budget(Folder):
    def test_a_deadline_over_fails_every_scenario_without_starting_one(self):
        cfg = self.config()
        r = self.run_toy(cfg, deadline_s=0.001)
        self.assertFalse(r["ok"])
        for key in ("a", "b", "c", "d"):
            self.assertFalse(r["scenarios"][key]["ok"])
            self.assertIn("deadline is over", r["scenarios"][key]["why"])


# -------------------------------------------------------------------------------- the whole step on the toy
class WholeStepOnTheToy(Folder):
    def test_the_whole_step_passes_and_b_skips_with_its_line(self):
        cfg = self.config()
        r = self.run_toy(cfg)
        self.assertTrue(r["ok"], r["scenarios"])
        self.assertEqual(sorted(r["scenarios"]), ["a", "b", "c", "d"])
        self.assertTrue(r["scenarios"]["a"]["ok"])
        self.assertTrue(r["scenarios"]["c"]["ok"])
        self.assertTrue(r["scenarios"]["d"]["ok"])
        # (the toy's load prints no RAM store line: (b) skips with its line, and the skip is not a fail)
        self.assertTrue(r["scenarios"]["b"]["ok"])
        self.assertIn("skipped", r["scenarios"]["b"]["why"])
        self.assertTrue(any("RAM store line" in n for n in r["notes"]))
        # (the speeds are recorded, to be read beside the last release's figures)
        self.assertIsNotNone(r["scenarios"]["a"]["speeds"]["ttft_s"])

    def test_an_empty_answer_fails_the_step(self):
        """The mock scripted to answer nothing: every answering scenario FAILs on the empty answer."""
        cfg = self.config()

        def launcher(root, python, cfg_path, port):
            return [python, str(pathlib.Path(root) / "serve" / "server.py"), "--engine", "mock",
                    "--script", "", "--config", str(cfg_path), "--port", str(port), "--host", "127.0.0.1"]

        r = self.run_toy(cfg, launcher=launcher)
        self.assertFalse(r["ok"])
        for key in ("a", "c", "d"):
            self.assertIn("empty", r["scenarios"][key]["why"], (key, r["scenarios"][key]["why"]))

    def test_a_chat_that_stood_still_fails_c(self):
        """(c)'s bound at a hair above zero: the toy's instant first words still come after it - the step
        fails (c) the way a chat that stood still beside the read fails."""
        cfg = self.config()
        r = self.run_toy(cfg, c_max_first_s=0.0001)
        self.assertFalse(r["ok"])
        self.assertIn("stood still", r["scenarios"]["c"]["why"])

    def test_a_dead_engine_fails_the_scenario_that_meets_it(self):
        """The engine-ending verdict, at the scenario level: a connection error beside a dead process is
        "the engine ended", not a retry and not a pass."""
        dead = mock.Mock()
        dead.alive.return_value = False
        with mock.patch.object(SR, "ask", return_value=SR.Answer(error="Connection refused")):
            r = SR.scenario_a(dead, 1, {"min_tok_s": 2.0}, str(self.d / "no-such-log"))
        self.assertFalse(r["ok"])
        self.assertIn("engine ended", r["why"])

    def test_the_capped_start_runs_when_the_load_gives_its_figures(self):
        """(b) on a load whose own log carries the RAM store line: the cap is worked out from it, the flag the
        probe names carries it into the derived config, and the capped start answers."""
        cfg = self.config()
        line = "[host]   experts not on a card: RAM store up to 8.00 GiB of 8.00 GiB asked for"
        wrapper = self.d / "mock-with-line.sh"
        wrapper.write_text("#!/bin/sh\necho '%s'\nexec \"$@\"\n" % line, encoding="utf-8")
        wrapper.chmod(0o755)

        def launcher(root, python, cfg_path, port):
            return ["sh", str(wrapper), python, str(pathlib.Path(root) / "serve" / "server.py"),
                    "--engine", "mock", "--config", str(cfg_path), "--port", str(port), "--host", "127.0.0.1"]

        r = self.run_toy(cfg, launcher=launcher, probe=lambda exe: "usage:\n  --expert-ram-gib N\n")
        self.assertTrue(r["ok"], r["scenarios"])
        self.assertTrue(r["scenarios"]["b"]["ok"])
        found = list(self.d.glob("work-*/b.json"))
        self.assertTrue(found, "no derived capped config was written")
        b_cfg = json.loads(found[0].read_text(encoding="utf-8"))
        args = b_cfg["args"]
        self.assertIn("--expert-ram-gib", args)
        self.assertEqual(args[args.index("--expert-ram-gib") + 1], "4")   # (half of the 8.00 GiB asked)

    def test_the_stock_start_runs_the_config_unchanged(self):
        """(d): the STOCK setup's own config, unchanged - its bytes are its bytes after the run, and the other
        scenarios run derived copies (port, log and session folder moved)."""
        cfg = self.config()
        before = cfg.read_bytes()
        r = self.run_toy(cfg)
        self.assertTrue(r["ok"])
        self.assertEqual(cfg.read_bytes(), before)             # (the config on disk is never touched)
        found = list(self.d.glob("work-*/a.json"))
        self.assertTrue(found, "no derived config was written")
        a_cfg = json.loads(found[0].read_text(encoding="utf-8"))
        orig = json.loads(before.decode("utf-8"))
        self.assertIn("log", a_cfg)                            # (the derived copy moves the log into the work folder)
        self.assertNotEqual(a_cfg["log"], orig["log"])


if __name__ == "__main__":
    unittest.main(verbosity=2)