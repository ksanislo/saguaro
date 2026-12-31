"""serve/test_switch_direct.py - PLAN-switch-direct-145, the two faults a live 1.4.4 server showed, pinned
without a card (fake engine):

* the start text's API key line (item 1): after a switch saguaro.py prints the start text again, and 1.4.4's
  warned "no API key, anyone on your network can use it" although the key came from the environment
  ($SAGUARO_API_KEY - the way serve/server.py's --api-key default reads it) and every route answered 401
  without it.  The rule is now one function - serve/auth.py's resolve_api_key: --api-key's value, then
  $SAGUARO_API_KEY, then the config's - read by serve/server.py's main and by saguaro.py's start text
  alike.  Pinned here: the text with a key from the config, from the environment, from the flag, and with
  none (the warning), and that no line ever carries a key or a part of it.
* the switch window's loads (item 2): after an idle unload a request that names another installed model, the
  loaded model's own name, an unknown name or no name at all used to load the old model (~45 s on a card)
  before the server ended for the switch - the restart waits for the FIFO the load holds, so the model
  asked for waited behind a load that was not needed.  With a switch under way and the engine not running,
  those requests get the switch's own answer (503 model_loading ERR-7, Retry-After: 30, `loading` naming the
  model coming) at the gate and start no load; with the engine running the loaded model keeps answering
  (serve/test_switch.py's SwitchWindow pin).  Pinned here with the LifecycleEngine mock: the number of
  engine starts (loads) and their order, on every way to ask - the chat routes, the Ollama /api, the
  llama.cpp /models/load - and for two requests with different names at once.

    python -m unittest serve.test_switch_direct -v

CPU only, no GPU: the start text is built in-process (the engine's compile and the server's start mocked),
the switch window runs against the mock engine with StrataEngine's lifecycle counted.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import saguaro as SG                    # noqa: E402  the start text's own home (the tools tests' pattern)
from serve import auth                  # noqa: E402  the one rule the text and the server read
from serve import model_api             # noqa: E402  the names the switch's answer carries
from serve import models as M           # noqa: E402  (the machine_gpus patch the Served-based tests use)
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.test_models import glm_cfg, ds4_cfg  # noqa: E402  (two installed models' configs, as Served's)
from serve.test_server import LifecycleEngine  # noqa: E402  (the mock engine with the lifecycle counted)
from serve.test_wrong_model import ALL, UA, UNKNOWN  # noqa: E402  (the five answer paths and the 12-04's name)

GOOD = [{"role": "user", "content": "hi"}]


class StartKeyText(unittest.TestCase):
    """The start text's key lines (PLAN-switch-direct-145 item 1): saguaro.py's server_command text with a key
    from the config, from the environment, from the flag, and with none - and resolve_api_key's own order."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        exe = self.d / "saguaro-fake"
        exe.write_text("#!/bin/sh\nexit 0\n")
        (self.d / "pack").mkdir()
        tok = self.d / "tok"
        tok.mkdir()
        (tok / "vocab.json").write_text("{}")
        self.cfg = self.d / "saguaro-fake.json"
        self.write_cfg()
        self.said = []
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("SAGUARO_API_KEY", None)              # (the environment as a service without one)
        for name, kw in (("ok", {}), ("warn", {}), ("refresh_engine", {"return_value": None}),
                         ("select_build_backend", {}), ("say", {"side_effect": lambda m="": self.said.append(m)})):
            p = mock.patch.object(SG, name, **kw)
            p.start()
            self.addCleanup(p.stop)

    def write_cfg(self, **more):
        self.cfg.write_text(json.dumps({
            "exe": str(self.d / "saguaro-fake"), "args": ["--pack", str(self.d / "pack")],
            "model_name": "Fake 9B", "log": str(self.d / "e.log"), "tokenizer": str(self.d / "tok"),
            "backend": "cuda", "port": 8099, "host": "0.0.0.0",          # (a host other devices reach: the warning's line)
            **more}, indent=1), encoding="utf-8")

    def text(self, **flag):
        """The start text as it prints, for a start with these flags (a = the CLI's namespace)."""
        a = SimpleNamespace(**{**dict(host=None, api_key=None, allow=None, idle_unload=None, plain=True, yes=True,
                                      port=None, parallel=None, gpus=None, gpu=None, backend="cuda", config=None),
                               **flag})
        self.said.clear()
        with mock.patch.object(SG, "fail", side_effect=AssertionError("the start must not stop")):
            SG.server_command(self.cfg, a)
        return "\n".join(self.said)

    # ---- the one rule itself --------------------------------------------------------------------------

    def test_the_rule_is_flag_then_environment_then_config(self):
        self.assertEqual(auth.resolve_api_key("", {}), "")
        self.assertEqual(auth.resolve_api_key(None, {"api_key": "k-cfg"}), "k-cfg")
        os.environ["SAGUARO_API_KEY"] = "k-env"
        self.assertEqual(auth.resolve_api_key("", {"api_key": "k-cfg"}), "k-env")   # (the env before the config's)
        self.assertEqual(auth.resolve_api_key("k-flag", {"api_key": "k-cfg"}), "k-flag")   # (the flag's own)
        os.environ.pop("SAGUARO_API_KEY", None)                # (setUp's shape: the lint reads del's environ["X"] as a read)
        self.assertEqual(auth.resolve_api_key("", None), "")                  # (no config: no key)

    # ---- the start text's lines -----------------------------------------------------------------------

    def test_a_key_from_the_config_is_named_without_the_warning(self):
        self.write_cfg(api_key="k-cfg-one")
        out = self.text()
        self.assertIn("the API key: the one you set)", out)
        self.assertNotIn("WARNING: no API key", out)
        self.assertNotIn("k-cfg-one", out)                       # (never the key, nor a part of it)

    def test_a_key_from_the_environment_is_seen_too(self):
        """The 1.4.4 fault: the service's environment carries the key, the config none - the server ran with it
        and every route answered 401 without it, yet the start text warned "no API key"."""
        os.environ["SAGUARO_API_KEY"] = "k-env-one"
        out = self.text()
        self.assertIn("the API key: the one you set)", out)
        self.assertNotIn("WARNING: no API key", out)
        self.assertNotIn("k-env-one", out)

    def test_the_flag_counts_as_the_key_it_gives(self):
        out = self.text(api_key="k-flag-one")
        self.assertIn("the API key: the one you set)", out)
        self.assertNotIn("WARNING: no API key", out)
        self.assertNotIn("k-flag-one", out)

    def test_no_key_anywhere_warns_as_before(self):
        out = self.text()
        self.assertIn("the API key: any)", out)
        self.assertIn("WARNING: no API key, anyone on your network can use it (--api-key KEY)", out)

    def test_the_server_reads_the_same_rule(self):
        """serve/server.py's main resolves through the same function (the plan's "one function, used by both"):
        its --api-key default already reads the environment, so the rule holds for it whatever the order."""
        src = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertIn("api_key = auth.resolve_api_key(a.api_key, cfg)", src)


class SwitchGoesDirect(unittest.TestCase):
    """The switch window's loads (PLAN-switch-direct-145 item 2), against the mock engine with StrataEngine's
    lifecycle counted (LifecycleEngine: alive / close / restart) - the restart itself faked the way
    serve/test_switch.py's SwitchWindow fakes it (svc.model_restart set by hand, Service._restart_into mocked, so
    nothing here can end the run).  `engine.restarts` is the number of loads: the pin the plan asks for - the
    order and the number."""

    def setUp(self):
        os.environ.pop("SAGUARO_RESTART_ON_UPDATE", None)
        os.environ.pop("SAGUARO_SUPERVISOR", None)
        self.tok = ByteTokenizer()
        self.engine = LifecycleEngine(self.tok, "</think>\n\nhello", max_context=32768)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.cfg, self.other = glm_cfg(self.d), ds4_cfg(self.d)
        self.svc.config_path = str(self.cfg)
        self.svc.model_management = True
        self.svc.load_by_name = True
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.gpus = mock.patch.object(M, "machine_gpus", return_value=[])
        self.gpus.start()
        self.addCleanup(self.gpus.stop)
        os.environ["SAGUARO_RESTART_ON_UPDATE"] = "1"
        restart = mock.patch.object(Service, "_restart_into")
        self.restart_into = restart.start()          # (the mock that stands in for it)
        self.addCleanup(restart.stop)
        self.addCleanup(os.environ.pop, "SAGUARO_RESTART_ON_UPDATE", None)
        self.run_name = model_api.public_name(self.cfg)
        self.other_public = model_api.public_name(self.other)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, dict(resp.headers), json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, dict(e.headers), json.loads(e.read())

    def chat(self, path, body, **over):
        """A request on one of the five answer paths with its model name set."""
        return self.req("POST", path, {**body, "model": over.pop("model", self.run_name), **over}, UA)

    def switch_under_way(self):
        """The server is ending into a switch (driver._restart_into's state, set by hand as SwitchWindow does)."""
        self.svc.model_restart = {"to": self.other.name, "why": "switch", "started": time.time()}

    def idle_unloaded(self):
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertFalse(self.engine.alive())

    def assertSwitchAnswer(self, path, s, headers, b):
        """The switch's own answer: 503, ERR-7 model_loading, Retry-After: 30, `loading` naming the model coming."""
        self.assertEqual((path, s, headers.get("Retry-After")), (path, 503, "30"))
        err = b["error"]
        self.assertEqual((err["code"], err["saguaro_code"], err["loading"]),
                         ("model_loading", "ERR-7", self.other_public + ":latest"))
        self.assertIn(self.other_public, err["message"])

    # ---- the fix: with a switch under way and the engine not running, no load --------------------------

    def test_a_request_for_the_loaded_model_gets_the_switch_not_a_load_after_an_idle_unload(self):
        """The 1.4.4 fault's shape: the engine idle-unloaded, a switch under way, a request for the loaded model -
        it used to load the old model (~45 s on a card) and hold the FIFO the restart waits for."""
        self.idle_unloaded()
        self.switch_under_way()
        s, h, b = self.chat("/v1/chat/completions", {"messages": GOOD, "max_tokens": 8, "stream": False})
        self.assertSwitchAnswer("/v1/chat/completions", s, h, b)
        self.assertEqual(self.engine.restarts, 0)                    # (no load: the number the plan pins)
        self.assertFalse(self.engine.alive())
        self.restart_into.assert_not_called()                        # (and no second restart)

    def test_an_unknown_name_costs_no_load_while_the_switch_waits(self):
        """An unknown name is the loaded model's to answer - but with a switch under way and no engine running,
        answering it would cost the load the restart waits for: it gets the switch's answer instead."""
        self.idle_unloaded()
        self.switch_under_way()
        s, h, b = self.chat("/v1/chat/completions", {"messages": GOOD, "max_tokens": 8, "stream": False},
                            model=UNKNOWN)
        self.assertSwitchAnswer("/v1/chat/completions", s, h, b)
        self.assertEqual(self.engine.restarts, 0)
        self.restart_into.assert_not_called()

    def test_a_request_naming_no_model_gets_the_switch_not_a_load(self):
        self.idle_unloaded()
        self.switch_under_way()
        s, h, b = self.req("POST", "/v1/chat/completions",
                           {"messages": GOOD, "max_tokens": 8, "stream": False}, UA)
        self.assertSwitchAnswer("/v1/chat/completions", s, h, b)
        self.assertEqual(self.engine.restarts, 0)
        self.restart_into.assert_not_called()

    def test_every_way_to_ask_gets_the_switch_answer(self):
        """The plan's "every way to ask": the chat routes, the Ollama /api and the llama.cpp /models/load - each
        with the loaded model's name, each the switch's answer, none a load."""
        self.idle_unloaded()
        self.switch_under_way()
        for path, body in ALL:
            s, h, b = self.chat(path, body)
            with self.subTest(path=path):
                self.assertSwitchAnswer(path, s, h, b)
        s, h, b = self.req("POST", "/models/load", {"model": self.run_name}, UA)   # (Open WebUI's Load button)
        self.assertSwitchAnswer("/models/load", s, h, b)
        self.assertEqual(self.engine.restarts, 0)
        self.restart_into.assert_not_called()

    def test_a_request_for_the_other_model_is_told_to_wait_and_starts_no_restart(self):
        """The window's other half (SwitchWindow's pin, engine not running here too): the second request for the
        other model is told to wait - the same 503 - and starts no second restart."""
        self.idle_unloaded()
        self.switch_under_way()
        s, h, b = self.chat("/v1/chat/completions", {"messages": GOOD, "max_tokens": 8, "stream": False},
                            model=self.other_public)
        self.assertSwitchAnswer("/v1/chat/completions", s, h, b)
        self.assertEqual(self.engine.restarts, 0)
        self.restart_into.assert_not_called()

    def test_two_requests_with_different_names_at_once_cost_no_load(self):
        """The plan's "two requests with different names at once": the loaded model's and the other model's, fired
        together - both are told to wait for the switch, and neither loads the old model."""
        self.idle_unloaded()
        self.switch_under_way()
        got = []

        def fire(what, model):
            got.append((what, self.chat("/v1/chat/completions",
                                        {"messages": GOOD, "max_tokens": 8, "stream": False}, model=model)))
        threads = [threading.Thread(target=fire, args=(what, model), daemon=True)
                   for what, model in (("loaded", self.run_name), ("other", self.other_public))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
            self.assertFalse(t.is_alive())
        self.assertEqual(len(got), 2)
        for what, (s, h, b) in got:
            with self.subTest(what=what):
                self.assertSwitchAnswer(what, s, h, b)
        self.assertEqual(self.engine.restarts, 0)
        self.restart_into.assert_not_called()

    def test_a_request_that_arrives_while_nothing_was_ever_loaded_goes_to_the_switch(self):
        """The plan's "same for a request that arrives while nothing was ever loaded": the engine dead and never
        loaded (a death, not an idle unload - svc.unloaded stays False), the switch under way: the same answer,
        the same zero loads."""
        self.engine.running = False
        self.assertFalse(self.svc.unloaded)
        self.switch_under_way()
        s, h, b = self.chat("/v1/chat/completions", {"messages": GOOD, "max_tokens": 8, "stream": False})
        self.assertSwitchAnswer("/v1/chat/completions", s, h, b)
        self.assertEqual(self.engine.restarts, 0)
        self.restart_into.assert_not_called()

    # ---- what stays as it was --------------------------------------------------------------------------

    def test_the_loaded_model_still_answers_while_the_engine_runs(self):
        """SwitchWindow's pin (part 3's window, engine running): the loaded model keeps answering while the server
        starts again - the fix is only for the engine not running."""
        self.switch_under_way()
        s, _h, b = self.chat("/v1/chat/completions", {"messages": GOOD, "max_tokens": 64, "stream": False})
        self.assertEqual(s, 200)
        self.assertIn("hello", b["choices"][0]["message"]["content"])
        self.assertEqual(self.engine.restarts, 0)

    def test_with_no_switch_pending_an_idle_unload_reloads_as_it_did(self):
        self.idle_unloaded()
        s, _h, b = self.chat("/v1/chat/completions", {"messages": GOOD, "max_tokens": 8, "stream": False})
        self.assertEqual(s, 200)
        self.assertEqual((self.engine.restarts, self.engine.alive()), (1, True))   # (the one load, as before)

    def test_an_unknown_name_still_costs_the_load_that_answers_it_with_no_switch_pending(self):
        """F11 as ever: a name no installed model has is the loaded model's to answer - with no switch under way
        the load is needed for the answer, and it is the only one."""
        self.idle_unloaded()
        s, _h, b = self.chat("/v1/chat/completions", {"messages": GOOD, "max_tokens": 8, "stream": False},
                             model=UNKNOWN)
        self.assertEqual(s, 200)
        self.assertEqual((self.engine.restarts, self.engine.alive()), (1, True))

    def test_the_first_request_for_another_model_goes_straight_to_it(self):
        """The plan's first sentence, pinned: after an idle unload a request for another installed model starts the
        switch (503 + Retry-After, the switch logged once) and loads nothing of the old model - the new server
        loads the model asked for."""
        self.idle_unloaded()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s, h, b = self.chat("/v1/chat/completions", {"messages": GOOD, "max_tokens": 8, "stream": False},
                                model=self.other_public)
        self.assertSwitchAnswer("/v1/chat/completions", s, h, b)
        lines = [l for l in buf.getvalue().splitlines() if "model switch:" in l]
        self.assertEqual(len(lines), 1, buf.getvalue())              # (the switch says who asked, as ever)
        self.assertEqual(self.engine.restarts, 0)                    # (the old model: no load before the switch)
        self.assertEqual(self.restart_into.call_count, 1)            # (the switch started once)


if __name__ == "__main__":
    unittest.main()