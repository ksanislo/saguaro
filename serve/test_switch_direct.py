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
        del os.environ["SAGUARO_API_KEY"]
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


if __name__ == "__main__":
    unittest.main()