"""SAGUARO_API_KEY_FILE: one key file for every model a server switches to.    python -m unittest serve.test_key_file"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.server import key_entries, key_file  # noqa: E402

SECRET = "never-say-this"


class KeyFile(unittest.TestCase):
    def write(self, text):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "keys.json"
        p.write_text(text, encoding="utf-8")
        return str(p)

    def test_keys_with_their_limits(self):
        got = key_entries(key_file(self.write(json.dumps([
            {"key": "a", "name": "agents", "priority": "low", "max_priority": "low", "manage": "none"}, "b"]))))
        self.assertEqual([(e["key"], e["max_priority"], e["manage"]) for e in got], [("a", 0, "none"), ("b", None, None)])

    def test_never_an_open_server(self):
        for text in ("", "[]", "{}", '"%s"' % SECRET, "[%s" % SECRET, '[{"name": "x"}]',
                     json.dumps([{"key": SECRET, "manage": "everything"}])):
            with self.subTest(text), self.assertRaises(SystemExit) as e:
                key_file(self.write(text))
            self.assertNotIn(SECRET, str(e.exception))
        with self.assertRaises(SystemExit):
            key_file("/nowhere/keys.json")

    def test_goes_before_the_config_in_a_real_start(self):
        import subprocess
        import time
        import urllib.error
        import urllib.request
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if k not in ("SAGUARO_API_KEY",)}
        env["SAGUARO_API_KEY_FILE"] = self.write(json.dumps([{"key": "from-file", "name": "f"}]))
        cfg = self.write(json.dumps({"api_key": "from-config"}))
        p = subprocess.Popen([sys.executable, "serve/server.py", "--engine", "mock", "--config", cfg, "--port", str(port)],
                             cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)

        def models(key):
            r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers={"Authorization": "Bearer " + key})
            try:
                return urllib.request.urlopen(r, timeout=5).status
            except urllib.error.HTTPError as e:
                return e.code
        for _ in range(150):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                self.assertIsNone(p.poll(), "the server ended")
                time.sleep(0.2)
        self.assertEqual((models("from-file"), models("from-config"), models("")), (200, 401, 401))


class TheStartsOwnKey(unittest.TestCase):
    """auth.first_key: the one plain key saguaro.py's start text and screen use, whatever form the keys have."""

    def first(self, given="", cfg=None, **env):
        from serve import auth
        with patch.dict(os.environ, env):
            for k in ("SAGUARO_API_KEY", "SAGUARO_API_KEY_FILE"):
                if k not in env:
                    os.environ.pop(k, None)
            return auth.first_key(given, cfg)

    def test_every_form_and_the_order(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "keys.json"
            f.write_text(json.dumps([{"key": "from-file", "name": "house"}, "second"]), encoding="utf-8")
            self.assertEqual(self.first(cfg={"api_key": [{"key": "a", "manage": "none"}, "b"]}), "a")
            self.assertEqual(self.first(cfg={"api_key": "k1,k2"}), "k1")
            self.assertEqual(self.first(cfg={"api_key": "cfg"}, SAGUARO_API_KEY_FILE=str(f)), "from-file")
            self.assertEqual(self.first(SAGUARO_API_KEY="env", SAGUARO_API_KEY_FILE=str(f)), "env")
            self.assertEqual(self.first("flag", SAGUARO_API_KEY="env"), "flag")
            f.write_text("{", encoding="utf-8")
            self.assertEqual(self.first(cfg={"api_key": "cfg"}, SAGUARO_API_KEY_FILE=str(f)), "")
            self.assertEqual(self.first(cfg={}), "")


if __name__ == "__main__":
    unittest.main()
