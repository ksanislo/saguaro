"""A config the setup writes keeps the install's server settings (saguaro.inherit_server_settings); no GPU needed."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import saguaro as maya


class InheritServerSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for ctx in (patch.object(maya, "ROOT", self.root), patch.object(maya, "ok")):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.a = SimpleNamespace(port=None, host=None, api_key=None)

    def put(self, name, cfg, age=0):
        p = self.root / name
        p.write_text(json.dumps(cfg), encoding="utf-8")
        t = time.time() - age
        os.utime(p, (t, t))
        return p

    def setup_writes(self, name, cfg):
        """set_up with _set_up replaced by one that writes `cfg` (what a model's setup step writes)."""
        def fake(a, prev):
            p = self.root / name
            p.write_text(json.dumps(cfg), encoding="utf-8")
            return p
        with patch.object(maya, "_set_up", side_effect=fake):
            return maya.read_json(maya.set_up(self.a, {}))

    def test_a_new_model_takes_the_most_recent_configs_server_settings(self):
        self.put("saguaro-old.json", {"host": "10.0.0.1", "api_key": "old", "port": 8070, "reasoning_effort": "low"}, 500)
        self.put("saguaro-glm.json", {"model_name": "GLM", "host": "0.0.0.0", "api_key": "k", "allow": ["192.168.0.0/16"],
                                      "idle_unload_s": 600, "port": 8090, "reasoning_effort": "medium",
                                      "mcp_servers": {"x": {}}, "args": ["--glm-pack", "p"]}, 10)
        cfg = self.setup_writes("saguaro-qwen4-35b-a3b-ud-q4_k_xl.json",
                                {"model_name": "Qwen4", "port": 8080, "reasoning_effort": "high", "args": ["--native", "q"]})
        self.assertEqual((cfg["host"], cfg["api_key"], cfg["allow"], cfg["idle_unload_s"], cfg["port"]),
                         ("0.0.0.0", "k", ["192.168.0.0/16"], 600, 8090))
        self.assertEqual(cfg["reasoning_effort"], "medium")
        self.assertEqual(cfg["mcp_servers"], {"x": {}})
        self.assertEqual(cfg["args"], ["--native", "q"])              # (the model's own keys are untouched)
        self.assertIn("--port 8090", (self.root / "run-saguaro-qwen4-35b-a3b-ud-q4_k_xl.sh").read_text()
                      if not maya.WIN else "--port 8090")

    def test_a_setup_again_keeps_its_own_and_the_models_effort(self):
        self.put("saguaro-glm.json", {"host": "0.0.0.0", "api_key": "other", "reasoning_effort": "low"}, 0)
        self.put("saguaro-q.json", {"api_key": "mine", "idle_unload_s": 300, "port": 8085, "reasoning_effort": "max"}, 100)
        cfg = self.setup_writes("saguaro-q.json", {"port": 8080, "reasoning_effort": "high"})
        self.assertEqual((cfg["api_key"], cfg["idle_unload_s"], cfg["port"]), ("mine", 300, 8085))
        self.assertNotIn("host", cfg)                                # (its own config had none: not the others')
        self.assertEqual(cfg["reasoning_effort"], "max")             # (its own from before the setup, not the reset)

    def test_a_setup_again_keeps_a_hand_set_effort_the_setup_reset(self):
        """The 1.2.11 deploy bug: a setup again wrote the model default over a hand-set effort (mortar's "xhigh")."""
        self.put("saguaro-glm.json", {"host": "0.0.0.0", "reasoning_effort": "high"}, 0)   # (most recent: ignored)
        self.put("saguaro-mortar.json", {"api_key": "m", "reasoning_effort": "xhigh"}, 100)
        cfg = self.setup_writes("saguaro-mortar.json", {"reasoning_effort": "high"})       # (the model default)
        self.assertEqual(cfg["reasoning_effort"], "xhigh")

    def test_given_options_win(self):
        self.put("saguaro-glm.json", {"host": "0.0.0.0", "api_key": "k", "port": 8090})
        self.a.port = 9000
        cfg = self.setup_writes("saguaro-new.json", {"port": 9000, "host": "127.0.0.1"})
        self.assertEqual((cfg["port"], cfg["host"], cfg["api_key"]), (9000, "127.0.0.1", "k"))

    def test_first_install_changes_nothing(self):
        cfg = self.setup_writes("saguaro-new.json", {"port": 8080, "reasoning_effort": "high"})
        self.assertEqual(cfg, {"port": 8080, "reasoning_effort": "high"})

    def test_a_failed_setup_returns_none(self):
        with patch.object(maya, "_set_up", return_value=None):
            self.assertIsNone(maya.set_up(self.a, {}))


if __name__ == "__main__":
    unittest.main()
