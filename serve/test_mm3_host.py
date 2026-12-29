"""serve/test_mm3_host.py - a saguaro-mm3 config over the model host (serve/families/mm3.py).  CPU only.

The translation's whole story is checked here: every setting the setup writes (and the ones a hand-written config
may carry) is translated, the host's own way, or refused by name - never dropped in silence.  The switch's default
(PLAN-ports-server-144: saguaro-mm3 until the card tests pass; one constant flips it), the carries marker
(app/model_host/main.cpp's line, read from the file), and the server-side parity point the host path needs (the
family's sampling defaults) follow.  The last class starts the whole server with SAGUARO_MM3_HOST=1 and the toy
host standing in for saguaro-model, both ways: where the toy carries no MiniMax family the start is refused
before anything launches - in plain words, with the way back beside it (small-fixes2-144 item 5) - and where the
toy carries it (its marker appended) the server translates the config and starts the host with it.  Both are the
proof serve/server.py's loop asked the family module (it skips without MODEL_HOST_TEST_TOY).  They FAIL without
serve/server.py's loop over the families' modules, without the check, and without app/model_host/main.cpp's
marker line.
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import model_host, server  # noqa: E402
from serve.families import mm3  # noqa: E402

TOY = os.environ.get("MODEL_HOST_TEST_TOY")

# what the setup writes for a MiniMax install (write_config_mm3): the pack, the context, the conversations at
# once, the KV streaming the host slides as its own window, the drafter off, the pictures on (the pack's own
# tower), the reserve the plan prices, the learned profile and the chunk the family reads from its environment
ARGS = ["--serve", "--pack", "/m/saguaro-mm3", "--max-context", "262144", "--parallel", "2",
        "--kv-streaming", "on", "--dspark", "off", "--vision", "on", "--reserve-gb", "0.5",
        "--profile", "/m/learned.bin", "--chunk", "1024"]


class WithFolder(unittest.TestCase):
    """A folder of its own for the test, removed however the test ends (the 12-28 rule)."""

    def folder(self) -> Path:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        return d


def config(case: WithFolder, **more):
    """A MiniMax config in a folder of its own with a saguaro-model beside the engine (host_exe finds it there)."""
    d = case.folder()
    (d / "saguaro-mm3").write_bytes(b"x")
    (d / "saguaro-model").write_bytes(b"x " + mm3.CARRIES)
    cfg = {"exe": str(d / "saguaro-mm3"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
           "tokenizer": "/m/saguaro-mm3/tokenizer", "model_name": "minimax-m3.1-flash",
           "sampling": {"temperature": 1.0, "top_p": 0.95},
           "installer": {"family": "minimax", "mm3_quant": "exl3"}, **more}
    return cfg


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Mm3HostTranslation(WithFolder):
    def convert(self, cfg, args=None):
        return mm3.to_host(cfg, ARGS if args is None else args)

    def test_the_production_shape(self):
        out = self.convert(config(self))
        line = model_host.host_args(out)
        for flag, value in (("--family", "mm3"), ("--pack", "/m/saguaro-mm3"), ("--devices", "0"),
                            ("--parallel", "2"), ("--max-context", "262144"),
                            ("--session-dir", "/m/saguaro-mm3/host")):
            self.assertEqual(line[line.index(flag) + 1], value, flag)
        self.assertTrue(model_host.is_model_host(out))
        self.assertNotIn("args", out)
        self.assertEqual(out["env"][mm3.SWITCH], "1")
        self.assertEqual(out["gpu"], [0])

    def test_the_family_settings_go_as_the_environment_the_engine_reads(self):
        """(models/mm3 reads its "profile" and "chunk" settings, the environment where the config is silent:
        SAGUARO_MM3_PROFILE / _CHUNK / _STAGING - the host's config names no family settings yet.)"""
        out = self.convert(config(self))
        self.assertEqual(out["env"]["SAGUARO_MM3_PROFILE"], "/m/learned.bin")
        self.assertEqual(out["env"]["SAGUARO_MM3_CHUNK"], "1024")
        out = self.convert(config(self), ARGS + ["--staging", "64"])
        self.assertEqual(out["env"]["SAGUARO_MM3_STAGING"], "64")

    def test_the_hosts_own_way_is_said_not_dropped(self):
        out = self.convert(config(self))
        notes = dict(n.split(": ", 1) for n in out["host_notes"] if ": " in n)
        for flag in ("--serve", "--kv-streaming", "--dspark off", "--vision on", "--reserve-gb"):
            self.assertIn(flag, notes, flag)

    def test_the_layer_split_auto_is_the_engines_own_rule(self):
        out = self.convert(config(self, gpu=[0, 1]), ARGS + ["--layer-split", "auto"])
        self.assertEqual(out["devices"], [0, 1])
        self.assertTrue(any("--layer-split auto" in n for n in out["host_notes"]))
        with self.assertRaises(ValueError):
            self.convert(config(self, gpu=[0, 1]), ARGS + ["--layer-split", "18,32"])

    def test_the_kv_cache_stays_int8(self):
        out = self.convert(config(self), ARGS + ["--kv-cache", "ki8vi8"])
        self.assertTrue(any("--kv-cache" in n for n in out["host_notes"]))
        for v in ("bf16", "k16v16", "fp8"):
            with self.subTest(kv=v):
                with self.assertRaises(ValueError) as cm:
                    self.convert(config(self), ARGS + ["--kv-cache", v])
                self.assertIn("INT8", str(cm.exception))

    def test_what_the_host_does_not_do_is_refused_by_name(self):
        for extra, flag in ((["--tp", "4"], "--tp"), (["--dspark", "on"], "--dspark"),
                            (["--dspark-conf", "0.5"], "--dspark-conf"), (["--expert-profile", "/p"], "--expert-profile"),
                            (["--profile-out", "/p"], "--profile-out"), (["--kv-resident", "8"], "--kv-resident"),
                            (["--vision-gpu", "1"], "--vision-gpu"), (["--cpu-threads", "8"], "--cpu-threads"),
                            (["--ppl", "/m/x"], "--ppl"), (["--ids", "/m/ids"], "--ids"), (["--weird"], "--weird")):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError) as cm:
                    self.convert(config(self), ARGS + extra)
                self.assertIn(flag, str(cm.exception))

    def test_the_old_loops_environment_is_named(self):
        out = self.convert(config(self, env={"SAGUARO_MM3_SLOT_DIR": "/v/chats", "SAGUARO_MM3_SLOT_KEEP": "1",
                                             "SAGUARO_MM3_RAM_GB": "24"}))
        self.assertEqual(out["host_ignored"], ["SAGUARO_MM3_SLOT_DIR", "SAGUARO_MM3_SLOT_KEEP"])
        self.assertEqual(out["env"]["SAGUARO_MM3_RAM_GB"], "24")   # (the engine reads it wherever it runs)


@mock.patch.object(sys, "platform", "linux")   # (the rule of a card's host: a Mac has its own)
class Mm3HostSwitch(WithFolder):
    def setUp(self):
        self.shell = os.environ.pop(mm3.SWITCH, None)

    def tearDown(self):
        os.environ.pop(mm3.SWITCH, None)
        if self.shell is not None:
            os.environ[mm3.SWITCH] = self.shell

    def test_the_default_stays_saguaro_mm3(self):
        """(PLAN-ports-server-144: the default stays the old program until the card tests pass.)"""
        self.assertFalse(mm3.DEFAULT_HOST)
        cfg = config(self)
        self.assertFalse(mm3.wanted(cfg))
        out, why = mm3.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertEqual(why, "")

    def test_the_switch_in_the_config_or_the_shell(self):
        self.assertTrue(mm3.wanted(config(self, env={mm3.SWITCH: "1"})))
        self.assertEqual(mm3.switch(config(self, env={mm3.SWITCH: "0"})), "0")
        os.environ[mm3.SWITCH] = "1"
        self.assertTrue(mm3.wanted(config(self)))

    def test_not_a_mm3_config_is_never_moved(self):
        for exe in ("/i/build/saguaro-glm", "/i/build/saguaro-ds4", "/i/build/saguaro-hy4",
                    "/i/build/qfn/saguaro-qfn"):
            self.assertFalse(mm3.wanted({"exe": exe, "args": [], "backend": "cuda"}), exe)
        self.assertFalse(mm3.wanted(config(self, backend="metal")))
        self.assertTrue(mm3.is_mm3({"exe": "/i/build/maya-mm3.exe"}))     # (the engine's old name)

    def test_the_marker_is_in_the_hosts_source(self):
        """(serve/families/mm3.py's CARRIES and app/model_host/main.cpp's line are one contract.)"""
        src = (ROOT / "app" / "model_host" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn(mm3.CARRIES.decode(), src)
        self.assertIn("SAGUARO_HOST_MM3", src)

    def test_carries_mm3_reads_the_file(self):
        d = self.folder()
        bare = d / "saguaro-model"
        bare.write_bytes(b"ELF not carrying anything")
        self.assertFalse(mm3.carries_mm3(bare))
        full = d / "saguaro-model-full"
        full.write_bytes(b"ELF " + mm3.CARRIES + b" rest")
        self.assertTrue(mm3.carries_mm3(full))

    def test_served_refuses_to_start_rather_than_fall_back_when_asked(self):
        cfg = config(self, env={mm3.SWITCH: "1"}, args=list(ARGS) + ["--tp", "4"])
        with self.assertRaises(ValueError):
            mm3.served(cfg, cfg["args"])

    def test_served_refuses_a_host_without_the_family_when_asked(self):
        """(small-fixes2-144 item 5: SAGUARO_MM3_HOST=1 where the installed saguaro-model does not carry the MiniMax
        family - installs do not build it (saguaro.py's HOST_PAIRED): the start is refused here in plain words,
        with the way back beside it (serve/server.py's ap.error), rather than started to fail inside the engine.)"""
        d = self.folder()
        (d / "saguaro-mm3").write_bytes(b"x")
        (d / "saguaro-model").write_bytes(b"ELF not carrying the family")
        cfg = {"exe": str(d / "saguaro-mm3"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
               "installer": {"family": "minimax", "mm3_quant": "exl3"}, "env": {mm3.SWITCH: "1"}}
        with self.assertRaises(ValueError) as cm:
            mm3.served(cfg, cfg["args"])
        self.assertIn(mm3.SWITCH, str(cm.exception))
        self.assertIn("not built with the mm3 family", str(cm.exception))
        self.assertIn(str(d / "saguaro-model"), str(cm.exception))

    def test_served_says_why_when_the_host_cannot(self):
        cfg = config(self, args=list(ARGS) + ["--tp", "4"])
        with mock.patch.object(mm3, "DEFAULT_HOST", True), mock.patch.object(sys, "platform", "linux"):
            out, why = mm3.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertIn("--tp", why)

    def test_host_exe_finds_the_hosts_own(self):
        cfg = config(self)
        self.assertEqual(mm3.host_exe(cfg), str(Path(cfg["exe"]).parent / "saguaro-model"))
        d = self.folder()
        (d / "saguaro-mm3").write_bytes(b"x")
        with self.assertRaises(ValueError) as cm:
            mm3.host_exe({"exe": str(d / "saguaro-mm3")})
        self.assertIn(mm3.SWITCH, str(cm.exception))


class Mm3HostParity(unittest.TestCase):
    def test_the_familys_sampling_defaults_reach_the_host_path(self):
        """(the host branch reads HOST_DEFAULTS_KEY where the line branch reads the config's sampling block: the
        "mm3" host family's row is MiniMax's - temperature 1.0 / top_p 0.95, tools/maya_quants.py's MODEL_DEFAULTS.)"""
        cfg = {"engine": "model-host", "exe": "/i/build/saguaro-model", "family": "mm3"}
        self.assertEqual(server.host_sampling_defaults(cfg), {"temperature": 1.0, "top_p": 0.95})

    def test_the_server_loops_over_the_family_modules(self):
        for name in ("glm_host", "ds4_host", "hy4_host", "mm3_host", "ik2_host", "ling_host"):
            self.assertIn(name, server.main.__code__.co_names)
        self.assertEqual(server.HOST_DEFAULTS_KEY.get("mm3"), "minimax")


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class Mm3HostWiring(unittest.TestCase):
    def test_the_server_refuses_the_start_when_the_host_lacks_the_family(self):
        """SAGUARO_MM3_HOST=1: the toy host stands in for saguaro-model and carries no MiniMax family (installs do
        not build it: saguaro.py's HOST_PAIRED), so the start is refused before anything launches - in plain
        words, with the way back beside it (small-fixes2-144 item 5).  Without serve/server.py's loop this start
        would reach for the config's saguaro-mm3 instead; without the check it would launch the toy and fail
        inside the engine ("no family 'mm3' is registered")."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        cfg = {"exe": str(d / "saguaro-mm3"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--pack", str(d / "saguaro-mm3"), "--max-context", "4096"],
               "installer": {"family": "minimax", "mm3_quant": "exl3"},
               "tokenizer": "bytes", "model_name": "mm3-tiny",
               "log": str(d / "engine.log"), "host_exe": TOY}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_MM3_HOST="1"), cwd=str(ROOT))
            try:
                try:
                    rc = proc.wait(90)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    self.fail("the server kept running: the start was not refused")
                log = (d / "server.log").read_text()
                self.assertNotEqual(rc, 0)
                self.assertIn("SAGUARO_MM3_HOST=1 asks for the model host", log)
                self.assertIn("was not built with the mm3 family", log)
                self.assertIn("starts this config on saguaro-mm3 instead", log)   # (the way back, beside it)
                self.assertNotIn("serves this MiniMax-M3.1-Flash config", log)    # (the host was never started)
                self.assertNotIn("no family 'mm3' is registered", log)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()

    def test_the_server_moves_a_mm3_config_onto_the_host(self):
        """The carried side of the same wiring: the toy with the MiniMax marker appended stands in for a
        saguaro-model built with the family, so the check passes and the server translates the config and starts
        the host with it.  The toy registers no MiniMax family, so its own refusal - in the load's words - is the
        proof the host, not saguaro-mm3, was asked to serve."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        host = d / "saguaro-model"
        host.write_bytes(Path(TOY).read_bytes() + b" " + mm3.CARRIES)   # (an ELF keeps running with bytes after it)
        os.chmod(host, 0o755)
        cfg = {"exe": str(d / "saguaro-mm3"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--pack", str(d / "saguaro-mm3"), "--max-context", "4096"],
               "installer": {"family": "minimax", "mm3_quant": "exl3"},
               "tokenizer": "bytes", "model_name": "mm3-tiny",
               "log": str(d / "engine.log"), "host_exe": str(host)}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_MM3_HOST="1"), cwd=str(ROOT))
            try:
                health = {}
                end = time.time() + 90
                while time.time() < end and health.get("status") not in ("ok", "failed"):
                    try:
                        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                        c.request("GET", "/health")
                        health = json.loads(c.getresponse().read() or b"{}")
                    except (OSError, ValueError):
                        pass
                    time.sleep(0.3)
                log = (d / "server.log").read_text()
                self.assertIn("the model host (saguaro-model) serves this MiniMax-M3.1-Flash config", log)
                self.assertIn("no family 'mm3' is registered", log + json.dumps(health))
                self.assertEqual(health.get("status"), "failed")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()


if __name__ == "__main__":
    unittest.main()