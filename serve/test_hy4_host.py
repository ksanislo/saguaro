"""serve/test_hy4_host.py - a saguaro-hy4 config over the model host (serve/families/hy4.py).  CPU only.

The translation's whole story is checked here: every setting the setup writes (and the ones a hand-written config
may carry) is translated, the host's own way, or refused by name - never dropped in silence.  The switch's default
(PLAN-ports-server-144: saguaro-hy4 until the card tests pass; one constant flips it) - and the switch is the
engine family's own gate too (models/hy4's bind() answers SAGUARO_HY4_HOST=1 only), which the translated config
carries - the carries marker (app/model_host/main.cpp's line, read from the file), and the server-side parity point
the host path needs (the family's sampling defaults) follow.  The last class starts the whole server with
SAGUARO_HY4_HOST=1 and the toy host standing in for saguaro-model, both ways: where the toy carries no Hy4 family
the start is refused before anything launches - in plain words, with the way back beside it (small-fixes2-144
item 5) - and where the toy carries it (its marker appended) the server translates the config and starts the host
with it.  Both are the proof serve/server.py's loop asked the family module (it skips without MODEL_HOST_TEST_TOY).
They FAIL without serve/server.py's loop over the families' modules, without the check, and without
app/model_host/main.cpp's marker line.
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
from serve.families import hy4  # noqa: E402

TOY = os.environ.get("MODEL_HOST_TEST_TOY")

# what the setup writes for the measured 4x T4 layout (families/hy4.py's T4_ARGS + T4_ENV): tensor parallel over
# four cards, the chunk, the reserve, and the hot window the host path does not settle yet
T4_ARGS = ["--serve", "--pack", "/m/saguaro-hy4", "--max-context", "131072", "--tp", "4", "--chunk", "2048",
           "--reserve-gb", "0.5"]
T4_ENV = {"SAGUARO_HY4_HOT": "1", "SAGUARO_HY4_VISION_F16": "1"}
# the one card the host runs today: the same without the tensor parallel
ONE_ARGS = ["--serve", "--pack", "/m/saguaro-hy4", "--max-context", "131072", "--tp", "1", "--chunk", "2048",
            "--reserve-gb", "0.5", "--vision", "off"]


class WithFolder(unittest.TestCase):
    """A folder of its own for the test, removed however the test ends (the 12-28 rule)."""

    def folder(self) -> Path:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        return d


def config(case: WithFolder, **more):
    """A Hy4 config in a folder of its own with a saguaro-model beside the engine (host_exe finds it there)."""
    d = case.folder()
    (d / "saguaro-hy4").write_bytes(b"x")
    (d / "saguaro-model").write_bytes(b"x " + hy4.CARRIES)
    cfg = {"exe": str(d / "saguaro-hy4"), "backend": "cuda", "gpu": [0], "args": list(ONE_ARGS),
           "tokenizer": "/m/saguaro-hy4/tokenizer", "model_name": "hy4-flash",
           "sampling": {"temperature": 0.9, "top_p": 1.0},
           "installer": {"family": "hy4", "hy4_quant": "maya-s"}, **more}
    return cfg


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@mock.patch.object(sys, "platform", "linux")   # (the rule of a card's host: a Mac has its own)
class Hy4HostTranslation(WithFolder):
    def convert(self, cfg, args=None):
        return hy4.to_host(cfg, ONE_ARGS if args is None else args)

    def test_the_production_shape(self):
        out = self.convert(config(self))
        line = model_host.host_args(out)
        for flag, value in (("--family", "hy4"), ("--pack", "/m/saguaro-hy4"), ("--devices", "0"),
                            ("--max-context", "131072"),
                            ("--session-dir", "/m/saguaro-hy4/host")):
            self.assertEqual(line[line.index(flag) + 1], value, flag)
        # (two-chats-default-144: the production shape names no --parallel and the config carries no "parallel"
        #  key, so the port leaves the key out and the host's own default decides - two chats where the plan has
        #  room for two at the full context, else one)
        self.assertNotIn("parallel", out)
        self.assertNotIn("--parallel", line)
        self.assertTrue(model_host.is_model_host(out))
        self.assertNotIn("args", out)
        self.assertEqual(out["env"][hy4.SWITCH], "1")   # (the engine family's own gate: bind() answers it only)
        self.assertEqual(out["gpu"], [0])

    def test_the_hosts_own_way_is_said_not_dropped(self):
        out = self.convert(config(self))
        notes = dict(n.split(": ", 1) for n in out["host_notes"] if ": " in n)
        for flag in ("--serve", "--chunk", "--reserve-gb", "--tp 1", "--vision off"):
            self.assertIn(flag, notes, flag)
        self.assertIn("1024", notes["--chunk"])         # (the family's kChunk, named)

    def test_the_measured_four_card_layout_falls_back(self):
        """(the 4x T4 layout's SAGUARO_HY4_HOT and --tp 4 are not on the host yet: saguaro-hy4 serves it.  The
        hot window is the engine switch the family refuses at its load, so it is named first.)"""
        cfg = config(self, gpu=[0, 1, 2, 3], env=dict(T4_ENV))
        with mock.patch.object(hy4, "DEFAULT_HOST", True), mock.patch.object(sys, "platform", "linux"):
            out, why = hy4.served(cfg, T4_ARGS)
        self.assertIs(out, cfg)
        self.assertIn("SAGUARO_HY4_HOT", why)
        with self.assertRaises(ValueError):
            hy4.served({**cfg, "env": {**T4_ENV, hy4.SWITCH: "1"}}, T4_ARGS)
        # without the hot window: the tensor parallel itself is refused by name
        cfg2 = config(self, gpu=[0, 1, 2, 3])
        with mock.patch.object(hy4, "DEFAULT_HOST", True), mock.patch.object(sys, "platform", "linux"):
            out, why = hy4.served(cfg2, T4_ARGS)
        self.assertIs(out, cfg2)
        self.assertIn("--tp", why)

    def test_the_hot_window_is_named_and_the_picture_switch_without_effect(self):
        with self.assertRaises(ValueError) as cm:
            self.convert(config(self, env={"SAGUARO_HY4_HOT": "1"}))
        self.assertIn("SAGUARO_HY4_HOT", str(cm.exception))
        out = self.convert(config(self, env={"SAGUARO_HY4_VISION_F16": "1", "SAGUARO_HY4_SLOT_DIR": "/v/chats",
                                             "SAGUARO_HY4_Q4X": "0"}))
        self.assertEqual(out["host_ignored"], ["SAGUARO_HY4_SLOT_DIR", "SAGUARO_HY4_VISION_F16"])
        self.assertEqual(out["env"]["SAGUARO_HY4_Q4X"], "0")     # (the engine's CPU lane reads it wherever it runs)

    def test_what_the_host_does_not_do_is_refused_by_name(self):
        for extra, flag in ((["--tp", "4"], "--tp"), (["--mtp"], "--mtp"),
                            (["--dfly2"], "--dfly2"), (["--drafting", "auto"], "--drafting"),
                            (["--draft", "3"], "--draft"), (["--kv-streaming", "on"], "--kv-streaming"),
                            (["--kv-resident", "8"], "--kv-resident"), (["--profile", "/p"], "--profile"),
                            (["--gpu-fetch", "on"], "--gpu-fetch"), (["--main-gpu", "0"], "--main-gpu"),
                            (["--ids", "/m/ids"], "--ids"), (["--weird"], "--weird")):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError) as cm:
                    self.convert(config(self), ONE_ARGS + extra)
                self.assertIn(flag, str(cm.exception))

    def test_the_picture_switch_is_the_hosts_way_not_a_refusal(self):
        """(unit 7: --vision on and --vision off are the host's own way - a note, never a refusal; the pack's own
        tower serves pictures, mm3's shape at families/mm3.py.  ONE_ARGS carries --vision off, and options() keeps
        the last spelling, so --vision on here wins.)"""
        out = self.convert(config(self), ONE_ARGS + ["--vision", "on"])
        notes = dict(n.split(": ", 1) for n in out["host_notes"] if ": " in n)
        self.assertIn("--vision on", notes)
        self.assertIn("vision tower", notes["--vision on"])

    def test_the_gguf_is_refused_needing_its_packed_folder(self):
        d = self.folder()
        gguf = d / "hy4.gguf"
        gguf.write_bytes(b"GGUF rest")
        with self.assertRaises(ValueError) as cm:
            self.convert(config(self), ONE_ARGS[:2] + [str(gguf)] + ONE_ARGS[3:])
        self.assertIn("packed folder", str(cm.exception))

    def test_several_cards_are_refused_by_name(self):
        cfg = config(self, gpu=[0, 1])
        with self.assertRaises(ValueError) as cm:
            self.convert(cfg)
        self.assertIn("one card", str(cm.exception))


@mock.patch.object(sys, "platform", "linux")   # (the rule of a card's host: a Mac has its own)
class Hy4HostSwitch(WithFolder):
    def setUp(self):
        self.shell = os.environ.pop(hy4.SWITCH, None)

    def tearDown(self):
        os.environ.pop(hy4.SWITCH, None)
        if self.shell is not None:
            os.environ[hy4.SWITCH] = self.shell

    def test_the_default_stays_saguaro_hy4(self):
        """(PLAN-ports-server-144: the default stays the old program until the card tests pass.)"""
        self.assertFalse(hy4.DEFAULT_HOST)
        cfg = config(self)
        self.assertFalse(hy4.wanted(cfg))
        out, why = hy4.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertEqual(why, "")

    def test_the_switch_in_the_config_or_the_shell(self):
        self.assertTrue(hy4.wanted(config(self, env={hy4.SWITCH: "1"})))
        self.assertEqual(hy4.switch(config(self, env={hy4.SWITCH: "0"})), "0")
        os.environ[hy4.SWITCH] = "1"
        self.assertTrue(hy4.wanted(config(self)))

    def test_not_a_hy4_config_is_never_moved(self):
        for exe in ("/i/build/saguaro-glm", "/i/build/saguaro-ds4", "/i/build/saguaro-mm3",
                    "/i/build/qfn/saguaro-qfn"):
            self.assertFalse(hy4.wanted({"exe": exe, "args": [], "backend": "cuda"}), exe)
        self.assertFalse(hy4.wanted(config(self, backend="metal")))

    def test_the_marker_is_in_the_hosts_source(self):
        """(serve/families/hy4.py's CARRIES and app/model_host/main.cpp's line are one contract.)"""
        src = (ROOT / "app" / "model_host" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn(hy4.CARRIES.decode(), src)
        self.assertIn("SAGUARO_HOST_HY4", src)

    def test_carries_hy4_reads_the_file(self):
        d = self.folder()
        bare = d / "saguaro-model"
        bare.write_bytes(b"ELF not carrying anything")
        self.assertFalse(hy4.carries_hy4(bare))
        full = d / "saguaro-model-full"
        full.write_bytes(b"ELF " + hy4.CARRIES + b" rest")
        self.assertTrue(hy4.carries_hy4(full))

    def test_served_refuses_to_start_rather_than_fall_back_when_asked(self):
        cfg = config(self, env={hy4.SWITCH: "1"}, args=list(ONE_ARGS) + ["--mtp"])
        with self.assertRaises(ValueError):
            hy4.served(cfg, cfg["args"])

    def test_served_refuses_a_host_without_the_family_when_asked(self):
        """(small-fixes2-144 item 5: SAGUARO_HY4_HOST=1 where the installed saguaro-model does not carry the Hy4
        family - installs do not build it (saguaro.py's HOST_PAIRED): the start is refused here in plain words,
        with the way back beside it (serve/server.py's ap.error), rather than started to fail inside the engine.)"""
        d = self.folder()
        (d / "saguaro-hy4").write_bytes(b"x")
        (d / "saguaro-model").write_bytes(b"ELF not carrying the family")
        cfg = {"exe": str(d / "saguaro-hy4"), "backend": "cuda", "gpu": [0], "args": list(ONE_ARGS),
               "installer": {"family": "hy4", "hy4_quant": "maya-s"}, "env": {hy4.SWITCH: "1"}}
        with self.assertRaises(ValueError) as cm:
            hy4.served(cfg, cfg["args"])
        self.assertIn(hy4.SWITCH, str(cm.exception))
        self.assertIn("not built with the hy4 family", str(cm.exception))
        self.assertIn(str(d / "saguaro-model"), str(cm.exception))

    def test_served_says_why_when_the_host_cannot(self):
        cfg = config(self, args=list(ONE_ARGS) + ["--mtp"])
        with mock.patch.object(hy4, "DEFAULT_HOST", True), mock.patch.object(sys, "platform", "linux"):
            out, why = hy4.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertIn("--mtp", why)

    def test_host_exe_finds_the_hosts_own(self):
        cfg = config(self)
        self.assertEqual(hy4.host_exe(cfg), str(Path(cfg["exe"]).parent / "saguaro-model"))
        d = self.folder()
        (d / "saguaro-hy4").write_bytes(b"x")
        with self.assertRaises(ValueError) as cm:
            hy4.host_exe({"exe": str(d / "saguaro-hy4")})
        self.assertIn(hy4.SWITCH, str(cm.exception))


class Hy4HostParity(unittest.TestCase):
    def test_the_familys_sampling_defaults_reach_the_host_path(self):
        """(the host branch reads HOST_DEFAULTS_KEY where the line branch reads the config's sampling block: Hy4's
        row is the model's own numbers, temperature 0.9 / top_p 1.0 - tools/maya_quants.py's MODEL_DEFAULTS.)"""
        cfg = {"engine": "model-host", "exe": "/i/build/saguaro-model", "family": "hy4"}
        self.assertEqual(server.host_sampling_defaults(cfg), {"temperature": 0.9, "top_p": 1.0})

    def test_the_server_loops_over_the_family_modules(self):
        for name in ("glm_host", "ds4_host", "hy4_host", "mm3_host", "ik2_host", "ling_host"):
            self.assertIn(name, server.main.__code__.co_names)
        self.assertEqual(server.HOST_DEFAULTS_KEY.get("hy4"), "hy4")


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class Hy4HostWiring(unittest.TestCase):
    def test_the_server_refuses_the_start_when_the_host_lacks_the_family(self):
        """SAGUARO_HY4_HOST=1: the toy host stands in for saguaro-model and carries no Hy4 family (installs do not
        build it: saguaro.py's HOST_PAIRED), so the start is refused before anything launches - in plain words,
        with the way back beside it (small-fixes2-144 item 5).  Without serve/server.py's loop this start would
        reach for the config's saguaro-hy4 instead; without the check it would launch the toy and fail inside the
        engine ("no family 'hy4' is registered")."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        cfg = {"exe": str(d / "saguaro-hy4"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--pack", str(d / "saguaro-hy4"), "--max-context", "4096", "--tp", "1"],
               "installer": {"family": "hy4", "hy4_quant": "maya-s"},
               "tokenizer": "bytes", "model_name": "hy4-tiny",
               "log": str(d / "engine.log"), "host_exe": TOY}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as f:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=f, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_HY4_HOST="1"), cwd=str(ROOT))
            try:
                try:
                    rc = proc.wait(90)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    self.fail("the server kept running: the start was not refused")
                log = (d / "server.log").read_text()
                self.assertNotEqual(rc, 0)
                self.assertIn("SAGUARO_HY4_HOST=1 asks for the model host", log)
                self.assertIn("was not built with the hy4 family", log)
                self.assertIn("starts this config on saguaro-hy4 instead", log)   # (the way back, beside it)
                self.assertNotIn("serves this Hy4-Flash config", log)             # (the host was never started)
                self.assertNotIn("no family 'hy4' is registered", log)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()

    def test_the_server_moves_a_hy4_config_onto_the_host(self):
        """The carried side of the same wiring: the toy with the Hy4 marker appended stands in for a saguaro-model
        built with the family, so the check passes and the server translates the config and starts the host with
        it.  The toy registers no Hy4 family, so its own refusal - in the load's words - is the proof the host,
        not saguaro-hy4, was asked to serve."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        host = d / "saguaro-model"
        host.write_bytes(Path(TOY).read_bytes() + b" " + hy4.CARRIES)   # (an ELF keeps running with bytes after it)
        os.chmod(host, 0o755)
        cfg = {"exe": str(d / "saguaro-hy4"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--pack", str(d / "saguaro-hy4"), "--max-context", "4096", "--tp", "1"],
               "installer": {"family": "hy4", "hy4_quant": "maya-s"},
               "tokenizer": "bytes", "model_name": "hy4-tiny",
               "log": str(d / "engine.log"), "host_exe": str(host)}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as f:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=f, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_HY4_HOST="1"), cwd=str(ROOT))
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
                self.assertIn("the model host (saguaro-model) serves this Hy4-Flash config", log)
                self.assertIn("no family 'hy4' is registered", log + json.dumps(health))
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