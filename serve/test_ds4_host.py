"""serve/test_ds4_host.py - a saguaro-ds4 config over the model host (serve/families/ds4.py).  CPU only.

The translation's whole story is checked here: every setting the setup writes (and the ones a hand-written config
may carry) is translated, the host's own way, or refused by name - never dropped in silence.  The switch's default
(PLAN-ports-server-144: saguaro-ds4 until the card tests pass; one constant flips it), the carries marker
(app/model_host/main.cpp's line, read from the file), and the server-side parity point the host path needs (the
family's sampling defaults) follow.  The last class starts the whole server with SAGUARO_DS4_HOST=1 and the toy
host standing in for saguaro-model, both ways: where the toy carries no DS4 family the start is refused before
anything launches - in plain words, with the way back beside it (small-fixes2-144 item 5) - and where the toy
carries it (its marker appended) the server translates the config and starts the host with it.  Both are the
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
from serve.families import ds4  # noqa: E402

TOY = os.environ.get("MODEL_HOST_TEST_TOY")

# what the setup writes for a DeepSeek install (write_config_ds4): the pack, the context, --tp 1 on one card, the
# thread lane the host does not run, the drafter off, the pictures off, the reserve the plan prices, and the
# install's own learned profile the host reads at the pack's path
ARGS = ["--serve", "--pack", "/m/maya-ds4", "--max-context", "262144", "--tp", "1", "--threads", "on",
        "--dspark", "none", "--vision", "off", "--reserve-mib", "512", "--expert-profile", "/s/expert-profile.bin"]


class WithFolder(unittest.TestCase):
    """A folder of its own for the test, removed however the test ends (the 12-28 rule)."""

    def folder(self) -> Path:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        return d


def config(case: WithFolder, **more):
    """A DeepSeek config in a folder of its own with a saguaro-model beside the engine (host_exe finds it there)."""
    d = case.folder()
    (d / "saguaro-ds4").write_bytes(b"x")
    (d / "saguaro-model").write_bytes(b"x " + ds4.CARRIES)
    cfg = {"exe": str(d / "saguaro-ds4"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
           "tokenizer": "/m/maya-ds4/tokenizer", "model_name": "deepseek-v4.1-flash",
           "sampling": {"temperature": 1.0, "top_p": 1.0},
           "installer": {"family": "deepseek", "ds4_quant": "exl3"}, **more}
    return cfg


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Ds4HostTranslation(WithFolder):
    def convert(self, cfg, args=None):
        return ds4.to_host(cfg, ARGS if args is None else args)

    def test_the_production_shape(self):
        out = self.convert(config(self))
        line = model_host.host_args(out)
        for flag, value in (("--family", "ds4"), ("--pack", "/m/maya-ds4"), ("--devices", "0"),
                            ("--max-context", "262144"),
                            ("--session-dir", "/m/saguaro-ds4/host")):
            self.assertEqual(line[line.index(flag) + 1], value, flag)
        # (two-chats-default-144: the production shape names no --parallel and the config carries no "parallel"
        #  key, so the port leaves the key out and the host's own default decides - two chats where the plan has
        #  room for two at the full context, else one)
        self.assertNotIn("parallel", out)
        self.assertNotIn("--parallel", line)
        self.assertTrue(model_host.is_model_host(out))
        self.assertNotIn("args", out)
        self.assertEqual(out["env"][ds4.SWITCH], "1")
        self.assertEqual(out["gpu"], [0])

    def test_the_hosts_own_way_is_said_not_dropped(self):
        out = self.convert(config(self))
        notes = dict(n.split(": ", 1) for n in out["host_notes"] if ": " in n)
        for flag in ("--serve", "--threads", "--reserve-mib", "--dspark none", "--vision off",
                     "--expert-profile", "--tp 1"):
            self.assertIn(flag, notes, flag)

    def test_tensor_parallel_is_refused_but_several_cards_split(self):
        with self.assertRaises(ValueError) as cm:
            self.convert(config(self), ARGS[:5] + ["--tp", "2"] + ARGS[7:])
        self.assertIn("--tp", str(cm.exception))
        # (ds4-layer-split-145 step 4: several cards are a layer split now, not a refusal - the host's plan cuts
        #  the family's per-layer costs over the named cards, and --devices names them to the host)
        out = self.convert(config(self, gpu=[0, 1]))
        self.assertEqual(out["devices"], [0, 1])
        line = model_host.host_args(out)
        self.assertEqual(line[line.index("--devices") + 1], "0,1")

    def test_ernie_is_refused_by_name(self):
        cfg = config(self, installer={"family": "deepseek", "ds4_quant": "ernie-s"})
        with self.assertRaises(ValueError) as cm:
            self.convert(cfg)
        self.assertIn("ERNIE", str(cm.exception))

    def test_what_the_host_does_not_do_is_refused_by_name(self):
        for extra, flag in ((["--cpu-threads", "8"], "--cpu-threads"), (["--ids", "/m/ids"], "--ids"),
                            (["--weird"], "--weird")):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError) as cm:
                    self.convert(config(self), ARGS + extra)
                self.assertIn(flag, str(cm.exception))

    def test_the_experts_store_flags_are_family_settings(self):
        """(ds4-tiers-145 step 1, DS4-ON-HOST.md unit 7: --mmap-experts / --ssd-cache / --ssd-policy are the
        family's settings now, with the engine's own meaning - the value goes on as it was given, the family
        reads it at the load (models/ds4/ds4_settings.hpp).)"""
        out = self.convert(config(self), ARGS + ["--mmap-experts", "auto", "--ssd-cache", "40",
                                                 "--ssd-policy", "lfu"])
        self.assertEqual(out["env"]["SAGUARO_DS4_MMAP_EXPERTS"], "auto")
        self.assertEqual(out["env"]["SAGUARO_DS4_SSD_CACHE"], "40")
        self.assertEqual(out["env"]["SAGUARO_DS4_SSD_POLICY"], "lfu")
        notes = dict(n.split(": ", 1) for n in out["host_notes"] if ": " in n)
        for flag in ("--mmap-experts auto", "--ssd-cache 40", "--ssd-policy lfu"):
            self.assertIn(flag, notes, flag)
        # the engine's flag's own values, as the setup writes them (saguaro.py's --ssd-cache auto on a HIP box)
        out = self.convert(config(self), ARGS + ["--ssd-cache", "auto", "--mmap-experts", "off"])
        self.assertEqual(out["env"]["SAGUARO_DS4_SSD_CACHE"], "auto")
        self.assertEqual(out["env"]["SAGUARO_DS4_MMAP_EXPERTS"], "off")

    def test_vision_is_translated_not_refused(self):
        """(ds4-pictures-144 unit 6: the host serves the pack's own vision tower, so --vision is translated, not
        refused: on -> a note that the host serves the pack's tower; off -> a note that it loads the pack's tower
        when the pack has one.  Neither sets a config key - the tower stands or falls with the pack (models/ds4/
        ds4_pack.hpp's read of the vision.* keys), as mm3's does (serve/families/mm3.py).)"""
        out = self.convert(config(self), ARGS[:11] + ["--vision", "on"] + ARGS[13:])
        self.assertIn("--vision on:", " ".join(out["host_notes"]))
        self.assertTrue(model_host.is_model_host(out))
        out = self.convert(config(self), ARGS[:11] + ["--vision", "off"] + ARGS[13:])
        self.assertIn("--vision off:", " ".join(out["host_notes"]))

    def test_dspark_is_translated_not_refused(self):
        """(ds4-joined-144 item 4: the host does drafting, so --dspark is translated, not refused: on -> the pack's
        drafter env and the window's width (model_host carries it as --draft); off -> the drafter loaded, nothing
        offered; none -> no drafter planned; --dspark-conf is the host's own way, named beside it.)"""
        out = self.convert(config(self), ARGS[:9] + ["--dspark", "on"] + ARGS[11:])
        self.assertEqual(out["env"]["SAGUARO_DS4_HOST_DRAFT"], "1")
        self.assertEqual(out["draft"], ds4.DRAFT_WIDTH)
        line = model_host.host_args(out)
        self.assertEqual(line[line.index("--draft") + 1], str(ds4.DRAFT_WIDTH))
        self.assertIn("--dspark on:", " ".join(out["host_notes"]))
        out = self.convert(config(self), ARGS[:9] + ["--dspark", "off"] + ARGS[11:])
        self.assertEqual(out["env"]["SAGUARO_DS4_HOST_DRAFT"], "1")
        self.assertNotIn("draft", out)
        self.assertIn("--dspark off:", " ".join(out["host_notes"]))
        out = self.convert(config(self))                       # (the production shape: --dspark none)
        self.assertNotIn("SAGUARO_DS4_HOST_DRAFT", out["env"])
        self.assertNotIn("draft", out)
        out = self.convert(config(self), list(ARGS) + ["--dspark-conf", "0.5"])
        self.assertIn("--dspark-conf:", " ".join(out["host_notes"]))

    def test_the_engine_environment_goes_along_and_the_old_loops_is_named(self):
        out = self.convert(config(self, env={"SAGUARO_DS4_LAND": "32", "SAGUARO_DS4_SLOT_DIR": "/v/chats",
                                             "SAGUARO_DS4_SLOT_KEEP": "1", "SAGUARO_DS4_DRAFT_COST": "1"}))
        self.assertEqual(out["env"]["SAGUARO_DS4_LAND"], "32")     # (the engine reads it wherever it runs)
        self.assertEqual(out["host_ignored"], ["SAGUARO_DS4_DRAFT_COST", "SAGUARO_DS4_SLOT_DIR",
                                               "SAGUARO_DS4_SLOT_KEEP"])

    def test_expert_parallel_is_named(self):
        with self.assertRaises(ValueError) as cm:
            self.convert(config(self, env={"SAGUARO_DS4_EP": "1", "SAGUARO_DS4_EP_PAIRS": "0-1"}))
        self.assertIn("SAGUARO_DS4_EP", str(cm.exception))


@mock.patch.object(sys, "platform", "linux")   # (the rule of a card's host: a Mac has its own)
class Ds4HostSwitch(WithFolder):
    def setUp(self):
        self.shell = os.environ.pop(ds4.SWITCH, None)

    def tearDown(self):
        os.environ.pop(ds4.SWITCH, None)
        if self.shell is not None:
            os.environ[ds4.SWITCH] = self.shell

    def test_the_default_stays_saguaro_ds4(self):
        """(PLAN-ports-server-144: the default stays the old program until the card tests pass.)"""
        self.assertFalse(ds4.DEFAULT_HOST)
        cfg = config(self)
        self.assertFalse(ds4.wanted(cfg))
        out, why = ds4.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertEqual(why, "")

    def test_the_switch_in_the_config_or_the_shell(self):
        self.assertTrue(ds4.wanted(config(self, env={ds4.SWITCH: "1"})))
        self.assertEqual(ds4.switch(config(self, env={ds4.SWITCH: "0"})), "0")
        os.environ[ds4.SWITCH] = "1"
        self.assertTrue(ds4.wanted(config(self)))

    def test_not_a_ds4_config_is_never_moved(self):
        for exe in ("/i/build/saguaro-glm", "/i/build/saguaro-hy4", "/i/build/saguaro-mm3",
                    "/i/build/qfn/saguaro-qfn"):
            self.assertFalse(ds4.wanted({"exe": exe, "args": [], "backend": "cuda"}), exe)
        self.assertFalse(ds4.wanted(config(self, backend="metal")))
        self.assertTrue(ds4.is_ds4({"exe": "/i/build/strata-ds4"}))     # (the engine's old names)

    def test_the_marker_is_in_the_hosts_source(self):
        """(serve/families/ds4.py's CARRIES and app/model_host/main.cpp's line are one contract.)"""
        src = (ROOT / "app" / "model_host" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn(ds4.CARRIES.decode(), src)
        self.assertIn("SAGUARO_HOST_DS4", src)

    def test_carries_ds4_reads_the_file(self):
        d = self.folder()
        bare = d / "saguaro-model"
        bare.write_bytes(b"ELF not carrying anything")
        self.assertFalse(ds4.carries_ds4(bare))
        full = d / "saguaro-model-full"
        full.write_bytes(b"ELF " + ds4.CARRIES + b" rest")
        self.assertTrue(ds4.carries_ds4(full))

    def test_served_refuses_to_start_rather_than_fall_back_when_asked(self):
        cfg = config(self, env={ds4.SWITCH: "1"}, args=list(ARGS) + ["--cpu-threads", "8"])
        with self.assertRaises(ValueError):
            ds4.served(cfg, cfg["args"])

    def test_served_refuses_a_host_without_the_family_when_asked(self):
        """(small-fixes2-144 item 5: SAGUARO_DS4_HOST=1 where the installed saguaro-model does not carry the DS4
        family - installs do not build it (saguaro.py's HOST_PAIRED): the start is refused here in plain words,
        with the way back beside it (serve/server.py's ap.error), rather than started to fail inside the engine.)"""
        d = self.folder()
        (d / "saguaro-ds4").write_bytes(b"x")
        (d / "saguaro-model").write_bytes(b"ELF not carrying the family")
        cfg = {"exe": str(d / "saguaro-ds4"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
               "installer": {"family": "deepseek", "ds4_quant": "exl3"}, "env": {ds4.SWITCH: "1"}}
        with self.assertRaises(ValueError) as cm:
            ds4.served(cfg, cfg["args"])
        self.assertIn(ds4.SWITCH, str(cm.exception))
        self.assertIn("not built with the ds4 family", str(cm.exception))
        self.assertIn(str(d / "saguaro-model"), str(cm.exception))

    def test_served_says_why_when_the_host_cannot(self):
        cfg = config(self, args=list(ARGS) + ["--cpu-threads", "8"])
        with mock.patch.object(ds4, "DEFAULT_HOST", True), mock.patch.object(sys, "platform", "linux"):
            out, why = ds4.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertIn("--cpu-threads", why)

    def test_host_exe_finds_the_hosts_own(self):
        cfg = config(self)
        self.assertEqual(ds4.host_exe(cfg), str(Path(cfg["exe"]).parent / "saguaro-model"))
        d = self.folder()
        (d / "saguaro-ds4").write_bytes(b"x")
        with self.assertRaises(ValueError) as cm:
            ds4.host_exe({"exe": str(d / "saguaro-ds4")})
        self.assertIn(ds4.SWITCH, str(cm.exception))


class Ds4HostParity(unittest.TestCase):
    def test_the_familys_sampling_defaults_reach_the_host_path(self):
        """(the host branch reads HOST_DEFAULTS_KEY where the line branch reads the config's sampling block: the
        "ds4" host family's row is DeepSeek's - temperature 1.0 / top_p 1.0, tools/maya_quants.py's MODEL_DEFAULTS.)"""
        cfg = {"engine": "model-host", "exe": "/i/build/saguaro-model", "family": "ds4"}
        self.assertEqual(server.host_sampling_defaults(cfg), {"temperature": 1.0, "top_p": 1.0})

    def test_the_server_loops_over_the_family_modules(self):
        for name in ("glm_host", "ds4_host", "hy4_host", "mm3_host", "ik2_host", "ling_host"):
            self.assertIn(name, server.main.__code__.co_names)
        self.assertEqual(server.HOST_DEFAULTS_KEY.get("ds4"), "deepseek")


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class Ds4HostWiring(unittest.TestCase):
    def test_the_server_refuses_the_start_when_the_host_lacks_the_family(self):
        """SAGUARO_DS4_HOST=1: the toy host stands in for saguaro-model and carries no DS4 family (installs do not
        build it: saguaro.py's HOST_PAIRED), so the start is refused before anything launches - in plain words,
        with the way back beside it (small-fixes2-144 item 5).  Without serve/server.py's loop this start would
        reach for the config's saguaro-ds4 instead; without the check it would launch the toy and fail inside the
        engine ("no family 'ds4' is registered")."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        cfg = {"exe": str(d / "saguaro-ds4"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--pack", str(d / "maya-ds4"), "--max-context", "4096", "--tp", "1"],
               "installer": {"family": "deepseek", "ds4_quant": "exl3"},
               "tokenizer": "bytes", "model_name": "ds4-tiny",
               "log": str(d / "engine.log"), "host_exe": TOY}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_DS4_HOST="1"), cwd=str(ROOT))
            try:
                try:
                    rc = proc.wait(90)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    self.fail("the server kept running: the start was not refused")
                log = (d / "server.log").read_text()
                self.assertNotEqual(rc, 0)
                self.assertIn("SAGUARO_DS4_HOST=1 asks for the model host", log)
                self.assertIn("was not built with the ds4 family", log)
                self.assertIn("starts this config on saguaro-ds4 instead", log)   # (the way back, beside it)
                self.assertNotIn("serves this DeepSeek-V4.1-Flash config", log)   # (the host was never started)
                self.assertNotIn("no family 'ds4' is registered", log)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()

    def test_the_server_moves_a_ds4_config_onto_the_host(self):
        """The carried side of the same wiring: the toy with the DS4 marker appended stands in for a saguaro-model
        built with the family, so the check passes and the server translates the config and starts the host with
        it.  The toy registers no DS4 family, so its own refusal - in the load's words - is the proof the host,
        not saguaro-ds4, was asked to serve."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        host = d / "saguaro-model"
        host.write_bytes(Path(TOY).read_bytes() + b" " + ds4.CARRIES)   # (an ELF keeps running with bytes after it)
        os.chmod(host, 0o755)
        cfg = {"exe": str(d / "saguaro-ds4"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--pack", str(d / "maya-ds4"), "--max-context", "4096", "--tp", "1"],
               "installer": {"family": "deepseek", "ds4_quant": "exl3"},
               "tokenizer": "bytes", "model_name": "ds4-tiny",
               "log": str(d / "engine.log"), "host_exe": str(host)}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_DS4_HOST="1"), cwd=str(ROOT))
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
                self.assertIn("the model host (saguaro-model) serves this DeepSeek-V4.1-Flash config", log)
                self.assertIn("no family 'ds4' is registered", log + json.dumps(health))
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