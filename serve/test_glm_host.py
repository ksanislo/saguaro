"""serve/test_glm_host.py - a saguaro-glm config over the model host (serve/families/glm.py).  CPU only.

The translation's whole story is checked here: every setting the setup writes (and the ones a hand-written config
may carry) is translated, the host's own way, or refused by name - never dropped in silence.  The switch's default
(PLAN-ports-server-144: saguaro-glm until the card tests pass; one constant flips it), the carries marker
(app/model_host/main.cpp's line, read from the file), and the server-side parity point the host path needs (the
family's sampling defaults) follow.  The last class starts the whole server with SAGUARO_GLM_HOST=1 and the toy
host standing in for saguaro-model, both ways: where the toy carries no GLM family the start is refused before
anything launches - in plain words, with the way back beside it (small-fixes2-144 item 5) - and where the toy
carries it (its marker appended) the server translates the config and starts the host with it.  Both are the
proof serve/server.py's loop asked the family module (it skips without MODEL_HOST_TEST_TOY, as
serve/test_model_host.py's do).  They FAIL without serve/server.py's loop over the families' modules, without
the check, and without app/model_host/main.cpp's marker line - the proof the plan asks for.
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
from serve.families import glm  # noqa: E402

TOY = os.environ.get("MODEL_HOST_TEST_TOY")

# what the setup writes for a GLM install (write_config): the pack, the context, the auto expert cache and prompt
# chunk, the KV streaming the host keeps in its own state parts, and the VRAM reserve the plan prices
ARGS = ["--serve", "--glm-pack", "/m/pack", "--max-context", "131072", "--expert-cache", "auto",
        "--prefill", "auto", "--kv-streaming", "on", "--vram-reserve-mib", "512"]


class WithFolder(unittest.TestCase):
    """A folder of its own for the test, removed however the test ends (the 12-28 rule)."""

    def folder(self) -> Path:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        return d


def config(case: WithFolder, **more):
    """A GLM config in a folder of its own with a saguaro-model beside the engine (host_exe finds it there)."""
    d = case.folder()
    (d / "saguaro-glm").write_bytes(b"x")
    (d / "saguaro-model").write_bytes(b"x " + glm.CARRIES)
    cfg = {"exe": str(d / "saguaro-glm"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
           "tokenizer": "/m/pack/tokenizer", "model_name": "GLM-5.3-Flash",
           "sampling": {"temperature": 1.0, "top_p": 0.95}, "installer": {}, **more}
    return cfg


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class GlmHostTranslation(WithFolder):
    def convert(self, cfg, args=None):
        return glm.to_host(cfg, ARGS if args is None else args)

    def test_the_production_shape(self):
        out = self.convert(config(self))
        line = model_host.host_args(out)
        for flag, value in (("--family", "glm"), ("--pack", "/m/pack"), ("--devices", "0"),
                            ("--max-context", "131072"),
                            ("--session-dir", "/m/saguaro-glm/host")):
            self.assertEqual(line[line.index(flag) + 1], value, flag)
        # (two-chats-default-144: the production shape names no --parallel and the config carries no "parallel"
        #  key, so the port leaves the key out and the host's own default decides - two chats where the plan has
        #  room for two at the full context, else one)
        self.assertNotIn("parallel", out)
        self.assertNotIn("--parallel", line)
        self.assertTrue(model_host.is_model_host(out))
        self.assertNotIn("args", out)                       # (the host's flags are the config's keys)
        self.assertEqual(out["env"][glm.SWITCH], "1")
        self.assertEqual(out["gpu"], [0])                   # (the physical cards stay for the server's child_env)

    def test_the_auto_settings_are_the_hosts_own_way(self):
        out = self.convert(config(self))
        notes = dict(n.split(": ", 1) for n in out["host_notes"] if ": " in n)
        for flag in ("--serve", "--expert-cache auto", "--prefill auto", "--kv-streaming", "--vram-reserve-mib"):
            self.assertIn(flag, notes, flag)

    def test_the_int8_kv_goes_to_the_environment_the_family_reads(self):
        out = self.convert(config(self), ARGS + ["--kv", "int8"])
        self.assertEqual(out["env"]["SAGUARO_GLM_KV_INT8"], "1")
        self.assertNotIn("kv", self.convert(config(self)))  # (absent: the host's f16 default)
        with self.assertRaises(ValueError):
            self.convert(config(self), ARGS + ["--kv", "bf16"])

    def test_a_hand_layer_split_is_the_hosts_layout(self):
        out = self.convert(config(self, gpu=[0, 1]), ARGS + ["--layer-split", "18,32"])
        self.assertEqual(out["devices"], [0, 1])
        self.assertEqual(out["layout"], "18,32")
        out = self.convert(config(self, gpu=[0, 1]), ARGS + ["--layer-split", "auto"])
        self.assertTrue(any("--layer-split auto" in n for n in out["host_notes"]))

    def test_what_the_host_does_not_do_is_refused_by_name(self):
        for extra, flag in ((["--dflash", "/m/d"], "--dflash"), (["--expert-profile", "/p"], "--expert-profile"),
                            (["--expert-profile-save", "/p"], "--expert-profile-save"),
                            (["--expert-cache", "200"], "--expert-cache"), (["--prefill", "32768"], "--prefill"),
                            (["--weird"], "--weird")):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError) as cm:
                    self.convert(config(self), ARGS + extra)
                self.assertIn(flag, str(cm.exception))

    def test_pictures_go_to_the_hosts_mmproj_and_vision_exe(self):
        """(glm-pictures-144 unit 6: the host serves pictures by the config's mmproj / vision_exe keys, so the
        config's "vision" entry and --vision-mmproj are translated, not refused - REPORT-glm-pictures-144.md.)"""
        out = self.convert(config(self, vision={"exe": "/v/vision", "mmproj": "/m/mm.gguf"}))
        self.assertEqual(out["mmproj"], "/m/mm.gguf")
        self.assertEqual(out["vision_exe"], "/v/vision")
        out = self.convert(config(self), ARGS + ["--vision", "--vision-mmproj", "/m/mm.gguf"])
        self.assertEqual(out["mmproj"], "/m/mm.gguf")
        notes = dict(n.split(": ", 1) for n in out["host_notes"] if ": " in n)
        self.assertIn("--vision", notes)
        self.assertTrue(any(n.startswith("--vision-mmproj") for n in out["host_notes"]))

    def test_the_kv_resident_window_becomes_the_hosts_window(self):
        """(glm-kvwindow-144 unit 5: the host's windowed K/V part is its streaming, so the old --kv-resident window
        becomes the config's kv_window; the engine's own SAGUARO_GLM_KV_RESIDENT knob stays refused.)"""
        out = self.convert(config(self), ARGS + ["--kv-resident", "8"])
        self.assertEqual(out["kv_window"], 8)
        self.assertIn("--kv-resident: ", " ".join(out["host_notes"]))
        self.assertNotIn("kv_window", self.convert(config(self)))   # (absent: the host's own auto rule)
        with self.assertRaises(ValueError):
            self.convert(config(self), ARGS + ["--kv-resident", "x"])   # (a whole number is expected)

    def test_mtp_drafts_go_to_the_hosts_drafter(self):
        """(glm-draft unit 4: the host's drafter is the pack's MTP / NextN block.  --mtp names it; --spec caps the
        verify window - the old --spec is the window's width in tokens, the host's draft the drafts it carries.)"""
        out = self.convert(config(self), ARGS + ["--mtp", "/m/mtp.gguf"])
        self.assertEqual(out["mtp_pack"], "/m/mtp.gguf")
        out = self.convert(config(self), ARGS + ["--spec", "8"])
        self.assertEqual(out["draft"], 7)                       # (the window's width 8 carries 7 drafts)
        out = self.convert(config(self), ARGS + ["--spec", "1"])
        self.assertNotIn("draft", out)                          # (a window below 2 tokens drafts nothing)
        self.assertNotIn("mtp_pack", self.convert(config(self)))   # (absent: the host probes mtp-<pack> itself)

    def test_the_engine_environment_goes_along_and_the_old_loops_is_named(self):
        out = self.convert(config(self, env={"SAGUARO_GLM_RAM_GB": "24", "SAGUARO_GLM_SLOT_DIR": "/v/chats",
                                             "SAGUARO_GLM_SLOT_KEEP": "1"}))
        self.assertEqual(out["env"]["SAGUARO_GLM_RAM_GB"], "24")   # (the engine reads it wherever it runs)
        self.assertEqual(out["host_ignored"], ["SAGUARO_GLM_SLOT_DIR", "SAGUARO_GLM_SLOT_KEEP"])

    def test_the_switches_the_family_refuses_at_its_bind_are_named_here(self):
        for k in ("SAGUARO_GLM_SLOW", "SAGUARO_GLM_DFLASH", "SAGUARO_GLM_EXPERT_HELPER",
                  "SAGUARO_GLM_KV_RESIDENT", "SAGUARO_GLM_SEQS"):
            with self.subTest(env=k):
                with self.assertRaises(ValueError) as cm:
                    self.convert(config(self, env={k: "1"}))
                self.assertIn(k, str(cm.exception))


@mock.patch.object(sys, "platform", "linux")   # (the rule of a card's host: a Mac has its own)
class GlmHostSwitch(WithFolder):
    def setUp(self):
        self.shell = os.environ.pop(glm.SWITCH, None)

    def tearDown(self):
        os.environ.pop(glm.SWITCH, None)
        if self.shell is not None:
            os.environ[glm.SWITCH] = self.shell

    def test_the_default_stays_saguaro_glm(self):
        """(PLAN-ports-server-144: the default stays the old program until the card tests pass.)"""
        self.assertFalse(glm.DEFAULT_HOST)
        cfg = config(self)
        self.assertFalse(glm.wanted(cfg))
        out, why = glm.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertEqual(why, "")

    def test_the_switch_in_the_config_or_the_shell(self):
        self.assertTrue(glm.wanted(config(self, env={glm.SWITCH: "1"})))
        self.assertEqual(glm.switch(config(self, env={glm.SWITCH: "0"})), "0")
        self.assertEqual(glm.switch(config(self, env={glm.SWITCH: "yes"})), "0")   # (anything not 1 is 0)
        os.environ[glm.SWITCH] = "1"
        self.assertTrue(glm.wanted(config(self)))

    def test_not_a_glm_config_is_never_moved(self):
        for exe in ("/i/build/saguaro-ds4", "/i/build/saguaro-hy4", "/i/build/saguaro-mm3",
                    "/i/build/saguaro-ik2", "/i/build/qfn/saguaro-qfn"):
            self.assertFalse(glm.wanted({"exe": exe, "args": [], "backend": "cuda"}), exe)
        self.assertFalse(glm.wanted(config(self, backend="metal")))
        self.assertTrue(glm.is_glm({"exe": "/i/build/maya"}))            # (the pre-rename engine's name)

    def test_the_one_constant_flips_it_where_the_host_carries_the_family(self):
        d = self.folder()
        (d / "saguaro-glm").write_bytes(b"x")
        host = d / "saguaro-model"
        cfg = {"exe": str(d / "saguaro-glm"), "backend": "cuda", "gpu": [0], "args": list(ARGS)}
        host.write_bytes(b"no marker here")
        with mock.patch.object(glm, "DEFAULT_HOST", True), mock.patch.object(sys, "platform", "linux"):
            self.assertFalse(glm.wanted(cfg))
            host.write_bytes(b"x " + glm.CARRIES)
            self.assertTrue(glm.wanted(cfg))

    def test_carries_glm_reads_the_file(self):
        d = self.folder()
        bare = d / "saguaro-model"
        bare.write_bytes(b"ELF not carrying anything")
        self.assertFalse(glm.carries_glm(bare))
        full = d / "saguaro-model-full"
        full.write_bytes(b"ELF " + glm.CARRIES + b" rest")
        self.assertTrue(glm.carries_glm(full))
        self.assertFalse(glm.carries_glm(d / "nowhere"))

    def test_the_marker_is_in_the_hosts_source(self):
        """(serve/families/glm.py's CARRIES and app/model_host/main.cpp's line are one contract.)"""
        src = (ROOT / "app" / "model_host" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn(glm.CARRIES.decode(), src)
        self.assertIn("SAGUARO_HOST_GLM", src)

    def test_served_refuses_to_start_rather_than_fall_back_when_asked(self):
        cfg = config(self, env={glm.SWITCH: "1"}, args=list(ARGS) + ["--dflash", "/m/d"])
        with self.assertRaises(ValueError):
            glm.served(cfg, cfg["args"])

    def test_served_refuses_a_host_without_the_family_when_asked(self):
        """(small-fixes2-144 item 5: SAGUARO_GLM_HOST=1 where the installed saguaro-model does not carry the GLM
        family - installs do not build it (saguaro.py's HOST_PAIRED): the start is refused here in plain words,
        with the way back beside it (serve/server.py's ap.error), rather than started to fail inside the engine.)"""
        d = self.folder()
        (d / "saguaro-glm").write_bytes(b"x")
        (d / "saguaro-model").write_bytes(b"ELF not carrying the family")
        cfg = {"exe": str(d / "saguaro-glm"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
               "env": {glm.SWITCH: "1"}}
        with self.assertRaises(ValueError) as cm:
            glm.served(cfg, cfg["args"])
        self.assertIn(glm.SWITCH, str(cm.exception))
        self.assertIn("not built with the glm family", str(cm.exception))
        self.assertIn(str(d / "saguaro-model"), str(cm.exception))

    def test_served_says_why_when_the_host_cannot(self):
        cfg = config(self, args=list(ARGS) + ["--dflash", "/m/d"])   # (DEFAULT_HOST below: wanted where carried)
        with mock.patch.object(glm, "DEFAULT_HOST", True), mock.patch.object(sys, "platform", "linux"):
            out, why = glm.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertIn("--dflash", why)

    def test_host_exe_finds_the_hosts_own(self):
        cfg = config(self)
        self.assertEqual(glm.host_exe(cfg), str(Path(cfg["exe"]).parent / "saguaro-model"))
        self.assertEqual(glm.host_exe(config(self, host_exe="/elsewhere/saguaro-model")), "/elsewhere/saguaro-model")
        d = self.folder()
        (d / "saguaro-glm").write_bytes(b"x")
        with self.assertRaises(ValueError) as cm:
            glm.host_exe({"exe": str(d / "saguaro-glm")})
        self.assertIn(glm.SWITCH, str(cm.exception))


class GlmHostParity(unittest.TestCase):
    def test_the_familys_sampling_defaults_reach_the_host_path(self):
        """(the host branch reads HOST_DEFAULTS_KEY where the line branch reads the config's sampling block: GLM's
        row must be the model's own numbers, temperature 1.0 / top_p 0.95 - tools/maya_quants.py's MODEL_DEFAULTS.)"""
        cfg = {"engine": "model-host", "exe": "/i/build/saguaro-model", "family": "glm"}
        self.assertEqual(server.host_sampling_defaults(cfg), {"temperature": 1.0, "top_p": 0.95})

    def test_the_server_loops_over_the_family_modules(self):
        """(PLAN-ports-server-144: the start's branch is ONE loop over the families' modules - GLM's among them.)"""
        for name in ("glm_host", "ds4_host", "hy4_host", "mm3_host", "ik2_host", "ling_host"):
            self.assertIn(name, server.main.__code__.co_names)
        self.assertEqual(server.HOST_DEFAULTS_KEY.get("glm"), "glm")


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class GlmHostWiring(unittest.TestCase):
    def test_the_server_refuses_the_start_when_the_host_lacks_the_family(self):
        """SAGUARO_GLM_HOST=1: the server translates the saguaro-glm config and starts the model host with it.
        The toy host stands in for saguaro-model and carries no GLM family (installs do not build it:
        saguaro.py's HOST_PAIRED), so the start is refused before anything launches - in plain words, with the
        way back beside it (small-fixes2-144 item 5).  Without serve/server.py's loop this start would reach for
        the config's saguaro-glm instead; without the check it would launch the toy and fail inside the engine
        ("no family 'glm' is registered")."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        cfg = {"exe": str(d / "saguaro-glm"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--glm-pack", str(d / "pack"), "--max-context", "4096"],
               "tokenizer": "bytes", "model_name": "glm-tiny",
               "log": str(d / "engine.log"), "host_exe": TOY}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_GLM_HOST="1"), cwd=str(ROOT))
            try:
                try:
                    rc = proc.wait(90)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    self.fail("the server kept running: the start was not refused")
                log = (d / "server.log").read_text()
                self.assertNotEqual(rc, 0)
                self.assertIn("SAGUARO_GLM_HOST=1 asks for the model host", log)
                self.assertIn("was not built with the glm family", log)
                self.assertIn("starts this config on saguaro-glm instead", log)   # (the way back, beside it)
                self.assertNotIn("serves this GLM-5.3-Flash config", log)         # (the host was never started)
                self.assertNotIn("no family 'glm' is registered", log)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()

    def test_the_server_moves_a_glm_config_onto_the_host(self):
        """The carried side of the same wiring: the toy with the GLM marker appended stands in for a saguaro-model
        built with the family, so the check passes and the server translates the config and starts the host with
        it.  The toy registers no GLM family, so its own refusal - in the load's words - is the proof the host,
        not saguaro-glm, was asked to serve."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        host = d / "saguaro-model"
        host.write_bytes(Path(TOY).read_bytes() + b" " + glm.CARRIES)   # (an ELF keeps running with bytes after it)
        os.chmod(host, 0o755)
        cfg = {"exe": str(d / "saguaro-glm"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--glm-pack", str(d / "pack"), "--max-context", "4096"],
               "tokenizer": "bytes", "model_name": "glm-tiny",
               "log": str(d / "engine.log"), "host_exe": str(host)}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_GLM_HOST="1"), cwd=str(ROOT))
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
                self.assertIn("the model host (saguaro-model) serves this GLM-5.3-Flash config", log)
                self.assertIn("no family 'glm' is registered", log + json.dumps(health))
                self.assertEqual(health.get("status"), "failed")   # (the toy serves no GLM: the start ends, said)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()


if __name__ == "__main__":
    unittest.main()