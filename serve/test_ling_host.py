"""serve/test_ling_host.py - a saguaro-ling config over the model host (serve/families/ling.py).  CPU only.

The translation's whole story is checked here: every setting the setup writes (and the ones a hand-written config
may carry) is translated, the host's own way, or refused by name - never dropped in silence.  The switch's default
(PLAN-ling-server-144 step 1: saguaro-ling until the card tests pass; one constant flips it), the carries marker
(app/model_host/main.cpp's line, read from the file), and the two server-side parity points the host path needs
(the family's sampling defaults, and no live Turbo for Ling) follow.  The last class moves the whole server onto
the host with SAGUARO_LING_HOST=1 and the toy host standing in for saguaro-model: it refuses the Ling family by
name, and that refusal is the proof the host - not saguaro-ling - was asked to serve (it skips without
MODEL_HOST_TEST_TOY, as serve/test_model_host.py's do).
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import model_host, server  # noqa: E402
from serve.families import ling  # noqa: E402

TOY = os.environ.get("MODEL_HOST_TEST_TOY")

# what the setup writes for a Maya-S on one card (write_config_ling), and what a hand-written config may add
ARGS = ["--serve", "--gguf", "/m/ling-3.2-air.gguf", "--max-context", "262144", "--kv", "fp16",
        "--drafting", "auto", "--cal-file", "/m/saguaro-ling/ling-calibration.txt",
        "--restore-dir", "/m/saguaro-ling/restore-points"]


def config(**more):
    """A Ling config in a folder of its own with a saguaro-model beside the engine (host_exe finds it there)."""
    d = Path(tempfile.mkdtemp())
    (d / "saguaro-ling").write_bytes(b"x")
    (d / "saguaro-model").write_bytes(b"x " + ling.CARRIES)
    cfg = {"exe": str(d / "saguaro-ling"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
           "tokenizer": "/m/saguaro-ling/tokenizer", "model_name": "Ling-3.2-air", "installer": {"family": "ling"},
           **more}
    return cfg


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class LingHostTranslation(unittest.TestCase):
    def convert(self, cfg, args=None):
        return ling.to_host(cfg, ARGS if args is None else args)

    def test_the_production_shape(self):
        out = self.convert(config())
        line = model_host.host_args(out)
        for flag, value in (("--family", "ling"), ("--pack", "/m/ling-3.2-air.gguf"), ("--devices", "0"),
                            ("--parallel", "1"), ("--max-context", "262144"), ("--kv", "f16"),
                            ("--session-dir", "/m/saguaro-ling/host")):
            self.assertEqual(line[line.index(flag) + 1], value, flag)
        self.assertTrue(model_host.is_model_host(out))
        self.assertNotIn("args", out)                       # (the host's flags are the config's keys)
        self.assertEqual(out["env"][ling.SWITCH], "1")
        self.assertEqual(out["env"]["LING_CAL_FILE"], "/m/saguaro-ling/ling-calibration.txt")
        self.assertEqual(out["gpu"], [0])                   # (the physical cards stay for the server's child_env)

    def test_every_setting_the_setup_writes_is_accounted_for(self):
        """(PLAN-ling-server-144 step 1: every old setting translated or refused BY NAME, never dropped in silence.)
        The setup's own flags (write_config_ling) and the kept ones (LING_KEPT_FLAGS) all land in one of the four."""
        out = self.convert(config(), ARGS + [
            "--gpus", "0,1", "--parallel", "4", "--reserve-gb", "2.0", "--profile", "/r/expert-profile-ling32.bin",
            "--restore-dir-max-mb", "2048"])
        self.assertEqual(out["devices"], [0, 1])
        self.assertEqual(out["parallel"], 4)
        self.assertEqual(out["env"]["LING_PROFILE"], "/r/expert-profile-ling32.bin")
        notes = "; ".join(out["host_notes"])
        for flag in ("--serve", "--reserve-gb", "--restore-dir"):
            self.assertIn(flag, notes, flag)
        self.assertIn("D-060", notes)                       # (step 4: the old saves are dropped, said in one line)

    def test_the_kv_both_ways_and_the_context(self):
        self.assertEqual(self.convert(config(), ["--gguf", "/m/l.gguf", "--kv", "q8"])["kv"], "q8")
        self.assertEqual(self.convert(config(), ["--gguf", "/m/l.gguf", "--kv", "FP16"])["kv"], "f16")
        with self.assertRaises(ValueError):
            self.convert(config(), ["--gguf", "/m/l.gguf", "--kv", "int8"])
        self.assertEqual(self.convert(config(), ["--gguf", "/m/l.gguf", "--ctx", "8192"])["max_context"], 8192)
        self.assertNotIn("kv", self.convert(config(), ["--gguf", "/m/l.gguf"]))   # (absent: the host's f16 default)

    def test_the_engine_reads_its_calibration_and_profile_from_the_environment(self):
        out = self.convert(config(), ["--gguf", "/m/l.gguf", "--cal-file", "/c/cal.txt", "--profile", "/p/prof.bin"])
        self.assertEqual(out["env"]["LING_CAL_FILE"], "/c/cal.txt")
        self.assertEqual(out["env"]["LING_PROFILE"], "/p/prof.bin")
        out = self.convert(config(), ["--gguf", "/m/l.gguf", "--no-profile"])
        self.assertEqual(out["env"]["LING_PROFILE"], "")    # (an empty path loads no profile)

    def test_the_hosts_own_way_is_said_not_dropped(self):
        out = self.convert(config(), ["--gguf", "/m/ling-3.2-air.gguf", "--serve", "--reserve-gb", "2.0",
                                      "--prefill-chunk", "512", "--offload", "auto",
                                      "--lookahead", "off", "--drafting", "off", "--no-ep", "--no-direct",
                                      "--no-auto-sort-gpus", "--pin-ram-gib", "4", "--temp", "0.7"])
        notes = dict(n.split(": ", 1) for n in out["host_notes"] if ": " in n)
        for flag in ("--serve", "--reserve-gb", "--prefill-chunk", "--offload auto", "--lookahead off",
                     "--drafting off", "--no-ep", "--no-direct", "--no-auto-sort-gpus", "--pin-ram-gib", "--temp"):
            self.assertIn(flag, notes, flag)

    def test_what_the_host_does_not_do_is_refused_by_name(self):
        for extra, flag in ((["--mmproj", "/m/mm.gguf"], "--mmproj"), (["--tp", "2"], "--tp"),
                            (["--ram-cap-gib", "12"], "--ram-cap-gib"), (["--drafting", "mtp"], "--drafting"),
                            (["--lookahead", "on"], "--lookahead"), (["--lookup", "1"], "--lookup"),
                            (["--spec-k", "3"], "--spec-k"), (["--mtp"], "--mtp"),
                            (["--layer-split", "18,32"], "--layer-split"), (["--offload", "cpu"], "--offload"),
                            (["--cpu-threads", "8"], "--cpu-threads"), (["--expert-vram-gib", "4"], "--expert-vram-gib"),
                            (["--prompt", "hi"], "--prompt"), (["--weird"], "--weird")):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError) as cm:
                    self.convert(config(), ["--gguf", "/m/l.gguf"] + extra)
                self.assertIn(flag, str(cm.exception))

    def test_the_engine_environment_goes_along_and_the_old_loops_is_named(self):
        out = self.convert(config(env={"SAGUARO_LING_ELASTIC_KV": "0", "SAGUARO_LING_READ_PIECE": "64",
                                       "SAGUARO_LING_RESTORE_BG": "1"}))
        self.assertEqual(out["env"]["SAGUARO_LING_ELASTIC_KV"], "0")   # (the engine reads it wherever it runs)
        self.assertEqual(out["host_ignored"], ["SAGUARO_LING_READ_PIECE", "SAGUARO_LING_RESTORE_BG"])

    def test_the_short_spelling_and_a_missing_value(self):
        out = ling.to_host(config(), ["-m", "/m/l.gguf"])
        self.assertEqual(out["pack"], "/m/l.gguf")
        with self.assertRaises(ValueError):
            ling.to_host(config(), ["--gguf"])            # (no value: the engine's parse would not have one either)


class LingHostSwitch(unittest.TestCase):
    def test_the_default_stays_saguaro_ling(self):
        """(PLAN-ling-server-144 step 1: the default stays saguaro-ling until the card tests pass.)"""
        self.assertFalse(ling.DEFAULT_HOST)
        cfg = config()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ling.SWITCH, None)
            cfg.pop("env", None)
            self.assertFalse(ling.wanted(cfg))
            out, why = ling.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertEqual(why, "")

    def test_the_switch_in_the_config_or_the_shell(self):
        cfg = config(env={ling.SWITCH: "1"})
        self.assertTrue(ling.wanted(cfg))
        self.assertEqual(ling.switch(config(env={ling.SWITCH: "0"})), "0")
        self.assertEqual(ling.switch(config(env={ling.SWITCH: "yes"})), "0")   # (anything not 1 is 0)
        with mock.patch.dict(os.environ, {ling.SWITCH: "1"}):
            self.assertTrue(ling.wanted(config()))

    def test_not_a_ling_config_is_never_moved(self):
        for exe in ("/i/build/saguaro-glm", "/i/build/saguaro-ik2", "/i/build/qfn/saguaro-qfn"):
            self.assertFalse(ling.wanted({"exe": exe, "args": [], "backend": "cuda"}), exe)
        self.assertFalse(ling.wanted(config(backend="metal")))

    def test_the_one_constant_flips_it_where_the_host_carries_the_family(self):
        d = Path(tempfile.mkdtemp())
        (d / "saguaro-ling").write_bytes(b"x")
        host = d / "saguaro-model"
        cfg = {"exe": str(d / "saguaro-ling"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
               "installer": {"family": "ling"}}
        host.write_bytes(b"no marker here")
        with mock.patch.object(ling, "DEFAULT_HOST", True):
            self.assertFalse(ling.wanted(cfg))
            host.write_bytes(b"x " + ling.CARRIES)
            self.assertTrue(ling.wanted(cfg))

    def test_carries_ling_reads_the_file(self):
        d = Path(tempfile.mkdtemp())
        bare = d / "saguaro-model"
        bare.write_bytes(b"ELF not carrying anything")
        self.assertFalse(ling.carries_ling(bare))
        full = d / "saguaro-model-full"
        full.write_bytes(b"ELF " + ling.CARRIES + b" rest")
        self.assertTrue(ling.carries_ling(full))
        self.assertFalse(ling.carries_ling(d / "nowhere"))

    def test_the_marker_is_in_the_hosts_source(self):
        """(serve/families/ling.py's CARRIES and app/model_host/main.cpp's line are one contract.)"""
        src = (ROOT / "app" / "model_host" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn(ling.CARRIES.decode(), src)
        self.assertIn("SAGUARO_HOST_LING", src)

    def test_served_refuses_to_start_rather_than_fall_back_when_asked(self):
        cfg = config(env={ling.SWITCH: "1"}, args=list(ARGS) + ["--mmproj", "/m/mm.gguf"])
        with self.assertRaises(ValueError):
            ling.served(cfg, cfg["args"])

    def test_served_says_why_when_the_host_cannot(self):
        cfg = config(args=list(ARGS) + ["--mmproj", "/m/mm.gguf"])   # (DEFAULT_HOST below: wanted where carried)
        with mock.patch.object(ling, "DEFAULT_HOST", True):
            out, why = ling.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertIn("--mmproj", why)

    def test_host_exe_finds_the_hosts_own(self):
        cfg = config()
        self.assertEqual(ling.host_exe(cfg), str(Path(cfg["exe"]).parent / "saguaro-model"))
        self.assertEqual(ling.host_exe(config(host_exe="/elsewhere/saguaro-model")), "/elsewhere/saguaro-model")
        d = Path(tempfile.mkdtemp())
        (d / "saguaro-ling").write_bytes(b"x")
        with self.assertRaises(ValueError) as cm:
            ling.host_exe({"exe": str(d / "saguaro-ling")})
        self.assertIn(ling.SWITCH, str(cm.exception))


class LingHostServerParity(unittest.TestCase):
    def test_the_familys_sampling_defaults_reach_the_host_path(self):
        """(the host branch reads HOST_DEFAULTS_KEY where the line branch reads model_defaults: Ling's row must be
        the model's own numbers, temperature 1.0 / top_p 0.95 / top_k 20 - tools/maya_quants.py's MODEL_DEFAULTS.)"""
        cfg = {"engine": "model-host", "exe": "/i/build/saguaro-model", "family": "ling"}
        self.assertEqual(server.host_sampling_defaults(cfg), {"temperature": 1.0, "top_p": 0.95, "top_k": 20})

    def test_ling_has_no_live_turbo_on_the_host_either(self):
        """(NO_LIVE_TURBO is keyed by family; the host's engine_kind is "host:<family>" - Ling's engine has no
        Turbo wherever it runs, and the page must say so on the host path too.)"""
        for kind, want in (("ling", "Ling-3.2-air"), ("host:ling", "Ling-3.2-air"), ("host:glimmer", None),
                           ("host:qfn", None), ("glm", None)):
            self.assertEqual(server.Service.no_live_turbo(
                SimpleNamespace(engine_kind=kind, engine=None, model_name_pretty=None)), want, kind)


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class LingHostWiring(unittest.TestCase):
    def test_the_server_moves_a_ling_config_onto_the_host(self):
        """SAGUARO_LING_HOST=1: the server translates the saguaro-ling config and starts the model host with it.
        The toy host stands in for saguaro-model: it refuses the Ling family by name - and that refusal, in the
        load's own words, is the proof the host (not saguaro-ling) was asked to serve.  Without serve/server.py's
        wiring this start would reach for the config's saguaro-ling instead and never say the host's line."""
        d = Path(tempfile.mkdtemp())
        cfg = {"exe": str(d / "saguaro-ling"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--gguf", str(d / "ling.gguf"), "--max-context", "4096", "--kv", "fp16"],
               "installer": {"family": "ling"}, "tokenizer": "bytes", "model_name": "ling-tiny",
               "log": str(d / "engine.log"), "host_exe": TOY}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_LING_HOST="1"), cwd=str(ROOT))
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
                self.assertIn("the model host (saguaro-model) serves this Ling-3.2-air config", log)
                self.assertIn("no family 'ling' is registered", log + json.dumps(health))
                self.assertEqual(health.get("status"), "failed")   # (the toy serves no Ling: the start ends, said)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()


if __name__ == "__main__":
    unittest.main()