"""serve/test_ik2_host.py - a saguaro-ik2 config over the model host (serve/families/ik2.py, unit 9).  CPU only.

The toy host: a file with the ik2 row's stamp literal (app/model_host/families.hpp's "inkling2_loop") stands in for
a saguaro-model built with -DSAGUARO_HOST_IK2=ON - carries_ik2 reads it from the file, nothing is started.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import model_host, server  # noqa: E402
from serve.families import ik2  # noqa: E402

# the production shape: what write_config_ik2 writes for one T4 (families/ik2.layout's args, --drafting off)
ARGS = ["--model", "/m/Inkling-2-Mini-UD-Q4_K_XL.gguf", "--max-context", "32768",
        "--gpus", "1", "--chunk", "2048", "--threads", "8", "--drafting", "off"]


def config(**more):
    return {"exe": "/i/build/saguaro-ik2", "args": list(ARGS), "gpu": [0], "tokenizer": "/m/saguaro-ik2/tokenizer",
            "model_name": "Inkling-2-Mini", "sampling": {"temperature": 1.0, "top_p": 1.0},
            "reasoning_effort": "high", "installer": {"family": "ik2"}, **more}


def toy_host(d, carries=True):
    """A config whose saguaro-model is a file in `d`, with or without the ik2 row's stamp in it."""
    if carries:
        (Path(d) / "saguaro-model").write_bytes(b"x" * 4096 + ik2.CARRIES + b"\0y")
    return {k: v for k, v in config(exe=str(Path(d) / "saguaro-ik2")).items() if k != "host_exe"}


class Ik2Host(unittest.TestCase):
    def setUp(self):
        self.shell = os.environ.pop(ik2.SWITCH, None)

    def tearDown(self):
        os.environ.pop(ik2.SWITCH, None)
        if self.shell is not None:
            os.environ[ik2.SWITCH] = self.shell

    def convert(self, cfg, args=ARGS):
        return ik2.to_host(cfg, args)

    def test_the_production_shape(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.convert(toy_host(d))
            line = model_host.host_args(out)
            for flag, value in (("--family", "ik2"), ("--devices", "0"), ("--max-context", "32768"),
                                ("--parallel", "1")):
                self.assertEqual(line[line.index(flag) + 1], value, flag)
            self.assertEqual(line[line.index("--pack") + 1], ARGS[1])
            self.assertTrue(model_host.is_model_host(out))
            self.assertEqual((out["engine"], out["family"], out["exe"]),
                             ("model-host", "ik2", str(Path(d) / "saguaro-model")))
            self.assertEqual(out["env"][ik2.SWITCH], "1")
            self.assertNotIn("args", out)
            self.assertEqual(out["installer"], {"family": "ik2"})          # (the family's own server branches still read it)

    def test_a_pair_goes_as_tensor_parallel(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = toy_host(d, )
            cfg["gpu"] = [0, 1]
            out = self.convert(cfg, ARGS[:1] + ARGS[1:2] + ["--gpus", "2", "--chunk", "8192", "--threads", "8",
                                                            "--drafting", "off"])
            self.assertEqual((out["layout"], out["devices"]), ("tp2", [0, 1]))
            self.assertTrue(any("tensor parallel" in n for n in out["host_notes"]))
            line = model_host.host_args(out)
            self.assertEqual((line[line.index("--layout") + 1], line[line.index("--devices") + 1]), ("tp2", "0,1"))
            for args in (["--tp", "1", "--gpus", "2"], ["--gpus", "3"], ["--tp", "4"]):
                with self.assertRaises(ValueError):
                    self.convert(cfg, ARGS[:2] + args)
            one = {**cfg, "gpu": [0]}
            with self.assertRaises(ValueError):
                self.convert(one, ARGS[:2] + ["--tp", "2"])

    def test_what_the_host_does_not_run_is_named(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ik2, "HOST_DEFAULT", True):
            cfg = toy_host(d)
            for args, env, word in (
                    (ARGS + ["--drafting", "auto"], {}, "--drafting"),
                    (ARGS + ["--draft", "/m/drafter.gguf"], {}, "--draft"),
                    (ARGS + ["--kv-streaming", "on"], {}, "--kv-streaming"),
                    (ARGS + ["--kv-resident", "8"], {}, "--kv-resident"),
                    (ARGS, {"SAGUARO_IK2_KV": "q4"}, "SAGUARO_IK2_KV"),
                    (ARGS, {"SAGUARO_IK2_EP": "1"}, "SAGUARO_IK2_EP"),
                    (ARGS, {"SAGUARO_IK2_CPU": "1"}, "SAGUARO_IK2_CPU"),
                    (ARGS, {"SAGUARO_IK2_TP": "1"}, "SAGUARO_IK2_TP"),
                    (ARGS[:1] + ARGS[1:2] + ["--peer-device", "1"] + ARGS[2:], {}, "--peer-device")):
                mine = {**cfg, "env": env}
                out, why = ik2.served(mine, args)
                self.assertIs(out, mine)
                self.assertIn(word, why)
                with self.assertRaisesRegex(ValueError, word):
                    ik2.served({**mine, "env": env | {ik2.SWITCH: "1"}}, args)
            out, why = ik2.served({**cfg, "vision": {"exe": "/i/vision", "mmproj": "/m/mm.gguf"}}, ARGS)
            self.assertIn("pictures", why)

    def test_the_strata_pack_is_refused_by_its_magic(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ik2, "HOST_DEFAULT", True):
            pack = Path(d) / "Inkling-2-Mini-SQ-20.strata"
            pack.write_bytes(b"STRATA\x00\x01rest")
            cfg = toy_host(d)
            out, why = ik2.served(cfg, ARGS[:1] + ["--model", str(pack)] + ARGS[2:])
            self.assertIn("Strata", why)

    def test_the_default_stays_saguaro_ik2(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sys, "platform", "linux"):
            cfg = toy_host(d)
            self.assertFalse(ik2.HOST_DEFAULT)                       # (the plan's one constant: the card tests flip it)
            self.assertFalse(ik2.wanted(cfg))                        # (not set: saguaro-ik2 serves it)
            self.assertTrue(ik2.wanted({**cfg, "env": {ik2.SWITCH: "1"}}))
            self.assertFalse(ik2.wanted({**cfg, "env": {ik2.SWITCH: "0"}}))
            os.environ[ik2.SWITCH] = "0"
            self.assertFalse(ik2.wanted(cfg))
            os.environ[ik2.SWITCH] = "1"
            self.assertFalse(ik2.wanted({**cfg, "env": {ik2.SWITCH: "0"}}))   # (the config's own wins)
            del os.environ[ik2.SWITCH]
            with mock.patch.object(sys, "platform", "win32"):
                self.assertFalse(ik2.wanted(cfg))
                self.assertTrue(ik2.wanted({**cfg, "env": {ik2.SWITCH: "1"}}))
            with mock.patch.object(sys, "platform", "darwin"):
                self.assertFalse(ik2.wanted({**cfg, "env": {ik2.SWITCH: "1"}}))
            for backend in ("metal", "intel"):
                self.assertFalse(ik2.wanted({**cfg, "backend": backend, "env": {ik2.SWITCH: "1"}}))

    def test_a_saguaro_model_without_the_family(self):
        for kw in ({"carries": False},):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(sys, "platform", "linux"):
                cfg = toy_host(d, **kw)
                self.assertFalse(ik2.wanted(cfg))
                self.assertIs(ik2.served(cfg, ARGS)[0], cfg)
                self.assertTrue(ik2.wanted({**cfg, "env": {ik2.SWITCH: "1"}}))    # (asked for: it says what is missing)

    def test_only_inkling_2_configs(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = toy_host(d)
            self.assertFalse(ik2.wanted({**cfg, "installer": {"family": "glm"}, "exe": "/i/build/saguaro-glm"}))
            self.assertTrue(ik2.is_ik2({"exe": "/i/build/maya-ik2.exe"}))
            self.assertFalse(ik2.is_ik2({"exe": "/i/build/saguaro-ik2-metal"}))

    def test_the_settings_that_go_as_notes_or_are_named(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = toy_host(d, )
            out = self.convert(cfg, ARGS + ["--eos", "270"])
            self.assertTrue(any("--eos" in n for n in out["host_notes"]))
            out = self.convert({**cfg, "env": {"SAGUARO_IK2_SLOT_DIR": "/v/ik2-chats",
                                               "SAGUARO_IK2_SLOT_DAYS": "3", "SAGUARO_IK2_DRAFT_FILE": "/v/f"}}, ARGS)
            self.assertEqual(out["session_dir"], "/v/ik2-chats/host")
            self.assertEqual(out["host_ignored"], ["SAGUARO_IK2_DRAFT_FILE", "SAGUARO_IK2_SLOT_DAYS"])
            out = self.convert({**cfg, "env": {"SAGUARO_IK2_KV": "fp8", "SAGUARO_IK2_ROOM_MB": "1024"}}, ARGS)
            self.assertEqual(out["env"]["SAGUARO_IK2_KV"], "fp8")               # (the family's own reads go along)
            self.assertEqual(out["env"]["SAGUARO_IK2_ROOM_MB"], "1024")

    def test_the_server_wires_it(self):
        self.assertIn("ik2_host", server.main.__code__.co_names)               # (the start's branch is there)
        self.assertEqual(server.HOST_DEFAULTS_KEY.get("ik2"), "ik2")           # (its sampling defaults are the model's)


if __name__ == "__main__":
    unittest.main()