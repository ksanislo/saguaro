"""serve/test_ik2_host.py - a saguaro-ik2 config over the model host (serve/families/ik2.py, unit 9).  CPU only.

The toy host: a file with the ik2 row's stamp literal (app/model_host/families.hpp's "inkling2_loop") stands in for
a saguaro-model of any GPU build - carries_ik2 reads it from the file, nothing is started.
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


@mock.patch.object(sys, "platform", "linux")   # (the rule of a card's host: a Mac has its own)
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
            for flag, value in (("--family", "ik2"), ("--devices", "0"), ("--max-context", "32768")):
                self.assertEqual(line[line.index(flag) + 1], value, flag)
            # (two-chats-default-144: the production shape names no --parallel and the config carries no "parallel"
            #  key, so the port leaves the key out and the host's own default decides - two chats where the plan has
            #  room for two at the full context, else one)
            self.assertNotIn("parallel", out)
            self.assertNotIn("--parallel", line)
            self.assertEqual(line[line.index("--pack") + 1], ARGS[1])
            self.assertTrue(model_host.is_model_host(out))
            self.assertEqual((out["engine"], out["family"], out["exe"]),
                             ("model-host", "ik2", str(Path(d) / "saguaro-model")))
            self.assertEqual(out["env"][ik2.SWITCH], "1")
            self.assertNotIn("args", out)
            self.assertEqual(out["installer"], {"family": "ik2"})          # (the family's own server branches still read it)
            self.assertNotIn("draft", out)                                 # (--drafting off: the host's default is no
            self.assertNotIn("mtp_pack", out)                              #  drafting, as the old program's default is)
            self.assertNotIn("--draft", model_host.host_args(out))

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

    def test_tp_two_over_many_cards_becomes_copies(self):
        # (inkling-copies-145 step 2: --tp 2 over 2n cards is n copies, each a tensor-parallel pair, the way
        #  Glimmer's copies run; the two old configs - one card, one pair, no --tp - keep their shapes)
        from serve import host_copies
        with tempfile.TemporaryDirectory() as d:
            cfg = toy_host(d)
            cfg["gpu"] = [0, 1, 2, 3]
            four = ARGS[:1] + ARGS[1:2] + ["--gpus", "4", "--tp", "2", "--chunk", "8192", "--threads", "8"]
            out = self.convert(cfg, four)
            self.assertEqual(out["copies"], [[0, 1], [2, 3]])
            self.assertEqual((out["layout"], out["devices"]), ("tp2", [0, 1, 2, 3]))
            self.assertTrue(any("copies" in n for n in out["host_notes"]))
            # (each copy is a pair: copy_configs gives every copy its own two cards, numbered from 0, and the
            #  mmproj/vision keys ride into both copies - pictures in every copy)
            copies = host_copies.copy_configs(out, [0, 1, 2, 3], here={0, 1, 2, 3})
            self.assertEqual([c["gpu"] for c in copies], [[0, 1], [2, 3]])
            self.assertEqual([c["devices"] for c in copies], [[0, 1], [0, 1]])
            self.assertEqual([c["copy_count"] for c in copies], [2, 2])
            # (six cards: three copies)
            out6 = self.convert({**cfg, "gpu": [0, 1, 2, 3, 4, 5]},
                                ARGS[:1] + ARGS[1:2] + ["--gpus", "6", "--tp", "2"])
            self.assertEqual(out6["copies"], [[0, 1], [2, 3], [4, 5]])
            # (an odd count leaves a card over, named; --kv-streaming on stays refused for the copies too - a
            #  pair's window is one card's)
            with self.assertRaisesRegex(ValueError, "odd count"):
                self.convert(cfg, ARGS[:1] + ARGS[1:2] + ["--gpus", "5", "--tp", "2"])
            with self.assertRaisesRegex(ValueError, "one card"):
                self.convert(cfg, four + ["--kv-streaming", "on"])
            # (the old shapes are untouched: --gpus 3 without --tp still refuses, --gpus 2 stays one pair with no
            #  "copies" key, one card stays one card)
            with self.assertRaisesRegex(ValueError, "one or two cards"):
                self.convert(cfg, ARGS[:1] + ARGS[1:2] + ["--gpus", "3"])
            out2 = self.convert({**cfg, "gpu": [0, 1]}, ARGS[:1] + ARGS[1:2] + ["--gpus", "2"])
            self.assertNotIn("copies", out2)
            self.assertEqual(out2["layout"], "tp2")
            self.assertNotIn("copies", self.convert(cfg, ARGS))

    def test_drafting_goes_as_the_host_asks_it(self):
        # (ik2-joined item 4: the host does drafting, so --drafting / --draft are translated, not refused; the
        #  old program's default for this model - --drafting off - stays the default: no keys, no --draft flag)
        with tempfile.TemporaryDirectory() as d:
            cfg = toy_host(d)
            for v in ("on", "auto"):
                out = self.convert(cfg, ARGS + ["--drafting", v])
                self.assertEqual(out["draft"], ik2.DRAFT_WIDTH)
                line = model_host.host_args(out)
                self.assertEqual(line[line.index("--draft") + 1], str(ik2.DRAFT_WIDTH))
                self.assertTrue(any("drafting" in n for n in out["host_notes"]))
            # (--draft alone: as the engine has it (ik2_main.cu's load), drafting on with the named pack)
            out = self.convert(cfg, ARGS[:10] + ["--draft", "/m/mtp-Inkling-2-Mini.gguf"])
            self.assertEqual((out["draft"], out["mtp_pack"]), (ik2.DRAFT_WIDTH, "/m/mtp-Inkling-2-Mini.gguf"))
            line = model_host.host_args(out)
            self.assertEqual(line[line.index("--mtp") + 1], "/m/mtp-Inkling-2-Mini.gguf")
            self.assertTrue(any("mtp_pack" in n for n in out["host_notes"]))
            # (--drafting off + --draft: the old program clears the path - so does the translation)
            out = self.convert(cfg, ARGS + ["--draft", "/m/mtp.gguf"])
            self.assertNotIn("draft", out)
            self.assertNotIn("mtp_pack", out)
            self.assertTrue(any("--draft dropped" in n for n in out["host_notes"]))
            # (a pair serves the prompt lookup only: no pack is named there, the width still goes)
            pair = {**cfg, "gpu": [0, 1]}
            pair_args = ARGS[:1] + ARGS[1:2] + ["--gpus", "2", "--chunk", "8192", "--threads", "8"]
            out = self.convert(pair, pair_args + ["--drafting", "on"])
            self.assertEqual((out["layout"], out["draft"]), ("tp2", ik2.DRAFT_WIDTH))
            self.assertNotIn("mtp_pack", out)
            out = self.convert(pair, pair_args + ["--draft", "/m/mtp.gguf"])
            self.assertNotIn("mtp_pack", out)
            self.assertTrue(any("prompt lookup only" in n for n in out["host_notes"]))
            # (the old program turns drafting off with --parallel; the host drafts across its rows - noted)
            out = self.convert(cfg, ARGS + ["--drafting", "on", "--parallel", "2"])
            self.assertEqual(out["parallel"], 2)
            self.assertTrue(any("--parallel" in n for n in out["host_notes"]))
            # (a value the old program dies on, QFN's --spec, and a valueless --draft are refused by name)
            for args, word in ((ARGS + ["--drafting", "maybe"], "--drafting"),
                               (ARGS + ["--spec", "/m/spec.gguf"], "--spec is QFN"),
                               (ARGS[:10] + ["--draft"], "GGUF path")):
                with self.assertRaisesRegex(ValueError, word):
                    self.convert(cfg, args)
            # (the old program's lookup knobs do nothing on the host, whose lookup is its own - named, not dropped)
            out = self.convert({**cfg, "env": {"SAGUARO_IK2_LOOKUP": "0"}}, ARGS + ["--drafting", "on"])
            self.assertIn("SAGUARO_IK2_LOOKUP", out["host_ignored"])

    def test_what_the_host_does_not_run_is_named(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ik2, "HOST_DEFAULT", True):
            cfg = toy_host(d)
            for args, env, word in (
                    (ARGS + ["--drafting", "maybe"], {}, "--drafting"),
                    (ARGS + ["--spec", "/m/spec.gguf"], {}, "--spec"),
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

    def test_kv_streaming_goes_as_the_host_asks_it(self):
        # (ik2-kvstream-144 unit 5: --kv-streaming is translated, not refused - the host slides its own K/V window
        # (the family's kv_global is Tier::both, the engine reads the host rows through its staging pair); the
        # window is the host's own rule's (resolve_window), the flag does not size it.  The window is one card's:
        # a pair runs tensor parallel, where the engine refuses --kv-streaming on, so a pair refuses it by name.
        #  More than one socket pair (mangonel's four cards) never streams in lockstep: the card count refuses it.)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ik2, "HOST_DEFAULT", True):
            cfg = toy_host(d)
            for v in ("on", "auto", "off"):
                out = self.convert(cfg, ARGS + ["--kv-streaming", v])
                self.assertTrue(any("--kv-streaming" in n and "window" in n for n in out["host_notes"]))
                self.assertNotIn("kv_window", out)          # (the host's own rule sizes the window, not the flag)
                line = model_host.host_args(out)
                self.assertNotIn("--kv-window", line)
            pair = {**cfg, "gpu": [0, 1]}
            pair_args = ARGS[:1] + ARGS[1:2] + ["--gpus", "2", "--chunk", "8192", "--threads", "8", "--drafting", "off"]
            with self.assertRaisesRegex(ValueError, "one card"):
                self.convert(pair, pair_args + ["--kv-streaming", "on"])
            tp_args = ARGS[:1] + ARGS[1:2] + ["--tp", "2", "--kv-streaming", "on"]
            with self.assertRaisesRegex(ValueError, "one card"):
                self.convert(pair, tp_args)
            four = ARGS[:1] + ARGS[1:2] + ["--gpus", "4"] + ["--kv-streaming", "on"]
            with self.assertRaisesRegex(ValueError, "one or two cards"):
                self.convert(cfg, four)

    def test_pictures_go_as_the_host_asks_them(self):
        # (ik2-pictures-144 item 3: the config's "vision" entry is translated, not refused - mmproj +
        #  vision_exe are the host's --mmproj / --vision-exe (app/model_host/host_main.cpp:847-851), as
        #  QFN's is (serve/qfn_host.py:319); the loan is booked in the plan by the family's declaration
        #  (models/ik2/ik2_spec.hpp's vision fact, ik2-pictures-144 step 1).  The encoder's "gpu" does not
        #  carry over: the host's picture step decides per encode (R1's order).  A "vision" entry without
        #  its mmproj or its encoder is refused by name.)
        with tempfile.TemporaryDirectory() as d:
            cfg = toy_host(d, )
            cfg["vision"] = {"exe": "/i/vision", "mmproj": "/m/mm.gguf", "gpu": True}
            out = self.convert(cfg)
            self.assertEqual((out["mmproj"], out["vision_exe"]), ("/m/mm.gguf", "/i/vision"))
            self.assertTrue(any("vision" in n for n in out["host_notes"]))
            line = model_host.host_args(out)
            self.assertEqual(line[line.index("--mmproj") + 1], "/m/mm.gguf")
            self.assertEqual(line[line.index("--vision-exe") + 1], "/i/vision")
            for bad, word in (({"exe": "/i/vision"}, "mmproj"), ({"mmproj": "/m/mm.gguf"}, "encoder")):
                with self.assertRaisesRegex(ValueError, word):
                    self.convert({**cfg, "vision": bad})
            # (no "vision" entry: no keys - the family serves text only, as before this unit)
            out = self.convert(toy_host(d))
            self.assertNotIn("mmproj", out)
            self.assertNotIn("vision_exe", out)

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

    def test_the_asked_host_without_the_family_is_refused_before_anything_launches(self):
        """(small-fixes2-144 item 5's rule, ik2's own served(): SAGUARO_IK2_HOST=1 where the installed saguaro-model
        does not carry the family - a build from before 1.4.5 - is refused here in plain
        words, with the way back beside it (serve/server.py's ap.error), rather than started to fail inside the
        engine ("no family 'ik2' is registered").  update-from-143-144: the rule Ling's served() now answers with
        too, where it was missing.)"""
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sys, "platform", "linux"):
            (Path(d) / "saguaro-model").write_bytes(b"ELF not carrying the family")
            asked = {**toy_host(d, carries=False), "env": {ik2.SWITCH: "1"}}
            with self.assertRaises(ValueError) as cm:
                ik2.served(asked, asked["args"])
            self.assertIn(ik2.SWITCH, str(cm.exception))
            self.assertIn("not built with the ik2 family", str(cm.exception))
            self.assertIn(str(Path(d) / "saguaro-model"), str(cm.exception))
            self.assertIn(ik2.SWITCH + "=0", ik2.WAY_BACK)      # (the way back the server puts beside it)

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

    def test_the_cpu_lane_goes_as_the_engine_reads_it(self):
        # (ik2-lane-145 step 2: the CPU lane's settings are translated, not refused - they ride in the config's "env"
        #  to the engine with their old meaning (the hosted load's lane_init reads them as saguaro-ik2 does).  The
        #  lane's width is SAGUARO_IK2_LANE_THREADS' or the size trial's; --threads is the old engine's pinned-load /
        #  CPU-pool count, which the host does not run, so it stays a note and is never the lane's width.  The
        #  CPU-only decode path and the two-GPU modes stay refused by name.)
        with tempfile.TemporaryDirectory() as d:
            cfg = toy_host(d)
            env = {"SAGUARO_IK2_LANE": "1", "SAGUARO_IK2_LANE_THREADS": "4", "SAGUARO_IK2_LANE_ROWS": "avx2",
                   "SAGUARO_IK2_LANE_NUMA": "1", "SAGUARO_IK2_LANE_TUNE": "1"}
            out = self.convert({**cfg, "env": env}, ARGS)
            for k, v in env.items():
                self.assertEqual(out["env"][k], v, k)                           # (each goes as it is)
            self.assertTrue(any("CPU lane" in n for n in out["host_notes"]))
            # (the width names itself, 0 included - the lane's smallest size)
            out = self.convert({**cfg, "env": {"SAGUARO_IK2_LANE_THREADS": "0"}}, ARGS)
            self.assertEqual(out["env"]["SAGUARO_IK2_LANE_THREADS"], "0")
            self.assertTrue(any("CPU lane" in n for n in out["host_notes"]))
            # (--threads: a HOST_WAY note (ARGS carries --threads 8), never silently dropped, never the lane's width)
            out = self.convert(cfg, ARGS)
            self.assertTrue(any("--threads" in n for n in out["host_notes"]))
            self.assertNotIn("SAGUARO_IK2_LANE_THREADS", out["env"])
            # (ik2-lane-145 step 5: --threads 0 is the same note - the host's lane sizes itself whatever --threads
            #  says, 0 included (the lane's smallest width is the trial's to give, never this flag's), so it stays a
            #  note and never becomes the lane's width)
            out = self.convert(cfg, ARGS[:8] + ["--threads", "0"] + ARGS[10:])
            self.assertTrue(any("--threads" in n for n in out["host_notes"]))
            self.assertNotIn("SAGUARO_IK2_LANE_THREADS", out["env"])
            # (the CPU-only decode path and the two-GPU modes are still refused by name)
            for k in ("SAGUARO_IK2_CPU", "SAGUARO_IK2_EP", "SAGUARO_IK2_TP"):
                with self.assertRaisesRegex(ValueError, k):
                    self.convert({**cfg, "env": {k: "1"}}, ARGS)

    def test_the_server_wires_it(self):
        self.assertIn("ik2_host", server.main.__code__.co_names)               # (the start's branch is there)
        self.assertEqual(server.HOST_DEFAULTS_KEY.get("ik2"), "ik2")           # (its sampling defaults are the model's)


if __name__ == "__main__":
    unittest.main()