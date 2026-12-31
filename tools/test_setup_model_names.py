"""tools/test_setup_model_names.py - model-names-quant-145: the setup's model name says which quant it is.

A NEW config's model_name is the model's name on disk with its quant - the GGUF's name without the shard suffix
and .gguf (item 1); an existing config keeps its model_name, a client may use it (item 2); and two quants of one
model sit beside each other in one Saguaro, each its own config file, an existing file keeping its name (item 4).
The two helpers every family's writer reads (gguf_stem, model_gguf_stem), the five config paths this plan added -
DeepSeek's, ERNIE's, Ling's, NemoChonk's, Glimmer's (the other families' files were already per quant:
maya_quants.config_stem's for MiniMax / Qwen4 / Qwen3.8-Flash-Next / Hy4, Inkling's own) - and the writers behind
them, family by family: a new config's name, a config before's kept, two quants side by side.
No GPU, no network.

    python -m unittest tools.test_setup_model_names -v
"""
from pathlib import Path
import json
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import saguaro as maya  # noqa: E402
from tools.test_setup_ds4 import args, fake_pc  # noqa: E402  (the DeepSeek harness: the same PC and answers)
from tools.test_setup_ling import args as ling_args  # noqa: E402  (Ling's argument shape)
from tools.test_setup_nemochonk import nc_args  # noqa: E402
from tools.test_setup_glimmer import gl_args  # noqa: E402


class Stems(unittest.TestCase):
    """The two helpers every family's model_name reads (item 1)."""

    def test_gguf_stem(self):
        self.assertEqual(maya.gguf_stem("Ling-3.2-air-Maya-S-IQ2_XXS-00001-of-00002.gguf"),
                         "Ling-3.2-air-Maya-S-IQ2_XXS")
        self.assertEqual(maya.gguf_stem("NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL.gguf"),
                         "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL")   # (one file a pack: no shard suffix)
        self.assertEqual(maya.gguf_stem("Model-UD-Q4_K_XL.strata"), "Model-UD-Q4_K_XL")
        self.assertEqual(maya.gguf_stem("C:\\models\\Hy4-Flash-Maya-S-IQ2_S-00002-of-00002.gguf"),
                         "Hy4-Flash-Maya-S-IQ2_S")   # (a Windows path: the backslashes and the shard suffix off)

    def test_model_gguf_stem(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertIsNone(maya.model_gguf_stem(d))                  # (an EXL3 folder reads safetensors: None)
            self.assertIsNone(maya.model_gguf_stem(Path(t) / "nope"))   # (no folder: None, the caller names the quant)
            for n in ("mtp-m.gguf", "mmproj-m.gguf", "dspark-m.gguf", "drafter-m.gguf", "dflash-m.gguf"):
                (d / n).write_bytes(b"")
            self.assertIsNone(maya.model_gguf_stem(d))                  # (the pack's own files beside it are not the model)
            (d / "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00002-of-00006.gguf").write_bytes(b"")
            (d / "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf").write_bytes(b"")
            self.assertEqual(maya.model_gguf_stem(d), "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS")


class Harness(unittest.TestCase):
    """A throwaway install: ROOT of its own, the setup's lines stilled, the PC's facts pinned (fake_pc)."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.patches = [patch.object(maya, "ROOT", self.root), patch.object(maya, "say", lambda *a: None),
                        patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()


class Ds4Paths(unittest.TestCase):
    """ds4_config_path (item 4): the install's own file while its installer records this quant and model - a
    hand-made or older config with no record at all is the install's own too - and a new quant's a file of its
    own beside it, named after the model's files' name with its quant."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        p = patch.object(maya, "ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)

    def test_a_fresh_install_keeps_the_one_files_name(self):
        self.assertEqual(maya.ds4_config_path("exl3").name, "saguaro-ds4.json")

    def test_the_old_name_is_found_and_kept(self):
        (self.root / "maya-ds4.json").write_text(json.dumps({"installer": {"ds4_quant": "exl3"}}))
        self.assertEqual(maya.ds4_config_path("exl3").name, "maya-ds4.json")   # (the install's own, its name kept)

    def test_a_config_with_no_record_is_the_install_s_own(self):
        (self.root / "saguaro-ds4.json").write_text(json.dumps({"args": []}))
        self.assertEqual(maya.ds4_config_path("exl3").name, "saguaro-ds4.json")

    def test_a_second_quant_gets_a_file_of_its_own(self):
        (self.root / "saguaro-ds4.json").write_text(json.dumps(
            {"installer": {"ds4_quant": "gguf-q8", "quant": maya.DS4}}))
        d = self.root / "DS"
        d.mkdir()
        (d / "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf").write_bytes(b"")
        # (the model's files' name less the checkpoint's - saguaro-ds4-1017-ud-iq2_xxs.json, the docstring's example)
        self.assertEqual(maya.ds4_config_path("gguf-q4", maya.DS4, False, d).name,
                         "saguaro-ds4-1017-ud-iq2_xxs.json")
        # (an EXL3 folder holds no GGUF - it reads safetensors: the quant's own key)
        exl3_d = self.root / "DS-exl3"
        exl3_d.mkdir()
        self.assertEqual(maya.ds4_config_path("exl3", maya.DS4, False, exl3_d).name, "saguaro-ds4-1017-exl3.json")
        # (this quant's, though: the install's own file, adopted - a setup again writes over nothing)
        self.assertEqual(maya.ds4_config_path("gguf-q8", maya.DS4, False, d).name, "saguaro-ds4.json")


class Ds4Writes(Harness):
    """write_config_ds4 (items 1, 2, 4): a new config's model_name, a config before's kept, two quants beside
    each other in one Saguaro."""

    def setUp(self):
        super().setUp()
        self.patches += fake_pc(self.root)
        for p in self.patches[4:]:
            p.start()

    def write(self, d, quant="gguf-q8"):
        pc = {"gpus": [{"index": i} for i in range(3)]}
        p = maya.write_config_ds4(args(), pc, {}, d / "maya-ds4", 65536, Path("/models"), d, quant)
        return p, json.loads(p.read_text())

    def test_a_new_config_names_the_model_with_its_quant(self):
        d = self.root / "models" / "DS"
        d.mkdir(parents=True)
        (d / "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf").write_bytes(b"")
        p, c = self.write(d)
        self.assertEqual(p.name, "saguaro-ds4.json")     # (a fresh install: the one file's name as ever)
        self.assertEqual(c["model_name"], "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS")

    def test_an_exl3_folder_holds_no_gguf_the_quant_names_it(self):
        # (EXL3 reads safetensors: the model's name with the quant's own - DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw,
        #  this plan's coinage (ref/RULES.md: invent only where nothing answers, and say so); the REPORT says it)
        _, c = self.write(self.root / "models" / "DS-exl3", "exl3")
        self.assertEqual(c["model_name"], "DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw")

    def test_a_config_before_keeps_its_name(self):
        (self.root / "maya-ds4.json").write_text(json.dumps({"model_name": "my-deepseek", "args": [], "exe": "/x"}))
        p, c = self.write(self.root / "models" / "DS-exl3", "exl3")
        self.assertEqual(p.name, "maya-ds4.json")        # (the install's own file, its name kept - either family)
        self.assertEqual(c["model_name"], "my-deepseek")

    def test_two_quants_sit_beside_each_other(self):
        gguf_d = self.root / "models" / "DS-gguf"
        gguf_d.mkdir(parents=True)
        (gguf_d / "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf").write_bytes(b"")
        p1, c1 = self.write(gguf_d, "gguf-q8")
        p2, c2 = self.write(self.root / "models" / "DS-exl3", "exl3")
        self.assertEqual((p1.name, p2.name), ("saguaro-ds4.json", "saguaro-ds4-1017-exl3.json"))
        self.assertEqual((c1["model_name"], c2["model_name"]),
                         ("DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS", "DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw"))
        # (a setup again on the GGUF quant: the install's own file, its name kept; the other quant's file untouched)
        p3, c3 = self.write(gguf_d, "gguf-q8")
        self.assertEqual((p3.name, c3["model_name"]),
                         ("saguaro-ds4.json", "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS"))
        self.assertTrue(p2.is_file())


class ErnieWrites(Harness):
    """write_config_ernie (items 1, 2, 4): ERNIE's tiers beside each other, a config before's name kept.
    ERNIE's GGUFs are not pinned yet (tools/ds4/download_ernie55.json): a --model-dir folder's first GGUF names
    the model, a folder of none falls back to the constant as ever."""

    def setUp(self):
        super().setUp()
        self.patches += fake_pc(self.root)
        for p in self.patches[4:]:
            p.start()

    def write(self, d, quant):
        p = maya.write_config_ernie(args(), {"gpus": [{"index": 0}]}, {}, d / "maya-ds4", 65536,
                                    Path("/models"), d, quant)
        return p, json.loads(p.read_text())

    def test_two_tiers_sit_beside_each_other(self):
        d = self.root / "models" / "E-s"
        d.mkdir(parents=True)
        (d / "ERNIE-5.5-Flash-Preview-Maya-S-Q4_K_M-00001-of-00002.gguf").write_bytes(b"")
        p1, c1 = self.write(d, "ernie-s")
        self.assertEqual(p1.name, "saguaro-ernie55.json")   # (a fresh install: the one file's name as ever)
        self.assertEqual(c1["model_name"], "ERNIE-5.5-Flash-Preview-Maya-S-Q4_K_M")
        d2 = self.root / "models" / "E-m"
        d2.mkdir(parents=True)
        (d2 / "ERNIE-5.5-Flash-Preview-Maya-M-Q4_K_M-00001-of-00002.gguf").write_bytes(b"")
        p2, c2 = self.write(d2, "ernie-m")
        self.assertEqual(p2.name, "saguaro-ernie55-ernie-m.json")   # (the second tier: a file of its own)
        self.assertEqual(c2["model_name"], "ERNIE-5.5-Flash-Preview-Maya-M-Q4_K_M")
        # (a setup again on the first tier: the install's own file, its name kept; the other tier's untouched)
        p3, c3 = self.write(d, "ernie-s")
        self.assertEqual((p3.name, c3["model_name"]),
                         ("saguaro-ernie55.json", "ERNIE-5.5-Flash-Preview-Maya-S-Q4_K_M"))
        self.assertTrue(p2.is_file())

    def test_a_folder_with_no_gguf_the_constant_names_it(self):
        _, c = self.write(self.root / "models" / "E-none", "ernie-xs")
        self.assertEqual(c["model_name"], maya.ERNIE_MODEL_NAME)

    def test_a_config_before_keeps_its_name(self):
        (self.root / "maya-ernie55.json").write_text(json.dumps({"model_name": "my-ernie", "args": [], "exe": "/x"}))
        p, c = self.write(self.root / "models" / "E-s", "ernie-s")
        self.assertEqual(p.name, "maya-ernie55.json")
        self.assertEqual(c["model_name"], "my-ernie")


class LingWrites(Harness):
    """write_config_ling (items 1, 2, 4): a Maya size one config a size as ever; a GGUF of the user's own one
    config a file, so two of them sit beside each other; a config before keeps its name."""

    def setUp(self):
        super().setUp()
        self.patches += [patch.object(maya, "LING_PROFILE", self.root / "none.bin"),
                         patch.object(maya, "LING_EXE", self.root / "build" / "saguaro-ling"),
                         patch.object(maya, "write_run_script",
                                      lambda p, port: p.with_name("run-" + p.stem + ".sh"))]
        for p in self.patches[4:]:
            p.start()

    def write(self, gguf, key=None, quant_name="local"):
        tok = self.root / "tok"
        tok.mkdir(exist_ok=True)
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 24.0, "cc": 86}]}
        p = maya.write_config_ling(ling_args(), pc, {}, gguf, tok, 32768, "f16", "auto",
                                   self.root, self.root, None, quant_name, {}, key)
        return p, json.loads(p.read_text(encoding="utf-8"))

    def test_a_fresh_install_keeps_the_one_files_name(self):
        gguf = self.root / "Ling-3.2-air-Maya-S-IQ2_XXS-00001-of-00002.gguf"
        gguf.write_bytes(b"GGUF")
        p, c = self.write(gguf)
        self.assertEqual(p.name, "saguaro-ling-3.2-air.json")   # (a fresh install: the one file's name as ever)
        self.assertEqual(c["model_name"], "Ling-3.2-air-Maya-S-IQ2_XXS")

    def test_two_own_ggufs_sit_beside_each_other(self):
        g1 = self.root / "Ling-3.2-air-Maya-S-IQ2_XXS-00001-of-00002.gguf"
        g2 = self.root / "Ling-3.2-air-Maya-L-IQ3_S-00001-of-00002.gguf"
        g1.write_bytes(b"GGUF")
        g2.write_bytes(b"GGUF")
        p1, c1 = self.write(g1)
        p2, c2 = self.write(g2)
        self.assertEqual(p1.name, "saguaro-ling-3.2-air.json")               # (the first GGUF: the one file, as ever)
        self.assertEqual(p2.name, "saguaro-ling-3.2-air-maya-l-iq3_s.json")  # (the second: one config a file)
        self.assertEqual((c1["model_name"], c2["model_name"]),
                         ("Ling-3.2-air-Maya-S-IQ2_XXS", "Ling-3.2-air-Maya-L-IQ3_S"))
        # (a setup again on the first: the file that runs it, its name kept; the second's file untouched)
        p3, c3 = self.write(g1)
        self.assertEqual((p3.name, c3["model_name"]),
                         ("saguaro-ling-3.2-air.json", "Ling-3.2-air-Maya-S-IQ2_XXS"))
        self.assertTrue(p2.is_file())

    def test_a_maya_size_keeps_its_own_config(self):
        # (a Maya size: one config a size, as ever - the key's stem, not the GGUF's)
        gguf = self.root / "Ling-3.2-air-Maya-S-IQ2_XXS-00001-of-00002.gguf"
        gguf.write_bytes(b"GGUF")
        p, c = self.write(gguf, key="maya-s", quant_name=maya.ling_table("maya-s") or "Maya-S")
        self.assertEqual(p.name, "saguaro-ling-3.2-air-maya-s.json")


class NemochonkGlimmerWrites(Harness):
    """The two model-host families (items 1, 2, 4): a pack's model file names the model, a config before keeps its
    name, two packs of one model sit beside each other."""

    def setUp(self):
        super().setUp()
        self.patches += [patch.object(maya, "write_run_script",
                                      lambda p, port: p.with_name("run-" + p.stem + ".sh"))]
        for p in self.patches[4:]:
            p.start()

    def nc(self, pack_name, model_file):
        d = self.root / "models" / "NemoChonk-Nano-95B-A7B"
        files = {"model": d / model_file, "model_files": [d / model_file],
                 "mmproj": d / "mm.gguf", "mtp": d / "mtp.gguf"}
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 16.0}]}
        p = maya.write_config_nemochonk(nc_args(), pc, {"lib_dirs": []}, d, "nano", pack_name, files,
                                        262144, 2, self.root / "models", {})
        return p, json.loads(p.read_text(encoding="utf-8"))

    def gl(self, pack_name, model_file):
        d = self.root / "models" / maya.GLIMMER
        files = {"model": d / model_file, "drafter": d / "d.gguf"}
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 16.0}]}
        p = maya.write_config_glimmer(gl_args(), pc, {"lib_dirs": []}, d, pack_name, files,
                                      262144, 2, self.root / "models", {})
        return p, json.loads(p.read_text(encoding="utf-8"))

    def test_nemochonk_two_packs_sit_beside_each_other(self):
        p1, c1 = self.nc("mxfp4", "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
        p2, c2 = self.nc("ud_q8_k_xl", "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL.gguf")
        self.assertEqual(p1.name, "saguaro-nemochonk-nano.json")             # (a fresh install: the one file's name)
        self.assertEqual(c1["model_name"], "NemoChonk-Nano-95B-A7B-Preview-MXFP4")
        self.assertEqual(p2.name, "saguaro-nemochonk-nano-ud-q8_k_xl.json")  # (the second pack: a file of its own)
        self.assertEqual(c2["model_name"], "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL")
        # (a setup again on the first pack: the install's own file, its name kept; the other's untouched)
        p3, c3 = self.nc("mxfp4", "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
        self.assertEqual((p3.name, c3["model_name"]),
                         ("saguaro-nemochonk-nano.json", "NemoChonk-Nano-95B-A7B-Preview-MXFP4"))
        self.assertTrue(p2.is_file())

    def test_glimmer_two_packs_sit_beside_each_other(self):
        p1, c1 = self.gl("int4_q4_k", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        p2, c2 = self.gl("ud_q5_k_m", "Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf")
        self.assertEqual(p1.name, "saguaro-muse-glimmer-1.5-30b.json")            # (a fresh install: the one file)
        self.assertEqual(c1["model_name"], "Muse-Glimmer-1.5-30B-INT4-Q4_K")
        self.assertEqual(p2.name, "saguaro-muse-glimmer-1.5-30b-ud-q5_k_m.json")  # (the second pack: its own file)
        self.assertEqual(c2["model_name"], "Muse-Glimmer-1.5-30B-UD-Q5_K_M")
        p3, c3 = self.gl("int4_q4_k", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertEqual((p3.name, c3["model_name"]),
                         ("saguaro-muse-glimmer-1.5-30b.json", "Muse-Glimmer-1.5-30B-INT4-Q4_K"))
        self.assertTrue(p2.is_file())

    def test_a_config_before_keeps_its_name(self):
        # (a client's id, set by hand or by an older setup: a setup again does not take it away)
        p, _ = self.nc("mxfp4", "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        cfg["model_name"] = "my-nemochonk"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        _, c = self.nc("mxfp4", "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
        self.assertEqual(c["model_name"], "my-nemochonk")


if __name__ == "__main__":
    unittest.main()