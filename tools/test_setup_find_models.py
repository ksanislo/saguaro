"""tools/test_setup_find_models.py - issue #4: a setup again finds the models outside the default folder.  Before
offering a download, config_model_dirs / find_model_on_disk look where the existing configs' model paths point
(installer.models_dir and the model paths in every saguaro-<model>.json / the older maya-<model>.json) and the earlier
default data folders' models/ (Saguaro-data, Maya-data), so qwen4_files_step uses the files in place and says where,
instead of offering the download until --models-dir.  No GPU, no network, temp dirs only.

    python -m unittest tools.test_setup_find_models -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402
import qwen4_fit as F  # noqa: E402


class FindModelsBase(unittest.TestCase):
    """A temp project folder (maya.ROOT) beside a temp data area; nothing touches the real checkout."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "saguaro"
        self.root.mkdir()
        p = mock.patch.object(maya, "ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)

    def write_config(self, name, installer):
        (self.root / name).write_text(json.dumps({"installer": installer}), encoding="utf-8")

    def make_model_files(self, folder, names):
        folder.mkdir(parents=True, exist_ok=True)
        for n in names:
            (folder / n).write_bytes(b"x")
        return folder


class ConfigModelDirs(FindModelsBase):
    """config_model_dirs: the folders the existing configs' model paths point at, then the data folders' models/."""

    def test_models_dir_of_a_config(self):
        other = self.base / "opt-models"
        other.mkdir()
        self.write_config("saguaro-qwen4-35b-a3b-q8_0.json", {"models_dir": str(other)})
        models = self.base / "saguaro-data" / "models"
        models.mkdir(parents=True)
        self.assertIn(other, maya.config_model_dirs(models))

    def test_earlier_maya_config_is_read_too(self):
        other = self.base / "old"
        other.mkdir()
        self.write_config("maya-qwen4.json", {"models_dir": str(other)})
        models = self.base / "m"
        models.mkdir()
        self.assertIn(other, maya.config_model_dirs(models))

    def test_data_dir_models_and_files_dir(self):
        dd = self.base / "olddata"
        (dd / "models").mkdir(parents=True)
        fd = self.base / "files"
        fd.mkdir()
        self.write_config("saguaro-x.json", {"data_dir": str(dd), "files_dir": str(fd)})
        models = self.base / "m"
        models.mkdir()
        got = maya.config_model_dirs(models)
        self.assertIn(dd / "models", got)
        self.assertIn(fd, got)

    def test_gguf_file_folder_and_gguf_dir(self):
        gg = self.base / "gg"
        gg.mkdir()
        (gg / "model.gguf").write_bytes(b"x")
        gd = self.base / "ggd"
        gd.mkdir()
        self.write_config("saguaro-x.json", {"gguf": str(gg / "model.gguf"), "gguf_dir": str(gd)})
        models = self.base / "m"
        models.mkdir()
        got = maya.config_model_dirs(models)
        self.assertIn(gg, got)                       # (the gguf file's own folder)
        self.assertIn(gd, got)

    def test_earlier_default_data_folders_and_models_left_out(self):
        (self.base / "Saguaro-data" / "models").mkdir(parents=True)
        (self.base / "Maya-data" / "models").mkdir(parents=True)
        models = self.base / "saguaro-data" / "models"
        models.mkdir(parents=True)
        got = maya.config_model_dirs(models)
        self.assertIn(self.base / "Saguaro-data" / "models", got)
        self.assertIn(self.base / "Maya-data" / "models", got)
        self.assertNotIn(models, got)                # (the folder this setup resolved is left out)

    def test_models_itself_left_out_and_deduped(self):
        models = self.base / "saguaro-data" / "models"
        models.mkdir(parents=True)
        self.write_config("saguaro-a.json", {"models_dir": str(models)})
        self.write_config("saguaro-b.json", {"models_dir": str(models)})
        self.assertEqual(maya.config_model_dirs(models), [])

    def test_missing_dirs_skipped(self):
        self.write_config("saguaro-x.json", {"models_dir": str(self.base / "nope")})
        models = self.base / "m"
        models.mkdir()
        self.assertEqual(maya.config_model_dirs(models), [])


class FindModelOnDisk(FindModelsBase):
    """find_model_on_disk: each root as a models folder (root / rel) and as the folder holding the files (root)."""

    def test_finds_under_a_models_folder(self):
        r = self.base / "opt"
        sub = r / "Model" / "QUANT"
        self.make_model_files(sub, ["a.gguf", "b.gguf"])
        self.assertEqual(maya.find_model_on_disk([r], Path("Model") / "QUANT", ["a.gguf", "b.gguf"]), sub)

    def test_finds_directly_in_a_folder(self):
        r = self.base / "files"
        self.make_model_files(r, ["a.gguf", "b.gguf"])
        self.assertEqual(maya.find_model_on_disk([r], Path("Model") / "QUANT", ["a.gguf", "b.gguf"]), r)

    def test_a_folder_missing_a_file_is_not_taken(self):
        r = self.base / "opt"
        self.make_model_files(r / "Model" / "QUANT", ["a.gguf"])        # (only one of the two)
        self.assertIsNone(maya.find_model_on_disk([r], Path("Model") / "QUANT", ["a.gguf", "b.gguf"]))

    def test_first_root_that_holds_all_wins(self):
        r1, r2 = self.base / "one", self.base / "two"
        self.make_model_files(r2 / "Model" / "QUANT", ["a.gguf", "b.gguf"])
        self.make_model_files(r1 / "Model" / "QUANT", ["a.gguf"])       # (one short, then the whole in r2)
        self.assertEqual(maya.find_model_on_disk([r1, r2], Path("Model") / "QUANT", ["a.gguf", "b.gguf"]),
                         r2 / "Model" / "QUANT")


class Qwen4UsesModelsOutsideDefault(FindModelsBase):
    """issue #4's own case: the quant's files are in a folder an existing config names, outside this setup's models
    folder - qwen4_files_step uses them and says where, with no download offered."""

    M, Q = "35b-a3b", "ud-iq2_xxs"

    def names(self):
        return list(F.model(self.M)["quants"][self.Q]["files"])

    def test_found_in_a_config_models_dir_no_download(self):
        other = self.base / "opt-models" / "saguaro"
        sub = other / F.model(self.M)["name"] / F.model(self.M)["quants"][self.Q]["folder"]
        self.make_model_files(sub, self.names())
        self.write_config("saguaro-qwen4-35b-a3b-ud-iq2_xxs.json", {"models_dir": str(other)})
        d = (self.base / "saguaro-data" / "models") / F.model(self.M)["name"]
        said = []
        with mock.patch.object(maya, "ok", side_effect=lambda *a: said.append(" ".join(map(str, a)))), \
                mock.patch.object(maya, "say", side_effect=lambda *a: said.append(" ".join(map(str, a)))), \
                mock.patch.object(maya, "qwen4_download", side_effect=AssertionError("must not offer a download")):
            got = maya.qwen4_files_step(SimpleNamespace(gguf_dir=None), d, self.M, self.Q)
        self.assertEqual([f.name for f in got], self.names())
        self.assertEqual(got[0].parent, sub)
        self.assertTrue(any(str(sub) in s for s in said), said)        # (it says where it found them)

    def test_not_found_elsewhere_still_offers_the_download(self):
        d = (self.base / "saguaro-data" / "models") / F.model(self.M)["name"]
        with mock.patch.object(maya, "ok"), mock.patch.object(maya, "say"), \
                mock.patch.object(maya, "qwen4_download", return_value=None) as dl:
            got = maya.qwen4_files_step(SimpleNamespace(gguf_dir=None), d, self.M, self.Q)
        dl.assert_called_once()
        self.assertIsNone(got)


if __name__ == "__main__":
    unittest.main()