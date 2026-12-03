"""tools/test_setup_q36.py - Qwen3.6-35B-A3B's pictures in the setup (roadmap P5): the pinned vision tower
(tools/qfn/download.json's "qwen36_vision": unsloth's mmproj-F16.gguf of the 27-layer ViT + 2x2 merger tower, its
revision, size and sha256 as the pruned vendored setup pinned them - f5ec61040~1:engines/qfn/setup.py), the
download form the setup offers it in, the one reader rule (strata_control/vision_reader.py, the module serve reads
too): pictures on by default, the CPU reader under 24 GB of VRAM, the card's reader from 24 GB, an explicit ask
kept - and the config entry it writes: the resident, non-elastic form (the q36 engine has no VLEND / --vram-elastic
to lend from; the server starts the reader before the engine), the reader kind's token default named out loud.
The Flash-Next manifest and its elastic entry are untouched.  No GPU, no network.

    python -m unittest tools.test_setup_q36 -v
"""
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402

TOWER = "mmproj-Qwen3.6-35B-A3B-F16.gguf"
SHA = "71f3cbc1f7cc0f30d09d41cfa924c0060827ebc33bf15ace7e86661e856f0160"
REVISION = "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d"


class Manifest(unittest.TestCase):
    def test_the_q36_tower_is_pinned(self):
        man = json.loads((ROOT / "tools" / "qfn" / "download.json").read_text())
        vis = man["qwen36_vision"]
        self.assertEqual(vis["repo"], "unsloth/Qwen3.6-35B-A3B-MTP-GGUF")   # (the MTP GGUF repo, QWEN36's page)
        self.assertEqual(vis["revision"], REVISION)
        self.assertRegex(vis["revision"], r"^[0-9a-f]{40}$")
        size, sha = vis["files"][TOWER]
        self.assertEqual(size, 899283584)
        self.assertEqual(sha, SHA)
        self.assertEqual(len(sha), 64)
        self.assertEqual(vis["hub_names"][TOWER], "mmproj-F16.gguf")        # (its name on the Hub)

    def test_the_flash_next_sections_are_untouched(self):
        man = json.loads((ROOT / "tools" / "qfn" / "download.json").read_text())
        self.assertEqual(man["vision"]["repo"], "unsloth/Qwen3.8-Flash-Next-GGUF")
        self.assertAlmostEqual(maya.qfn_vision_model()["download_gb"], 0.91, delta=0.01)


class DownloadForm(unittest.TestCase):
    def test_offer_download_form(self):
        m = maya.q36_vision_model()
        self.assertEqual(m["repo"], "unsloth/Qwen3.6-35B-A3B-MTP-GGUF")
        self.assertEqual(m["revision"], REVISION)
        self.assertEqual(m["format"], "mmproj")
        self.assertEqual(list(m["files"]), [TOWER])
        self.assertEqual(m["files"][TOWER], 899283584)
        self.assertEqual(m["sha256"][TOWER], SHA)
        self.assertAlmostEqual(m["download_gb"], 0.9, delta=0.01)
        url = maya.file_url(m, TOWER)     # (the hub_names entry: its short name on the Hub)
        self.assertIn(f"/resolve/{REVISION}/", url)
        self.assertTrue(url.endswith("/mmproj-F16.gguf"), url)


class ReaderRule(unittest.TestCase):
    def test_the_one_rule_by_card_memory(self):
        for vram, want in ((16, "cpu"), (23.4, "cpu"), (23.5, "gpu"), (24, "gpu"), (32, "gpu"), (0, "gpu")):
            self.assertEqual(maya.q36_vision_mode(None, vram), want, vram)   # (nothing asked: the card's default)
        self.assertEqual(maya.q36_vision_mode("yes", 16), "cpu")             # ("yes" = on, the card's default)

    def test_an_explicit_ask_is_kept(self):
        self.assertEqual(maya.q36_vision_mode("gpu", 12), "gpu")             # (kept, with the note: never forced)
        self.assertEqual(maya.q36_vision_mode("cpu", 32), "cpu")
        for off in ("no", "none", "off"):
            self.assertEqual(maya.q36_vision_mode(off, 32), "none", off)

    def test_it_is_the_module_serve_and_setup_share(self):
        VR = maya._vision_reader()
        for asked, vram in ((None, 16), ("yes", 24), ("gpu", 8), ("cpu", 32), ("no", 48)):
            self.assertEqual(maya.q36_vision_mode(asked, vram), VR.wanted(asked, vram), (asked, vram))
        self.assertEqual(VR.GPU_MIN_VRAM_GB, 23.5)


class ConfigEntry(unittest.TestCase):
    def test_the_gpu_entry_is_resident_not_elastic(self):
        s = maya.q36_vision_section("gpu", Path("/b/bin/vision-qfn"), Path(f"/m/vision/{TOWER}"), Path("/m/m.gguf"))
        self.assertEqual(s, {"exe": "/b/bin/vision-qfn", "mmproj": f"/m/vision/{TOWER}", "model": "/m/m.gguf",
                             "gpu": True, "max_tokens": 1024})
        for lend in ("elastic", "elastic_mib", "elastic_idle_s", "elastic_keep_s", "cpu_exe"):
            self.assertNotIn(lend, s)     # (the written exception: the q36 engine has nothing to lend or fall back on)

    def test_the_cpu_entry_reads_on_the_cpu(self):
        s = maya.q36_vision_section("cpu", Path("/b/bin/vision-qfn"), Path(f"/m/vision/{TOWER}"), Path("/m/m.gguf"))
        self.assertEqual(s["gpu"], False)
        self.assertEqual(s["max_tokens"], 300)

    def test_the_named_defaults_are_the_server_s_own(self):
        # the entry names its kind's default out loud - so it must BE the server's default (serve/qfn_engine.py
        # Vision.token_limit), and a hand-edited max_tokens stays the person's as there
        sys.path.insert(0, str(ROOT))
        from serve import qfn_engine
        self.assertEqual(qfn_engine.Vision.token_limit(maya.q36_vision_section("gpu", Path("e"), Path("m"),
                                                                                Path("g"))), 1024)
        self.assertEqual(qfn_engine.Vision.token_limit(maya.q36_vision_section("cpu", Path("e"), Path("m"),
                                                                                Path("g"))), 300)


if __name__ == "__main__":
    unittest.main()
