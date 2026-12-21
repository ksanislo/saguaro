"""tools/test_setup_nemochonk.py - NemoChonk's setup side, checked without the model and without a card.

    python -m unittest tools.test_setup_nemochonk

PLAN-nc-n1-7-setup.md (ref/PLAN-nemochonk.md row N1.7; ref/DECISIONS-ken-nemochonk.md Q2/Q10 revised/Q11/Q12
revised): the catalog's entries (the published files of both geometries, the HF-API revision + sha256 pins, the
importable-as-published sets, no Saguaro-made quant), the per-host offer (mangonel / mortar / Paul P40 / Mac
with the plan's section-6 profiles; the per-host defaults TODO markers until the G3 rows exist), the download
notice and the licence install (section 2: LICENSE.mistral5 next to the model, condition 2's MaaS / >$1B
clause), the sha pinning (Q2/Q11: a published file, pinned by revision and sha256, never re-quantized - the
gate holds every file the tree has not pinned, and a pinned pack downloads and entries build), the footprint
(the GGUF header numbers of ref/gguf-headers-nemochonk.md) and the price-table tie (data/api-prices.json
prices both geometries).  The fit figures are the published files' own; the engine's --plan --json (N1.1) is
the fit authority once it ships.

CPU only; no download, no engine, no card.
"""
from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from tools.nemochonk import setup as NC  # noqa: E402

CATALOG_TEXT = (ROOT / "tools" / "nemochonk" / "models.json").read_text(encoding="utf-8")
HEADERS_REF = (ROOT / "ref" / "gguf-headers-nemochonk.md").read_text(encoding="utf-8")

# the HF API's revisions of 2026-12-20 (the tree entries the pins were read from)
REVS = {"ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF": "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b",
        "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF": "230bd63684ec5070de38c6feecec8ce2767de429",
        "ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF": "0ae3ff0111b4c61970dbc979d863cb626a465179",
        "Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GGUF": "310933e5b01e8a97345eccd893ec0aa0516c45bd",
        "magnitudedev/NemoChonk-Flash-422B-A24B-Preview-GGUF": "10679fb44b8425ab3a9108fc17fd676f6a01fcd2"}


def unpinned(name: str, pack_name: str) -> dict:
    """The catalog with one pack's pins nulled (the synthetic unpinned catalog the gate's holding side and the
    entry's refusal are checked on)."""
    cat = NC.catalog()
    for e in cat["models"][name]["packs"][pack_name]["files"]:
        e.update({"name": None, "size": None, "sha256": None})
    return cat


def partly(name: str, pack_name: str) -> dict:
    """The catalog with only the pack's model file pinned (a stand-in digest) and the companions not: the
    synthetic half-pinned pack the gate's letting-through side is checked on."""
    cat = NC.catalog()
    first = True
    for e in cat["models"][name]["packs"][pack_name]["files"]:
        if e["role"] == "model" and first:
            e.update({"name": "m.gguf", "size": 53382640032, "sha256": "a" * 64})
            first = False
        else:
            e.update({"name": None, "size": None, "sha256": None})
    return cat


class PinnedCatalogCase(unittest.TestCase):
    """Runs with a synthetic catalog (NC.catalog patched); the real one is restored after."""

    def setUp(self):
        self._real = NC.catalog
        self.addCleanup(setattr, NC, "catalog", self._real)

    def use(self, cat: dict):
        NC.catalog = lambda: copy.deepcopy(cat)


class TestCatalogEntries(unittest.TestCase):
    def test_the_catalog_pins_the_family_and_the_trees_revisions(self):
        cat = NC.catalog()
        self.assertEqual(cat["family"], "nemochonk")
        self.assertEqual(cat["engine"], {"target": "saguaro-nemochonk", "exe": "saguaro-nemochonk",
                                         "planner": True})
        self.assertEqual(sorted(NC.models()), ["flash", "nano"])
        self.assertEqual(NC.models()["nano"]["name"], "NemoChonk-Nano-95B-A7B")
        self.assertEqual(NC.models()["flash"]["name"], "NemoChonk-Flash-422B-A24B")
        self.assertEqual(NC.models()["nano"]["context_max"], 1048576)
        self.assertEqual(NC.models()["flash"]["context_max"], 1048576)
        for repo, rev in REVS.items():
            self.assertIn(rev, CATALOG_TEXT, f"{repo}'s revision is not in the catalog")
        for name in ("nano", "flash"):
            for p in NC.packs(name).values():
                for e in p["files"]:
                    self.assertEqual(e["revision"], REVS[e["repo"]], f"{name}: {e['name']} pinned to the wrong tree")
                    self.assertRegex(e["revision"], r"^[0-9a-f]{40}$")

    def test_the_packs_are_the_published_files(self):
        # (PLAN-nc-n1-7-setup.md: Nano = ggml-org MXFP4 + the small file + unsloth UD-Q4_K_XL / UD-IQ2_XXS
        #  (Paul) + mmproj; Flash's published files beside Nano, both offered, the user picks - Q10 revised)
        self.assertEqual(sorted(NC.packs("nano")), ["mxfp4", "q2_k", "ud_iq2_xxs", "ud_q4_k_xl"])
        self.assertEqual(sorted(NC.packs("flash")), ["mxfp4", "q2_k"])
        nano = {p: [e["name"] for e in NC.pack_files("nano", p)] for p in NC.packs("nano")}
        self.assertEqual(nano["mxfp4"], ["NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
                                         "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
                                         "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"])
        self.assertEqual(nano["q2_k"][0], "NemoChonk-Nano-95B-A7B-Preview-Q2_K.gguf")   # (the IQ2_M slot)
        self.assertEqual(nano["ud_q4_k_xl"][:2],
                         ["NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
                          "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf"])
        self.assertEqual(nano["ud_iq2_xxs"][0], "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf")
        for p in NC.packs("nano").values():                       # (every pack carries the mmproj + the mtp)
            self.assertEqual([e["role"] for e in p["files"] if e["role"] != "model"], ["mmproj", "mtp"])
        flash = NC.pack_files("flash", "mxfp4")
        self.assertEqual([e["role"] for e in flash], ["model", "model", "model", "mmproj", "mtp"])
        self.assertEqual([e["name"] for e in flash[:3]],
                         [f"NemoChonk-Flash-422B-A24B-Preview-MXFP4-0000{i}-of-00003.gguf" for i in (1, 2, 3)])
        # (the primary's exact pins - the HF API's of 2026-12-20, cross-checked against the fetched trees)
        model = NC.pack_files("nano", "mxfp4")[0]
        self.assertEqual(model["size"], 53382640032)
        self.assertEqual(model["sha256"], "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347")
        self.assertEqual(model["repo"], "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF")
        self.assertTrue(NC.pinned(model))
        for p in list(NC.packs("nano").values()) + list(NC.packs("flash").values()):
            for e in p["files"]:
                self.assertTrue(NC.pinned(e), f"{e['name']} is not pinned")

    def test_no_saguaro_made_quant_q2_q11(self):
        # (Q2/Q11: importable as published, never re-quantized - the catalog carries no quant recipe of its
        #  own.  \"packs\" is the catalog's downloadable-group structure, not a recipe, so it is not forbidden)
        forbidden = {"bpw", "quantize", "requant", "made", "recipe", "local"}
        def walk(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    self.assertNotIn(k, forbidden, f"the catalog carries a Saguaro-made-quant key {k!r}")
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)
        walk(NC.catalog())
        # (every \"others\" repo is an external one - by its repo + revision - and its files are the
        #  [size, sha256] pins: Saguaro made none of them, re-quantized none)
        for name in ("nano", "flash"):
            for key, o in NC.others(name).items():
                self.assertIn("repo", o, f"{key} names no repo")
                self.assertRegex(o["revision"], r"^[0-9a-f]{40}$", f"{key} names no full revision")
                self.assertTrue(o["files"], f"{key} lists no files")
                for path, pin in o["files"].items():
                    self.assertIsInstance(pin, list, f"{key}/{path} is not a [size, sha256] pin")
                    self.assertEqual(len(pin), 2, f"{key}/{path} is not a [size, sha256] pin")
                    size, sha = pin
                    self.assertIsInstance(size, int)
                    self.assertGreater(size, 0)
                    self.assertRegex(sha, r"^[0-9a-f]{64}$", f"{key}/{path} is not a sha256 digest")
                    self.assertNotIn("imatrix", path, f"{key}/{path}: a quantization input is not a model file")

    def test_the_importable_files_are_the_published_ones_q2_q11(self):
        # (Q2/Q11: importable as published - --import-model matches a local copy by size and sha256 against
        #  every published GGUF: the packs' files and the \"others\" files, each pinned)
        for name, n_packs, n_others in (("nano", 13, 9), ("flash", 10, 38)):
            imp = NC.importable(name)
            self.assertEqual(len(imp), n_packs + n_others, name)
            for e in imp:
                self.assertEqual(set(e), {"name", "size", "sha256", "repo", "revision"})
                self.assertIsInstance(e["size"], int)
                self.assertGreater(e["size"], 0)
                self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(e["revision"], r"^[0-9a-f]{40}$")
        named = {(e["repo"], e["name"]) for e in NC.importable("nano")}
        self.assertIn(("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                       "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"), named)
        self.assertIn(("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                       "UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf"), named)

    def test_the_license_file_and_the_notice_section_2(self):
        self.assertEqual(NC.license_files(), ["LICENSE.mistral5"])
        self.assertEqual(NC.catalog()["license_files"], ["LICENSE.mistral5"])
        lines = NC.notice().split("\n")
        self.assertEqual(len(lines), 2, "the notice is two lines (section 2)")
        self.assertIn("Mistral 5 Ecosystem Open-Weight License", lines[0])
        self.assertIn("LICENSE.mistral5", lines[0])
        self.assertIn("commercial licence", lines[1])            # (condition 2's MaaS / >$1B clause)
        self.assertIn("$1B", lines[1])
        self.assertIn("Model-as-a-Service", lines[1])

    def test_the_state_figures_are_the_plans(self):
        # (ref/PLAN-nemochonk.md section 3: int8 K/V 4,752 B/token + indexer keys 1,188 B/token, the GDP
        #  state 31.7 MB; the plan does not compute Flash's - TODO, not invented)
        st = NC.models()["nano"]["state"]
        self.assertEqual(st["kv_bytes_per_token"], 4752)
        self.assertEqual(st["index_keys_bytes_per_token"], 1188)
        self.assertEqual(st["gdp_state_mb"], 31.7)
        fst = NC.models()["flash"]["state"]
        self.assertIsNone(fst["kv_bytes_per_token"])
        self.assertIsNone(fst["index_keys_bytes_per_token"])
        self.assertIsNone(fst["gdp_state_mb"])

    def test_the_footprint_figures_are_the_headers(self):
        # (ref/gguf-headers-nemochonk.md: the GGUF headers' own bytes - the primary's experts 47,915,728,896
        #  of 53,363,369,260; the Q2_K file's 38,755,368,960 of 44,203,009,324; Flash's MXFP4 215,620,780,032
        #  of 233,325,390,548 - the plan's \"215.6 GB\" and \"17 GB at Q8_0\" to the byte)
        fp = NC.footprint("nano")
        self.assertEqual(fp["mxfp4"]["weights_bytes"], 53363369260)
        self.assertEqual(fp["mxfp4"]["experts_bytes"], 47915728896)
        self.assertEqual(fp["q2_k"]["weights_bytes"], 44203009324)
        self.assertEqual(fp["q2_k"]["experts_bytes"], 38755368960)
        self.assertEqual(fp["ud_iq2_xxs"]["weights_bytes"], 26740742716)
        ffp = NC.footprint("flash")
        self.assertEqual(ffp["mxfp4"]["weights_bytes"], 233325390548)
        self.assertEqual(ffp["mxfp4"]["experts_bytes"], 215620780032)
        self.assertEqual(ffp["q2_k"]["weights_bytes"], 192103770836)
        for fig in ("53,363,369,260", "47,915,728,896", "215,620,780,032", "233,325,390,548"):
            self.assertIn(fig, HEADERS_REF, f"{fig} is not on record in ref/gguf-headers-nemochonk.md")


class TestPerHostOffer(unittest.TestCase):
    def test_the_four_hosts(self):
        for name in ("nano", "flash"):
            self.assertEqual(sorted(NC.hosts(name)), ["mac", "mangonel", "mortar", "paul"])

    def test_the_host_profiles_are_the_plans(self):
        # (families/qwen4.py's HARDWARE + ref/PLAN-nemochonk.md section 6: mangonel 4x T4, mortar the 9070 XT,
        #  Paul the P40, the Mac the M2 Max 32 GB)
        for name in ("nano", "flash"):
            h = NC.hosts(name)
            self.assertEqual(h["mangonel"]["cards"], [15.0] * 4)
            self.assertEqual((h["mangonel"]["ram_gb"], h["mangonel"]["backend"], h["mangonel"]["arch"]),
                             (251, "cuda", "sm_75"))
            self.assertEqual((h["mortar"]["cards"], h["mortar"]["ram_gb"], h["mortar"]["backend"],
                             h["mortar"]["arch"]), ([16.0], 96, "hip", "gfx1201"))
            self.assertEqual((h["paul"]["cards"], h["paul"]["ram_gb"], h["paul"]["backend"], h["paul"]["arch"]),
                             ([24.0], 32, "cuda", "sm_61"))
            self.assertEqual((h["mac"]["cards"], h["mac"]["ram_gb"], h["mac"]["backend"], h["mac"]["arch"]),
                             ([24.0], 32, "metal", "apple"))

    def test_the_per_host_defaults_are_todo_markers(self):
        # (PLAN-nc-n1-7-setup.md: \"Per-host defaults stay TODO markers until the G3 rows exist (the manager
        #  fills them)\" - no host's default is set yet, on either geometry; Paul's nano host carries Q12
        #  revised's ud_iq2_xxs naming as \"named\", which is a decision on record, not the default's fill)
        for name in ("nano", "flash"):
            for host in NC.hosts(name):
                d = NC.default_for(host, name)
                self.assertIsNone(d.get("pack"), f"{name}/{host}: a default is set before G3")
                self.assertIn("TODO (G3)", d["_"])
                self.assertFalse(NC.is_default_filled(host, name))
        self.assertEqual(NC.hosts("nano")["paul"].get("named"), "ud_iq2_xxs (Q12 revised, 2026-12-19)")

    def test_an_unknown_host_is_refused(self):
        with self.assertRaises(KeyError):
            NC.fit("nowhere", "nano")
        with self.assertRaises(KeyError):
            NC.default_for("nowhere", "nano")
        with self.assertRaises(KeyError):
            NC.model("nowhere")
        with self.assertRaises(KeyError):
            NC.pack("nano", "nowhere")


class TestShaPinning(PinnedCatalogCase):
    def test_the_gate_holds_a_pack_that_is_not_pinned(self):
        # (synthetic: the tree has not pinned the pack - the gate holds every file of it; the license entry is
        #  exempt by role and always comes through)
        self.use(unpinned("nano", "mxfp4"))
        got = NC.downloadable("nano", "mxfp4")
        self.assertEqual(got, [])
        self.assertEqual(NC.download_gb("nano", "mxfp4"), 0.0)
        self.assertEqual(NC.unpinned(NC.pack_files("nano", "mxfp4")), ["model", "mmproj", "mtp"])

    def test_entry_refuses_while_the_pack_is_unpinned(self):
        self.use(unpinned("nano", "mxfp4"))
        with self.assertRaises(ValueError) as cm:
            NC.entry("nano", "mxfp4")
        self.assertIn("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", str(cm.exception))

    def test_pinned_needs_the_name_the_size_and_the_sha(self):
        good = {"role": "model", "name": "m.gguf", "size": 53382640032, "sha256": "a" * 64}
        self.assertTrue(NC.pinned(good))
        self.assertFalse(NC.pinned({**good, "name": None}))
        self.assertFalse(NC.pinned({**good, "size": None}))
        self.assertFalse(NC.pinned({**good, "size": 0}))
        self.assertFalse(NC.pinned({**good, "sha256": None}))
        self.assertFalse(NC.pinned({**good, "sha256": "A" * 64}))       # (uppercase: not the digest's form)
        self.assertFalse(NC.pinned({**good, "sha256": "a" * 63}))
        self.assertFalse(NC.pinned({**good, "sha256": "z" * 64}))
        # (the license file is exempt: it comes from the repo, the house's LICENSE handling)
        self.assertTrue(NC.pinned({"role": "license", "name": "LICENSE.mistral5", "size": None, "sha256": None}))

    def test_a_pinned_file_downloads_and_an_unpinned_one_is_held(self):
        # (synthetic: the model pinned with a stand-in digest, the companions not - the gate lets the model
        #  through, holds the rest)
        self.use(partly("nano", "mxfp4"))
        got = [(e["role"], e["name"]) for e in NC.downloadable("nano", "mxfp4")]
        self.assertEqual(got, [("model", "m.gguf")])
        self.assertAlmostEqual(NC.download_gb("nano", "mxfp4"), 53.38, places=2)
        self.assertEqual(NC.unpinned(NC.pack_files("nano", "mxfp4")), ["mmproj", "mtp"])

    def test_the_real_packs_are_pinned_and_the_entries_build(self):
        # (the real catalog: every pack is pinned - the HF API's pins of 2026-12-20 - so it downloads, and the
        #  entry the setup's offer_download reads builds from it; the unsloth packs carry their companions from
        #  the primary repo, the source recorded per file)
        m = NC.entry("nano", "mxfp4")
        self.assertEqual(m["repo"], "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF")
        self.assertEqual(m["revision"], REVS["ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"])
        self.assertEqual(set(m["files"]), {"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
                                           "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
                                           "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"})
        self.assertEqual(m["sha256"]["NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"],
                         "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347")
        self.assertEqual(m["sources"]["NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"],
                         ("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                          REVS["ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"]))
        self.assertAlmostEqual(m["download_gb"], 58.74, places=2)
        self.assertEqual(m["license_files"], ["LICENSE.mistral5"])
        self.assertEqual(m["notice"], NC.notice())
        # (Paul's pack: the model from unsloth's tree, the companions from the primary's)
        p = NC.entry("nano", "ud_iq2_xxs")
        self.assertEqual(p["sources"]["NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"],
                         ("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                          REVS["unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"]))
        self.assertEqual(p["sources"]["mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"],
                         ("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                          REVS["ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"]))
        # (Flash's primary: three model shards + the companions)
        fm = NC.entry("flash", "mxfp4")
        self.assertEqual(len([n for n in fm["files"] if n.endswith(".gguf") and "0000" in n]), 3)
        self.assertAlmostEqual(fm["download_gb"], 244.64, places=2)

    def test_the_url_is_the_pinned_revision(self):
        e = NC.pack_files("nano", "mxfp4")[0]
        self.assertEqual(NC.url(e), "https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"
                                    f"/resolve/{REVS['ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF']}"
                                    "/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
        s = NC.pack_files("nano", "ud_q4_k_xl")[0]          # (the folder'd shard)
        self.assertEqual(NC.url(s), "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
                                    f"/resolve/{REVS['unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF']}"
                                    "/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")


class TestNoticeAndLicenses(unittest.TestCase):
    def test_the_license_installs_next_to_the_model_section_2(self):
        with tempfile.TemporaryDirectory() as t:
            model = Path(t) / "models" / "NemoChonk-Nano-95B-A7B"
            self.assertEqual(NC.install_licenses(model), ["LICENSE.mistral5"])
            self.assertEqual([p.name for p in model.iterdir()], ["LICENSE.mistral5"])
            text = (model / "LICENSE.mistral5").read_text(encoding="utf-8")
            self.assertIn("Mistral 5 Ecosystem Open-Weight License", text)
            self.assertIn("2026 - Mistral", text)
            self.assertIn("Model as a Service", text)
            # (again: the same file, no second copy's worth of trouble)
            self.assertEqual(NC.install_licenses(model), ["LICENSE.mistral5"])
            # (the repo's copy is the published text, byte for byte)
            self.assertEqual((model / "LICENSE.mistral5").read_bytes(),
                             (ROOT / "LICENSE.mistral5").read_bytes())

    def test_the_notice_is_what_the_download_shows(self):
        self.assertEqual(NC.notice(), "\n".join(NC.catalog()["notice"]))
        self.assertIn("Mistral", NC.notice())


class TestFit(unittest.TestCase):
    def test_the_per_host_fit_is_the_plans(self):
        # (ref/PLAN-nemochonk.md section 6's hosts + the packs' header footprints; the engine's --plan --json
        #  (N1.1) is the fit authority once it ships)
        for name in ("nano", "flash"):
            for host in NC.hosts(name):
                f = NC.fit(host, name)
                self.assertTrue(f["planner"], f"{name}/{host}: the fit is the engine's --plan once it ships")
                self.assertIn("said", f)
                self.assertEqual(f["context_max"], 1048576)
                self.assertEqual(f["packs"], NC.footprint(name))
                self.assertIsNone(f["default"].get("pack"))
        f = NC.fit("paul", "nano")
        self.assertEqual(f["arch"], "sm_61")
        self.assertEqual(f["packs"]["ud_iq2_xxs"]["weights_gib"], round(26740742716 / 2**30, 2))
        self.assertEqual(NC.fit("mortar", "nano")["state"]["kv_bytes_per_token"], 4752)

    def test_the_engine_is_named_and_is_the_planner(self):
        self.assertEqual(NC.engine(), {"target": "saguaro-nemochonk", "exe": "saguaro-nemochonk", "planner": True})
        self.assertEqual(NC.FAMILY, "nemochonk")
        self.assertEqual(NC.LICENSE_FILE, "LICENSE.mistral5")


class TestAbout(unittest.TestCase):
    def test_the_model_row_names_the_model_its_engine_and_the_licence(self):
        for name, frag in (("nano", "NemoChonk Nano"), ("flash", "NemoChonk Flash")):
            a = NC.about(name)
            self.assertIn(frag, a)
            self.assertIn("saguaro-nemochonk", a)
            self.assertIn("Mistral 5 Ecosystem Open-Weight License", a)
            self.assertIn("LICENSE.mistral5", a)
            self.assertNotIn("tok/s", a)              # (no speed claim: G3 has not measured - Ken Q1)


class TestPriceTable(unittest.TestCase):
    def test_the_price_table_prices_both_geometries(self):
        # (NEW-MODEL-CHECKLIST section 6: \"the API price table has its entry\"; PLAN-nc-n1-7-setup.md's
        #  \"price-table entry\".  The figures are OpenRouter's list of 2026-12-20 - mistral-5-nano at
        #  0.042/0.005/0.12 and mistral-5-flash at 0.084/0.01/0.24 per 1M - read exactly (per-token x 1e6);
        #  serve/test_savings.py carries the resolution side, this ties the catalog's names to the entries)
        doc = json.loads((ROOT / "data" / "api-prices.json").read_text(encoding="utf-8"))
        for mkey, entry, ids, want in (("nano", "nemochonk-nano", "mistralai/mistral-5-nano", (0.042, 0.005, 0.12)),
                                       ("flash", "nemochonk-flash", "mistralai/mistral-5-flash",
                                        (0.084, 0.01, 0.24))):
            e = doc["prices"][entry]
            self.assertEqual(e["api"], "Mistral")
            self.assertEqual(e["openrouter"], ids)
            self.assertEqual((e["input"], e["cached"], e["output"]), want)
            self.assertGreater(e["output"], e["input"])
            name = NC.models()[mkey]["name"]
            fits = [n for n, p in doc["prices"].items() if re.search(p["match"], name, re.I)]
            self.assertEqual(fits, [entry], f"{name} resolves to {fits}")


if __name__ == "__main__":
    unittest.main()