"""tools/test_setup_glimmer.py - Muse Glimmer's setup side, checked without the model and without a card.

    python -m unittest tools.test_setup_glimmer

PLAN-glimmer GL1.6 (ref/PLAN-glimmer.md §§0/2/6, ref/DECISIONS-ken-glimmer.md Q5/Q16/Q17): the catalog's
entries (the published files, the tree's revision pin, the Q5 default pack, the importable-as-published sets,
no Saguaro-made quant), the per-host offer (mangonel / mortar 16 GB / Paul P40 / Mac - ggml-org's Q8_0 on
mangonel only, the default pack and the license files on every host), the download notice and the license
install (Q16), and the sha pinning (Q5: a published file, pinned by revision and sha256, never re-quantized -
the gate holds every file the repo's tree has not pinned yet, and a pinned pack downloads and entries build).
The fit figures are the plan's pre-engine ones (ref/PLAN-glimmer.md §§3/6); the engine's --plan --json (GL1.1)
is the fit authority once it ships.

CPU only; no download, no engine, no card.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from tools.glimmer import setup as GL  # noqa: E402

CATALOG_TEXT = (ROOT / "tools" / "glimmer" / "models.json").read_text(encoding="utf-8")
README = (ROOT / "tools" / "glimmer" / "README.md").read_text(encoding="utf-8")


def filled(**pins) -> dict:
    """The catalog with the given default-pack roles pinned (role -> (name, size, sha256)): the synthetic
    pinned pack the gate's other half is checked on."""
    cat = GL.catalog()
    for role, (name, size, sha) in pins.items():
        cat["default"]["files"][role].update({"name": name, "size": size, "sha256": sha})
    return cat


class PinnedCatalogCase(unittest.TestCase):
    """Runs with a synthetic pinned catalog (GL.catalog patched); the real one is restored after."""

    def setUp(self):
        self._real = GL.catalog
        self.addCleanup(setattr, GL, "catalog", self._real)

    def use(self, cat: dict):
        GL.catalog = lambda: copy.deepcopy(cat)


class TestCatalogEntries(unittest.TestCase):
    def test_the_catalog_pins_the_repo_and_the_trees_revision(self):
        cat = GL.catalog()
        self.assertEqual(cat["repo"], "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(cat["revision"], "916bf4e6737f")
        # (the tree's own pin: the GGUF rev the pinned template carries - tools/glimmer/README.md)
        self.assertIn("916bf4e6737f", README)
        self.assertIn(cat["revision"], CATALOG_TEXT)
        self.assertEqual(cat["name"], "Muse-Glimmer-1.5-30B")
        self.assertEqual(cat["license"], "Apache-2.0 + the Muse Glimmer Usage Policy")

    def test_the_default_pack_is_the_q5_default(self):
        pack = GL.default_pack()
        self.assertEqual([e["role"] for e in pack], ["model", "drafter", "mmproj"])
        model = pack[0]
        self.assertEqual(model["name"], "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")   # (the tree's name, GL0.1's fetch note)
        self.assertEqual((model["repo"], model["revision"]),
                         ("meta-models/Muse-Glimmer-1.5-30B-GGUF", "916bf4e6737f"))
        # (ref/PLAN-glimmer.md §0: the model 15.69 GB, the DFlash-2 drafter Q4_K 1.88 GB, the mmproj 1.66 GB)
        self.assertEqual([e["gb"] for e in pack], [15.69, 1.88, 1.66])
        for e in pack:   # (the pack is the default on every host: every host's offer carries all three)
            for host in GL.hosts():
                roles = [x["role"] for x in GL.offered_for(host)]
                self.assertIn(e["role"], roles, f"{host} is not offered the {e['role']}")

    def test_glimmer_is_never_the_default_q17(self):
        self.assertIs(GL.catalog()["never_default"], True)
        self.assertIn("extra model", GL.about())
        self.assertIn("never a default", GL.about())

    def test_no_saguaro_made_quant_q5(self):
        # (Q5: importable as published, never re-quantized - the catalog carries no quant recipe of its own:
        #  no bpw, no pack, nothing Saguaro made)
        forbidden = {"bpw", "pack", "packed", "quantize", "requant", "made"}
        def walk(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    self.assertNotIn(k, forbidden, f"the catalog carries a Saguaro-made-quant key {k!r}")
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)
        walk(GL.catalog())
        # (every \"others\" set is an external repo's, by its repo field - null until its pin fills)
        for key, o in GL.catalog()["others"].items():
            if key.startswith("_"):
                continue
            self.assertIn("repo", o, f"{key} names no repo")
            for role, f in o["files"].items():
                self.assertEqual(set(f), {"name", "size", "sha256"}, f"{key}/{role} is not a published file entry")

    def test_the_license_files_and_the_notice_q16(self):
        self.assertEqual(GL.license_files(), ["LICENSE", "USAGE_POLICY.md"])
        lines = GL.notice().split("\n")
        self.assertEqual(len(lines), 2, "the notice is two lines (Q16)")
        self.assertIn("Usage Policy", lines[0])
        self.assertIn("under 18", lines[1])


class TestPerHostOffer(unittest.TestCase):
    def test_the_four_hosts(self):
        self.assertEqual(sorted(GL.hosts()), ["mac", "mangonel", "mortar", "paul"])

    def test_the_host_profiles_are_the_plans(self):
        # (ref/PLAN-glimmer.md §6 + families/qwen4.py's HARDWARE: mangonel 4x T4, mortar the 9070 XT, Paul the P40,
        #  the Mac the M2 Max 32 GB)
        h = GL.hosts()
        self.assertEqual(h["mangonel"]["cards"], [15.0] * 4)
        self.assertEqual((h["mangonel"]["ram_gb"], h["mangonel"]["backend"], h["mangonel"]["arch"]),
                         (251, "cuda", "sm_75"))
        self.assertEqual((h["mortar"]["cards"], h["mortar"]["ram_gb"], h["mortar"]["backend"],
                          h["mortar"]["arch"]), ([16.0], 96, "hip", "gfx1201"))
        self.assertEqual((h["paul"]["cards"], h["paul"]["backend"], h["paul"]["arch"]), ([24.0], "cuda", "sm_61"))
        self.assertEqual((h["mac"]["cards"], h["mac"]["backend"], h["mac"]["arch"]), ([24.0], "metal", "apple"))

    def test_the_q8_0_option_is_offered_on_mangonel_only_q5(self):
        for host in GL.hosts():
            extras = [e["role"] for e in GL.offered_for(host) if e["repo"] != GL.catalog()["repo"]]
            if host == "mangonel":
                self.assertIn("Q8_0", extras, "mangonel is offered ggml-org's Q8_0 (the high-accuracy option, Q5)")
            else:
                self.assertEqual(extras, [], f"{host} is not offered the Q8_0 option (mangonel only, Q5)")

    def test_every_host_is_offered_the_default_pack_and_the_licenses(self):
        for host in GL.hosts():
            roles = [e["role"] for e in GL.offered_for(host)]
            self.assertEqual(roles.count("model"), 1)
            self.assertEqual(roles.count("drafter"), 1)
            self.assertEqual(roles.count("mmproj"), 1)
            self.assertEqual(roles.count("license"), 2, f"{host}: LICENSE + USAGE_POLICY.md (Q16)")

    def test_an_unknown_host_is_refused(self):
        with self.assertRaises(KeyError):
            GL.offered_for("nowhere")
        with self.assertRaises(KeyError):
            GL.fit("nowhere")


class TestShaPinning(PinnedCatalogCase):
    def test_the_gate_holds_everything_the_tree_has_not_pinned(self):
        # (the real catalog: no file's size or sha256 is filled yet - the gate holds the whole pack, and the
        #  license files come down by name from the pinned revision)
        for host in GL.hosts():
            off = GL.offered_for(host)
            self.assertEqual(GL.downloadable(host), [e for e in off if e["role"] == "license"])
            self.assertEqual(GL.download_gb(host), 0.0)
            held = GL.unpinned(off)
            self.assertIn("model", held)
            self.assertIn("drafter", held)
            self.assertIn("mmproj", held)
            if host == "mangonel":
                self.assertIn("Q8_0", held)

    def test_entry_refuses_while_the_pins_are_unfilled(self):
        with self.assertRaises(ValueError) as cm:
            GL.entry("mangonel")
        self.assertIn("meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6737f", str(cm.exception))

    def test_pinned_needs_the_name_the_size_and_the_sha(self):
        good = {"role": "model", "name": "m.gguf", "size": 15690000000, "sha256": "a" * 64}
        self.assertTrue(GL.pinned(good))
        self.assertFalse(GL.pinned({**good, "name": None}))
        self.assertFalse(GL.pinned({**good, "size": None}))
        self.assertFalse(GL.pinned({**good, "size": 0}))
        self.assertFalse(GL.pinned({**good, "sha256": None}))
        self.assertFalse(GL.pinned({**good, "sha256": "A" * 64}))       # (uppercase: not the digest's form)
        self.assertFalse(GL.pinned({**good, "sha256": "a" * 63}))
        self.assertFalse(GL.pinned({**good, "sha256": "z" * 64}))
        # (the license files are exempt: they come down by name, the house's LICENSE handling)
        self.assertTrue(GL.pinned({"role": "license", "name": "LICENSE", "size": None, "sha256": None}))

    def test_a_pinned_pack_downloads_and_the_entry_builds(self):
        self.use(filled(model=("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 15690000000, "a" * 64),
                        drafter=("dflash-gguf.gguf", 1880000000, "b" * 64)))
        off = GL.offered_for("mangonel")
        self.assertEqual(GL.unpinned(off), ["mmproj", "Q8_0"])   # (the rest of the pack and the option stay held)
        got = [(e["role"], e["name"]) for e in GL.downloadable("mangonel")]
        self.assertEqual(got, [("model", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), ("drafter", "dflash-gguf.gguf"),
                               ("license", "LICENSE"), ("license", "USAGE_POLICY.md")])
        self.assertAlmostEqual(GL.download_gb("mangonel"), 17.57, places=2)
        m = GL.entry("mangonel")
        self.assertEqual(m["files"], {"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf": 15690000000,
                                      "dflash-gguf.gguf": 1880000000})
        self.assertEqual(m["sha256"]["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"], "a" * 64)
        self.assertEqual(m["sources"]["dflash-gguf.gguf"],
                         ("meta-models/Muse-Glimmer-1.5-30B-GGUF", "916bf4e6737f"))
        self.assertAlmostEqual(m["download_gb"], 17.57, places=2)
        self.assertEqual(m["license_files"], ["LICENSE", "USAGE_POLICY.md"])
        self.assertEqual(m["notice"], GL.notice())

    def test_the_url_is_the_pinned_revision(self):
        e = GL.default_pack()[0]
        self.assertEqual(GL.url(e), "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF"
                                    "/resolve/916bf4e6737f/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")


class TestNoticeAndLicenses(unittest.TestCase):
    def test_the_licenses_install_next_to_the_model_q16(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "repo"
            src.mkdir()
            (src / "LICENSE").write_text("Apache-2.0 text", encoding="utf-8")
            (src / "USAGE_POLICY.md").write_text("the policy", encoding="utf-8")
            model = Path(t) / "models" / "Muse-Glimmer-1.5-30B-INT4-Q4_K"
            self.assertEqual(GL.install_licenses(model, src), ["LICENSE", "USAGE_POLICY.md"])
            self.assertEqual(sorted(p.name for p in model.iterdir()), ["LICENSE", "USAGE_POLICY.md"])
            self.assertEqual((model / "LICENSE").read_text(encoding="utf-8"), "Apache-2.0 text")
            # (again: the same files, no second copy's worth of trouble)
            self.assertEqual(GL.install_licenses(model, src), ["LICENSE", "USAGE_POLICY.md"])
            self.assertEqual(sorted(p.name for p in model.iterdir()), ["LICENSE", "USAGE_POLICY.md"])
            # (a source missing a file installs what it has; the download brings the rest)
            (src / "USAGE_POLICY.md").unlink()
            self.assertEqual(GL.install_licenses(model, src), ["LICENSE"])

    def test_the_notice_is_what_the_download_shows(self):
        self.assertEqual(GL.notice(), "\n".join(GL.catalog()["notice"]))
        self.assertIn("Apache-2.0", GL.notice())


class TestFit(unittest.TestCase):
    def test_the_models_own_figures_are_the_plans(self):
        # (ref/PLAN-glimmer.md §3: the weights a decode step reads, the drafter, the streamed tower, the K/V a
        #  conversation holds, the trained context)
        self.assertEqual(GL.WEIGHTS_GIB, 13.89)       # (14.92 GB on the card, the embedding in host RAM)
        self.assertEqual(GL.EMBED_GIB, 0.70)
        self.assertEqual(GL.DRAFTER_GIB, 1.74)        # (1.87 GB)
        self.assertEqual(GL.MMPROI_GIB, 1.55)         # (1.66 GB, streamed per encode - Q9)
        self.assertEqual(GL.KV_GIB_PER_M, 4.06)       # (INT4 g32 as trained, Q3: 4,160 B a token)
        self.assertEqual(GL.LOCAL_RING_MB, 82)
        self.assertEqual(GL.CONTEXT_MAX, 1048576)

    def test_the_per_host_fit_is_the_plans(self):
        # (ref/PLAN-glimmer.md §6's table: TP4 3.47 GiB a card on mangonel, 12.80 with the CPU slice on mortar,
        #  13.89 + the drafter on Paul's P40, 14.60 mapped on the Mac)
        f = {h: GL.fit(h) for h in GL.hosts()}
        self.assertEqual(f["mangonel"]["weights_gib"], 3.47)
        self.assertEqual(f["mortar"]["weights_gib"], 12.80)
        self.assertEqual(f["paul"]["weights_gib"], 13.89)
        self.assertEqual(f["mac"]["weights_gib"], 14.60)
        for h, x in f.items():
            self.assertTrue(x["planner"], f"{h}: the fit is the engine's --plan once it ships (GL1.1)")
            self.assertIn("said", x)
            self.assertEqual(x["extra"], ["ggml-org-q8_0"] if h == "mangonel" else [])

    def test_the_engine_is_named_and_is_the_planner(self):
        self.assertEqual(GL.ENGINE, {"target": "saguaro-glimmer", "exe": "saguaro-glimmer", "planner": True})
        self.assertEqual(GL.FAMILY, "glimmer")
        self.assertEqual(GL.NAME, "Muse-Glimmer-1.5-30B")


class TestAbout(unittest.TestCase):
    def test_the_model_row_names_the_model_its_engine_and_its_place(self):
        a = GL.about()
        self.assertIn("Muse-Glimmer-1.5-30B", a)
        self.assertIn("saguaro-glimmer", a)
        self.assertIn("extra model", a)                       # (Q17)
        self.assertIn("Apache-2.0", a)
        self.assertIn("USAGE_POLICY.md", a)
        # (no speed claim: G3 has not measured the family yet)
        self.assertNotIn("tok/s", a)


if __name__ == "__main__":
    unittest.main()