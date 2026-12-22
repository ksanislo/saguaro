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


def unfilled() -> dict:
    """The catalog with the default pack's pins nulled (the synthetic unpinned catalog the gate's holding side
    and the entry's refusal are checked on): no name, size or sha256 on any of the three roles."""
    cat = GL.catalog()
    for role in GL.PACK_ROLES:
        cat["default"]["files"][role].update({"name": None, "size": None, "sha256": None})
    return cat


def partly() -> dict:
    """The catalog with only the model pinned (a stand-in digest) and the drafter + mmproj not: the synthetic
    half-pinned pack the gate's letting-through side is checked on."""
    cat = GL.catalog()
    cat["default"]["files"]["model"].update({"name": "m.gguf", "size": 15690000000, "sha256": "a" * 64})
    for role in ("drafter", "mmproj"):
        cat["default"]["files"][role].update({"name": None, "size": None, "sha256": None})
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
        self.assertEqual(cat["revision"], "916bf4e6737f6e99751310a7d4c569f21da516aa")
        # (the tree's own short pin is the revision's prefix: the GGUF rev the pinned template carries -
        #  tools/glimmer/README.md, GL0.1's fetch note)
        self.assertTrue(cat["revision"].startswith("916bf4e6737f"))
        self.assertIn("916bf4e6737f", README)
        self.assertIn(cat["revision"], CATALOG_TEXT)
        self.assertEqual(cat["name"], "Muse-Glimmer-1.5-30B")
        self.assertEqual(cat["license"], "Apache-2.0 + the Muse Glimmer Usage Policy")

    def test_the_default_pack_is_the_q5_default(self):
        pack = GL.default_pack()
        self.assertEqual([e["role"] for e in pack], ["model", "drafter", "mmproj"])
        model = pack[0]
        self.assertEqual(model["name"], "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")   # (the tree's name, GL0.1's fetch note)
        self.assertEqual(model["repo"], "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(model["revision"], GL.catalog()["revision"])
        self.assertTrue(model["revision"].startswith("916bf4e6737f"))
        # (ref/PLAN-glimmer.md §0: the model 15.69 GB, the DFlash-2 drafter Q4_K 1.88 GB, the mmproj 1.66 GB)
        self.assertEqual([e["gb"] for e in pack], [15.69, 1.88, 1.66])
        # (the pack is pinned - the manager's pins: name, exact size and sha256 all there, so it downloads)
        for e in pack:
            self.assertTrue(GL.pinned(e), f"{e['role']} is not pinned")
            self.assertIsInstance(e["size"], int)
            self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")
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
        # (every \"others\" repo is an external one - by its repo + revision - and its files are the manager's
        #  [size, sha256] pins: Saguaro made none of them, re-quantized none)
        self.assertEqual(sorted(GL.others()), ["ggml-org", "unsloth"])
        for key, o in GL.others().items():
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

    def test_the_importable_files_are_the_published_ones_q5(self):
        # (Q5: importable as published - --import-model matches a local copy by size and sha256 against every
        #  published GGUF: the default pack's three and the ggml-org / unsloth files, each pinned)
        imp = GL.importable()
        self.assertEqual(len(imp), 3 + len(GL.others()["ggml-org"]["files"]) + len(GL.others()["unsloth"]["files"]))
        for e in imp:
            self.assertEqual(set(e), {"name", "size", "sha256", "repo", "revision"})
            self.assertIsInstance(e["size"], int)
            self.assertGreater(e["size"], 0)
            self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(e["revision"], r"^[0-9a-f]{40}$")
        named = {(e["repo"], e["name"]) for e in imp}
        self.assertIn(("meta-models/Muse-Glimmer-1.5-30B-GGUF", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), named)
        self.assertIn(("ggml-org/Muse-Glimmer-1.5-30B-GGUF", "Muse-Glimmer-1.5-30B-Q8_0.gguf"), named)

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
        # (Q5: the high-accuracy option is ggml-org's whole Q8_0 pack - model + drafter + mmproj - and mangonel
        #  alone is offered it; every other host gets the Meta Q4_K pack and nothing else)
        pack = {"Muse-Glimmer-1.5-30B-Q8_0.gguf", "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"}
        for host in GL.hosts():
            extras = [e for e in GL.offered_for(host) if e["repo"] != GL.catalog()["repo"]]
            if host == "mangonel":
                self.assertEqual({e["name"] for e in extras}, pack,
                                 "mangonel is offered ggml-org's Q8_0 pack (the high-accuracy option, Q5)")
                for e in extras:
                    self.assertEqual(e["repo"], "ggml-org/Muse-Glimmer-1.5-30B-GGUF")
                    self.assertEqual(e["revision"], GL.others()["ggml-org"]["revision"])
                    self.assertTrue(GL.pinned(e), f"{e['name']} is pinned (the Q8_0 pack downloads)")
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
    def test_the_gate_holds_a_pack_that_is_not_pinned(self):
        # (synthetic: the tree has not pinned the pack - the gate holds all three and only the license files come
        #  down by name from the pinned revision.  Checked on a host with no extras, so the pack alone is what
        #  the gate holds; the real catalog's pins are checked in the entry-builds test below.)
        self.use(unfilled())
        for host in ("mortar", "paul", "mac"):
            off = GL.offered_for(host)
            self.assertEqual(GL.downloadable(host), [e for e in off if e["role"] == "license"])
            self.assertEqual(GL.download_gb(host), 0.0)
            self.assertEqual(GL.unpinned(off), ["model", "drafter", "mmproj"])

    def test_entry_refuses_while_the_pack_is_unpinned(self):
        self.use(unfilled())
        with self.assertRaises(ValueError) as cm:
            GL.entry("mortar")
        self.assertIn("meta-models/Muse-Glimmer-1.5-30B-GGUF@", str(cm.exception))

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

    def test_a_pinned_file_downloads_and_an_unpinned_one_is_held(self):
        # (synthetic: the model pinned with a stand-in digest, the drafter + mmproj not - the gate lets the model
        #  through, holds the rest, and the licenses come down by name)
        self.use(partly())
        off = GL.offered_for("mortar")
        self.assertEqual(GL.unpinned(off), ["drafter", "mmproj"])
        got = [(e["role"], e["name"]) for e in GL.downloadable("mortar")]
        self.assertEqual(got, [("model", "m.gguf"), ("license", "LICENSE"), ("license", "USAGE_POLICY.md")])
        self.assertAlmostEqual(GL.download_gb("mortar"), 15.69, places=2)

    def test_the_real_pack_is_pinned_and_the_entry_builds(self):
        # (the real catalog: the Q5 pack is pinned - the manager's pins - so it downloads, and the entry the
        #  setup's offer_download reads builds from it; mangonel's ggml-org Q8_0 pack (model + drafter + mmproj)
        #  rides along from that repo's own revision, its source recorded per file)
        m = GL.entry("mangonel")
        self.assertEqual(m["repo"], "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(m["revision"], GL.catalog()["revision"])
        self.assertEqual(set(m["files"]), {"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                                           "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                                           "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
                                           "Muse-Glimmer-1.5-30B-Q8_0.gguf",
                                           "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                                           "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"})
        self.assertEqual(m["sha256"]["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"],
                         "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91")
        self.assertEqual(m["sources"]["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"],
                         ("meta-models/Muse-Glimmer-1.5-30B-GGUF", GL.catalog()["revision"]))
        for q8 in ("Muse-Glimmer-1.5-30B-Q8_0.gguf", "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                   "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"):
            self.assertEqual(m["sources"][q8],
                             ("ggml-org/Muse-Glimmer-1.5-30B-GGUF", "4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa"))
        self.assertAlmostEqual(m["download_gb"], 53.86, places=2)
        self.assertEqual(m["license_files"], ["LICENSE", "USAGE_POLICY.md"])
        self.assertEqual(m["notice"], GL.notice())

    def test_the_url_is_the_pinned_revision(self):
        e = GL.default_pack()[0]
        self.assertEqual(GL.url(e), "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF"
                                    f"/resolve/{GL.catalog()['revision']}/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertTrue(GL.catalog()["revision"].startswith("916bf4e6737f"))   # (the tree's short pin)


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
            self.assertEqual(x["extra"], ["ggml-org/Muse-Glimmer-1.5-30B-Q8_0.gguf",
                                          "ggml-org/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                                          "ggml-org/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"]
                             if h == "mangonel" else [])

    def test_the_engine_is_named_and_is_the_planner(self):
        self.assertEqual(GL.ENGINE, {"target": "saguaro-model", "exe": "saguaro-model", "planner": True})
        self.assertEqual(GL.FAMILY, "glimmer")
        self.assertEqual(GL.NAME, "Muse-Glimmer-1.5-30B")


class TestHostConfig(unittest.TestCase):
    def test_the_model_host_serves_it(self):
        from serve import model_host
        c = GL.host_config("/opt/llm/models/Muse-Glimmer-1.5-30B", "/opt/llm/saguaro/build/saguaro-model", [0, 1, 2, 3])
        self.assertTrue(model_host.is_model_host(c))
        self.assertEqual((c["family"], c["tokenizer"], c["model_name"]), ("glimmer", "gguf", "Muse-Glimmer-1.5-30B"))
        self.assertTrue(c["pack"].endswith("/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"))
        self.assertTrue(c["mtp_pack"].endswith("/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"))
        self.assertEqual((c["devices"], c["max_context"], c["parallel"]), ([0, 1, 2, 3], 1048576, 2))
        self.assertEqual(c["draft"], GL.DRAFT)                # (the host's --draft defaults to 0)
        args = model_host.host_args(c)
        self.assertEqual(args[:2], ["/opt/llm/saguaro/build/saguaro-model", "--serve"])
        for flag, val in (("--family", "glimmer"), ("--mtp", c["mtp_pack"]), ("--devices", "0,1,2,3"),
                          ("--max-context", "1048576"), ("--parallel", "2"), ("--draft", str(GL.DRAFT))):
            self.assertEqual(args[args.index(flag) + 1], val, flag)
        self.assertNotIn("--kv-window", args)                 # (the host's own window)
        self.assertNotIn("devices", GL.host_config("/m", "/x/saguaro-model"))   # (absent: every visible card)
        solo = GL.host_config("/m", "/x/saguaro-model", files={"model": "a.gguf"})
        self.assertNotIn("mtp_pack", solo)
        self.assertNotIn("draft", solo)
        import maya_quants as Q
        self.assertEqual(Q.family_of(c), "glimmer")


class TestAbout(unittest.TestCase):
    def test_the_model_row_names_the_model_its_engine_and_its_place(self):
        a = GL.about()
        self.assertIn("Muse-Glimmer-1.5-30B", a)
        self.assertIn("saguaro-model", a)
        self.assertIn("extra model", a)                       # (Q17)
        self.assertIn("Apache-2.0", a)
        self.assertIn("USAGE_POLICY.md", a)
        # (no speed claim: G3 has not measured the family yet)
        self.assertNotIn("tok/s", a)


if __name__ == "__main__":
    unittest.main()