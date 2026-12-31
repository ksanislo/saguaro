"""tools/test_quant_tree_wiring.py - the tree's WIRING layer in saguaro.py (REVIEW-RESULT all-quants-setup-141 N3).

    python -m unittest tools.test_quant_tree_wiring

tools/test_quant_tree.py tests the tree module (tools/quant_tree.py) over catalog data.  This tests where the setup
reads that module - tree_rec, tree_leaf_setup, quant_option's routing, choose_quant_tree - the layer F2 and F3 live
in, which had no test.  Headless: patched cards, the setup's own MODELS and the real catalogs, a fake `fetch` /
`tree_download` that fails the test if a download is attempted; no GPU, no network, no engine.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys
import types
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import quant_tree as QT  # noqa: E402
import saguaro as maya  # noqa: E402  (nothing runs on import)


class _A:
    """A stand-in for the setup's argparse namespace: the attributes the wiring layer reads."""

    def __init__(self, **kw):
        self.backend = kw.get("backend", "cuda")
        self.yes = kw.get("yes", False)
        self.model = kw.get("model", None)
        self.quant = kw.get("quant", None)
        self.preview = kw.get("preview", False)
        self.check = kw.get("check", False)
        self.models_dir = kw.get("models_dir", None)
        self.gguf_dir = kw.get("gguf_dir", None)
        self.model_dir = kw.get("model_dir", None)
        self.download_model = kw.get("download_model", False)


def _patch_hardware(cards, ram):
    """Point the setup's card / RAM reads at a pretend PC (the preview harness's own trick, in-process)."""
    orig = (maya.setup_cards, maya.mem_gb)
    maya.setup_cards = lambda backend: [dict(g) for g in cards]
    maya.mem_gb = lambda: (ram, max(1.0, ram - 4.0))
    return orig


def _restore_hardware(orig):
    maya.setup_cards, maya.mem_gb = orig


# the plan's four PCs (tools/setup_preview.py's PCS table) and the flow's own pick for each (REVIEW-RESULT F2,
# measured: scratch/review/probe_glm_rec.out)
PLAN_PCS = {
    "1x16gb":     ([{"vram_gb": 16.0, "unified_memory": False}], 32.0,  "Maya-XS-IQ1_S"),
    "1x24gb":     ([{"vram_gb": 24.0, "unified_memory": False}], 64.0,  "Maya-XS-IQ1_S"),
    "2x24gb-p40": ([{"vram_gb": 24.0, "unified_memory": False}] * 2, 64.0, "Maya-S24"),
    "4x-t4":      ([{"vram_gb": 15.8, "unified_memory": False}] * 4, 128.0, "Maya-S24"),
}


class TreeRecIsTheFlowPick(unittest.TestCase):
    """F2: tree_rec("glm") reads the recommendation through the same glm_rec_leaf choose_model uses, so the tree's
    mark and the model question's answer are one computation - they cannot drift (the bug: tree_rec returned Maya-S24
    early for any all-cards-<=24.5GB PC, marking the wrong file on a 16 GB and a 24 GB card)."""

    def test_tree_rec_matches_the_flow_on_the_plans_four_pcs(self):
        for name, (cards, ram, expected) in PLAN_PCS.items():
            with self.subTest(name):
                orig = _patch_hardware(cards, ram)
                try:
                    pc = {"vram_gb": sum(g["vram_gb"] for g in cards), "ram_gb": ram}
                    tree = maya.tree_rec(_A(), "glm", pc)
                    # the flow's own pick, computed exactly as choose_model computes it (a fresh install: no inst
                    # quant, so a chosen-by-hand download is out; cuda, so no Metal EXL3 filter; the unlisted UD
                    # quants are out - A4, PLAN-glm-unsloth-prep, as choose_model's own filter has them)
                    opts = [q for q in maya.MODELS if q not in maya.MODELS_BY_HAND and q not in maya.UNLISTED]
                    room = maya.vram_and_ram(cards) - maya.GLM_RAM_SPARE_GB if cards else None
                    flow = maya.glm_rec_leaf(opts, cards, room)
                    self.assertEqual(tree, flow, f"{name}: the tree's mark is not the flow's pick")
                    self.assertEqual(tree, expected, f"{name}: the flow's pick changed")
                finally:
                    _restore_hardware(orig)

    def test_glm_rec_leaf_is_one_source_for_choose_model_and_tree(self):
        # (both surfaces read glm_rec_leaf: there is no second copy of the rule to drift)
        self.assertTrue(hasattr(maya, "glm_rec_leaf"))
        import inspect
        src = inspect.getsource(maya.tree_rec)
        self.assertIn("glm_rec_leaf", src, "tree_rec no longer reads the shared recommendation")

    def test_tree_rec_with_no_cards_is_the_first_candidate(self):
        # (a CPU-only PC: choose_model returns opts[0]; the old tree_rec returned the LARGEST non-EXL3 GGUF - fixed)
        orig = _patch_hardware([], 0.0)
        try:
            tree = maya.tree_rec(_A(), "glm", {"vram_gb": 0.0, "ram_gb": 0.0})
            opts = [q for q in maya.MODELS if q not in maya.MODELS_BY_HAND and q not in maya.UNLISTED]
            self.assertEqual(tree, maya.glm_rec_leaf(opts, [], None))
            self.assertEqual(tree, opts[0])
        finally:
            _restore_hardware(orig)

    def test_non_glm_uses_the_table_recommendation(self):
        # (the families whose flow has no card-based rule: QT.recommend over the PC dict, unchanged.  qfn is NOT one
        #  any more - tree_rec grew its qfn branch (F2, qfn_recommended_quant), which on a PC with no cards reads
        #  the machine's own cards and marks nothing (None), where the table says ud-q4_k_xl: on a Mac that failed
        #  here with None != 'ud-q4_k_xl'.  The families the table still answers are glimmer's and nemochonk's; the
        #  machine handed to tree_rec is the test's, patched, so no read of this PC can reach the pick.)
        orig = _patch_hardware([{"vram_gb": 24.0, "unified_memory": False}], 64.0)
        try:
            pc = {"vram_gb": 24.0, "ram_gb": 64.0}
            for mid in ("glimmer", "nemochonk"):
                with self.subTest(model=mid):
                    self.assertEqual(maya.tree_rec(_A(), mid, pc), QT.recommend(mid, pc))
        finally:
            _restore_hardware(orig)

    def test_mm3_tree_rec_matches_the_flow_on_the_plans_four_pcs(self):
        # (F2 on MiniMax: the table's rec was "exl3" for every PC while choose_mm3_quant recommends the largest
        #  published Maya GGUF a PC's VRAM + RAM hold - the tree marked a file the flow would never pick.  Both
        #  surfaces now read mm3_rec_leaf, so they cannot drift.)
        for name, (cards, ram, expected) in {
            "1x16gb":     ([{"vram_gb": 16.0, "unified_memory": False}], 32.0,  "gguf-xs"),
            "1x24gb":     ([{"vram_gb": 24.0, "unified_memory": False}], 64.0,  "gguf-xs"),
            "2x24gb-p40": ([{"vram_gb": 24.0, "unified_memory": False}] * 2, 64.0, "gguf-xs"),
            "4x-t4":      ([{"vram_gb": 15.8, "unified_memory": False}] * 4, 128.0, "gguf-s"),
        }.items():
            with self.subTest(name):
                orig = _patch_hardware(cards, ram)
                try:
                    pc = {"vram_gb": sum(g["vram_gb"] for g in cards), "ram_gb": ram}
                    tree = maya.tree_rec(_A(), "mm3", pc)
                    ggufs = [k for k in ("gguf-xs", "gguf-s") if maya.mm3_gguf_published(k)]
                    flow = maya.mm3_rec_leaf(ggufs, pc["vram_gb"] + pc["ram_gb"])
                    self.assertEqual(tree, flow, f"{name}: the tree's mark is not the flow's pick")
                    self.assertEqual(tree, expected, f"{name}: the flow's pick changed")
                finally:
                    _restore_hardware(orig)

    def test_mm3_rec_leaf_is_one_source_for_choose_mm3_and_tree(self):
        # (both surfaces read mm3_rec_leaf: there is no second copy of the rule to drift)
        self.assertTrue(hasattr(maya, "mm3_rec_leaf"))
        import inspect
        src = inspect.getsource(maya.tree_rec)
        self.assertIn("mm3_rec_leaf", src, "tree_rec no longer reads the shared recommendation")

    def test_ik2_tree_rec_matches_the_flow(self):
        # (F2 on Inkling 2: tree_rec("ik2") reads ik2_recommend through the cards the flow hands it, so the tree's
        #  mark and the files question's answer are one computation - the table's rec was "ud-q4_k_xl" for every PC
        #  while the flow recommends strata-sq-20 on a 24 GB card that holds the original weights' experts.
        #  zstd is patched on: the Strata recommendation is this PC's only where a build would find zstd (#70))
        cards = [{"vram_gb": 23.5, "unified_memory": False}]
        pc = {"vram_gb": 23.5, "ram_gb": 64.0, "backend": "cuda"}
        with patch.object(maya, "zstd_available", lambda *a, **k: True):
            self.assertEqual(maya.tree_rec(_A(), "ik2", pc, cards=cards), maya.ik2_recommend(cards, False))
            self.assertEqual(maya.tree_rec(_A(), "ik2", pc, cards=cards), "strata-sq-20")


class TreeLeafSetupPreview(unittest.TestCase):
    """F3: --setup --preview --quant <catalog leaf> must say the download, never do it.  The bug: main() ran
    tree_leaf_setup (:17684) 60 lines before the preview dispatch (:17745), so run_preview's fetch / models_folder
    patches never applied and the file downloaded into the REAL models folder under --preview - against the
    preview's contract (tools/setup_preview.py:16,:576).  A published catalog leaf, headless: tree_download and
    fetch fail the test if they are reached under --preview."""

    LEAF = "unsloth/GLM-5.3-Flash-GGUF:UD-IQ2_XXS"   # a GLM catalog leaf the setup does not pack (4 files, ~102 GB)

    def test_preview_says_the_download_and_fetches_nothing(self):
        lines = []

        def boom(*a, **k):
            raise AssertionError("tree_leaf_setup must not download or touch the models folder under --preview")

        names = ("tree_download", "fetch", "fetch_files", "say", "ok", "models_folder")
        orig = {n: getattr(maya, n) for n in names}
        maya.tree_download = boom
        maya.fetch = boom
        maya.fetch_files = boom
        maya.models_folder = boom                     # (not reached under preview either: the guard returns first)
        maya.say = lambda *a: lines.append(" ".join(map(str, a)))
        maya.ok = lambda *a: lines.append(" ".join(map(str, a)))
        try:
            a = _A(preview=True, backend="cuda")
            a._tree_leaf = ("glm", self.LEAF)
            rc = maya.tree_leaf_setup(a)
            self.assertEqual(rc, 0)
            text = "\n".join(lines)
            self.assertIn("would download", text)
            self.assertIn("nothing is fetched", text)
            self.assertIn(self.LEAF, text)
        finally:
            for n, fn in orig.items():
                setattr(maya, n, fn)

    def test_preview_with_a_given_dir_says_the_real_run_would_look_there_first(self):
        # (REVIEW-RESULT N2: the given-dir block (PLAN item 3) runs after this guard, so the preview's line would
        #  say a download into the models folder where the real run looks in --gguf-dir / --model-dir first - the
        #  line says what the real run would do: the files used in place when they are the ones, else a refusal)
        lines = []

        def boom(*a, **k):
            raise AssertionError("nothing may be downloaded, fetched or written under --preview, given dir or not")

        names = ("tree_download", "fetch", "fetch_files", "say", "ok", "models_folder")
        orig = {n: getattr(maya, n) for n in names}
        maya.tree_download = boom
        maya.fetch = boom
        maya.fetch_files = boom
        maya.models_folder = boom                     # (the given folder stands in for it: not reached)
        maya.say = lambda *a: lines.append(" ".join(map(str, a)))
        maya.ok = lambda *a: lines.append(" ".join(map(str, a)))
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                a = _A(preview=True, backend="cuda")
                a.gguf_dir = td
                a._tree_leaf = ("glm", self.LEAF)
                rc = maya.tree_leaf_setup(a)
            self.assertEqual(rc, 0)
            text = "\n".join(lines)
            self.assertIn(td, text)
            self.assertIn("used in place", text)
            self.assertIn("refusal", text)
            self.assertNotIn("would download", text)  # (the models folder's download is not what the run would do)
        finally:
            for n, fn in orig.items():
                setattr(maya, n, fn)

    def test_without_preview_routes_to_tree_download(self):
        # (the real path is unchanged - with the yes item 2's question asks for: --download-model answers it yes)
        import tempfile
        called = {}
        names = ("tree_download", "say", "ok", "models_folder")
        orig = {n: getattr(maya, n) for n in names}
        maya.tree_download = lambda a, mid, leaf, d: (called.update(mid=mid, leaf=leaf, d=str(d)), True)[1]
        maya.say = lambda *a: None
        maya.ok = lambda *a: None
        try:
            with tempfile.TemporaryDirectory() as td:
                maya.models_folder = lambda a, inst: pathlib.Path(td)
                a = _A(preview=False, backend="cuda")
                a.download_model = True
                a._tree_leaf = ("glm", self.LEAF)
                rc = maya.tree_leaf_setup(a)
                self.assertEqual(rc, 0)
                self.assertEqual(called.get("mid"), "glm")
                self.assertEqual(called.get("leaf"), self.LEAF)
                import re
                self.assertTrue(called["d"].endswith(re.sub(r"[^A-Za-z0-9._-]+", "-", self.LEAF)),
                                f"the folder {called['d']!r} does not name the leaf")
        finally:
            for n, fn in orig.items():
                setattr(maya, n, fn)


class TreeOfferable(unittest.TestCase):
    """N1: a file the tree offers passes the same two checks on the front list as inside a branch - one the engine
    cannot run here is listed but not offered (its state and why are said); one bigger than this PC's memory gets the
    warning and an answer, never a refusal (PLAN item 2 / D-020 / D-041).  tree_offerable is that check."""

    PC = {"vram_gb": 24.0, "ram_gb": 64.0}

    def _run(self, f, *, yes=False, answer="n", budget=100e9):
        warned, asked = [], []
        orig = (maya.warn, maya.ask, maya.menu_budget_bytes)
        maya.warn = lambda *a: warned.append(" ".join(str(x) for x in a))
        maya.ask = lambda q, o, d, y: (asked.append(q), answer)[1]
        maya.menu_budget_bytes = lambda pc: budget
        try:
            got = maya.tree_offerable(_A(yes=yes), f, self.PC)
        finally:
            maya.warn, maya.ask, maya.menu_budget_bytes = orig
        return got, warned, asked

    def test_a_file_that_runs_and_fits_is_offered(self):
        f = QT.File("own", "q", "Q", 50.0, "maya", state="")
        got, warned, asked = self._run(f)
        self.assertTrue(got)
        self.assertEqual(warned, [])
        self.assertEqual(asked, [])

    def test_a_file_the_engine_cannot_run_is_listed_but_not_offered(self):
        f = QT.File("catalog", "leaf", "Shown", 50.0, "x", state="not supported yet", why="the gate says no")
        got, warned, asked = self._run(f)
        self.assertFalse(got)
        self.assertEqual(asked, [])                              # (not a size question: no "install anyway")
        self.assertTrue(any("listed but not offered" in w and "the gate says no" in w for w in warned), warned)

    def test_a_file_too_big_warns_and_asks_and_a_no_is_not_refused_silently(self):
        f = QT.File("own", "big", "Big", 500.0, "maya", state="")   # (500 GB > the 100 GB budget)
        got, warned, asked = self._run(f, yes=False, answer="n")
        self.assertFalse(got)
        self.assertTrue(any("bigger than this PC's memory" in w for w in warned), warned)
        self.assertEqual(asked, ["Install it anyway? (y/n)"])

    def test_a_file_too_big_is_taken_on_yes_without_asking(self):
        f = QT.File("own", "big", "Big", 500.0, "maya", state="")
        got, warned, asked = self._run(f, yes=True)
        self.assertTrue(got)
        self.assertTrue(any("bigger than this PC's memory" in w for w in warned), warned)
        self.assertEqual(asked, [])                              # (--yes answers it: the warning stands, no question)

    def test_a_yes_answers_the_size_question_too(self):
        f = QT.File("own", "big", "Big", 500.0, "maya", state="")
        got, warned, asked = self._run(f, yes=False, answer="y")
        self.assertTrue(got)                                     # (the user said yes at the question)
        self.assertEqual(asked, ["Install it anyway? (y/n)"])

    def test_no_file_to_check_is_offered(self):
        got, warned, asked = self._run(None)
        self.assertTrue(got)
        self.assertEqual(warned, [])


class ChooseQuantTreeFrontOffers(unittest.TestCase):
    """N1 on the front path itself: before, choose_quant_tree returned the front pick with neither check; now a front
    pick the engine cannot run here is said and not returned, and the question is asked again.  ds4-1017's gguf-q8 is
    the one "not supported yet" front pick in the nine catalogs (probed); the walk terminates because `choose` is fed
    a finite sequence of answers."""

    def test_front_path_refuses_a_pick_the_engine_cannot_run(self):
        pc = {"vram_gb": 24.0, "ram_gb": 64.0}
        tree = QT.build("ds4-1017", pc, "cuda")
        _options, keys, _default = QT.front_rows(tree, pc)
        bad = keys.index("gguf-q8")                              # (the one "not supported yet" front pick)
        good = None
        for i, k in enumerate(keys):
            f = next((x for x in tree.front if x.leaf == k), None)
            if f is not None and f.selectable:
                good = i
                break
        self.assertIsNotNone(good, "ds4-1017 has no selectable front pick to fall back to")
        answers = [bad, good]
        warned = []
        orig = (maya.choose, maya.warn, maya.menu_budget_bytes)
        maya.choose = lambda q, intro, options, default, yes, outro=(): answers.pop(0)
        maya.warn = lambda *a: warned.append(" ".join(str(x) for x in a))
        maya.menu_budget_bytes = lambda p: 1e13                  # (isolate the selectable check: nothing is "too big")
        try:
            leaf = maya.choose_quant_tree(_A(yes=False), "ds4-1017", pc, "cuda", None)
        finally:
            maya.choose, maya.warn, maya.menu_budget_bytes = orig
        self.assertEqual(leaf, keys[good], "the front path did not return the selectable pick it asked for next")
        self.assertNotEqual(leaf, "gguf-q8", "the front path returned a pick the engine cannot run")
        self.assertTrue(any("is listed but not offered" in w and "not supported yet" in w for w in warned), warned)
        self.assertEqual(answers, [], "the front path did not ask again after the refusal")

    def test_yes_falls_back_to_an_offered_pick_instead_of_asking_forever(self):
        # (ds4-1017's recommendation is gguf-q8, which the catalog marks "not supported yet" though the flow packs it
        # with its own tables.  --yes is answered that pick every time, so the front path must fall back to a pick the
        # engine can run rather than re-ask the same refused one forever.  The guard below fails the test, not hangs.)
        pc = {"vram_gb": 24.0, "ram_gb": 64.0}
        tree = QT.build("ds4-1017", pc, "cuda")
        calls, warned = [], []
        orig = (maya.choose, maya.warn, maya.menu_budget_bytes)

        def fake_choose(q, intro, options, dflt, yes, outro=()):
            calls.append(q)
            if len(calls) > 3:
                raise AssertionError("the --yes walk looped: it re-asked the same refused pick")
            return dflt

        maya.choose = fake_choose
        maya.warn = lambda *a: warned.append(" ".join(str(x) for x in a))
        maya.menu_budget_bytes = lambda p: 1e13               # (isolate the selectable check)
        try:
            leaf = maya.choose_quant_tree(_A(yes=True), "ds4-1017", pc, "cuda", None)
        finally:
            maya.choose, maya.warn, maya.menu_budget_bytes = orig
        self.assertEqual(len(calls), 1, "the --yes walk asked more than once; it should fall back, not loop")
        self.assertTrue(any(x.leaf == leaf and x.selectable for x in tree.front),
                        f"the --yes walk returned {leaf!r}, which is not an offered front pick")


class YesWalkGuards(unittest.TestCase):
    """REVIEW-RESULT's O1 guard: under --yes a refused pick is never re-asked forever.  The front path falls back to
    the first offered pick and, when the front list holds none, ends in a refusal instead of looping; the branch
    path (the same latent loop) falls on to the branch's next offered file, or backs out to the front.  A fake tree
    whose files carry the states, headless."""

    PC = {"vram_gb": 24.0, "ram_gb": 64.0}

    def _tree(self, front_selectable, branch_selectable):
        t = QT.Tree("fake", None, "cuda", {"quants": {}})
        t.front = [QT.File("catalog", f"leaf{i}", f"Leaf {i}", 10.0 + i, "x",
                           state="" if s else "not supported yet", why="" if s else "the gate says no")
                   for i, s in enumerate(front_selectable)]
        t.branches = [QT.Branch("x", [QT.File("catalog", "b0", "B0", 5.0, "x",
                                              state="" if branch_selectable[0] else "not supported yet",
                                              why="" if branch_selectable[0] else "the gate says no"),
                                      QT.File("catalog", "b1", "B1", 15.0, "x", state="")])]
        return t

    def _run(self, tree, answers, yes=True):
        calls, warned = [], []
        orig = (maya.QT.build, maya.choose, maya.warn, maya.menu_budget_bytes)
        maya.QT.build = lambda *a, **k: tree
        maya.choose = lambda q, intro, options, default, y, outro=(): (calls.append(q), answers.pop(0))[1]
        maya.warn = lambda *a: warned.append(" ".join(str(x) for x in a))
        maya.menu_budget_bytes = lambda p: 1e13               # (isolate the selectable check: nothing is "too big")
        try:
            return maya.choose_quant_tree(_A(yes=yes), "fake", self.PC, "cuda", None), calls, warned
        finally:
            maya.QT.build, maya.choose, maya.warn, maya.menu_budget_bytes = orig

    def test_yes_front_with_nothing_selectable_ends_in_a_refusal_not_a_loop(self):
        tree = self._tree([False, False], [True])
        ended = []
        orig_fail = maya.fail
        maya.fail = lambda msg, hint=None, end=None: (ended.append(msg), sys.exit(1))
        try:
            with self.assertRaises(SystemExit):
                self._run(tree, [0])
        finally:
            maya.fail = orig_fail
        self.assertTrue(ended and "not offered" in ended[0], f"the front path did not end in a refusal: {ended}")
        # (one question asked: the refusal ended the walk instead of re-asking the same refused pick)

    def test_yes_branch_falls_on_to_the_next_offered_file(self):
        tree = self._tree([True], [False, True])
        # (the front's branch entry, then the branch's first file - the one the catalog holds back)
        leaf, calls, warned = self._run(tree, [1, 0])
        self.assertEqual(leaf, "b1", "the branch path did not fall on to the next offered file")
        self.assertEqual(len(calls), 2, "the branch path re-asked under --yes")
        self.assertTrue(any("listed but not offered" in w for w in warned), warned)


class TreeRoute(unittest.TestCase):
    """PLAN item 1's routing, the one --quant reads too (quant_option) and the choosers' tree pick goes through:
    a flow key returns unchanged for the family's tested path; a catalog-only leaf is taken (download + the
    open-item note) and the setup ends there - SystemExit 0, as --quant's tree_leaf_setup does."""

    LEAF = "unsloth/GLM-5.3-Flash-GGUF:UD-IQ2_XXS"   # (a GLM catalog leaf the setup does not pack)

    def test_a_flow_leaf_returns_unchanged(self):
        def boom(*a, **k):
            raise AssertionError("a flow leaf must not be downloaded")
        orig = maya.tree_leaf_take
        maya.tree_leaf_take = boom
        try:
            self.assertEqual(maya.tree_route(_A(), "glm", "Maya-S24"), "Maya-S24")
            self.assertEqual(maya.tree_route(_A(), "glm", "Maya-S24"), "Maya-S24")
        finally:
            maya.tree_leaf_take = orig

    def test_a_catalog_leaf_is_taken_and_the_setup_ends(self):
        taken = []
        orig = maya.tree_leaf_take
        maya.tree_leaf_take = lambda a, mid, leaf, label: taken.append((mid, leaf, label))
        try:
            with self.assertRaises(SystemExit) as cm:
                maya.tree_route(_A(), "glm", self.LEAF)
            self.assertEqual(cm.exception.code, 0)
        finally:
            maya.tree_leaf_take = orig
        self.assertEqual(taken, [("glm", self.LEAF, self.LEAF)])   # (the leaf names itself: no "--quant" prefix)

    def test_preview_and_check_end_the_same_way(self):
        # (what the take does under --preview / --check - say, never fetch - is pinned by TreeLeafSetupPreview;
        #  here: tree_route asks for the take in both modes and ends the setup either way)
        for flag in ("preview", "check"):
            with self.subTest(flag):
                taken = []
                orig = maya.tree_leaf_take
                maya.tree_leaf_take = lambda a, mid, leaf, label: taken.append((mid, leaf))
                try:
                    with self.assertRaises(SystemExit):
                        maya.tree_route(_A(**{flag: True}), "glm", self.LEAF)
                finally:
                    maya.tree_leaf_take = orig
                self.assertEqual(taken, [("glm", self.LEAF)])


class TreeChoose(unittest.TestCase):
    """The choosers' entry point (PLAN item 1's surfaces - the text menu and the TUI, which renders the same
    choose() calls): the tree as the family's files question - rec from tree_rec, the setup before's file the
    default, the family's gate a refusal around it - and None (the caller's own menu stands) when the family has
    no tree or under --check."""

    def test_no_catalog_falls_back_to_the_callers_menu(self):
        # (QT.build None - a catalog missing or damaged: the tree has nothing to offer, the caller's menu stands)
        orig = _patch_hardware([{"vram_gb": 16.0, "unified_memory": False}], 32.0)
        ob = maya.QT.build
        maya.QT.build = lambda *a, **k: None
        try:
            self.assertIsNone(maya.tree_choose(_A(), "glm", None))
        finally:
            maya.QT.build = ob
            _restore_hardware(orig)

    def test_under_check_nothing_is_asked(self):
        orig = _patch_hardware([], 64.0)
        try:
            self.assertIsNone(maya.tree_choose(_A(check=True), "glm", None))
        finally:
            _restore_hardware(orig)

    def test_the_pick_is_the_recommendation_on_a_fresh_install(self):
        orig = _patch_hardware([{"vram_gb": 16.0, "unified_memory": False}], 32.0)
        calls = []
        oc, ob = maya.choose, maya.menu_budget_bytes
        maya.choose = lambda q, intro, options, default, yes, outro=(): (calls.append(q), default)[1]
        maya.menu_budget_bytes = lambda p: 1e13               # (isolate the size question: the pick is offered)
        try:
            leaf = maya.tree_choose(_A(), "glm", None)
        finally:
            maya.choose, maya.menu_budget_bytes = oc, ob
            _restore_hardware(orig)
        self.assertEqual(leaf, "Maya-XS-IQ1_S")   # (the 16 GB PC's pick - tree_rec, the flow's own rule)
        self.assertEqual(len(calls), 1)

    def test_the_gate_refuses_with_its_reason(self):
        orig = _patch_hardware([{"vram_gb": 24.0, "unified_memory": False}], 64.0)
        oc, of, ob = maya.choose, maya.fail, maya.menu_budget_bytes
        ended = []
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        maya.fail = lambda msg, hint=None, end=None: (ended.append(msg), sys.exit(1))
        maya.menu_budget_bytes = lambda p: 1e13
        try:
            with self.assertRaises(SystemExit):
                maya.tree_choose(_A(), "glm", None, gate=lambda leaf: "an EXL3 quant runs on NVIDIA GPUs only")
        finally:
            maya.choose, maya.fail, maya.menu_budget_bytes = oc, of, ob
            _restore_hardware(orig)
        self.assertTrue(ended and "EXL3" in ended[0], ended)

    def test_a_gated_pick_is_said_with_its_reason_and_reasked_once(self):
        # (REVIEW-RESULT's O-gate, round 2's decision point A: a pick the gate would refuse is said with its
        #  reason and re-asked - one re-ask, then the setup ends.  Here the re-ask takes a pick the gate takes,
        #  so the setup goes on with it; the bounded end is test_the_gate_refuses_with_its_reason - the gate
        #  refusing every pick, asked twice, ends.)
        orig = _patch_hardware([{"vram_gb": 24.0, "unified_memory": False}], 64.0)
        oc, ow, ob = maya.choose, maya.warn, maya.menu_budget_bytes
        calls, warned, refused = [], [], []
        picks = iter([0, 1])                       # the first ask takes the recommendation (front[0]), the re-ask the next pick
        def pick(q, intro, options, default, yes, outro=()):
            calls.append(q)
            return next(picks)
        def gate(leaf):
            refused.append(leaf)
            return "an EXL3 quant runs on NVIDIA GPUs only" if len(refused) == 1 else None
        maya.choose, maya.warn, maya.menu_budget_bytes = pick, (lambda *a: warned.append(" ".join(str(x) for x in a))), (lambda p: 1e13)
        try:
            leaf = maya.tree_choose(_A(), "glm", None, gate=gate)
        finally:
            maya.choose, maya.warn, maya.menu_budget_bytes = oc, ow, ob
            _restore_hardware(orig)
        self.assertEqual(len(calls), 2, "the refused pick was not re-asked exactly once")
        self.assertEqual(len(refused), 2)
        self.assertNotEqual(leaf, refused[0], "the gated pick was taken after all")
        self.assertTrue(any("not taken on this PC" in w and "EXL3" in w for w in warned), warned)

    def test_a_refused_before_falls_back_to_the_recommendation(self):
        # (ds4-1017: the setup before's file exl3 on a PC the flow's EXL3 gate does not take - as the flow's own
        #  menu did, a file it would not list is out, the recommendation stands.  --yes so the walk is finite:
        #  the tree's own --yes fallback takes the first front pick the engine can run.)
        orig = _patch_hardware([{"vram_gb": 24.0, "unified_memory": False}], 64.0)
        oc, ow, ob = maya.choose, maya.warn, maya.menu_budget_bytes
        calls, warned = [], []
        maya.choose = lambda q, intro, options, default, yes, outro=(): (calls.append(q), default)[1]
        maya.warn = lambda *a: warned.append(" ".join(str(x) for x in a))
        maya.menu_budget_bytes = lambda p: 1e13
        try:
            leaf = maya.tree_choose(_A(yes=True), "ds4-1017", "exl3",
                                    gate=lambda l: "the EXL3 quants need NVIDIA from 6.1 on" if l == "exl3" else None)
        finally:
            maya.choose, maya.warn, maya.menu_budget_bytes = oc, ow, ob
            _restore_hardware(orig)
        self.assertNotEqual(leaf, "exl3", "the refused setup-before's file was taken")
        self.assertTrue(any("not taken on this PC" in w for w in warned), warned)
        self.assertLessEqual(len(calls), 4, "the fallback re-asked more than the tree's own walk")


class TreeLeafTakeCheck(unittest.TestCase):
    """--check checks only: a catalog leaf named with --check (tree_leaf_setup / tree_leaf_take's guard) is said,
    never downloaded - the preview's contract (F3) extended to the diagnostic."""

    LEAF = "unsloth/GLM-5.3-Flash-GGUF:UD-IQ2_XXS"

    def test_check_says_the_download_and_fetches_nothing(self):
        lines = []

        def boom(*a, **k):
            raise AssertionError("--check must not download or touch the models folder")

        names = ("tree_download", "fetch", "fetch_files", "models_folder")
        orig = {n: getattr(maya, n) for n in names}
        for n in names:
            setattr(maya, n, boom)
        say_orig, ok_orig = maya.say, maya.ok
        maya.say = lambda *a: lines.append(" ".join(map(str, a)))
        maya.ok = lambda *a: lines.append(" ".join(map(str, a)))
        try:
            a = _A(check=True, backend="cuda")
            a._tree_leaf = ("glm", self.LEAF)
            self.assertEqual(maya.tree_leaf_setup(a), 0)
            text = "\n".join(lines)
            self.assertIn("check: would download", text)
            self.assertIn("nothing is fetched", text)
            self.assertIn(self.LEAF, text)
        finally:
            for n, fn in orig.items():
                setattr(maya, n, fn)
            maya.say, maya.ok = say_orig, ok_orig


class TreeLeafTakeAsks(unittest.TestCase):
    """PLAN-quant-no-surprise-download-145 item 2: tree_leaf_take asks before it downloads, like offer_download -
    the size, the folder and the free space are in the question; --yes answers it no, --download-model answers it
    yes; without a yes the setup ends with the command that would download it.  Headless: a fake tree_download /
    ask; no GPU, no network."""

    LEAF = "unsloth/GLM-5.3-Flash-GGUF:UD-IQ2_XXS"   # (a GLM catalog leaf the setup does not pack)

    def _run(self, *, yes=False, download_model=False, answer="n", asked=None, events=None):
        import tempfile
        called, lines = [], []
        names = ("tree_download", "say", "ok", "models_folder")
        orig = {n: getattr(maya, n) for n in names}
        ask_orig = maya.ask

        def _say(*a):
            t = " ".join(map(str, a))
            lines.append(t)
            if events is not None:
                events.append(("say", t))

        def _ask(q, o, dflt, y):
            if asked is not None:
                asked.append((q, dflt, y))
            if events is not None:
                events.append(("ask", q))
            return answer

        maya.tree_download = lambda a, mid, leaf, d: (called.append((mid, leaf, str(d))), True)[1]
        maya.say = _say
        maya.ok = lambda *a: lines.append(" ".join(map(str, a)))
        maya.models_folder = None                     # (set inside the temp folder below)
        try:
            with tempfile.TemporaryDirectory() as td:
                maya.models_folder = lambda a, inst: pathlib.Path(td)
                if asked is not None:
                    maya.ask = _ask
                a = _A(preview=False, backend="cuda", yes=yes, download_model=download_model)
                a._tree_leaf = ("glm", self.LEAF)
                rc = maya.tree_leaf_setup(a)
                text = "\n".join(lines)
            return rc, called, asked or [], text, td
        finally:
            for n, fn in orig.items():
                setattr(maya, n, fn)
            maya.ask = ask_orig

    def test_the_question_comes_before_the_download_and_a_no_ends_it(self):
        asked = []
        rc, called, asked, text, td = self._run(answer="n", asked=asked)
        self.assertEqual(rc, 0)
        self.assertEqual(called, [], "a no answer must not download")
        self.assertEqual(len(asked), 1, asked)
        q, default, yes = asked[0]
        self.assertEqual((default, yes), ("n", False))
        self.assertIn("GB", q)                       # (the size ...)
        self.assertIn("glm", q)                      # (the folder ...)
        self.assertIn("free", q)                     # (and the free space ...)
        self.assertIn("Nothing was downloaded", text)
        self.assertIn("curl", text)                  # (the command that would download it, said at the end)

    def test_yes_answers_the_question_no(self):
        # (the real ask: --yes takes the default - no - with no input at all)
        rc, called, _asked, text, _td = self._run(yes=True)
        self.assertEqual(rc, 0)
        self.assertEqual(called, [], "--yes must not download")
        self.assertIn("Nothing was downloaded", text)

    def test_download_model_answers_yes_without_asking(self):
        def boom(*a, **k):
            raise AssertionError("--download-model must not ask")
        ask_orig = maya.ask
        maya.ask = boom
        try:
            rc, called, _asked, _text, _td = self._run(download_model=True)
        finally:
            maya.ask = ask_orig
        self.assertEqual(rc, 0)
        self.assertEqual(len(called), 1, "--download-model downloads without asking")
        self.assertEqual(called[0][0], "glm")
        self.assertEqual(called[0][1], self.LEAF)

    def test_the_open_item_is_said_before_the_question(self):
        # (PLAN item 4: a pick the setup cannot write a config for yet - said BEFORE the download question)
        asked, events = [], []
        rc, called, _asked, text, _td = self._run(answer="y", asked=asked, events=events)
        self.assertEqual(rc, 0)
        self.assertEqual(len(called), 1, "the yes answer downloads")
        kinds = [e[0] for e in events]
        self.assertIn("ask", kinds)
        note = next(i for i, e in enumerate(events) if e[0] == "say" and "open item" in e[1])
        self.assertLess(note, kinds.index("ask"), "the open item must be said before the download question")


class TreeLeafTakeGivenDir(unittest.TestCase):
    """PLAN-quant-no-surprise-download-145 item 3: --gguf-dir / --model-dir given and the pick is a published file -
    the option is never ignored: the files there are used in place when they are the ones, else a plain refusal
    naming what is missing.  A fake fetch_plan (one small file, a real sha256); headless, no GPU, no network."""

    LEAF = "unsloth/GLM-5.3-Flash-GGUF:UD-IQ2_XXS"   # (a GLM catalog leaf the setup does not pack)
    NAME = "GLM-5.3-Flash-UD-IQ2_XXS.gguf"
    CONTENT = b"test data"

    def _run(self, *, content=None, drop=False, wrong_sha=False, option="gguf_dir"):
        import tempfile
        called, lines, failures = [], [], []
        names = ("tree_download", "say", "ok", "warn", "rotational")
        orig = {n: getattr(maya, n) for n in names}
        ask_orig, fail_orig, plan_orig = maya.ask, maya.fail, maya.QT.fetch_plan

        def boom(*a, **k):
            raise AssertionError("the option is honoured: no download question may be asked")

        def boom_folder(a, inst):
            raise AssertionError("the option is honoured: the models folder is not needed")

        maya.tree_download = lambda a, mid, leaf, d: (called.append((mid, leaf)), True)[1]
        maya.say = lambda *a: lines.append(" ".join(map(str, a)))
        maya.ok = lambda *a: lines.append(" ".join(map(str, a)))
        maya.warn = lambda *a: lines.append(" ".join(map(str, a)))
        maya.rotational = lambda p: False
        maya.fail = lambda msg, hint="": (failures.append((msg, hint)),
                                          (_ for _ in ()).throw(SystemExit(1)))
        maya.ask = boom
        maya.models_folder = boom_folder
        try:
            with tempfile.TemporaryDirectory() as td:
                sha = hashlib.sha256(content if content is not None else self.CONTENT).hexdigest()
                plan = {"repo": "unsloth/GLM-5.3-Flash-GGUF", "revision": "r" * 40,
                        "files": [{"path": self.NAME, "size": len(self.CONTENT),
                                   "sha256": "0" * 64 if wrong_sha else sha, "role": "model"}],
                        "companions": [], "total_gb": len(self.CONTENT) / 1e9}
                maya.QT.fetch_plan = lambda mid, leaf, catalog_dir=None: plan
                src = pathlib.Path(td) / "given"
                src.mkdir()
                if not drop:
                    (src / self.NAME).write_bytes(self.CONTENT if content is None else content)
                a = _A(preview=False, backend="cuda")
                setattr(a, option, str(src))
                a._tree_leaf = ("glm", self.LEAF)
                try:
                    maya.tree_leaf_take(a, "glm", self.LEAF, "--quant UD-IQ2_XXS")
                    rc = 0
                except SystemExit as e:
                    rc = e.code
                text = "\n".join(lines)
            return rc, called, failures, text
        finally:
            for n, fn in orig.items():
                setattr(maya, n, fn)
            maya.ask, maya.fail, maya.QT.fetch_plan = ask_orig, fail_orig, plan_orig

    def test_the_files_there_are_used_in_place(self):
        rc, called, failures, text = self._run()
        self.assertEqual((rc, called, failures), (0, [], []))
        self.assertIn("used in place", text)
        self.assertIn("open item", text)            # (the note still says what the file cannot do yet)

    def test_model_dir_is_honoured_too(self):
        rc, called, failures, text = self._run(option="model_dir")
        self.assertEqual((rc, called, failures), (0, [], []))
        self.assertIn("used in place", text)

    def test_a_missing_file_is_refused_naming_it(self):
        rc, called, failures, _text = self._run(drop=True)
        self.assertEqual(rc, 1)
        self.assertEqual(called, [], "a refusal must not download")
        self.assertEqual(len(failures), 1)
        self.assertIn("does not hold all of", failures[0][0])
        self.assertIn(self.NAME, failures[0][0])

    def test_a_file_that_is_not_the_one_is_refused(self):
        rc, called, failures, _text = self._run(wrong_sha=True)
        self.assertEqual(rc, 1)
        self.assertEqual(called, [], "a refusal must not download")
        self.assertIn("sha256 does not match", failures[0][0])

    def test_a_partial_file_names_its_size(self):
        rc, called, failures, _text = self._run(content=b"short")
        self.assertEqual(rc, 1)
        self.assertEqual(called, [], "a refusal must not download")
        self.assertIn("not the file", failures[0][0])


class ChooseDs4Tree(unittest.TestCase):
    """F1 on DeepSeek's surface: choose_ds4_quant presents the tree - the flow's own default (ds4_default_quant,
    the UD size this PC's VRAM + RAM hold, else the Q8 where no Maya quant is published) marked, the setup before's
    file the default inside its branch, the EXL3 gate a refusal around it with the flow's reason, a catalog file the
    setup does not pack taken and the setup ended."""

    def _run(self, prev=None, cards=None, ram=64.0, **kw):
        orig = _patch_hardware(cards if cards is not None else
                               [{"vram_gb": 24.0, "unified_memory": False}], ram)
        og, oc, ob = maya.S.gpus, maya.choose, maya.menu_budget_bytes
        maya.S.gpus = lambda: [{"arch": 86, "vram_gb": 24.0}]
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        maya.menu_budget_bytes = lambda p: 1e13               # (isolate the size question: the pick is offered)
        try:
            return maya.choose_ds4_quant(_A(**kw), prev or {})
        finally:
            maya.S.gpus, maya.choose, maya.menu_budget_bytes = og, oc, ob
            _restore_hardware(orig)

    def test_a_fresh_install_takes_the_flows_own_default(self):
        # (tree_rec reads choose_ds4_quant's own default rule: ds4_default_quant - the UD size this PC's
        #  VRAM + RAM hold (24 + 64 = 88 GB: neither default fits, so the smaller, UD-IQ1_S), marked
        #  "recommended" - so the tree's mark and the flow's answer are one computation, and -y never
        #  downloads a Maya quant unless it is asked by name)
        self.assertEqual(self._run(), "gguf-iq1_s")

    def test_the_setup_befores_file_is_kept(self):
        self.assertEqual(self._run({"installer": {"ds4_quant": "gguf-iq1_s"}}), "gguf-iq1_s")

    def test_the_exl3_gate_refuses_on_older_cards(self):
        # (the same tree the wiring builds: rec = tree_rec, the flow's own pick - so the keys line up.  The gate
        #  refuses with the flow's reason, the setup re-asks once (decision point A) - the same refusal again,
        #  then it ends: the front list has no exit, so the re-ask is bounded.)
        tree = QT.build("ds4-1017", {"vram_gb": 24.0, "ram_gb": 64.0}, "cuda",
                        None, maya.tree_rec(_A(), "ds4-1017", {"vram_gb": 24.0, "ram_gb": 64.0}))
        _o, keys, _d = QT.front_rows(tree, {"vram_gb": 24.0, "ram_gb": 64.0})
        answers = [keys.index("LibertAIDAI"), 0, keys.index("LibertAIDAI"), 0]   # (the branch, then its one file: exl3 - twice, the re-ask included)
        oc, of, omc, ob, ow = maya.choose, maya.fail, maya.DS4_MIN_CC, maya.menu_budget_bytes, maya.warn
        ended, warned = [], []
        maya.DS4_MIN_CC = 99                              # (a PC whose NVIDIA cards are older than the gate)
        maya.choose = lambda q, intro, options, default, yes, outro=(): answers.pop(0)
        maya.fail = lambda msg, hint=None, end=None: (ended.append(msg), sys.exit(1))
        maya.warn = lambda *a: warned.append(" ".join(str(x) for x in a))
        maya.menu_budget_bytes = lambda p: 1e13
        orig = _patch_hardware([{"vram_gb": 24.0, "arch": 86, "unified_memory": False}], 64.0)
        og = maya.S.gpus
        maya.S.gpus = lambda: [{"arch": 86, "vram_gb": 24.0}]
        try:
            with self.assertRaises(SystemExit):
                maya.choose_ds4_quant(_A(), {})
        finally:
            maya.choose, maya.fail, maya.DS4_MIN_CC, maya.menu_budget_bytes, maya.warn = oc, of, omc, ob, ow
            maya.S.gpus = og
            _restore_hardware(orig)
        self.assertTrue(ended and "EXL3" in ended[0], ended)
        self.assertTrue(any("not taken on this PC" in w and "EXL3" in w for w in warned), warned)

    def test_the_flow_own_default_stays_the_flow_default_under_yes(self):
        # (REVIEW-RESULT F1's C: Maya unpublished -> the flow's own default is gguf-q8, which the catalog holds
        # back ("table MXFP8") while the flow packs it with Saguaro's Q6_K tables - its tested path.  offered
        # carries it through, so --yes still takes the flow's tested default and the route returns the flow key:
        # nothing is downloaded here (the old menu's contract, pinned by tools/test_setup_ds4's MayaQuants).)
        ended = []
        oc, ob, ow, op, ot = (maya.choose, maya.menu_budget_bytes, maya.warn,
                              maya.ds4_maya_published, maya.tree_leaf_take)
        maya.ds4_maya_published = lambda k: False
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        maya.menu_budget_bytes = lambda p: 1e13
        maya.warn = lambda *a: None
        maya.tree_leaf_take = lambda *a, **k: ended.append(a)
        orig = _patch_hardware([{"vram_gb": 24.0, "unified_memory": False}], 64.0)
        og = maya.S.gpus
        maya.S.gpus = lambda: [{"arch": 86, "vram_gb": 24.0}]
        try:
            leaf = maya.choose_ds4_quant(_A(yes=True), {})
        finally:
            (maya.choose, maya.menu_budget_bytes, maya.warn,
             maya.ds4_maya_published, maya.tree_leaf_take) = oc, ob, ow, op, ot
            maya.S.gpus = og
            _restore_hardware(orig)
        self.assertEqual(leaf, maya.DS4_DEFAULT_QUANT)
        self.assertEqual(ended, [], "the flow's own default was routed to a download")


class ChooseMm3Tree(unittest.TestCase):
    """F1 on MiniMax's surface: choose_mm3_quant presents the tree - the flow's own recommendation (mm3_rec_leaf:
    the EXL3 quant where ~250 GB hold it, else the largest published Maya GGUF that fits, else the smallest) marked,
    the setup before's file the default, the not-yet-published Maya GGUFs a refusal around it, a catalog file the
    setup does not pack taken and the setup ended."""

    def _run(self, prev=None, cards=None, ram=64.0, backend="cuda", **kw):
        cards = cards if cards is not None else [{"vram_gb": 24.0, "unified_memory": False}]
        orig = _patch_hardware(cards, ram)
        og, oa, oc, ob = maya.S.gpus, maya.S.amd_gpus, maya.choose, maya.menu_budget_bytes
        if backend == "hip":
            maya.S.amd_gpus = lambda: [dict(g) for g in cards]
        else:
            maya.S.gpus = lambda: [dict(g) for g in cards]
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        maya.menu_budget_bytes = lambda p: 1e13               # (isolate the size question: the pick is offered)
        try:
            return maya.choose_mm3_quant(_A(backend=backend, **kw), prev or {})
        finally:
            maya.S.gpus, maya.S.amd_gpus, maya.choose, maya.menu_budget_bytes = og, oa, oc, ob
            _restore_hardware(orig)

    def test_a_fresh_install_takes_the_recommendation(self):
        # (tree_rec reads mm3_rec_leaf, choose_mm3_quant's own rule: a 24 GB + 64 GB PC holds no Maya GGUF whole
        #  (Maya-XS needs ~100 GB), so the recommendation is the smallest - Maya-XS - and the tree's mark and the
        #  flow's answer are one computation)
        self.assertEqual(self._run(), "gguf-xs")

    def test_a_recommendation_that_fits_a_bigger_card_is_the_maya_s(self):
        # (96 GB of VRAM + 64 GB of RAM hold Maya-S (~130 GB): the flow's rule picks it, the tree marks it)
        self.assertEqual(self._run(cards=[{"vram_gb": 96.0, "unified_memory": False}]), "gguf-s")

    def test_a_setup_again_keeps_the_file_before(self):
        self.assertEqual(self._run({"installer": {"mm3_quant": "exl3"}}), "exl3")

    def test_the_not_published_gate_refuses_with_the_flows_reason(self):
        # (a Maya GGUF quant the manifest has not published: the tree lists it in the Maya branch, the gate refuses
        #  it with the flow's own reason, the setup re-asks once (decision point A) - the same refusal again, then
        #  it ends; it never downloads an unpublished file)
        tree_pc = {"vram_gb": 24.0, "ram_gb": 64.0}
        oc, of, ob, op, og, ow = (maya.choose, maya.fail, maya.menu_budget_bytes,
                                  maya.mm3_gguf_published, maya.S.gpus, maya.warn)
        ended, warned = [], []
        maya.mm3_gguf_published = lambda k: k == "gguf-xs"          # (gguf-s is unpublished, gguf-xs is not)
        tree = QT.build("mm3", tree_pc, "cuda", None, maya.tree_rec(_A(), "mm3", tree_pc))
        _o, keys, _d = QT.front_rows(tree, tree_pc)
        _bopts, bkeys, _bd = QT.branch_rows(tree, "Maya", tree_pc)
        answers = [keys.index("Maya"), bkeys.index("gguf-s")]       # (the Maya branch, then its unpublished file -
        answers += answers[:]                                       #  twice, the re-ask included)
        maya.choose = lambda q, intro, options, default, yes, outro=(): answers.pop(0)
        maya.fail = lambda msg, hint=None, end=None: (ended.append(msg), sys.exit(1))
        maya.warn = lambda *a: warned.append(" ".join(str(x) for x in a))
        maya.menu_budget_bytes = lambda p: 1e13
        maya.S.gpus = lambda: [{"vram_gb": 24.0}]
        orig = _patch_hardware([{"vram_gb": 24.0, "unified_memory": False}], 64.0)
        try:
            with self.assertRaises(SystemExit):
                maya.choose_mm3_quant(_A(), {})
        finally:
            (maya.choose, maya.fail, maya.menu_budget_bytes,
             maya.mm3_gguf_published, maya.S.gpus, maya.warn) = oc, of, ob, op, og, ow
            _restore_hardware(orig)
        self.assertTrue(ended and "not published yet" in ended[0], ended)
        self.assertTrue(any("not taken on this PC" in w for w in warned), warned)


class ChooseIk2Tree(unittest.TestCase):
    """F1 on Inkling 2's surface: choose_ik2_quant presents the tree - the flow's own recommendation (ik2_recommend
    over the cards handed it) marked, the setup before's file the default, a catalog file the setup does not pack
    taken and the setup ended."""

    def _args(self, **kw):
        base = dict(model_dir=None, ik2_quant=None, backend="cuda", yes=False, check=False)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def _run(self, prev=None, cards=None, amd=False, ram=64.0, zstd=True, **kw):
        cards = cards if cards is not None else [{"vram_gb": 24.0, "unified_memory": False}]
        orig = _patch_hardware(cards, ram)
        oc, ob = maya.choose, maya.menu_budget_bytes
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        maya.menu_budget_bytes = lambda p: 1e13               # (isolate the size question: the pick is offered)
        with patch.object(maya, "zstd_available", lambda *a, **k: zstd):   # (#70: the Strata offer needs zstd)
            try:
                return maya.choose_ik2_quant(self._args(**kw), prev or {}, cards, amd)
            finally:
                maya.choose, maya.menu_budget_bytes = oc, ob
                _restore_hardware(orig)

    def test_a_fresh_install_takes_the_recommendation(self):
        # (tree_rec reads ik2_recommend, choose_ik2_quant's own rule: a 24 GB card holds the original weights'
        #  experts whole, so the recommendation is Strata SQ 2.0 - the tree's mark and the flow's answer are one
        #  computation, and it is an own leaf the route returns unchanged)
        self.assertEqual(self._run(cards=[{"vram_gb": 23.5, "unified_memory": False}]), "strata-sq-20")

    def test_a_setup_again_keeps_the_file_before(self):
        self.assertEqual(self._run(prev={"installer": {"ik2_quant": "ud-q4_k_xl"}},
                                   cards=[{"vram_gb": 23.5, "unified_memory": False}]), "ud-q4_k_xl")

    def test_without_zstd_the_strata_pack_is_refused_and_the_gguf_offered(self):
        # (issue #70: no zstd.h + libzstd - a Strata pack named past the menu is refused with the package that
        #  fills the gap, and the recommendation is the unsloth GGUF)
        ended = []
        oc, of = maya.fail, maya.choose
        maya.fail = lambda msg, hint=None, end=None: (ended.append(msg), sys.exit(1))
        try:
            with self.assertRaises(SystemExit):
                self._run(cards=[{"vram_gb": 23.5, "unified_memory": False}], zstd=False,
                          **{"ik2_quant": "strata-sq-20"})
        finally:
            maya.fail, maya.choose = oc, of
        self.assertTrue(ended and "libzstd-dev" in ended[0], ended)
        self.assertEqual(self._run(cards=[{"vram_gb": 23.5, "unified_memory": False}], zstd=False),
                         "ud-q4_k_xl")


class ChooseQfnTree(unittest.TestCase):
    """F1 on Qwen3.8-Flash-Next's surface: choose_qfn_quant presents the tree - the flow's own recommendation
    (qfn_recommended_quant over the cards handed it, tree_rec's qfn branch) marked, the setup before's file the
    default, a quant that does not fit refused with the flow's own reason."""

    def _args(self, **kw):
        base = dict(model=None, qfn_quant=None, backend="cuda", yes=False, check=False)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def _run(self, prev=None, cards=None, ram=96.0, **kw):
        cards = cards if cards is not None else [{"vram_gb": 15.9, "arch": "sm_75", "unified_memory": False}]
        orig = _patch_hardware(cards, ram)
        oc, ob = maya.choose, maya.menu_budget_bytes
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        maya.menu_budget_bytes = lambda p: 1e13               # (isolate the size question: the pick is offered)
        try:
            return maya.choose_qfn_quant(self._args(**kw), prev or {}, cards, ram)
        finally:
            maya.choose, maya.menu_budget_bytes = oc, ob
            _restore_hardware(orig)

    def test_qfn_tree_rec_is_the_flow_pick(self):
        # (F2 on QFN: tree_rec reads qfn_recommended_quant, choose_qfn_quant's own rule - the mark and the files
        # question's answer are one computation)
        cards = [{"vram_gb": 15.9, "arch": "sm_75", "unified_memory": False}]
        pc = {"vram_gb": 15.9, "ram_gb": 96.0, "backend": "cuda"}
        self.assertEqual(maya.tree_rec(_A(), "qfn", pc, cards=cards),
                         maya.qfn_recommended_quant(cards, 96.0, "cuda"))
        self.assertEqual(maya.tree_rec(_A(), "qfn", pc, cards=cards), "ud-q4_k_xl")

    def test_a_fresh_install_takes_the_recommendation(self):
        self.assertEqual(self._run(), "ud-q4_k_xl")

    def test_a_setup_again_keeps_the_file_before(self):
        self.assertEqual(self._run(prev={"installer": {"qwen_quant": "gsq-iq3_s"}}), "gsq-iq3_s")

    def test_a_quant_that_does_not_fit_is_refused_with_the_flows_reason(self):
        # (a PC under every quant's minimum: the tree's pick is refused with the fit's own words - the flow's
        # refusal, around the tree, as before)
        orig = _patch_hardware([{"vram_gb": 8.0, "arch": "sm_75", "unified_memory": False}], 13.0)
        oc, ob, of = maya.choose, maya.menu_budget_bytes, maya.fail
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        maya.menu_budget_bytes = lambda p: 1e13
        ended = []
        maya.fail = lambda msg, hint=None, end=None: (ended.append(msg), sys.exit(1))
        try:
            with self.assertRaises(SystemExit):
                maya.choose_qfn_quant(self._args(), {},
                                      [{"vram_gb": 8.0, "arch": "sm_75", "unified_memory": False}], 13.0)
        finally:
            maya.choose, maya.menu_budget_bytes, maya.fail = oc, ob, of
            _restore_hardware(orig)
        self.assertTrue(ended and "cannot run" in ended[0], ended)


class ChooseQwen4Tree(unittest.TestCase):
    """F1 on Qwen4's surface: qwen4_choice's quant question is the tree where the tree's catalog covers the model -
    the flow's own recommendation (Q4F.best_quant over the cards handed it, tree_rec's qwen4 branch) marked, a
    quant that does not fit refused with the flow's own reason (set_up_qwen4's, said where the file is picked);
    the model question stays flat (the tree is one model's files), and a GGUF of the user's own keeps the flat
    menu.  The ggml-org own leaf closes REVIEW-RESULT's q8_0 gap: the flow's q8_0 IS ggml-org's Q8_0, and the
    tree's unsloth Q8_0 pick stays a catalog leaf of its own."""

    def _args(self, **kw):
        base = dict(model=None, qwen4_key=None, qwen4_quant=None, gguf_dir=None,
                    backend="cuda", yes=False, check=False)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def _run(self, cards=None, ram=96.0, **kw):
        cards = cards if cards is not None else [{"vram_gb": 16.0, "arch": "75", "unified_memory": False}]
        orig = _patch_hardware(cards, ram)
        oc, ob = maya.choose, maya.menu_budget_bytes
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        maya.menu_budget_bytes = lambda p: 1e13               # (isolate the size question: the pick is offered)
        try:
            return maya.qwen4_choice(self._args(**kw), {}, cards, ram, "cuda")
        finally:
            maya.choose, maya.menu_budget_bytes = oc, ob
            _restore_hardware(orig)

    def test_qwen4_tree_rec_is_the_flow_pick(self):
        # (F2 on Qwen4: tree_rec reads Q4F.best_quant, qwen4_choice's own rule - the mark and the quant
        # question's answer are one computation; the table's pick (ud-iq3_xxs) was the divergence)
        cards = [{"vram_gb": 16.0, "arch": "75", "unified_memory": False}]
        import families.qwen4 as Q4F
        vram = [float(g["vram_gb"]) for g in Q4F.best_cards(cards, len(cards))]
        self.assertEqual(maya.tree_rec(_A(), "qwen4", {"vram_gb": 16.0, "ram_gb": 96.0, "backend": "cuda"},
                                       cards=cards),
                         Q4F.best_quant("35b-a3b", vram, 96.0, "cuda"))
        self.assertEqual(maya.tree_rec(_A(), "qwen4", {"vram_gb": 16.0, "ram_gb": 96.0, "backend": "cuda"},
                                       cards=cards), "ud-q4_k_xl")

    def test_a_fresh_install_takes_the_recommendation(self):
        self.assertEqual(self._run(), ("35b-a3b", "ud-q4_k_xl"))

    def test_a_quant_that_does_not_fit_is_refused_with_the_flows_reason(self):
        # (a PC under every quant's minimum: the tree's pick is refused with the fit's own words - set_up_qwen4's
        # refusal, said where the file is picked, around the tree as the flow's menu refused it)
        orig = _patch_hardware([{"vram_gb": 4.0, "arch": "75", "unified_memory": False}], 8.0)
        oc, ob, of = maya.choose, maya.menu_budget_bytes, maya.fail
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        maya.menu_budget_bytes = lambda p: 1e13
        ended = []
        maya.fail = lambda msg, hint=None, end=None: (ended.append(msg), sys.exit(1))
        try:
            with self.assertRaises(SystemExit):
                maya.qwen4_choice(self._args(), {},
                                  [{"vram_gb": 4.0, "arch": "75", "unified_memory": False}], 8.0, "cuda")
        finally:
            maya.choose, maya.menu_budget_bytes, maya.fail = oc, ob, of
            _restore_hardware(orig)
        self.assertTrue(ended and "needs" in ended[0], ended)   # (Q4F.fit's own line, the one set_up_qwen4 says)

    def test_the_ggml_org_q8_0_is_the_flows_own_leaf(self):
        # (REVIEW-RESULT's qwen4 gap: the flow offers ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 - models.json's q8_0 -
        # while the tree's q8_0 pick is unsloth's Q8_0, a different file; the own leaf closes the gap)
        self.assertTrue(maya.tree_leaf_is_flow("qwen4", "q8_0"))
        self.assertEqual(QT.resolve("qwen4", "q8_0"), "q8_0")
        tree = QT.build("qwen4", None, None)
        b = tree.branch("ggml-org")
        self.assertIsNotNone(b)
        self.assertEqual([f.leaf for f in b.files], ["q8_0"])
        # (unsloth's Q8_0 stays a catalog leaf of its own - a different file, not the flow's)
        unsloth = tree.branch("unsloth")
        self.assertIn("unsloth/Qwen4-35B-A3B-GGUF:Q8_0", [f.leaf for f in unsloth.files])

    def test_quant_option_routes_a_leaf_to_the_key_qwen4_choice_reads(self):
        # (the caller contract REVIEW-RESULT names: qwen4_choice's key is a "<model>-<quant>" pair - Q.qwen4_split
        # reads it - while the tree's flow keys are the quant part; --model qwen4 --quant ud-q4_k_xl must land the
        # pair, and the chooser must take it without asking)
        a = types.SimpleNamespace(model="qwen4", quant="ud-q4_k_xl", gguf_dir=None, qwen4_quant=None,
                                  backend="cuda", yes=True, check=False)
        self.assertIsNone(maya.model_option(a))
        self.assertIsNone(maya.quant_option(a))
        self.assertEqual(a.qwen4_key, "35b-a3b-ud-q4_k_xl")
        self.assertEqual(maya.qwen4_choice(a, {}, [{"vram_gb": 16.0, "arch": "75"}], 96.0, "cuda"),
                         ("35b-a3b", "ud-q4_k_xl"))
        # (the ggml-org own leaf: the flow's q8_0, routed the same way)
        a2 = types.SimpleNamespace(model="qwen4", quant="q8_0", gguf_dir=None, qwen4_quant=None,
                                   backend="cuda", yes=True, check=False)
        maya.model_option(a2)
        maya.quant_option(a2)
        self.assertEqual(a2.qwen4_key, "35b-a3b-q8_0")

    def test_a_gguf_of_the_users_own_keeps_the_flat_menu(self):
        # (the tree is the published files' surface; a GGUF of the user's own: the flat quant menu stands)
        cards = [{"vram_gb": 16.0, "arch": "75", "unified_memory": False}]
        orig = _patch_hardware(cards, 96.0)
        oc, ob = maya.choose, maya.menu_budget_bytes
        calls = []
        maya.choose = lambda q, intro, options, default, yes, outro=(): (calls.append(q), default)[1]
        maya.menu_budget_bytes = lambda p: 1e13
        try:
            got = maya.qwen4_choice(self._args(gguf_dir="/tmp/own"), {}, cards, 96.0, "cuda")
        finally:
            maya.choose, maya.menu_budget_bytes = oc, ob
            _restore_hardware(orig)
        self.assertEqual(got, ("35b-a3b", "ud-q4_k_xl"))
        self.assertFalse(any("file?" in q for q in calls), calls)   # (no tree question: the flat menu stands)
        self.assertTrue(any("Which quant?" in q for q in calls), calls)


class ChooseModelTree(unittest.TestCase):
    """F1 on the first surface (GLM, choose_model): the tree IS the model question - the recommendation for this
    PC first and marked (tree_rec == the flow's pick), the setup before's file the default (inside its maker's
    branch), the Metal gate a refusal around it, a catalog file the setup does not pack taken and the setup ended."""

    def _args(self, **kw):
        base = dict(gguf_dir=None, model=None, model_dir=None, yes=True, backend="cuda")
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_a_fresh_install_takes_the_recommendation_through_the_tree(self):
        import tempfile
        orig = _patch_hardware([{"vram_gb": 16.0, "unified_memory": False}], 32.0)
        oc = maya.choose
        calls = []
        maya.choose = lambda q, intro, options, default, yes, outro=(): (
            calls.append((q, [o[0] for o in options])), default)[1]
        try:
            with tempfile.TemporaryDirectory() as d:
                got = maya.choose_model(self._args(), pathlib.Path(d), {})
        finally:
            maya.choose = oc
            _restore_hardware(orig)
        self.assertEqual(got, ("download", "Maya-XS-IQ1_S"))   # (the 16 GB PC's pick - the flow's own rule)
        self.assertTrue(any("GLM-5.3-Flash" in q for q, _ in calls), calls)
        self.assertTrue(any(any(ln.startswith("Maya (") for ln in labels) for _, labels in calls), calls)
        # (the maker's branch, offered: the tree's front list and every maker's branch)

    def test_a_setup_again_keeps_the_file_before(self):
        import tempfile
        orig = _patch_hardware([{"vram_gb": 16.0, "unified_memory": False}], 32.0)
        oc = maya.choose
        maya.choose = lambda q, intro, options, default, yes, outro=(): default
        try:
            with tempfile.TemporaryDirectory() as d:
                got = maya.choose_model(self._args(), pathlib.Path(d), {"quant": "Maya-L"})
        finally:
            maya.choose = oc
            _restore_hardware(orig)
        self.assertEqual(got, ("download", "Maya-L"))   # (the config before's file, as the flow's menu kept it)

    def test_metal_refuses_an_exl3_pick_with_the_flows_reason(self):
        # (the gate refuses with the flow's reason, the setup re-asks once (decision point A) - the same refusal
        #  again, then it ends: the bounded re-ask, the front list having no exit)
        orig = _patch_hardware([], 48.0)
        pc = {"vram_gb": 0.0, "ram_gb": 48.0}
        tree = QT.build("glm", pc, "metal", rec=maya.tree_rec(self._args(backend="metal"), "glm", pc))
        _opts, keys, _d = QT.front_rows(tree, pc)
        t_idx = keys.index("turboderp")
        branch = tree.branch("turboderp")
        bopts, bkeys, _bd = QT.branch_rows(tree, "turboderp", pc)
        e_idx = bkeys.index("EXL3-3.05bpw")
        answers = [t_idx, e_idx, t_idx, e_idx]             # (the branch, then its file: EXL3-3.05bpw - twice, the re-ask included)
        oc, of, ob, ow = maya.choose, maya.fail, maya.menu_budget_bytes, maya.warn
        ended, warned = [], []
        maya.choose = lambda q, intro, options, default, yes, outro=(): answers.pop(0)
        maya.fail = lambda msg, hint=None, end=None: (ended.append(msg), sys.exit(1))
        maya.warn = lambda *a: warned.append(" ".join(str(x) for x in a))
        maya.menu_budget_bytes = lambda p: 1e13
        try:
            with self.assertRaises(SystemExit):
                maya.choose_model(self._args(backend="metal"), pathlib.Path("/m"), {})
        finally:
            maya.choose, maya.fail, maya.menu_budget_bytes, maya.warn = oc, of, ob, ow
            _restore_hardware(orig)
        self.assertTrue(ended and "NVIDIA GPUs only" in ended[0], ended)
        self.assertTrue(any("not taken on this PC" in w and "NVIDIA GPUs only" in w for w in warned), warned)


class QuantOptionOwnNames(unittest.TestCase):
    """PLAN-quant-no-surprise-download-145 item 1: a name that is one of the family's own quants - any case
    ("UD-Q4_K_XL"), also "unsloth:UD-Q4_K_XL" where our pinned files are unsloth's - takes the family's own path
    (quant_option sets the flow's quant flag; tree_leaf_is_flow says flow; tree_route answers as the flow key).
    The pinned revision and the maker's newest one may differ - the catalog carries the repo's newer publish of
    the same repo - the name still means ours.  Checked over EVERY own quant of EVERY family: the own branches of
    QT.TABLES, the publishers read from each family's pin manifest (own_pin_owner)."""

    # the tree's model id, the family's --model name (family_of_model reads it) and the flag quant_option_own sets
    FAMILIES = {
        "glm": ("Maya-S24", "model"),
        "ds4-1017": (maya.DS4, "ds4_quant"),
        "ds4-1214": (maya.DS4_1214, "ds4_quant"),
        "mm3": (maya.MM3, "mm3_quant"),
        "qfn": (maya.QFN, "qfn_quant"),
        "qwen4": (maya.QWEN4, "qwen4_key"),
        "ik2": (maya.IK2, "ik2_quant"),
        "glimmer": (maya.GLIMMER, "_tree_pack"),
        "nemochonk": (maya.NEMOCHONK, "_tree_pack"),
    }

    def _route(self, model_id, spec):
        model, flag = self.FAMILIES[model_id]
        a = _A(model=model)
        a.quant = spec
        why = maya.quant_option(a)
        self.assertIsNone(why, why)
        self.assertFalse(getattr(a, "_tree_leaf", None), f"{model_id} --quant {spec}: a catalog path, not the own")
        return getattr(a, flag, None)

    def test_every_own_quant_of_every_family_takes_the_own_path(self):
        for model_id, (model, _flag) in self.FAMILIES.items():
            t = QT.table(model_id)
            self.assertIsNotNone(t, model_id)
            for _maker, files in t["own"]:
                for leaf, shown, _gb, _blurb in files:
                    forms = [leaf, leaf.upper(), leaf.lower(), shown, shown.upper(), shown.lower()]
                    owner = maya.own_pin_owner(model_id, leaf)
                    self.assertIsNotNone(owner, f"{model_id}/{leaf}: no pinned maker read")
                    forms += [f"{owner}:{leaf}", f"{owner}:{shown}", f"{owner}:{leaf.upper()}"]
                    want_key = f"{maya.qwen4_covered_model('qwen4')}-{leaf}" if model_id == "qwen4" else leaf
                    for spec in dict.fromkeys(forms):
                        with self.subTest(model_id=model_id, spec=spec):
                            self.assertEqual(self._route(model_id, spec), want_key)
                            self.assertTrue(maya.tree_leaf_is_flow(model_id, spec), spec)
                            self.assertEqual(maya.tree_route(_A(model=model), model_id, spec), leaf)

    def test_the_mangonel_command_takes_the_own_path(self):
        # (12-30 on mangonel with 1.4.4-rc1: --model qwen3.8-flash-next --quant UD-Q4_K_XL --gguf-dir <the four
        #  pinned shards> started a 115 GB download of the catalog's newer unsloth upload and would have ended
        #  without a config; UD-Q4_K_XL is the family's own quant - the pinned revision's - and takes the flow)
        a = _A(model="qwen3.8-flash-next")
        a.quant = "UD-Q4_K_XL"
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.model, maya.QFN)
        self.assertIsNone(maya.quant_option(a))
        self.assertEqual(a.qfn_quant, "ud-q4_k_xl")
        self.assertFalse(getattr(a, "_tree_leaf", None))

    def test_a_publisher_form_where_the_pin_is_another_makers_is_not_own(self):
        # (the mirror image: qwen4's own Q8_0 is ggml-org's - "unsloth:Q8_0" is the catalog's unsloth file, not
        #  ours, and keeps the catalog's path: the publisher form answers only where our pins are that maker's)
        a = _A(model=maya.QWEN4)
        a.quant = "unsloth:Q8_0"
        self.assertIsNone(maya.quant_option(a))
        self.assertFalse(getattr(a, "qwen4_key", None))
        self.assertEqual(getattr(a, "_tree_leaf", None), ("qwen4", "unsloth/Qwen4-35B-A3B-GGUF:Q8_0"))
        self.assertFalse(maya.tree_leaf_is_flow("qwen4", "unsloth:Q8_0"))


if __name__ == "__main__":
    unittest.main()