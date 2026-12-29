"""tools/test_many_cards.py - many-cards-145 step 3: the planner tests with six and eight fake cards (PLAN-many-cards-145.md
step 3).  Fake PCs only (no GPU, no engine, no network): every family that has a Python-side planner or layout is asked
for a layout over 6 and 8 cards of one kind and over 8 = 2 kinds x 4, and over the uneven 5 and 7, and the answer must
place every layer exactly once (the split's bounds strictly increase and cover the model's layers), leave no card over
its VRAM, and be found in under five seconds (the searches may grow with the number of cards - measured here).

  - QFN (families/qfn.py: plan, layer_split, proportional_split, card_min_gib): 48 transformer layers;
  - Qwen4 (families/qwen4.py: fit, layer_split): the catalog's 35b-a3b, 40 layers;
  - Hy4 (families/hy4.py: layout, equal_group): four equal cards of 14 GB and more on sm_75 take the measured
    four-card layout, any other count takes the engine's own split;
  - Ling (families/ling.py: plan, max_parallel): 42 layers over the cards' VRAM in one pass;
  - Inkling 2 Mini (families/ik2.py: layout, unsupported): one or two GPUs, three or more refused by name;
  - the generic picker (saguaro.py choose_gpus) for GLM, DeepSeek, MiniMax, Hy4 and Ling over 5, 6, 7 and 8 cards;
  - the two Qwens' cap, lifted (many-cards-145 step 4): the setup takes every suitable card up to the engine's
    reach (QF.MAX_SPLIT, 16 - more than four are planned but not measured by us), the uneven 5 and 7 included;
    past 16 the refusal names the cards;
  - the card-over-a-limit refusals of many-cards-145 item 2 (tools/config_values.py check_gpu_cap,
    serve/qfn_engine.py engine_args, saguaro.py choose_gpus): 17 named cards are refused by name, never mapped
    to card 0;
  - the plan's FIRST TARGET - the 6x Tesla T10 machine (cc 7.5, 16 GB each, host RAM priced at 64, 128 and
    256 GB; D-069: decided by compute capability and VRAM, never by the name): FirstTarget pins every family's
    answer on exactly that box.

The C++ planners (the engines' own split_search and the hosts' placements) need a GPU; the GPU tests they join are
listed in REPORT-many-cards-145.md for the volunteers.  The two Qwens' setup cap of four (qfn.py MAX_GROUP) is
lifted to the engine's reach (QF.MAX_SPLIT, 16) in many-cards-145 step 4 - QwenCap below pins the new answers, and
the measured four-card layout stays MEASURED_SPLITS' own.

    python -m unittest tools.test_many_cards -v
"""

from pathlib import Path
import io
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya                                        # noqa: E402
import config_values as CV                                    # noqa: E402
import serve.qfn_engine as QE                                 # noqa: E402
from families import qfn as QF                                # noqa: E402
from families import qwen4 as Q4F                             # noqa: E402
from families import hy4 as HY4F                              # noqa: E402
from families import ling as LINGF                            # noqa: E402
from families import ik2 as IK2F                              # noqa: E402


def cards(n: int, name: str = "Tesla T4", vram: float = 15.0, arch: str = "75", start: int = 0) -> list:
    """n fake cards of one kind - the same name and VRAM, as real boxes list them (Hy4's equal_group and QFN's
    equal_group key on the name, so the fakes must share it)."""
    return [{"index": start + i, "name": name, "vram_gb": vram, "arch": arch} for i in range(n)]


def two_kinds_of_four() -> list:
    """8 = 2 kinds x 4: four 24 GB cards and four 16 GB cards, all sm_75."""
    return cards(4, "Tesla T4", 24.0) + cards(4, "Tesla L4", 16.0, "75", 4)


def args(**kw):
    base = dict(model=None, qfn_quant=None, hy4_quant=None, mm3_quant=None, ds4_quant=None, ik2_quant=None,
                qwen4_quant=None, qwen4_key=None, model_dir=None, models_dir=None, gguf_dir=None, draft=None,
                backend="cuda", yes=True, check=False, port=None, host=None, api_key=None, env=[], no_vision=False,
                context=None, gpus=None, gpu=None, repack=False, parallel=None, drafting=None, calibrate=False,
                download_model=False, vision_dir=None, rebuild=False, nvcc=None, host_compiler=None, cuda_arch=None,
                isa_floor="auto", vram_reserve_mib=None)
    base.update(kw)
    return SimpleNamespace(**base)


def contiguous(ranges: list, layers: int) -> bool:
    """The (start, end) layer ranges cover 0 .. layers exactly once, each holding at least one layer."""
    if not ranges:
        return False
    if ranges[0][0] != 0 or ranges[-1][1] != layers:
        return False
    return all(ranges[i][1] == ranges[i + 1][0] and ranges[i][1] > ranges[i][0] for i in range(len(ranges) - 1))


QWEN4_KEY, QWEN4_QUANT = "35b-a3b", "ud-q4_k_xl"
HY4_PLAN = {"need_gib": {8192: 8.0, 32768: 10.0, 131072: 14.0}}     # (a size's non-expert VRAM at each context)


class QfnPlanner(unittest.TestCase):
    """QFN's plan and layer split over six, eight and sixteen equal cards, 8 = 2 kinds x 4, and the uneven 5 and 7:
    every one of the 48 layers placed exactly once, no card over its VRAM, found fast."""

    def check_plan(self, cs, layers=QF.LAYERS):
        p = QF.plan(cs, 200.0, QWEN4_QUANT)
        self.assertTrue(p["fits"], p.get("why") or p.get("said") or "the plan does not fit")
        split = p["layer_split"]
        self.assertIsNotNone(split)
        bounds = [int(b) for b in split.split(",")]
        line = [0] + bounds + [layers]
        self.assertEqual(len(bounds), len(cs) - 1, "the split's bounds are one per later card")
        self.assertTrue(all(line[i] < line[i + 1] for i in range(len(line) - 1)), f"bounds not increasing: {line}")
        self.assertEqual(line[-1], layers, "the split covers every layer")
        self.assertTrue(all(line[i + 1] - line[i] >= 1 for i in range(len(line) - 1)), "a stage holds no layer")
        mins = QF.card_min_gib(cs)
        for g, need in zip(cs, mins):
            self.assertLessEqual(need, float(g["vram_gb"]), f"card {g['index']} needs {need:.1f} > its {g['vram_gb']}")

    def test_six_equal_cards(self):
        self.check_plan(cards(6))

    def test_eight_equal_cards(self):
        self.check_plan(cards(8))

    def test_sixteen_equal_cards(self):
        self.check_plan(cards(16))

    def test_two_kinds_of_four(self):
        self.check_plan(two_kinds_of_four())

    def test_uneven_five_and_seven(self):
        self.check_plan(cards(5))
        self.check_plan(cards(7))

    def test_the_search_is_quick(self):
        """The search may grow with the number of cards (the plan says "measure it"): sixteen cards' plan and split
        are found in well under five seconds - pure arithmetic, no GPU."""
        cs = cards(16)
        t0 = time.perf_counter()
        for _ in range(50):
            QF.plan(cs, 200.0, QWEN4_QUANT)
        elapsed = (time.perf_counter() - t0) / 50
        self.assertLess(elapsed, 5.0, f"the 16-card plan took {elapsed:.2f}s per call")

    def test_proportional_split_invariants(self):
        """proportional_split itself, over every count from two to sixteen: the bounds stay inside the model and each
        stage holds at least one layer."""
        for n in range(2, 17):
            split = QF.proportional_split(cards(n))
            bounds = [int(b) for b in split.split(",")]
            line = [0] + bounds + [QF.LAYERS]
            self.assertEqual(len(bounds), n - 1)
            self.assertTrue(all(line[i] < line[i + 1] for i in range(len(line) - 1)), f"n={n}: {line}")
            self.assertTrue(all(line[i + 1] - line[i] >= 1 for i in range(len(line) - 1)), f"n={n}: {line}")


class Qwen4Planner(unittest.TestCase):
    """Qwen4's fit and layer split over the same counts: the catalog's 35b-a3b (40 layers), every layer placed
    exactly once, the per-card price within the smallest card's VRAM, found fast."""

    def check_fit(self, vrams):
        f = Q4F.fit(QWEN4_KEY, QWEN4_QUANT, vrams, 200.0)
        self.assertTrue(f["runs"], f.get("why") or f.get("said") or "the fit does not run")
        smallest = min(vrams)
        self.assertLessEqual(f["per_card_gib"], smallest, "a card is priced over its VRAM")
        split = Q4F.layer_split(QWEN4_KEY, [{"index": i, "vram_gb": v} for i, v in enumerate(vrams)])
        self.assertIsNotNone(split)
        bounds = [int(b) for b in split.split(",")]
        total = Q4F.model(QWEN4_KEY)["geometry"]["num_hidden_layers"]
        line = [0] + bounds + [total]
        self.assertEqual(len(bounds), len(vrams) - 1, "the split's bounds are one per later card")
        self.assertTrue(all(line[i] < line[i + 1] for i in range(len(line) - 1)), f"bounds not increasing: {line}")
        self.assertEqual(line[-1], total, "the split covers every layer")

    def test_six_equal_cards(self):
        self.check_fit([15.0] * 6)

    def test_eight_equal_cards(self):
        self.check_fit([15.0] * 8)

    def test_sixteen_equal_cards(self):
        self.check_fit([15.0] * 16)

    def test_two_kinds_of_four(self):
        self.check_fit([24.0] * 4 + [16.0] * 4)

    def test_uneven_five_and_seven(self):
        self.check_fit([15.0] * 5)
        self.check_fit([15.0] * 7)

    def test_the_search_is_quick(self):
        t0 = time.perf_counter()
        for _ in range(50):
            Q4F.fit(QWEN4_KEY, QWEN4_QUANT, [15.0] * 16, 200.0)
            Q4F.layer_split(QWEN4_KEY, [{"index": i, "vram_gb": 15.0} for i in range(16)])
        elapsed = (time.perf_counter() - t0) / 50
        self.assertLess(elapsed, 5.0, f"the 16-card fit and split took {elapsed:.2f}s per call")


class Hy4Planner(unittest.TestCase):
    """Hy4's layout: four equal cards of 14 GB and more on sm_75 take the measured four-card layout (the T4's
    context, the tensor-parallel args); six, seven, eight, sixteen and the uneven counts take the engine's own
    split - and every layout fits the cards' VRAM."""

    def test_four_equal_cards_take_the_measured_layout(self):
        lay = HY4F.layout(cards(4, vram=16.0), HY4_PLAN)
        self.assertTrue(lay["fits"])
        self.assertEqual(lay["context"], HY4F.T4_CONTEXT)
        self.assertEqual(lay["args"], HY4F.T4_ARGS)

    def test_any_other_count_takes_the_engine_own_split(self):
        for n in (2, 3, 5, 6, 7, 8, 16):
            with self.subTest(n=n):
                lay = HY4F.layout(cards(n, vram=16.0), HY4_PLAN)
                self.assertTrue(lay["fits"], f"{n} cards do not fit")
                self.assertEqual(lay["args"], [], f"{n} cards: the engine's own split, no --tp")
                self.assertEqual(lay["context"], HY4F.PLAIN_CONTEXT)

    def test_two_kinds_of_four_takes_the_engine_own_split(self):
        lay = HY4F.layout(two_kinds_of_four(), HY4_PLAN)
        self.assertTrue(lay["fits"])
        self.assertEqual(lay["args"], [], "eight cards are not one kind of four")

    def test_uneven_five_and_seven(self):
        for n in (5, 7):
            lay = HY4F.layout(cards(n, vram=16.0), HY4_PLAN)
            self.assertTrue(lay["fits"])
            self.assertEqual(lay["args"], [])


class LingPlanner(unittest.TestCase):
    """Ling's plan: 42 layers over the cards in one pass, every layer placed exactly once, no card over its VRAM
    (fits_trunk is the per-card check: each card keeps a quarter of its VRAM free before the pool), one pass at a
    time whatever the count."""

    def check_plan(self, vrams):
        p = LINGF.plan(vrams, 32768)
        self.assertTrue(p["fits_trunk"], "the trunk does not fit in these cards")
        ranges = [tuple(g["layers"]) for g in p["per_gpu"]]
        self.assertEqual(len(ranges), len(vrams), "one share per card")
        self.assertTrue(contiguous(ranges, 42), f"layers not placed exactly once: {ranges}")
        for g in p["per_gpu"]:
            self.assertGreaterEqual(g["free_before_pool_gib"], 0.25,
                                    f"card {g['gpu']} is over its VRAM: {g['free_before_pool_gib']:.2f} free")
        self.assertEqual(LINGF.max_parallel(vrams, 32768), 1, "more than one pass over these cards")

    def test_six_equal_cards(self):
        self.check_plan([15.0] * 6)

    def test_eight_equal_cards(self):
        self.check_plan([16.0] * 8)

    def test_sixteen_equal_cards(self):
        self.check_plan([16.0] * 16)

    def test_two_kinds_of_four(self):
        self.check_plan([24.0] * 4 + [16.0] * 4)

    def test_uneven_five_and_seven(self):
        self.check_plan([16.0] * 5)
        self.check_plan([16.0] * 7)

    def test_the_search_is_quick(self):
        t0 = time.perf_counter()
        for _ in range(50):
            LINGF.plan([16.0] * 16, 32768)
        elapsed = (time.perf_counter() - t0) / 50
        self.assertLess(elapsed, 5.0, f"the 16-card plan took {elapsed:.2f}s per call")


class Ik2Planner(unittest.TestCase):
    """Inkling 2 Mini's layout: one or two GPUs whatever the count asked, three or more refused by name (the engine
    runs two peers: ik2_main.cu's kMaxPeers 7 - the setup's two is the family's own reach)."""

    def test_layout_stays_at_two(self):
        for n in (3, 5, 6, 7, 8, 16):
            with self.subTest(n=n):
                lay = IK2F.layout(cards(n, vram=16.0))
                self.assertIsNotNone(lay)
                self.assertLessEqual(len(lay["gpus"]), 2, f"{n} cards: more than two GPUs")

    def test_three_or_more_refused_by_name(self):
        for n in (3, 6, 8):
            line = IK2F.unsupported("cuda", n, cards(n, vram=16.0))
            self.assertIsNotNone(line, f"{n} GPUs asked, nothing refused")
            self.assertIn("three or more are not in it yet", line)


class GenericPicker(unittest.TestCase):
    """The generic picker (saguaro.py choose_gpus) for the families that split the model's layers - GLM, DeepSeek,
    MiniMax, Hy4 and Ling - takes every suitable card over five, six, seven, eight and sixteen, the best first."""

    MIN_CC = {"glm": maya.MIN_CC, "deepseek": maya.DS4_MIN_CC, "minimax": maya.mm3_min_cc(),
              "hy4": HY4F.MIN_CC, "ling": LINGF.MIN_CC}

    def pick(self, family, found):
        with patch.object(maya, "mem_gb", return_value=(200.0, 190.0)), patch.object(maya, "WIN", False):
            return [g["index"] for g in maya.choose_gpus(args(), found, self.MIN_CC[family], family)]

    def test_every_card_on_every_count(self):
        for family in self.MIN_CC:
            for n in (5, 6, 7, 8, 16):
                with self.subTest(family=family, n=n):
                    found = cards(n, vram=16.0)
                    self.assertEqual(self.pick(family, found), list(range(n)))

    def test_two_kinds_of_four(self):
        for family in self.MIN_CC:
            with self.subTest(family=family):
                self.assertEqual(self.pick(family, two_kinds_of_four()), list(range(8)))


class QwenCap(unittest.TestCase):
    """many-cards-145 step 4: the two Qwens' cap - the setup takes every suitable card up to the engine's reach
    (QF.MAX_SPLIT, 16; more than four are planned but not measured by us), five, six, seven, eight and sixteen
    included; past 16 the refusal names the cards and says more than four are planned but not measured."""

    def pick(self, family, found, **kw):
        with patch.object(maya, "mem_gb", return_value=(200.0, 190.0)), patch.object(maya, "WIN", False):
            return [g["index"] for g in maya.choose_gpus(args(**kw), found, maya.QF.MIN_CC, family)]

    def test_qfn_takes_every_equal_card_up_to_the_reach(self):
        for n in (5, 6, 7, 8, 16):
            with self.subTest(n=n):
                self.assertEqual(self.pick("qfn", cards(n)), list(range(n)))

    def test_qwen4_takes_every_card_up_to_the_reach(self):
        for n in (5, 6, 7, 8, 16):
            with self.subTest(n=n):
                self.assertEqual(self.pick("qwen4", cards(n)), list(range(n)))

    def test_the_fits_reach_and_the_measured_group(self):
        self.assertEqual(QF.MAX_GROUP, 4)                    # (the measured layout stays four: MEASURED_SPLITS')
        self.assertEqual(QF.MAX_SPLIT, 16)
        self.assertEqual(Q4F.MAX_SPLIT, 16)
        self.assertEqual(len(QF.best_gpus(cards(6))), 6)
        self.assertEqual(len(QF.best_gpus(cards(8))), 8)
        self.assertEqual(len(QF.best_gpus(cards(16))), 16)
        self.assertEqual(Q4F.max_cards(QWEN4_KEY), 16)

    def test_five_cards_no_longer_refused(self):
        """The uneven counts the plan names (5, 7): within the reach now, and the picker takes them."""
        for family in ("qfn", "qwen4"):
            with self.subTest(family=family):
                self.assertEqual(self.pick(family, cards(6), gpus="0,1,2,3,4"), [0, 1, 2, 3, 4])

    def test_past_the_reach_refused_by_name(self):
        for family in ("qfn", "qwen4"):
            with self.subTest(family=family):
                out = io.StringIO()
                with patch("sys.stdout", new=out), patch.object(maya.S, "UI", None):
                    with self.assertRaises(SystemExit):
                        self.pick(family, cards(17), gpus=",".join(str(i) for i in range(17)))
                self.assertIn("up to 16 GPUs", out.getvalue())
                self.assertIn("planned but not measured by us", out.getvalue())
                self.assertIn("GPU 16", out.getvalue())


class FirstTarget(unittest.TestCase):
    """The plan's FIRST TARGET (PLAN-many-cards-145.md, the 6x Tesla T10 machine): a user has six Tesla T10s -
    compute capability 7.5, 16 GB each, no peer copies assumed - and host RAM unknown, so the plan is priced at
    64, 128 and 256 GB.  D-069: never decide by the name T10 - the cards are named "Tesla T10" here, and every
    answer below comes from their compute capability and VRAM, as it does in the code (no name is keyed on)."""

    T10 = [{"index": i, "name": "Tesla T10", "vram_gb": 16.0, "arch": "75"} for i in range(6)]
    RAMS = (64.0, 128.0, 256.0)

    def pick(self, family, **kw):
        with patch.object(maya, "mem_gb", return_value=(200.0, 190.0)), patch.object(maya, "WIN", False):
            return [g["index"] for g in maya.choose_gpus(args(**kw), self.T10, maya.QF.MIN_CC, family)]

    def test_qfn_plan_on_the_six_t10s(self):
        for ram in self.RAMS:
            with self.subTest(ram=ram):
                p = QF.plan(self.T10, ram, QWEN4_QUANT)
                self.assertTrue(p["fits"], f"the 6x T10 layout does not fit at {ram} GB")
                bounds = [int(b) for b in p["layer_split"].split(",")]
                line = [0] + bounds + [QF.LAYERS]
                self.assertEqual(len(bounds), 5, "five bounds for six cards")
                self.assertTrue(all(line[i] < line[i + 1] for i in range(len(line) - 1)), f"bounds: {line}")
                self.assertEqual(line[-1], QF.LAYERS, "every layer placed once")
                for g, need in zip(self.T10, QF.card_min_gib(self.T10)):
                    self.assertLessEqual(need, float(g["vram_gb"]), "a card is over its VRAM")
                # (the plan's own note: at 64 GB the experts do not all pin - the layout is slow, not refused;
                #  at 128 and 256 GB it is the comfortable layout)
                self.assertEqual(bool(p.get("slow")), ram == 64.0, f"slow at {ram} GB: {p.get('slow')}")

    def test_qwen4_fit_on_the_six_t10s(self):
        for ram in self.RAMS:
            with self.subTest(ram=ram):
                f = Q4F.fit(QWEN4_KEY, QWEN4_QUANT, [16.0] * 6, ram)
                self.assertTrue(f["runs"], f"the 6x T10 fit does not run at {ram} GB")
                self.assertLessEqual(f["per_card_gib"], 16.0, "a card is priced over its VRAM")

    def test_ling_and_hy4_on_the_six_t10s(self):
        lp = LINGF.plan([16.0] * 6, 32768)
        self.assertTrue(lp["fits_trunk"], "Ling's trunk does not fit the six T10s")
        ranges = [tuple(g["layers"]) for g in lp["per_gpu"]]
        self.assertTrue(contiguous(ranges, 42), f"Ling's layers not placed once: {ranges}")
        lay = HY4F.layout(self.T10, HY4_PLAN)
        self.assertTrue(lay["fits"], "Hy4 does not fit the six T10s")
        self.assertEqual(lay["args"], [], "six cards take the engine's own split, not the four-card layout")

    def test_the_pickers_take_all_six(self):
        """The cap step 4 lifted: both Qwens' pickers take all six T10s (the engine's reach, 16), and QFN's fit
        agrees - six equal cards, no big-card-alone rule (16 GB is under the 20 GB it would take alone)."""
        self.assertEqual(len(QF.best_gpus(self.T10)), 6)
        self.assertEqual(self.pick("qfn"), [0, 1, 2, 3, 4, 5])
        self.assertEqual(self.pick("qwen4"), [0, 1, 2, 3, 4, 5])


class CapRefusals(unittest.TestCase):
    """many-cards-145 item 2: a card over the split's reach (16) is refused by name, never mapped to card 0 - the
    config's "gpu", the engine's args and the setup's --gpus all say which."""

    def test_check_gpu_cap(self):
        CV.check_gpu_cap({"gpu": list(range(16))})            # (sixteen pass)
        with self.assertRaises(ValueError) as cm:
            CV.check_gpu_cap({"gpu": list(range(17))})
        self.assertIn("GPU 16", str(cm.exception))
        self.assertIn("past the limit", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            CV.check_gpu_cap({"gpu": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]})
        self.assertIn("GPU 16, 17, 18", str(cm.exception))

    def test_engine_args(self):
        with self.assertRaises(ValueError) as cm:
            QE.engine_args({"args": ["--pack", "p"], "gpu": list(range(17))})
        self.assertIn("GPU 16", str(cm.exception))
        a = QE.engine_args({"args": ["--pack", "p"], "gpu": list(range(16))})
        self.assertIn("--layer-split", a)

    def test_setup_gpus(self):
        out = io.StringIO()
        with patch("sys.stdout", new=out), patch.object(maya.S, "UI", None):
            with self.assertRaises(SystemExit):
                maya.choose_gpus(args(gpus="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"), cards(8), maya.MIN_CC, "glm")
        self.assertIn("GPU 16", out.getvalue())
        self.assertIn("past the 16", out.getvalue())


if __name__ == "__main__":
    unittest.main()