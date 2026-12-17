"""tools/test_qfn_fit.py - Qwen3.8-Flash-Next on saguaro-qfn on a PC's cards: the files' sizes from the manifest,
the K/V the configs keep in VRAM, the RAM tier (RAM - 20 never above the model's expert bytes, and none at all
where the page cache holds the experts), one card (Tesla T4, a 24 GB card, an RX 9070 XT) and the four-card layer
split (the live 4x Tesla T4 configs' own values on their cards, an even split elsewhere), the live configs' tuning
env by class (GENERIC everywhere, T4-ONLY on all-sm_75 cards, MULTI-GPU on a split, TOPOLOGY on a multi-socket
CPU) and the CLI.  v1.2.1-B's fit policy among it all: refused only where the card or the RAM cannot hold the
model at all (the true minimum: a card's share of the dense weights and a 4K resident K/V window, the activations
and the reserve; RAM: dense + buffers + system); between the minimum and the comfortable layout (16 GB cards, 96
GB of RAM - the layout as measured) the plan is a SLOW one: it fits, scaled down (32K context, --kv-resident 4096,
drafting off, all listed in "turned_off") with its cause named ("most experts read from RAM / the SSD") - and the
matrix of the 1.2.1-B plan (T4s at 15.0 and 16.0, V100, 2080 Ti, 3060, 3090 / 4090, A4000, A5000, a P40, AMD, an
8 GB card, a mixed pair, 32 / 64 / 96 / 256 GB of RAM, three quants) says which row is which.  No GPU, no network.

    python -m unittest tools.test_qfn_fit -v
"""
from contextlib import redirect_stdout
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import qfn_fit as F  # noqa: E402


def gpu(i, gb, arch="75", name=None):
    return {"index": i, "name": name or f"GPU {i}", "vram_gb": gb, "arch": arch}


def t4s(n, gb=15.0):
    return [gpu(i, gb, "75", "Tesla T4") for i in range(n)]


def amd(i=0, gb=15.9, arch="gfx1201", name=None):
    return {"index": i, "name": name or "AMD Radeon RX 9070 / AI PRO R9700 (gfx1201)", "vram_gb": gb, "arch": arch,
            "vendor": "amd"}


class Sizes(unittest.TestCase):
    def test_files_from_the_manifest(self):
        self.assertAlmostEqual(F.quant_gib("ud-q4_k_xl"), 111.3 * 1e9 / F.GIB, delta=0.2)   # ~111 GB
        self.assertAlmostEqual(F.quant_gib("q8_0"), 175.3, delta=0.5)                       # ~177 GB
        self.assertEqual(F.quant_gib("nope"), 0.0)

    def test_kv_and_budget(self):
        self.assertAlmostEqual(F.kv_vram_gib(32768), 32768 * 12672 / F.GIB, delta=1e-9)     # ~0.4 GiB
        self.assertEqual(F.resident_budget_gib(91.7), 71)                                   # the 96 GB PC's tier
        self.assertEqual(F.resident_budget_gib(20.0), 8)
        self.assertEqual(F.resident_budget_gib(220.0, "ud-q4_k_xl"), 103)                   # never over the experts
        self.assertEqual(F.resident_budget_gib(91.7, "q8_0"), 71)                            # (a cap that is no cap)
        self.assertTrue(F.page_cache_tier(252.0, "ud-q4_k_xl"))                              # the live 252 GB box:
        self.assertTrue(F.page_cache_tier(252.0, "q8_0"))                                    #  file cache, no tier
        self.assertFalse(F.page_cache_tier(91.7, "ud-q4_k_xl"))                              # the 96 GB box: tier
        self.assertFalse(F.page_cache_tier(120.0, "ud-q4_k_xl"))                             # 104 + 20 > 120: tier

    def test_host_ram_plan_fits_on_the_measured_pc(self):
        """bl30: the engine's host-RAM plan (host_ram_plan.hpp) in the setup's estimate - the same priority
        order and rules.  On the measured 96 GB PC every want fits the room, so the plan is the tier as
        resident_budget_gib lays it: identical to today (the plan's step 3's "else identical to today")."""
        p = F.host_ram_plan(91.7, "ud-q4_k_xl")
        self.assertFalse(p["over"])
        self.assertEqual(p["tier"], F.resident_budget_gib(91.7, "ud-q4_k_xl"))    # the tier stands as asked
        self.assertAlmostEqual(p["ple"], F.PLE_ROW_CACHE_GIB, places=9)          # the PLE row cache's want
        self.assertEqual(p["conversation"], 0.0)                                  # auto: sizes from free RAM
        self.assertAlmostEqual(p["room"], 91.7 - F.RAM_PLAN_RESERVE_GB, places=6)  # the RAM less the 4 GiB
        self.assertIn("all as asked", p["said"])
        self.assertIn("the expert tier 71 GiB", p["said"])

    def test_host_ram_plan_cuts_from_the_bottom_when_over_committed(self):
        """A machine over-committed (the wants' sum over the room): the cut comes off the BOTTOM of the order
        up - the pinned extras first, then the conversation cache, then the PLE row cache, the expert tier last
        and only when it cannot fit.  A 12 GB PC with the pinned extras (the 0.78 GiB a Windows box holds):
        the room is 8 GB, the wants 8.87 - the pinned extras and the PLE row cache give way and the tier keeps
        its 8 GiB floor (the room covers it once the bottom is spent)."""
        p = F.host_ram_plan(12.0, "ud-q4_k_xl", pinned_gib=0.78)
        self.assertTrue(p["over"])
        self.assertAlmostEqual(p["room"], 12.0 - F.RAM_PLAN_RESERVE_GB, places=6)   # 8 GB of room
        self.assertEqual(p["pinned"], 0.0)                                        # the pinned extras give first
        self.assertAlmostEqual(p["ple"], 0.0, places=9)                           # then the PLE row cache
        self.assertEqual(p["tier"], F.resident_budget_gib(12.0, "ud-q4_k_xl"))    # the tier keeps its floor
        self.assertIn("the pinned extras 0.78 -> 0.00 GiB", p["said"])
        self.assertIn("the PLE row cache 0.09 -> 0.00 GiB", p["said"])

    def test_host_ram_plan_cuts_the_tier_last_when_it_cannot_fit(self):
        """When even the exhausted bottom leaves the tier over the room, the tier is cut too - it cannot fit
        below what the order left it.  A 10 GB PC: the room is 6 GB, the PLE row cache gives its 0.09 GiB and
        the tier's 8 GiB floor gives the rest (6), because the order never spares what cannot fit."""
        p = F.host_ram_plan(10.0, "ud-q4_k_xl")
        self.assertTrue(p["over"])
        self.assertEqual(p["tier"], 6)                                            # below the 8 GiB floor's ask
        self.assertLess(p["tier"], F.resident_budget_gib(10.0, "ud-q4_k_xl"))
        self.assertIn("the expert tier 8.00 -> 6.00 GiB", p["said"])

    def test_host_ram_plan_unread_ram_keeps_every_want(self):
        """ram_gb 0 (the RAM was not read): nothing is planned, every want stands, and the line says so."""
        p = F.host_ram_plan(0.0, "ud-q4_k_xl")
        self.assertFalse(p["over"])
        self.assertIn("not read", p["said"])

    def test_the_two_kv_readings_are_one_number(self):
        """Review finding 2: the per-card minimum and the CLI's line must not read the resident K/V two ways.
        kv_resident_gib IS kv_vram_gib - the engine's own INFO kv_bytes_token (12 QSA layers x 1,056 B at
        --kv int8), the same ~0.4 GiB the 32768-cell window has always measured to: no second constant."""
        for cells in (2048, 4096, 32768, 262144):
            self.assertEqual(F.kv_resident_gib(cells), F.kv_vram_gib(cells))
        self.assertAlmostEqual(F.kv_resident_gib(32768), 0.39, delta=0.01)                   # ~0.4 GiB, as pinned


class YarnAndCost(unittest.TestCase):
    """C18: what a past-256K context costs and the YaRN factor that reaches it."""

    def test_the_scale_follows_the_chosen_max(self):
        self.assertIsNone(F.yarn_scale(262144))                    # (inside the trained context: none)
        self.assertIsNone(F.yarn_scale(65536))
        self.assertEqual(F.yarn_scale(524288), 2.0)                # (512K: 2)
        self.assertEqual(F.yarn_scale(1048576), 4.0)               # (1M: 4, what the live 4 x T4 box runs)
        self.assertEqual(F.yarn_scale(393216), 1.5)                # (384K: 1.5 - the engine's --rope-scale is
        self.assertEqual(F.yarn_scale(917504), 3.5)                #  parsed as a double: written, never rounded)

    def test_the_scale_as_written(self):
        self.assertEqual(F.yarn_scale_text(1048576), "4")          # (the live configs' own value)
        self.assertEqual(F.yarn_scale_text(524288), "2")
        self.assertEqual(F.yarn_scale_text(393216), "1.5")
        self.assertEqual(F.yarn_scale_text(327680), "1.25")
        self.assertEqual(F.yarn_scale_text(262144), "4")           # (the trained reach and below: the 4 every
        self.assertEqual(F.yarn_scale_text(65536), "4")            #  config written so far carries, unchanged)

    def test_what_a_context_costs(self):
        """~12.7 KB a token of INT8 K/V per conversation: ~13 GB of pinned RAM a conversation at 1M, and
        x answers at once (the plan's example: 1M x 2 = about 27 GB)."""
        self.assertAlmostEqual(F.kv_pinned_gib(1048576), 1048576 * 12672 / F.GIB, delta=1e-9)
        self.assertAlmostEqual(1048576 * F.KV_BYTES / 1e9, 13.3, delta=0.1)          # ~13 GB, decimal: Ken's line
        self.assertAlmostEqual(1048576 * F.KV_BYTES * 2 / 1e9, 26.6, delta=0.1)      # 1M x 2: ~27 GB
        self.assertAlmostEqual(F.kv_pinned_gib(65536), 0.77, delta=0.01)
        self.assertEqual(F.kv_pinned_gib(65536, 0), F.kv_pinned_gib(65536, 1))       # (never below one answer)


class OneCard(unittest.TestCase):
    def test_a_t4_alone(self):
        p = F.plan([gpu(0, 15.0, "75", "Tesla T4")], 220.0)
        self.assertTrue(p["fits"], p["reason"])
        self.assertEqual((p["n_gpus"], p["layer_split"], p["context"]), (1, None, 65536))
        self.assertEqual(p["kv_resident"], 32768)
        self.assertIsNone(p["resident_budget_gib"])                    # (220 GB: the page cache holds the experts)
        self.assertEqual(p["args"], F.GENERIC_ARGS + ["--prompt-cache", "64"])   # (generic + the T4 box's quant)
        self.assertTrue(p["t4"])                                   # sm_75: the live configs' tuning env applies
        self.assertIn("SAGUARO_KQL", p["env"])
        self.assertIn("SAGUARO_ELASTIC_SLOTS", p["env"])                 # (GENERIC: what lets the engine lend room
        self.assertIn("SAGUARO_ARGMAX_ROWS_SM70", p["env"])              #  to the picture encoder; T4-ONLY here)
        self.assertNotIn("SAGUARO_SLOT_ADMIT", p["env"])                 # (MULTI-GPU: no split, no stage keys)
        self.assertNotIn("SAGUARO_NUMA_PLACE", p["env"])                 # (TOPOLOGY: no CPU facts handed in)
        self.assertFalse(p["measured"])                            # (a lone NVIDIA card: not measured here)

    def test_a_24_gb_card(self):
        p = F.plan([gpu(0, 24.0, "86", "RTX A5000")], 128.0)
        self.assertTrue(p["fits"], p["reason"])
        self.assertEqual((p["context"], p["layer_split"], p["t4"]), (65536, None, False))
        self.assertEqual({k for k in p["env"] if k.startswith(("SAGUARO_SM75", "SAGUARO_NUMA", "SAGUARO_SLOT_ADMIT"))},
                         set())                                      # (no T4 tuning, no NUMA keys, no split keys)
        self.assertEqual({k: v for k, v in p["env"].items() if k in F.GENERIC_ENV}, F.GENERIC_ENV)   # GENERIC
        self.assertIn("OS file cache", p["said"])                    # (128 GB: the experts all fit in RAM, no tier)

    def test_a_16_gb_amd_card(self):
        p = F.plan([amd()], 91.7)                                  # (the RX 9070 XT with 96 GB: measured)
        self.assertTrue(p["fits"], p["reason"])
        self.assertTrue(p["measured"])
        self.assertFalse(p["t4"])
        self.assertEqual(p["env"], F.GENERIC_ENV)                    # (AMD: the GENERIC keys, and only those)
        self.assertEqual(p["resident_budget_gib"], 71)               # (91.7 GB: the experts do NOT all fit: tier)


class TrueMinimum(unittest.TestCase):
    """v1.2.1-B: refused only under the TRUE minimum, with the numbers - a card: its share of the dense weights
    (3.9 GiB at UD-Q4, scaled by the quant's files) and a 4K-cell resident K/V window, 1.4 GB of activations and
    0.7 GB of reserve; RAM: dense + buffers + system.  Below the comfortable 16 GB / 96 GB a PC still RUNS."""

    def test_an_8_gb_card_runs_ud_q4_and_refuses_q8(self):
        p = F.plan([gpu(0, 8.0, "89", "RTX 4060")], 96.0)          # 6.0 GB needed: it runs, slowly
        self.assertTrue(p["fits"], p["reason"])
        self.assertTrue(p["slow"])
        q8 = F.plan([gpu(0, 8.0, "89", "RTX 4060")], 96.0, "q8_0")     # 8.7 GB needed: it cannot run
        self.assertFalse(q8["fits"])
        self.assertIn("cannot run on this PC's RTX 4060: its 8 GB cannot hold the 8.7 GB", q8["reason"])
        self.assertIsNone(q8["layer_split"])                       # (nothing is laid out over refused cards)

    def test_the_min_per_card_numbers(self):
        one = F.card_min_gib([gpu(0, 24.0, "86")], "ud-q4_k_xl")[0]
        self.assertAlmostEqual(one, 3.9 + F.kv_vram_gib(4096) + 1.4 + 700 / 1024, delta=0.01)
        big = F.card_min_gib([gpu(0, 24.0, "86")], "q8_0")[0]      # (a Q8_0 card holds ~1.7x the dense weights)
        self.assertAlmostEqual(big, 3.9 * F.quant_gib("q8_0") / F.quant_gib("ud-q4_k_xl")
                               + F.kv_vram_gib(4096) + 1.4 + 700 / 1024, delta=0.01)
        self.assertGreater(big, 8.0)                               # (what refuses the RTX 4060 above)
        pair = F.card_min_gib([gpu(0, 24.0, "86"), gpu(1, 24.0, "86")], "ud-q4_k_xl")
        self.assertAlmostEqual(pair[0], 0.5 * (3.9 + F.kv_vram_gib(4096)) + 1.4 + 700 / 1024, delta=0.01)
        self.assertEqual(len(pair), 2)
        self.assertAlmostEqual(F.ram_min_gib("ud-q4_k_xl"), 3.9 + 4.0 + 8.0, delta=0.01)

    def test_the_refusal_prices_the_failing_card(self):
        """Review finding 4: on an unequal layout the per-card minimums differ by the split's stage bounds, so
        the line carries THIS card's number and its own share of the layers, not one figure for every card:
        the 4090 beside the GT 710 serves 46 of the 48 layers (5.9 GB of its own), the GT 710 its 2 (2.2 GB)."""
        self.assertAlmostEqual(F.card_min_gib([gpu(0, 24.0, "89", "RTX 4090"), gpu(1, 1.0, "35")], "ud-q4_k_xl")
                               [1], (2 / 48) * (3.9 + F.kv_vram_gib(4096)) + 1.4 + 700 / 1024, delta=0.01)
        why = F.unsupported([gpu(0, 24.0, "89", "RTX 4090"), gpu(1, 1.0, "35", "GeForce GT 710")], 96.0)
        self.assertIn("cannot run on this PC's GeForce GT 710: its 1 GB cannot hold the 2.2 GB this card of the "
                      "layout must (4% of the layers)", why)

    def test_too_little_ram_names_the_minimum(self):
        p = F.plan([gpu(0, 24.0, "86")], 12.0)
        self.assertFalse(p["fits"])
        self.assertIn("cannot run with 12 GB of RAM", p["reason"])
        self.assertIn("at least about 16 GB", p["reason"])

    def test_unknown_vram_is_not_a_refusal(self):
        self.assertTrue(F.plan([gpu(0, 0)], 0)["fits"])            # (the engine measures at its start)

    def test_no_cards_named_is_not_a_fit(self):
        p = F.plan([], 220.0)                                      # (plan([]) must not claim it fits)
        self.assertFalse(p["fits"])
        self.assertIn("no cards were named", p["reason"])
        self.assertIsNone(p["layer_split"])
        self.assertEqual(p["env"], {})


class SlowZone(unittest.TestCase):
    """Between the minimum and the comfortable layout (16 GB cards, 96 GB RAM - the layout as measured, which
    the old rule refused) the plan fits, scaled down: a 32K context, --kv-resident 4096, drafting off - every
    one of them named in turned_off, the cause named in slow_why, and said / the CLI saying so."""

    def test_ram_below_96_is_slow_not_refused(self):
        for ram in (60.0, 32.0):
            with self.subTest(ram=ram):
                p = F.plan([gpu(0, 15.9, "gfx1201")], ram)
                self.assertTrue(p["fits"], p["reason"])
                self.assertTrue(p["slow"])
                self.assertIn(f"{ram:.0f} GB of RAM", p["slow_why"])
                self.assertIn("expect slow decode", p["said"])
                self.assertIn("drafting off", p["turned_off"])
                self.assertIn("--kv-resident 4096 instead of 32768", p["turned_off"])
                self.assertIn("a 32K context instead of 64K", p["turned_off"])
                self.assertEqual((p["context"], p["kv_resident"]), (32768, 4096))

    def test_cards_below_16_are_slow_not_refused(self):
        p = F.plan([gpu(0, 11.0, "75", "RTX 2080 Ti"), gpu(1, 11.0, "75", "RTX 2080 Ti")], 128.0)
        self.assertTrue(p["fits"], p["reason"])
        self.assertTrue(p["slow"])
        self.assertIn("11 GB cards hold", p["slow_why"])
        self.assertEqual((p["context"], p["kv_resident"]), (32768, 4096))
        self.assertIn("a 32K context instead of 1M", p["turned_off"])   # (the split's reach: 128 GB's page cache
                                                                        #  holds the experts, so the K/V is free)
        self.assertEqual(p["layer_split"], "24")                   # (the split itself: unchanged by the policy)

    def test_four_cards_still_want_the_ram(self):
        p = F.plan(t4s(4), 60.0)
        self.assertTrue(p["fits"])                                 # (60 GB: the old refusal line - now a warn)
        self.assertTrue(p["slow"])
        self.assertEqual(p["layer_split"], "11,24,36")             # (the live split stays the live split)

    def test_a_thin_ram_slow_pc_scales_its_pinned_tier(self):
        """Review finding 3: resident_budget_gib floors at 8 GiB, but the RAM minimum (dense + buffers + system
        = 15.9 GB) leaves a 16 GB PC no room beside it - the slow zone scales the tier to what the minimum
        leaves instead of pinning 8 GiB the machine cannot spare."""
        p = F.plan([gpu(0, 8.0, "89", "RTX 4060")], 16.0)          # (clears the 15.9 GB minimum, leaves 0.07)
        self.assertTrue(p["fits"] and p["slow"], p["reason"])
        self.assertIsNone(p["resident_budget_gib"])                # (no tier: the experts stream through the
        self.assertIn("no room for a pinned tier", p["said"])      #  page cache on this one)
        q = F.plan([gpu(0, 8.0, "89", "RTX 4060")], 24.0)
        self.assertEqual(q["resident_budget_gib"], 8)              # (24 GB: the floor fits beside the minimum)
        r = F.plan([gpu(0, 8.0, "89", "RTX 4060")], 64.0)
        self.assertEqual(r["resident_budget_gib"], 44)             # (32/64 GB - the Layouts matrix rows: unchanged)
        c = F.plan([gpu(0, 24.0, "86", "RTX A5000")], 96.0)        # (comfortable RAM: the tier rule is untouched)
        self.assertEqual(c["resident_budget_gib"], 76)

    def test_comfortable_is_not_slow(self):
        for cards, ram in ((t4s(4), 220.0), ([gpu(0, 24.0, "86", "RTX A5000")], 128.0), ([amd()], 91.7)):
            p = F.plan(cards, ram)
            self.assertTrue(p["fits"], p["reason"])
            self.assertFalse(p["slow"])
            self.assertEqual(p["turned_off"], [])


class P40MeasurementPoint(unittest.TestCase):
    """v1.2.1-D: the P40 box - 24 GB of VRAM, 31 GB of RAM, GSQ IQ3_S - measured ~15-16 tok/s at 262144 WITH
    drafting (ref/REPORT-p40-batch.md item 3): the fit does not call that layout slow, so drafting, the context
    and the K/V window are not scaled down.  The RAM line of the slow zone is quant-aware: a quant with fewer
    experts than the measured PC's whole RAM streams little enough on a quarter of that RAM; the big quants on
    the very same card stay slow, and so does every small card - the matrix's other points stand."""

    P40 = {"index": 0, "name": "Tesla P40", "vram_gb": 24.0, "arch": "61"}

    def test_iq3_s_on_the_p40_gets_the_layout_as_laid_out(self):
        p = F.plan([dict(self.P40)], 31.0, "gsq-iq3_s")
        self.assertTrue(p["fits"], p["reason"])
        self.assertFalse(p["slow"], p["slow_why"])               # (the measured box: not the slow layout)
        self.assertEqual((p["context"], p["kv_resident"]), (65536, 32768))   # (drafting on, 64K, the full window)
        self.assertEqual(p["turned_off"], [])
        self.assertEqual(p["resident_budget_gib"], 11)           # (31 - 20: the tier Paul's configs run at)
        self.assertNotIn("expect slow decode", p["said"])

    def test_the_coder_quant_too(self):
        p = F.plan([dict(self.P40)], 31.0, "gsq-coder-iq1_m")    # (54.4 GiB of files: the smallest offer)
        self.assertTrue(p["fits"], p["reason"])
        self.assertFalse(p["slow"], p["slow_why"])

    def test_the_big_quants_on_the_same_card_stay_slow(self):
        for quant in ("ud-q4_k_xl", "q8_0", "cyber-frost-q5_k_m"):
            for ram in (31.0, 64.0):
                with self.subTest(quant=quant, ram=ram):
                    p = F.plan([dict(self.P40)], ram, quant)     # (the matrix's P40 row: unchanged)
                    self.assertTrue(p["slow"])
                    self.assertEqual((p["context"], p["kv_resident"]), (32768, 4096))
                    self.assertIn("drafting off", p["turned_off"])
                    self.assertIn(f"{ram:.0f} GB of RAM", p["slow_why"])

    def test_a_small_card_is_slow_even_for_a_small_quant(self):
        p = F.plan([{"index": 0, "name": "RTX 2080 Ti", "vram_gb": 11.0, "arch": "75"}], 31.0, "gsq-iq3_s")
        self.assertTrue(p["slow"])                               # (the card side of the rule: no waiver there)
        self.assertIn("11 GB card holds", p["slow_why"])

    def test_comfortable_is_quant_aware(self):
        self.assertFalse(F.comfortable([dict(self.P40)], 31.0))              # (no quant named: the rule as before)
        self.assertFalse(F.comfortable([dict(self.P40)], 31.0, "ud-q4_k_xl"))
        self.assertFalse(F.comfortable([dict(self.P40)], 31.0, "nope"))      # (unread size: no waiver)
        self.assertTrue(F.comfortable([dict(self.P40)], 31.0, "gsq-iq3_s"))
        self.assertTrue(F.comfortable([dict(self.P40)], 31.0, "gsq-coder-iq1_m"))


class FourT4(unittest.TestCase):
    def test_the_live_split_ud_q4_k_xl(self):
        p = F.plan(t4s(4), 220.0, "ud-q4_k_xl")
        self.assertTrue(p["fits"], p["reason"])
        self.assertEqual(p["layer_split"], "11,24,36")             # (./ref/Qwen3.8-Flash-Next-UD-Q4_K_XL.json)
        self.assertEqual(p["context"], 1048576)                    # (U2b: the YaRN reach - the live box's own -
                                                                   #  where the pinned K/V fits the RAM's slack)
        self.assertIn("a 1M context", p["said"])
        self.assertEqual(p["args"], ["--trim-stage-weights", "--prefill-pipe", "auto:1536"] + F.GENERIC_ARGS +
                         ["--prompt-cache", "64"])                 # (the conversation cache; live-ud-q4's prompt cache)
        self.assertTrue(p["t4"] and p["measured"])
        self.assertIn("SAGUARO_SM75_PERF", p["env"])
        self.assertIn("SAGUARO_SLOT_ADMIT_MULTI", p["env"])        # (MULTI-GPU: the split's pipelined reads)
        self.assertNotIn("SAGUARO_BATCH_READS_OVERTAKE", p["env"])   # (read nowhere: never written)
        self.assertNotIn("SAGUARO_PARK_STAGING_MIB", p["env"])
        self.assertEqual(p["resident_budget_gib"], None)           # (220 GB: all experts in the page cache, as live)

    def test_the_live_split_q8_0(self):
        p = F.plan(t4s(4), 220.0, "q8_0")
        self.assertEqual(p["layer_split"], "10,22,35")             # (./ref/Qwen3.8-Flash-Next-Q8_0.json)
        self.assertEqual(p["args"][:3], ["--trim-stage-weights", "--prefill-pipe", "auto:6144"])
        self.assertNotIn("--prompt-cache", p["args"])              # (live-q8 runs the default: per quant)
        self.assertTrue(p["measured"])
        self.assertEqual(p["env"]["SAGUARO_BATCH_WRAP_SPILL"], "1")     # (the Q8_0 box's server spill, per quant)
        self.assertNotIn("SAGUARO_PARALLEL_LOAD_REGISTER", p["env"])

    def test_the_t4_env_follows_the_quant(self):
        ud = F.plan(t4s(4), 220.0, "ud-q4_k_xl")["env"]            # (./ref/Qwen3.8-Flash-Next-UD-Q4_K_XL.json)
        q8 = F.plan(t4s(4), 220.0, "q8_0")["env"]                  # (./ref/Qwen3.8-Flash-Next-Q8_0.json)
        self.assertEqual(ud["SAGUARO_BF16_TC_SKIP"], "none")
        self.assertEqual(q8["SAGUARO_BF16_TC_SKIP"], "indexer,router,ssm")
        self.assertEqual(ud["SAGUARO_SELECT_SM75"], "1")
        self.assertNotIn("SAGUARO_SELECT_SM75", q8)                # (the live Q8_0 box never ran it)
        self.assertEqual(q8["SAGUARO_KQL"], ud["SAGUARO_KQL"])     # (the shared part stays shared)
        self.assertEqual(ud["SAGUARO_PARALLEL_LOAD_REGISTER"], "overlap")   # (per quant, live-ud-q4's)
        self.assertEqual(ud["SAGUARO_GDN_KEYHEAD"], "1")           # (T4-ONLY: opt-in, same bits on sm_75)

    def test_equal_but_not_t4_cards_split_evenly(self):
        p = F.plan([gpu(i, 16.0, "86") for i in range(4)], 128.0)
        self.assertEqual(p["layer_split"], "12,24,36")
        self.assertEqual(p["args"], ["--trim-stage-weights", "--prefill-pipe", "auto"] + F.GENERIC_ARGS)
        self.assertFalse(p["t4"] or p["measured"])
        self.assertEqual(p["env"], {**F.GENERIC_ENV, **F.SPLIT_ENV, **F.SPLIT_ENV_QUANT["ud-q4_k_xl"]})
        # (no T4 keys: the split's, its per-quant part, and the generic)

    def test_one_card_not_sm75_takes_no_t4_env(self):
        p = F.plan(t4s(3) + [gpu(3, 15.0, "86", "RTX A4000")], 220.0)
        self.assertTrue(p["fits"])
        self.assertFalse(p["t4"])
        self.assertNotIn("SAGUARO_SM75_PERF", p["env"])            # (mixed kinds: no hardware-specific tuning)
        self.assertNotIn("SAGUARO_ARGMAX_ROWS_SM70", p["env"])
        self.assertIn("SAGUARO_STAGE_SERVE", p["env"])             # (a split is a split: the MULTI-GPU class fits)


class Topology(unittest.TestCase):
    """The TOPOLOGY class: NUMA keys and --pool-workers only on a multi-socket CPU, the workers across sockets."""

    def test_pool_workers_across_the_sockets(self):
        two = {"sockets": 2, "cores": 20}                          # (2 x 10-core E5-2660 v2)
        self.assertEqual(F.pool_workers(two), 19)                  # (./ref/live-ud-q4.json: --pool-workers 19)
        self.assertIsNone(F.pool_workers({"sockets": 1, "cores": 16}))   # (one socket: the engine's own default)
        self.assertIsNone(F.pool_workers(None))
        self.assertTrue(F.multi_socket(two))
        self.assertFalse(F.multi_socket({"sockets": 1, "cores": 8}))

    def test_the_multi_socket_plan(self):
        p = F.plan(t4s(4), 220.0, "ud-q4_k_xl", {"sockets": 2, "cores": 20})
        self.assertEqual(p["args"][-2:], ["--pool-workers", "19"])
        self.assertEqual(p["env"]["SAGUARO_NUMA_PLACE"], "1")
        self.assertEqual(p["env"]["SAGUARO_NUMA_POOL"], "0")
        one = F.plan(t4s(4), 220.0, "ud-q4_k_xl", {"sockets": 1, "cores": 16})
        self.assertNotIn("--pool-workers", one["args"])
        self.assertNotIn("SAGUARO_NUMA_PLACE", one["env"])

    def test_split_format(self):
        for n in (2, 3, 4):
            p = F.plan([gpu(i, 20.0, "80") for i in range(n)], 128.0)
            bounds = [int(x) for x in p["layer_split"].split(",")]
            self.assertEqual(len(bounds), n - 1, n)
            self.assertTrue(all(b < c for b, c in zip(bounds, bounds[1:])), bounds)


class UnequalCards(unittest.TestCase):
    """U7: the computed split follows each card's VRAM (a smaller card caches less of its layers' experts, so
    it takes fewer layers), and a split that merely hits the live splits' bounds never borrows their pipe rate."""

    def test_the_split_follows_the_vram(self):
        self.assertEqual(F.layer_split([gpu(0, 16.0, "86"), gpu(1, 24.0, "86")]), "19")   # 48 x 16/40 rounded
        self.assertEqual(F.layer_split([gpu(0, 15.0, "86"), gpu(1, 48.0, "86"), gpu(2, 48.0, "86")]), "6,27")
        self.assertEqual(F.layer_split([gpu(i, 20.0, "86") for i in range(2)]), "24")     # equal: the even split
        self.assertEqual(F.layer_split([gpu(i, 0.0, "86") for i in range(3)]), "16,32")   # (VRAM unknown: even)

    def test_every_card_keeps_a_layer_and_the_bounds_rise(self):
        bounds = [int(x) for x in F.layer_split([gpu(0, 15.0, "86"), gpu(1, 96.0, "86")]).split(",")]
        self.assertEqual(bounds, [6])                                                    # 48 x 15/111 rounded
        for vs in ((15.0, 15.0, 96.0), (96.0, 15.0, 15.0), (16.0, 64.0, 64.0, 64.0)):
            s = [int(x) for x in F.layer_split([gpu(i, v, "86") for i, v in enumerate(vs)]).split(",")]
            self.assertEqual([0] + s + [48], sorted(set([0] + s + [48])))                # strictly rising
            self.assertTrue(all(a < b for a, b in zip(s, s[1:] + [48])))                 # none without layers

    def test_a_computed_split_never_borrows_the_live_pipe(self):
        four = [gpu(0, 33.0, "86"), gpu(1, 39.0, "86"), gpu(2, 36.0, "86"), gpu(3, 36.0, "86")]
        p = F.plan(four, 220.0)                                                          # -> bounds "11,24,36"
        self.assertEqual(p["layer_split"], "11,24,36")
        self.assertEqual(p["args"][p["args"].index("--prefill-pipe") + 1], "auto")       # (1536 seeds the T4 box's)
        self.assertFalse(p["measured"])


class SlowReasonByName(unittest.TestCase):
    """The slow line says the quant's own numbers: Q8_0's 175 GiB of experts over 2x Tesla T4 + 64 GB is named
    outright (the plan's example) - as a warn now, not a refusal (v1.2.1-B); and the layout the Q8_0 box was
    measured on, SSD reads and all, is neither refused nor called slow."""

    def test_the_shortfall_names_the_quant(self):
        p = F.plan([gpu(i, 15.0, "75", "Tesla T4") for i in range(2)], 64.0, "q8_0")
        self.assertTrue(p["fits"], p["reason"])               # (the old refusal: now warn + confirm)
        self.assertTrue(p["slow"])
        self.assertIn("64 GB of RAM", p["slow_why"])          # (the thin tier ... )
        self.assertIn("175 GiB", p["slow_why"])               # ( ... and this quant's files ... )
        self.assertIn("~94 GiB", p["slow_why"])               # ( ... over what 2x15 + 64 can hold together)
        self.assertIn("expect slow decode", p["said"])
        measured = F.plan([gpu(0, 15.9, "gfx1201")], 91.7, "q8_0")   # (the measured Q8_0 AMD box: SSD reads are
        self.assertTrue(measured["fits"])                             #  no refusal and no warn - it is measured)
        self.assertFalse(measured["slow"])
        self.assertTrue(F.plan(t4s(4), 60.0, "ud-q4_k_xl")["slow"])  # (60 GB: the thin tier alone is a warn)

    def test_unsupported_names_only_what_cannot_run(self):
        self.assertIsNone(F.unsupported([gpu(0, 15.9, "gfx1201")], 60.0))     # (the old "96 GB of RAM" refusal
        self.assertIsNone(F.unsupported([gpu(i, 15.0, "75", "Tesla T4") for i in range(2)], 64.0, "q8_0"))
        self.assertIn("cannot run", F.unsupported([gpu(0, 4.0, "89")], 96.0, "ud-q4_k_xl"))     # 4 GB card
        self.assertIn("cannot run", F.unsupported([gpu(0, 24.0, "86")], 12.0))                  # 12 GB of RAM


class Choice(unittest.TestCase):
    def test_big_card_alone_equal_cards_together(self):
        self.assertEqual(F.best_gpus([gpu(0, 24.0, "86")]), [gpu(0, 24.0, "86")])
        self.assertEqual([g["index"] for g in F.best_gpus(t4s(4))], [0, 1, 2, 3])
        self.assertEqual([g["index"] for g in F.best_gpus(t4s(6))], [0, 1, 2, 3])          # (up to four)
        mixed = t4s(2) + [gpu(2, 24.0, "86")]
        self.assertEqual([g["index"] for g in F.best_gpus(mixed)], [2])                     # (the 24 GB one alone)
        self.assertEqual([g["index"] for g in F.best_gpus([gpu(0, 15.0), gpu(1, 11.0)])], [0])
        self.assertEqual([g["index"] for g in F.best_gpus(t4s(2, 8.0))], [0, 1])   # (v1.2.1-B: two 8 GB cards
                                                                                    #  are a slow pair, not a
                                                                                    #  refusal - no size filter)
        self.assertEqual(F.best_gpus([]), [])

    def test_a_comfortable_card_beats_a_group_of_tiny_ones(self):
        """Review finding 1: equal_group ranks by count, not size - an equal pair of tiny cards beside a card
        that runs the model alone used to be "the group" and refused the PC.  A group that stands below its own
        split minimum loses to a single card that clears its single-card minimum; groups that run keep the split."""
        a4000 = gpu(0, 16.0, "86", "RTX A4000")
        gt710 = [gpu(i, 1.0, "35", "GeForce GT 710") for i in (1, 2)]              # (the 16 GB + 2x 1 GB PC:
        self.assertEqual([g["index"] for g in F.best_gpus([a4000] + gt710)], [0])  #  the A4000 alone is comfortable)
        gt1030 = [gpu(i, 4.0, "61", "GeForce GT 1030") for i in (1, 2)]            # (cc >= 61 too: the 4 GB pair
        self.assertEqual([g["index"] for g in F.best_gpus([gpu(0, 11.0, "75", "RTX 2080 Ti")] + gt1030)],
                         [0])                                                      #  cannot hold its split)
        self.assertEqual([g["index"] for g in F.best_gpus(t4s(2, 8.0))], [0, 1])   # (8 GB pair: runs its split)
        self.assertEqual([g["index"] for g in F.best_gpus(t4s(4))], [0, 1, 2, 3])  # (the groups that run: unchanged)
        tiny = [gpu(i, 4.0, "89", "GeForce RTX 4060") for i in (0, 1)]             # (nothing better beside them:
        self.assertEqual([g["index"] for g in F.best_gpus(tiny)], [0, 1])          #  the pair still prices the
                                                                                   #  refusal of the split)


class Facts(unittest.TestCase):
    def test_sm75_gate(self):
        self.assertTrue(F.sm75_only(t4s(4)))
        self.assertFalse(F.sm75_only([gpu(0, 15.0, "75"), gpu(1, 15.0, "86")]))
        self.assertFalse(F.sm75_only([amd()]))
        self.assertFalse(F.sm75_only([]))

    def test_pascal_is_for_qfn_now(self):
        self.assertEqual(F.MIN_CC, 60)                             # (v1.2.1-B: a Tesla P40 ran QFN by hand; P100
        self.assertEqual(F.UNTESTED_CC, (60,))                     #  6.0 since p100-sm60, warned as untested)
        p = F.plan([gpu(0, 24.0, "61", "Tesla P40")], 220.0)       # (no T4 tuning on it: the U6 class rule)
        self.assertTrue(p["fits"] and not p["slow"])
        self.assertFalse(p["t4"])
        self.assertEqual({k for k in p["env"] if k.startswith(("SAGUARO_SM75", "SAGUARO_ARGMAX"))
                          or k in ("SAGUARO_KQL", "SAGUARO_GDN_KEYHEAD")}, set())

    def test_pascal_env(self):
        p40 = gpu(0, 24.0, "61", "Tesla P40")
        e = F.plan([p40], 220.0, "gsq-iq3_s")["env"]
        self.assertEqual((e["SAGUARO_Q8_SM60"], e["SAGUARO_MTP_Q8_SM60"], e["SAGUARO_DENSE_F32"]), ("1", "1", "1"))
        self.assertNotIn("SAGUARO_DENSE_F32", F.plan([p40], 220.0, "ud-q4_k_xl")["env"])   # (measured on IQ3_S only)
        for cards in ([gpu(0, 15.0, "75", "Tesla T4")], [p40, gpu(1, 15.0, "75", "Tesla T4")]):
            self.assertNotIn("SAGUARO_Q8_SM60", F.plan(cards, 220.0)["env"])                # (all cards sm_6x only)

    def test_the_arch_field_reads_pascal_in_every_written_form(self):
        """issue #1 item 2: the reporter called plan() by hand and the Pascal settings only appeared for the
        compact "61" the setup writes - a hand-written "6.1" (nvidia-smi's compute_cap as it is) split into 6 and
        silently planned nothing Pascal.  Every written form now reads as sm_61, the whole 6.x family is Pascal
        (a P100's 60 among them), and an AMD or empty arch still reads 0."""
        for arch in ("61", "6.1", 6.1, "sm_61", "61.0", 61.0):
            with self.subTest(arch=arch):
                e = F.plan([gpu(0, 24.0, arch, "Tesla P40")], 220.0, "gsq-iq3_s")["env"]
                self.assertEqual((e.get("SAGUARO_Q8_SM60"), e.get("SAGUARO_MTP_Q8_SM60"), e.get("SAGUARO_DENSE_F32")),
                                 ("1", "1", "1"))
        self.assertEqual(F.plan([gpu(0, 16.0, "60", "Tesla P100")], 220.0)["env"].get("SAGUARO_Q8_SM60"), "1")
        self.assertEqual(F.plan([gpu(0, 24.0, "6.1", "Tesla P40"), gpu(1, 24.0, "61", "Tesla P40")],
                            256.0)["env"].get("SAGUARO_Q8_SM60"), "1")        # (mixed forms, one family: still Pascal)
        self.assertEqual(F._cc(gpu(0, 24.0, "6.1")), 61)
        self.assertEqual(F._cc(gpu(0, 24.0, "12.0")), 120)                    # (dotted Blackwell reads 120, not 12)
        self.assertEqual(F._cc(gpu(0, 24.0, "120")), 120)
        self.assertEqual(F._cc(gpu(0, 24.0, "61.0")), 61)                     # (review nit 3: a dotted major above 12 is no compute capability - "61.0" is the float form of compact 61, not major 61 read as 610)
        self.assertEqual(F._cc(gpu(0, 24.0, 61.0)), 61)
        self.assertEqual(F._cc(gpu(0, 16.0, "gfx900")), 0)
        self.assertEqual(F._cc(gpu(0, 16.0, "")), 0)
        self.assertFalse(F.pascal_only([gpu(0, 16.0, "gfx900")]))


class PolicyMatrix(unittest.TestCase):
    """The 1.2.1-B plan's matrix, every row judged one of three ways: refused (R: the card or the RAM cannot
    hold the model), slow (S: warned + confirmed, the layout scaled down), or fits as laid out today (F).  The
    one row no quant can run on besides the 4 GB cards of TrueMinimum: an 8 GB card under Q8_0 (its ~6.6 GiB of
    dense weights need 8.7 GB on the card) - its PAIR runs it slow, 5.4 GB a card by the split (review
    finding 2: the minimum is per card of the layout, not of a card alone)."""

    QUANTS = ["ud-q4_k_xl", "q8_0", "cyber-frost-q5_k_m"]
    RAMS = [32.0, 64.0, 96.0, 256.0]                               # (each row's verdict at these RAMs, "S" below
    #  the comfortable 96 GB where the card itself holds up)
    CARDS = {
        "1x T4 (ECC on)": t4s(1), "1x T4": [gpu(0, 16.0, "75", "Tesla T4")],
        "2x T4 (ECC on)": t4s(2), "4x T4 (ECC on)": t4s(4), "4x T4": [gpu(i, 16.0, "75", "Tesla T4")
                                                                      for i in range(4)],
        "1x V100 16": [gpu(0, 16.0, "70", "Tesla V100")], "1x V100 32": [gpu(0, 32.0, "70", "Tesla V100")],
        "2x V100 16": [gpu(i, 16.0, "70", "Tesla V100") for i in range(2)],
        "2080 Ti 11": [gpu(0, 11.0, "75", "RTX 2080 Ti")], "3060 12": [gpu(0, 12.0, "86", "RTX 3060")],
        "3090 24": [gpu(0, 24.0, "86", "RTX 3090")], "4090 24": [gpu(0, 24.0, "89", "RTX 4090")],
        "A4000 16": [gpu(0, 16.0, "86", "RTX A4000")], "A5000 24": [gpu(0, 24.0, "86", "RTX A5000")],
        "2x A4000 16": [gpu(i, 16.0, "86", "RTX A4000") for i in range(2)],
        "2x A5000 24": [gpu(i, 24.0, "86", "RTX A5000") for i in range(2)],
        "P40 24": [gpu(0, 24.0, "61", "Tesla P40")],               # (the hand-run box: 24 GB + 32 GB of RAM)
        "RX 7900 XTX": [amd(0, 24.0, "gfx1100", "AMD Radeon RX 7900 XTX (gfx1100)")],
        "RX 9070 XT": [amd(0, 16.0)],
        "8 GB card": [gpu(0, 8.0, "89", "GeForce RTX 4060")],
        "2x 8 GB": [gpu(0, 8.0, "89", "GeForce RTX 4060"), gpu(1, 8.0, "89", "GeForce RTX 4060")],
        "24 + 16 pair": [gpu(0, 24.0, "86", "RTX A5000"), gpu(1, 16.0, "86", "RTX A4000")],
    }
    EXPECT = dict.fromkeys(CARDS, "SSFF")                          # (the card holds up everywhere: the RAM row)
    EXPECT["2080 Ti 11"] = EXPECT["3060 12"] = EXPECT["8 GB card"] = "SSSS"   # (small cards: slow everywhere)
    EXPECT["2x 8 GB"] = "SSSS"                                     # (Q8_0 included: 5.4 GB a card by the split)

    def test_the_matrix_verdicts(self):
        for label, cards in self.CARDS.items():
            for i, ram in enumerate(self.RAMS):
                for quant in self.QUANTS:
                    p = F.plan(cards, ram, quant)
                    with self.subTest(cards=label, ram=ram, quant=quant):
                        want = self.EXPECT[label][i]
                        if quant == "q8_0" and label == "8 GB card":
                            want = "R"                             # (8.7 GB needed: cannot run)
                        got = "R" if not p["fits"] else "S" if p["slow"] else "F"
                        self.assertEqual(got, want, p["reason"] or p["slow_why"] or p["said"])
                        if want == "S":                            # (the scale-down written, its cause named)
                            self.assertEqual((p["context"], p["kv_resident"]), (32768, 4096))
                            self.assertTrue(p["turned_off"])
                            self.assertTrue(p["slow_why"])
                        if want == "R":
                            self.assertIn("cannot run", p["reason"])

    def test_4x_t4_256_gb_ud_q4_stays_the_live_layout(self):
        p = F.plan(t4s(4), 256.0, "ud-q4_k_xl")                    # (LiveT4Parity writes exactly this config)
        self.assertTrue(p["fits"] and not p["slow"])
        self.assertEqual((p["layer_split"], p["context"], p["kv_resident"]), ("11,24,36", 1048576, 32768))
        self.assertTrue(p["measured"])


class SplitContext1M(unittest.TestCase):
    """U2b step 1: the split's recommended context is the YaRN reach (CONTEXT_MAX - the live 4 x T4 box's
    1048576) wherever the elastic K/V makes it free: the pinned K/V of a full context at the layout's default
    answers at once (SPLIT_PARALLEL, ~24.8 GiB at 1M) fits beside the expert tier and the system.  Else the
    split's 262144; one card keeps its measured 65536 either way."""

    def test_the_reach_where_the_pinned_kv_fits(self):
        for quant in ("ud-q4_k_xl", "q8_0", "cyber-frost-q5_k_m"):
            with self.subTest(quant=quant):
                # (256 GB: the page cache holds every one of these quants' experts - no tier - and the K/V of
                #  1M x 2 fits the slack)
                self.assertEqual(F.split_recommended_context(256.0, quant, None), 1048576)
                self.assertEqual(F.plan(t4s(4), 256.0, quant)["context"], 1048576)

    def test_the_256k_where_the_tier_eats_the_room(self):
        # (96 GB: no quant's experts fit the page cache, so the 76 GiB tier pins beside the K/V - 76 + 24.8 is
        #  past the 88 the system leaves)
        for quant in ("ud-q4_k_xl", "q8_0", "cyber-frost-q5_k_m"):
            with self.subTest(quant=quant):
                p = F.plan(t4s(4), 96.0, quant)
                self.assertEqual(p["resident_budget_gib"], 76)
                self.assertEqual(p["context"], 262144)
                self.assertIn("a 256K context", p["said"])

    def test_ram_unread_keeps_the_split_context(self):
        self.assertEqual(F.split_recommended_context(0.0, "ud-q4_k_xl", None), 262144)
        self.assertEqual(F.plan(t4s(4), 0.0, "ud-q4_k_xl")["context"], 262144)

    def test_one_card_keeps_its_measured_65536(self):
        self.assertEqual(F.plan(t4s(1), 256.0, "ud-q4_k_xl")["context"], 65536)
        self.assertEqual(F.plan(t4s(1), 220.0, "ud-q4_k_xl")["context"], 65536)

    def test_the_slow_split_still_says_what_it_gave_up(self):
        p = F.plan([gpu(i, 11.0, "75", "RTX 2080 Ti") for i in range(4)], 256.0, "ud-q4_k_xl")
        self.assertTrue(p["fits"] and p["slow"])
        self.assertEqual(p["context"], 32768)
        self.assertIn("a 32K context instead of 1M", p["turned_off"])   # (the reach the RAM would serve, scaled
                                                                        #  down on the small cards)

    def test_cc_reads_an_amd_arch_as_zero(self):
        self.assertEqual(F._cc(amd()), 0)
        self.assertEqual(F._cc({"arch": 75}), 75)
        self.assertEqual(F._cc({}), 0)


class Cli(unittest.TestCase):
    def test_a_fit_a_slow_fit_and_a_refusal(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(F.main(["--ram", "220", "16:75", "16:75", "16:75", "16:75"]), 0)
            self.assertEqual(F.main(["--ram", "220", "8"]), 0)     # (runs, slowly: v1.2.1-B - exit 0 either way)
            self.assertEqual(F.main(["--ram", "220", "4"]), 1)     # (below the true minimum: cannot run)
            self.assertEqual(F.main([]), 1)                        # (no cards named: not a fit either)
        text = out.getvalue()
        self.assertIn("layer_split: 11,24,36", text)
        self.assertIn("slow: its 8 GB card holds few", text)       # (the warn the setup shows too)
        self.assertIn("the setup scales down: drafting off", text)
        self.assertIn("does not fit: Qwen3.8-Flash-Next on saguaro-qfn cannot run on this PC's GPU 0: its 4 GB "
                      "cannot hold the 6.0 GB", text)
        self.assertIn("does not fit: Qwen3.8-Flash-Next on saguaro-qfn runs on one GPU, or up to 4 equal ones", text)


class PipeArg(unittest.TestCase):
    def test_auto_and_its_seed_round_trip(self):
        self.assertEqual(F.pipe_arg("1"), "auto")
        self.assertEqual(F.pipe_arg("1536"), "auto:1536")
        self.assertEqual(F.pipe_seed("auto"), (True, 1.0))
        self.assertEqual(F.pipe_seed("auto:500"), (True, 500.0))
        self.assertEqual(F.pipe_seed("6144"), (False, 6144.0))
        self.assertEqual(F.pipe_seed(F.pipe_arg("500")), (True, 500.0))


class PeerTier(unittest.TestCase):
    """plan setup-peer-device-mismatch (1.3.11): the peer tier's rule - two MISMATCHED cards run the engine's
    --peer-device instead of the layer split (the larger one every layer and the experts that fit on it, the
    smaller an expert-cache tier), equal or near-equal cards keep the split.  Measured on Paul's box (Tesla P40
    24 GB + GTX 1080 8 GB, Qwen4-35B-A3B UD-Q4_K_XL): +39..44 % prompt reads (ref/paul-layer-split-run.log vs
    ref/paul-peer-device-run.log)."""

    P40 = {"index": 0, "name": "Tesla P40", "vram_gb": 24.0, "arch": "61"}
    G1080 = {"index": 1, "name": "GeForce GTX 1080", "vram_gb": 8.0, "arch": "61"}

    def test_the_measured_pair_is_a_pair_either_way_round(self):
        self.assertEqual(F.peer_pair([self.P40, self.G1080]), (self.P40, self.G1080))
        self.assertEqual(F.peer_pair([self.G1080, self.P40]), (self.P40, self.G1080))   # (the larger card first)

    def test_equal_or_near_equal_cards_are_not_a_pair(self):
        self.assertIsNone(F.peer_pair([self.P40, dict(self.P40, index=1)]))              # (2x P40, the issue #4 box)
        self.assertIsNone(F.peer_pair(t4s(2)))                                           # (2x T4)
        self.assertIsNone(F.peer_pair(t4s(4)))                                           # (4x T4, the live box)
        self.assertIsNone(F.peer_pair([gpu(0, 15.0), gpu(1, 24.0)]))                     # (T4 + P40: 62.5 %)

    def test_the_threshold_is_the_smaller_cards_share(self):
        self.assertIsNone(F.peer_pair([gpu(0, 12.0), gpu(1, 20.0)]))                     # (exactly 60 %: not below)
        self.assertIsNotNone(F.peer_pair([gpu(0, 11.9), gpu(1, 20.0)]))                  # (59.5 %: a pair)

    def test_one_three_or_more_cards_or_an_unread_vram_is_not_a_pair(self):
        self.assertIsNone(F.peer_pair([self.P40]))
        self.assertIsNone(F.peer_pair([self.P40, self.G1080, gpu(2, 8.0)]))
        self.assertIsNone(F.peer_pair([self.P40, {"index": 1, "vram_gb": 0}]))           # (unread: no pair)

    def test_the_larger_card_must_hold_its_load_plus_a_real_share(self):
        self.assertTrue(F.peer_holds(6.03, 24.0))                                        # (Paul's box: 18 GB to spare)
        self.assertFalse(F.peer_holds(6.03, 6.5))                                        # (0.5 GB left: under the floor)
        self.assertTrue(F.peer_holds(5.0, 6.0))                                          # (exactly the 1.0 floor)
        self.assertFalse(F.peer_holds(5.0, 5.9))

    def test_split_args_out_drops_the_split_and_the_split_alone(self):
        args = ["--trim-stage-weights", "--prefill-pipe", "auto", "--conversation-cache-mib", "auto",
                "--spec", "3"]
        self.assertEqual(F.split_args_out(args), ["--conversation-cache-mib", "auto", "--spec", "3"])
        self.assertEqual(F.split_args_out(["--prefill-pipe", "auto:500", "--spec", "3"]), ["--spec", "3"])
        self.assertEqual(F.split_args_out(["--spec", "3"]), ["--spec", "3"])             # (a one-card layout: kept)
        self.assertEqual(F.split_args_out([]), [])


if __name__ == "__main__":
    unittest.main()
