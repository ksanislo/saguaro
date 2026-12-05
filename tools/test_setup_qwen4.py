"""tools/test_setup_qwen4.py - the Qwen4 family in the setup: the catalog (tools/qwen4/models.json) and its memory fit
(tools/qwen4_fit.py), the names and ids (maya_quants), the model question's row, the config it writes (QFN's engine,
the model in the installer record), and tools/qwen4_dayone.py's dry run (nothing written, the token never shown).

    python -m unittest tools.test_setup_qwen4 -v
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402
import maya_quants as Q  # noqa: E402
import qwen4_fit as F  # noqa: E402
import qwen4_dayone as D  # noqa: E402


# (a test that leaves ROOT as the checkout keeps the model state it writes in a scratch folder, not <checkout>/var)
_real_state, _scratch = maya.install_state, tempfile.mkdtemp()


def _scratch_state(model_dir, old=None):
    if maya.ROOT == ROOT:
        return Path(_scratch) / Path(model_dir).name
    return _real_state(model_dir, old)


maya.install_state = _scratch_state


def released(*keys):
    """The catalog with these models released (repo kept, or a stand-in for the placeholder)."""
    cat = F.catalog()
    for k in keys:
        cat["models"][k]["released"] = True
        cat["models"][k]["repo"] = cat["models"][k]["repo"] or f"Qwen/{cat['models'][k]['name']}"
    return mock.patch.object(F, "catalog", lambda: cat)


def args(**kw):
    base = dict(model=maya.QWEN4, qwen4_key=None, model_dir=None, models_dir=None, gguf_dir=None, draft=None,
                backend="cuda", yes=True, check=False, port=None, host=None, api_key=None, env=[], context=None,
                gpus=None, gpu=None, nvcc=None, repack=False, parallel=None, drafting=None, vram_reserve_mib=None,
                qwen4_quant=None)
    base.update(kw)
    return SimpleNamespace(**base)



def saves_args(cfg: dict) -> list:
    """The runtime path's saved-conversation flags (this install's var/models/<model>/sessions, the RAM cache)."""
    a = cfg["args"]
    i = a.index("--session-dir")
    assert "/var/models/" in a[i + 1] and a[i + 1].endswith("/sessions"), a[i + 1]
    return ["--session-dir", a[i + 1], "--conversation-cache-mib", "auto", "--conversation-cache-min-tokens", "1024"]

class Catalog(unittest.TestCase):
    def test_entries(self):
        cat = F.catalog()
        self.assertEqual(set(cat["models"]), {"35b-a3b", "27b", "flash"})
        for k, m in cat["models"].items():
            self.assertIn(m["default_quant"], m["quants"], k)
            self.assertIn(m["kind"], ("moe", "dense"), k)
            self.assertTrue(m["name"].startswith("Qwen4"), k)
            for q, e in m["quants"].items():
                self.assertEqual(q, e["type"].lower(), k)
                if F.published(k):   # (the model, then its n-gram table - or "roles" saying what each file holds)
                    r = F.roles(k, q)
                    self.assertEqual(set(r), set(e["files"]), q)
                    self.assertIn("model", " ".join(r.values()), q)
                    self.assertEqual(bool(e.get("engram_bytes")), "model+table" in r.values(), q)
                    if not e.get("roles"):
                        self.assertEqual(len(e["files"]), 2, q)
                    self.assertTrue(all(len(v[1]) == 64 for v in e["files"].values()), q)
                else:
                    self.assertGreater(e["bpw"], 1)
            self.assertFalse(m["released"] and not m["repo"], f"{k}: released needs a repo")
        self.assertIsNone(cat["models"]["flash"]["repo"])            # (the placeholder: filled on release day)
        self.assertEqual(cat["models"]["27b"]["kind"], "dense")
        self.assertEqual(len(cat["llama_cpp"]["commit"]), 40)
        self.assertEqual(cat["contexts"][-1], 1048576)                # (its native 1M)

    def test_released(self):
        self.assertEqual(F.released(), ["35b-a3b"])
        with released("27b"):
            self.assertEqual(F.released(), ["35b-a3b", "27b"])

    def test_the_real_35b(self):
        """Qwen/Qwen4-35B-A3B as released: unsloth's GGUFs pinned, UD-Q4_K_XL the default, every quant's n-gram table
        its second file, the drafter and the picture tower files of their own, both off for now."""
        m = F.model("35b-a3b")
        self.assertEqual((m["repo"], m["gguf"]["repo"]), ("Qwen/Qwen4-35B-A3B", "unsloth/Qwen4-35B-A3B-GGUF"))
        self.assertEqual(m["default_quant"], "ud-q4_k_xl")
        self.assertEqual(F.files("35b-a3b", "ud-q4_k_xl")[0][:2],
                         ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144))
        self.assertEqual(F.files("35b-a3b", "ud-q4_k_xl")[1][1], 11520258240)
        self.assertEqual(F.files("35b-a3b", "ud-q6_k_xl")[1][1], 21760487616)   # (its Q8_0 table)
        self.assertEqual(F.offered("35b-a3b"), ["ud-iq1_m", "ud-iq2_xxs", "ud-iq2_m", "ud-iq3_xxs", "ud-q4_k_xl",
                                                "ud-q6_k", "q8_0"])
        q8 = m["quants"]["q8_0"]   # (ggml-org's re-upload of 12-04: a header shard, the table + weights, the rest)
        self.assertEqual((q8["repo"], list(q8["files"])), ("ggml-org/Qwen4-35B-A3B-GGUF",
                         [f"Qwen4-35B-A3B-Q8_0-0000{i}-of-00003.gguf" for i in (1, 2, 3)]))
        self.assertEqual([v[0] for v in q8["files"].values()], [10948032, 42619392576, 6373625248])
        self.assertEqual(list(F.roles("35b-a3b", "q8_0").values()), ["header", "model+table", "model"])
        self.assertEqual((m["geometry"]["num_experts"], m["geometry"]["num_experts_per_tok"]), (256, 8))
        self.assertTrue(m["drafting"] and m["pictures"])           # (the runtime driver drafts and reads pictures)
        self.assertIn("mtp-Qwen4-35B-A3B-Q8_0.gguf", m["mtp"]["files"])
        self.assertIn("mmproj-F16.gguf", m["mmproj"]["files"])

    def test_architectures_match_the_converter(self):
        """Every architecture the catalog names is one llama.cpp PR 33626 registers for the qwen4exp converter."""
        pr = {"Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4MoeForCausalLM",
              "Qwen4MoeForConditionalGeneration", "Qwen4ForCausalLM", "Qwen4ForConditionalGeneration"}
        for m in F.models().values():
            self.assertLessEqual(set(m["architectures"]), pr, m["name"])


class Fit(unittest.TestCase):
    def test_runtime_moe_one_card_or_split(self):
        f = F.fit("35b-a3b", "ud-q4_k_xl", [15.0], 64)
        self.assertTrue(f["runs"])
        self.assertEqual(f["where"], "ram")
        self.assertIn("computed on the CPU", f["why"])
        self.assertIn("n-gram table in RAM", f["why"])
        self.assertEqual(F.fit("35b-a3b", "ud-q4_k_xl", [15.0] * 2, 128)["where"], "vram")  # (--split-gpus 2)
        self.assertEqual(F.fit("35b-a3b", "ud-iq1_m", [15.0], 64)["where"], "vram")         # (whole on a T4 at 64K)

    def test_moe_cards(self):
        """Matching cards: all of them (clocks locked, more T4s never lost: 2 T4 46.1 / 4 T4 47.8 tok/s).  Mixed cards:
        the fewest that hold every expert - the best card alone where it holds them; else the most VRAM."""
        t4 = [{"index": i, "vram_gb": 15.0, "arch": "75"} for i in range(4)]
        numa = lambda g: g["index"] // 2   # noqa: E731
        self.assertEqual([g["index"] for g in F.moe_cards("35b-a3b", "ud-q4_k_xl", t4, numa)], [0, 1, 2, 3])
        self.assertEqual([g["index"] for g in F.moe_cards("35b-a3b", "ud-iq2_xxs", t4[:2], numa)], [0, 1])
        self.assertEqual([g["index"] for g in F.moe_cards("35b-a3b", "q8_0", t4, numa)], [0, 1, 2, 3])
        p40 = [{"index": 0, "vram_gb": 15.0, "arch": "75"}, {"index": 1, "vram_gb": 24.0, "arch": "61"}]
        self.assertEqual([g["index"] for g in F.moe_cards("35b-a3b", "ud-iq2_xxs", p40)], [1])
        self.assertEqual([g["index"] for g in F.moe_cards("35b-a3b", "q8_0", p40)], [1, 0])   # (mixed cards)
        self.assertIn("on 2 GPUs", F.split_line("35b-a3b", "ud-q4_k_xl", t4[:2]))
        self.assertIn("every expert in VRAM", F.split_line("35b-a3b", "ud-q4_k_xl", t4[:2]))
        self.assertIn("computed on the CPU", F.split_line("35b-a3b", "q8_0", t4[:2]))

    def test_engram_table_is_ram_not_vram(self):
        """The n-gram table never costs VRAM; short of RAM it is read from the SSD on demand (still runs)."""
        a, b = F.fit("35b-a3b", "ud-q4_k_xl", [24.0], 96), F.fit("35b-a3b", "ud-q6_k_xl", [24.0], 96)
        self.assertEqual(a["per_card_gib"], F.fit("35b-a3b", "ud-q4_k_xl", [24.0], 96)["per_card_gib"])
        self.assertAlmostEqual(b["engram_gib"], 21760487616 / F.GIB, places=1)
        small = F.fit("35b-a3b", "ud-q4_k_xl", [24.0], 32)
        self.assertTrue(small["runs"])
        self.assertIn("read from the SSD on demand", small["why"])

    def test_dense_splits_vram_only(self):
        """A dense model: all of it in VRAM, split across cards (--split-gpus) - RAM does not help it."""
        self.assertFalse(F.fit("27b", "q4_k_m", [15.0], 251)["runs"])
        self.assertTrue(F.fit("27b", "q4_k_m", [15.0] * 2, 64)["runs"])
        self.assertTrue(F.fit("27b", "q6_k", [24.0], 32)["runs"])       # (a Tesla P40)
        self.assertFalse(F.fit("27b", "q8_0", [15.0] * 2, 64)["runs"])
        self.assertEqual(F.max_cards("27b"), F.MAX_GROUP)
        self.assertEqual(F.max_cards("35b-a3b"), F.MAX_GROUP)          # (a runtime MoE splits too)
        self.assertEqual(F.max_cards("35b-a3b", "compiled"), F.MAX_GROUP)

    def test_paths(self):
        self.assertTrue(F.runtime("35b-a3b") and F.runtime("27b"))
        self.assertEqual(F.model("flash")["path"], "auto")                # (the file decides: --print-path)
        self.assertTrue(F.runtime("flash"))                              # (until then the more limited one)
        self.assertFalse(F.runtime("flash", "compiled"))

    def test_print_path(self):
        with tempfile.TemporaryDirectory() as t:
            exe = Path(t) / "saguaro-qfn"
            exe.write_text("#!/bin/sh\necho 'loading'\n"
                           "echo '{\"path\": \"runtime\", \"row\": \"qwen4-35b\", \"dims\": {\"ple_layers\": 0}}'\n")
            exe.chmod(0o755)
            got = F.print_path(exe, "x.gguf")
            self.assertEqual((got["path"], got["row"]), ("runtime", "qwen4-35b"))
            self.assertFalse(F.has_ple(got))
            exe.write_text("#!/bin/sh\necho '{\"path\": \"refused\", \"reason\": \"dims\"}'\nexit 1\n")
            self.assertEqual(F.print_path(exe, "x.gguf")["path"], "refused")
            self.assertIsNone(F.print_path(Path(t) / "none", "x.gguf")["path"])
        self.assertTrue(F.has_ple({"dims": {"ple_layers": [1, 2]}}))

    def test_peer_group(self):
        cards = [{"index": i} for i in range(4)]
        self.assertEqual([g["index"] for g in F.peer_group(cards, lambda g: g["index"] // 2)], [0, 1])
        self.assertEqual(len(F.peer_group(cards, lambda g: None)), 4)

    def test_mac(self):
        # (saguaro-qwen4-metal with --no-kv-grow: the working set is min(0.85, 0.78) of the RAM; the dense weights, the
        # whole context's q8_0 K/V and 3 GiB on the GPU, then the experts layer by layer, the rest on the CPU; the RAM
        # holds it all but the n-gram table's cold rows)
        ws = 0.85 * 32
        self.assertAlmostEqual(F.metal_kv_gib("35b-a3b", 262144), 3.32, places=2)   # (measured: 2720 + 680 MiB)
        fixed = lambda q, c, w=ws, r=32: F.fit("35b-a3b", q, [w], r, "metal", ctx=c, grow=False)
        self.assertEqual(fixed("ud-iq3_xxs", 262144)["where"], "vram")
        self.assertEqual(fixed("ud-q4_k_xl", 131072)["where"], "ram")
        self.assertEqual(fixed("ud-q4_k_xl", 262144)["where"], "ssd")
        self.assertEqual(fixed("ud-q4_k_xl", 262144, 0.85 * 64, 64)["where"], "vram")
        for g in (False, True):
            f = F.fit("35b-a3b", "ud-q4_k_xl", [0.85 * 8], 8, "metal", ctx=262144, grow=g)
            self.assertFalse(f["runs"])
            self.assertIn("GPU's share", f["why"])
        self.assertNotEqual(F.fit("35b-a3b", "ud-q4_k_xl", [ws], 32, "metal")["why"], F.NO_METAL)

    def test_mac_grow(self):
        # (the engine's default: the K/V made by steps of 32K, 64K, ... as a conversation grows, each step placing the
        # experts anew; judged where a conversation starts - UD-Q4_K_XL keeps every expert on the GPU at the first step
        # on a 32 GB M2 Max (the engine, from the GGUF's exact sizes: up to 32K), and a full 256K conversation moves some
        # to the CPU; the fit counts the file's MTP block too, so it says 32K)
        ws = 0.85 * 32
        self.assertEqual(F.metal_steps(262144), [32768, 65536, 131072, 262144])
        self.assertEqual(F.metal_steps(100000), [32768, 65536, 100000])
        self.assertEqual(F.metal_steps(32768), [32768])
        self.assertAlmostEqual(F.metal_compute_gib(262144), 1.16, places=2)
        self.assertEqual(F.metal_compute_gib(32768), 0.52)
        q4 = F.fit("35b-a3b", "ud-q4_k_xl", [ws], 32, "metal", ctx=262144)
        self.assertEqual((q4["where"], q4["first_ctx"], q4["spill_gib"]), ("vram", 32768, 0.0))
        self.assertGreater(q4["full_spill_gib"], 2.0)
        self.assertIn("up to 32K tokens of a conversation", q4["why"])
        iq3 = F.fit("35b-a3b", "ud-iq3_xxs", [ws], 32, "metal", ctx=262144)   # (no step moves an expert: 256K at once)
        self.assertEqual((iq3["where"], iq3["first_ctx"], iq3["full_spill_gib"], iq3["tail_gib"]), ("vram", 262144, 0.0, 0.0))
        self.assertNotIn("grows", iq3["why"])
        pics = F.fit("35b-a3b", "ud-q4_k_xl", [ws], 32, "metal", ctx=262144, vision=True)
        self.assertEqual(pics["where"], "ram")
        self.assertGreater(pics["tail_gib"], 1.0)
        self.assertIn("macOS pages", pics["why"])
        small = F.fit("35b-a3b", "ud-q4_k_xl", [ws], 32, "metal", ctx=32768)
        self.assertEqual((small["first_ctx"], small["full_spill_gib"]), (32768, 0.0))
        # (the default context: a full conversation's last step must fit the RAM - UD-Q4_K_XL's 256K step swapped hard
        # on the M2 Max 32 GB, 202 tok/s read and 20 tok/s written at 200K; its 128K step read 110K at 475 and wrote 32)
        self.assertGreater(q4["tail_gib"], 0.0)
        self.assertEqual(q4["pages_past"], 131072)
        self.assertIn("past 128K macOS pages", q4["why"])
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32), 131072)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32, grow=False), 131072)
        self.assertEqual(F.fit("35b-a3b", "ud-q4_k_xl", [ws], 32, "metal", ctx=131072)["tail_gib"], 0.0)
        self.assertEqual(F.metal_context("35b-a3b", "ud-iq3_xxs", ws, 32), 262144)

    def test_mac_vision(self):
        # (pictures: vision-qfn's METAL_VISION_GIB beside the engine; UD-IQ3_XXS at 256K q8_0 keeps every expert in the
        # 25 GiB working set of a 32 GB M2 Max, with ~0.9 GiB to spare; UD-Q4_K_XL's default context halves to 64K)
        ws = 0.85 * 32
        self.assertEqual(F.METAL_VISION_GIB, 1.2)
        for w in (ws, 0.78 * 32):
            f, g = (F.fit("35b-a3b", "ud-iq3_xxs", [w], 32, "metal", ctx=262144, vision=v) for v in (False, True))
            self.assertEqual((f["where"], g["where"]), ("vram", "vram"))
            self.assertAlmostEqual(g["per_card_gib"] - f["per_card_gib"], 1.2, places=1)
        self.assertEqual(F.fit("35b-a3b", "ud-iq3_xxs", [24.0], 32, "metal", ctx=262144, vision=True, grow=False)["where"], "ram")
        self.assertEqual(F.fit("35b-a3b", "ud-iq3_xxs", [24.0], 32, "metal", ctx=262144, vision=True)["where"], "vram")
        self.assertEqual(F.metal_context("35b-a3b", "ud-iq3_xxs", ws, 32, vision=True), 262144)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32, vision=True, grow=False), 65536)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32, grow=False), 131072)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32, vision=True), 131072)

    def test_ssd_and_too_little_ram(self):
        self.assertEqual(F.fit("flash", "q8_0", [16.0], 96)["where"], "ssd")
        self.assertFalse(F.fit("flash", "q4_k_m", [16.0], 4)["runs"])

    def test_real_file_size_wins(self):
        with tempfile.NamedTemporaryFile() as t:
            t.truncate(1 << 30)
            self.assertAlmostEqual(F.weights_gib("27b", "q4_k_m", Path(t.name)), 1.0)

    def test_best_quant(self):
        self.assertEqual(F.best_quant("35b-a3b", [24.0], 96), "ud-q4_k_xl")   # (the default: larger only by choice)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 16), "ud-iq2_xxs")   # (16 GB of RAM: all on the card)
        self.assertEqual(F.best_quant("27b", [15.0] * 2, 64), "q4_k_m")
        self.assertEqual(F.best_quant("27b", [24.0], 32), "q4_k_m")   # (its default; Q6_K by choice)
        self.assertIsNone(F.best_quant("27b", [8.0], 32))

    def test_layer_split(self):
        self.assertIsNone(F.layer_split("35b-a3b", [{"vram_gb": 15}]))
        self.assertEqual(F.layer_split("35b-a3b", [{"vram_gb": 15}] * 4), "11,22,33")   # (the head on the last card)
        self.assertEqual(F.layer_split("27b", [{"vram_gb": 15}] * 2), "32")
        # (the first later card starts at layer 2 or later: layers 0-1, the PLE layer, stay on the first card)
        self.assertEqual(F.layer_split("35b-a3b", [{"vram_gb": 1}, {"vram_gb": 100}]), "2")

    def test_table(self):
        t = F.table()
        for h in F.HARDWARE:
            self.assertIn(h, t.splitlines()[0])
        self.assertIn("Qwen4-27B Q8_0", t)


class Ladder(unittest.TestCase):
    """The quant menu: one row per card size, each picked by the fit (model file + K/V at the default context +
    buffers + reserve on one card; the n-gram table in RAM), and the default per card."""
    CARDS = {8: 7.6, 12: 11.6, 16: 15.6, 20: 19.6, 24: 23.6, 32: 31.6}   # (what a card of that size reports, GB)

    def test_each_tier_pick_fits_its_card(self):
        for q in F.offered("35b-a3b"):
            card = F.ladder_card("35b-a3b", q)
            if card is None:
                continue
            f = F.fit("35b-a3b", q, [self.CARDS[card]], 96)
            self.assertTrue(f["runs"] and f["where"] in ("vram", "ram"), (q, f))
            if card >= 16:                                            # (smaller cards: part of it in RAM)
                self.assertLessEqual(f["spill_gib"], 0.25 * f["weights_gib"], (q, f))   # (most of it on the card)
            bigger = F.offered("35b-a3b")[F.offered("35b-a3b").index(q) + 1]
            if F.ladder_card("35b-a3b", bigger):                       # (the next row is too big for this card)
                self.assertTrue(F.fit("35b-a3b", bigger, [self.CARDS[card]], 96)["spill_gib"] > 0, (q, bigger))

    def test_nearly_whole_on_the_card_where_the_ladder_says(self):
        """At 64K the fp32 K/V (2.8 GiB) beside it: at most about a GB of experts on the CPU."""
        for q, card in (("ud-iq3_xxs", 20), ("ud-q6_k", 32)):
            self.assertLessEqual(F.fit("35b-a3b", q, [self.CARDS[card]], 96)["spill_gib"], 1.5, q)

    def test_default_is_q4_where_ram_holds_the_rest(self):
        """UD-Q4_K_XL wherever RAM holds its CPU-side experts + its n-gram table + 8 GB (measured: one T4 with 70 % of
        the experts in pinned RAM writes 43.6 tok/s); smaller only when RAM is short - then the largest RAM + VRAM
        hold."""
        for card in self.CARDS.values():
            self.assertEqual(F.best_quant("35b-a3b", [card], 96), "ud-q4_k_xl", card)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 64), "ud-q4_k_xl")        # (a Tesla T4)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 48), "ud-q4_k_xl")        # (at 256K: 21 + 10.7 + 8 GiB)
        self.assertEqual(F.best_quant("35b-a3b", [24.0], 32), "ud-q4_k_xl")        # (a Tesla P40)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 32), "ud-iq3_xxs")        # (RAM short at 256K: smaller)
        self.assertEqual(F.best_quant("35b-a3b", [7.6], 16), "ud-iq1_m")           # (nothing holds: the smallest)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 16), "ud-iq2_xxs")        # (whole on the card: int8 K/V)
        self.assertEqual(F.best_quant("35b-a3b", [0.85 * 32], 32, "metal"), "ud-iq3_xxs")   # (a 32 GB M2 Max: all on the GPU)
        self.assertEqual(F.best_quant("35b-a3b", [0.85 * 64], 64, "metal"), "ud-q4_k_xl")
        self.assertEqual(F.metal_context("35b-a3b", "ud-iq3_xxs", 0.85 * 32, 32), 262144)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", 0.85 * 32, 32), 131072)
        q = F.best_quant("35b-a3b", [15.0], 32)
        f = F.fit("35b-a3b", q, [15.0], 32, ctx=F.default_context("35b-a3b", [15.0], quant=q))
        self.assertGreaterEqual(32, f["spill_gib"] + F.engram_gib("35b-a3b", q) + F.RAM_HEADROOM_GIB)

    def test_q8_0_three_shards_table_inside(self):
        """ggml-org's Q8_0: shard 1 a header (11 MB), shard 2 the IQ4_NL n-gram table (11520258048 B) and weights, shard
        3 the rest - the weights are every byte but the table, wherever it sits (not "shard 1 = model")."""
        f = F.fit("35b-a3b", "q8_0", [23.6], 96)
        self.assertAlmostEqual(F.engram_gib("35b-a3b", "q8_0"), 11520258048 / F.GIB, places=6)
        self.assertAlmostEqual(F.weights_gib("35b-a3b", "q8_0"), (10948032 + 42619392576 + 6373625248 - 11520258048) / F.GIB,
                               places=6)
        self.assertEqual(f["where"], "ram")
        self.assertEqual(F.file_name("35b-a3b", "q8_0"), "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf")
        self.assertGreater(F.quant_bytes("35b-a3b", "q8_0"), F.quant_bytes("35b-a3b", "ud-q6_k_xl"))   # (still the top row)

    def test_roles(self):
        """unsloth's pair without "roles": the model, then the table; a bad "roles" is refused, not guessed."""
        self.assertEqual(list(F.roles("35b-a3b", "ud-q4_k_xl").values()), ["model", "table"])
        self.assertAlmostEqual(F.engram_gib("35b-a3b", "ud-q4_k_xl"), 11520258240 / F.GIB, places=6)
        self.assertEqual(F.quant_bytes("35b-a3b", "ud-q4_k_xl"), 24719106144)
        cat = F.catalog()
        q8 = cat["models"]["35b-a3b"]["quants"]["q8_0"]
        q8["roles"] = dict(q8["roles"], **{"Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf": "weights"})
        with mock.patch.object(F, "catalog", lambda: cat), self.assertRaises(ValueError):
            F.roles("35b-a3b", "q8_0")

    def test_aliases(self):
        for name, q in (("q4", "ud-q4_k_xl"), ("Q8", "q8_0"), ("UD-IQ2_M", "ud-iq2_m"), ("ud-q6_k", "ud-q6_k"),
                        ("Q8_0", "q8_0"), ("q9", None)):
            self.assertEqual(F.resolve_quant("35b-a3b", name), q, name)
        self.assertEqual(Q.resolve("qwen4-35b-a3b-q8"), ("qwen4", "35b-a3b-q8_0"))

    def test_menu_rows(self):
        seen = {}

        def choose(title, intro, rows, default, yes):
            seen[title] = (rows, default)
            return default
        with mock.patch.object(maya, "choose", choose):
            got = maya.qwen4_choice(args(qwen4_key=None), {}, [{"vram_gb": 15.6}], 96, "cuda")
        rows, default = seen["Which quant?"]
        self.assertEqual(len(rows), 7)
        self.assertEqual(got, ("35b-a3b", "ud-q4_k_xl"))
        self.assertEqual(rows[default][1], "recommended")
        labels = [r[0] for r in rows]
        self.assertEqual(labels[4], "UD-Q4_K_XL - 36.2 GB download, for 24 GB cards (~5.7 bits a weight)")   # (its own MTP block)
        self.assertEqual(labels[6], "Q8_0 - 51.0 GB download, the most accurate, experts beside the card in RAM "
                                    "(KLD 0.036 (94.0 % same top token, ggml-org's README))")
        self.assertIn("for 8 GB cards", labels[0])
        self.assertEqual(rows[0][1], "all of it on this card")                    # (UD-IQ1_M on 16 GB)

    def test_flag(self):
        self.assertEqual(maya.qwen4_choice(args(qwen4_quant="q8"), {}, [], 0, "cuda"), ("35b-a3b", "q8_0"))
        self.assertEqual(maya.choose_family(args(model=None, qwen4_quant="q4"), {}), "qwen4")
        with mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.qwen4_choice(args(qwen4_quant="q9"), {}, [], 0, "cuda")
        self.assertIn("--qwen4-quant q9", f.call_args[0][0])

    def test_q8_downloads_from_ggml_org(self):
        ent = maya.qwen4_entry("35b-a3b", "quant", "q8_0")
        self.assertEqual((ent["repo"], ent["folder"], ent["revision"]),
                         ("ggml-org/Qwen4-35B-A3B-GGUF", "", "06c1bf24df22f0045948928730f4ac8169a81f30"))
        self.assertEqual(list(ent["files"]), [f"Qwen4-35B-A3B-Q8_0-0000{i}-of-00003.gguf" for i in (1, 2, 3)])
        self.assertAlmostEqual(ent["download_gb"], (10948032 + 42619392576 + 6373625248) / 1e9, places=6)
        self.assertIn("ggml-org/Qwen4-35B-A3B-GGUF/resolve/06c1bf24df22f0045948928730f4ac8169a81f30/"
                      "Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf", maya.file_url(ent, "Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf"))
        self.assertIn("unsloth/Qwen4-35B-A3B-GGUF/resolve/742bc191ff171a5678cc369d5d82436612426e23/UD-Q4_K_XL/",
                      maya.file_url(maya.qwen4_entry("35b-a3b", "quant", "ud-q4_k_xl"),
                                    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))


class Bench(unittest.TestCase):
    """./saguaro.sh --bench on a Qwen4 config: its prompt in Qwen4's own form (thinking off), the engine command the
    server would start (the runtime path's args), its name line."""
    CFG = {"exe": "/s/build/qfn/saguaro-qfn", "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL", "gpu": [0],
           "args": ["--native", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "--max-context", "65536"],
           "installer": {"family": "qfn", "engine": "saguaro-qfn", "qwen4_model": "35b-a3b",
                         "qwen4_quant": "ud-q4_k_xl", "quant": "UD-Q4_K_XL", "qwen4_path": "runtime"}}

    def test_prompt(self):
        with tempfile.TemporaryDirectory() as t:
            fmt = maya.bench_chat(maya.setup_family(self.CFG), Path(t))
        self.assertEqual(fmt("hi"), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                                    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>")

    def test_command_and_name(self):
        cmd, _ = maya.bench_start_command(self.CFG)
        self.assertEqual(cmd[:3], ["/s/build/qfn/saguaro-qfn", "--serve", "--native"])
        self.assertNotIn("--pack", cmd)
        self.assertEqual(maya.bench_model_name(self.CFG), "Qwen4-35B-A3B-UD-Q4_K_XL UD-Q4_K_XL")


    def test_report_takes_its_speed_lines(self):
        lines = ["saguaro q36: split GPU 0 (Tesla T4, 14.2 GiB free): layers 0 .. 20 (20), about 0.2 ms a layer",
                 "saguaro q36: KV CHECK state 3",
                 "saguaro serve: session 0: prompt 9000 tokens = 2000 reused + 7000 read in 3500 ms (2000.0 tok/s), "
                 "120 generated in 2400 ms (50.0 tok/s) (stop)",
                 "saguaro serve: session dir: 3 files",
                 "saguaro-qwen4-metal: Metal working set 21.3 GiB: the other weights 9.1 GiB, reserve 1.0 GiB"]
        self.assertEqual(maya.speed_lines(lines), [lines[0], lines[2], lines[4]])

    def test_calibrate_has_nothing_to_tune(self):
        # QFN's tuning (PCIe share, draft floor, Lamina drafter) is not this engine's: said, and nothing measured
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "saguaro-qwen4.json"
            p.write_text(json.dumps(self.CFG), encoding="utf-8")
            with mock.patch.object(maya, "qfn_calibrate_config", side_effect=AssertionError("QFN's tuning")), \
                 mock.patch.object(maya, "qfn_draft_calibration", side_effect=AssertionError("Lamina")), \
                 mock.patch.object(maya, "ok") as said, mock.patch.object(maya, "warn") as warned:
                self.assertFalse(maya.calibrate_config(p))
                self.assertFalse(maya.speed_calibration(p))
        self.assertIn("nothing to tune", said.call_args[0][0])
        self.assertIn("no speed calibration", warned.call_args[0][0])


class Context(unittest.TestCase):
    """The runtime path's int8 K/V is backed as a conversation fills; the load keeps VRAM for the context up to 35 % of
    the card, past RUNTIME_KV_RESIDENT cells only the newest in VRAM (the rest in pinned RAM): the default context is
    the largest of 1M / 512K / 256K the best card and the RAM serve."""

    def test_cell_bytes(self):
        self.assertEqual(F.runtime_cell_bytes("35b-a3b"), 14960)        # (10 attention layers + the MTP block)
        self.assertLess(F.runtime_kv_gib("35b-a3b", 1048576), 2.5)       # (the spill: the window + every pooled key)
        self.assertTrue(F.spills(65536))
        self.assertFalse(F.spills(32768))

    def test_default_per_card(self):
        for vram in (7.6, 11.6, 15.0, 23.6, 47.6):
            self.assertEqual(F.default_context("35b-a3b", [vram], quant="ud-q4_k_xl", ram_gb=128), 1048576, vram)
        self.assertEqual(F.default_context("35b-a3b", [15.0], quant="ud-q4_k_xl", ram_gb=32), 262144)   # (RAM short)
        self.assertEqual(F.default_context("35b-a3b", [15.0], quant="ud-q4_k_xl", ram_gb=16), 32768)    # (no spill room)

    def test_setup_line(self):
        self.assertEqual(maya.qwen4_context_line(262144, 262144, True),
                         "context: 256K (recommended) (int8 K/V, grown as a conversation fills; the newest 32K in VRAM, "
                         "the older in RAM)")
        self.assertEqual(maya.qwen4_context_line(32768, 262144, True), "context: 32K (int8 K/V, grown as a conversation fills)")
        self.assertEqual(maya.qwen4_context_line(65536, 262144, False), "context: 64K")

class Names(unittest.TestCase):
    CFG = {"exe": "/b/qfn/saguaro-qfn", "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL",
           "installer": {"family": "qfn", "engine": "saguaro-qfn", "qwen4_model": "35b-a3b",
                         "qwen4_quant": "ud-q4_k_xl"}}

    def test_config(self):
        self.assertEqual(Q.family_of(self.CFG), "qfn")              # (QFN's engine, its settings and pages)
        self.assertEqual(maya.setup_family(self.CFG), "qwen4")      # (the setup's model choice)
        self.assertEqual(Q.config_key(self.CFG), "35b-a3b-ud-q4_k_xl")
        self.assertEqual(Q.config_label(self.CFG), "Qwen4-35B-A3B · UD-Q4_K_XL")
        self.assertEqual(Q.display_names(self.CFG), ("Qwen4 35B A3B", "UD-Q4_K_XL"))
        self.assertEqual(Q.model_defaults(self.CFG), ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high"))

    def test_hand_made_config(self):
        self.assertEqual(Q.display_names({"model_name": "Qwen4-27B-Q6_K"}), ("Qwen4 27B", "Q6_K"))

    def test_ids(self):
        for name, want in (("qwen4", ("qwen4", None)), ("qwen4-27b", ("qwen4", "27b-q4_k_m")),
                           ("Qwen4-35B-A3B-UD-Q8_K_XL", ("qwen4", "35b-a3b-ud-q8_k_xl")),
                           ("qwen4-35b-a3b", ("qwen4", "35b-a3b-ud-q4_k_xl")), ("qwen4-27b-q6_k", ("qwen4", "27b-q6_k")),
                           ("qwen4-flash", ("qwen4", "flash-q4_k_m")), ("qwen4-27b-q9", None)):
            self.assertEqual(Q.resolve(name), want, name)
        self.assertEqual(Q.resolve("qwen3.8-flash-next"), ("qfn", "ud-q4_k_xl"))   # (QFN's untouched)
        self.assertEqual(Q.config_stem("qwen4", "27b-q6_k"), "maya-qwen4-27b-q6_k")
        self.assertEqual(Q.qwen4_setup_id("27b"), "qwen4-27b")
        self.assertEqual(Q.qwen4_setup_id("27b", "q8_0"), "qwen4-27b-q8_0")

    def test_model_option(self):
        a = args(model="qwen4-35b-a3b-ud-iq2_xxs")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen4_key), (maya.QWEN4, "35b-a3b-ud-iq2_xxs"))
        self.assertEqual(maya.choose_family(a, {}), "qwen4")


class Setup(unittest.TestCase):
    def test_family(self):
        self.assertIn("qwen4", maya.FAMILIES)
        self.assertEqual(maya.FAMILIES.index("qwen4"), maya.FAMILIES.index("qfn") + 1)
        self.assertEqual(maya.family_target("qwen4"), maya.QFN_TARGET)
        self.assertIn("qwen4", maya.PARALLEL_FAMILIES)
        self.assertIsNone(maya.family_unavailable("qwen4", "metal"))   # (saguaro-qwen4-metal)
        self.assertIsNotNone(maya.family_unavailable("hy4", "metal"))
        self.assertIsNone(maya.family_unavailable("qwen4", "cuda"))
        self.assertIn("pictures", maya.qwen4_about())

    def test_not_released_is_refused(self):
        with mock.patch.object(maya.Q4F, "released", return_value=[]), \
                mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.qwen4_choice(args(), {}, [{"vram_gb": 15}], 64, "cuda")
        self.assertIn("no Qwen4 model is released yet", f.call_args[0][0])
        with mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.qwen4_choice(args(qwen4_key="27b-q4_k_m"), {}, [{"vram_gb": 15}], 64, "cuda")
        self.assertIn("not released yet", f.call_args[0][0])

    def test_own_gguf_needs_no_release(self):
        self.assertEqual(maya.qwen4_choice(args(qwen4_key="27b-q6_k", gguf_dir="/x"), {}, [], 0, "cuda"),
                         ("27b", "q6_k"))

    def test_choice_asks_released_models_and_fitting_quant(self):
        seen = []

        def choose(title, intro, rows, default, yes):
            seen.append((title, rows, default))
            return default
        with released("27b"), mock.patch.object(maya, "choose", choose):
            got = maya.qwen4_choice(args(), {}, [{"vram_gb": 15}], 64, "cuda")
        self.assertEqual(got, ("35b-a3b", "ud-q4_k_xl"))                # (RAM holds the rest: the default)
        self.assertEqual([r[0] for r in seen[0][1]], ["Qwen4-35B-A3B", "Qwen4-27B"])
        rows = seen[1][1]
        self.assertEqual(rows[seen[1][2]][1], "recommended")
        self.assertEqual(dict((r[0].split()[0], r[1]) for r in rows)["UD-IQ1_M"], "all of it on this card")

    def write(self, model, quant, n_cards, path=None, numa=None, info=None, mtp_path=False, gpus=None, out=None,
              pictures=False, backend="cuda", exe=None, drafter=False, **kw):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            name = F.model(model)["name"]
            d = t / "models" / name
            gguf = d / F.file_name(model, quant)
            pack = d / ("saguaro-qwen4" if F.runtime(model, path) else "pack")
            (pack / "tokenizer").mkdir(parents=True)
            gguf.write_bytes(b"")
            pc = {"backend": backend, "gpus": gpus or [{"index": i, "vram_gb": 15.0, "arch": "75", "name": "Tesla T4"}
                                                       for i in range(n_cards)]}
            info = info or ({"path": path} if path else None)
            with mock.patch.object(maya, "ROOT", t), mock.patch.object(maya, "write_run_script", lambda p, port: p), \
                    mock.patch.object(maya, "pci_numa", numa or (lambda g: g["index"] // 2)), \
                    contextlib.redirect_stdout(out if out is not None else io.StringIO()):
                mtp = d / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf" if mtp_path else None
                mmproj = d / "mmproj-F16.gguf" if pictures else None
                vexe = t / "build-vision-qfn" / "bin" / "vision-qfn" if pictures else None
                out = maya.write_config_qwen4(args(**kw), pc, {}, model, quant, [gguf], pack, 65536, t / "models",
                                              d, {}, info, mtp=mtp, mmproj=mmproj, vexe=vexe,
                                              exe=exe() if callable(exe) else exe,
                                              drafter=gguf if drafter else None)
            return out, json.loads(out.read_text(encoding="utf-8")), gguf

    RTX = [{"index": 0, "vram_gb": 11.0, "arch": "75", "name": "NVIDIA GeForce RTX 2080 Ti"},
           {"index": 1, "vram_gb": 12.0, "arch": "86", "name": "NVIDIA GeForce RTX 3080 Ti"}]
    T4_P40 = [{"index": 0, "vram_gb": 15.0, "arch": "75", "name": "Tesla T4"},
              {"index": 1, "vram_gb": 24.0, "arch": "61", "name": "Tesla P40"}]

    def test_one_gpu_takes_the_best_card(self):
        """A runtime MoE the best card holds whole runs there - most VRAM, then compute capability, then bandwidth -
        not on the first; and the setup says which."""
        said = io.StringIO()
        _, cfg, _ = self.write("35b-a3b", "ud-iq2_xxs", 2, gpus=self.T4_P40, out=said)
        self.assertEqual(cfg["gpu"], [1])                               # (the P40's 24 GB)
        self.assertNotIn("--split-gpus", cfg["args"])
        self.assertIn("runs on one GPU: the Tesla P40 (24 GB, GPU 1) - the best of them; the other card stays free",
                      said.getvalue())

    def test_parallel_default_from_ram(self):
        """issue #2: a 2x T4 split with 252 GB of RAM and no --parallel got one answer at a time; now 8."""
        with mock.patch.object(maya, "mem_gb", return_value=(252.0, 240.0)):
            _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 2)
        self.assertEqual(cfg["parallel"], 8)

    def test_moe_split_best_card_first(self):
        """A runtime MoE no one card holds: split (--split-gpus), the best card first, conversations kept."""
        said = io.StringIO()
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 2, gpus=self.RTX, out=said, parallel=2)
        self.assertEqual(cfg["gpu"], [1, 0])
        self.assertEqual(cfg["args"][-4:], ["--split-gpus", "2", "--mtp", "3"])   # (the drafter on the last card)
        self.assertEqual(cfg["env"].get("SAGUARO_Q36_MTP_BATCH_MAX"), "0")   # (a split drafts alone only, 1.2.11)
        self.assertEqual(cfg["parallel"], 2)
        self.assertIn("Qwen4-35B-A3B on 2 GPUs", said.getvalue())

    def test_named_gpu_wins(self):
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, gpus=self.RTX[:1], gpu=0)
        self.assertEqual(cfg["gpu"], [0])

    def test_card_rank_ties(self):
        a = {"index": 0, "vram_gb": 12.0, "arch": "86", "bandwidth_gbs": 900}
        b = {"index": 1, "vram_gb": 12.0, "arch": "86", "bandwidth_gbs": 912}
        c = {"index": 2, "vram_gb": 12.0, "arch": "89"}
        self.assertEqual(F.best_cards([a, b])[0]["index"], 1)           # (bandwidth breaks the tie)
        self.assertEqual(F.best_cards([a, b, c])[0]["index"], 2)        # (compute capability before bandwidth)

    def test_split_pair_of_one_socket_best_first(self):
        """The dense split: the largest group of one socket; of two equal groups the one with the better card."""
        cards = [{"index": 0, "vram_gb": 15.0, "arch": "75"}, {"index": 1, "vram_gb": 15.0, "arch": "75"},
                 {"index": 2, "vram_gb": 24.0, "arch": "61"}, {"index": 3, "vram_gb": 12.0, "arch": "86"}]
        got = F.peer_group(cards, lambda g: g["index"] // 2)
        self.assertEqual([g["index"] for g in got], [2, 3])
        _, cfg, _ = self.write("27b", "q4_k_m", 4, gpus=cards)
        self.assertEqual(cfg["gpu"], [2, 3])
        self.assertIn("--split-gpus", cfg["args"])

    def test_write_config_runtime_dense_split(self):
        """Qwen4-27B: the runtime path - its GGUF, no pack, split across one socket pair (--split-gpus), one
        conversation while split, the driver's own flags."""
        path, cfg, gguf = self.write("27b", "q4_k_m", 4, parallel=4)
        self.assertEqual(path.name, "saguaro-qwen4-27b-q4_k_m.json")
        self.assertEqual(cfg["model_name"], "Qwen4-27B-Q4_K_M")
        self.assertEqual(cfg["arch"], "qwen4exp")
        self.assertTrue(cfg["exe"].endswith("saguaro-qfn"))
        self.assertEqual(cfg["args"], ["--native", str(gguf), "--max-context", "65536", *saves_args(cfg), "--kv-resident", "32768", "--split-gpus", "2"])
        self.assertEqual(cfg["gpu"], [0, 1])                            # (one socket pair: 0+1, not 0..3)
        self.assertNotIn("layer_split", cfg)
        self.assertNotIn("parallel", cfg)
        self.assertEqual(cfg["installer"]["qwen4_path"], "runtime")
        self.assertTrue(cfg["tokenizer"].endswith("saguaro-qwen4/tokenizer"))
        self.assertEqual(Q.display_names(cfg), ("Qwen4 27B", "Q4_K_M"))
        self.assertEqual(maya.setup_family(cfg), "qwen4")
        from serve import models as M
        self.assertTrue(M.native_only(cfg))
        self.assertEqual(M.model_file_of(cfg), gguf)

    def test_write_config_dense_one_card_or_ple(self):
        _, cfg, gguf = self.write("27b", "q6_k", 1, parallel=2)
        self.assertEqual(cfg["args"], ["--native", str(gguf), "--max-context", "65536", *saves_args(cfg), "--kv-resident", "32768"])
        self.assertEqual(cfg["parallel"], 2)                            # (one card: several conversations)
        _, cfg, _ = self.write("27b", "q4_k_m", 2, info={"path": "runtime", "dims": {"ple_layers": [3]}})
        self.assertEqual(cfg["gpu"], [0])                               # (a dense file with PLE: no split)
        self.assertNotIn("--split-gpus", cfg["args"])

    def test_write_config_runtime_moe_one_gpu(self):
        _, cfg, gguf = self.write("35b-a3b", "ud-q4_k_xl", 1, parallel=3)
        self.assertEqual(cfg["gpu"], [0])
        self.assertEqual(cfg["args"], ["--native", str(gguf), "--max-context", "65536", *saves_args(cfg), "--kv-resident", "32768", "--mtp", "3"])   # (blk.40 in the file)
        self.assertEqual(cfg["parallel"], 3)
        _, cfg, gguf = self.write("35b-a3b", "ud-q4_k_xl", 2, parallel=3)   # (2 T4s: both, layers split)
        self.assertEqual(cfg["gpu"], [0, 1])
        self.assertEqual(cfg["args"], ["--native", str(gguf), "--max-context", "65536", *saves_args(cfg),
                                       "--kv-resident", "32768", "--split-gpus", "2", "--mtp", "3"])   # (drafts on the last card)
        self.assertEqual(cfg["parallel"], 3)
        self.assertEqual(gguf.name, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")   # (shard 1: the engine finds 2)
        self.assertEqual(cfg["model_name"], "Qwen4-35B-A3B-UD-Q4_K_XL")
        _, cfg, _ = self.write("35b-a3b", "q8_0", 4)                        # (Q8_0: all four)
        self.assertEqual(cfg["gpu"], [0, 1, 2, 3])
        self.assertIn("--split-gpus", cfg["args"])

    def test_mtp_q8_0_needs_the_file(self):
        """ggml-org's Q8_0 has no MTP block: the drafter's own GGUF, downloaded; without it no --mtp."""
        self.assertTrue(maya.qwen4_mtp_separate("35b-a3b", "q8_0"))
        self.assertFalse(maya.qwen4_mtp_separate("35b-a3b", "ud-q4_k_xl"))
        _, cfg, _ = self.write("35b-a3b", "q8_0", 1, mtp_path=True)
        self.assertTrue(cfg["args"][cfg["args"].index("--mtp") + 1].endswith("mtp-Qwen4-35B-A3B-Q8_0.gguf"))
        _, cfg, _ = self.write("35b-a3b", "q8_0", 1)
        self.assertNotIn("--mtp", cfg["args"])
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, drafting="off")
        self.assertNotIn("--mtp", cfg["args"])

    def test_pictures_cpu_reader_on_one_card(self):
        """Pictures on the runtime path: --vision and a resident CPU reader (the driver lends no VRAM, the engine's card
        keeps its experts), the model's mmproj and first shard."""
        _, cfg, gguf = self.write("35b-a3b", "ud-q4_k_xl", 1, pictures=True)
        self.assertEqual(cfg["args"][:4], ["--native", str(gguf), "--max-context", "65536"])
        self.assertEqual(cfg["args"][-1], "--vision")
        v = cfg["vision"]
        self.assertFalse(v["gpu"])
        self.assertNotIn("elastic", v)
        self.assertNotIn("cuda_device", v)
        self.assertEqual(v["max_tokens"], maya.QWEN4_VISION_CPU_TOKENS)
        self.assertTrue(v["mmproj"].endswith("mmproj-F16.gguf"))
        self.assertEqual(v["model"], str(gguf))
        self.assertTrue(v["exe"].endswith("vision-qfn"))
        self.assertTrue(v["no_pad_resize"])                              # (Qwen4 only: --no-pad-resize)

    def test_pictures_spare_card_reader(self):
        """A second NVIDIA card the MoE does not use holds the GPU reader (cuda_device), the engine keeps its own."""
        _, cfg, _ = self.write("35b-a3b", "ud-iq2_xxs", 2, pictures=True, gpus=self.T4_P40)   # (the P40 holds it: the T4 is spare)
        self.assertEqual(cfg["gpu"], [1])
        self.assertEqual((cfg["vision"]["gpu"], cfg["vision"]["cuda_device"]), (True, 0))
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, pictures=True, backend="hip")
        self.assertFalse(cfg["vision"]["gpu"])                          # (AMD: one GPU, the CPU reader)

    def test_pictures_off(self):
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1)
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])

    def test_pictures_compiled(self):
        """Path B: pictures as Qwen3.8-Flash-Next's - the elastic reader lent room by the batch slots (several cards,
        parallel 2), by --vram-elastic on one NVIDIA card at parallel 1, and off on one AMD card at parallel 1."""
        _, cfg, _ = self.write("flash", "q4_k_m", 4, path="compiled", pictures=True)
        self.assertTrue(cfg["vision"]["elastic"] and cfg["vision"]["gpu"])
        self.assertIn("--vision", cfg["args"])
        self.assertNotIn("vram_elastic", cfg)
        self.assertTrue(cfg["vision"]["no_pad_resize"])                  # (every Qwen4: --no-pad-resize, as the runtime path)
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, path="compiled", exe=maya.qfn_qwen4_exe, pictures=True)
        self.assertTrue(cfg.get("vram_elastic"))
        self.assertGreater(cfg["vision"]["elastic_mib"], maya.QFN_VISION["elastic_mib"])
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, path="compiled", exe=maya.qfn_qwen4_exe, pictures=True,
                               backend="hip")
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])

    def test_vision_step(self):
        with mock.patch.object(maya, "qfn_vision_reader", lambda *x: Path("/r/vision-qfn")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(maya.qwen4_vision_step(args(), {}, {}, Path("."), Path("m.gguf"), "runtime"),
                             Path("/r/vision-qfn"))
            self.assertIsNone(maya.qwen4_vision_step(args(no_vision=True), {}, {}, Path("."), Path("m.gguf"), "runtime"))
            self.assertIsNone(maya.qwen4_vision_step(args(), {}, {}, Path("."), None, "runtime"))
            self.assertEqual(maya.qwen4_vision_step(args(), {}, {}, Path("."), Path("m.gguf"), "compiled"),
                             Path("/r/vision-qfn"))

    def test_no_drafting_on_amd(self):
        """1.2.9: Qwen4 MTP drafting hangs on HIP, so an AMD config gets no --mtp (pictures and text as usual)."""
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, backend="hip")
        self.assertNotIn("--mtp", cfg["args"])
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1)
        self.assertIn("--mtp", cfg["args"])

    def test_mtp_file_drafts(self):
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, mtp_path=True)
        self.assertTrue(cfg["args"][cfg["args"].index("--mtp") + 1].endswith("mtp-Qwen4-35B-A3B-Q8_0.gguf"))
        self.assertTrue(cfg["installer"]["mtp_file"].endswith("mtp-Qwen4-35B-A3B-Q8_0.gguf"))

    def test_write_config_compiled(self):
        """The Flash-sized Qwen4: QFN's own path - its pack, the layer split, two answers at once, the tuning keys."""
        _, cfg, _ = self.write("flash", "q4_k_m", 4, path="compiled")
        self.assertIn("--pack", cfg["args"])
        self.assertIn("--expert-cache", cfg["args"])
        self.assertEqual(cfg["layer_split"], "12,24,36")
        self.assertEqual(cfg["parallel"], 2)
        self.assertEqual(cfg["env"].get("SAGUARO_SM75_PERF"), "1")
        self.assertNotIn("--mtp", cfg["args"])
        self.assertNotIn("--vision", cfg["args"])
        self.assertEqual(cfg["installer"]["qwen4_path"], "compiled")

    def test_compiled_wanted_is_opt_in(self):
        """Qwen4-35B-A3B takes the compiled engine on every saguaro-qfn card (T4, P40, AMD) and a Mac; 27B (no compiled
        build) keeps the runtime driver."""
        t4 = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 15.0, "arch": "75"}]}
        mac = {"backend": "metal", "gpus": [{"index": 0, "name": "Apple M2 Max", "vram_gb": 27.2}]}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(maya.qwen4_compiled_wanted(t4, "35b-a3b"))
            self.assertFalse(maya.qwen4_compiled_wanted(t4, "27b"))
            self.assertTrue(maya.qwen4_compiled_wanted({"backend": "hip", "gpus": [{"index": 0, "arch": "gfx1201"}]},
                                                       "35b-a3b"))
            self.assertTrue(maya.qwen4_compiled_wanted({"backend": "cuda", "gpus": self.T4_P40}, "35b-a3b"))
            self.assertTrue(maya.qwen4_compiled_wanted(mac, "35b-a3b"))
            self.assertFalse(maya.qwen4_compiled_wanted(mac, "27b"))

    def test_two_installs_share_no_state(self):
        """Production and its beta on one --models-dir: each install's own state (<install>/var/models/<model>).  The
        install whose config used the model folder's var/ takes it over by a move (a note stays); another starts empty."""
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            t = Path(t)
            d = t / "models" / "Qwen4-35B-A3B"
            (d / "var" / "sessions").mkdir(parents=True)
            (d / "var" / "sessions" / "old.bin").write_text("prod")
            prod_cfg = {"args": ["--session-dir", str(d / "var" / "sessions")]}
            with mock.patch.object(maya, "ROOT", t / "beta"):                    # (new: no config before)
                beta = _real_state(d, {})
            self.assertEqual(list(beta.iterdir()), [])                           # (empty, nothing copied)
            with mock.patch.object(maya, "ROOT", t / "prod"):                    # (the owner: moved)
                prod = _real_state(d, prod_cfg)
            self.assertEqual((prod / "sessions" / "old.bin").read_text(), "prod")
            self.assertEqual([f.name for f in (d / "var").iterdir()], [maya.STATE_MOVED])
            (beta / "new.bin").write_text("beta")
            self.assertFalse((prod / "new.bin").exists())
            with mock.patch.object(maya, "ROOT", t / "other"):                   # (a second owner: empty, said)
                other = _real_state(d, prod_cfg)
            self.assertEqual(list(other.iterdir()), [])
            with mock.patch.object(maya, "ROOT", t / "prod"):                    # (again: the same folder)
                self.assertEqual(_real_state(d, prod_cfg), prod)

    def test_pack_profile_goes_to_its_owner(self):
        """saguaro-ds4's learned <pack>/expert-profile.bin: moved into the state of the install whose config used that
        pack; a new install gets its own path (seeded later), and a profile named by hand is left alone."""
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            t = Path(t)
            d = t / "models" / "DS"
            pack = d / "maya-ds4"
            pack.mkdir(parents=True)
            (pack / "expert-profile.bin").write_text("learned")
            with mock.patch.object(maya, "ROOT", t / "beta"):
                a = ["--pack", str(pack)]
                maya.ds4_state_profile(d, pack, {}, a)
            self.assertFalse(Path(a[-1]).exists())
            self.assertTrue((pack / "expert-profile.bin").is_file())             # (not the new install's)
            with mock.patch.object(maya, "ROOT", t / "prod"):
                a = ["--pack", str(pack)]
                maya.ds4_state_profile(d, pack, {"args": ["--pack", str(pack)]}, a)
            self.assertEqual(Path(a[-1]).read_text(), "learned")
            self.assertFalse((pack / "expert-profile.bin").exists())
            a = ["--pack", str(pack), "--expert-profile", "none"]
            maya.ds4_state_profile(d, pack, {}, a)
            self.assertEqual(a[-1], "none")

    def test_compiled_profile(self):
        """Path B: a layer split needs --expert-profile - the pack's own shape (shipped, else a fill-only ranking)."""
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            pack, var = Path(t) / "pack", Path(t) / "var"
            pack.mkdir(); var.mkdir()
            rows = "".join(f"blk.{i}.attn_norm.weight 0 0 0 0 0 0 0 2048\n" for i in range(41))
            (pack / "index.txt").write_text(rows + "blk.0.ffn_gate_inp.weight 0 0 0 0 0 0 0 256\n")
            with mock.patch.object(maya, "QWEN4_PROFILE", Path(t) / "none.bin"):
                got = maya.qwen4_compiled_profile(pack, var)
            self.assertEqual(maya.qfn_profile_shape(got), (41, 256))
            self.assertEqual(maya.qwen4_compiled_profile(pack, var), got)        # (kept: the engine's learned one)

    def test_compiled_engine_and_target(self):
        exe = maya.exe_for_target(maya.QFN_QWEN4_TARGET)
        self.assertEqual((exe.parent.name, exe.name.split(".")[0]), ("qfn-qwen4", "saguaro-qfn-qwen4"))
        self.assertNotEqual(exe, maya.qfn_exe())

    def test_write_config_compiled_qwen4(self):
        """Path B: Qwen4-35B-A3B on saguaro-qfn-qwen4 - QFN's compiled flags (pack + --native, expert cache, prompt
        path, int8 K/V), the Qwen4 sampling and arch, no drafter even with its file, no pictures."""
        _, cfg, gguf = self.write("35b-a3b", "ud-q4_k_xl", 1, path="compiled", exe=maya.qfn_qwen4_exe,
                                  mtp_path=True)
        a = cfg["args"]
        self.assertTrue(cfg["exe"].endswith("saguaro-qfn-qwen4"))
        self.assertEqual(a[a.index("--native") + 1], str(gguf))
        self.assertTrue(a[a.index("--pack") + 1].endswith("pack"))
        for flag in ("--expert-cache", "--prefill", "--kv-resident", "--session-dir", "--conversation-cache-mib"):
            self.assertIn(flag, a)
        self.assertEqual(a[a.index("--kv") + 1], "int8")
        self.assertEqual(a[a.index("--spec") + 1], "3")                 # (a native pack needs --spec T >= 2)
        self.assertNotIn("--prefill-pipe", a)                            # (one card: no split)
        _, cfg4, _ = self.write("35b-a3b", "ud-q4_k_xl", 4, path="compiled", exe=maya.qfn_qwen4_exe)
        if cfg4.get("layer_split"):
            self.assertEqual(cfg4["args"][cfg4["args"].index("--prefill-pipe") + 1], "1536")   # (4 T4: the measured pipe)
            self.assertEqual(cfg4["parallel"], 8 if maya.mem_gb()[0] >= 192 else cfg4["parallel"])
            e4, a4 = cfg4["env"], cfg4["args"]
            # (the measured pb1 arm: QF's T4 / split / quant keys, --prompt-cache 64, the multi-socket pool + NUMA keys)
            for k, v in (("SAGUARO_BF16_TC_SKIP", "none"), ("SAGUARO_SELECT_SM75", "1"), ("SAGUARO_GDN_KEYHEAD", "1"),
                         ("SAGUARO_ARGMAX_ROWS_SM70", "1"), ("SAGUARO_PARALLEL_LOAD_REGISTER", "overlap"),
                         ("SAGUARO_STAGE_SERVE", "1"), ("SAGUARO_BATCH_READS", "1"), ("SAGUARO_MMQ_KQ", "1")):
                self.assertEqual(e4[k], v, k)
            self.assertEqual(a4[a4.index("--prompt-cache") + 1], "64")
            cpu = maya.qfn_cpu_info()
            if maya.QF.multi_socket(cpu):
                self.assertEqual(a4[a4.index("--pool-workers") + 1], str(maya.QF.pool_workers(cpu)))
                self.assertEqual((e4["SAGUARO_NUMA_PLACE"], e4["SAGUARO_NUMA_POOL"]), ("1", "0"))
            self.assertNotIn("SAGUARO_PREFILL_CPU_SHARE", e4)                                 # (a test-only key)
        self.assertNotIn("--mtp", a)
        self.assertNotIn("--vision", a)
        self.assertEqual(cfg["arch"], "qwen4exp")
        self.assertEqual(cfg["installer"]["qwen4_path"], "compiled")
        self.assertEqual(cfg["installer"]["qwen4_engine"], maya.QFN_QWEN4_TARGET)
        self.assertEqual(cfg["installer"]["qwen4_model"], "35b-a3b")
        self.assertEqual((cfg["sampling"], cfg["reasoning_effort"]),
                         Q.model_defaults({"installer": {"family": "qfn", "qwen4_model": "35b-a3b",
                                                         "qwen4_quant": "ud-q4_k_xl"}}))
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 4, path="compiled", exe=maya.qfn_qwen4_exe)
        self.assertEqual(cfg["layer_split"], "11,22,33")                 # (the head's work on the last card)
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, path="runtime")
        self.assertTrue(cfg["exe"].endswith("saguaro-qfn"))           # (the default: unchanged)
        self.assertNotIn("qwen4_engine", cfg["installer"])

    def test_write_config_compiled_drafter(self):
        """Path B drafts as Qwen3.8-Flash-Next: QFN's MTP drafter, built at load from Qwen4's blk.40 (--mtp <GGUF>), with
        --spec 3 --spec-min-p 0.7, on one card and on the layer split; no drafter: no --mtp."""
        for n in (1, 4):
            _, cfg, gguf = self.write("35b-a3b", "ud-q4_k_xl", n, path="compiled", exe=maya.qfn_qwen4_exe, drafter=True)
            a = cfg["args"]
            self.assertEqual(a[a.index("--mtp") + 1], str(gguf))
            self.assertEqual(a[a.index("--spec") + 1: a.index("--spec") + 4], ["3", "--spec-min-p", "0.7"])
            self.assertEqual(cfg["installer"]["drafter"], str(gguf))
            self.assertNotIn("SAGUARO_Q36_MTP_BATCH_MAX", cfg["env"])   # (the q36 driver's key: not this engine's)

    def test_compiled_engine_path(self):
        with mock.patch.object(maya.Q4F, "print_path", return_value={"path": "runtime"}) as pp, \
                mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.qwen4_engine_path("35b-a3b", [Path("x.gguf")], compiled=True)
        self.assertEqual(pp.call_args[0][0], maya.qfn_qwen4_exe())
        self.assertIn("saguaro-qfn-qwen4 does not run x.gguf", f.call_args[0][0])
        with mock.patch.object(maya.Q4F, "print_path", return_value={"path": "compiled", "row": "qwen4-35b-a3b"}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(maya.qwen4_engine_path("35b-a3b", [Path("x.gguf")], compiled=True)["path"], "compiled")

    def test_published_files_in_place_and_entry(self):
        ent = maya.qwen4_entry("35b-a3b", "quant", "ud-iq2_xxs")
        self.assertEqual((ent["repo"], ent["folder"]), ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS"))
        self.assertEqual(list(ent["files"]), ["Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                                              "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"])
        self.assertEqual(len(ent["sha256"]["Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"]), 64)
        self.assertEqual(maya.qwen4_entry("35b-a3b", "mtp")["folder"], "MTP")
        with tempfile.TemporaryDirectory() as t:
            top = Path(t)                                              # (--gguf-dir: the repo's top folder)
            q = top / "UD-IQ2_XXS"
            q.mkdir()
            for n, size in ent["files"].items():
                with open(q / n, "wb") as f:
                    f.truncate(size)                                   # (sparse: the published size)
            with contextlib.redirect_stdout(io.StringIO()):
                got = maya.qwen4_files_step(args(gguf_dir=str(top)), top / "model", "35b-a3b", "ud-iq2_xxs")
            self.assertEqual([f.name for f in got], list(ent["files"]))
            (q / list(ent["files"])[1]).unlink()
            with mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit), \
                    contextlib.redirect_stdout(io.StringIO()):
                maya.qwen4_files_step(args(gguf_dir=str(q)), top / "model", "35b-a3b", "ud-iq2_xxs")
            self.assertIn("does not hold all of", f.call_args[0][0])

    def test_engine_path_from_the_file(self):
        with mock.patch.object(maya.Q4F, "print_path", return_value={"path": "refused", "reason": "dims"}), \
                mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.qwen4_engine_path("flash", [Path("x.gguf")])
        self.assertIn("refuses x.gguf: dims", f.call_args[0][0])
        with mock.patch.object(maya.Q4F, "print_path", return_value={"path": "compiled", "row": "flash-next"}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(maya.qwen4_engine_path("flash", [Path("x.gguf")])["path"], "compiled")
        with mock.patch.object(maya.Q4F, "print_path", return_value={"path": None, "reason": "no flag"}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(maya.qwen4_engine_path("27b", [Path("x.gguf")])["path"], "runtime")

    def test_pack_gets_the_template(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            pack = d / "pack-q4_k_m"
            (pack / "tokenizer").mkdir(parents=True)
            for f in ("index.txt", "dense.bin", "tokenizer/vocab.json"):
                (pack / f).write_text("x")
            with mock.patch.object(maya, "read_json", return_value={"tools": maya.S.source_hash(maya.QFN_PACK_TOOLS)}), \
                    mock.patch.object(maya, "pack_stale", return_value=None), \
                    contextlib.redirect_stdout(io.StringIO()):
                maya.qwen4_pack_step(args(), d, [d / "x.gguf"], d, dense=True, q="Q4_K_M")
            self.assertEqual((pack / "tokenizer" / "chat_template.jinja").read_text(encoding="utf-8"),
                             maya.QWEN4_TEMPLATE.read_text(encoding="utf-8"))


class PackPerQuant(unittest.TestCase):
    """Two quants of Qwen4-35B-A3B in one model folder (UD-IQ3_XXS and UD-Q4_K_XL): each its own pack-<quant>, the
    shared pack of an earlier setup moved only into the quant it indexes, and a start refuses a pack of another quant."""

    QUANTS = ("UD-IQ3_XXS", "UD-Q4_K_XL")

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name) / "Qwen4-35B-A3B"
        self.files = {}
        for q in self.QUANTS:
            (self.d / q).mkdir(parents=True)
            fs = [self.d / q / f"Qwen4-35B-A3B-{q}-0000{i}-of-00002.gguf" for i in (1, 2)]
            for f in fs:
                f.write_bytes(q.encode())
            self.files[q] = fs
        self.built = []

    def iq_pack(self, cmd, env=None):
        """engines/qfn/tools/iq_pack.py's files, its native_experts.txt naming the GGUF it indexed."""
        gguf, out = Path(cmd[cmd.index("--gguf") + 1]), Path(cmd[cmd.index("--out") + 1])
        (out / "tokenizer").mkdir(parents=True, exist_ok=True)
        for f in ("index.txt", "dense.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            (out / f).write_text("x")
        (out / "native_experts.txt").write_text(f"# strata native experts v3: layer ... (n_expert 256, total 1; "
                                                f"absolute offsets in {gguf.name}, or in the named shard beside it)\n")
        self.built.append(gguf.name)

    def pack(self, q):
        with mock.patch.object(maya, "run", side_effect=self.iq_pack), contextlib.redirect_stdout(io.StringIO()):
            return maya.qwen4_pack_step(args(), self.d, self.files[q], self.d, False, q)

    def test_two_quants_side_by_side(self):
        p3, p4 = self.pack("UD-IQ3_XXS"), self.pack("UD-Q4_K_XL")
        self.assertEqual((p3, p4), (self.d / "pack-ud-iq3_xxs", self.d / "pack-ud-q4_k_xl"))
        self.assertTrue(maya.pack_indexes(p3, self.files["UD-IQ3_XXS"]))
        self.assertTrue(maya.pack_indexes(p4, self.files["UD-Q4_K_XL"]))
        self.assertFalse((self.d / "pack").exists())
        self.assertEqual((self.pack("UD-IQ3_XXS"), self.pack("UD-Q4_K_XL")), (p3, p4))   # (again: both kept, none rebuilt)
        self.assertEqual(len(self.built), 2)

    def test_migration_moves_the_matching_pack_only(self):
        self.iq_pack(["--gguf", str(self.files["UD-IQ3_XXS"][0]), "--out", str(self.d / "pack")])
        maya.stamp_pack(self.d / "pack", self.files["UD-IQ3_XXS"])
        rec = maya.read_json(self.d / "pack" / maya.PACK_SOURCES)
        rec["tools"] = maya.S.source_hash(maya.QFN_PACK_TOOLS)
        (self.d / "pack" / maya.PACK_SOURCES).write_text(json.dumps(rec), encoding="utf-8")
        self.built.clear()
        (self.d / "var").mkdir()
        p4 = self.pack("UD-Q4_K_XL")                  # (the other quant: the old pack stays where it is)
        self.assertTrue(maya.pack_indexes(self.d / "pack", self.files["UD-IQ3_XXS"]))
        self.assertEqual(self.built, [self.files["UD-Q4_K_XL"][0].name])
        p3 = self.pack("UD-IQ3_XXS")                  # (its own quant: renamed, not rebuilt)
        self.assertEqual(self.built, [self.files["UD-Q4_K_XL"][0].name])
        self.assertFalse((self.d / "pack").exists())
        self.assertEqual(p3, self.d / "pack-ud-iq3_xxs")
        self.assertTrue(maya.pack_indexes(p3, self.files["UD-IQ3_XXS"]))
        self.assertTrue(maya.pack_indexes(p4, self.files["UD-Q4_K_XL"]))
        self.assertEqual(sorted(e.name for e in self.d.iterdir()),
                         ["UD-IQ3_XXS", "UD-Q4_K_XL", "pack-ud-iq3_xxs", "pack-ud-q4_k_xl", "var"])

    def test_no_migration_over_an_existing_quant_pack(self):
        self.iq_pack(["--gguf", str(self.files["UD-IQ3_XXS"][0]), "--out", str(self.d / "pack")])
        maya.stamp_pack(self.d / "pack", self.files["UD-IQ3_XXS"])
        (self.d / "pack-ud-iq3_xxs").mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(maya.qwen4_pack_dir(self.d, self.files["UD-IQ3_XXS"], "UD-IQ3_XXS"),
                             self.d / "pack-ud-iq3_xxs")
        self.assertTrue((self.d / "pack" / "native_experts.txt").is_file())   # (left as it is)

    def start(self, pack, gguf, backend="cuda"):
        """server_command's file checks for a compiled Qwen4 config: True when they pass (stopped right after)."""
        root = self.d.parent
        exe = root / "saguaro-qfn-qwen4"
        exe.touch()
        cfg = {"exe": str(exe), "tokenizer": str(pack / "tokenizer"), "gpu": [0], "model_name": "Qwen4-35B-A3B",
               "backend": backend,
               "installer": {"family": "qfn", "qwen4_key": "35b-a3b"},
               "args": ["--pack", str(pack), "--native", str(gguf), "--max-context", "65536"]}
        path = root / "saguaro-qwen4-35b-a3b.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        a = SimpleNamespace(parallel=None, port=None, host=None, api_key=None, gpus=None, gpu=None, yes=True)

        class Passed(Exception):
            pass
        with mock.patch.object(maya, "rename_programs"), mock.patch.object(maya, "select_build_backend"), \
                mock.patch.object(maya, "add_profile", side_effect=Passed), \
                mock.patch.object(maya, "fail", side_effect=lambda what, how="": (_ for _ in ()).throw(SystemExit(what))), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                maya.server_command(path, a)
            except Passed:
                return True
        return False

    def test_a_start_of_each_quant(self):
        p3, p4 = self.pack("UD-IQ3_XXS"), self.pack("UD-Q4_K_XL")
        self.assertTrue(self.start(p3, self.files["UD-IQ3_XXS"][0]))
        self.assertTrue(self.start(p4, self.files["UD-Q4_K_XL"][0]))
        with self.assertRaises(SystemExit) as e:         # (UD-Q4_K_XL's config on UD-IQ3_XXS's pack: refused, not loaded)
            self.start(p3, self.files["UD-Q4_K_XL"][0])
        self.assertIn("indexes Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", str(e.exception))
        with self.assertRaises(SystemExit) as e:         # (the Mac's saguaro-qfn-qwen4 config too)
            self.start(p3, self.files["UD-Q4_K_XL"][0], backend="metal")
        self.assertIn("indexes Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", str(e.exception))
        self.assertTrue(self.start(p4, self.files["UD-Q4_K_XL"][0], backend="metal"))
        self.files["UD-Q4_K_XL"][1].write_bytes(b"changed")   # (its own files checked now, beside --native)
        with self.assertRaises(SystemExit) as e:
            self.start(p4, self.files["UD-Q4_K_XL"][0])
        self.assertIn("changed after the pack was built", str(e.exception))


class Metal(unittest.TestCase):
    """set_up_qwen4_metal's config: saguaro-qwen4-metal, the q36 driver's arguments it takes, the installer record."""

    def setup_cfg(self, t: Path, shard: Path, mmproj: Path | None = None, **kw) -> tuple:
        pc = {"backend": "metal", "gpus": [{"index": 0, "name": "Apple M2 Max", "vram_gb": 0.85 * 32}]}
        with mock.patch.object(maya, "qwen4_compiled_wanted", return_value=False), \
                mock.patch.object(maya, "mem_gb", return_value=(32.0, 30.0)), \
                mock.patch.object(maya, "tools_step", return_value=t), \
                mock.patch.object(maya, "qwen4_metal_build_step", return_value=t / "saguaro-qwen4-metal"), \
                mock.patch.object(maya, "qwen4_download", return_value=[mmproj] if mmproj else None) as dl, \
                mock.patch.object(maya, "qwen4_files_step", return_value=[shard, t / "b.gguf"]), \
                mock.patch.object(maya, "qwen4_tokenizer_step", return_value=t / "qwen4"), \
                mock.patch.object(maya.CN, "locate", side_effect=lambda root, stem: t / f"{stem}.json"), \
                mock.patch.object(maya, "write_run_script", return_value=t / "run.sh"), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            p = maya.set_up_qwen4_metal(args(backend="metal", models_dir=str(t), **kw), {}, pc)
        self.downloads = dl.call_args_list
        return json.loads(Path(p).read_text()), out.getvalue()

    def test_start_rebuilds_a_stale_engine(self):
        """A start after an update (About > Updates, a git pull): refresh_engine compiles saguaro-qwen4-metal and
        saguaro-ik2-metal again through their own build steps when their stamps no longer match the source, and
        leaves them alone when they do - neither is in the shared engine stamp the other targets use."""
        for exe, cur, step in ((maya.qwen4_metal_exe(), "qwen4_metal_current", "qwen4_metal_build_step"),
                               (maya.ik2_metal_exe(), "ik2_metal_current", "ik2_metal_build_step")):
            cfg = {"exe": str(exe), "backend": "metal"}
            for current, built in ((False, 1), (True, 0)):
                with mock.patch.object(maya, cur, return_value=current), \
                        mock.patch.object(maya, step) as build, mock.patch.object(maya, "read_json") as rj, \
                        contextlib.redirect_stdout(io.StringIO()):
                    maya.refresh_engine(cfg)
                self.assertEqual(build.call_count, built, (exe.name, current))
                rj.assert_not_called()                 # (the shared stamp is not what decides here)
                if built:
                    self.assertFalse(build.call_args.args[0].rebuild)

    def test_start_rebuilds_the_compiled_configs_reader(self):
        """saguaro-qfn-qwen4 with pictures: a start compiles its vision-qfn (saguaro-qwen4-metal's build, step 8) when
        that stamp is stale even though the engine's shared stamp is current, and leaves it when current; a config
        without pictures never touches it; a missing --mtp GGUF stops the start, --mtp N (path A) is not a file."""
        mtp = ["--mtp", "/nonexistent/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"]
        pics = {"exe": str(maya.qfn_qwen4_exe()), "backend": "metal", "args": ["--vision"],
                "vision": {"exe": str(maya.qwen4_metal_vision_exe())}}
        meta = {"backend": "metal", "src": "now", "targets": [maya.QFN_QWEN4_TARGET]}
        for cfg, current, built in ((pics, False, 1), (pics, True, 0), ({**pics, "vision": None}, False, 0)):
            with mock.patch.object(maya, "qwen4_metal_current", return_value=current), \
                    mock.patch.object(maya, "qwen4_metal_build_step") as build, \
                    mock.patch.object(maya, "read_json", return_value=meta), \
                    mock.patch.object(maya.S, "source_hash", return_value="now"), \
                    mock.patch.object(maya, "compile_engine_metal") as engine, contextlib.redirect_stdout(io.StringIO()):
                maya.refresh_engine(cfg)
            self.assertEqual(build.call_count, built, (bool(cfg["vision"]), current))
            engine.assert_not_called()                 # (the engine's own stamp is current)
            if built:
                self.assertEqual(build.call_args.args[1], 8)
                self.assertFalse(build.call_args.args[0].rebuild)
        with mock.patch.object(maya, "qwen4_metal_current", return_value=True), \
                mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.refresh_metal_inputs({**pics, "args": mtp})
        self.assertIn("drafter", f.call_args.args[0])
        with mock.patch.object(maya, "qwen4_metal_current", return_value=True), mock.patch.object(maya, "fail") as f:
            maya.refresh_metal_inputs({**pics, "args": ["--mtp", "1"]})
        f.assert_not_called()

    def test_current_reads_the_stamp(self):
        """qwen4_metal_current: the exe, vision-qfn and a stamp equal to today's sources; another source hash: stale."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            exe, vexe = t / "saguaro-qwen4-metal", t / "vision-qfn"
            exe.write_text(""), vexe.write_text("")
            with mock.patch.object(maya, "qwen4_metal_exe", return_value=exe), \
                    mock.patch.object(maya, "qwen4_metal_vision_exe", return_value=vexe), \
                    mock.patch.object(maya, "qwen4_metal_dirs", return_value=(t, t, t)):
                (t / "saguaro-qwen4-metal.json").write_text(json.dumps(maya.qwen4_metal_want()))
                self.assertTrue(maya.qwen4_metal_current())
                (t / "saguaro-qwen4-metal.json").write_text(json.dumps({**maya.qwen4_metal_want(), "src": "old"}))
                self.assertFalse(maya.qwen4_metal_current())

    def compiled_cfg(self, t: Path, quant: str, context: int, env: dict | None = None, mmproj: Path | None = None,
                     ram: float = 32.0, **kw) -> tuple:
        """set_up_qwen4_metal with SAGUARO_QWEN4_PATH=compiled: the engine build, pack and --print-path mocked."""
        shard1 = t / f"Qwen4-35B-A3B-{quant.upper()}-00001-of-00002.gguf"
        shard2 = t / f"Qwen4-35B-A3B-{quant.upper()}-00002-of-00002.gguf"
        pc = {"backend": "metal", "gpus": [{"index": 0, "name": "Apple M2 Max", "vram_gb": 0.85 * ram}]}
        exe = t / "qfn-qwen4" / "saguaro-qfn-qwen4"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text("")
        with mock.patch.dict(os.environ, {"SAGUARO_QWEN4_PATH": "compiled", **(env or {})}), \
                mock.patch.object(maya, "mem_gb", return_value=(ram, ram - 2)), \
                mock.patch.object(maya, "tools_step", return_value=t), \
                mock.patch.object(maya, "build_step", return_value={}) as build, \
                mock.patch.object(maya, "qfn_qwen4_exe", return_value=exe), \
                mock.patch.object(maya, "qwen4_metal_build_step", return_value=t / "saguaro-qwen4-metal") as mbuild, \
                mock.patch.object(maya, "qwen4_download", return_value=[mmproj] if mmproj else None), \
                mock.patch.object(maya, "qwen4_files_step", return_value=[shard1, shard2]), \
                mock.patch.object(maya, "qwen4_tokenizer_step", return_value=t / "qwen4"), \
                mock.patch.object(maya, "qwen4_engine_path", return_value={"path": "compiled"}) as path, \
                mock.patch.object(maya, "qwen4_pack_step", return_value=t / "pack") as pack, \
                mock.patch.object(maya.CN, "locate", side_effect=lambda root, stem: t / f"{stem}.json"), \
                mock.patch.object(maya, "write_run_script", return_value=t / "run.sh"), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            p = maya.set_up_qwen4_metal(args(backend="metal", models_dir=str(t), qwen4_quant=quant, context=context, **kw),
                                        {}, pc)
        self.calls = (build.call_args_list, path.call_args_list, pack.call_args_list)
        self.reader_builds = mbuild.call_args_list
        return json.loads(Path(p).read_text()), out.getvalue(), shard1, shard2

    def test_compiled_path_config(self):
        """SAGUARO_QWEN4_PATH=compiled on a Mac: saguaro-qfn-qwen4 (built as QFN_QWEN4_TARGET), QFN's pack of shard 1
        and its Metal arguments (the PLE shard, an expert profile for the --spec window, every expert resident), drafting
        with shard 1's MTP block (--mtp <shard 1>, one draft in --spec 2's window), no pictures; the installer record
        names the path and the engine."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, out, s1, s2 = self.compiled_cfg(t, "ud-iq3_xxs", 262144)
            builds, paths, packs = self.calls
            a = cfg["args"]
            self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn-qwen4")
            self.assertEqual(builds[0].args[3], maya.QFN_QWEN4_TARGET)
            self.assertTrue(paths[0].kwargs.get("compiled"))
            self.assertEqual(packs[0].args[2], [s1, s2])
            self.assertEqual(a[a.index("--pack") + 1], str(t / "pack"))
            self.assertEqual(a[a.index("--native") + 1], str(s1))
            self.assertEqual(a[a.index("--ple-gguf") + 1], str(s2))
            self.assertEqual(a[a.index("--spec") + 1], "2")
            self.assertEqual(a[a.index("--max-context") + 1], "262144")
            prof = Path(a[a.index("--expert-profile") + 1])
            self.assertEqual(prof.read_bytes()[:4], b"STRP")
            import struct
            self.assertEqual(struct.unpack("<5I", prof.read_bytes()[4:24])[:3], (1, 40, 256))
            self.assertEqual(a[a.index("--mtp") + 1], str(s1))
            self.assertIn("drafting: one MTP draft a step", out)
            for flag in ("--vision", "--kv", "--mtp-max-t"):
                self.assertNotIn(flag, a)
            self.assertEqual(cfg["env"]["SAGUARO_METAL_STREAM"], "0")
            self.assertEqual((cfg["arch"], cfg["backend"]), ("qwen4exp", "metal"))
            self.assertEqual(cfg["installer"]["qwen4_path"], "compiled")
            self.assertEqual(cfg["installer"]["qwen4_engine"], maya.QFN_QWEN4_TARGET)
            self.assertTrue(cfg["tokenizer"].endswith("pack/tokenizer"))
            self.assertNotIn("vision", cfg)
            self.assertIn("QFN's compiled engine for Qwen4", out)

    def test_compiled_path_pictures(self):
        """The mmproj here and vision-qfn built with Qwen4's Metal engine (step 8): the compiled config gets --vision and
        the usual Mac engine's resident GPU "vision" entry; no mmproj, no reader or --no-vision: text only.  UD-Q4_K_XL
        (its 24.7 GB shard 1 bigger than one Metal buffer on 32 GB) streams its experts, pictures on or off."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            mm = t / "Qwen4-35B-A3B" / "mmproj-F16.gguf"
            (t / "vision-qfn").write_text("")
            cfg, out, s1, _ = self.compiled_cfg(t, "ud-iq3_xxs", 131072, mmproj=mm)
            builds = self.reader_builds
            none, out2, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 131072)
            off, out3, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 131072, mmproj=mm, no_vision=True)
            off_builds = self.reader_builds
            q4, out5, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 32768, mmproj=mm)
            q4t, _, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 32768, mmproj=mm, no_vision=True)
            (t / "vision-qfn").unlink()
            nobuild, out4, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 131072, mmproj=mm)
        self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn-qwen4")
        self.assertEqual(cfg["args"][-1], "--vision")
        self.assertEqual(cfg["args"][-3:-1], ["--mtp", str(s1)])     # (IQ3_XXS at 128K drafts with pictures on)
        self.assertNotIn("--beside-gib", cfg["args"])
        self.assertEqual(cfg["vision"], {"exe": str(t / "vision-qfn"), "mmproj": str(mm), "model": str(s1), "gpu": True,
                                         "max_tokens": 1024, "no_pad_resize": True})
        self.assertEqual(cfg["installer"]["mmproj"], str(mm))
        self.assertEqual(builds[0].args[1:], (8,))
        self.assertIn("pictures: ON - vision-qfn", out)
        for c, o in ((none, out2), (off, out3), (nobuild, out4)):
            self.assertEqual(Path(c["exe"]).name, "saguaro-qfn-qwen4")
            self.assertNotIn("--vision", c["args"])
            self.assertNotIn("vision", c)
        self.assertIn("mmproj-F16.gguf) is not here", out2)
        self.assertEqual(off_builds, [])                              # (--no-vision: no reader built)
        self.assertIn("pictures: off (--no-vision)", out3)
        self.assertIn("did not compile", out4)
        for c in (q4, q4t):
            self.assertEqual(Path(c["exe"]).name, "saguaro-qfn-qwen4")
            self.assertEqual(c["env"]["SAGUARO_METAL_STREAM"], "1")
        self.assertEqual(q4["args"][-1], "--vision")
        self.assertNotIn("--vision", q4t["args"])
        self.assertAlmostEqual(float(q4["env"]["SAGUARO_METAL_ARENA_GB"]) + 1.2 * 2 ** 30 / 1e9,
                               float(q4t["env"]["SAGUARO_METAL_ARENA_GB"]), delta=0.11)   # (the reader's room: the arena's)
        self.assertIn("experts: streamed from the SSD", out5)

    def test_compiled_path_pictures_memory(self):
        """32 GB, UD-IQ3_XXS: saguaro-qfn-qwen4 holds ~22.2 GiB from its start at 256K (its window's K/V; the host's
        session carve is no Metal buffer), so the reader's 1.2 fits the 24.96 GiB working set: 256K with pictures is
        recommended and kept; --no-vision recommends 256K too.  UD-Q4_K_XL streams, so it has no such context."""
        self.assertEqual(maya.qwen4_compiled_metal_pics_ctx("35b-a3b", "ud-iq3_xxs", 0.85 * 32, 32), 262144)
        self.assertIsNone(maya.qwen4_compiled_metal_pics_ctx("35b-a3b", "ud-q4_k_xl", 0.85 * 32, 32))
        self.assertEqual(maya.qwen4_compiled_metal_pics_ctx("35b-a3b", "ud-iq3_xxs", 0.85 * 48, 48), 262144)
        self.assertAlmostEqual(maya.qwen4_compiled_metal_gib("35b-a3b", "ud-iq3_xxs", 262144), 22.2, places=1)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            mm = t / "Qwen4-35B-A3B" / "mmproj-F16.gguf"
            (t / "vision-qfn").write_text("")
            rec, out, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", None, mmproj=mm)
            big, out2, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, mmproj=mm)
            text, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", None, mmproj=mm, no_vision=True)
        ctx = lambda c: c["args"][c["args"].index("--max-context") + 1]
        self.assertEqual((ctx(rec), rec["args"][-1]), ("262144", "--vision"))
        self.assertIn("vision", rec)
        self.assertEqual(Path(big["exe"]).name, "saguaro-qfn-qwen4")
        self.assertEqual((ctx(big), big["args"][-1]), ("262144", "--vision"))
        self.assertIn("vision", big)
        self.assertIn("--mtp", big["args"])
        self.assertNotIn("pictures: off", out2)
        self.assertEqual(ctx(text), "262144")

    def test_compiled_path_drafting_off(self):
        """--drafting off, or a quant whose file has no MTP block: the compiled Mac config writes no --mtp."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, out, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, drafting="off")
            with mock.patch.object(maya, "qwen4_mtp_separate", return_value=True):
                cfg2, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144)
        self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn-qwen4")
        self.assertNotIn("--mtp", cfg["args"])
        self.assertNotIn("--mtp", cfg2["args"])
        self.assertIn("drafting: off", out)

    def test_compiled_path_streams(self):
        """Experts that do not all fit (UD-Q4_K_XL at 128K on 32 GB): saguaro-qfn-qwen4 streams them from the SSD
        (SAGUARO_METAL_STREAM=1) into an arena of Metal's share less what it holds beside it, learns the routing into its
        expert profile and drafts with shard 1's MTP block; a setup again writes the engine's choice, keeps an arena set
        by hand; an arena under QWEN4_COMPILED_METAL_ARENA_MIN_GIB (16 GB at 256K): the usual engine runs."""
        self.assertAlmostEqual(maya.qwen4_compiled_metal_arena_gib("35b-a3b", "ud-q4_k_xl", 131072, 0.85 * 32, 32, True),
                               15.1, places=1)
        self.assertAlmostEqual(maya.qwen4_compiled_metal_arena_gib("35b-a3b", "ud-q4_k_xl", 262144, 0.85 * 32, 32, True),
                               13.5, places=1)
        st = maya.qwen4_compiled_metal_streams
        self.assertTrue(st("35b-a3b", "ud-q4_k_xl", 32, "vram", 131072, 0.85 * 32))
        self.assertFalse(st("35b-a3b", "ud-iq3_xxs", 32, "vram", 131072, 0.85 * 32))
        self.assertTrue(st("35b-a3b", "ud-iq3_xxs", 32, "ram", 131072, 0.85 * 32))
        self.assertFalse(st("35b-a3b", "ud-q4_k_xl", 48, "vram", 131072, 0.85 * 48))
        self.assertTrue(st("35b-a3b", "ud-iq3_xxs", 32, "vram", 1048576, 0.85 * 32))   # (1M's K/V carve: no room resident)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, out, s1, _ = self.compiled_cfg(t, "ud-q4_k_xl", 131072)
            a = cfg["args"]
            prof = a[a.index("--expert-profile") + 1]
            self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn-qwen4")
            self.assertEqual(cfg["env"]["SAGUARO_METAL_STREAM"], "1")
            self.assertEqual(cfg["env"]["SAGUARO_METAL_ARENA_GB"], f"{(0.78 * 32 - 3.1 - 2.9 - 0.0127 * 128 - 1.0) * 2 ** 30 / 1e9:.1f}")
            self.assertEqual(cfg["env"]["SAGUARO_METAL_EXPERT_PROFILE_SAVE"], prof)
            self.assertEqual(a[a.index("--mtp") + 1], str(s1))
            self.assertEqual(cfg["installer"]["qwen4_path"], "compiled")
            self.assertIn("experts: streamed from the SSD", out)
            cfgp = Path(t / f"{maya.Q.config_stem('qwen4', '35b-a3b-ud-q4_k_xl')}-metal.json")
            self.assertEqual(cfg["installer"]["arena_gb"], cfg["env"]["SAGUARO_METAL_ARENA_GB"])
            q32, _, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 32768)   # (the setup's own arena follows the context)
            self.assertEqual(q32["env"]["SAGUARO_METAL_ARENA_GB"], f"{(0.78 * 32 - 3.1 - 2.9 - 0.0127 * 32 - 1.0) * 2 ** 30 / 1e9:.1f}")
            cfgp.write_text(json.dumps({**q32, "env": {**q32["env"], "SAGUARO_METAL_ARENA_GB": "9.0",
                                                       "SAGUARO_METAL_STREAM": "0"}}))
            again, _, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 131072)
            self.assertEqual((again["env"]["SAGUARO_METAL_STREAM"], again["env"]["SAGUARO_METAL_ARENA_GB"]), ("1", "9.0"))
            res, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144)   # (resident again: no arena, no profile save)
            self.assertEqual(res["env"]["SAGUARO_METAL_STREAM"], "0")
            self.assertNotIn("SAGUARO_METAL_ARENA_GB", res["env"])
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            small, out2, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 262144, ram=16.0)
        self.assertEqual(Path(small["exe"]).name, "saguaro-qwen4-metal")
        self.assertIn("the usual Qwen4 engine runs", out2)

    def test_compiled_path_drafts_at_1m(self):
        """--context 1048576 keeps --mtp as 256K does: saguaro-qwen4-metal's CPU-expert rule is not the compiled
        engine's; UD-IQ3_XXS at 1M streams into an arena instead (shard 1 and 1M's K/V outgrow 32 GB's Metal share)."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for q, ctx in (("ud-iq3_xxs", 262144), ("ud-iq3_xxs", 1048576), ("ud-q4_k_xl", 1048576)):
                cfg, out, s1, _ = self.compiled_cfg(t, q, ctx, no_vision=True)
                a = cfg["args"]
                self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn-qwen4", (q, ctx))
                self.assertEqual(a[a.index("--mtp") + 1], str(s1), (q, ctx))
                self.assertIn("drafting: one MTP draft a step", out)
                self.assertEqual(cfg["env"]["SAGUARO_METAL_STREAM"], "0" if ctx == 262144 and q == "ud-iq3_xxs" else "1")
            self.assertGreaterEqual(float(cfg["env"]["SAGUARO_METAL_ARENA_GB"]), maya.QWEN4_COMPILED_METAL_ARENA_MIN_GIB)
            cfg, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 1048576, no_vision=True, drafting="off")
            self.assertNotIn("--mtp", cfg["args"])

    def test_compiled_path_state_is_the_installs(self):
        """Two installs on one models folder (production and its beta): saguaro-qfn-qwen4's sessions and expert profile
        go in each install's var/models/Qwen4-35B-A3B; the install whose config named <model>/var takes it over by a
        rename, the other starts empty - they never share a path."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            d, prod, beta = t / "Qwen4-35B-A3B", t / "prod", t / "beta"
            (d / "var" / "sessions").mkdir(parents=True)
            (d / "var" / "sessions" / "chat.bin").write_text("kept")
            (d / "var" / "expert-profile-qfn-qwen4.bin").write_text("learned")
            stem = maya.Q.config_stem("qwen4", "35b-a3b-ud-iq3_xxs")
            (t / f"{stem}-metal.json").write_text(json.dumps({"args": ["--session-dir", str(d / "var" / "sessions")]}))
            with mock.patch.object(maya, "ROOT", prod):
                mine, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, no_vision=True)
            (t / f"{stem}-metal.json").unlink()        # (the beta: no config of its own before)
            with mock.patch.object(maya, "ROOT", beta):
                other, out, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, no_vision=True)
            own = prod / "var" / "models" / "Qwen4-35B-A3B"
            new = beta / "var" / "models" / "Qwen4-35B-A3B"
            for cfg, var in ((mine, own), (other, new)):
                a = cfg["args"]
                self.assertEqual(a[a.index("--session-dir") + 1], str(var / "sessions"))
                self.assertEqual(a[a.index("--expert-profile") + 1], str(var / "expert-profile-qfn-qwen4.bin"))
                self.assertFalse(any(str(d / "var") in str(x) for x in a + list(cfg["env"].values())))
            self.assertEqual((own / "sessions" / "chat.bin").read_text(), "kept")             # (taken over by rename)
            self.assertEqual((own / "expert-profile-qfn-qwen4.bin").read_text(), "learned")
            self.assertEqual((new / "expert-profile-qfn-qwen4.bin").read_bytes()[:4], b"STRP")  # (the beta: its own)
            self.assertEqual(list((new / "sessions").iterdir()), [])
            self.assertEqual([f.name for f in (d / "var").iterdir()], [maya.STATE_MOVED])
            sib = {"args": ["--session-dir", str(d / "var" / "sessions"), "--native", str(t / "x.gguf")],
                   "env": {"SAGUARO_METAL_EXPERT_PROFILE_SAVE": str(d / "var" / "expert-profile-qfn-qwen4.bin")}}
            with mock.patch.object(maya, "ROOT", prod):  # (UD-Q4_K_XL's config of the same install, written before)
                self.assertEqual(maya.follow_moved_state(sib), own)
            self.assertEqual(sib["args"], ["--session-dir", str(own / "sessions"), "--native", str(t / "x.gguf")])
            self.assertEqual(sib["env"]["SAGUARO_METAL_EXPERT_PROFILE_SAVE"], str(own / "expert-profile-qfn-qwen4.bin"))
            with mock.patch.object(maya, "ROOT", t / "third"):   # (an install with no state of its own: left alone)
                self.assertIsNone(maya.follow_moved_state({"args": ["--session-dir", str(d / "var" / "sessions")]}))

    def test_compiled_metal_build(self):
        """compile_engine_metal for QFN_QWEN4_TARGET: engines/qfn/metal with -DSAGUARO_GEO_QWEN4=ON into
        build-metal/qfn-qwen4, stamped under its own target; saguaro-qfn's build passes no such switch."""
        got = []
        with tempfile.TemporaryDirectory() as t:
            with mock.patch.object(maya, "pick_cmake", return_value="cmake"), \
                    mock.patch.object(maya, "venv_tool", return_value=None), \
                    mock.patch.object(maya.shutil, "which", return_value=None), \
                    mock.patch.object(maya, "metal_cpp_step", return_value=Path("/m")), \
                    mock.patch.object(maya, "cmake_steps", side_effect=lambda conf, build, env, x: got.append((conf, build)) or 0), \
                    mock.patch.object(maya, "STAMP", Path(t) / "stamp.json"), \
                    mock.patch.object(maya, "read_json", return_value={}), \
                    contextlib.redirect_stdout(io.StringIO()):
                meta = maya.compile_engine_metal(Path("/llama"), "src", target=maya.QFN_QWEN4_TARGET)
                maya.compile_engine_metal(Path("/llama"), "src", target=maya.QFN_TARGET)
        (conf4, _), (conf, _) = got
        self.assertIn("-DSAGUARO_GEO_QWEN4=ON", conf4)
        self.assertEqual(conf4[conf4.index("-B") + 1], str(maya.qfn_qwen4_exe().parent))
        self.assertNotIn("-DSAGUARO_GEO_QWEN4=ON", conf)
        self.assertEqual(conf[conf.index("-B") + 1], str(maya.BUILD / "qfn"))
        self.assertEqual(meta["targets"], [maya.QFN_QWEN4_TARGET])

    def test_patches(self):
        """qwen4_metal_patch: the shipped patches apply to llama.cpp once (stamped); changed patches unpack it anew."""
        self.assertTrue(sorted((maya.QWEN4_METAL_SRC / "patches").glob("*.patch")))
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "patches").mkdir()
            (t / "patches" / "0001-x.patch").write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-old\n+new\n")
            src = t / "llama"

            def unpack(commit, dest):
                dest.mkdir(exist_ok=True)
                (dest / "f.txt").write_text("old\n")
                unpacked.append(commit)
            unpacked = []
            unpack(None, src)
            with mock.patch.object(maya, "QWEN4_METAL_SRC", t), mock.patch.object(maya.S, "get_llama_cpp_at", unpack), \
                    contextlib.redirect_stdout(io.StringIO()):
                maya.qwen4_metal_patch(src)
                maya.qwen4_metal_patch(src)                  # stamped: not applied twice
                self.assertEqual((src / "f.txt").read_text(), "new\n")
                self.assertEqual(len(unpacked), 1)
                (t / "patches" / "0001-x.patch").write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-old\n+newer\n")
                maya.qwen4_metal_patch(src)
                self.assertEqual((src / "f.txt").read_text(), "newer\n")
                self.assertEqual(unpacked[1:], [maya.QWEN4_METAL_LLAMA])


class DayOne(unittest.TestCase):
    def run_dry(self, argv, env=None):
        out = io.StringIO()
        with mock.patch.dict(os.environ, env or {}), contextlib.redirect_stdout(out):
            self.assertEqual(D.main(argv + ["--dry-run"]), 0)
        return out.getvalue()

    def test_local_folder(self):
        with tempfile.TemporaryDirectory() as t:
            src, out = Path(t) / "src", Path(t) / "out"
            (src / "tokenizer-compat").mkdir(parents=True)
            (src / "config.json").write_text(json.dumps({
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {"hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 512},
                "vision_config": {"depth": 27}}))
            (src / "tokenizer-compat" / "tokenizer.json").write_text(json.dumps({"model": {"ignore_merges": True}}))
            text = self.run_dry([str(src), "--out", str(out), "--model", "27b", "--quants", "q4_k_m"])
            pub = self.run_dry([str(src), "--out", str(out)])
            self.assertFalse(out.exists())                             # (a dry run writes nothing)
        self.assertIn("Qwen4-35B-A3B (moe, 35b-a3b)", pub)              # (found from config.json)
        self.assertIn("is published as GGUF (unsloth/Qwen4-35B-A3B-GGUF)", pub)
        self.assertIn("tokenizer-compat/tokenizer.json (pre-tokenizer qwen4", pub)
        self.assertIn("vision tower: present - not converted", pub)
        self.assertIn("num_experts is 512 (the catalog says 256", pub)
        self.assertIn("Qwen4-27B (dense, 27b)", text)
        self.assertIn("convert_hf_to_gguf.py", text)
        self.assertIn("--outtype bf16", text)
        self.assertIn("Qwen4-27B-Q4_K_M.gguf Q4_K_M", text)
        self.assertIn("--model qwen4-27b-q4_k_m", text)

    def test_published_model_is_not_converted(self):
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
            D.main(["Qwen/Qwen4-35B-A3B", "--any-llama"])
        self.assertIn("nothing to convert", str(e.exception))

    def test_repo_token_never_shown(self):
        text = self.run_dry(["Qwen/Qwen4-27B"], {"HF_TOKEN": "hf_secret_value"})
        self.assertNotIn("hf_secret_value", text)
        self.assertIn("HF_TOKEN from the environment (not shown)", text)
        self.assertIn("Qwen4-27B (dense, 27b)", text)
        self.assertIn("--config -", text)                              # (curl reads the header from its stdin)

    def test_curl_gets_the_token_on_stdin(self):
        plan = D.Plan(dry=False)
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secret_value"}), \
                mock.patch.object(D.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()) as out:
            D.download(plan, "Qwen/Qwen4-27B", "main", Path("/tmp/x"), [("config.json", 5), ("README.md", 1)])
        cmd, kw = run.call_args[0][0], run.call_args[1]
        self.assertEqual(run.call_count, 1)                            # (README.md is not wanted)
        self.assertNotIn("hf_secret_value", " ".join(cmd) + out.getvalue())
        self.assertIn("hf_secret_value", kw["input"])

    def test_llama_check(self):
        with tempfile.TemporaryDirectory() as t:
            llama = Path(t)
            self.assertIn("not a llama.cpp checkout", D.llama_ok(llama))
            (llama / "convert_hf_to_gguf.py").write_text("")
            (llama / "conversion").mkdir()
            (llama / "conversion" / "qwen4exp.py").write_text('@ModelBase.register("Qwen4ExpForCausalLM")')
            self.assertIn("predates llama.cpp PR 33626", D.llama_ok(llama))
            (llama / "conversion" / "qwen4exp.py").write_text('"Qwen4MoeForCausalLM", "Qwen4ForCausalLM"')
            self.assertIsNone(D.llama_ok(llama))

    def test_model_by_repo_or_name(self):
        self.assertEqual(D.model_key(None, "Qwen/Qwen4-35B-A3B", None), "35b-a3b")
        self.assertEqual(D.model_key(None, "someone/Qwen4-27B-Instruct", None), "27b")
        with self.assertRaises(SystemExit):
            D.model_key(None, "someone/other", None)


if __name__ == "__main__":
    unittest.main()


class ImportCatalogQwen4(unittest.TestCase):
    def test_import_finds_qwen4_files_and_places_the_shared_ngram_shard_with_its_quant(self):
        import importlib.util
        import maya_import as MI
        spec = importlib.util.spec_from_file_location("sg_import", str(ROOT / "saguaro.py"))
        sg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sg)
        cat = sg.import_catalog(Path("/models"))
        by = {}
        for e in cat:
            by.setdefault(e["sha"][0], []).append(e)
        q = F.model("35b-a3b")["quants"]["ud-q4_k_xl"]["files"]
        found = [(Path(f"/in/{n}"), Path(f"/in/{n}"), v[0], by[v[1]]) for n, v in q.items()]
        mtp = F.model("35b-a3b")["mtp"]["files"]
        found += [(Path(f"/in/{n}"), Path(f"/in/{n}"), v[0], by[v[1]]) for n, v in mtp.items()]
        placed, shared = MI.choose(found)
        self.assertEqual(shared, [])
        rels = sorted(e["rel"] for _, _, _, hits in placed for e in hits)
        self.assertEqual(rels, ["Qwen4-35B-A3B/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"] +
                         [f"Qwen4-35B-A3B/UD-Q4_K_XL/{n}" for n in sorted(q)])
        self.assertFalse(any("//" in e["rel"] for e in cat))


class DefaultParallel(unittest.TestCase):
    """Conversations at once when the setup is not told: by where the experts sit and the RAM (issue #2: a 2x T4
    split was written with one answer at a time)."""

    def test_rule(self):
        self.assertEqual(F.default_parallel("vram", 252, False), 8)
        self.assertEqual(F.default_parallel("vram", 128, False), 4)
        self.assertEqual(F.default_parallel("vram", 32, False), 2)
        self.assertEqual(F.default_parallel("ram", 252, False), 2)      # (experts partly outside VRAM)
        self.assertEqual(F.default_parallel("vram", 252, True), 1)      # (a dense split)


class StreamExperts(unittest.TestCase):
    """engines/qfn/metal/tools/stream_experts.py reads the trunk's layers and experts from the GGUF: 48 x 512 for
    Flash-Next, 40 x 256 for Qwen4-35B-A3B (its NextN block, blk.40, left out) - here on tiny GGUFs."""

    @staticmethod
    def gguf(path: Path, n_layers: int, n_expert: int, nextn: int) -> None:
        import struct
        def s(x): return struct.pack("<Q", len(x)) + x.encode()
        kv = s("general.alignment") + struct.pack("<II", 4, 32)
        kv += s("test.nextn_predict_layers") + struct.pack("<II", 4, nextn)
        tens, off = b"", 0
        for l in range(n_layers + nextn):
            for k in ("gate", "up", "down"):
                tens += s(f"blk.{l}.ffn_{k}_exps.weight") + struct.pack("<I3QIQ", 3, 4, 2, n_expert, 0, off)
                off += 4 * 2 * n_expert * 4
        head = b"GGUF" + struct.pack("<IQQ", 3, 3 * (n_layers + nextn), 2) + kv + tens
        head += b"\0" * ((-len(head)) % 32)
        path.write_bytes(head + bytes(range(256)) * (off // 256 + 1))

    def test_shape(self):
        sys.path.insert(0, str(ROOT / "engines" / "qfn" / "metal" / "tools"))
        import stream_experts as X
        import metal_repack as R
        with tempfile.TemporaryDirectory() as t:
            for nl, ne, nextn in ((40, 256, 1), (48, 512, 0)):
                p = Path(t) / f"m{nl}.gguf"
                self.gguf(p, nl, ne, nextn)
                rd = R.Reader(p)
                self.assertEqual(X.shape(rd), (nl, ne))
                rd.f.close()
                rd, lay, offs, at, data0 = X.plan(p)
                rd.f.close()
                self.assertEqual(len(lay), nl)
                self.assertEqual(lay[0][3], 4 * 2 * 4)        # (one expert's gate slice: 4 x 2 F32)
