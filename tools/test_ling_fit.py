"""tools/test_ling_fit.py - Unit tests for the unified Ling-3.2-air planner (tools/ling_fit.py) and its parity with
serve/models.py (U84b step 2c: what the Models page reads and writes for a saguaro-ling config).
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import ling_fit as LINGF  # noqa: E402
from serve import models  # noqa: E402

GGUF = "Ling-3.2-air-Maya-S-IQ2_XXS-00001-of-00002.gguf"
MMPROJ = "Ling-3.2-air-mmproj-BF16.gguf"


def ling_files(d: Path) -> Path:
    """A set-up model folder: the first shard of a Maya-S set, written with tools/gguf_writer.py (its header says what
    the model was trained for), the vision file beside it and the tokenizer folder the setup made next to both."""
    from gguf_writer import GGUFWriter
    w = GGUFWriter()
    w.add("general.architecture", "bailingmoe")
    w.add("bailingmoe.context_length", 262144)
    w.write(d / GGUF)
    (d / MMPROJ).write_bytes(b"mmproj")
    (d / "saguaro-ling" / "tokenizer").mkdir(parents=True, exist_ok=True)
    (d / "saguaro-ling" / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
    return d / GGUF


def ling_cfg(folder: Path, *extra: str) -> dict:
    """The config the setup writes (saguaro.py write_config_ling): --serve --gguf <the shard> --max-context, --kv,
    --gpus where there is more than one, --drafting auto, --mmproj, --cal-file, --profile."""
    return {"exe": str(ROOT / "build" / "saguaro-ling"), "backend": "cuda", "gpu": [0],
            "args": ["--serve", "--gguf", str(folder / GGUF), "--max-context", "32768", "--kv", "fp16",
                     "--drafting", "auto", "--mmproj", str(folder / MMPROJ),
                     "--cal-file", str(folder / "ling-calibration.txt"), *extra],
            "tokenizer": str(folder / "saguaro-ling" / "tokenizer"),
            "model_name": "ling-3.2-air",
            "installer": {"family": "ling", "quant": "Ling-3.2-air-Maya-S-IQ2_XXS", "ling_quant": "maya-s",
                          "drafting": "auto"}}


class TestServeModelsParity(unittest.TestCase):
    """serve/models.py's ling entry (U84b step 2c): the page reads the config the setup writes, and writes back only
    what saguaro-ling parses."""

    def setUp(self):
        models._trained.clear()        # (the trained-context cache is the module's: no test inherits another's file)
        self.addCleanup(models._trained.clear)

    def test_the_page_reads_the_config_the_setup_writes(self):
        """settings_of / shown_settings: its context (--max-context, and --ctx for a config that names it so), the
        cache's row, the draft block (the setup's --drafting auto shows as on), one conversation by default
        (--parallel, L9, when the config names it), and the pictures from the --mmproj the setup downloaded."""
        with tempfile.TemporaryDirectory() as d:
            cfg = ling_cfg(ling_files(Path(d)).parent)
            s = models.shown_settings(cfg)
            self.assertEqual((s["context"], s["kv"], s["draft"], s["parallel"]), (32768, "f16", "on", 1))
            self.assertTrue(s["images"])
            self.assertIsNone(s["prefill_chunk"])
            self.assertEqual(models.ling_draft_of(["--drafting", "auto"]), "on")
            self.assertEqual(models.ling_draft_of(["--drafting", "off"]), "none")
            self.assertEqual(models.ling_draft_of(["--mtp"]), "on")
            self.assertEqual(models.ling_draft_of([]), "none")        # (the engine's own default is off)
            onectx = dict(cfg, args=["--serve", "--gguf", str(Path(d) / GGUF), "--ctx", "65536", "--kv", "q8"])
            self.assertEqual((models.settings_of(onectx)["context"], models.settings_of(onectx)["kv"]),
                             (65536, "q8"))

    def test_the_choices_are_what_its_engine_has(self):
        """choices: the draft block on/off, the cache's two rows, and pictures only where the --mmproj is there."""
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            ling_files(folder)
            self.assertEqual(models.choices(ling_cfg(folder)), {"draft": ["on", "none"], "images": True,
                                                                "kv": ["f16", "q8"]})
            own = dict(ling_cfg(folder), args=["--serve", "--gguf", str(folder / GGUF)])
            self.assertFalse(models.choices(own)["images"])

    def test_apply_writes_only_the_flags_the_engine_parses(self):
        """apply: the cache's row (--kv fp16 | q8), the draft block (--drafting on/off, written where it changes),
        the pictures (--vision), its GPUs as the engine counts them, and the two tunables - and nothing else:
        every flag that leaves is one saguaro-ling knows."""
        known = {"--serve", "--gguf", "-m", "--max-context", "--ctx", "--kv", "--gpus", "--gpu", "--reserve-gb",
                 "--drafting", "--mmproj", "--vision", "--cal-file", "--profile", "--prefill-chunk",
                 "--cpu-threads", "--restore-dir", "--port", "--host", "--api-key", "--mtp", "--spec-k",
                 "--parallel"}
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            cfg = ling_cfg(ling_files(folder).parent)
            got = models.apply(cfg, {"kv": "q8", "draft": "none", "images": False, "prefill_chunk": 2048,
                                     "cpu_threads": 8})
            a = got["args"]
            self.assertEqual(a[a.index("--kv") + 1], "q8")
            self.assertEqual(a[a.index("--drafting") + 1], "off")
            self.assertEqual(a[a.index("--vision") + 1], "off")
            self.assertEqual(a[a.index("--prefill-chunk") + 1], "2048")
            self.assertEqual(a[a.index("--cpu-threads") + 1], "8")
            two = models.apply(cfg, {"gpus": [0, 1]})
            self.assertEqual(two["args"][two["args"].index("--gpus") + 1], "0,1")
            self.assertEqual(models.apply(cfg, {"kv": "f16", "draft": "on"})["args"], cfg["args"])
            self.assertEqual([x for x in a + two["args"] if str(x).startswith("--") and x not in known], [])
            with self.assertRaises(ValueError):
                models.apply(cfg, {"kv": "int4"})
            with self.assertRaises(ValueError):
                models.apply(cfg, {"draft": "dspark"})
            with self.assertRaises(ValueError) as ctx:
                models.apply(cfg, {"tp": 2})
            self.assertIn("not a setting of this model", str(ctx.exception))

    def test_it_answers_several_at_once(self):
        """L9 --parallel: ling left ONE_AT_A_TIME, so the page reads the flag back and writes it where it changes;
        parallel 1 stays unwritten, and more than one is refused on a multi-GPU config (the engine binds a
        conversation's rows to one card's elastic reservation)."""
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            cfg = ling_cfg(ling_files(folder).parent)
            self.assertNotIn("ling", models.ONE_AT_A_TIME)
            self.assertEqual(models.settings_of(cfg)["parallel"], 1)          # (no flag: solo)
            self.assertEqual(models.apply(cfg, {"parallel": 1})["args"], cfg["args"])   # (1: nothing written)
            two = models.apply(cfg, {"parallel": 2})
            self.assertEqual(two["args"][two["args"].index("--parallel") + 1], "2")
            self.assertEqual(models.settings_of(two)["parallel"], 2)
            back = models.apply(two, {"parallel": 1})                         # (1: the flag stays, at one - the
            self.assertEqual(back["args"][back["args"].index("--parallel") + 1], "1")   #  house rule, as ik2 / ds4)
            with self.assertRaises(ValueError) as ctx:                         # (two GPUs, more than one: refused)
                models.apply(dict(cfg, gpu=[0, 1],
                                  args=cfg["args"] + ["--gpus", "0,1"]), {"parallel": 2})
            self.assertIn("one GPU", str(ctx.exception))

    def test_the_models_page_row_says_what_it_shows(self):
        """describe: the card is a ling one, its context list is tools/ling_fit.py's CONTEXTS, and the Context
        slider's range is the engine kind "ling" with the file's trained top."""
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            cfg = ling_cfg(ling_files(folder).parent)
            p = folder / "saguaro-ling-3.2-air-maya-s.json"
            models.write(p, cfg)
            got = models.describe(p, None)
            self.assertEqual(got["family"], "ling")
            self.assertTrue(got["ok"], got["missing"])
            self.assertEqual(got["contexts"], models.LING_CONTEXTS)
            self.assertEqual(got["settings"]["kv"], "f16")
            self.assertEqual((got["context_range"]["trained"], got["context_range"]["max"],
                              got["context_range"]["tested"]), (262144, 262144, 262144))

    def test_the_trained_context_is_read_from_the_shards_folder(self):
        """The context slider's top comes from the GGUF's header: --gguf names a file or its first shard, and
        trained_context globs a folder, so the page asks for the shard's parent (the -00001-of-00002 file is where
        the header is, and the second shard is beside it)."""
        with tempfile.TemporaryDirectory() as d:
            cfg = ling_cfg(ling_files(Path(d)).parent)
            self.assertEqual(models.trained_context_of(cfg), 262144)
            self.assertEqual(models.context_range(models.trained_context_of(cfg), 32768, "ling"),
                             {"min": models.CONTEXT_MIN, "max": 262144, "trained": 262144,
                              "tested": models.CONTEXT_TESTED["ling"]})


class TestLingFit(unittest.TestCase):
    def test_menu_offers_512k_and_1m_past_the_trained(self):
        """L8 (Ken's rule: every engine offers 1M context with elastic memory): the menu grows past Ling's trained
        262,144 with 524288 and 1048576 - the engine carries a conversation past its trained length on elastic
        YaRN (SAGUARO_LING_YARN_ELASTIC, src/ling/ling_model.cu:1250), and a 1M ceiling costs a short chat
        nothing at the load: the elastic K/V (SAGUARO_LING_ELASTIC_KV, on by default - on HIP too since L11,
        where the build has ROCm's virtual memory) backs only the start span's KV
        (src/ling/ling_model.cu:1352) and the expert pool keeps the rest until a conversation writes deeper."""
        self.assertEqual(LINGF.CONTEXTS, [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576])
        self.assertEqual(LINGF.CTX_TRAINED, 262144)
        self.assertEqual(LINGF.kv_committed(1048576), LINGF.KV_START)
        self.assertEqual(LINGF.kv_committed(2048), 2048)               # (a ceiling under the span is all of it)
        p32, p1m = (LINGF.plan(24.0, c, "f16", ram_gb=128.0, gguf_gib=55.6) for c in (32768, 1048576))
        self.assertEqual(p1m["need_non_exp_gib"], p32["need_non_exp_gib"])   # (the same bytes at the load ...)
        self.assertEqual(p1m["vram_slots"], p32["vram_slots"])               # (... and the same room for experts)
        self.assertEqual(p1m["kv_start_gib"], round(4096 * 8064 / LINGF.GIB, 3))
        self.assertAlmostEqual(p1m["kv_gib"], 1048576 * 8064 / LINGF.GIB, places=3)  # (worst case: written full)
        word, line = LINGF.verdict(24.0, 128.0, 1048576, "f16", gguf_gib=55.6)
        self.assertEqual(word, "fits")
        self.assertIn("written full", line)                                # (the line says which number is which)
        self.assertIn("taken from the experts' room", line)
        # the static caches (SAGUARO_LING_ELASTIC_KV=0, an APU, or a ROCm without the virtual-memory API -
        # the HIP engine grows on ROCm's own since L11 where its build has hipMemCreate / hipMemMap): they
        # charge the whole ceiling at the load, and the plan says so - the 1M offer then fails honestly on a
        # card that cannot hold it
        hip = LINGF.plan(8.0, 1048576, "f16", ram_gb=128.0, gguf_gib=55.6, elastic=False)
        self.assertFalse(hip["fits_trunk"])
        self.assertTrue(LINGF.plan(24.0, 1048576, "f16", ram_gb=128.0, gguf_gib=55.6, elastic=False)["fits_trunk"])

    def test_exact_kv_and_kda_bytes(self):
        self.assertEqual(LINGF.KV_BYTES["f16"], 8064)
        self.assertEqual(LINGF.KV_BYTES["q8"], 4704)
        self.assertEqual(LINGF.DEFAULT_KV, "f16")
        self.assertAlmostEqual(LINGF.kv_gib(262144, "f16"), 1.96875, places=4)
        self.assertAlmostEqual(LINGF.kv_gib(262144, "q8"), 1.1484375, places=4)
        self.assertAlmostEqual(LINGF.KDA_STATE_GIB, 0.073165, places=4)

    def test_single_and_multi_gpu_plans(self):
        # 1x 24 GB at 32K FP16 with ~55.6 GiB GGUF: ~6400-7000 VRAM expert slots, rest in RAM
        p1 = LINGF.plan(24.0, 32768, "f16", ram_gb=128.0, gguf_gib=55.6)
        self.assertTrue(p1["fits_trunk"])
        self.assertFalse(p1["resident"])
        self.assertGreater(p1["vram_slots"], 5000)
        self.assertEqual(p1["ssd_slots"], 0)
        self.assertEqual(p1["vision_permanent_gib"], 0.0)

        # 4x 24 GB at 32K FP16: ALL 20,480 experts fit in VRAM!
        p4 = LINGF.plan([24.0, 24.0, 24.0, 24.0], 32768, "f16", ram_gb=128.0, gguf_gib=55.6)
        self.assertTrue(p4["fits_trunk"])
        self.assertTrue(p4["resident"])
        self.assertEqual(p4["vram_slots"], LINGF.TOTAL_TRUNK_EXPERTS)

    def test_parallel_room(self):
        """L9: the conversations --parallel may offer - one conversation's full-context cost (MLA + drafter rows +
        KDA state) out of a share of the single plan's expert-pool budget, on the engine's one-GPU shape only.
        The engine has no fixed conversation count of its own (p2-concurrency-above-8): PARALLEL_MAX is the menu's
        ceiling (the command line's 32) and the card's memory is the limit - a card that backs more than the old
        menu's 8 is offered them."""
        self.assertAlmostEqual(LINGF.conv_gib(32768, "f16"),
                               LINGF.kv_gib(32768, "f16", include_mtp=True) + LINGF.KDA_STATE_GIB, places=9)
        self.assertEqual(LINGF.PARALLEL_MAX, 32)
        # a 24 GB card: deep at short contexts (the caches are small), few at 262K, and q8 buys more
        self.assertEqual(LINGF.max_parallel(24.0, 8192, "f16", gguf_gib=55.6), LINGF.PARALLEL_MAX)
        self.assertEqual(LINGF.max_parallel(24.0, 32768, "f16", gguf_gib=55.6), 16)   # (the card's room, past 8)
        self.assertEqual(LINGF.max_parallel(48.0, 32768, "f16", gguf_gib=55.6), LINGF.PARALLEL_MAX)
        self.assertEqual(LINGF.max_parallel(24.0, 131072, "f16", gguf_gib=55.6), 5)
        self.assertEqual(LINGF.max_parallel(24.0, 262144, "f16", gguf_gib=55.6), 3)
        self.assertGreater(LINGF.max_parallel(24.0, 262144, "q8", gguf_gib=55.6),
                           LINGF.max_parallel(24.0, 262144, "f16", gguf_gib=55.6))
        # the engine refuses --parallel over a layer split: the menu never offers it there
        self.assertEqual(LINGF.max_parallel([24.0, 24.0], 32768, "f16", gguf_gib=55.6), 1)
        # an 8 GB class card at 131K: the trunk and one cache take it - no room for another conversation
        self.assertEqual(LINGF.max_parallel(8.0, 131072, "f16", reserve_gb=1.2, gguf_gib=55.6), 1)
        # a card the trunk does not even fit: 1 (verdict says "does not fit" separately)
        self.assertEqual(LINGF.max_parallel(4.0, 32768, "f16", gguf_gib=55.6), 1)
        # the expert pool keeps its floor whatever the share says
        self.assertLessEqual(LINGF.max_parallel(16.0, 262144, "f16", gguf_gib=55.6), LINGF.PARALLEL_MAX)
        self.assertGreaterEqual(LINGF.max_parallel(16.0, 262144, "f16", gguf_gib=55.6), 1)

    def test_emulated_small_cards_and_ram_cap_ssd(self):
        # Emulated 8 GB card with the static caches (SAGUARO_LING_ELASTIC_KV=0 or an APU): the 131K ceiling is
        # carved whole at the load, the zero-expert VRAM pool must still fit trunk & say "runs slowly"
        p8 = LINGF.plan(8.0, 131072, "f16", ram_gb=128.0, reserve_gb=1.2, gguf_gib=55.6, elastic=False)
        self.assertTrue(p8["fits_trunk"])
        self.assertEqual(p8["vram_slots"], 0)
        word, line = LINGF.verdict(8.0, 128.0, 131072, "f16", reserve_gb=1.2, gguf_gib=55.6, elastic=False)
        self.assertEqual(word, "runs slowly")
        self.assertIn("zero-expert", line)
        # the same card with the elastic K/V (the engine's default on CUDA and on a L11 HIP build): the ceiling
        # costs the load only its start span
        # and the pool keeps what room is left; a conversation writes into the span and takes slots back
        p8e = LINGF.plan(8.0, 131072, "f16", ram_gb=128.0, reserve_gb=1.2, gguf_gib=55.6)
        self.assertTrue(p8e["fits_trunk"])
        self.assertGreater(p8e["vram_slots"], 0)

        # RAM below model size -> SSD streaming verdict
        word_ssd, line_ssd = LINGF.verdict(24.0, 32.0, 32768, "f16", gguf_gib=55.6)
        self.assertEqual(word_ssd, "runs slowly")
        self.assertIn("NVMe SSD", line_ssd)
        # (the hint names the smaller size that exists - the table's - with what it changes)
        self.assertIn("try Ling-3.2-air-Maya-S", line_ssd)
        self.assertIn("SSD", line_ssd.split("try ", 1)[1])
        with mock.patch.object(LINGF, "download_manifest", lambda: {"quants": {}}):   # (no size listed: the plain hint)
            self.assertIn("smaller quant", LINGF.verdict(24.0, 32.0, 32768, "f16", gguf_gib=55.6)[1])

        # Card too small -> "does not fit"
        word_no, _ = LINGF.verdict(4.0, 64.0, 32768, "f16", gguf_gib=55.6)
        self.assertEqual(word_no, "does not fit")

    def test_windows_nvidia_and_amd_supported(self):
        # (v1.1.83: Windows + NVIDIA as Linux, the same card rules; 1.3.6: AMD on Windows too - written for Windows,
        #  not yet built or run on a Windows PC - on the same card rules as under Linux)
        self.assertIsNone(LINGF.unsupported("cuda", True, [{"vram_gb": 8, "cc": 86}], 64))
        # (1.2.8 l5: Pascal 6.1 accepted again - saguaro-ling builds for sm_61 (the sm_70+ kernels of
        #  src/hy4/hy4_kernels.cu trap in a pre-Volta device pass); 6.0 - no DP4A - is refused, and so is older)
        self.assertIsNone(LINGF.unsupported("cuda", True, [{"vram_gb": 24, "cc": 61}], 128))
        self.assertIn("Pascal", LINGF.unsupported("cuda", True, [{"vram_gb": 24, "cc": 60}], 128))
        self.assertIsNone(LINGF.unsupported("cuda", True, [{"vram_gb": 16, "cc": 70}], 128))
        self.assertIn("VRAM", LINGF.unsupported("cuda", True, [{"vram_gb": 6, "cc": 86}], 128))
        # (L3: a CPU without AVX2 runs the lane's AVX1 rows - not a refusal)
        self.assertIsNone(LINGF.unsupported("cuda", True, [{"vram_gb": 24, "cc": 86}], 128))
        # (1.3.6: AMD on Windows is offered on the same card rules as under Linux - a valid RDNA 3 / 3.5 / 4 card,
        #  and the card rules still refuse what they refuse under Linux)
        self.assertIsNone(LINGF.unsupported("hip", True, [{"arch": "gfx1100", "vram_gb": 24}], 128))
        self.assertIn("AMD", LINGF.unsupported("hip", True, [{"vram_gb": 24}], 128))

    def test_unsupported_refusals(self):
        self.assertIsNotNone(LINGF.unsupported("hip", True, [{"vram_gb": 24, "cc": 86}], 128))
        # (1.2.8 l5: sm_61 - the P40 - is no longer refused; 5.2 (Maxwell) still is)
        self.assertIsNone(LINGF.unsupported("cuda", False, [{"vram_gb": 24, "cc": 61}], 128))
        self.assertIsNotNone(LINGF.unsupported("cuda", False, [{"vram_gb": 24, "cc": 52}], 128))
        self.assertIsNotNone(LINGF.unsupported("cuda", False, [{"vram_gb": 6, "cc": 86}], 128))
        # (L3: the CPU is no longer asked: a CPU without AVX2 takes the lane's AVX1 rows)
        self.assertIsNone(LINGF.unsupported("cuda", False, [{"vram_gb": 24, "cc": 86}], 128))

    def test_amd_linux(self):
        # AMD (HIP) on Linux: one RDNA 3 / 3.5 / 4 GPU - a card of 8 GB or more, or an APU whose memory is the RAM
        apu = {"name": "AMD Radeon 8065S", "arch": "gfx1151", "vram_gb": 0.5, "unified_memory": True}
        card = {"name": "Radeon RX 7900 XT", "arch": "gfx1100", "vram_gb": 20.0}
        for gpus in ([apu], [card], [dict(card, arch="gfx1201")], []):
            self.assertIsNone(LINGF.unsupported("hip", False, gpus, 187), gpus)
        for gpus in ([dict(card, arch="gfx1030")], [dict(card, arch="gfx942")], [dict(card, vram_gb=6.0)],
                     [card, card]):
            self.assertIsNotNone(LINGF.unsupported("hip", False, gpus, 187), gpus)
        # (1.3.6: AMD on Windows is offered on the same card rules - a valid card is no longer refused "Linux only")
        self.assertIsNone(LINGF.unsupported("hip", True, [card], 64))
        # (L3: the AVX1 CPU rows on an APU's Zen CPU too - not a refusal)
        self.assertIsNone(LINGF.unsupported("hip", False, [apu], 187))
        # (no NVIDIA rule reaches an AMD card: it has no compute capability)
        self.assertIsNone(LINGF.unsupported("hip", False, [dict(card, cc=11)], 64))


if __name__ == "__main__":
    unittest.main()
