"""tools/monitor.py without a terminal and without a network: the capability detection, every graph alphabet,
and every renderer against the fixed /metrics sample serve/testdata/metrics-sample.json.

    python -m unittest tools.test_monitor
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import monitor as mo  # noqa: E402

SAMPLE = json.loads((ROOT / "serve" / "testdata" / "metrics-sample.json").read_text(encoding="utf-8"))
W = 100
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def visible(line):
    return ANSI.sub("", line)


class Detect(unittest.TestCase):
    """The ladder the terminal walks: truecolor -> 256 -> 16 -> nothing, and braille -> ... -> ASCII."""

    def test_colour_ladder(self):
        self.assertEqual(mo.color_depth({"TERM": "xterm-256color", "COLORTERM": "truecolor"}), "truecolor")
        self.assertEqual(mo.color_depth({"TERM": "xterm-24bit", "COLORTERM": "24bit"}), "truecolor")
        self.assertEqual(mo.color_depth({"TERM": "xterm-256color"}), "256")
        self.assertEqual(mo.color_depth({"TERM": "xterm"}), "16")
        self.assertEqual(mo.color_depth({"TERM": "linux"}), "16")

    def test_colour_floor(self):
        env = {"TERM": "xterm-256color", "COLORTERM": "truecolor"}
        self.assertEqual(mo.color_depth(env, plain=True), "none")             # --plain
        self.assertEqual(mo.color_depth(env, tty=False), "none")              # a pipe
        self.assertEqual(mo.color_depth({"TERM": "dumb"}), "none")            # a vintage terminal
        self.assertEqual(mo.color_depth({"TERM": ""}), "none")
        self.assertEqual(mo.color_depth({**env, "NO_COLOR": "1"}), "none")    # the NO_COLOR convention
        self.assertEqual(mo.color_depth({**env, "NO_COLOR": ""}), "truecolor")   # (... an EMPTY one is ignored)

    def test_charset_ladder(self):
        self.assertEqual(mo.charset({"LANG": "en_US.UTF-8"}), "braille")
        self.assertEqual(mo.charset({"PYTHONIOENCODING": "utf8"}), "braille")
        self.assertEqual(mo.charset({"LC_ALL": "C"}), "ascii")                # the vintage floor
        self.assertEqual(mo.charset({"LANG": "C"}, plain=True), "ascii")
        self.assertEqual(mo.charset({"LANG": "en_US.UTF-8"}, override="blocks"), "blocks")
        self.assertEqual(mo.charset(plain=True, override="braille"), "ascii")  # --plain beats every rung


class Graphs(unittest.TestCase):
    """Each rung of the graph ladder draws only its own characters, in the shape its rung has."""

    SERIES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]

    def test_braille_shape_and_alphabet(self):
        lines = mo.spark(self.SERIES, 12, "braille")
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(len(ln) == 12 for ln in lines))
        for ln in lines:
            for c in ln:
                self.assertTrue(c == " " or 0x2800 <= ord(c) <= 0x28FF, c)
        self.assertTrue(any(any(0x2800 <= ord(c) <= 0x28FF for c in ln) for ln in lines))
        self.assertTrue(lines[1].strip())                      # (the bottom dot rows carry the low values)

    def test_block_rungs(self):
        for gamut, alpha in (("blocks", mo.BLOCKS), ("halfblock", mo.HALF), ("ascii", mo.ASCII)):
            lines = mo.spark(self.SERIES, 10, gamut)
            self.assertEqual(len(lines), 1)
            self.assertEqual(len(lines[0]), 10)
            self.assertTrue(set(lines[0]) <= set(alpha + " "))                # (a zero reads as a gap)
        self.assertEqual(mo.spark(self.SERIES, 10, "blocks")[0][-1], "█")     # (the newest, at the top)

    def test_empty_series(self):
        self.assertEqual(mo.spark([], 10, "braille"), [])                    # (no activity, as the web sparkline)
        self.assertEqual(mo.spark([0, None, 0], 10, "ascii"), [])

    def test_resample(self):
        long = mo.spark(list(range(300)), 10, "blocks")                       # cut to the newest 10 samples
        self.assertEqual(long, mo.spark(list(range(290, 300)), 10, "blocks"))
        self.assertEqual(long[0][-1], "█")                                    # (the newest is the top value)
        short = mo.spark([4.0, 0.0], 8, "blocks")                             # stretched, nothing invented
        self.assertEqual(len(short[0]), 8)

    def test_bar(self):
        self.assertEqual(mo.bar(0.5, 10, "ascii"), "#####.....")
        self.assertEqual(mo.bar(1.0, 4, "braille"), "████")
        self.assertEqual(mo.bar(0.0, 4, "ascii"), "....")
        self.assertEqual(mo.bar(None, 4, "ascii"), "....")
        self.assertEqual(mo.bar(7.0, 4, "ascii"), "####")                     # (clamped)


class Theme(unittest.TestCase):
    def test_dialects(self):
        self.assertEqual(mo.Theme("none").paint("x", "acc"), "x")             # the plain floor emits nothing
        self.assertIn("\x1b[38;2;42;161;152m", mo.Theme("truecolor").paint("x", "acc"))
        self.assertIn("\x1b[38;5;37m", mo.Theme("256").paint("x", "acc"))
        self.assertEqual(mo.Theme("16").paint("x", "acc"), "\x1b[36mx\x1b[0m")
        self.assertEqual(mo.Theme("16").paint("x", "acc", bold=True), "\x1b[1;36mx\x1b[0m")
        self.assertIn("\x1b[0m", mo.Theme("256").paint("x"))                  # (every run is closed)

    def test_clip_keeps_escape_codes_whole(self):
        painted = mo.Theme("256").paint("hello", "acc")
        cut = mo.clip(painted + "world", 8)
        self.assertEqual(visible(cut), "hellowor")
        gone = mo.clip("abc" + painted, 3)                                    # (the word is cut...)
        self.assertEqual(visible(gone), "abc")
        self.assertIn("\x1b[0m", gone)                                        # (...the colour still closes)

    def test_clip_survives_a_dangling_escape(self):
        self.assertEqual(mo.clip("a\x1b[1", 5), "a\x1b[1")                    # (ESC with no m: no escape, no hang)
        self.assertEqual(visible(mo.clip("ab\x1b[31mcd", 3)), "abc")


class Renderers(unittest.TestCase):
    """Every card, against the fixed sample."""

    def render(self, color="none", gamut="ascii", height=None, m=SAMPLE):
        return mo.render_screen(m, "http://127.0.0.1:8080", mo.Caps(color, gamut), W, height)

    def test_plain_output_is_plain(self):
        out = self.render()
        self.assertNotIn("\x1b", out)
        out.encode("ascii")                                                   # the VT100 floor: pure ASCII

    def test_widths(self):
        for gamut in ("braille", "blocks", "halfblock", "ascii"):
            for line in self.render("256", gamut).splitlines():
                self.assertLessEqual(len(visible(line)), W, line)
        for width in (40, 20, 10):                       # (a card narrower than its title: the title is cut -
            for line in mo.section("a title far too long for this card", ["body"], mo.Caps(), width):
                self.assertLessEqual(len(visible(line)), width, line)   #  the border never outgrows the card)

    def test_now(self):
        out = self.render()
        self.assertIn("Reading 40,960 / 65,536 prompt tokens - 1,520 tok/s", out)
        self.assertIn("[writing high] 312 tok - 46.8 tok/s", out)             # (the chat's own priority and rate)
        self.assertIn("[queued low] waiting", out)
        self.assertIn("waits for a higher one", out)                          # (the R122 pause)
        self.assertIn("conversations: 4 (3 active, 1 idle)", out)
        self.assertIn("places: 8 slots x 262,144 - 108,856 / 2,097,152 positions", out)
        no_t = json.loads(json.dumps(SAMPLE))
        for c in no_t["live"]["chats"]:
            c["elapsed_s"] = None                          # (a chat with no elapsed figure yet: no dangling
        out_t = self.render(m=no_t)                        #  " - " at the end of the row, pause tag or not)
        self.assertNotIn(" - |", out_t)
        self.assertIn("waiting - 90,112 prompt (waits for a higher one) |", out_t)

    def test_speed(self):
        out = self.render()
        self.assertIn("Decode  ", out)
        self.assertIn("peak 61.3", out)
        self.assertIn("1,520", out)                                           # (the live prefill)
        self.assertIn("peak 2,110", out)
        self.assertIn("hit 91%", out)
        self.assertIn("served 42", out)

    def test_speed_graphs_follow_the_ladder(self):
        plain = self.render()
        self.assertTrue(any(set(ln.strip()) <= set(mo.ASCII) and ln.strip() for ln in plain.splitlines()))
        bra = self.render("256", "braille")
        self.assertGreaterEqual(sum(any(0x2800 <= ord(c) <= 0x28ff for c in ln) for ln in bra.splitlines()), 6)
        self.assertIn("\x1b[38;5;", bra)

    def test_no_activity_line(self):
        m = json.loads(json.dumps(SAMPLE))
        m["history"]["tok_s"] = [0] * 60
        m["history"]["prefill_tok_s"] = [0] * 60
        out = self.render(m=m)
        self.assertIn("(no decode in the last minute)", out)
        self.assertIn("(no read in the last minute)", out)

    def test_memory(self):
        out = self.render()
        self.assertIn("RAM ", out)
        self.assertIn("60.5 / 128.0 GB", out)
        self.assertIn("22.0 / 24.0 GB   RTX 4090", out)   # (gpu_map's used = total - free: it never sends `used`)
        self.assertIn("cache hit 91%", out)
        self.assertIn("slots 102/112", out)
        self.assertIn("from RAM 0.42/tok", out)
        self.assertIn("#", out)                                               # (a bar, ASCII rung)
        no_map = json.loads(json.dumps(SAMPLE))
        del no_map["gpu_map"]                                                 # (no VRAM lines: the card falls back
        self.assertIn("21.5 / 24.0 GB", self.render(m=no_map))                #  to hardware's gpu_mem_used/total)

    def test_gpus(self):
        """The one-card box: telemetry.sample() keeps its readings FLAT (gpu_util/gpu_power/...), no list."""
        self.assertNotIn("gpus", SAMPLE["hardware"])                          # (a list appears only with 2+ cards)
        out = self.render()
        self.assertIn("GPU0", out)
        self.assertIn("use 38%", out)
        self.assertIn("82.5/150 W", out)
        self.assertIn("61 C", out)
        self.assertIn("Gen4 x16", out)
        self.assertIn("use 1 min", out)
        hot = json.loads(json.dumps(SAMPLE))
        hot["hardware"]["gpu_temp"] = 91.0
        self.assertIn("91 C", self.render(m=hot))                             # (the reading itself is kept)
        no = json.loads(json.dumps(SAMPLE))
        no["hardware"] = {"cpu": 5.0, "ram_used": 8000000000, "ram_total": 16000000000}
        self.assertIn("no GPU readings", self.render(m=no))                   # (cpu/ram alone is not a GPU line)

    def test_gpus_multi(self):
        """With more than one card the telemetry carries its per-card gpus list (serve/telemetry.py:1040)."""
        m = json.loads(json.dumps(SAMPLE))
        m["hardware"]["gpus"] = [{"index": 0, "util": 38.0, "power": 82.5, "power_limit": 150.0, "temp": 61.0,
                                  "pcie_gen": 4, "pcie_gen_max": 4, "pcie_width": 16},
                                 {"index": 1, "util": 12.0, "power": 40.0, "power_limit": 150.0, "temp": 88.0,
                                  "pcie_gen": 4, "pcie_gen_max": 4, "pcie_width": 8}]
        out = self.render(m=m)
        self.assertIn("GPU0", out)
        self.assertIn("GPU1", out)
        self.assertIn("use 12%", out)                                         # (each card's own readings)
        self.assertIn("40.0/150 W", out)
        self.assertIn("88 C", out)

    def test_savings(self):
        out = self.render()
        self.assertIn("saved $12.42 vs API prices ($0.36 this start)", out)
        self.assertIn("182,944 read", out)
        unpriced = json.loads(json.dumps(SAMPLE))
        unpriced["savings"] = {"usd": 0, "start_usd": 0, "priced": False}
        self.assertIn("no reference price yet", self.render(m=unpriced))
        del unpriced["savings"]
        self.assertIn("tokens", self.render(m=unpriced))                      # (the tokens still show)

    def test_header(self):
        out = self.render()
        self.assertIn("GLM-5.3-Flash maya-m", out)
        self.assertIn("ctx 256K", out)
        self.assertIn("00:00:00 UTC", out)                                    # (the sample's own time, not the clock)

    def test_height_cuts_the_view(self):
        self.assertEqual(len(self.render(height=12).splitlines()), 12)

    def test_sparse_metrics_still_render(self):
        """An engine that reports little (no tiers, no gpu_map, no hardware) draws a card, never a crash."""
        for m in ({}, {"engine": {"model": "m"}},
                  {"engine": {"model": "m"}, "live": {"state": "idle"}, "hardware": {}, "savings": None}):
            out = self.render(m=m)
            self.assertIn("Saguaro monitor", out)
            self.assertIn("waiting for a request", out)


class Unloaded(unittest.TestCase):
    """The llama-swap gate: its probe, its answer's shape, and that off the card means NO metrics request."""

    def test_probe(self):
        self.assertIsNone(mo.swap_probe("http://127.0.0.1:8080"))
        self.assertIsNone(mo.swap_probe("http://127.0.0.1:8080/v1"))
        self.assertEqual(mo.swap_probe("http://h:1/upstream/gpt-oss/"), ("http://h:1/running", "gpt-oss"))
        self.assertEqual(mo.swap_probe("http://h:1/a/upstream/glm%205"), ("http://h:1/a/running", "glm 5"))

    def test_state(self):
        self.assertIsNone(mo.swap_state(None, "m"))
        self.assertIsNone(mo.swap_state({"models": []}, "m"))                 # (not its shape: no gate)
        self.assertEqual(mo.swap_state({"running": []}, "m"), "off")
        self.assertEqual(mo.swap_state({"running": [{"model": "m", "state": "ready"}]}, "m"), "ready")
        self.assertEqual(mo.swap_state({"running": [{"model": "m", "state": "loading"}]}, "m"), "loading")
        self.assertEqual(mo.swap_state({"running": [{"model": "x", "state": "ready"}]}, "m"), "off")

    def test_endpoints_never_wake(self):
        url = "http://h:1/upstream/m"
        self.assertEqual(mo.endpoints(url, "off"), ["http://h:1/running"])    # (no /metrics: it would load it)
        self.assertEqual(mo.endpoints(url, "loading"), ["http://h:1/running"])
        self.assertEqual(mo.endpoints(url, "ready"), ["http://h:1/running", url + "/metrics"])
        self.assertEqual(mo.endpoints(url + "/", "ready"), ["http://h:1/running", url + "/metrics"])
        self.assertEqual(mo.endpoints("http://127.0.0.1:8080", None), ["http://127.0.0.1:8080/metrics"])
        # behind the swap with NO gate (an older llama-swap, a refused key): poll as today, as cycle() does
        self.assertEqual(mo.endpoints(url, None), ["http://h:1/running", url + "/metrics"])
        # (a --url with a query string: the /metrics joins on the PATH, not behind the query)
        self.assertEqual(mo.endpoints("http://127.0.0.1:8080/?token=x", None), ["http://127.0.0.1:8080/metrics?token=x"])

    def test_cycle_gated(self):
        asked = []

        def fake(url, key=None, timeout=5.0):
            asked.append(url)
            return 200, {"running": [{"model": "other", "state": "ready"}]}   # (ours is not on the card)

        with mock.patch.object(mo, "get_json", fake):
            screen, wait, gate, err = mo.cycle("http://h:1/upstream/gpt-oss", None, mo.Caps(), W, 40, 1.0)
        self.assertEqual(asked, ["http://h:1/running"])                       # (/metrics was never touched)
        self.assertEqual(gate, "off")
        self.assertIn("not loaded", screen)
        self.assertGreaterEqual(wait, 5.0)
        self.assertIsNone(err)                                                # (the gate answered: --once exits 0)

    def test_cycle_ready(self):
        asked = []

        def fake(url, key=None, timeout=5.0):
            asked.append(url)
            if url.endswith("running"):
                return 200, {"running": [{"model": "gpt-oss", "state": "ready"}]}
            return 200, SAMPLE

        with mock.patch.object(mo, "get_json", fake):
            screen, _, gate, err = mo.cycle("http://h:1/upstream/gpt-oss", None, mo.Caps(), W, 40, 1.0)
        self.assertEqual(asked, ["http://h:1/running", "http://h:1/upstream/gpt-oss/metrics"])
        self.assertEqual(gate, "ready")
        self.assertIn("GLM-5.3-Flash", screen)
        self.assertIsNone(err)

    def test_cycle_no_gate_polls_as_today(self):
        """endpoints() must say what cycle() asks: an answer that is not llama-swap's shape is NO gate - the
        web's rule (serve/web/server.js) - so the metrics are polled beside the /running."""
        asked = []

        def fake(url, key=None, timeout=5.0):
            asked.append(url)
            return 200, {"models": []} if url.endswith("running") else SAMPLE

        with mock.patch.object(mo, "get_json", fake):
            screen, _, gate, err = mo.cycle("http://h:1/upstream/gpt-oss", None, mo.Caps(), W, 40, 1.0)
        self.assertIsNone(gate)
        self.assertEqual(asked, mo.endpoints("http://h:1/upstream/gpt-oss", None))
        self.assertIn("GLM-5.3-Flash", screen)
        self.assertIsNone(err)

    def test_cycle_401_says_how_to_answer_it(self):
        with mock.patch.object(mo, "get_json", lambda url, key=None, timeout=5.0: (401, None)):
            screen, _, _, err = mo.cycle("http://127.0.0.1:8080", None, mo.Caps(), W, 40, 1.0)
        self.assertIn("--key", screen)
        self.assertIn("401", err)


class Once(unittest.TestCase):
    """--once for pipes and scripts: the exit code says whether the server answered."""

    def run_once(self, get_json):
        with mock.patch.object(mo, "get_json", get_json), contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = mo.main(["--once", "--plain", "--url", "http://127.0.0.1:8080"])
        return rc, buf.getvalue()

    def test_answered_is_zero(self):
        rc, out = self.run_once(lambda url, key=None, timeout=5.0: (200, SAMPLE))
        self.assertEqual(rc, 0)
        self.assertIn("GLM-5.3-Flash", out)

    def test_did_not_answer_is_not_zero(self):
        self.assertEqual(self.run_once(lambda url, key=None, timeout=5.0: (500, None))[0], 1)
        self.assertEqual(self.run_once(lambda url, key=None, timeout=5.0: (401, None))[0], 1)
        self.assertEqual(self.run_once(lambda url, key=None, timeout=5.0: (200, "not json"))[0], 1)

        def down(url, key=None, timeout=5.0):
            raise mo.MonitorError("127.0.0.1:8080: refused")

        self.assertEqual(self.run_once(down)[0], 1)


class Key(unittest.TestCase):
    def test_read(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "key"
            p.write_text("  hunter2 \nsecond line ignored\n", encoding="utf-8")
            self.assertEqual(mo.read_key(str(p)), "hunter2")
            p.write_text("\n", encoding="utf-8")
            with self.assertRaises(mo.MonitorError):
                mo.read_key(str(p))
        with self.assertRaises(mo.MonitorError):
            mo.read_key(str(Path(d) / "nowhere"))


if __name__ == "__main__":
    unittest.main()
