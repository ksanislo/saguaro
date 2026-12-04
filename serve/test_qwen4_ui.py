"""serve/test_qwen4_ui.py - a Qwen4 model in the server's naming and the web app: its config read as QFN's engine
(the batch driver) with its own name on /health and the Monitor (model_name_pretty / model_quant), the page's model
words ("Qwen4 35B A3B") and its thinking levels (Off / Low / High / XHigh, High the default) - not Qwen3.8's.

    python -m unittest serve.test_qwen4_ui
"""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve import gpu_map
from serve import models as M
from serve import server
from serve.frontend import ChatTemplate
from serve.test_new_engines_ui import NODE_STUBS, info_of

import maya_quants

ROOT = Path(__file__).resolve().parents[1]
CFG = {"exe": "/s/build/qfn/saguaro-qfn", "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL", "args": ["--pack", "/m/pack"],
       "installer": {"family": "qfn", "engine": "saguaro-qfn", "qwen4_model": "35b-a3b", "qwen4_quant": "ud-q4_k_xl",
                     "quant": "UD-Q4_K_XL"}}

Q36_SRC = (ROOT / "engines" / "qfn" / "src" / "qwen35" / "q36_engine.cu").read_text(encoding="utf-8")
# Qwen4-35B-A3B: 40 layers x 256 routed experts = 10240, hybrid across the 4x T4 box - 2048 of them held in VRAM
# slots, the CPU pool the rest (the tiers disjoint, the Experts bar summing to 100%).  The lines q36_engine.cu prints
# at READY (the INFO pair, one VRAM line per card) and per decode window (the STAT), in its exact formats.
Q36_KIND = "INFO engine_kind=qfn experts=10240 vram_slots=2048 vram_gb=1.6 ram_slots=8192 ram_gb=6.4"
Q36_LAYOUT = "INFO expert_slots=2048 expert_cache_mib=1638 hybrid=1 split_gpus=4 head_split=1 pipe_lanes=4"
Q36_VRAM = ("VRAM dev=0 pci=0000:01:00.0 total=16106127360 free=2147483648 weights=3221225472 pool=429496729 "
            "slots=512 ctx=65536 layers=0-9")
Q36_STAT = ("STAT vram_hit=0.6200 ram_fetch=2.100 disk=0.000 promo=0.300 vram_used=2048 vram_slots=2048 "
            "ram_used=8192 ram_gb=6.4 vram_gb=1.6 disk_gb=0.0 active=2")


class Naming(unittest.TestCase):
    def test_config(self):
        self.assertEqual(server.engine_kind(CFG), "batch")
        self.assertEqual(maya_quants.family_of(CFG), "qfn")
        self.assertEqual(maya_quants.display_names(CFG), ("Qwen4 35B A3B", "UD-Q4_K_XL"))
        self.assertEqual(maya_quants.config_label(CFG), "Qwen4-35B-A3B · UD-Q4_K_XL")
        self.assertEqual(M.quant_label(CFG, Path("saguaro-qwen4-35b-a3b-ud-q4_k_xl.json")), "UD-Q4_K_XL")
        self.assertEqual(maya_quants.model_defaults(CFG)[1], "high")
        self.assertIn("qfn", server.LOAD_MILESTONES)                   # (its engine's load lines)

    def test_mac_metal_config_takes_the_batch_driver(self):
        # the Mac's engine speaks q36's batch lines (SAVE / RESTORE, BGEN): its arch, not its exe name, picks the driver
        mac = {**CFG, "exe": "/s/src/metal/qwen4/build/saguaro-qwen4-metal", "arch": "qwen4exp", "backend": "metal"}
        self.assertEqual(server.engine_kind(mac), "batch")
        self.assertEqual(server.engine_kind({**mac, "arch": "glm5"}), "line")
        self.assertEqual(server.engine_kind({"exe": "C:/s/saguaro-qfn.exe"}), "batch")
        self.assertIsNone(server.engine_kind({"arch": "qwen4exp"}))

    def test_no_live_turbo_when_the_engine_says_turbo_0(self):
        tok = server.ByteTokenizer()
        from serve.frontend import ChatTemplate
        svc = server.Service(server.MockEngine(tok, "x", max_context=4096), tok,
                             ChatTemplate(server.ROOT / "serve/chat_template.jinja"))
        svc.engine_kind, svc.model_name_pretty, svc.turbo_path = "qfn", "Qwen4 35B A3B", None
        self.assertIsNone(svc.no_live_turbo())                       # (QFN's engine: Turbo as before)
        svc.engine.info = {"turbo": 0, "mtp": 3}                     # q36's INFO line
        self.assertEqual(svc.no_live_turbo(), "Qwen4 35B A3B")
        with self.assertRaises(ValueError) as e:
            svc.set_turbo_default({"drop": 2})
        self.assertIn("Qwen4 35B A3B's engine has none", str(e.exception))
        self.assertEqual(server.speculation_modes(svc.engine.info), ["MTP"])
        src = (server.ROOT / "engines/qfn/src/qwen35/q36_engine.cu").read_text(encoding="utf-8")
        self.assertIn('"INFO context=%d kv=%s kv_resident=%lld kv_bytes_token=%llu mtp=%d turbo=0 engine=%s\\n"', src)

    def test_keeps_a_cut_read_only_when_the_engine_says_so(self):
        cls = server._qfn_engine_class()
        e = object.__new__(cls)
        e.spawn, e.ready_words = ("/s/saguaro-qfn", []), ("stop",)   # QFN keeps it without the word
        self.assertTrue(e.keeps_stopped_read)
        e.spawn, e.ready_words = ("/s/saguaro-qwen4-metal", []), ("stop", "pause", "keepread")
        self.assertTrue(e.keeps_stopped_read)
        e.ready_words = ("stop",)                                     # another engine that does not say it: the read runs on
        self.assertFalse(e.keeps_stopped_read)


class Qwen4MonitorFacts(unittest.TestCase):
    """PLAN-m2-qwen4-monitor-facts: a sample of q36's lines fed to its driver, then to a Service - every field the
    Monitor's Experts card reads for a Qwen4 runtime engine (engine_kind, the routed experts and their split, the
    hybrid share, the per-card VRAM line, the STAT's tiers).  No GPU, no process."""

    class FakeProc:
        def __init__(self, lines):
            self.stdout = iter(lines)

        def kill(self):
            pass

    def driver(self, lines):
        cls = server._qfn_engine_class()
        eng = object.__new__(cls)                               # (the real driver, its real _pump, a fake engine)
        eng.info, eng.vram, eng.vlen_lines = {}, [], None
        eng.lines, eng.slot_q, eng.log = queue.Queue(), [], None
        eng.proc = self.FakeProc(lines)
        eng._pump()
        return eng

    def test_the_lines_are_the_formats_q36_engine_prints(self):
        """The fixtures above are the formats q36_engine.cu prints - the INFO pair, the VRAM line and the STAT - and
        the head split and the pipelined lanes are the optional suffixes the layout line carries when they are on."""
        self.assertIn('"INFO engine_kind=qfn experts=%lld vram_slots=%lld vram_gb=%.1f ram_slots=%lld ram_gb=%.1f\\n"',
                      Q36_SRC)
        self.assertIn('"INFO expert_slots=%lld expert_cache_mib=%lld hybrid=%d split_gpus=%d%s%s\\n"', Q36_SRC)
        self.assertIn('" pipe_lanes=%d"', Q36_SRC)                       # (the pipelined lanes, when on)
        self.assertIn('" head_split=1"', Q36_SRC)                        # (the head split, when on)
        self.assertIn('"VRAM dev=%d pci=%s total=%llu free=%llu weights=%llu pool=%llu slots=%lld ctx=%d "', Q36_SRC)
        self.assertIn('"layers=%lld-%lld\\n"', Q36_SRC)
        self.assertIn('"STAT vram_hit=%.4f ram_fetch=%.3f disk=0.000 promo=%.3f vram_used=%lld vram_slots=%lld "',
                      Q36_SRC)
        self.assertIn('"ram_used=%lld ram_gb=%.1f vram_gb=%.1f disk_gb=0.0 active=%d\\n"', Q36_SRC)

    def test_driver_reads_them_into_the_engines_facts(self):
        eng = self.driver([Q36_KIND, Q36_LAYOUT, Q36_VRAM, Q36_STAT])
        self.assertEqual(eng.info["engine_kind"], "qfn")
        self.assertEqual((eng.info["experts"], eng.info["vram_slots"], eng.info["ram_slots"]), (10240, 2048, 8192))
        self.assertEqual((eng.info["expert_slots"], eng.info["expert_cache_mib"]), (2048, 1638))
        self.assertEqual((eng.info["hybrid"], eng.info["split_gpus"]), (1, 4))
        self.assertEqual((eng.info["head_split"], eng.info["pipe_lanes"]), (1, 4))   # (the split's own words)
        self.assertEqual(len(eng.vram), 1)                          # (the VRAM line diverted to the card's map)
        self.assertEqual((eng.vram[0]["dev"], eng.vram[0]["slots"], eng.vram[0]["layers"]), (0, 512, [0, 9]))
        self.assertEqual((eng.stat["vram_hit"], eng.stat["ram_fetch"], eng.stat["promo"], eng.stat["disk"]),
                         (0.62, 2.1, 0.3, 0.0))
        self.assertEqual((eng.stat["vram_used"], eng.stat["ram_used"]), (2048.0, 8192.0))
        self.assertEqual((eng.stat["vram_gb"], eng.stat["ram_gb"], eng.stat["disk_gb"]), (1.6, 6.4, 0.0))
        self.assertEqual(len(eng.stat_history), 1)

    def test_metrics_passes_every_field_the_page_reads(self):
        eng = self.driver([Q36_KIND, Q36_LAYOUT, Q36_VRAM, Q36_STAT])
        q4 = SimpleNamespace(max_context=65536, info=dict(eng.info), vram=[gpu_map.parse(Q36_VRAM)],
                             multi=0, batch=8, proc=SimpleNamespace(pid=4242), progress=None,
                             stat=eng.stat, stat_history=list(eng.stat_history))
        m = server.Service(q4, server.ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja")).metrics()
        json.dumps(m)                                        # (every field serialises into /metrics)
        self.assertEqual(m["engine"]["engine_kind"], "qfn")
        self.assertEqual(m["engine"]["experts"], 10240)       # (the Experts card's total)
        self.assertEqual((m["engine"]["vram_slots"], m["engine"]["expert_slots"]), (2048, 2048))
        self.assertEqual((m["engine"]["hybrid"], m["engine"]["split_gpus"]), (1, 4))
        self.assertEqual((m["engine"]["head_split"], m["engine"]["pipe_lanes"]), (1, 4))
        self.assertEqual(m["tiers"]["now"]["promo"], 0.3)     # (the qfn tiles: Promoted, From RAM, From SSD)
        self.assertEqual(m["tiers"]["now"]["ram_fetch"], 2.1)
        self.assertEqual(m["tiers"]["history"]["vram_hit"], [0.62])
        self.assertIsNotNone(m["gpu_map"])                    # (the per-card map from the VRAM line)
        self.assertEqual((m["gpu_map"][0]["dev"], m["gpu_map"][0]["slots"], m["gpu_map"][0]["layers"]), (0, 512, [0, 9]))


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Page(unittest.TestCase):
    def node(self, body):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text(NODE_STUBS + body, encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()], capture_output=True,
                               encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_levels_and_names(self):
        got = self.node("""
const st = await import(web + "/state.js"), lib = await import(web + "/lib.js");
const out = {};
for (const model of ["Qwen4-35B-A3B-UD-Q4_K_XL", "qwen4-27b", "qwen3.8-flash-next", "Qwen3.8-Flash-Next-UD-Q4_K_XL"]) {
  st.setFamily(model);
  out[model] = {family: st.familyOf(model), levels: st.LEVELS.map((l) => l.id), dflt: st.DEFAULTS.thinking,
                logo: (lib.modelLogo(model) || {}).src || null, name: lib.modelName(model)};
}
console.log(JSON.stringify(out));""")
        q4 = got["Qwen4-35B-A3B-UD-Q4_K_XL"]
        self.assertEqual((q4["family"], q4["levels"], q4["dflt"]), ("qwen4", ["none", "low", "high", "xhigh"], "high"))
        self.assertEqual(q4["logo"], "web/logo-qwen.svg")
        self.assertEqual(got["qwen4-27b"]["name"], "Qwen4 27B")
        self.assertEqual(got["qwen4-27b"]["family"], "qwen4")
        self.assertEqual(got["qwen3.8-flash-next"]["family"], "qfn")   # (Qwen3.8 keeps its three efforts)
        self.assertEqual(got["qwen3.8-flash-next"]["levels"], ["low", "medium", "xhigh"])
        self.assertEqual(got["qwen3.8-flash-next"]["name"], "Qwen3.8 Flash Next")

    def test_monitor_qwen4_experts_card(self):
        # q36's INFO + STAT through the page's tierSet / tierShares: the Experts card's bar (the VRAM and RAM shares
        # and their GiB, nothing on the SSD) and the qfn tiles its STAT fills (Promoted, From RAM, From SSD per token)
        # - the card a Qwen4 runtime engine's Monitor showed empty before PLAN-m2-qwen4-monitor-facts
        eng = info_of(Q36_KIND)
        stat = {k: float(v) for k, v in info_of(Q36_STAT).items()}
        got = self.node(f"""
const sv = await import(web + "/server.js"), mon = await import(web + "/monitor.js");
const eng = {json.dumps(eng)}, n = {json.dumps(stat)};
console.log(JSON.stringify({{
  set: mon.tierSet(eng).map((x) => [x.key, n[x.key]]),
  shares: sv.tierShares(n, eng),
  has: mon.hasExpertTiers({{now: n}}, eng)}}));""")
        self.assertEqual(got["set"], [["promo", 0.3], ["ram_fetch", 2.1], ["disk", 0.0]])
        s = got["shares"]
        self.assertEqual((s["vu"], s["ru"], s["total"], s["disk"]), (2048, 8192, 10240, 0))   # (nothing on the SSD)
        self.assertEqual((s["vramGb"], s["ramGb"], s["diskGb"]), (1.6, 6.4, 0.0))
        self.assertTrue(got["has"])                              # (the Experts card has tier readings to report)


if __name__ == "__main__":
    unittest.main()
