"""tools/qwen4/test_qwen4_tools.py - the synthetic Qwen4 generator and the cross-check script, CPU only: a tiny file
of the full layout reads back (geometry keys, every tensor's size), the template copy keeps the tokenizer, the
cross-check's dry run and its row comparison."""
from __future__ import annotations

import io
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

import importlib.util

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crosscheck  # noqa: E402
import make_synthetic as ms  # noqa: E402
import readpipe_check as rpc  # noqa: E402

# engines/qfn's reader under a name of its own: on sys.path as "gguf_reader" it shadowed tools/gguf_reader.py for
# the rest of the suite (saguaro.incomplete's header_end)
_spec = importlib.util.spec_from_file_location("qfn_gguf_reader",
                                               HERE.parents[1] / "engines" / "qfn" / "tools" / "gguf_reader.py")
_qfn_reader = sys.modules["qfn_gguf_reader"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_qfn_reader)
GGUFFile = _qfn_reader.GGUFFile


class Synthetic(unittest.TestCase):
    def test_tiny_reads_back(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            p = ms.write(pathlib.Path(d), ms.Dims(True), None, 1, 0.5, False)
            f = GGUFFile(p)
        m = f.metadata
        self.assertEqual(m["general.architecture"], "qwen4exp")
        self.assertEqual(m["qwen4exp.attention.indexer.key_length"], 256)
        self.assertEqual(m["qwen4exp.ple.layers"], [1])
        self.assertEqual(len(m["qwen4exp.ple.head_vocab_sizes"]), 16)
        self.assertEqual(m["qwen4exp.ple.head_offsets"][1], m["qwen4exp.ple.head_vocab_sizes"][0])
        names = {t.name: t for t in f.tensors}
        self.assertIn("blk.3.indexer.q_proj.weight", names)
        self.assertEqual(names["blk.3.indexer.q_proj.weight"].shape, [256, 4 * 256])
        self.assertIn("blk.1.ple_key.weight", names)
        self.assertNotIn("blk.0.attn_q.weight", names)
        for t in f.tensors:
            self.assertIsNotNone(t.expected_bytes(), t.name)
        offs = sorted(t.offset for t in f.tensors)
        self.assertTrue(all(o % 32 == 0 for o in offs))

    def test_template_keeps_the_tokenizer(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            tpl = ms.write(pathlib.Path(d) / "a", ms.Dims(True), None, 1, 0.5, False)
            p = ms.write(pathlib.Path(d) / "b", ms.Dims(True), tpl, 2, 0.5, False)
            f = GGUFFile(p)
        self.assertEqual(len(f.metadata["tokenizer.ggml.tokens"]), 512)
        self.assertEqual(f.metadata["qwen4exp.expert_count"], 16)

    def test_mtp_block(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            p = ms.write(pathlib.Path(d), ms.Dims(True), None, 1, 0.5, False, mtp=True)
            f = GGUFFile(p)
        self.assertEqual(f.metadata["qwen4exp.block_count"], 9)
        self.assertEqual(f.metadata["qwen4exp.nextn_predict_layers"], 1)
        self.assertEqual(len(f.metadata["qwen4exp.attention.compress_ratios"]), 9)
        names = {t.name: t for t in f.tensors}
        self.assertEqual(names["blk.8.nextn.eh_proj.weight"].shape, [512, 256])
        self.assertEqual(names["blk.8.nextn.hnorm.weight"].shape, [256, 4])
        self.assertIn("blk.8.indexer.q_proj.weight", names)

    def test_full_size_dry_run(self):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(ms, "read_template_kv", return_value=[]):
            ms.write(pathlib.Path("/nonexistent"), ms.Dims(False), pathlib.Path("/x.gguf"), 1, 0.5, True)
        self.assertIn("48 layers, hidden 2560, indexer 16 x 256, 512 experts top-10", out.getvalue())


class Crosscheck(unittest.TestCase):
    def test_compare(self):
        a = np.zeros((3, 10), np.float32)
        a[:, 2] = 5.0
        b = a.copy()
        b[1, 3] = 0.01
        r = crosscheck.compare(a, b)
        self.assertEqual(r["rows"], 3)
        self.assertIsNone(r["first_divergence"])
        self.assertLess(r["kl_mean"], 1e-4)
        b[2, 7] = 9.0
        self.assertEqual(crosscheck.compare(a, b)["first_divergence"], 2)

    def test_referee(self):
        rng = np.random.default_rng(1)
        ref = rng.normal(size=(4, 50)).astype(np.float32)
        near = ref + 0.01 * rng.normal(size=ref.shape).astype(np.float32)
        far = ref + 1.0 * rng.normal(size=ref.shape).astype(np.float32)
        rt, c_near, c_far = crosscheck.referee(ref, near), crosscheck.referee(ref, near), crosscheck.referee(ref, far)
        self.assertEqual(rt["rows"], 4)
        self.assertLess(rt["kl_mean"], 1e-3)
        self.assertTrue(crosscheck.referee_ok(c_near, rt))
        self.assertFalse(crosscheck.referee_ok(c_far, rt))
        self.assertTrue(crosscheck.referee_ok(c_near, c_far))   # closer to llama.cpp than the runtime: a pass

    def test_compiled_command_is_pinned(self):
        a = mock.Mock(model=pathlib.Path("/m/x.gguf"), pack=pathlib.Path("/p"), q36=pathlib.Path("q36"),
                      qfn=pathlib.Path("qfn"), gen=4, pcie_frac=0.3, expert_profile=pathlib.Path("/w/prof.bin"),
                      run_profile=pathlib.Path("/w/prof-run.bin"))
        _, qfn = crosscheck.commands(a, [1, 2, 3], pathlib.Path("a"), pathlib.Path("b"))
        self.assertEqual(qfn[qfn.index("--pcie-frac") + 1], "0.3")
        self.assertEqual(qfn[qfn.index("--adapt-swaps") + 1], "0")
        self.assertEqual(qfn[qfn.index("--expert-profile") + 1], "/w/prof-run.bin")

    def test_dry_run(self):
        out = io.StringIO()
        argv = ["crosscheck.py", "--model", "/m/x.gguf", "--pack", "/nonexistent/pack", "--dry-run", "--lens", "8,2100",
                "--mtp"]
        with mock.patch.object(sys, "argv", argv), redirect_stdout(out):
            self.assertEqual(crosscheck.main(), 0)
        s = out.getvalue()
        self.assertIn("iq_pack.py", s)
        self.assertIn("SAGUARO_QWEN4_PATH=runtime", s)
        self.assertIn("--dump-full-logits", s)
        self.assertIn("--dump-logits", s)
        self.assertIn("2100 ids", s)
        self.assertIn("mtp_from_gguf.py", s)


class EngineRule(unittest.TestCase):
    """crosscheck.qfn_args_problem mirrors generate.cpp's native-pack rule; the rule's line must still be the one mirrored."""
    def test_the_rule_is_the_engines(self):
        src = (HERE.parents[1] / "engines" / "qfn" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8")
        self.assertIn("if (o.native_preset.empty() || o.spec < 2 || o.keep_canonical ||", src)
        self.assertIn("(o.prefill_chunk <= 0 && o.tokens.size() > 1)) {", src)

    def test_the_commands_pass_it(self):
        a = mock.Mock(model=pathlib.Path("/m/x.gguf"), pack=pathlib.Path("/p"), q36=pathlib.Path("q36"),
                      qfn=pathlib.Path("qfn"), gen=4)
        _, qfn = crosscheck.commands(a, [1, 2, 3], pathlib.Path("a"), pathlib.Path("b"))
        self.assertEqual(crosscheck.qfn_args_problem(qfn, True), "")
        bare = [x for x in qfn]
        i = bare.index("--spec")
        del bare[i:i + 2]
        self.assertIn("--spec", crosscheck.qfn_args_problem(bare, True))
        j = qfn.index("--prefill")
        self.assertIn("--prefill", crosscheck.qfn_args_problem(qfn[:j] + qfn[j + 2:], True))


if __name__ == "__main__":
    unittest.main()


class ReadpipeBeside(unittest.TestCase):
    """readpipe_check's beside baseline: the slots' steady speed, not the first tokens after the admissions."""

    def test_waits_for_warm_slots_and_a_full_window(self):
        # three slots from t=10 at 40 tok/s each
        times = {s: [10.0 + i / 40.0 for i in range(1, 2001)] for s in range(3)}
        self.assertIsNone(rpc.steady_rate(times, 10.0, 64, 8.0, 12.0))   # (warm at 11.6: no whole window yet)
        rate, lo = rpc.steady_rate(times, 10.0, 64, 8.0, 20.0)
        self.assertAlmostEqual(lo, 12.0)
        self.assertAlmostEqual(rate, 40.0, delta=0.2)

    def test_old_baseline_shape(self):
        # 20 tokens a slot within 0.5 s: the old 5 s window gave ~4 tok/s; the steady rule waits instead
        times = {s: [10.0 + i * 0.025 for i in range(1, 21)] for s in range(3)}
        self.assertIsNone(rpc.steady_rate(times, 10.0, 64, 8.0, 10.6))

    def test_first_diff(self):
        self.assertIsNone(rpc.first_diff([1, 2, 3], [1, 2, 3, 4]))
        self.assertEqual(rpc.first_diff([1, 2, 3], [1, 5, 3]), 1)

    def test_arms(self):
        self.assertEqual(rpc.OLD["SAGUARO_Q36_READ_BESIDE"], "0")
        self.assertEqual(rpc.BESIDE_ARMS["between"][1], {"SAGUARO_Q36_READ_BESIDE": "0"})
