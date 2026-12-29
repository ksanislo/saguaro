#!/usr/bin/env python3
"""A model in several parts gives the single file's logits, bit for bit: the tiny fixture cut in three as gguf-split
cuts (the first part the metadata alone), read from any part's name, its experts from the drive as well."""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools.nemochonk.gguf import Reader, Writer  # noqa: E402

RUN = FIXTURES = None


def cut(src: pathlib.Path, out: pathlib.Path, names: list, count_in_2=None) -> list:
    """src's tensors over len(names) parts in `out`; names[i]: part i's tensor names (count_in_2: the tensor count
    part 2 names, when it is another model's)."""
    r = Reader(src)
    paths = []
    for i, part in enumerate(names):
        w = Writer()
        if i == 0:
            for k, (tn, v) in r.meta.items():
                w.add(k, v, tn)
        w.add("split.no", i, "u16")
        w.add("split.count", len(names), "u16")
        w.add("split.tensors.count", count_in_2 if i == 1 and count_in_2 else len(r.tensors), "i32")
        for n in part:
            t = r.tensors[n]
            w.add_tensor(n, t.shape, t.type_name, r.loader(n))
        paths.append(w.write(out / f"m-{i + 1:05d}-of-{len(names):05d}.gguf"))
    return paths


class Split(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = pathlib.Path(t.name)
        self.single = FIXTURES / "tiny-mx.blk.gguf"
        names = list(Reader(self.single).tensors)
        # (every other tensor: a block's up and down experts in different parts)
        self.parts = cut(self.single, self.dir, [[], names[::2], names[1::2]])
        (self.dir / "tokens").write_text(" ".join(str(i % 50 + 1) for i in range(40)))

    def run_pack(self, pack, *flags, tier="0"):
        out = self.dir / "logits"
        out.unlink(missing_ok=True)
        r = subprocess.run([str(RUN), "--pack", str(pack), "--tokens", str(self.dir / "tokens"), "--logits", str(out),
                            *flags], capture_output=True, text=True, env={**os.environ, "SAGUARO_NC_EXPERT_TIER": tier})
        return r, out.read_bytes() if out.exists() else b""

    def test_the_same_logits(self):
        drive = ("--vram-experts", "0", "--ram-experts", "0")
        for flags, tier in (((), "0"), (drive, "0"), (("--vram-experts", "0"), "1")):
            r, want = self.run_pack(self.single, *flags, tier=tier)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(want)
            for p in self.parts:                          # (any part's name opens the set)
                r, got = self.run_pack(p, *flags, tier=tier)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(got, want, (p.name, flags, tier))

    def test_a_missing_part_is_named(self):
        self.parts[2].unlink()
        r, _ = self.run_pack(self.parts[0])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("part 3 of 3 is missing", r.stderr)

    def test_the_drafter_in_a_file_of_its_own(self):          # (UD-Q8_K_XL as published: the parts + an MTP file)
        trunk, mtp = FIXTURES / "tiny-mx.trunk.gguf", FIXTURES / "tiny-mx.mtp.blk.gguf"
        names = list(Reader(trunk).tensors)
        parts = cut(trunk, self.dir, [[], names[::2], names[1::2]])
        r, want = self.run_pack(trunk, "--mtp", str(mtp))
        self.assertEqual(r.returncode, 0, r.stderr)
        r, got = self.run_pack(parts[1], "--mtp", str(mtp))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(want)
        self.assertEqual(got, want)

    def test_another_models_part(self):
        names = list(Reader(self.single).tensors)
        parts = cut(self.single, self.dir, [[], names[::2], names[1::2]], count_in_2=7)
        r, _ = self.run_pack(parts[0])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("-00002-of-00003.gguf says 7", r.stderr)

    def test_a_part_in_anothers_place(self):
        self.parts[1].write_bytes(self.parts[2].read_bytes())
        r, _ = self.run_pack(self.parts[0])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("its name part 2 of 3", r.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-bin", required=True)
    ap.add_argument("--fixtures", required=True)
    a, rest = ap.parse_known_args()
    RUN, FIXTURES = pathlib.Path(a.run_bin), pathlib.Path(a.fixtures)
    unittest.main(argv=[sys.argv[0], *rest])
