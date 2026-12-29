"""serve/test_two_chats_default.py - two-chats-default-144 step 2's server-side half: a port no longer forces
--parallel 1 when nothing names a number.  A config's own value always wins (the args' --parallel / --batch /
--slots, or the config's "parallel" key); absent, the port leaves the host config's key out and serve/model_host.py
omits --parallel, so the host's own default decides - two chats where the plan has room for two at the full context,
else one, said in ONE start line (app/model_host/host_main.cpp).  The host's choice per family from the plan's
fixed figures is the C++ side's (app/model_host/tests/host_place_test.cpp's two_chats_default_cases, over the two
families with a CPU fixture pack) and the manager's card runs (REPORT-two-chats-default-144.md).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from serve import model_host, qfn_host  # noqa: E402
from serve.families import ds4, glm, hy4, ik2, ling, mm3  # noqa: E402
from serve.test_qfn_host import ARGS as QFN_ARGS, config as qfn_config  # noqa: E402


def without_flag(args: list, flag: str) -> list:
    """`args` without `flag` and its value (qfn's ARGS carry --batch 16; the default case names none)."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == flag:
            skip = True
            continue
        out.append(a)
    return out


class TwoChatsDefault(unittest.TestCase):
    def setUp(self):
        self.tmp: list[Path] = []

    def tearDown(self):
        for d in self.tmp:
            shutil.rmtree(d, ignore_errors=True)

    def folder(self) -> Path:
        d = Path(tempfile.mkdtemp())
        self.tmp.append(d)
        return d

    def check(self, out: dict, args: list, want: int | None):
        """The port's answer: `want` chats named (the config's own value) or the key left out (the host decides)."""
        line = model_host.host_args(out)
        self.assertTrue(model_host.is_model_host(out))
        self.assertNotIn("args", out)
        if want is None:
            self.assertNotIn("parallel", out)
            self.assertNotIn("--parallel", line)
        else:
            self.assertEqual(out["parallel"], want)
            self.assertEqual(line[line.index("--parallel") + 1], str(want))

    # -- the base() families (serve/families/host_port.py's shared reading) --------------------------------

    def base_family(self, mod, exe_name: str, pack_flag: str, pack: str) -> None:
        d = self.folder()
        (d / exe_name).write_bytes(b"x")
        (d / "saguaro-model").write_bytes(b"x " + mod.CARRIES)
        base = {"exe": str(d / exe_name), "backend": "cuda", "gpu": [0], "tokenizer": f"{pack}/tokenizer",
                "model_name": mod.SHOWN if hasattr(mod, "SHOWN") else "M", "installer": {}}
        plain = ["--serve", pack_flag, pack]
        # absent: the host's own default decides (two chats where the plan has room for two, else one)
        self.check(mod.to_host({**base, "args": plain}, plain), plain, None)
        # a config's own value wins: the args' --parallel
        val = plain + ["--parallel", "3"]
        self.check(mod.to_host({**base, "args": val}, val), val, 3)
        # ... and the config's own "parallel" key (no --parallel in the args)
        self.check(mod.to_host({**base, "args": plain, "parallel": 5}, plain), plain, 5)

    def test_glm(self):
        self.base_family(glm, "saguaro-glm", "--glm-pack", "/m/pack")

    def test_ds4(self):
        self.base_family(ds4, "maya-ds4", "--pack", "/m/maya-ds4")

    def test_hy4(self):
        self.base_family(hy4, "saguaro-hy4", "--pack", "/m/saguaro-hy4")

    def test_mm3(self):
        self.base_family(mm3, "saguaro-mm3", "--pack", "/m/saguaro-mm3")

    # -- the families with their own reading ------------------------------------------------------------------

    def test_ik2(self):
        d = self.folder()
        (d / "saguaro-ik2").write_bytes(b"x")
        (d / "saguaro-model").write_bytes(b"x " + ik2.CARRIES)
        base = {"exe": str(d / "saguaro-ik2"), "backend": "cuda", "gpu": [0], "tokenizer": "/m/t",
                "model_name": "Inkling-2-Mini", "installer": {"family": "ik2"}}
        plain = ["--model", "/m/i.gguf"]
        self.check(ik2.to_host({**base, "args": plain}, plain), plain, None)
        val = plain + ["--parallel", "2"]
        self.check(ik2.to_host({**base, "args": val}, val), val, 2)
        self.check(ik2.to_host({**base, "args": plain, "parallel": 4}, plain), plain, 4)

    def test_ling(self):
        d = self.folder()
        (d / "saguaro-ling").write_bytes(b"x")
        (d / "saguaro-model").write_bytes(b"x " + ling.CARRIES)
        base = {"exe": str(d / "saguaro-ling"), "backend": "cuda", "gpu": [0], "tokenizer": "/m/t",
                "model_name": "Ling-3.2-air", "installer": {"family": "ling"}}
        plain = ["--gguf", "/m/l.gguf"]
        self.check(ling.to_host({**base, "args": plain}, plain), plain, None)
        val = plain + ["--parallel", "4"]
        self.check(ling.to_host({**base, "args": val}, val), val, 4)
        self.check(ling.to_host({**base, "args": plain, "parallel": 2}, plain), plain, 2)

    def test_qfn(self):
        # qfn's own reading: --batch / --slots / the config's "parallel"; the single-card setup writes none of
        # them, so the host's default decides there (the several-cards setup's 2 is a config value and wins)
        no_batch = without_flag(QFN_ARGS, "--batch")
        d = self.folder()
        (d / "saguaro-model").write_bytes(b"x " + qfn_host.CARRIES)
        self.check(qfn_host.to_host(qfn_config(host_exe=str(d / "saguaro-model"), parallel=None), no_batch, d),
                   no_batch, None)
        self.check(qfn_host.to_host(qfn_config(host_exe=str(d / "saguaro-model")), QFN_ARGS, d), QFN_ARGS, 16)
        self.check(qfn_host.to_host(qfn_config(host_exe=str(d / "saguaro-model"), parallel=None),
                                    no_batch + ["--batch", "7"], d), no_batch + ["--batch", "7"], 7)


if __name__ == "__main__":
    unittest.main()