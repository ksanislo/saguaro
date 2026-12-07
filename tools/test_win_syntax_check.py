"""tools/win_syntax_check.py: the clang command lines it builds for the Windows cross check (CUDA host, .cu host side,
HIP host side for engines/qfn and the top project), the files the AMD build skips, which files a bare run, --all,
--targets or the FILE arguments (a directory: everything under it) pick from any project's compile database, and -
with SAGUARO_WIN_SYNTAX set to "<xwin splat dir>:<clang>" - a live check of a small source against the MSVC headers
(skipped without).

    python -m unittest tools.test_win_syntax_check -v
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import win_syntax_check as W  # noqa: E402

REPO = W.REPO


def entry(f, cmd):
    return {"directory": "/b", "file": f, "command": cmd}


class Flags(unittest.TestCase):
    def test_keeps_includes_defines_std_isa_drops_linux_toolkit_and_march(self):
        e = entry("x.cpp", "/usr/bin/c++ -DA=1 -I/inc -isystem /usr/local/cuda-13.1/targets/x86_64-linux/include "
                           "-isystem /other -O3 -std=c++20 -march=native -mavx2 -Wall -o x.o -c x.cpp")
        self.assertEqual(W.flags_of(e), ["-DA=1", "-I/inc", "-isystem", "/other", "-std=c++20", "-mavx2"])

    def test_nvcc_line(self):
        e = entry("k.cu", '/usr/local/cuda/bin/nvcc -forward-unknown-to-host-compiler -DV=\\"1\\" -I/inc -O3 '
                          '"--generate-code=arch=compute_75,code=[compute_75,sm_75]" -x cu -c k.cu -o k.o')
        self.assertEqual(W.flags_of(e), ['-DV="1"', "-I/inc"])


class Commands(unittest.TestCase):
    sysinc = [Path("/r/include"), Path("/x/crt/include")]

    def test_cpp_targets_windows_msvc(self):
        f = str(REPO / "engines/qfn/src/core/layer.cpp")
        c = W.command(f, entry(f, "c++ -I/i -c x"), "clang", self.sysinc)
        self.assertEqual(c[0], "clang")
        for x in ("--target=x86_64-pc-windows-msvc", "-fms-compatibility", "-fsyntax-only", "-nostdinc"):
            self.assertIn(x, c)
        self.assertEqual(c[-1], f)
        self.assertIn("/x/crt/include", c)
        self.assertNotIn("cuda", c)

    def test_cu_host_side(self):
        f = str(REPO / "engines/qfn/src/core/pinned.cu")
        c = W.command(f, entry(f, "nvcc -I/i -x cu -c x"), "clang", self.sysinc, cuda=Path("/cuda"))
        self.assertIn("--cuda-host-only", c)
        self.assertIn("--cuda-path=/cuda", c)

    def test_qfn_hip_forces_its_three_shims(self):
        f = str(REPO / "engines/qfn/src/program/generate.cpp")
        c = W.command(f, entry(f, "c++ -c x"), "clang", self.sysinc, hip=Path("/rocm"))
        forced = [c[i + 1] for i, x in enumerate(c) if x == "-include"]
        self.assertEqual([Path(p).name for p in forced], ["hip_qfn_pre.h", "cuda_runtime.h", "hip_qfn_post.h"])
        self.assertIn("-DSAGUARO_USE_HIP=1", c)
        self.assertNotIn("--offload-host-only", c)   # (a .cpp: host C++ with the HIP headers)

    def test_qfn_hip_ggml_side_takes_no_shims(self):
        f = str(REPO / "engines/qfn/src/prefill/moe_mmq.cu")
        c = W.command(f, entry(f, "nvcc -c x"), "clang", self.sysinc, hip=Path("/rocm"))
        self.assertIn("-DGGML_USE_HIP=1", c)
        self.assertIn("--offload-host-only", c)
        self.assertNotIn("-DSAGUARO_USE_HIP=1", c)

    def test_top_project_hip_uses_maya_compat(self):
        f = str(REPO / "src/hy4/hy4_model.cu")
        c = W.command(f, entry(f, "nvcc -c x"), "clang", self.sysinc, hip=Path("/rocm"), arch="gfx1100")
        self.assertIn("-DMAYA_USE_HIP=1", c)
        self.assertIn('-DMAYA_HIP_ARCHS="gfx1100"', c)
        self.assertIn(str(W.COMPAT / "cuda_runtime.h"), c)
        # (tools/hip_syntax_check.py's command(): the IQ experts' define and the ggml header dir ride along)
        self.assertIn("-DMAYA_NATIVE_EXPERTS=1", c)
        self.assertIn(f"-I{REPO / 'third_party' / 'ggml'}", c)

    def test_hip_skips_cuda_only_files(self):
        self.assertTrue(W.hip_skipped(str(REPO / "engines/qfn/src/prefill/mmq_kq_lib.cu")))
        self.assertTrue(W.hip_skipped("/b/mmq_tab_kq/mmq-tab-q4_k.cu"))
        self.assertTrue(W.hip_skipped(str(REPO / "src/kernels/peer_probe.cu")))
        self.assertFalse(W.hip_skipped(str(REPO / "engines/qfn/src/core/layer.cpp")))


class Selection(unittest.TestCase):
    def test_default_targets_per_project(self):
        self.assertEqual(W.default_targets({"/b/engines/qfn/src/core/layer.cpp": None}), W.QFN_TARGETS)
        self.assertEqual(W.default_targets({"/b/src/hy4/hy4_model.cu": None}), W.TOP_TARGETS)

    def test_chosen_names_files_and_expands_directories(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "src" / "sub").mkdir(parents=True)
            (root / "tests").mkdir()
            by = {str(root / "src/a.cpp"): None, str(root / "src/sub/b.cu"): None, str(root / "tests/c.cpp"): None}
            self.assertEqual(W.chosen(by, [str(root / "src")], None, None),
                             {str(root / "src/a.cpp"), str(root / "src/sub/b.cu")})
            self.assertEqual(W.chosen(by, [str(root / "src/a.cpp")], None, None), {str(root / "src/a.cpp")})

    @unittest.skipUnless(shutil.which("ninja"), "ninja not on PATH")
    def test_target_sources_reads_ninja_and_says_unknown_targets(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "src").mkdir()
            Path(t, "build.ninja").write_text("rule cc\n  command = touch $out\nbuild x.cpp.o: cc src/x.cpp\n")
            self.assertEqual(W.target_sources(root, ["x.cpp.o"]), {str((root / "src/x.cpp").resolve())})
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(W.target_sources(root, ["nosuch"]), set())
            self.assertIn("nosuch", err.getvalue())


@unittest.skipUnless(os.environ.get("SAGUARO_WIN_SYNTAX"), "SAGUARO_WIN_SYNTAX=<xwin dir>:<clang> not set")
class Live(unittest.TestCase):
    """windows.h's `small` macro and MSVC's file_clock (no to_sys) - the two traps engines/qfn met - are what clang
    sees with the MSVC headers: a source that avoids them passes, one that falls in fails."""

    def check(self, src: str) -> int:
        xwin, clang = os.environ["SAGUARO_WIN_SYNTAX"].split(":", 1)
        with tempfile.TemporaryDirectory() as t:
            f = Path(t, "w.cpp")
            f.write_text(src)
            Path(t, "compile_commands.json").write_text(json.dumps(
                [{"directory": t, "file": str(f), "command": f"c++ -std=c++20 -c {f}"}]))
            return W.main(["--compdb", t, "--xwin", xwin, "--clang", clang, str(f)])

    def test_pass_and_fail(self):
        good = ("#include <windows.h>\n#undef small\n#include <chrono>\n#include <filesystem>\n"
                "int f() { int small = 1; auto t = std::filesystem::file_time_type::clock::now();\n"
                "  (void) std::chrono::clock_cast<std::chrono::system_clock>(t); return small; }\n")
        self.assertEqual(self.check(good), 0)
        bad = "#include <windows.h>\n#include <rpc.h>\nint f() { int small = 1; return small; }\n"
        self.assertEqual(self.check(bad), 1)


if __name__ == "__main__":
    unittest.main()
